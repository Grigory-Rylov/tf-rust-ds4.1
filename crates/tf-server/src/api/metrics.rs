//! Prometheus text for GET /metrics, family for family as the Python server writes it.
//! Mirrors `server/metrics.zig`.

use tf_engine_host::lanes::round_plan::PHASES;

use crate::status_routes::EngineStatus;

pub const PREFIX: &str = "tensorfold:";

/// Upper edges shared by the request and time-to-first-token histograms; +Inf is added when rendered.
pub const BUCKETS: [f64; 13] = [
    0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0,
];

pub const TPOT_BUCKETS: [f64; 17] = [
    0.0025, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.025, 0.03, 0.04, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3,
    0.5, 1.0,
];

pub const DRAFT_DEPTHS: usize = 6;

trait HistogramData {
    fn edges(&self) -> &'static [f64];
    fn counts(&self) -> &[u64];
    fn total(&self) -> f64;
    fn n(&self) -> u64;
}

macro_rules! histogram {
    ($name:ident, $edges:ident) => {
        #[derive(Clone, Debug, PartialEq)]
        pub struct $name {
            pub counts: [u64; $edges.len() + 1],
            pub total: f64,
            pub n: u64,
        }

        impl Default for $name {
            fn default() -> Self {
                Self {
                    counts: [0; $edges.len() + 1],
                    total: 0.0,
                    n: 0,
                }
            }
        }

        impl $name {
            pub const EDGES: &'static [f64] = &$edges;

            pub fn observe(&mut self, raw: f64) {
                let value = raw.max(0.0);
                self.n += 1;
                self.total += value;
                for (i, &edge) in $edges.iter().enumerate() {
                    if value <= edge {
                        self.counts[i] += 1;
                        return;
                    }
                }
                self.counts[$edges.len()] += 1;
            }
        }

        impl HistogramData for $name {
            fn edges(&self) -> &'static [f64] {
                &$edges
            }

            fn counts(&self) -> &[u64] {
                &self.counts
            }

            fn total(&self) -> f64 {
                self.total
            }

            fn n(&self) -> u64 {
                self.n
            }
        }
    };
}

histogram!(Histogram, BUCKETS);
histogram!(TpotHistogram, TPOT_BUCKETS);

/// One depth of the draft head's chains over finished requests (`api.DraftDepth`'s counts).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Depth {
    pub drafted: u64,
    pub reached: u64,
    pub kept: u64,
}

/// What the stats line compares: finished requests' counts, now and at the last line.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Totals {
    pub replies: u64,
    pub generation: u64,
    pub rounds: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub depths: [Depth; DRAFT_DEPTHS],
}

impl Default for Totals {
    fn default() -> Self {
        Self {
            replies: 0,
            generation: 0,
            rounds: 0,
            drafted: 0,
            accepted: 0,
            depths: [Depth::default(); DRAFT_DEPTHS],
        }
    }
}

impl Totals {
    pub fn since(&self, base: &Totals) -> Totals {
        let mut depths = [Depth::default(); DRAFT_DEPTHS];
        for (out, (d, b)) in depths.iter_mut().zip(self.depths.iter().zip(base.depths.iter())) {
            *out = Depth {
                drafted: d.drafted.saturating_sub(b.drafted),
                reached: d.reached.saturating_sub(b.reached),
                kept: d.kept.saturating_sub(b.kept),
            };
        }
        Totals {
            replies: self.replies.saturating_sub(base.replies),
            generation: self.generation.saturating_sub(base.generation),
            rounds: self.rounds.saturating_sub(base.rounds),
            drafted: self.drafted.saturating_sub(base.drafted),
            accepted: self.accepted.saturating_sub(base.accepted),
            depths,
        }
    }
}

/// Counters of finished requests; gauges are read from the engine at scrape time.
#[derive(Clone, Debug, Default)]
pub struct Metrics {
    pub prompt: u64,
    pub cached: u64,
    pub generation: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub depths: [Depth; DRAFT_DEPTHS],
    pub rounds: u64,
    pub disconnects: u64,
    pub latency: Histogram,
    pub ttft: Histogram,
    pub decode: Histogram,
    pub prefill: Histogram,
    pub tpot: TpotHistogram,
    pub requests: Vec<(String, u16, u64)>,
}

impl Metrics {
    #[allow(clippy::too_many_arguments)]
    pub fn note(
        &mut self,
        prompt: usize,
        cached: usize,
        generation: usize,
        drafted: u64,
        accepted: u64,
        rounds: u64,
        latency: f64,
        ttft: Option<f64>,
        decode: Option<f64>,
        prefill: Option<f64>,
        tpot: Option<f64>,
    ) {
        self.prompt += prompt as u64;
        self.cached += cached as u64;
        self.generation += generation as u64;
        self.drafted += drafted;
        self.accepted += accepted;
        self.rounds += rounds;
        self.latency.observe(latency);
        if let Some(t) = ttft {
            self.ttft.observe(t);
        }
        if let Some(d) = decode {
            self.decode.observe(d);
        }
        if let Some(p) = prefill {
            self.prefill.observe(p);
        }
        if let Some(t) = tpot {
            self.tpot.observe(t);
        }
    }

    /// A finished request's head chains by depth.
    pub fn note_depths(&mut self, depths: &[Depth]) {
        for (j, d) in depths.iter().enumerate() {
            let t = &mut self.depths[j.min(DRAFT_DEPTHS - 1)];
            t.drafted += d.drafted;
            t.reached += d.reached;
            t.kept += d.kept;
        }
    }

    pub fn totals(&self) -> Totals {
        Totals {
            replies: self.latency.n,
            generation: self.generation,
            rounds: self.rounds,
            drafted: self.drafted,
            accepted: self.accepted,
            depths: self.depths,
        }
    }

    pub fn totals_since(&self, base: &Totals) -> Totals {
        self.totals().since(base)
    }

    pub fn tpot_value(&self, first: Option<i128>, last: Option<i128>, generated: usize) -> Option<f64> {
        if generated < 2 {
            return None;
        }
        let first = first?;
        let last = last?;
        let elapsed = last.saturating_sub(first) as f64;
        Some(elapsed.max(0.0) / 1e9 / (generated - 1) as f64)
    }

    /// One HTTP reply under its key label, counted once per request.
    pub fn http_request(&mut self, key: &str, status: u16) {
        for (k, s, count) in &mut self.requests {
            if *s == status && k == key {
                *count += 1;
                return;
            }
        }
        self.requests.push((key.to_string(), status, 1));
    }

    pub fn disconnected(&mut self) {
        self.disconnects += 1;
    }
}

fn family(out: &mut String, name: &str, kind: &str, help: &str) {
    out.push_str(&format!(
        "# HELP {PREFIX}{name} {help}\n# TYPE {PREFIX}{name} {kind}\n"
    ));
}

fn gauge(out: &mut String, name: &str, kind: &str, help: &str, value: u64) {
    family(out, name, kind, help);
    out.push_str(&format!("{PREFIX}{name} {value}\n"));
}

fn gauge_f(out: &mut String, name: &str, kind: &str, help: &str, value: f64) {
    family(out, name, kind, help);
    out.push_str(&format!("{PREFIX}{name} {value}\n"));
}

/// Depths 1 to the deepest any counted chain drafted (none: no chain counted).
fn counted(depths: &[Depth]) -> &[Depth] {
    let mut n = 0;
    for (j, d) in depths.iter().enumerate() {
        if d.drafted > 0 {
            n = j + 1;
        }
    }
    &depths[..n]
}

/// The draft head's chains by depth, once one is counted: an engine that does not count them shows none.
fn depth_families(out: &mut String, depths: &[Depth]) {
    let ds = counted(depths);
    if ds.is_empty() {
        return;
    }
    let sets = [
        (
            "mtp_depth_drafted_total",
            "Draft head chains of finished requests that drafted this deep (depth 1: the first draft).",
        ),
        (
            "mtp_depth_reached_total",
            "Of those, the chains that kept every draft above this depth.",
        ),
        (
            "mtp_depth_accepted_total",
            "Of those, the chains that kept this depth's draft too. Over mtp_depth_drafted_total: the accept rate at this depth; over mtp_depth_reached_total: the rate of a draft whose drafts above were kept.",
        ),
    ];
    for (name, help) in sets {
        family(out, name, "counter", help);
        for (j, d) in ds.iter().enumerate() {
            let value = match name {
                "mtp_depth_drafted_total" => d.drafted,
                "mtp_depth_reached_total" => d.reached,
                _ => d.kept,
            };
            out.push_str(&format!(
                "{PREFIX}{name}{{depth=\"{}\"}} {value}\n",
                j + 1
            ));
        }
    }
}

/// The same chains' kept drafts under vLLM's per-position name (position 0: the first draft).
fn per_position(out: &mut String, depths: &[Depth]) {
    let ds = counted(depths);
    if ds.is_empty() {
        return;
    }
    family(
        out,
        "spec_decode_num_accepted_tokens_per_pos_total",
        "counter",
        "Draft head tokens kept on finished requests by position in the chain, under vLLM's name; the counts of tensorfold:mtp_depth_accepted_total.",
    );
    for (i, d) in ds.iter().enumerate() {
        out.push_str(&format!(
            "{PREFIX}spec_decode_num_accepted_tokens_per_pos_total{{position=\"{i}\"}} {}\n",
            d.kept
        ));
    }
}

/// The stats line's text: the requests finished in a window of `ns`, in the terms of DeepInfer's stats line.
pub fn line_text(t: &Totals, ns: i128) -> String {
    let mut out = format!(
        "stats over {:.1}s: {} {}, {} tokens in {} rounds ({:.2} a round)",
        ns as f64 / 1e9,
        t.replies,
        if t.replies == 1 { "reply" } else { "replies" },
        t.generation,
        t.rounds,
        share(t.generation, t.rounds)
    );
    if t.drafted > 0 {
        out.push_str(&format!(
            " | drafts kept {:.2}% ({} of {})",
            100.0 * share(t.accepted, t.drafted),
            t.accepted,
            t.drafted
        ));
    }
    let ds = counted(&t.depths);
    if !ds.is_empty() {
        out.push_str(" | head chains by depth: kept [");
        for (j, d) in ds.iter().enumerate() {
            out.push_str(&format!("{}{:.2}%", sep(j), 100.0 * share(d.kept, d.drafted)));
        }
        out.push_str("] of drafted [");
        for (j, d) in ds.iter().enumerate() {
            out.push_str(&format!("{}{}", sep(j), d.drafted));
        }
        out.push_str("], kept when reached [");
        for (j, d) in ds.iter().enumerate() {
            out.push_str(&format!("{}{:.2}%", sep(j), 100.0 * share(d.kept, d.reached)));
        }
        out.push(']');
    }
    out
}

/// The stats line for the requests finished since `base`, over `ns` nanoseconds.
pub fn stats_line(metrics: &Metrics, base: &Totals, ns: i128) -> String {
    line_text(&metrics.totals_since(base), ns)
}

fn share(part: u64, whole: u64) -> f64 {
    if whole == 0 {
        0.0
    } else {
        part as f64 / whole as f64
    }
}

fn sep(j: usize) -> &'static str {
    if j > 0 {
        ", "
    } else {
        ""
    }
}

fn pools(out: &mut String, name: &str, label: &str, lengths: &[u32], window: u32) {
    if lengths.is_empty() {
        out.push_str(&format!("{PREFIX}{name}{{{label}=\"0\"}} 0\n"));
        return;
    }
    for (i, &n) in lengths.iter().enumerate() {
        let ratio = if window == 0 {
            0.0
        } else {
            (n as f64 / window as f64).min(1.0)
        };
        out.push_str(&format!(
            "{PREFIX}{name}{{{label}=\"{i}\"}} {}\n",
            num(ratio)
        ));
    }
}

fn histogram(out: &mut String, name: &str, help: &str, h: &dyn HistogramData) {
    out.push_str(&format!(
        "# HELP {PREFIX}{name} {help}\n# TYPE {PREFIX}{name} histogram\n"
    ));
    let edges = h.edges();
    let counts = h.counts();
    let mut cumulative = 0u64;
    for (edge, &count) in edges.iter().zip(counts.iter()) {
        cumulative += count;
        out.push_str(&format!(
            "{PREFIX}{name}_bucket{{le=\"{}\"}} {cumulative}\n",
            trimmed(*edge, 4)
        ));
    }
    out.push_str(&format!(
        "{PREFIX}{name}_bucket{{le=\"+Inf\"}} {}\n",
        cumulative + counts[edges.len()]
    ));
    out.push_str(&format!(
        "{PREFIX}{name}_sum {}\n{PREFIX}{name}_count {}\n",
        num(h.total()),
        h.n()
    ));
}

/// An integral value as an int, else six decimals without trailing zeros.
pub fn num(value: f64) -> String {
    if value == value.trunc() && value.abs() < 1e18 {
        return format!("{}", value as i64);
    }
    trimmed(value, 6)
}

/// `value` with `places` decimals, trailing zeros and a trailing dot trimmed.
pub fn trimmed(value: f64, places: usize) -> String {
    let text = format!("{:.*}", places, value);
    let text = text.trim_end_matches('0');
    text.trim_end_matches('.').to_string()
}

/// The scrape body, ending in a newline.
pub fn render(metrics: &Metrics, engine: &dyn EngineStatus, window: u32) -> String {
    let (status, streams) = engine.status();
    let mut requests = metrics.requests.clone();
    requests.sort_by(|a, b| a.0.cmp(&b.0).then(a.1.cmp(&b.1)));

    let mut out = String::new();
    if !requests.is_empty() {
        family(
            &mut out,
            "requests_total",
            "counter",
            "HTTP replies by API key label and status.",
        );
        for (key, status_code, count) in &requests {
            out.push_str(&format!(
                "{PREFIX}requests_total{{key=\"{key}\",status=\"{status_code}\"}} {count}\n"
            ));
        }
    }
    gauge(
        &mut out,
        "requests_running",
        "gauge",
        "Requests in prefill or decode.",
        status.running,
    );
    gauge(
        &mut out,
        "requests_waiting",
        "gauge",
        "Requests queued or held until a lane is free.",
        status.waiting,
    );
    gauge(
        &mut out,
        "generation_tokens_running",
        "gauge",
        "Generated tokens held by live streams.",
        status.generation_tokens,
    );
    gauge(
        &mut out,
        "prompt_tokens_total",
        "counter",
        "Prompt tokens of finished requests.",
        metrics.prompt,
    );
    let keeps = engine.info().prompt_cache;
    if keeps {
        gauge(
            &mut out,
            "prompt_tokens_cached_total",
            "counter",
            "Prompt tokens of finished requests restored from kept prompt states.",
            metrics.cached,
        );
    }
    gauge(
        &mut out,
        "generation_tokens_total",
        "counter",
        "Generated tokens of finished requests.",
        metrics.generation,
    );
    let live_len = (status.streams as usize).min(streams.len());
    let live = &streams[..live_len];
    family(
        &mut out,
        "kv_cache_usage_ratio",
        "gauge",
        "Tokens in a stream cache divided by that stream's context window.",
    );
    pools(&mut out, "kv_cache_usage_ratio", "pool", live, window);
    gauge(
        &mut out,
        "mtp_drafted_total",
        "counter",
        "Draft tokens verified on finished requests.",
        metrics.drafted,
    );
    gauge(
        &mut out,
        "mtp_accepted_total",
        "counter",
        "Draft tokens kept on finished requests.",
        metrics.accepted,
    );
    depth_families(&mut out, &metrics.depths);
    histogram(
        &mut out,
        "request_latency_seconds",
        "Seconds from arrival to the reply leaving.",
        &metrics.latency,
    );
    histogram(
        &mut out,
        "time_to_first_token_seconds",
        "Seconds from arrival to the first generated token.",
        &metrics.ttft,
    );
    histogram(
        &mut out,
        "request_decode_seconds",
        "Seconds a finished request spent decoding. Its sum over generation_tokens_total is the decode rate.",
        &metrics.decode,
    );
    histogram(
        &mut out,
        "request_time_per_output_token_seconds",
        "Seconds from the first generated token to the last, divided by the tokens less one.",
        &metrics.tpot,
    );
    gauge(
        &mut out,
        "decode_rounds_total",
        "counter",
        "Decode rounds used by finished requests.",
        metrics.rounds,
    );
    histogram(
        &mut out,
        "request_prefill_seconds",
        "Seconds a finished request's prompt pass took.",
        &metrics.prefill,
    );
    if let Some((current, peak)) = engine.process_footprint() {
        gauge(
            &mut out,
            "process_footprint_bytes",
            "gauge",
            "Current OS physical footprint including Metal buffers (macOS).",
            current,
        );
        gauge(
            &mut out,
            "process_footprint_peak_bytes",
            "gauge",
            "Kernel lifetime peak physical footprint including Metal buffers; never reset by health (macOS).",
            peak,
        );
    }
    if let Some(mem) = engine.memory(false) {
        gauge(
            &mut out,
            "device_memory_bytes",
            "gauge",
            "Device memory the engine holds now: weights, caches and live streams; only where the backend counts it (CUDA).",
            mem.active,
        );
        gauge(
            &mut out,
            "device_memory_peak_bytes",
            "gauge",
            "The most device memory the engine has held since start or the last /health?reset_peak=1.",
            mem.peak,
        );
        gauge(
            &mut out,
            "pinned_memory_bytes",
            "gauge",
            "Pinned host memory the engine holds now: staging buffers and windows; only where the backend counts it (CUDA).",
            mem.pinned,
        );
    }
    gauge(
        &mut out,
        "num_requests_running",
        "gauge",
        "Requests in prefill or decode. A mirror of tensorfold:requests_running.",
        status.running,
    );
    gauge(
        &mut out,
        "num_requests_waiting",
        "gauge",
        "Requests queued or held until a lane is free. A mirror of tensorfold:requests_waiting.",
        status.waiting,
    );
    family(
        &mut out,
        "kv_cache_usage_perc",
        "gauge",
        "A stream's cache occupancy under vLLM's name; same streams and ratios as tensorfold:kv_cache_usage_ratio.",
    );
    pools(&mut out, "kv_cache_usage_perc", "stream", live, window);
    gauge(
        &mut out,
        "spec_decode_num_draft_tokens_total",
        "counter",
        "Draft tokens verified on finished requests, this server's single draft counter.",
        metrics.drafted,
    );
    gauge(
        &mut out,
        "spec_decode_num_accepted_tokens_total",
        "counter",
        "Draft tokens kept on finished requests.",
        metrics.accepted,
    );
    per_position(&mut out, &metrics.depths);
    if keeps {
        gauge(
            &mut out,
            "prefix_cache_queries_total",
            "counter",
            "Prompt tokens of finished requests, looked up in the kept prompt states, under vLLM's name.",
            metrics.prompt,
        );
        gauge(
            &mut out,
            "prefix_cache_hits_total",
            "counter",
            "Prompt tokens of finished requests restored from kept prompt states, under vLLM's name.",
            metrics.cached,
        );
    }
    histogram(
        &mut out,
        "e2e_request_latency_seconds",
        "Seconds from arrival to the reply leaving, under vLLM's name.",
        &metrics.latency,
    );
    histogram(
        &mut out,
        "request_decode_time_seconds",
        "Seconds a finished request spent decoding, under vLLM's name.",
        &metrics.decode,
    );
    histogram(
        &mut out,
        "request_prefill_time_seconds",
        "Seconds a finished request's prompt pass took, under vLLM's name.",
        &metrics.prefill,
    );
    gauge(
        &mut out,
        "client_disconnections_total",
        "counter",
        "Requests a client left before the reply left the server.",
        metrics.disconnects,
    );
    if let Some(p) = status.preemptions {
        gauge(
            &mut out,
            "preemptions_total",
            "counter",
            "Requests that had to give a lane up to a later one.",
            p,
        );
    }
    engine_stats_families(&mut out, &engine.stats());
    out
}

/// The backend's lifetime counters and phase timings (`TF_DS_STATS`; phases need `phases` or `TF_DS_PROFILE=2`).
fn engine_stats_families(out: &mut String, es: &crate::status_routes::EngineStats) {
    if es.rounds > 0 || es.rows > 0 || es.prefills > 0 || es.draft_passes > 0 {
        gauge(out, "dsv41_rounds_total", "counter", "Decode rounds run by the backend.", es.rounds);
        gauge(out, "dsv41_rows_total", "counter", "Rows the backend's decode rounds verified.", es.rows);
        gauge_f(
            out,
            "dsv41_rows_per_round",
            "gauge",
            "Average rows per decode round.",
            if es.rounds > 0 { es.rows as f64 / es.rounds as f64 } else { 0.0 },
        );
        gauge_f(
            out,
            "dsv41_forward_ms_per_round",
            "gauge",
            "Average forward ms per decode round (synced under TF_DS_PROFILE).",
            if es.rounds > 0 { es.forward_ns as f64 / 1e6 / es.rounds as f64 } else { 0.0 },
        );
        gauge_f(
            out,
            "dsv41_draft_pass_ms",
            "gauge",
            "Average draft pass ms (synced under TF_DS_PROFILE).",
            if es.draft_passes > 0 { es.draft_pass_ns as f64 / 1e6 / es.draft_passes as f64 } else { 0.0 },
        );
        gauge_f(
            out,
            "dsv41_draft_streams_per_pass",
            "gauge",
            "Average streams per draft pass.",
            if es.draft_passes > 0 { es.draft_streams as f64 / es.draft_passes as f64 } else { 0.0 },
        );
        gauge(out, "dsv41_prefills_total", "counter", "Prompt passes run by the backend.", es.prefills);
        gauge_f(
            out,
            "dsv41_prefill_ms_per_call",
            "gauge",
            "Average prompt pass ms (synced under TF_DS_PROFILE).",
            if es.prefills > 0 { es.prefill_ns as f64 / 1e6 / es.prefills as f64 } else { 0.0 },
        );
    }
    if es.phase_rounds > 0 || es.round_phases.iter().any(|v| *v != 0.0) {
        family(
            out,
            "dsv41_round_phase_ms",
            "gauge",
            "Decode round time by phase, ms summed over the run (CUDA events, TF_DS_STATS=phases).",
        );
        for (i, name) in PHASES.iter().enumerate() {
            if es.round_phases[i] != 0.0 {
                out.push_str(&format!(
                    "{PREFIX}dsv41_round_phase_ms{{phase=\"{name}\"}} {}\n",
                    es.round_phases[i]
                ));
            }
        }
    }
    if es.prefill_phase_rounds > 0 || es.prefill_phases.iter().any(|v| *v != 0.0) {
        family(
            out,
            "dsv41_prefill_phase_ms",
            "gauge",
            "Prompt pass time by phase, ms summed over the run (CUDA events, TF_DS_STATS=phases).",
        );
        for (i, name) in PHASES.iter().enumerate() {
            if es.prefill_phases[i] != 0.0 {
                out.push_str(&format!(
                    "{PREFIX}dsv41_prefill_phase_ms{{phase=\"{name}\"}} {}\n",
                    es.prefill_phases[i]
                ));
            }
        }
    }
}

/// GET /metrics: Prometheus text, version 0.0.4.
pub fn metrics_response(
    metrics: &Metrics,
    engine: &dyn EngineStatus,
    window: u32,
) -> crate::Response {
    let body = render(metrics, engine, window);
    crate::Response::new(200, body.into_bytes()).with_header(
        "Content-Type",
        "text/plain; version=0.0.4; charset=utf-8",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::status_routes::{Info, Memory, Status};

    struct StubEngine {
        running: u64,
        waiting: u64,
        generation_tokens: u64,
        streams: Vec<u32>,
        memory: Option<(u64, u64, u64, u64, Option<u64>)>,
        prompt_cache: bool,
        preemptions: Option<u64>,
        stats: crate::status_routes::EngineStats,
    }

    impl Default for StubEngine {
        fn default() -> Self {
            Self {
                running: 1,
                waiting: 2,
                generation_tokens: 3,
                streams: Vec::new(),
                memory: None,
                prompt_cache: false,
                preemptions: None,
                stats: crate::status_routes::EngineStats::default(),
            }
        }
    }

    impl EngineStatus for StubEngine {
        fn status(&self) -> (Status, Vec<u32>) {
            (
                Status {
                    running: self.running,
                    waiting: self.waiting,
                    generation_tokens: self.generation_tokens,
                    streams: self.streams.len() as u32,
                    preemptions: self.preemptions,
                    ..Default::default()
                },
                self.streams.clone(),
            )
        }

        fn memory(&self, _reset_peak: bool) -> Option<Memory> {
            self.memory.map(|(active, cache, peak, pinned, limit)| Memory {
                active,
                cache,
                peak,
                pinned,
                limit,
            })
        }

        fn info(&self) -> Info {
            Info {
                prompt_cache: self.prompt_cache,
                ..Default::default()
            }
        }

        fn stats(&self) -> crate::status_routes::EngineStats {
            self.stats
        }
    }

    #[test]
    fn histogram_observes_clamped_values_into_cumulative_buckets() {
        let mut h = Histogram::default();
        assert_eq!(h.counts.len(), BUCKETS.len() + 1);
        h.observe(-5.0);
        h.observe(0.0);
        h.observe(0.01);
        h.observe(0.011);
        h.observe(300.0);
        h.observe(301.0);
        assert_eq!(h.n, 6);
        assert_eq!(h.total, 0.0 + 0.0 + 0.01 + 0.011 + 300.0 + 301.0);
        assert_eq!(h.counts[0], 3);
        assert_eq!(h.counts[1], 1);
        assert_eq!(h.counts[BUCKETS.len() - 1], 1);
        assert_eq!(h.counts[BUCKETS.len()], 1);

        let mut t = TpotHistogram::default();
        assert_eq!(t.counts.len(), TPOT_BUCKETS.len() + 1);
        t.observe(0.0025);
        t.observe(0.01);
        t.observe(0.012);
        t.observe(2.0);
        assert_eq!(t.counts[0], 1);
        assert_eq!(t.counts[3], 1);
        assert_eq!(t.counts[4], 1);
        assert_eq!(t.counts[TPOT_BUCKETS.len()], 1);
    }

    #[test]
    fn numbers_are_integral_or_six_decimals_trimmed() {
        assert_eq!(num(2.0), "2");
        assert_eq!(num(1.0 / 3.0), "0.333333");
        assert_eq!(num(0.0), "0");
        assert_eq!(num(0.25), "0.25");
        assert_eq!(trimmed(0.01, 4), "0.01");
        assert_eq!(trimmed(120.0, 4), "120");
        assert_eq!(trimmed(0.0025, 4), "0.0025");
    }

    #[test]
    fn tpot_value_requires_two_tokens_and_both_timestamps() {
        let m = Metrics::default();
        assert_eq!(m.tpot_value(Some(1), Some(1_000_000_000), 1), None);
        assert_eq!(m.tpot_value(None, Some(1), 3), None);
        assert_eq!(m.tpot_value(Some(1), None, 3), None);
        assert_eq!(
            m.tpot_value(Some(1_000_000_000), Some(1_024_000_000), 3),
            Some(0.012)
        );
        assert_eq!(m.tpot_value(Some(5), Some(1), 3), Some(0.0));
    }

    #[test]
    fn render_engine_stats_families_reports_counters_and_phases() {
        let mut eng = StubEngine::default();
        eng.stats = crate::status_routes::EngineStats {
            rounds: 10,
            rows: 25,
            forward_ns: 500_000_000,
            draft_passes: 4,
            draft_streams: 8,
            draft_pass_ns: 20_000_000,
            prefills: 2,
            prefill_ns: 1_000_000_000,
            phase_rounds: 10,
            prefill_phase_rounds: 2,
            ..Default::default()
        };
        eng.stats.round_phases[7] = 300.0; // moe
        eng.stats.prefill_phases[2] = 120.0; // engram
        let text = render(&Metrics::default(), &eng, 4096);
        assert!(text.contains("tensorfold:dsv41_rounds_total 10\n"));
        assert!(text.contains("tensorfold:dsv41_rows_total 25\n"));
        assert!(text.contains("tensorfold:dsv41_rows_per_round 2.5\n"));
        assert!(text.contains("tensorfold:dsv41_forward_ms_per_round 50\n"));
        assert!(text.contains("tensorfold:dsv41_draft_pass_ms 5\n"));
        assert!(text.contains("tensorfold:dsv41_draft_streams_per_pass 2\n"));
        assert!(text.contains("tensorfold:dsv41_prefills_total 2\n"));
        assert!(text.contains("tensorfold:dsv41_prefill_ms_per_call 500\n"));
        assert!(text.contains("tensorfold:dsv41_round_phase_ms{phase=\"moe\"} 300\n"));
        assert!(text.contains("tensorfold:dsv41_prefill_phase_ms{phase=\"engram\"} 120\n"));

        // A backend that counts nothing shows no engine families.
        let plain = render(&Metrics::default(), &StubEngine::default(), 4096);
        assert!(!plain.contains("dsv41_rounds_total"));
        assert!(!plain.contains("dsv41_round_phase_ms"));
    }

    #[test]
    fn render_exposes_live_counters_rounds_prefill_and_tpot_without_cache_family() {
        let mut m = Metrics::default();
        m.note(
            10,
            0,
            3,
            0,
            0,
            2,
            1.0,
            None,
            None,
            Some(0.25),
            m.tpot_value(Some(1_000_000_000), Some(3_000_000_000), 3),
        );
        assert_eq!(m.rounds, 2);
        assert_eq!(m.prefill.n, 1);
        assert_eq!(m.tpot.n, 1);
        assert_eq!(m.prefill.counts[3], 1);
        assert_eq!(m.tpot.counts[TPOT_BUCKETS.len() - 1], 1);

        let stub = StubEngine::default();
        let body = render(&m, &stub, 4096);
        assert!(body.contains("tensorfold:generation_tokens_running 3\n"));
        assert!(body.contains("tensorfold:decode_rounds_total 2\n"));
        assert!(body.contains("tensorfold:request_prefill_seconds_sum 0.25\n"));
        assert!(body.contains("tensorfold:request_time_per_output_token_seconds_sum 1\n"));
        assert!(!body.contains("prompt_tokens_cached_total"));
        assert!(!body.contains("prefix_cache_hits_total"));
        assert!(!body.contains("device_memory_bytes"));
        assert!(!body.contains("pinned_memory_bytes"));
    }

    #[test]
    fn render_memory_gauges_when_memory_is_known() {
        let m = Metrics::default();
        let stub = StubEngine {
            memory: Some((7 << 30, 0, 8 << 30, 1 << 30, None)),
            ..Default::default()
        };
        let body = render(&m, &stub, 4096);
        assert!(body.contains("tensorfold:device_memory_bytes 7516192768\n"));
        assert!(body.contains("tensorfold:device_memory_peak_bytes 8589934592\n"));
        assert!(body.contains("tensorfold:pinned_memory_bytes 1073741824\n"));
    }

    #[test]
    fn render_counts_restored_prompt_tokens_where_prompt_states_are_kept() {
        let mut m = Metrics::default();
        m.note(100, 0, 3, 0, 0, 2, 1.0, None, None, None, None);
        m.note(120, 96, 3, 0, 0, 2, 1.0, None, None, None, None);
        let stub = StubEngine {
            prompt_cache: true,
            ..Default::default()
        };
        let body = render(&m, &stub, 4096);
        assert!(body.contains("tensorfold:prompt_tokens_total 220\n"));
        assert!(body.contains("tensorfold:prompt_tokens_cached_total 96\n"));
        assert!(body.contains("tensorfold:prefix_cache_queries_total 220\n"));
        assert!(body.contains("tensorfold:prefix_cache_hits_total 96\n"));
    }

    #[test]
    fn render_shows_depth_families_only_once_chains_are_counted() {
        let mut m = Metrics::default();
        let stub = StubEngine::default();
        let none = render(&m, &stub, 4096);
        assert!(!none.contains("mtp_depth_"));
        assert!(!none.contains("per_pos"));

        let depths = [
            Depth {
                drafted: 10,
                reached: 10,
                kept: 8,
            },
            Depth {
                drafted: 9,
                reached: 7,
                kept: 5,
            },
            Depth {
                drafted: 4,
                reached: 2,
                kept: 1,
            },
            Depth::default(),
            Depth::default(),
            Depth::default(),
        ];
        m.note_depths(&depths);
        m.note_depths(&depths);
        let body = render(&m, &stub, 4096);
        for line in [
            "tensorfold:mtp_depth_drafted_total{depth=\"1\"} 20\n",
            "tensorfold:mtp_depth_drafted_total{depth=\"3\"} 8\n",
            "tensorfold:mtp_depth_reached_total{depth=\"2\"} 14\n",
            "tensorfold:mtp_depth_accepted_total{depth=\"1\"} 16\n",
            "tensorfold:mtp_depth_accepted_total{depth=\"3\"} 2\n",
            "# TYPE tensorfold:mtp_depth_accepted_total counter\n",
            "tensorfold:spec_decode_num_accepted_tokens_per_pos_total{position=\"0\"} 16\n",
            "tensorfold:spec_decode_num_accepted_tokens_per_pos_total{position=\"2\"} 2\n",
        ] {
            assert!(body.contains(line), "missing: {line}");
        }
        assert!(!body.contains("depth=\"4\""));
        assert!(!body.contains("position=\"3\""));
    }

    #[test]
    fn stats_line_reports_accept_rates_since_the_base_totals() {
        let mut m = Metrics::default();
        m.note(10, 0, 30, 20, 9, 11, 1.0, None, None, None, None);
        let base = m.totals();
        m.note(10, 0, 40, 30, 15, 16, 1.0, None, None, None, None);
        let mut depths = [Depth::default(); DRAFT_DEPTHS];
        depths[0] = Depth {
            drafted: 16,
            reached: 16,
            kept: 12,
        };
        depths[1] = Depth {
            drafted: 14,
            reached: 12,
            kept: 3,
        };
        m.note_depths(&depths);
        let s_ns = 1_000_000_000i128;
        let first = stats_line(&m, &base, 12 * s_ns);
        assert_eq!(
            first,
            "stats over 12.0s: 1 reply, 40 tokens in 16 rounds (2.50 a round) | drafts kept 50.00% (15 of 30) | head chains by depth: kept [75.00%, 21.43%] of drafted [16, 14], kept when reached [75.00%, 25.00%]"
        );

        let base = m.totals();
        m.note(10, 0, 7, 0, 0, 7, 1.0, None, None, None, None);
        let second = stats_line(&m, &base, 10 * s_ns);
        assert_eq!(
            second,
            "stats over 10.0s: 1 reply, 7 tokens in 7 rounds (1.00 a round)"
        );
    }

    #[test]
    fn requests_total_is_sorted_by_key_then_status() {
        let mut m = Metrics::default();
        m.http_request("b", 200);
        m.http_request("a", 500);
        m.http_request("a", 200);
        m.http_request("a", 200);
        let body = render(&m, &StubEngine::default(), 4096);
        let a200 = body
            .find("tensorfold:requests_total{key=\"a\",status=\"200\"} 2\n")
            .unwrap();
        let a500 = body
            .find("tensorfold:requests_total{key=\"a\",status=\"500\"} 1\n")
            .unwrap();
        let b200 = body
            .find("tensorfold:requests_total{key=\"b\",status=\"200\"} 1\n")
            .unwrap();
        assert!(a200 < a500 && a500 < b200);
    }

    #[test]
    fn pools_report_ratio_and_empty_streams() {
        let mut m = Metrics::default();
        let stub = StubEngine {
            streams: vec![1024, 8192],
            ..Default::default()
        };
        let body = render(&m, &stub, 4096);
        assert!(body.contains("tensorfold:kv_cache_usage_ratio{pool=\"0\"} 0.25\n"));
        assert!(body.contains("tensorfold:kv_cache_usage_ratio{pool=\"1\"} 1\n"));
        assert!(body.contains("tensorfold:kv_cache_usage_perc{stream=\"0\"} 0.25\n"));
        assert!(body.contains("tensorfold:kv_cache_usage_perc{stream=\"1\"} 1\n"));

        m.disconnected();
        let empty = render(&m, &StubEngine::default(), 4096);
        assert!(empty.contains("tensorfold:kv_cache_usage_ratio{pool=\"0\"} 0\n"));
        assert!(empty.contains("tensorfold:client_disconnections_total 1\n"));
    }

    #[test]
    fn metrics_response_sets_prometheus_content_type() {
        let m = Metrics::default();
        let response = metrics_response(&m, &StubEngine::default(), 4096);
        assert_eq!(response.status, 200);
        assert_eq!(
            response.header("Content-Type"),
            Some("text/plain; version=0.0.4; charset=utf-8")
        );
        let body = String::from_utf8(response.body).unwrap();
        assert_eq!(body, render(&m, &StubEngine::default(), 4096));
    }
}
