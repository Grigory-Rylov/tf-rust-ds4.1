//! Pure response builders for `/health`, `/v1/models`, `/metrics`, and `/stats`.
//! Mirrors `status_routes.zig` and the response-shaping half of `live.zig`.

use tf_engine_host::lanes::round_plan::{PHASE_COUNT, PHASES};
use tf_json::{Object, Value};

use crate::identity::Identity;
use crate::router;
use crate::Response;

/// Live engine counters read at reply time.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Status {
    pub running: u64,
    pub waiting: u64,
    pub generation_tokens: u64,
    pub decode_tokens_per_second: f64,
    pub prefill_tokens_per_second: f64,
    pub streams: u32,
    pub fill_prompt_tokens: Option<u64>,
    pub fill_tokens_left: Option<u64>,
    pub fill_run: u64,
    pub fill_unknown: bool,
    pub preemptions: Option<u64>,
    pub warming: bool,
}

/// Engine memory use; `None` when the backend does not count it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Memory {
    pub active: u64,
    pub cache: u64,
    pub peak: u64,
    pub pinned: u64,
    pub limit: Option<u64>,
}

/// The engine's lifetime counters and phase timings (`/stats`'s "engine" object, `/metrics` gauges).
/// Timings are only meaningful while `TF_DS_PROFILE` syncs the round (`prof`), phases while
/// `TF_DS_STATS=phases` runs the CUDA-event phase timer.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EngineStats {
    pub rounds: u64,
    pub rows: u64,
    pub forward_ns: u64,
    pub send_ns: u64,
    pub logits_ns: u64,
    pub sample_ns: u64,
    pub draft_passes: u64,
    pub draft_streams: u64,
    pub draft_pass_ns: u64,
    pub prefills: u64,
    pub prefill_ns: u64,
    pub phase_rounds: u64,
    pub prefill_phase_rounds: u64,
    pub round_phases: [f64; PHASE_COUNT],
    pub prefill_phases: [f64; PHASE_COUNT],
}

/// Engine capabilities named by `/health` and `/v1/models`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Info {
    pub context_window: u32,
    pub lanes: u32,
    pub policy: String,
    pub vision: bool,
    pub prompt_cache: bool,
}

/// The engine facts the status routes read.
pub trait EngineStatus {
    fn status(&self) -> (Status, Vec<u32>);
    fn memory(&self, reset_peak: bool) -> Option<Memory>;
    fn info(&self) -> Info;
    /// Current and lifetime peak process footprint where the platform counts it (macOS Metal); None elsewhere.
    fn process_footprint(&self) -> Option<(u64, u64)> {
        None
    }
    /// Lifetime counters and phase timings of the backend (empty when the engine does not count them).
    fn stats(&self) -> EngineStats {
        EngineStats::default()
    }
}

/// Server configuration the status routes expose.
#[derive(Clone, Debug, Default)]
pub struct ServerConfig {
    pub served_name: String,
    pub model_ids: Vec<String>,
    pub identity: Identity,
    pub enable_thinking: bool,
    pub thinking_switch: bool,
    pub effort_levels: Vec<String>,
    pub think_close: Vec<String>,
    pub dashboard: bool,
    pub default_effort: Option<String>,
}

/// Finished-request counters the stats and metrics replies report.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StatsCounters {
    pub prompt: u64,
    pub cached: u64,
    pub generation: u64,
    pub drafted: u64,
    pub accepted: u64,
    pub rounds: u64,
}

fn obj(entries: Vec<(&str, Value)>) -> Value {
    let mut o = Object::with_capacity(entries.len());
    for (key, value) in entries {
        o.insert(key.as_bytes().to_vec(), value);
    }
    Value::Object(o)
}

fn int(n: u64) -> Value {
    Value::Int(n.to_string().into_bytes())
}

fn int_i64(n: i64) -> Value {
    Value::Int(n.to_string().into_bytes())
}

fn string(s: &str) -> Value {
    Value::String(s.as_bytes().to_vec())
}

/// Python's `round(x, 1)`: decimal half-even on the binary value.
pub fn round1(x: f64) -> f64 {
    match format!("{:.1}", x).parse::<f64>() {
        Ok(v) => v,
        Err(_) => x,
    }
}

/// `f"{n:,}"`: thousands separated by commas.
pub fn commas(n: u64) -> String {
    let text = n.to_string();
    let mut out = String::with_capacity(text.len() + text.len() / 3);
    for (i, ch) in text.chars().enumerate() {
        if i > 0 && (text.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// `f"{x:,.0f}"`: non-negative, rounded half to even, then grouped.
fn grouped(x: f64) -> String {
    let rounded = format!("{:.0}", x.max(0.0));
    let n = rounded.parse::<u64>().unwrap_or(0);
    commas(n)
}

/// `/health`'s `live`: open requests, waiting count and token rates.
pub fn live_snapshot(status: &Status) -> Value {
    obj(vec![
        ("connections", int(status.running + status.waiting)),
        ("waiting", int(status.waiting)),
        (
            "decode_tokens_per_second",
            Value::Float(round1(status.decode_tokens_per_second)),
        ),
        (
            "prefill_tokens_per_second",
            Value::Float(round1(status.prefill_tokens_per_second)),
        ),
    ])
}

/// `[tensorfold] 3 connections (1 waiting) · decode 142 tok/s · prefill 1,210 tok/s`.
pub fn live_line(status: &Status) -> String {
    let open = status.running + status.waiting;
    let mut line = format!(
        "[tensorfold] {} connection{}",
        open,
        if open == 1 { "" } else { "s" }
    );
    if status.waiting > 0 {
        line.push_str(&format!(" ({} waiting)", status.waiting));
    }
    line.push_str(&format!(
        " \u{b7} decode {} tok/s \u{b7} prefill {} tok/s",
        grouped(round1(status.decode_tokens_per_second)),
        grouped(round1(status.prefill_tokens_per_second))
    ));
    line
}

/// The open `/health` body: model, lanes, memory, live counts and known identity fields.
pub fn open_health_value(
    config: &ServerConfig,
    engine: &dyn EngineStatus,
    reset_peak: bool,
) -> Value {
    let (status, _) = engine.status();
    let info = engine.info();
    let memory = engine.memory(reset_peak);
    let mut entries = vec![
        ("status", string("ok")),
        ("model", string(&config.served_name)),
        (
            "model_ids",
            Value::Array(config.model_ids.iter().map(|id| string(id)).collect()),
        ),
        ("max_batch_size", int(info.lanes.into())),
    ];
    if !info.policy.is_empty() {
        entries.push(("policy", string(&info.policy)));
    }
    entries.push(("warming", Value::Bool(status.warming)));
    let mem = match memory {
        Some(m) => {
            let mut fields = vec![
                ("active", int(m.active)),
                ("cache", int(m.cache)),
                ("peak", int(m.peak)),
            ];
            if let Some(limit) = m.limit {
                fields.push(("limit", int(limit)));
            }
            obj(fields)
        }
        None => obj(Vec::new()),
    };
    entries.push(("memory", mem));
    entries.push(("live", live_snapshot(&status)));
    let ident = &config.identity;
    for (key, value) in [
        ("version", &ident.version),
        ("backend", &ident.backend),
        ("device", &ident.device),
    ] {
        if !value.is_empty() {
            entries.push((key, string(value)));
        }
    }
    obj(entries)
}

/// With keys enabled health reveals only that it is up; otherwise the open body.
pub fn health_response(
    keys_enabled: bool,
    config: &ServerConfig,
    engine: &dyn EngineStatus,
    reset_peak: bool,
) -> Response {
    if keys_enabled {
        return Response::json(200, b"{\"status\": \"ok\"}".to_vec());
    }
    router::send_value(200, &open_health_value(config, engine, reset_peak))
}

/// `/v1/models`'s `reasoning` object: thinking default and template effort levels.
pub fn reasoning_value<S: AsRef<str>>(
    enable: bool,
    switchable: bool,
    default_effort: Option<&str>,
    levels: &[S],
) -> Value {
    let mut fields = vec![("default_enabled", Value::Bool(enable))];
    if let Some(effort) = default_effort {
        fields.push(("default_effort", string(effort)));
    }
    if !levels.is_empty() {
        let mut named: Vec<Value> = levels.iter().map(|l| string(l.as_ref())).collect();
        if switchable {
            named.push(string("none"));
        }
        fields.push(("supported_efforts", Value::Array(named)));
    }
    obj(fields)
}

/// One model entry, with context limits only when the engine reports them.
pub fn model_value(id: &str, info: &Info, created: i64, reasoning: Option<Value>) -> Value {
    let mut fields = vec![
        ("id", string(id)),
        ("object", string("model")),
        ("created", int_i64(created)),
        ("owned_by", string("tensorfold")),
    ];
    if info.context_window > 0 {
        fields.push(("context_length", int(info.context_window.into())));
        fields.push(("max_model_len", int(info.context_window.into())));
    }
    if let Some(r) = reasoning {
        fields.push(("reasoning", r));
    }
    obj(fields)
}

/// `/v1/models` list, attaching reasoning metadata when the model exposes thinking.
pub fn models_response(config: &ServerConfig, engine: &dyn EngineStatus, created: i64) -> Response {
    let info = engine.info();
    let thinks = config.thinking_switch
        || !config.effort_levels.is_empty()
        || !config.think_close.is_empty();
    let reasoning = if thinks {
        Some(reasoning_value(
            config.enable_thinking,
            config.thinking_switch,
            config.default_effort.as_deref(),
            &config.effort_levels,
        ))
    } else {
        None
    };
    let data = config
        .model_ids
        .iter()
        .map(|id| model_value(id, &info, created, reasoning.clone()))
        .collect();
    router::send_value(
        200,
        &obj(vec![
            ("object", string("list")),
            ("data", Value::Array(data)),
        ]),
    )
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

fn ms3(ns: u64) -> Value {
    Value::Float(round3(ns as f64 / 1e6))
}

fn per(n: f64, d: u64) -> Value {
    Value::Float(if d > 0 { round3(n / d as f64) } else { 0.0 })
}

fn phases_value(phases: &[f64; PHASE_COUNT]) -> Value {
    let mut entries = Vec::new();
    for (i, name) in PHASES.iter().enumerate() {
        if phases[i] != 0.0 {
            entries.push((*name, Value::Float(round3(phases[i]))));
        }
    }
    obj(entries)
}

/// `/stats`'s `"engine"` object: the backend's lifetime counters and phase timings.
pub fn engine_stats_value(e: &EngineStats) -> Value {
    let mut fields = vec![
        ("rounds", int(e.rounds)),
        ("rows", int(e.rows)),
        ("rows_per_round", per(e.rows as f64, e.rounds)),
        ("forward_ms", ms3(e.forward_ns)),
        ("send_ms", ms3(e.send_ns)),
        ("logits_ms", ms3(e.logits_ns)),
        ("sample_ms", ms3(e.sample_ns)),
        ("draft_passes", int(e.draft_passes)),
        ("draft_streams_per_pass", per(e.draft_streams as f64, e.draft_passes)),
        ("draft_pass_ms", ms3(e.draft_pass_ns)),
        ("prefills", int(e.prefills)),
        ("prefill_ms", ms3(e.prefill_ns)),
    ];
    if e.phase_rounds > 0 || e.round_phases.iter().any(|v| *v != 0.0) {
        fields.push(("phase_rounds", int(e.phase_rounds)));
        fields.push(("phases", phases_value(&e.round_phases)));
    }
    if e.prefill_phase_rounds > 0 || e.prefill_phases.iter().any(|v| *v != 0.0) {
        fields.push(("prefill_phase_rounds", int(e.prefill_phase_rounds)));
        fields.push(("prefill_phases", phases_value(&e.prefill_phases)));
    }
    obj(fields)
}

/// `/stats`'s JSON body, matching the dashboard's field names (without engine stats).
pub fn stats_snapshot(
    status: &Status,
    memory: Option<&Memory>,
    counters: &StatsCounters,
) -> Value {
    stats_snapshot_with_engine(status, memory, counters, &EngineStats::default())
}

/// `/stats`'s JSON body including the backend's lifetime counters and phase timings.
pub fn stats_snapshot_with_engine(
    status: &Status,
    memory: Option<&Memory>,
    counters: &StatsCounters,
    engine_stats: &EngineStats,
) -> Value {
    let mut fields = vec![
        ("running", int(status.running)),
        ("waiting", int(status.waiting)),
        (
            "decode_tokens_per_second",
            Value::Float(status.decode_tokens_per_second),
        ),
        (
            "prefill_tokens_per_second",
            Value::Float(status.prefill_tokens_per_second),
        ),
        ("generation_tokens_running", int(status.generation_tokens)),
    ];
    if let Some(prompt_tokens) = status.fill_prompt_tokens {
        fields.push(("fill_prompt_tokens", int(prompt_tokens)));
        fields.push((
            "fill_tokens_left",
            int(status.fill_tokens_left.unwrap_or(0)),
        ));
        fields.push(("fill_run", int(status.fill_run)));
    } else if status.fill_unknown {
        fields.push(("fill_unknown", Value::Bool(true)));
        fields.push(("fill_run", int(status.fill_run)));
    }
    fields.extend([
        ("prompt_tokens_total", int(counters.prompt)),
        ("generation_tokens_total", int(counters.generation)),
        ("mtp_drafted_total", int(counters.drafted)),
        ("mtp_accepted_total", int(counters.accepted)),
        ("decode_rounds_total", int(counters.rounds)),
    ]);
    let mem = match memory {
        Some(m) => {
            let mut entries = vec![
                ("active", int(m.active)),
                ("cache", int(m.cache)),
                ("peak", int(m.peak)),
            ];
            if let Some(limit) = m.limit {
                entries.push(("limit", int(limit)));
            }
            obj(entries)
        }
        None => obj(Vec::new()),
    };
    fields.push(("memory", mem));
    fields.push(("engine", engine_stats_value(engine_stats)));
    obj(fields)
}

/// Dashboard-gated `/stats`: unknown unless the dashboard is enabled.
pub fn stats_response(
    config: &ServerConfig,
    engine: &dyn EngineStatus,
    counters: &StatsCounters,
) -> Response {
    if !config.dashboard {
        return router::unknown_response(b"/stats");
    }
    let (status, _) = engine.status();
    let memory = engine.memory(false);
    let body = stats_snapshot_with_engine(&status, memory.as_ref(), counters, &engine.stats());
    router::send_value(200, &body)
}

fn gauge(out: &mut String, name: &str, kind: &str, help: &str, value: u64) {
    out.push_str(&format!(
        "# HELP tensorfold:{name} {help}\n# TYPE tensorfold:{name} {kind}\ntensorfold:{name} {value}\n"
    ));
}

/// Thin Prometheus 0.0.4 text renderer for the live counters; the full metrics module owns histograms and request families.
pub fn metrics_response(engine: &dyn EngineStatus, counters: &StatsCounters) -> Response {
    let (status, _) = engine.status();
    let memory = engine.memory(false);
    let mut out = String::new();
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
        counters.prompt,
    );
    if engine.info().prompt_cache {
        gauge(
            &mut out,
            "prompt_tokens_cached_total",
            "counter",
            "Prompt tokens of finished requests restored from kept prompt states.",
            counters.cached,
        );
    }
    gauge(
        &mut out,
        "generation_tokens_total",
        "counter",
        "Generated tokens of finished requests.",
        counters.generation,
    );
    gauge(
        &mut out,
        "mtp_drafted_total",
        "counter",
        "Draft tokens verified on finished requests.",
        counters.drafted,
    );
    gauge(
        &mut out,
        "mtp_accepted_total",
        "counter",
        "Draft tokens kept on finished requests.",
        counters.accepted,
    );
    gauge(
        &mut out,
        "decode_rounds_total",
        "counter",
        "Decode rounds used by finished requests.",
        counters.rounds,
    );
    if let Some(m) = memory {
        gauge(
            &mut out,
            "device_memory_bytes",
            "gauge",
            "Device memory the engine holds now: weights, caches and live streams; only where the backend counts it (CUDA).",
            m.active,
        );
        gauge(
            &mut out,
            "device_memory_peak_bytes",
            "gauge",
            "The most device memory the engine has held since start or the last /health?reset_peak=1.",
            m.peak,
        );
        gauge(
            &mut out,
            "pinned_memory_bytes",
            "gauge",
            "Pinned host memory the engine holds now: staging buffers and windows; only where the backend counts it (CUDA).",
            m.pinned,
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
    if let Some(p) = status.preemptions {
        gauge(
            &mut out,
            "preemptions_total",
            "counter",
            "Requests that had to give a lane up to a later one.",
            p,
        );
    }
    Response::new(200, out.into_bytes()).with_header(
        "Content-Type",
        "text/plain; version=0.0.4; charset=utf-8",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    struct FakeEngine {
        status: Status,
        memory: Option<Memory>,
        info: Info,
        stats: EngineStats,
    }

    impl FakeEngine {
        fn new() -> Self {
            Self {
                status: Status::default(),
                memory: None,
                info: Info::default(),
                stats: EngineStats::default(),
            }
        }
    }

    impl EngineStatus for FakeEngine {
        fn status(&self) -> (Status, Vec<u32>) {
            (self.status.clone(), Vec::new())
        }

        fn memory(&self, _reset_peak: bool) -> Option<Memory> {
            self.memory.clone()
        }

        fn info(&self) -> Info {
            self.info.clone()
        }

        fn stats(&self) -> EngineStats {
            self.stats
        }
    }

    fn float_value(v: &Value) -> Option<f64> {
        match v {
            Value::Float(f) => Some(*f),
            _ => None,
        }
    }

    fn int_text(v: &Value) -> Option<&[u8]> {
        match v {
            Value::Int(text) => Some(text),
            _ => None,
        }
    }

    fn config() -> ServerConfig {
        ServerConfig {
            served_name: "served".into(),
            model_ids: vec!["served".into(), "alias".into()],
            ..ServerConfig::default()
        }
    }

    #[test]
    fn health_open_names_model_identity_and_memory_while_keys_hide_it() {
        let mut engine = FakeEngine::new();
        engine.info = Info {
            lanes: 4,
            policy: "fifo".into(),
            ..Info::default()
        };
        engine.status = Status {
            running: 2,
            waiting: 1,
            decode_tokens_per_second: 142.24,
            prefill_tokens_per_second: 1210.44,
            ..Status::default()
        };
        engine.memory = Some(Memory {
            active: 5,
            cache: 2,
            peak: 9,
            pinned: 1,
            limit: Some(100),
        });
        let mut cfg = config();
        cfg.identity = Identity {
            version: "1.2.3".into(),
            backend: "cuda".into(),
            device: "".into(),
        };

        let open = health_response(false, &cfg, &engine, false);
        assert_eq!(open.status, 200);
        let body = String::from_utf8(open.body).unwrap();
        for want in [
            "\"status\": \"ok\"",
            "\"model\": \"served\"",
            "\"model_ids\": [\"served\", \"alias\"]",
            "\"max_batch_size\": 4",
            "\"policy\": \"fifo\"",
            "\"warming\": false",
            "\"active\": 5",
            "\"limit\": 100",
            "\"connections\": 3",
            "\"decode_tokens_per_second\": 142.2",
            "\"prefill_tokens_per_second\": 1210.4",
            "\"version\": \"1.2.3\"",
            "\"backend\": \"cuda\"",
        ] {
            assert!(body.contains(want), "missing {want} in {body}");
        }
        assert!(!body.contains("\"device\""));

        let hidden = health_response(true, &cfg, &engine, false);
        assert_eq!(hidden.status, 200);
        assert_eq!(hidden.body, b"{\"status\": \"ok\"}");
    }

    #[test]
    fn live_line_groups_thousands_and_pluralizes_connections() {
        let one = Status {
            running: 1,
            decode_tokens_per_second: 0.0,
            prefill_tokens_per_second: 0.0,
            ..Status::default()
        };
        assert_eq!(
            live_line(&one),
            "[tensorfold] 1 connection · decode 0 tok/s · prefill 0 tok/s"
        );
        let many = Status {
            running: 2,
            waiting: 1,
            decode_tokens_per_second: 142.2,
            prefill_tokens_per_second: 1210.4,
            ..Status::default()
        };
        assert_eq!(
            live_line(&many),
            "[tensorfold] 3 connections (1 waiting) · decode 142 tok/s · prefill 1,210 tok/s"
        );
    }

    #[test]
    fn commas_groups_every_three_digits() {
        assert_eq!(commas(0), "0");
        assert_eq!(commas(128), "128");
        assert_eq!(commas(1000), "1,000");
        assert_eq!(commas(2048), "2,048");
        assert_eq!(commas(1_234_567), "1,234,567");
    }

    #[test]
    fn round1_rounds_half_to_even() {
        assert_eq!(round1(2.25), 2.2);
        assert_eq!(round1(2.35), 2.4);
        assert_eq!(round1(0.15), 0.1);
        assert_eq!(round1(0.25), 0.2);
        assert_eq!(round1(1.25), 1.2);
        assert_eq!(round1(1.35), 1.4);
        assert_eq!(round1(142.24), 142.2);
        assert_eq!(round1(142.26), 142.3);
    }

    #[test]
    fn models_report_reasoning_only_when_thinking_is_exposed_and_context_when_known() {
        let mut engine = FakeEngine::new();
        engine.info = Info {
            context_window: 8192,
            ..Info::default()
        };
        let mut cfg = config();
        let plain = models_response(&cfg, &engine, 123);
        let body = String::from_utf8(plain.body).unwrap();
        assert!(body.contains("\"object\": \"list\""));
        assert!(body.contains("\"context_length\": 8192"));
        assert!(body.contains("\"max_model_len\": 8192"));
        assert!(body.contains("\"owned_by\": \"tensorfold\""));
        assert!(!body.contains("\"reasoning\""));

        cfg.enable_thinking = true;
        cfg.thinking_switch = true;
        cfg.effort_levels = vec!["low".into(), "high".into()];
        let thinking = models_response(&cfg, &engine, 123);
        let body = String::from_utf8(thinking.body).unwrap();
        assert!(body.contains("\"reasoning\""));
        assert!(body.contains("\"default_enabled\": true"));
        assert!(body.contains("\"supported_efforts\": [\"low\", \"high\", \"none\"]"));

        let bare = reasoning_value(true, true, None, &[] as &[String]);
        assert!(bare.get(b"supported_efforts").is_none());
        let with_default = reasoning_value(false, false, Some("low"), &["low".to_string()]);
        assert_eq!(
            with_default.get(b"default_effort").and_then(Value::as_str),
            Some(&b"low"[..])
        );
        assert_eq!(
            with_default
                .get(b"supported_efforts")
                .and_then(Value::as_array)
                .map(|items| items.len()),
            Some(1)
        );

        let unknown = model_value("m", &Info::default(), 0, None);
        assert!(unknown.get(b"context_length").is_none());
        assert!(unknown.get(b"max_model_len").is_none());
    }

    #[test]
    fn stats_snapshot_reports_fill_progress_known_and_unknown() {
        let counters = StatsCounters {
            prompt: 3,
            cached: 0,
            generation: 4,
            drafted: 5,
            accepted: 6,
            rounds: 7,
        };
        let filling = Status {
            fill_prompt_tokens: Some(900),
            fill_tokens_left: Some(300),
            fill_run: 2,
            ..Status::default()
        };
        let known = stats_snapshot(&filling, None, &counters);
        assert_eq!(
            known.get(b"fill_prompt_tokens").and_then(int_text),
            Some(&b"900"[..])
        );
        assert_eq!(
            known.get(b"fill_tokens_left").and_then(int_text),
            Some(&b"300"[..])
        );
        assert_eq!(
            known.get(b"fill_run").and_then(int_text),
            Some(&b"2"[..])
        );
        assert!(known.get(b"fill_unknown").is_none());
        assert_eq!(known.get(b"memory").and_then(Value::as_object).map(|o| o.len()), Some(0));

        let unknown = Status {
            fill_unknown: true,
            fill_run: 7,
            ..Status::default()
        };
        let value = stats_snapshot(&unknown, None, &counters);
        assert_eq!(
            value.get(b"fill_unknown").and_then(Value::as_bool),
            Some(true)
        );
        assert_eq!(
            value.get(b"fill_run").and_then(int_text),
            Some(&b"7"[..])
        );
        assert!(value.get(b"fill_prompt_tokens").is_none());

        let memory = Memory {
            active: 5,
            cache: 1,
            peak: 9,
            pinned: 2,
            limit: Some(100),
        };
        let with_memory = stats_snapshot(&Status::default(), Some(&memory), &counters);
        let mem = with_memory.get(b"memory").and_then(Value::as_object).unwrap();
        assert_eq!(mem.get(b"active").and_then(int_text), Some(&b"5"[..]));
        assert_eq!(mem.get(b"limit").and_then(int_text), Some(&b"100"[..]));
        assert_eq!(
            with_memory.get(b"decode_rounds_total").and_then(int_text),
            Some(&b"7"[..])
        );
    }

    #[test]
    fn stats_snapshot_reports_the_engine_counters_and_phases() {
        let counters = StatsCounters::default();
        let mut es = EngineStats::default();
        es.rounds = 4;
        es.rows = 10;
        es.forward_ns = 40_000_000;
        es.draft_passes = 2;
        es.draft_streams = 4;
        es.draft_pass_ns = 8_000_000;
        es.prefills = 1;
        es.prefill_ns = 15_000_000;
        es.phase_rounds = 4;
        es.round_phases[7] = 12.5; // moe
        es.prefill_phase_rounds = 1;
        es.prefill_phases[2] = 3.25; // engram
        let v = stats_snapshot_with_engine(&Status::default(), None, &counters, &es);
        let engine = v.get(b"engine").and_then(Value::as_object).unwrap();
        assert_eq!(engine.get(b"rounds").and_then(int_text), Some(&b"4"[..]));
        assert_eq!(engine.get(b"rows").and_then(int_text), Some(&b"10"[..]));
        assert_eq!(engine.get(b"rows_per_round").and_then(float_value), Some(2.5));
        assert_eq!(engine.get(b"forward_ms").and_then(float_value), Some(40.0));
        assert_eq!(engine.get(b"draft_streams_per_pass").and_then(float_value), Some(2.0));
        assert_eq!(engine.get(b"prefill_ms").and_then(float_value), Some(15.0));
        let phases = engine.get(b"phases").and_then(Value::as_object).unwrap();
        assert_eq!(phases.get(b"moe").and_then(float_value), Some(12.5));
        assert!(phases.get(b"start").is_none());
        let prefill = engine.get(b"prefill_phases").and_then(Value::as_object).unwrap();
        assert_eq!(prefill.get(b"engram").and_then(float_value), Some(3.25));

        // Without the phase timer the phase fields are absent; an engine that counts nothing reports zeros.
        let plain = stats_snapshot(&Status::default(), None, &counters);
        let e2 = plain.get(b"engine").and_then(Value::as_object).unwrap();
        assert_eq!(e2.get(b"rounds").and_then(int_text), Some(&b"0"[..]));
        assert!(e2.get(b"phases").is_none());
        assert!(e2.get(b"phase_rounds").is_none());
        assert!(e2.get(b"prefill_phases").is_none());

        // The /stats route carries the engine's stats through.
        let mut engine = FakeEngine::new();
        engine.stats = es;
        let mut cfg = config();
        cfg.dashboard = true;
        let shown = stats_response(&cfg, &engine, &counters);
        let body = String::from_utf8(shown.body).unwrap();
        assert!(body.contains("\"engine\": {"));
        assert!(body.contains("\"moe\": 12.5"));
    }

    #[test]
    fn stats_route_is_gated_by_dashboard() {
        let engine = FakeEngine::new();
        let counters = StatsCounters::default();
        let mut cfg = config();
        let hidden = stats_response(&cfg, &engine, &counters);
        assert_eq!(hidden.status, 404);
        assert_eq!(
            String::from_utf8(hidden.body).unwrap(),
            "{\"error\": {\"message\": \"unknown path /stats\"}}"
        );
        cfg.dashboard = true;
        let shown = stats_response(&cfg, &engine, &counters);
        assert_eq!(shown.status, 200);
        let body = String::from_utf8(shown.body).unwrap();
        assert!(body.contains("\"running\": 0"));
        assert!(body.contains("\"memory\": {}"));
    }

    #[test]
    fn metrics_render_prometheus_text_with_memory_gauges() {
        let mut engine = FakeEngine::new();
        engine.status = Status {
            running: 1,
            waiting: 2,
            generation_tokens: 3,
            ..Status::default()
        };
        engine.memory = Some(Memory {
            active: 7,
            peak: 8,
            pinned: 9,
            ..Memory::default()
        });
        let counters = StatsCounters {
            prompt: 10,
            cached: 0,
            generation: 11,
            drafted: 12,
            accepted: 13,
            rounds: 14,
        };
        let response = metrics_response(&engine, &counters);
        assert_eq!(response.status, 200);
        assert_eq!(
            response.header("Content-Type"),
            Some("text/plain; version=0.0.4; charset=utf-8")
        );
        let body = String::from_utf8(response.body).unwrap();
        for want in [
            "tensorfold:requests_running 1\n",
            "tensorfold:requests_waiting 2\n",
            "tensorfold:generation_tokens_running 3\n",
            "tensorfold:prompt_tokens_total 10\n",
            "tensorfold:generation_tokens_total 11\n",
            "tensorfold:mtp_drafted_total 12\n",
            "tensorfold:mtp_accepted_total 13\n",
            "tensorfold:decode_rounds_total 14\n",
            "tensorfold:device_memory_bytes 7\n",
            "tensorfold:device_memory_peak_bytes 8\n",
            "tensorfold:pinned_memory_bytes 9\n",
            "tensorfold:num_requests_running 1\n",
            "tensorfold:num_requests_waiting 2\n",
        ] {
            assert!(body.contains(want), "missing {want} in {body}");
        }
    }
}
