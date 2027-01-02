//! `tensorfold-native`: `serve MODEL [flags]` with no Python — the DeepSeek-V4.1 lane engine behind the
//! OpenAI-compatible HTTP API. Port of the native server wiring (`native.zig`, `serve.zig`, `server_main.zig`).

use std::ffi::c_void;
use std::io::Write as _;
use std::net::TcpListener;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use tf_engine_host::native::{self, Loaded, Options as NativeOptions};
use tf_lane_host::engine_api as api;
use tf_lane_host::lane_host::LaneHost;
use tf_json::{Object, Value};
use tf_lanes::backend::WallClock;
use tf_lanes::config::{Config as LaneConfig, ConfigError};
use tf_lanes::engine::Engine as LaneCore;
use tf_lanes::prompt_cache::{Rules as CacheRules, Store as CacheStore, Warm};
use tf_server::api_server::ApiServer;
use tf_server::backend::{Delta, Engine as ServerEngine, Reply, ServerBackend, ToolCall};
use tf_server::errors::{Cx, Kind};
use tf_server::identity::Identity;
use tf_server::key_store::Store as KeyStore;
use tf_server::metrics::Metrics;
use tf_server::status_routes::{
    EngineStats as StatusEngineStats, EngineStatus, Info as StatusInfo, Memory as StatusMemory,
    ServerConfig, Status as ServerStatus,
};
use tf_server::token_routes::{TokenizeError, Tokenizer as TokenizerTrait};
use tf_server::{serve_connection_with, Request, Response};
use tf_template::{self as template, Problem};

static STOP: AtomicBool = AtomicBool::new(false);
static NEXT_JOB: AtomicU64 = AtomicU64::new(1);

/// Any panic in any thread kills the process: a dead engine thread or listener must not leave a
/// process that holds the GPU and answers nothing (the wrapper restarts it).
fn install_panic_hook() {
    std::panic::set_hook(Box::new(|info| {
        let thread = std::thread::current();
        let name = thread.name().unwrap_or("<unnamed>");
        let msg = info
            .payload()
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| info.payload().downcast_ref::<String>().map(|s| s.as_str()))
            .unwrap_or("<non-string panic>");
        let loc = info
            .location()
            .map(|l| format!("{}:{}:{}", l.file(), l.line(), l.column()))
            .unwrap_or_default();
        eprintln!("tensorfold-native: panic in thread '{name}' at {loc}: {msg}");
        let _ = std::io::stderr().flush();
        std::process::abort();
    }));
}

/// Teardown can block on a peer that is gone (NCCL destroy, the engine thread's join): a process
/// that closed its listener but never exits is a zombie holding the GPU. Bound it.
fn arm_teardown_watchdog(secs: u64) {
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_secs(secs));
        eprintln!("tensorfold-native: teardown did not finish in {secs} s; exiting");
        let _ = std::io::stderr().flush();
        std::process::exit(0);
    });
}

/// Fault injection for the watchdog tests: `TF_DS_FAULT=panic` panics in a background thread after
/// 5 s (the panic hook must abort the process); `TF_DS_FAULT=teardown` hangs the teardown after
/// the listener closes (the teardown watchdog must exit the process).
fn arm_fault() {
    if std::env::var("TF_DS_FAULT").ok().as_deref() == Some("panic") {
        std::thread::spawn(|| {
            std::thread::sleep(Duration::from_secs(5));
            panic!("injected fault: background thread panic");
        });
    }
}

extern "C" fn on_signal(_: libc::c_int) {
    STOP.store(true, Ordering::Release);
}

fn install_signals() {
    let handler: extern "C" fn(libc::c_int) = on_signal;
    unsafe {
        libc::signal(libc::SIGTERM, handler as usize);
        libc::signal(libc::SIGINT, handler as usize);
        libc::signal(libc::SIGPIPE, libc::SIG_IGN);
    }
}

/// The tokenizer behind the server's `Tokenizer` trait.
struct Tok(tf_tokenizer::Tokenizer);

impl TokenizerTrait for Tok {
    fn encode(&self, text: &[u8], _special: bool) -> Result<Vec<u32>, TokenizeError> {
        Ok(self.0.encode_alloc(text))
    }

    fn decode(&self, ids: &[u32]) -> Result<Vec<u8>, TokenizeError> {
        Ok(self.0.decode_alloc(ids))
    }

    fn token_string(&self, id: u32) -> Result<Vec<u8>, TokenizeError> {
        Ok(self.0.token_string(id).as_bytes().to_vec())
    }

    fn vocab_size(&self) -> u32 {
        self.0.vocab_size()
    }
}

struct CollectorState {
    tokens: Vec<u32>,
    prefilled: u32,
    /// When the engine reported the prompt pass finished.
    prefilled_at: Option<Instant>,
    /// When the first generated tokens arrived.
    first_token: Option<Instant>,
    /// When the last generated tokens arrived.
    last_token: Option<Instant>,
    finished: Option<(api::Reason, String, api::Stats)>,
    /// When the engine reported the reply finished.
    finished_at: Option<Instant>,
}

struct Collector {
    mu: Mutex<CollectorState>,
    cv: Condvar,
}

fn sink_event(ctx: *mut c_void, _id: api::Id, ev: *const api::Event<'_>) {
    // SAFETY: ctx is the Collector passed in Sink; it lives until `complete` returns (after Finished).
    let c = unsafe { &*(ctx as *const Collector) };
    // SAFETY: the event is valid for the duration of the call.
    let ev = unsafe { &*ev };
    match ev {
        api::Event::Tokens(tokens) => {
            let now = Instant::now();
            let mut st = c.mu.lock().unwrap_or_else(|e| e.into_inner());
            if st.first_token.is_none() {
                st.first_token = Some(now);
            }
            st.last_token = Some(now);
            st.tokens.extend_from_slice(tokens);
            c.cv.notify_all();
        }
        api::Event::Prefilled(n) => {
            let mut st = c.mu.lock().unwrap_or_else(|e| e.into_inner());
            st.prefilled = *n;
            st.prefilled_at = Some(Instant::now());
        }
        api::Event::Finished {
            reason,
            stats,
            message,
        } => {
            let mut st = c.mu.lock().unwrap_or_else(|e| e.into_inner());
            st.finished = Some((*reason, message.to_string(), stats.clone()));
            st.finished_at = Some(Instant::now());
            c.cv.notify_all();
        }
        _ => {}
    }
}

/// The served engine: the lane host's queue, the tokenizer and the template.
struct LaneEngine {
    host: Box<LaneHost>,
    core: Option<Box<LaneCore>>,
    store: Option<Box<CacheStore>>,
    loaded: Option<Loaded>,
    api: api::Engine,
    tok: Tok,
    info: api::Info,
    thinking: bool,
    max_tokens: u32,
    temperature: f64,
    top_p: f64,
    top_k: u32,
    min_p: f64,
    drafts: bool,
}

// SAFETY: the lane host's own thread owns the lane core and every `api::Engine` method takes the host's
// lock (submit/cancel/status/memory); the tokenizer, template and info are read-only after open.
// Concurrent `complete` calls submit independent jobs that the lane host serves as separate streams.
unsafe impl Send for LaneEngine {}
unsafe impl Sync for LaneEngine {}

impl Drop for LaneEngine {
    fn drop(&mut self) {
        self.host.stop();
        drop(self.store.take());
        drop(self.core.take());
        if let Some(loaded) = self.loaded.take() {
            loaded.deinit();
        }
    }
}

impl EngineStatus for LaneEngine {
    fn status(&self) -> (ServerStatus, Vec<u32>) {
        let mut st = api::Status::default();
        let mut stream_tokens = vec![0u32; 64];
        self.api.status(&mut st, &mut stream_tokens);
        stream_tokens.truncate(st.streams.min(stream_tokens.len()));
        let out = ServerStatus {
            running: st.running as u64,
            waiting: st.waiting as u64,
            generation_tokens: st.generation_tokens,
            decode_tokens_per_second: st.decode_tokens_per_second,
            prefill_tokens_per_second: st.prefill_tokens_per_second,
            streams: st.streams as u32,
            fill_prompt_tokens: st.fill_prompt_tokens.map(|v| v as u64),
            fill_tokens_left: st.fill_tokens_left.map(|v| v as u64),
            fill_run: st.fill_run,
            fill_unknown: st.fill_unknown,
            preemptions: st.preemptions,
            warming: st.warming,
        };
        (out, stream_tokens)
    }

    fn memory(&self, reset_peak: bool) -> Option<StatusMemory> {
        self.api.memory(reset_peak).map(|m| StatusMemory {
            active: m.active,
            cache: m.cache,
            peak: m.peak,
            pinned: m.pinned,
            limit: m.limit,
        })
    }

    fn info(&self) -> StatusInfo {
        StatusInfo {
            context_window: self.info.context_window,
            lanes: self.info.lanes,
            policy: self.info.policy.clone(),
            vision: self.info.vision.is_some() || self.info.lane_vision.is_some(),
            prompt_cache: self.info.prompt_cache,
        }
    }

    fn stats(&self) -> StatusEngineStats {
        let s = self.api.stats();
        StatusEngineStats {
            rounds: s.rounds,
            rows: s.rows,
            forward_ns: s.forward_ns,
            send_ns: s.send_ns,
            logits_ns: s.logits_ns,
            sample_ns: s.sample_ns,
            draft_passes: s.draft_passes,
            draft_streams: s.draft_streams,
            draft_pass_ns: s.draft_pass_ns,
            prefills: s.prefills,
            prefill_ns: s.prefill_ns,
            phase_rounds: s.phase_rounds,
            prefill_phase_rounds: s.prefill_phase_rounds,
            round_phases: s.round_phases,
            prefill_phases: s.prefill_phases,
        }
    }
}

/// The reply's text is decoded without its closing end-of-sequence tokens (the model's eos ends the reply but is
/// not part of it); the usage count still counts them, as the engine's tokens do.
fn strip_trailing_eos(tokens: &[u32], eos: u32) -> &[u32] {
    let mut end = tokens.len();
    while end > 0 && tokens[end - 1] == eos {
        end -= 1;
    }
    &tokens[..end]
}

fn find_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    hay.windows(needle.len()).position(|w| w == needle)
}

fn field_f64(fields: &Value, key: &[u8]) -> Option<f64> {
    match fields.get(key)? {
        Value::Float(f) => Some(*f),
        Value::Int(t) | Value::NumberString(t) => std::str::from_utf8(t).ok()?.parse().ok(),
        _ => None,
    }
}

impl LaneEngine {
    /// Renders `messages` with the given thinking switch (the server's default or the request's).
    fn render_messages_with(
        &self,
        messages: &Value,
        add_generation_prompt: bool,
        thinking: bool,
        tools: &[Value],
        image: Option<template::ImageHook<'_>>,
    ) -> Result<Vec<u32>, Cx> {
        let mut problem = Problem::default();
        let mut o = template::Options::new();
        o.thinking = thinking;
        o.add_generation_prompt = add_generation_prompt;
        o.tools = tools;
        o.image = image;
        let text = template::render(messages, &o, &mut problem)
            .map_err(|_| Cx::refuse(problem.message))?;
        Ok(self.tok.0.encode_alloc(&text))
    }
}

/// FNV-1a 32: an image payload's digest for the prompt cache key (its rows are keyed by content).
fn fnv1a32(bytes: &[u8]) -> u32 {
    let mut h = 0x811c_9dc5u32;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(0x0100_0193);
    }
    h
}

/// The reply's text as tokens arrive: with thinking on, the bytes before `THINK_END` are reasoning
/// and the rest (after an optional leading newline) is content.
struct StreamText {
    thinking: bool,
    /// Bytes already emitted (reasoning, then content).
    emitted: usize,
    /// Byte index of `THINK_END` in the decoded text, once seen.
    marker: Option<usize>,
    /// Byte index where content starts, once the marker and its newline are passed.
    content_at: Option<usize>,
}

impl StreamText {
    fn new(thinking: bool) -> Self {
        Self {
            thinking,
            emitted: 0,
            marker: None,
            content_at: None,
        }
    }

    fn advance(&mut self, bytes: &[u8], emit: &mut dyn FnMut(Delta)) {
        if !self.thinking {
            if bytes.len() > self.emitted {
                emit(Delta::Content(bytes[self.emitted..].to_vec()));
                self.emitted = bytes.len();
            }
            return;
        }
        let marker = template::constants::THINK_END;
        if self.marker.is_none() {
            self.marker = find_subslice(bytes, marker);
        }
        match self.marker {
            Some(pos) => {
                if self.emitted < pos {
                    emit(Delta::Reasoning(bytes[self.emitted..pos].to_vec()));
                    self.emitted = pos;
                }
                if self.content_at.is_none() && bytes.len() > pos + marker.len() {
                    let mut start = pos + marker.len();
                    if bytes[start] == b'\n' {
                        start += 1;
                    }
                    self.content_at = Some(start);
                    self.emitted = self.emitted.max(start);
                }
                if let Some(start) = self.content_at {
                    let from = self.emitted.max(start);
                    if bytes.len() > from {
                        emit(Delta::Content(bytes[from..].to_vec()));
                        self.emitted = bytes.len();
                    }
                }
            }
            None => {
                // Hold back a possible partial marker at the tail.
                let safe = bytes.len().saturating_sub(marker.len().saturating_sub(1));
                if safe > self.emitted {
                    emit(Delta::Reasoning(bytes[self.emitted..safe].to_vec()));
                    self.emitted = safe;
                }
            }
        }
    }

    /// Emits what is left once the reply has ended: a held-back marker prefix stays reasoning.
    fn finish(&mut self, bytes: &[u8], emit: &mut dyn FnMut(Delta)) {
        self.advance(bytes, emit);
        if self.thinking && self.marker.is_none() && bytes.len() > self.emitted {
            emit(Delta::Reasoning(bytes[self.emitted..].to_vec()));
            self.emitted = bytes.len();
        }
    }
}

impl ServerEngine for LaneEngine {
    fn tokenizer(&self) -> &dyn TokenizerTrait {
        &self.tok
    }

    fn render_messages(
        &self,
        messages: &Value,
        add_generation_prompt: bool,
    ) -> Result<Vec<u32>, Cx> {
        self.render_messages_with(messages, add_generation_prompt, self.thinking, &[], None)
    }

    fn complete(
        &self,
        input: &tf_server::openai_plan::ChatInput,
        _stream: bool,
        emit: &mut dyn FnMut(Delta),
    ) -> Result<Reply, Cx> {
        let received = Instant::now();
        let thinking = match input.fields.get(b"enable_thinking") {
            Some(Value::Bool(on)) => *on,
            _ => self.thinking,
        };
        let tools = if input.tools.is_empty() {
            None
        } else {
            Some(tf_tools::Tools::init(&input.tools))
        };
        let tool_ids = tf_tools::IdSource::counted();
        let image_urls = tf_server::openai::chat_input::image_parts(&input.messages);
        let lane_vision = self.info.lane_vision;
        if !image_urls.is_empty() && lane_vision.is_none() {
            return Err(Cx::refuse(
                "this build serves text only: image input is not available",
            ));
        }
        let mut lane_images: Vec<api::LaneImage> = Vec::new();
        let mut cache_key: Vec<u32> = Vec::new();
        let prompt: Vec<u32> = match &input.prompt {
            Some(tf_server::openai_plan::Prompt::Ids(ids)) => ids.clone(),
            Some(tf_server::openai_plan::Prompt::Text(text)) => self.tok.0.encode_alloc(text),
            None if image_urls.is_empty() => {
                self.render_messages_with(&input.messages, true, thinking, &input.tools, None)?
            }
            None => {
                let lv = lane_vision.ok_or_else(|| {
                    Cx::refuse("this build serves text only: image input is not available")
                })?;
                let placeholder = lv.placeholder;
                let hook = move |_part: &Value| -> Vec<u8> { placeholder.as_bytes().to_vec() };
                let ids = self.render_messages_with(
                    &input.messages,
                    true,
                    thinking,
                    &input.tools,
                    Some(&hook),
                )?;
                let mut prepared = Vec::with_capacity(image_urls.len());
                for url in &image_urls {
                    if url.is_empty() {
                        return Err(Cx::refuse("an image part has no image_url.url"));
                    }
                    let bytes = tf_server::openai::chat_input::decode_data_url(url).ok_or_else(
                        || Cx::refuse("image_url must be a data: URL with base64 content"),
                    )?;
                    let mut problem: &'static str = "";
                    match (lv.prepare)(lv.ctx, &bytes, &mut problem) {
                        Ok(p) => prepared.push(p),
                        Err(_) if problem.is_empty() => return Err(Cx::refuse("bad image")),
                        Err(_) => return Err(Cx::refuse(problem)),
                    }
                }
                let mut expanded = Vec::with_capacity(ids.len() + 1024);
                let mut next = 0usize;
                for &t in &ids {
                    if t == lv.token && next < prepared.len() {
                        let p = &prepared[next];
                        if p.tokens == 0 {
                            return Err(Cx::refuse("the image prepared to an empty span"));
                        }
                        lane_images.push(api::LaneImage {
                            at: expanded.len() as u32,
                            tokens: p.tokens,
                            bytes: p.payload.clone(),
                            rows: false,
                        });
                        expanded.extend(std::iter::repeat(lv.token).take(p.tokens as usize));
                        next += 1;
                    } else {
                        expanded.push(t);
                    }
                }
                if next != prepared.len() {
                    return Err(Cx::refuse(
                        "the prompt's image placeholders do not match its image parts",
                    ));
                }
                // Each image's span in the cache key is spelled by the image's digest (different images never
                // share cached rows).
                cache_key = expanded.clone();
                for (img, p) in lane_images.iter().zip(&prepared) {
                    let digest = fnv1a32(&p.payload) | 1;
                    let at = img.at as usize;
                    for (i, pos) in (at..at + img.tokens as usize).enumerate() {
                        cache_key[pos] = digest.wrapping_add(i as u32);
                    }
                }
                expanded
            }
        };
        if prompt.is_empty() {
            return Err(Cx::refuse("the prompt is empty"));
        }
        let max_tokens = match input.max_tokens {
            Some(n) if n > 0 => n as u32,
            Some(_) => return Err(Cx::refuse("max_tokens must be at least 1")),
            None => self.max_tokens,
        };
        let temperature = if input.temperature.is_finite() {
            input.temperature.max(0.0)
        } else {
            self.temperature
        };
        let top_p = field_f64(&input.fields, b"top_p").unwrap_or(self.top_p);
        let top_k = field_f64(&input.fields, b"top_k")
            .map(|v| v.max(0.0) as u32)
            .unwrap_or(self.top_k);
        let min_p = field_f64(&input.fields, b"min_p").unwrap_or(self.min_p);
        let seed = field_f64(&input.fields, b"seed")
            .map(|v| v.max(0.0) as u64)
            .unwrap_or_else(|| {
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_nanos() as u64)
                    .unwrap_or(0)
            });
        let sampling = api::Sampling {
            seed,
            temperature,
            top_k,
            top_p,
            min_p,
        };
        let eos_id = std::str::from_utf8(template::constants::EOS)
            .ok()
            .and_then(|s| self.tok.0.token_id(s))
            .unwrap_or(0);
        let think_close = std::str::from_utf8(template::constants::THINK_END)
            .ok()
            .and_then(|s| self.tok.0.token_id(s))
            .into_iter()
            .collect::<Vec<u32>>();
        let eos = [eos_id];
        let request = api::Request {
            prompt: &prompt,
            lane_images: &lane_images,
            cache_key: &cache_key,
            max_tokens,
            sampling: Some(sampling),
            eos: &eos,
            drafts: self.drafts,
            born: prompt.len() as u32,
            history_len: prompt.len() as u32,
            think_close: &think_close,
            think_end: think_close.first().copied(),
            ..api::Request::default()
        };
        let collector = Arc::new(Collector {
            mu: Mutex::new(CollectorState {
                tokens: Vec::new(),
                prefilled: 0,
                prefilled_at: None,
                first_token: None,
                last_token: None,
                finished: None,
                finished_at: None,
            }),
            cv: Condvar::new(),
        });
        let sink = api::Sink {
            ctx: Arc::as_ptr(&collector) as *mut c_void,
            event: sink_event,
        };
        let id = NEXT_JOB.fetch_add(1, Ordering::Relaxed);
        self.api
            .submit(id, &request as *const api::Request<'_>, sink)
            .map_err(|e| Cx::new(Kind::Capacity, e.to_string()))?;
        let mut stream_text = StreamText::new(thinking);
        let mut tool_stream = tools.as_ref().map(|t| {
            tf_tools::Stream::new(thinking, t.clone(), tf_tools::IdSource::counted())
        });
        let mut detok = tf_tokenizer::Detokenizer::new();
        let mut text: Vec<u8> = Vec::new();
        let mut consumed = 0usize;
        let (
            reason,
            message,
            stats,
            tokens,
            prefilled,
            prefilled_at,
            first_token,
            last_token,
            finished_at,
        ) = loop {
            let (batch, finished) = {
                let mut st = collector.mu.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if st.tokens.len() > consumed || st.finished.is_some() {
                        break (st.tokens[consumed..].to_vec(), st.finished.is_some());
                    }
                    let (guard, timeout) = collector
                        .cv
                        .wait_timeout(st, Duration::from_secs(600))
                        .unwrap_or_else(|e| e.into_inner());
                    st = guard;
                    if timeout.timed_out() {
                        self.api.cancel(id);
                        return Err(Cx::new(Kind::Server, "the request timed out"));
                    }
                }
            };
            if !batch.is_empty() {
                consumed += batch.len();
                for tok in batch {
                    if tok != eos_id {
                        detok.push(&self.tok.0, tok, &mut text);
                    }
                }
                if let Some(ts) = tool_stream.as_mut() {
                    let mut out: Vec<tf_tools::Delta> = Vec::new();
                    ts.feed(&text, false, &mut out);
                    for d in out {
                        match d {
                            tf_tools::Delta::Reasoning(b) => emit(Delta::Reasoning(b)),
                            tf_tools::Delta::Content(b) => emit(Delta::Content(b)),
                            tf_tools::Delta::Call { index, id, name } => {
                                emit(Delta::ToolCall { index, id, name })
                            }
                            tf_tools::Delta::Arguments { index, text } => {
                                emit(Delta::Arguments { index, text })
                            }
                        }
                    }
                } else {
                    stream_text.advance(&text, emit);
                }
            }
            if finished {
                detok.flush(&mut text);
                if let Some(ts) = tool_stream.as_mut() {
                    let mut out: Vec<tf_tools::Delta> = Vec::new();
                    ts.feed(&text, true, &mut out);
                    for d in out {
                        match d {
                            tf_tools::Delta::Reasoning(b) => emit(Delta::Reasoning(b)),
                            tf_tools::Delta::Content(b) => emit(Delta::Content(b)),
                            tf_tools::Delta::Call { index, id, name } => {
                                emit(Delta::ToolCall { index, id, name })
                            }
                            tf_tools::Delta::Arguments { index, text } => {
                                emit(Delta::Arguments { index, text })
                            }
                        }
                    }
                } else {
                    stream_text.finish(&text, emit);
                }
                let mut st = collector.mu.lock().unwrap_or_else(|e| e.into_inner());
                let (reason, message, stats) =
                    st.finished.take().expect("the finished event was recorded");
                break (
                    reason,
                    message,
                    stats,
                    std::mem::take(&mut st.tokens),
                    st.prefilled,
                    st.prefilled_at,
                    st.first_token,
                    st.last_token,
                    st.finished_at,
                );
            }
        };
        if reason == api::Reason::Failed {
            let message = if message.is_empty() {
                "the reply failed".to_string()
            } else {
                message
            };
            return Err(Cx::new(Kind::Server, message));
        }
        let bytes = self.tok.0.decode_alloc(strip_trailing_eos(&tokens, eos_id));
        let (content, reasoning, tool_calls) = if let Some(t) = &tools {
            let parsed = tf_tools::parse(&bytes, thinking, t, &tool_ids);
            let calls = parsed
                .calls
                .iter()
                .map(|c| ToolCall {
                    id: c.id.clone(),
                    name: c.name.clone(),
                    arguments: c.arguments(),
                })
                .collect();
            (parsed.content, parsed.reasoning, calls)
        } else {
            let (content, reasoning) = if thinking {
                match find_subslice(&bytes, template::constants::THINK_END) {
                    Some(pos) => {
                        let mut content = bytes[pos + template::constants::THINK_END.len()..].to_vec();
                        if content.first() == Some(&b'\n') {
                            content.remove(0);
                        }
                        (content, bytes[..pos].to_vec())
                    }
                    None => (Vec::new(), bytes),
                }
            } else {
                (bytes, Vec::new())
            };
            (content, reasoning, Vec::new())
        };
        let finish_reason = match reason {
            api::Reason::Length => "length",
            _ => "stop",
        }
        .to_string();
        let finished = finished_at.unwrap_or_else(Instant::now);
        let ttft_seconds = first_token.map(|t| t.duration_since(received).as_secs_f64().max(0.0));
        let decode_seconds = first_token.map(|t| finished.duration_since(t).as_secs_f64().max(0.0));
        let latency_seconds = finished.duration_since(received).as_secs_f64().max(0.0);
        let prefill_seconds = stats.prefill_seconds;
        let tpot_seconds = match (first_token, last_token) {
            (Some(first), Some(last)) if tokens.len() >= 2 => Some(
                last.duration_since(first).as_secs_f64().max(0.0) / (tokens.len() - 1) as f64,
            ),
            _ => None,
        };
        let decode_s = prefilled_at
            .map(|p| finished.duration_since(p).as_secs_f64().max(0.0))
            .unwrap_or(0.0);
        let decode_tokens = tokens.len().saturating_sub(1);
        let tokens_per_second = if decode_s > 0.0 {
            decode_tokens as f64 / decode_s
        } else {
            0.0
        };

        let mut runtime = Object::new();
        runtime.insert_static(b"enable_thinking", Value::Bool(thinking));
        runtime.insert_static(
            b"reasoning_effort",
            if thinking {
                Value::Null
            } else {
                json_str("none")
            },
        );
        runtime.insert_static(b"engine", json_str(&self.info.name));
        runtime.insert_static(
            b"tokens_per_second",
            Value::Float(tokens_per_second),
        );
        runtime.insert_static(b"seconds", Value::Float(decode_s));
        runtime.insert_static(
            b"prefill_seconds",
            prefill_seconds.map(Value::Float).unwrap_or(Value::Null),
        );
        runtime.insert_static(
            b"prefill_widths",
            Value::Array(
                stats
                    .prefill_widths
                    .iter()
                    .map(|&w| json_int(w as u64))
                    .collect(),
            ),
        );
        runtime.insert_static(
            b"prefill_raised",
            Value::Array(stats.prefill_raised.iter().map(|&b| Value::Bool(b)).collect()),
        );
        runtime.insert_static(
            b"time_to_first_token",
            ttft_seconds.map(Value::Float).unwrap_or(Value::Null),
        );
        runtime.insert_static(b"sampling", json_str("exact"));
        runtime.insert_static(b"drafts", Value::Bool(self.drafts));
        runtime.insert_static(
            b"token_sha",
            json_str(&tf_server::token_routes::token_sha(&tokens)),
        );
        runtime.insert_static(b"min_rows", json_int(stats.min_rows as u64));
        if let Some(period) = stats.loop_period {
            let mut loop_field = Object::new();
            loop_field.insert_static(b"period", json_int(period as u64));
            runtime.insert_static(b"loop", Value::Object(loop_field));
        }

        let mut speculative = Object::new();
        speculative.insert_static(b"rounds", json_int(stats.rounds));
        speculative.insert_static(b"drafted", json_int(stats.drafted));
        speculative.insert_static(b"accepted", json_int(stats.accepted));
        speculative.insert_static(
            b"acceptance_rate",
            Value::Float(if stats.drafted > 0 {
                stats.accepted as f64 / stats.drafted as f64
            } else {
                0.0
            }),
        );
        speculative.insert_static(
            b"tokens_per_round",
            Value::Float(if stats.rounds > 0 {
                tokens.len() as f64 / stats.rounds as f64
            } else {
                0.0
            }),
        );
        if !stats.telemetry_json.is_empty() {
            if let Ok(v) = tf_json::parse(&stats.telemetry_json) {
                speculative.insert_static(b"proposer", v);
            }
        }

        let depths: Vec<tf_server::metrics::Depth> = stats
            .depths
            .iter()
            .map(|d| tf_server::metrics::Depth {
                drafted: d.drafted as u64,
                reached: d.reached as u64,
                kept: d.kept as u64,
            })
            .collect();

        Ok(Reply {
            content,
            reasoning,
            finish_reason,
            prompt_tokens: prompt.len() as u64,
            completion_tokens: tokens.len() as u64,
            cached_tokens: prefilled as u64,
            reasoning_tokens: 0,
            stop_sequence: None,
            runtime: Some(Value::Object(runtime)),
            speculative: Some(Value::Object(speculative)),
            ttft_seconds,
            decode_seconds,
            prefill_seconds,
            latency_seconds,
            tpot_seconds,
            drafted: stats.drafted,
            accepted: stats.accepted,
            rounds: stats.rounds,
            depths,
            tool_calls,
        })
    }
}

fn json_int(n: u64) -> Value {
    Value::Int(n.to_string().into_bytes())
}

fn json_str(s: &str) -> Value {
    Value::String(s.as_bytes().to_vec())
}

fn usage() {
    eprintln!(
        "usage: tensorfold-native serve MODEL [--host HOST] [--port PORT] [--name NAME]\n\
         \x20 [--api-key KEY]... [--api-key-file FILE] [--context N] [--max-tokens N]\n\
         \x20 [--temperature F] [--top-p F] [--top-k N] [--min-p F] [--no-thinking]\n\
         \x20 [--no-drafts] [--parallel N] [--keep-warm SECONDS] [--prompt-cache-gib G] [--device N]\n\
         \x20 tensorfold-native follow MODEL [KIT] [--context N] [--no-drafts] [--streams N]\n\
         \x20 [--round-rows N] [--pool N] [--device N]\n\
         \x20 tensorfold-native prepare MODEL --out DIR [--rank R] [--world W] [--parity]\n\
         \x20 [--no-dspark] [--kit SRC_KIT] [--rope-bin FILE] [--context N] [--rope-rows N]\n\
         \x20 tensorfold-native pack-engram MODEL --out DIR [--rank R] [--world W] [--chunk N]\n\
         \x20 tensorfold-native --version"
    );
}

struct Args {
    model: String,
    host: String,
    port: u16,
    name: String,
    api_keys: Vec<String>,
    api_key_file: Option<String>,
    context: usize,
    max_tokens: u32,
    temperature: f64,
    top_p: f64,
    top_k: u32,
    min_p: f64,
    thinking: bool,
    drafts: bool,
    parallel: usize,
    keep_warm: u64,
    prompt_cache_gib: u64,
    device: i32,
}

fn parse_args(args: &[String]) -> Result<Args, String> {
    let model = args
        .first()
        .cloned()
        .ok_or_else(|| "serve: MODEL required".to_string())?;
    let mut out = Args {
        model,
        host: "127.0.0.1".to_string(),
        port: 8000,
        name: "deepseek-v41".to_string(),
        api_keys: Vec::new(),
        api_key_file: None,
        context: native::DEFAULT_CONTEXT as usize,
        max_tokens: 4096,
        temperature: 1.0,
        top_p: 0.95,
        top_k: 20,
        min_p: 0.0,
        thinking: true,
        drafts: true,
        parallel: native::MAX_STREAMS_DEFAULT,
        keep_warm: 0,
        prompt_cache_gib: 8,
        device: 0,
    };
    let mut i = 1;
    let next = |i: &mut usize, args: &[String], flag: &str| -> Result<String, String> {
        *i += 1;
        args.get(*i)
            .cloned()
            .ok_or_else(|| format!("{flag} needs a value"))
    };
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--host" => out.host = next(&mut i, args, flag)?,
            "--port" => out.port = next(&mut i, args, flag)?.parse().map_err(|_| "bad --port")?,
            "--name" => out.name = next(&mut i, args, flag)?,
            "--api-key" => out.api_keys.push(next(&mut i, args, flag)?),
            "--api-key-file" => out.api_key_file = Some(next(&mut i, args, flag)?),
            "--context" => out.context = next(&mut i, args, flag)?.parse().map_err(|_| "bad --context")?,
            "--max-tokens" => out.max_tokens = next(&mut i, args, flag)?.parse().map_err(|_| "bad --max-tokens")?,
            "--temperature" => out.temperature = next(&mut i, args, flag)?.parse().map_err(|_| "bad --temperature")?,
            "--top-p" => out.top_p = next(&mut i, args, flag)?.parse().map_err(|_| "bad --top-p")?,
            "--top-k" => out.top_k = next(&mut i, args, flag)?.parse().map_err(|_| "bad --top-k")?,
            "--min-p" => out.min_p = next(&mut i, args, flag)?.parse().map_err(|_| "bad --min-p")?,
            "--thinking" => out.thinking = true,
            "--no-thinking" => out.thinking = false,
            "--no-drafts" => out.drafts = false,
            "--parallel" => out.parallel = next(&mut i, args, flag)?.parse().map_err(|_| "bad --parallel")?,
            "--keep-warm" => out.keep_warm = next(&mut i, args, flag)?.parse().map_err(|_| "bad --keep-warm")?,
            "--prompt-cache-gib" => out.prompt_cache_gib = next(&mut i, args, flag)?.parse().map_err(|_| "bad --prompt-cache-gib")?,
            "--device" => out.device = next(&mut i, args, flag)?.parse().map_err(|_| "bad --device")?,
            "-h" | "--help" => {
                usage();
                std::process::exit(0);
            }
            other => return Err(format!("unknown flag {other}")),
        }
        i += 1;
    }
    if out.parallel == 0 || out.parallel > native::MAX_STREAMS {
        return Err(format!("--parallel must be 1..{}", native::MAX_STREAMS));
    }
    Ok(out)
}

/// `prepare MODEL --out DIR`: builds this rank's TFDSRK01 rank cache and (with `--kit`) the kernel kit.
struct PrepareArgs {
    model: String,
    out: String,
    rank: Option<u32>,
    world: Option<u32>,
    parity: bool,
    dspark: bool,
    kit: Option<String>,
    rope_bin: Option<String>,
    context: usize,
    rope_rows: Option<usize>,
}

fn parse_prepare_args(args: &[String]) -> Result<PrepareArgs, String> {
    let mut positional: Vec<String> = Vec::new();
    let mut out: Option<String> = None;
    let mut rank = None;
    let mut world = None;
    let mut parity = false;
    let mut dspark = true;
    let mut kit = None;
    let mut rope_bin = None;
    let mut context = native::DEFAULT_CONTEXT as usize;
    let mut rope_rows = None;
    let mut i = 0;
    let next = |i: &mut usize, args: &[String], flag: &str| -> Result<String, String> {
        *i += 1;
        args.get(*i)
            .cloned()
            .ok_or_else(|| format!("{flag} needs a value"))
    };
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--out" => out = Some(next(&mut i, args, flag)?),
            "--rank" => rank = Some(next(&mut i, args, flag)?.parse().map_err(|_| "bad --rank")?),
            "--world" => world = Some(next(&mut i, args, flag)?.parse().map_err(|_| "bad --world")?),
            "--parity" => parity = true,
            "--no-dspark" => dspark = false,
            "--kit" => kit = Some(next(&mut i, args, flag)?),
            "--rope-bin" => rope_bin = Some(next(&mut i, args, flag)?),
            "--context" => context = next(&mut i, args, flag)?.parse().map_err(|_| "bad --context")?,
            "--rope-rows" => {
                rope_rows = Some(next(&mut i, args, flag)?.parse().map_err(|_| "bad --rope-rows")?)
            }
            "-h" | "--help" => {
                usage();
                std::process::exit(0);
            }
            other if other.starts_with('-') => return Err(format!("unknown flag {other}")),
            _ => positional.push(flag.to_string()),
        }
        i += 1;
    }
    let model = positional
        .into_iter()
        .next()
        .ok_or_else(|| "prepare: MODEL required".to_string())?;
    let out = out.ok_or_else(|| "prepare: --out DIR required".to_string())?;
    Ok(PrepareArgs {
        model,
        out,
        rank,
        world,
        parity,
        dspark,
        kit,
        rope_bin,
        context,
        rope_rows,
    })
}

fn json_escape(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

fn run_prepare(args: PrepareArgs) -> Result<(), String> {
    let cfg = tf_config::EngineConfig::from_process_env().map_err(|e| e.to_string())?;
    let rank = args.rank.unwrap_or(cfg.rank);
    let world = args.world.unwrap_or(cfg.world);
    let model = Path::new(&args.model);
    let out = Path::new(&args.out);
    std::fs::create_dir_all(out).map_err(|e| format!("{}: {e}", out.display()))?;
    let cache_dir = out.join("rank-cache");
    let info = tf_engine_host::prepare::build_rank_cache(
        model,
        &cache_dir,
        rank,
        world,
        args.parity,
        args.dspark,
    )
    .map_err(|e| format!("rank cache: {e}"))?;
    println!(
        "{{\"rank_cache\": \"{}\", \"entries\": {}, \"data_bytes\": {}, \"index_bytes\": {}, \"rank\": {}, \"world\": {}, \"parity\": {}, \"dspark\": {}}}",
        json_escape(&info.file),
        info.entries,
        info.data_bytes,
        info.index_bytes,
        info.rank,
        info.world,
        info.parity,
        info.dspark
    );
    if let Some(kit_src) = &args.kit {
        let rope_rows = args.rope_rows.unwrap_or(args.context + 65);
        let kit = tf_engine_host::prepare::build_kit(
            model,
            out,
            Path::new(kit_src),
            args.rope_bin.as_deref().map(Path::new),
            rope_rows,
        )
        .map_err(|e| format!("kit: {e}"))?;
        println!(
            "{{\"kit\": \"{}\", \"cubins\": {}, \"aot_kernels\": {}, \"rope_rows\": {}, \"rope_half\": {}, \"vision\": {}, \"grammar\": {}}}",
            json_escape(&kit.dir.display().to_string()),
            kit.cubins.len(),
            kit.aot_kernels,
            kit.rope_rows,
            kit.rope_half,
            kit.vision,
            kit.grammar
        );
    }
    Ok(())
}

/// `pack-engram MODEL --out DIR [--rank R] [--world W] [--chunk N]`: packs the release's FP8 Engram tables
/// (the base model's shards 47-48) into this rank's `engram-l<layer>-r<rank>of<world>.bin` shards.
struct PackEngramArgs {
    model: String,
    out: String,
    rank: u32,
    world: u32,
    chunk: u64,
}

fn parse_pack_engram_args(args: &[String]) -> Result<PackEngramArgs, String> {
    let mut positional: Vec<String> = Vec::new();
    let mut out: Option<String> = None;
    let mut rank = 0u32;
    let mut world = 2u32;
    let mut chunk = tf_engine_host::engram_pack::DEFAULT_CHUNK;
    let mut i = 0;
    let next = |i: &mut usize, args: &[String], flag: &str| -> Result<String, String> {
        *i += 1;
        args.get(*i)
            .cloned()
            .ok_or_else(|| format!("{flag} needs a value"))
    };
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--out" => out = Some(next(&mut i, args, flag)?),
            "--rank" => rank = next(&mut i, args, flag)?.parse().map_err(|_| "bad --rank")?,
            "--world" => world = next(&mut i, args, flag)?.parse().map_err(|_| "bad --world")?,
            "--chunk" => chunk = next(&mut i, args, flag)?.parse().map_err(|_| "bad --chunk")?,
            "-h" | "--help" => {
                usage();
                std::process::exit(0);
            }
            other if other.starts_with('-') => return Err(format!("unknown flag {other}")),
            _ => positional.push(flag.to_string()),
        }
        i += 1;
    }
    let model = positional
        .into_iter()
        .next()
        .ok_or_else(|| "pack-engram: MODEL required".to_string())?;
    let out = out.ok_or_else(|| "pack-engram: --out DIR required".to_string())?;
    Ok(PackEngramArgs {
        model,
        out,
        rank,
        world,
        chunk,
    })
}

fn run_pack_engram(args: PackEngramArgs) -> Result<(), String> {
    let cfg = tf_config::Config::read(&args.model).map_err(|e| e.to_string())?;
    let pack = tf_engine_host::pack::Pack::open(&args.model).map_err(|e| e.to_string())?;
    std::fs::create_dir_all(&args.out).map_err(|e| format!("{}: {e}", args.out))?;
    for &layer in &cfg.engram_layers {
        let span = tf_engine_host::engram_tables::rank_rows(&cfg, layer, args.rank, args.world)
            .map_err(|e| format!("layer {layer}: {e}"))?;
        let rows = tf_engine_host::engram_pack::pack(&pack, &args.out, layer, span, args.chunk, None)
            .map_err(|e| format!("layer {layer}: {e}"))?;
        println!(
            "{{\"layer\": {}, \"shard\": \"{}\", \"rows\": {}, \"rank\": {}, \"world\": {}}}",
            layer,
            json_escape(&tf_engine_host::engram_pack::shard_name(layer, span)),
            rows,
            args.rank,
            args.world
        );
    }
    Ok(())
}

/// `follow MODEL [KIT]`: rank 1's settings; the flags override TF_DS_STREAMS, TF_DS_ROUND_ROWS and TF_DS_WINDOW.
struct FollowArgs {
    model: String,
    kit: Option<String>,
    context: usize,
    drafts: bool,
    streams: Option<usize>,
    round_rows: Option<usize>,
    pool: Option<usize>,
}

fn parse_follow_args(args: &[String]) -> Result<FollowArgs, String> {
    let mut positional: Vec<String> = Vec::new();
    let mut context = native::DEFAULT_CONTEXT as usize;
    let mut drafts = true;
    let mut streams = None;
    let mut round_rows = None;
    let mut pool = None;
    let mut i = 0;
    let next = |i: &mut usize, args: &[String], flag: &str| -> Result<String, String> {
        *i += 1;
        args.get(*i)
            .cloned()
            .ok_or_else(|| format!("{flag} needs a value"))
    };
    while i < args.len() {
        let flag = args[i].as_str();
        match flag {
            "--context" => context = next(&mut i, args, flag)?.parse().map_err(|_| "bad --context")?,
            "--no-drafts" => drafts = false,
            "--streams" => streams = Some(next(&mut i, args, flag)?.parse().map_err(|_| "bad --streams")?),
            "--round-rows" => {
                round_rows = Some(next(&mut i, args, flag)?.parse().map_err(|_| "bad --round-rows")?)
            }
            "--pool" => pool = Some(next(&mut i, args, flag)?.parse().map_err(|_| "bad --pool")?),
            "-h" | "--help" => {
                usage();
                std::process::exit(0);
            }
            other if other.starts_with('-') => return Err(format!("unknown flag {other}")),
            _ => positional.push(flag.to_string()),
        }
        i += 1;
    }
    let mut it = positional.into_iter();
    let model = it.next().ok_or_else(|| "follow: MODEL required".to_string())?;
    let kit = it.next();
    if it.next().is_some() {
        return Err("follow: too many positional arguments (MODEL [KIT])".to_string());
    }
    Ok(FollowArgs {
        model,
        kit,
        context,
        drafts,
        streams,
        round_rows,
        pool,
    })
}

fn run_follow(args: FollowArgs) -> Result<(), String> {
    let mut cfg = tf_config::EngineConfig::from_process_env().map_err(|e| e.to_string())?;
    // A follower defaults to rank 1 when TF_TP_RANK is unset (the server is rank 0).
    if tf_config::engine_config::process_env()("TF_TP_RANK").is_none() {
        cfg.rank = 1;
    }
    if let Some(kit) = args.kit {
        cfg.kit = Some(kit.into());
    }
    if let Some(n) = args.streams {
        cfg.streams = n;
    }
    if let Some(n) = args.round_rows {
        cfg.round_rows = n;
    }
    if let Some(n) = args.pool {
        cfg.window = Some(n);
    }
    native::follow_config(
        &args.model,
        None,
        NativeOptions::new(args.context, args.drafts),
        cfg,
    )
    .map_err(|e| format!("follow: {e}"))
}

fn run(args: Args) -> Result<(), String> {
    let loaded = native::open(
        &args.model,
        None,
        NativeOptions::new(args.context, args.drafts),
    )
    .map_err(|e| format!("open: {e}"))?;
    tf_json::set_strict_input_limits(loaded.config.strict_input_limits);
    let facts = loaded.facts.clone();
    let rows = loaded.rows.max(1);
    let cfg = LaneConfig::init(facts.clone(), rows, facts.drafts.max(1))
        .map_err(|e: ConfigError| format!("config: {e}"))?;
    let mut loaded = loaded;
    let backend = loaded
        .backend
        .take()
        .ok_or_else(|| "open: no backend".to_string())?;
    let mut core = Box::new(LaneCore::init(&cfg, backend, Box::new(WallClock::new())));
    let info = api::Info {
        name: "lanes".to_string(),
        lanes: args.parallel as u32,
        context_window: args.context as u32,
        context_fitted: false,
        call_gates: false,
        loop_guard: true,
        thinking_budget: true,
        structures: false,
        logprobs: false,
        prompt_logprobs: false,
        prefill_step: 0,
        fill_rounds: loaded.fill_rounds,
        wave_admit: loaded.wave_admit,
        prompt_cache: true,
        policy: format!(
            "lanes; rounds {} rows; {} stream(s)",
            rows, args.parallel
        ),
        startup: String::new(),
        efforts: Vec::new(),
        lane_vision: loaded.lane_vision,
        warm_turns: false,
        plain_only: !facts.mtp,
        prompt_cache_plan: None,
        decides: false,
        pictures: false,
        vision: None,
        greedy_only: false,
        admit: None,
    };
    let mut host = Box::new(LaneHost::init(&mut core, info.clone()));
    let mut store = loaded.snaps.map(|snaps| {
        Box::new(CacheStore::init(
            snaps,
            CacheRules {
                lookahead: 0,
                planned: false,
                grid: 0,
                min_gap: 256,
                min_prompt: 4096,
                chunk: native::RESUME_ROWS as u32,
                warm: Warm::Off,
                page: 0,
                tail: false,
            },
            args.prompt_cache_gib << 30,
        ))
    });
    if let Some(s) = store.as_mut() {
        host.cache = Some(&mut **s as *mut CacheStore);
    }
    host.start().map_err(|e| format!("start: {e}"))?;
    let engine_api = host.engine();
    let tok_path = Path::new(&args.model).join("tokenizer.json");
    let tokenizer = tf_tokenizer::Tokenizer::load(&tok_path)
        .map_err(|e| format!("tokenizer {}: {e:?}", tok_path.display()))?;
    let engine = LaneEngine {
        host,
        core: Some(core),
        store,
        loaded: Some(loaded),
        api: engine_api,
        tok: Tok(tokenizer),
        info,
        thinking: args.thinking,
        max_tokens: args.max_tokens,
        temperature: args.temperature,
        top_p: args.top_p,
        top_k: args.top_k,
        min_p: args.min_p,
        drafts: args.drafts,
    };
    let server_config = ServerConfig {
        served_name: args.name.clone(),
        model_ids: vec![args.name.clone()],
        identity: Identity {
            version: "0.1.0".to_string(),
            backend: "cuda".to_string(),
            device: args.device.to_string(),
        },
        enable_thinking: args.thinking,
        thinking_switch: true,
        effort_levels: Vec::new(),
        think_close: Vec::new(),
        // TENSORFOLD_DASHBOARD (default on): /stats (the dashboard's live counters + the engine object).
        dashboard: !matches!(
            std::env::var("TENSORFOLD_DASHBOARD").ok().as_deref(),
            Some("0") | Some("false") | Some("off")
        ),
        default_effort: None,
    };
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    let mut problem = String::new();
    let env_key = std::env::var("TENSORFOLD_API_KEY").unwrap_or_default();
    let keys = KeyStore::init(
        &args.api_keys,
        &env_key,
        args.api_key_file.as_deref(),
        false,
        &mut problem,
    )
    .map_err(|e| format!("api keys: {e:?} {problem}"))?;
    let keys_enabled = keys.enabled();
    let backend = ServerBackend::new(
        engine,
        server_config,
        Metrics::default(),
        keys_enabled,
        created,
    );
    let api_server = Arc::new(ApiServer::new(
        backend,
        if keys_enabled { Some(keys) } else { None },
        false,
    ));
    let listener = TcpListener::bind((args.host.as_str(), args.port))
        .map_err(|e| format!("bind {}:{}: {e}", args.host, args.port))?;
    listener
        .set_nonblocking(true)
        .map_err(|e| format!("listener: {e}"))?;
    install_signals();
    arm_fault();
    let mut out = std::io::stdout();
    let _ = writeln!(
        out,
        "tensorfold-native: listening on http://{}:{} ({})",
        args.host, args.port, args.name
    );
    let _ = out.flush();
    while !STOP.load(Ordering::Acquire) {
        if !tf_lane_host::lane_host::ENGINE_ALIVE.load(Ordering::Acquire) {
            eprintln!("tensorfold-native: engine thread exited; exiting");
            std::process::exit(1);
        }
        match listener.accept() {
            Ok((stream, _)) => {
                let _ = stream.set_nonblocking(false);
                let _ = stream.set_nodelay(true);
                let server = Arc::clone(&api_server);
                std::thread::spawn(move || {
                    let mut handler =
                        |req: Request, out: &mut std::net::TcpStream| -> std::io::Result<Option<Response>> {
                            server.handle_with(req, out)
                        };
                    if let Err(e) = serve_connection_with(stream, &mut handler) {
                        eprintln!("tensorfold-native: connection error: {e}");
                    }
                });
            }
            Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => {
                eprintln!("tensorfold-native: accept error: {e}");
                std::thread::sleep(Duration::from_millis(50));
            }
        }
    }
    arm_teardown_watchdog(15);
    if std::env::var("TF_DS_FAULT").ok().as_deref() == Some("teardown") {
        eprintln!("tensorfold-native: injected fault: teardown hangs");
        let _ = std::io::stderr().flush();
        loop {
            std::thread::sleep(Duration::from_secs(3600));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argv(items: &[&str]) -> Vec<String> {
        items.iter().map(|s| s.to_string()).collect()
    }

    fn collect_deltas(deltas: Vec<Delta>) -> (Vec<u8>, Vec<u8>) {
        let mut reasoning = Vec::new();
        let mut content = Vec::new();
        for d in deltas {
            match d {
                Delta::Reasoning(b) => reasoning.extend_from_slice(&b),
                Delta::Content(b) => content.extend_from_slice(&b),
                Delta::ToolCall { .. } | Delta::Arguments { .. } => {}
            }
        }
        (reasoning, content)
    }

    #[test]
    fn stream_text_splits_reasoning_and_content_across_every_prefix() {
        let whole = [
            b"abc".as_slice(),
            template::constants::THINK_END,
            b"\nanswer",
        ]
        .concat();
        let mut st = StreamText::new(true);
        let mut out = Vec::new();
        for end in 1..=whole.len() {
            st.advance(&whole[..end], &mut |d| out.push(d));
        }
        st.finish(&whole, &mut |d| out.push(d));
        let (reasoning, content) = collect_deltas(out);
        assert_eq!(reasoning, b"abc");
        assert_eq!(content, b"answer");
    }

    #[test]
    fn stream_text_with_thinking_off_streams_everything_as_content() {
        let mut st = StreamText::new(false);
        let mut out = Vec::new();
        st.advance(b"hel", &mut |d| out.push(d));
        st.advance(b"hello", &mut |d| out.push(d));
        st.finish(b"hello", &mut |d| out.push(d));
        let (reasoning, content) = collect_deltas(out);
        assert!(reasoning.is_empty());
        assert_eq!(content, b"hello");
    }

    #[test]
    fn stream_text_without_a_marker_keeps_everything_as_reasoning() {
        let mut st = StreamText::new(true);
        let mut out = Vec::new();
        let text = b"still thinking about it";
        for end in 1..=text.len() {
            st.advance(&text[..end], &mut |d| out.push(d));
        }
        st.finish(text, &mut |d| out.push(d));
        let (reasoning, content) = collect_deltas(out);
        assert_eq!(reasoning, text);
        assert!(content.is_empty());
    }

    #[test]
    fn parses_serve_flags() {
        let a = parse_args(&argv(&[
            "model", "--host", "0.0.0.0", "--port", "9000", "--name", "m", "--context", "8192",
            "--max-tokens", "128", "--temperature", "0.5", "--top-p", "0.9", "--top-k", "40",
            "--min-p", "0.05", "--no-thinking", "--no-drafts", "--parallel", "2", "--keep-warm",
            "30", "--prompt-cache-gib", "4", "--api-key", "k1", "--api-key", "k2",
        ]))
        .unwrap();
        assert_eq!(a.model, "model");
        assert_eq!(a.host, "0.0.0.0");
        assert_eq!(a.port, 9000);
        assert_eq!(a.name, "m");
        assert_eq!(a.context, 8192);
        assert_eq!(a.max_tokens, 128);
        assert_eq!(a.temperature, 0.5);
        assert_eq!(a.top_p, 0.9);
        assert_eq!(a.top_k, 40);
        assert_eq!(a.min_p, 0.05);
        assert!(!a.thinking);
        assert!(!a.drafts);
        assert_eq!(a.parallel, 2);
        assert_eq!(a.keep_warm, 30);
        assert_eq!(a.prompt_cache_gib, 4);
        assert_eq!(a.api_keys, vec!["k1".to_string(), "k2".to_string()]);
    }

    #[test]
    fn rejects_bad_flags_and_parallel_out_of_range() {
        assert!(parse_args(&argv(&["m", "--bogus"])).is_err());
        assert!(parse_args(&argv(&["m", "--port"])).is_err());
        assert!(parse_args(&argv(&["m", "--parallel", "0"])).is_err());
        assert!(parse_args(&argv(&["m", "--parallel", "33"])).is_err());
        assert!(parse_args(&[]).is_err());
    }

    #[test]
    fn parses_prepare_args() {
        let a = parse_prepare_args(&argv(&[
            "/model", "--out", "/data/rust", "--rank", "1", "--world", "2", "--parity",
            "--no-dspark", "--kit", "/src/kit", "--rope-bin", "/assets/rope.bin", "--context",
            "524288",
        ]))
        .unwrap();
        assert_eq!(a.model, "/model");
        assert_eq!(a.out, "/data/rust");
        assert_eq!(a.rank, Some(1));
        assert_eq!(a.world, Some(2));
        assert!(a.parity);
        assert!(!a.dspark);
        assert_eq!(a.kit.as_deref(), Some("/src/kit"));
        assert_eq!(a.rope_bin.as_deref(), Some("/assets/rope.bin"));
        assert_eq!(a.context, 524288);
        assert_eq!(a.rope_rows, None);

        let b = parse_prepare_args(&argv(&["/model", "--out", "/o"])).unwrap();
        assert_eq!(b.rank, None);
        assert!(b.dspark);
        assert_eq!(b.context, native::DEFAULT_CONTEXT as usize);
        assert!(parse_prepare_args(&argv(&["/model"])).is_err());
        assert!(parse_prepare_args(&argv(&["--out", "/o"])).is_err());
        assert!(parse_prepare_args(&argv(&["/model", "--out", "/o", "--bogus"])).is_err());
        assert!(parse_prepare_args(&argv(&["/model", "--out", "/o", "--rank", "x"])).is_err());
    }

    #[test]
    fn parses_follow_args_and_positionals() {
        let a = parse_follow_args(&argv(&[
            "/model", "/assets", "--context", "524288", "--no-drafts", "--streams", "4",
            "--round-rows", "16", "--pool", "524288",
        ]))
        .unwrap();
        assert_eq!(a.model, "/model");
        assert_eq!(a.kit.as_deref(), Some("/assets"));
        assert_eq!(a.context, 524288);
        assert!(!a.drafts);
        assert_eq!(a.streams, Some(4));
        assert_eq!(a.round_rows, Some(16));
        assert_eq!(a.pool, Some(524288));

        let b = parse_follow_args(&argv(&["/model"])).unwrap();
        assert_eq!(b.model, "/model");
        assert_eq!(b.kit, None);
        assert!(b.drafts);
        assert_eq!(b.context, native::DEFAULT_CONTEXT as usize);
        assert!(parse_follow_args(&argv(&[])).is_err());
        assert!(parse_follow_args(&argv(&["/m", "/k", "/x"])).is_err());
        assert!(parse_follow_args(&argv(&["/m", "--bogus"])).is_err());
        assert!(parse_follow_args(&argv(&["/m", "--streams", "x"])).is_err());
    }

    #[test]
    fn finds_think_end_and_reads_fields() {
        let mut bytes = b"reasoning".to_vec();
        bytes.extend_from_slice(template::constants::THINK_END);
        bytes.extend_from_slice(b"answer");
        let pos = find_subslice(&bytes, template::constants::THINK_END).unwrap();
        assert_eq!(&bytes[..pos], b"reasoning");
        let fields: Value = tf_json::parse(br#"{"top_p": 0.8, "top_k": 7, "seed": 3}"#).unwrap();
        assert_eq!(field_f64(&fields, b"top_p"), Some(0.8));
        assert_eq!(field_f64(&fields, b"top_k"), Some(7.0));
        assert_eq!(field_f64(&fields, b"seed"), Some(3.0));
        assert_eq!(field_f64(&fields, b"missing"), None);
    }

    #[test]
    fn strips_only_the_closing_eos_tokens_before_decoding() {
        assert_eq!(strip_trailing_eos(&[5, 4, 1], 1), &[5, 4]);
        assert_eq!(strip_trailing_eos(&[5, 1, 1], 1), &[5]);
        assert_eq!(strip_trailing_eos(&[1], 1), &[] as &[u32]);
        assert_eq!(strip_trailing_eos(&[5, 1, 7], 1), &[5, 1, 7]);
        assert_eq!(strip_trailing_eos(&[], 1), &[] as &[u32]);
    }
}

fn main() {
    install_panic_hook();
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        usage();
        std::process::exit(if args.is_empty() { 2 } else { 0 });
    }
    if args[0] == "--version" {
        println!("tensorfold-native 0.1.0");
        return;
    }
    match args[0].as_str() {
        "serve" => {
            let parsed = match parse_args(&args[1..]) {
                Ok(a) => a,
                Err(e) => {
                    eprintln!("tensorfold-native: {e}");
                    usage();
                    std::process::exit(2);
                }
            };
            if let Err(e) = run(parsed) {
                eprintln!("tensorfold-native: {e}");
                std::process::exit(1);
            }
        }
        "follow" => {
            let parsed = match parse_follow_args(&args[1..]) {
                Ok(a) => a,
                Err(e) => {
                    eprintln!("tensorfold-native: {e}");
                    usage();
                    std::process::exit(2);
                }
            };
            if let Err(e) = run_follow(parsed) {
                eprintln!("tensorfold-native: {e}");
                std::process::exit(1);
            }
        }
        "prepare" => {
            let parsed = match parse_prepare_args(&args[1..]) {
                Ok(a) => a,
                Err(e) => {
                    eprintln!("tensorfold-native: {e}");
                    usage();
                    std::process::exit(2);
                }
            };
            if let Err(e) = run_prepare(parsed) {
                eprintln!("tensorfold-native: {e}");
                std::process::exit(1);
            }
        }
        "pack-engram" => {
            let parsed = match parse_pack_engram_args(&args[1..]) {
                Ok(a) => a,
                Err(e) => {
                    eprintln!("tensorfold-native: {e}");
                    usage();
                    std::process::exit(2);
                }
            };
            if let Err(e) = run_pack_engram(parsed) {
                eprintln!("tensorfold-native: {e}");
                std::process::exit(1);
            }
        }
        _ => {
            usage();
            std::process::exit(2);
        }
    }
}
