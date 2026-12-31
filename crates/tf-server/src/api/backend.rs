//! Backend implementation of the API routes over a pluggable engine.
//! Mirrors the handler half of `server.zig` (`openai.zig` chat/completions, token and status routes).

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use tf_json::{Object, Options, Value};

use crate::api_server::ApiBackend;
use crate::errors::{self, Cx, Kind};
use crate::key_store::Matched;
use crate::openai_plan::{self, ChatInput, PlanConfig};
use crate::router::Route;
use crate::status_routes::{self, EngineStatus, ServerConfig, StatsCounters};
use crate::token_routes::Tokenizer;
use crate::{json_body, metrics, sse, token_routes, Request, Response};

/// A streamed reply fragment handed to the transport by the engine.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Delta {
    Content(Vec<u8>),
    Reasoning(Vec<u8>),
    /// A tool call opens: its index among the reply's calls, id and name (arguments follow as `Arguments`).
    ToolCall {
        index: usize,
        id: Vec<u8>,
        name: Vec<u8>,
    },
    /// More of a tool call's arguments (the JSON text so far).
    Arguments {
        index: usize,
        text: Vec<u8>,
    },
}

/// One tool call of a finished reply (OpenAI `tool_calls` entry).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ToolCall {
    pub id: Vec<u8>,
    pub name: Vec<u8>,
    pub arguments: Vec<u8>,
}

/// The engine's finished reply, before the HTTP layer shapes it.
#[derive(Clone, Debug)]
pub struct Reply {
    pub content: Vec<u8>,
    pub reasoning: Vec<u8>,
    pub finish_reason: String,
    pub prompt_tokens: u64,
    pub completion_tokens: u64,
    pub cached_tokens: u64,
    pub reasoning_tokens: u64,
    pub stop_sequence: Option<String>,
    pub runtime: Option<Value>,
    pub speculative: Option<Value>,
    /// Seconds from request receipt to the first generated token.
    pub ttft_seconds: Option<f64>,
    /// Seconds spent decoding: the first generated token to the reply's end.
    pub decode_seconds: Option<f64>,
    /// Seconds the prompt pass took (the engine host's measurement).
    pub prefill_seconds: Option<f64>,
    /// Seconds from request receipt to the reply's end.
    pub latency_seconds: f64,
    /// Seconds between the first and the last generated token, divided by tokens - 1.
    pub tpot_seconds: Option<f64>,
    /// Draft tokens verified on the reply's rounds.
    pub drafted: u64,
    /// Draft tokens kept on the reply's rounds.
    pub accepted: u64,
    /// Decode rounds the reply took.
    pub rounds: u64,
    /// The draft head's chains by depth, one entry per depth.
    pub depths: Vec<metrics::Depth>,
    /// Tool calls parsed from the reply (DSML), empty when the reply has none.
    pub tool_calls: Vec<ToolCall>,
}

impl Default for Reply {
    fn default() -> Self {
        Self {
            content: Vec::new(),
            reasoning: Vec::new(),
            finish_reason: "stop".to_string(),
            prompt_tokens: 0,
            completion_tokens: 0,
            cached_tokens: 0,
            reasoning_tokens: 0,
            stop_sequence: None,
            runtime: None,
            speculative: None,
            ttft_seconds: None,
            decode_seconds: None,
            prefill_seconds: None,
            latency_seconds: 0.0,
            tpot_seconds: None,
            drafted: 0,
            accepted: 0,
            rounds: 0,
            depths: Vec::new(),
            tool_calls: Vec::new(),
        }
    }
}

/// The engine behind the OpenAI-compatible API.
pub trait Engine: EngineStatus {
    fn tokenizer(&self) -> &dyn Tokenizer;

    fn render_messages(
        &self,
        messages: &Value,
        add_generation_prompt: bool,
    ) -> Result<Vec<u32>, Cx>;

    fn complete(
        &self,
        input: &ChatInput,
        stream: bool,
        emit: &mut dyn FnMut(Delta),
    ) -> Result<Reply, Cx>;
}

/// An `ApiBackend` that serves the status, token and completion routes from an [`Engine`].
pub struct ServerBackend<E: Engine> {
    pub engine: E,
    pub config: ServerConfig,
    pub metrics: Mutex<metrics::Metrics>,
    pub keys_enabled: bool,
    pub created: i64,
    pub logprobs: bool,
    pub exact_token_bytes: bool,
    pub prompt_logprobs: bool,
    pub strict: bool,
    pub needs_user_after_tool: bool,
    pub effort_levels: Vec<&'static str>,
}

impl<E: Engine> ServerBackend<E> {
    pub fn new(
        engine: E,
        config: ServerConfig,
        metrics: metrics::Metrics,
        keys_enabled: bool,
        created: i64,
    ) -> Self {
        Self {
            engine,
            config,
            metrics: Mutex::new(metrics),
            keys_enabled,
            created,
            logprobs: true,
            exact_token_bytes: true,
            prompt_logprobs: false,
            strict: false,
            needs_user_after_tool: false,
            effort_levels: Vec::new(),
        }
    }

    fn plan_config(&self) -> PlanConfig {
        let info = self.engine.info();
        PlanConfig {
            served_name: self.config.served_name.clone(),
            model_ids: self.config.model_ids.clone(),
            vocab: self.engine.tokenizer().vocab_size(),
            needs_user_after_tool: self.needs_user_after_tool,
            effort_levels: self.effort_levels.clone(),
            logprobs: self.logprobs,
            exact_token_bytes: self.exact_token_bytes,
            prompt_logprobs: self.prompt_logprobs,
            strict: self.strict,
            decode_ids: None,
            images: info.vision,
        }
    }

    fn handle_chat(
        &self,
        is_chat: bool,
        request: &Request,
        key_label: Option<&str>,
    ) -> Response {
        let label = key_label.unwrap_or("");
        let response = self.chat_response(is_chat, request);
        self.note_http(label, response.status);
        response
    }

    fn note_http(&self, label: &str, status: u16) {
        let mut m = self.metrics.lock().unwrap_or_else(|e| e.into_inner());
        m.http_request(label, status);
    }

    fn chat_response(&self, is_chat: bool, request: &Request) -> Response {
        let plan = match self.chat_plan(is_chat, request) {
            Ok(plan) => plan,
            Err(response) => return response,
        };
        self.chat_response_plan(is_chat, plan)
    }

    fn chat_plan(&self, is_chat: bool, request: &Request) -> Result<openai_plan::Plan, Response> {
        let field = if is_chat { "messages" } else { "prompt" };
        let body = json_body::read_json(&request.body)
            .map_err(|cx| errors::error_response(&cx, Some(field)))?;
        let plan_config = self.plan_config();
        openai_plan::plan(&body, is_chat, &plan_config)
            .map_err(|cx| errors::error_response(&cx, Some(field)))
    }

    fn chat_response_plan(&self, is_chat: bool, mut plan: openai_plan::Plan) -> Response {
        let field = if is_chat { "messages" } else { "prompt" };
        let id = make_id(is_chat);
        plan.input.id = Some(id.as_bytes().to_vec());
        let created = self.created;

        let mut deltas: Vec<Delta> = Vec::new();
        let result = self.engine.complete(&plan.input, plan.stream, &mut |delta| {
            deltas.push(delta);
        });
        let reply = match result {
            Ok(reply) => reply,
            Err(cx) => {
                if plan.stream && !deltas.is_empty() {
                    let mut body = stream_prefix(is_chat, &id, created, &plan.named, &deltas);
                    body.extend_from_slice(&sse::data_line(&errors::wrap_error(
                        errors::error_body(&cx, Some(field)),
                    )));
                    body.extend_from_slice(sse::done_line());
                    let mut response = sse::open();
                    response.body = body;
                    return response;
                }
                return errors::fail_response(&cx, Some(field));
            }
        };

        self.note_reply(&reply);

        if plan.stream {
            let mut body = stream_prefix(is_chat, &id, created, &plan.named, &deltas);
            append_stream_tail(&mut body, is_chat, &id, created, &plan, &reply);
            let mut response = sse::open();
            response.body = body;
            return response;
        }

        let whole = whole_body(is_chat, &id, created, &plan.named, reply);
        Response::json(200, tf_json::stringify(&whole, Options::default()))
    }

    fn note_reply(&self, reply: &Reply) {
        let mut m = self.metrics.lock().unwrap_or_else(|e| e.into_inner());
        m.note(
            reply.prompt_tokens as usize,
            reply.cached_tokens as usize,
            reply.completion_tokens as usize,
            reply.drafted,
            reply.accepted,
            reply.rounds,
            reply.latency_seconds,
            reply.ttft_seconds,
            reply.decode_seconds,
            reply.prefill_seconds,
            reply.tpot_seconds,
        );
        if !reply.depths.is_empty() {
            m.note_depths(&reply.depths);
        }
    }

    /// Streams a reply's SSE frames to the connection as the engine produces them: the head, the
    /// role chunk, each delta as it arrives, then the finish chunk (extras and usage), an optional
    /// usage chunk and `[DONE]`. The connection closes after the stream.
    fn stream_reply(
        &self,
        is_chat: bool,
        mut plan: openai_plan::Plan,
        out: &mut dyn std::io::Write,
    ) -> std::io::Result<()> {
        let field = if is_chat { "messages" } else { "prompt" };
        let id = make_id(is_chat);
        plan.input.id = Some(id.as_bytes().to_vec());
        let created = self.created;
        crate::write_stream_head(
            out,
            200,
            &[
                ("Content-Type", "text/event-stream"),
                ("Cache-Control", "no-cache"),
                ("Connection", "close"),
            ],
        )?;
        if is_chat {
            let mut role = Object::new();
            role.insert_static(b"role", Value::String(b"assistant".to_vec()));
            let chunk = stream_chunk(
                &id,
                is_chat,
                created,
                &plan.named,
                Some(Value::Object(role)),
                None,
            );
            out.write_all(&sse::data_line(&chunk))?;
            out.flush()?;
        }
        let result = self.engine.complete(&plan.input, true, &mut |delta| {
            if let Some(chunk) = delta_chunk(is_chat, &id, created, &plan.named, &delta) {
                let _ = out.write_all(&sse::data_line(&chunk));
                let _ = out.flush();
            }
        });
        let reply = match result {
            Ok(reply) => reply,
            Err(cx) => {
                let _ = out.write_all(&sse::data_line(&errors::wrap_error(
                    errors::error_body(&cx, Some(field)),
                )));
                let _ = out.write_all(sse::done_line());
                let _ = out.flush();
                return Ok(());
            }
        };
        self.note_reply(&reply);
        let mut tail = Vec::new();
        append_stream_tail(&mut tail, is_chat, &id, created, &plan, &reply);
        out.write_all(&tail)?;
        out.flush()
    }
}

/// The stream's end frames: the finish chunk (extras and usage), an optional usage-only chunk and
/// `[DONE]`.
fn append_stream_tail(
    body: &mut Vec<u8>,
    is_chat: bool,
    id: &str,
    created: i64,
    plan: &openai_plan::Plan,
    reply: &Reply,
) {
    let mut finish = if reply.finish_reason.is_empty() {
        "length"
    } else {
        reply.finish_reason.as_str()
    };
    if finish == "stop" && !reply.tool_calls.is_empty() {
        finish = "tool_calls";
    }
    let mut last = stream_chunk(id, is_chat, created, &plan.named, None, Some(finish));
    if let Value::Object(o) = &mut last {
        add_extras(o, reply);
        if !plan.separate_usage {
            o.insert_static(b"usage", usage_value(reply));
        }
    }
    body.extend_from_slice(&sse::data_line(&last));
    if plan.separate_usage {
        let mut usage_chunk = stream_chunk(id, is_chat, created, &plan.named, None, None);
        if let Value::Object(o) = &mut usage_chunk {
            o.insert_static(b"choices", Value::Array(Vec::new()));
            o.insert_static(b"usage", usage_value(reply));
        }
        body.extend_from_slice(&sse::data_line(&usage_chunk));
    }
    body.extend_from_slice(sse::done_line());
}

static NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn make_id(is_chat: bool) -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default();
    let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
    format!(
        "{}{:x}{:016x}",
        if is_chat { "chatcmpl-" } else { "cmpl-" },
        now.as_millis(),
        seq
    )
}

fn value_int(n: u64) -> Value {
    Value::Int(n.to_string().into_bytes())
}

fn usage_value(reply: &Reply) -> Value {
    let mut cached = Object::new();
    cached.insert_static(b"cached_tokens", value_int(reply.cached_tokens));
    let mut thought = Object::new();
    thought.insert_static(
        b"reasoning_tokens",
        value_int(reply.reasoning_tokens),
    );
    let mut o = Object::new();
    o.insert_static(b"prompt_tokens", value_int(reply.prompt_tokens));
    o.insert_static(
        b"completion_tokens",
        value_int(reply.completion_tokens),
    );
    o.insert_static(
        b"total_tokens",
        value_int(reply.prompt_tokens + reply.completion_tokens),
    );
    o.insert_static(
        b"prompt_tokens_details",
        Value::Object(cached),
    );
    o.insert_static(
        b"completion_tokens_details",
        Value::Object(thought),
    );
    Value::Object(o)
}

fn add_extras(o: &mut Object, reply: &Reply) {
    o.insert_static(b"exact_mode", Value::String(b"exact".to_vec()));
    if let Some(stop) = &reply.stop_sequence {
        o.insert_static(
            b"stop_sequence",
            Value::String(stop.as_bytes().to_vec()),
        );
    }
    if let Some(runtime) = &reply.runtime {
        o.insert_static(b"tensorfold", runtime.clone());
    }
    if let Some(speculative) = &reply.speculative {
        o.insert_static(b"speculative", speculative.clone());
    }
    if let (Some(prefill), Some(decode)) = (reply.prefill_seconds, reply.decode_seconds) {
        let prompt_n = reply.prompt_tokens;
        let predicted_n = reply.completion_tokens;
        let mut t = Object::new();
        t.insert_static(b"prompt_n", value_int(prompt_n));
        t.insert_static(b"prompt_ms", Value::Float(prefill * 1000.0));
        t.insert_static(
            b"prompt_per_second",
            Value::Float(if prefill > 0.0 {
                prompt_n as f64 / prefill
            } else {
                0.0
            }),
        );
        t.insert_static(b"predicted_n", value_int(predicted_n));
        t.insert_static(b"predicted_ms", Value::Float(decode * 1000.0));
        t.insert_static(
            b"predicted_per_second",
            Value::Float(if decode > 0.0 {
                predicted_n as f64 / decode
            } else {
                0.0
            }),
        );
        t.insert_static(b"cache_n", value_int(reply.cached_tokens));
        t.insert_static(b"draft_n", value_int(reply.drafted));
        t.insert_static(b"draft_n_accepted", value_int(reply.accepted));
        o.insert_static(b"timings", Value::Object(t));
    }
}

fn whole_body(is_chat: bool, id: &str, created: i64, model: &str, mut reply: Reply) -> Value {
    let content = std::mem::take(&mut reply.content);
    let reasoning = std::mem::take(&mut reply.reasoning);
    let mut finish_reason = std::mem::take(&mut reply.finish_reason);
    if finish_reason == "stop" && !reply.tool_calls.is_empty() {
        finish_reason = "tool_calls".to_string();
    }
    let mut choice = Object::new();
    choice.insert_static(b"index", value_int(0));
    if is_chat {
        let mut message = Object::new();
        message.insert_static(b"role", Value::String(b"assistant".to_vec()));
        message.insert_static(b"content", Value::String(content));
        if !reasoning.is_empty() {
            message.insert_static(b"reasoning_content", Value::String(reasoning));
        }
        if !reply.tool_calls.is_empty() {
            let mut arr = Vec::with_capacity(reply.tool_calls.len());
            for c in &reply.tool_calls {
                let mut f = Object::new();
                f.insert_static(b"name", Value::String(c.name.clone()));
                f.insert_static(b"arguments", Value::String(c.arguments.clone()));
                let mut o = Object::new();
                o.insert_static(b"id", Value::String(c.id.clone()));
                o.insert_static(b"type", Value::String(b"function".to_vec()));
                o.insert_static(b"function", Value::Object(f));
                arr.push(Value::Object(o));
            }
            message.insert_static(b"tool_calls", Value::Array(arr));
        }
        choice.insert_static(b"message", Value::Object(message));
    } else {
        choice.insert_static(b"text", Value::String(content));
        choice.insert_static(b"logprobs", Value::Null);
    }
    choice.insert_static(
        b"finish_reason",
        Value::String(finish_reason.into_bytes()),
    );
    let mut o = Object::new();
    o.insert_static(b"id", Value::String(id.as_bytes().to_vec()));
    o.insert_static(
        b"object",
        Value::String(if is_chat {
            b"chat.completion".to_vec()
        } else {
            b"text_completion".to_vec()
        }),
    );
    o.insert_static(b"created", Value::Int(created.to_string().into_bytes()));
    o.insert_static(b"model", Value::String(model.as_bytes().to_vec()));
    o.insert_static(b"choices", Value::Array(vec![Value::Object(choice)]));
    o.insert_static(b"usage", usage_value(&reply));
    add_extras(&mut o, &reply);
    Value::Object(o)
}

fn stream_chunk(
    id: &str,
    is_chat: bool,
    created: i64,
    model: &str,
    delta: Option<Value>,
    finish: Option<&str>,
) -> Value {
    let mut choice = Object::new();
    choice.insert_static(b"index", value_int(0));
    if is_chat {
        let d = match delta {
            Some(Value::Object(o)) => o,
            Some(other) => {
                let mut o = Object::new();
                o.insert_static(b"content", other);
                o
            }
            None => Object::new(),
        };
        choice.insert_static(b"delta", Value::Object(d));
        choice.insert_static(
            b"finish_reason",
            match finish {
                Some(f) => Value::String(f.as_bytes().to_vec()),
                None => Value::Null,
            },
        );
    } else {
        let text = match delta {
            Some(Value::String(s)) => s,
            Some(Value::Object(o)) => o
                .get(b"content")
                .and_then(Value::as_str)
                .map(|s| s.to_vec())
                .unwrap_or_default(),
            _ => Vec::new(),
        };
        choice.insert_static(b"text", Value::String(text));
        choice.insert_static(
            b"finish_reason",
            match finish {
                Some(f) => Value::String(f.as_bytes().to_vec()),
                None => Value::Null,
            },
        );
        choice.insert_static(b"logprobs", Value::Null);
    }
    let mut o = Object::new();
    o.insert_static(b"id", Value::String(id.as_bytes().to_vec()));
    o.insert_static(
        b"object",
        Value::String(if is_chat {
            b"chat.completion.chunk".to_vec()
        } else {
            b"text_completion".to_vec()
        }),
    );
    o.insert_static(b"created", Value::Int(created.to_string().into_bytes()));
    o.insert_static(b"model", Value::String(model.as_bytes().to_vec()));
    o.insert_static(b"choices", Value::Array(vec![Value::Object(choice)]));
    Value::Object(o)
}

fn delta_chunk(
    is_chat: bool,
    id: &str,
    created: i64,
    model: &str,
    delta: &Delta,
) -> Option<Value> {
    match delta {
        Delta::Content(bytes) => {
            if is_chat {
                let mut o = Object::new();
                o.insert_static(b"content", Value::String(bytes.clone()));
                Some(stream_chunk(
                    id,
                    is_chat,
                    created,
                    model,
                    Some(Value::Object(o)),
                    None,
                ))
            } else {
                Some(stream_chunk(
                    id,
                    is_chat,
                    created,
                    model,
                    Some(Value::String(bytes.clone())),
                    None,
                ))
            }
        }
        Delta::ToolCall {
            index,
            id: call_id,
            name,
        } => {
            if !is_chat {
                return None;
            }
            let mut f = Object::new();
            f.insert_static(b"name", Value::String(name.clone()));
            f.insert_static(b"arguments", Value::String(Vec::new()));
            let mut c = Object::new();
            c.insert_static(b"index", value_int(*index as u64));
            c.insert_static(b"id", Value::String(call_id.clone()));
            c.insert_static(b"type", Value::String(b"function".to_vec()));
            c.insert_static(b"function", Value::Object(f));
            let mut o = Object::new();
            o.insert_static(b"tool_calls", Value::Array(vec![Value::Object(c)]));
            Some(stream_chunk(
                id,
                is_chat,
                created,
                model,
                Some(Value::Object(o)),
                None,
            ))
        }
        Delta::Arguments { index, text } => {
            if !is_chat {
                return None;
            }
            let mut f = Object::new();
            f.insert_static(b"arguments", Value::String(text.clone()));
            let mut c = Object::new();
            c.insert_static(b"index", value_int(*index as u64));
            c.insert_static(b"function", Value::Object(f));
            let mut o = Object::new();
            o.insert_static(b"tool_calls", Value::Array(vec![Value::Object(c)]));
            Some(stream_chunk(
                id,
                is_chat,
                created,
                model,
                Some(Value::Object(o)),
                None,
            ))
        }
        Delta::Reasoning(bytes) => {
            if !is_chat {
                return None;
            }
            let mut o = Object::new();
            o.insert_static(b"reasoning_content", Value::String(bytes.clone()));
            Some(stream_chunk(
                id,
                is_chat,
                created,
                model,
                Some(Value::Object(o)),
                None,
            ))
        }
    }
}

fn stream_prefix(
    is_chat: bool,
    id: &str,
    created: i64,
    model: &str,
    deltas: &[Delta],
) -> Vec<u8> {
    let mut body = Vec::new();
    if is_chat {
        let mut role = Object::new();
        role.insert_static(b"role", Value::String(b"assistant".to_vec()));
        let chunk = stream_chunk(id, is_chat, created, model, Some(Value::Object(role)), None);
        body.extend_from_slice(&sse::data_line(&chunk));
    }
    for delta in deltas {
        if let Some(chunk) = delta_chunk(is_chat, id, created, model, delta) {
            body.extend_from_slice(&sse::data_line(&chunk));
        }
    }
    body
}

impl<E: Engine> ApiBackend for ServerBackend<E> {
    fn handle_with(
        &self,
        route: Route,
        request: &Request,
        key: Option<&Matched>,
        out: &mut dyn std::io::Write,
    ) -> std::io::Result<Option<Response>> {
        match route {
            Route::ChatCompletions | Route::Completions => {
                let is_chat = matches!(route, Route::ChatCompletions);
                let label = key.map(|k| k.label.as_str()).unwrap_or("");
                let plan = match self.chat_plan(is_chat, request) {
                    Ok(plan) => plan,
                    Err(response) => {
                        self.note_http(label, response.status);
                        return Ok(Some(response));
                    }
                };
                if plan.stream {
                    self.stream_reply(is_chat, plan, out)?;
                    self.note_http(label, 200);
                    Ok(None)
                } else {
                    let response = self.chat_response_plan(is_chat, plan);
                    self.note_http(label, response.status);
                    Ok(Some(response))
                }
            }
            _ => Ok(Some(self.handle(route, request, key))),
        }
    }

    fn handle(&self, route: Route, request: &Request, key: Option<&Matched>) -> Response {
        match route {
            Route::Health => {
                let reset_peak = request
                    .path()
                    .windows(b"reset_peak=1".len())
                    .any(|window| window == b"reset_peak=1");
                status_routes::health_response(
                    self.keys_enabled,
                    &self.config,
                    &self.engine,
                    reset_peak,
                )
            }
            Route::Models => status_routes::models_response(&self.config, &self.engine, self.created),
            Route::Metrics => {
                let m = self.metrics.lock().unwrap_or_else(|e| e.into_inner());
                metrics::metrics_response(&m, &self.engine, self.engine.info().context_window)
            }
            Route::Stats => {
                let m = self.metrics.lock().unwrap_or_else(|e| e.into_inner());
                status_routes::stats_response(
                    &self.config,
                    &self.engine,
                    &StatsCounters {
                        prompt: m.prompt,
                        cached: m.cached,
                        generation: m.generation,
                        drafted: m.drafted,
                        accepted: m.accepted,
                        rounds: m.rounds,
                    },
                )
            }
            Route::Tokenize | Route::Detokenize => {
                let body = match json_body::read_json(&request.body) {
                    Ok(body) => body,
                    Err(cx) => return errors::error_response(&cx, Some("tokens")),
                };
                let tok = self.engine.tokenizer();
                match route {
                    Route::Tokenize => {
                        let render = |messages: &Value, generation: bool| {
                            self.engine.render_messages(messages, generation)
                        };
                        token_routes::tokenize_response(
                            &body,
                            tok,
                            Some(&render),
                            Some(self.engine.info().context_window),
                        )
                    }
                    Route::Detokenize => token_routes::detokenize_response(&body, tok),
                    _ => unreachable!(),
                }
            }
            Route::ChatCompletions => {
                let label = key.map(|matched| matched.label.as_str());
                self.handle_chat(true, request, label)
            }
            Route::Completions => {
                let label = key.map(|matched| matched.label.as_str());
                self.handle_chat(false, request, label)
            }
            Route::Unknown => crate::router::unknown_response(request.path()),
            Route::UnsupportedMethod => crate::router::unsupported_method_response(request.method()),
            _ => errors::error_response(
                &Cx::new(Kind::Unimplemented, "route not implemented by this backend"),
                None,
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::key_store::Matched;
    use crate::status_routes::{Info, Memory, Status};
    use crate::token_routes::TokenizeError;
    use std::cell::Cell;
    use tf_engine_host::http_conn::{Header, RequestHead};

    struct FakeTokenizer;

    impl Tokenizer for FakeTokenizer {
        fn encode(&self, text: &[u8], _special: bool) -> Result<Vec<u32>, TokenizeError> {
            Ok(text.iter().map(|&b| b as u32 + 1).collect())
        }

        fn decode(&self, ids: &[u32]) -> Result<Vec<u8>, TokenizeError> {
            Ok(ids.iter().map(|&id| (id - 1) as u8).collect())
        }

        fn token_string(&self, id: u32) -> Result<Vec<u8>, TokenizeError> {
            Ok(vec![(id - 1) as u8])
        }

        fn vocab_size(&self) -> u32 {
            256
        }
    }

    struct FakeEngine {
        status: Status,
        info: Info,
        memory: Option<Memory>,
        reset_seen: Cell<bool>,
        reply: Reply,
        deltas: Vec<Delta>,
        fail: Option<Cx>,
        fail_after: Option<usize>,
    }

    impl FakeEngine {
        fn new() -> Self {
            Self {
                status: Status::default(),
                info: Info {
                    context_window: 4096,
                    lanes: 2,
                    policy: "test".to_string(),
                    vision: false,
                    prompt_cache: true,
                },
                memory: Some(Memory {
                    active: 1,
                    cache: 2,
                    peak: 5,
                    pinned: 0,
                    limit: Some(100),
                }),
                reset_seen: Cell::new(false),
                reply: Reply::default(),
                deltas: Vec::new(),
                fail: None,
                fail_after: None,
            }
        }
    }

    impl EngineStatus for FakeEngine {
        fn status(&self) -> (Status, Vec<u32>) {
            (self.status.clone(), Vec::new())
        }

        fn memory(&self, reset_peak: bool) -> Option<Memory> {
            self.reset_seen.set(reset_peak);
            self.memory.clone().map(|mut m| {
                if reset_peak {
                    m.peak = 0;
                }
                m
            })
        }

        fn info(&self) -> Info {
            self.info.clone()
        }
    }

    impl Engine for FakeEngine {
        fn tokenizer(&self) -> &dyn Tokenizer {
            &FakeTokenizer
        }

        fn render_messages(
            &self,
            _messages: &Value,
            _add_generation_prompt: bool,
        ) -> Result<Vec<u32>, Cx> {
            Ok(vec![7, 8, 9])
        }

        fn complete(
            &self,
            _input: &ChatInput,
            _stream: bool,
            emit: &mut dyn FnMut(Delta),
        ) -> Result<Reply, Cx> {
            if let Some(cx) = &self.fail {
                if self.fail_after.is_none() {
                    return Err(cx.clone());
                }
            }
            for (i, delta) in self.deltas.iter().enumerate() {
                if self.fail_after == Some(i) {
                    return Err(self
                        .fail
                        .clone()
                        .unwrap_or_else(|| Cx::new(Kind::Server, "stream failed")));
                }
                emit(delta.clone());
            }
            if let Some(cx) = &self.fail {
                if self.fail_after.is_some() {
                    return Err(cx.clone());
                }
            }
            Ok(self.reply.clone())
        }
    }

    fn config() -> ServerConfig {
        ServerConfig {
            served_name: "served".to_string(),
            model_ids: vec!["served".to_string()],
            dashboard: true,
            ..ServerConfig::default()
        }
    }

    fn backend(engine: FakeEngine) -> ServerBackend<FakeEngine> {
        ServerBackend::new(engine, config(), metrics::Metrics::default(), false, 1234)
    }

    fn request(method: &str, path: &str, body: &str) -> Request {
        Request {
            head: RequestHead {
                method: method.as_bytes().to_vec(),
                path: path.as_bytes().to_vec(),
                version: "HTTP/1.1".to_string(),
                headers: Vec::<Header>::new(),
                close: false,
            },
            body: body.as_bytes().to_vec(),
        }
    }

    fn parse(response: &Response) -> Value {
        tf_json::parse(&response.body).unwrap()
    }

    fn int(v: &Value) -> i64 {
        match v {
            Value::Int(t) => std::str::from_utf8(t).unwrap().parse().unwrap(),
            _ => panic!("expected int, got {v:?}"),
        }
    }

    fn float(v: &Value) -> f64 {
        match v {
            Value::Float(f) => *f,
            _ => panic!("expected float, got {v:?}"),
        }
    }

    fn matched(label: &str) -> Matched {
        Matched {
            label: label.to_string(),
            digest: [0u8; 32],
            scopes: Default::default(),
        }
    }

    #[test]
    fn health_gates_keys_and_passes_reset_peak() {
        let mut keyed = backend(FakeEngine::new());
        keyed.keys_enabled = true;
        let response = keyed.handle(Route::Health, &request("GET", "/health", ""), None);
        assert_eq!(response.status, 200);
        assert_eq!(
            parse(&response).get(b"status").unwrap().as_str().unwrap(),
            b"ok"
        );
        assert!(parse(&response).get(b"model").is_none());

        let mut open = backend(FakeEngine::new());
        let normal = open.handle(Route::Health, &request("GET", "/health", ""), None);
        let body = parse(&normal);
        assert_eq!(body.get(b"model").unwrap().as_str().unwrap(), b"served");
        assert_eq!(
            int(body.get(b"memory").unwrap().get(b"peak").unwrap()),
            5
        );
        assert!(!open.engine.reset_seen.get());

        let reset = open.handle(
            Route::Health,
            &request("GET", "/health?reset_peak=1", ""),
            None,
        );
        let body = parse(&reset);
        assert_eq!(
            int(body.get(b"memory").unwrap().get(b"peak").unwrap()),
            0
        );
        assert!(open.engine.reset_seen.get());
    }

    #[test]
    fn models_lists_ids_and_context() {
        let mut backend = backend(FakeEngine::new());
        let response = backend.handle(Route::Models, &request("GET", "/v1/models", ""), None);
        assert_eq!(response.status, 200);
        let body = parse(&response);
        assert_eq!(body.get(b"object").unwrap().as_str().unwrap(), b"list");
        let data = body.get(b"data").unwrap().as_array().unwrap();
        assert_eq!(data.len(), 1);
        assert_eq!(data[0].get(b"id").unwrap().as_str().unwrap(), b"served");
        assert_eq!(int(data[0].get(b"created").unwrap()), 1234);
        assert_eq!(int(data[0].get(b"context_length").unwrap()), 4096);
    }

    #[test]
    fn metrics_and_stats_expose_counters() {
        let mut backend = backend(FakeEngine::new());
        {
            let mut m = backend.metrics.lock().unwrap();
            m.prompt = 10;
            m.generation = 20;
            m.drafted = 3;
            m.accepted = 2;
            m.rounds = 4;
        }

        let metrics_response = backend.handle(Route::Metrics, &request("GET", "/metrics", ""), None);
        assert_eq!(metrics_response.status, 200);
        let text = String::from_utf8(metrics_response.body).unwrap();
        assert!(text.contains("tensorfold:requests_running 0"));
        assert!(text.contains("tensorfold:prompt_tokens_total 10"));
        assert!(text.contains("tensorfold:generation_tokens_total 20"));

        let stats = backend.handle(Route::Stats, &request("GET", "/stats", ""), None);
        assert_eq!(stats.status, 200);
        let body = parse(&stats);
        assert_eq!(int(body.get(b"prompt_tokens_total").unwrap()), 10);
        assert_eq!(int(body.get(b"generation_tokens_total").unwrap()), 20);
        assert_eq!(int(body.get(b"mtp_drafted_total").unwrap()), 3);
        assert_eq!(int(body.get(b"mtp_accepted_total").unwrap()), 2);
        assert_eq!(int(body.get(b"decode_rounds_total").unwrap()), 4);
    }

    #[test]
    fn reply_timings_are_recorded_in_metrics() {
        let mut engine = FakeEngine::new();
        engine.reply = Reply {
            content: b"ok".to_vec(),
            prompt_tokens: 100,
            completion_tokens: 5,
            ttft_seconds: Some(0.5),
            decode_seconds: Some(1.0),
            prefill_seconds: Some(0.25),
            latency_seconds: 1.5,
            tpot_seconds: Some(0.25),
            drafted: 6,
            accepted: 4,
            rounds: 2,
            ..Reply::default()
        };
        let mut backend = backend(engine);
        let response = backend.handle(
            Route::ChatCompletions,
            &request(
                "POST",
                "/v1/chat/completions",
                r#"{"model":"served","messages":[{"role":"user","content":"hi"}]}"#,
            ),
            None,
        );
        assert_eq!(response.status, 200);
        let metrics = backend.handle(Route::Metrics, &request("GET", "/metrics", ""), None);
        let text = String::from_utf8(metrics.body).unwrap();
        for line in [
            "tensorfold:prompt_tokens_total 100",
            "tensorfold:generation_tokens_total 5",
            "tensorfold:mtp_drafted_total 6",
            "tensorfold:mtp_accepted_total 4",
            "tensorfold:decode_rounds_total 2",
            "tensorfold:request_prefill_seconds_sum 0.25",
            "tensorfold:request_decode_seconds_sum 1",
            "tensorfold:time_to_first_token_seconds_sum 0.5",
            "tensorfold:request_latency_seconds_sum 1.5",
            "tensorfold:request_time_per_output_token_seconds_sum 0.25",
        ] {
            assert!(text.contains(line), "missing {line} in:\n{text}");
        }
    }

    #[test]
    fn streaming_reply_writes_the_head_and_frames_to_the_writer() {
        let mut engine = FakeEngine::new();
        engine.deltas = vec![Delta::Content(b"hello".to_vec())];
        engine.reply = Reply {
            content: b"hello".to_vec(),
            prompt_tokens: 3,
            completion_tokens: 1,
            prefill_seconds: Some(0.25),
            decode_seconds: Some(0.5),
            ..Reply::default()
        };
        let mut backend = backend(engine);
        let mut out: Vec<u8> = Vec::new();
        let response = backend
            .handle_with(
                Route::ChatCompletions,
                &request(
                    "POST",
                    "/v1/chat/completions",
                    r#"{"model":"served","messages":[{"role":"user","content":"hi"}],"stream":true}"#,
                ),
                None,
                &mut out,
            )
            .unwrap();
        assert!(response.is_none());
        let text = String::from_utf8(out).unwrap();
        assert!(text.starts_with("HTTP/1.1 200 OK\r\n"));
        assert!(text.contains("Content-Type: text/event-stream"));
        assert!(text.contains("Connection: close"));
        assert!(text.contains("\"role\": \"assistant\""));
        assert!(text.contains("\"content\": \"hello\""));
        assert!(text.contains("\"finish_reason\": \"stop\""));
        assert!(text.contains("\"timings\""));
        assert!(text.contains("\"prompt_n\": 3"));
        assert!(text.ends_with("data: [DONE]\n\n"));
    }

    #[test]
    fn reply_extras_carry_the_llama_style_timings_block() {
        let mut engine = FakeEngine::new();
        engine.reply = Reply {
            content: b"ok".to_vec(),
            prompt_tokens: 100,
            completion_tokens: 4,
            cached_tokens: 10,
            prefill_seconds: Some(0.5),
            decode_seconds: Some(1.0),
            drafted: 6,
            accepted: 4,
            ..Reply::default()
        };
        let mut backend = backend(engine);
        let response = backend.handle(
            Route::ChatCompletions,
            &request(
                "POST",
                "/v1/chat/completions",
                r#"{"model":"served","messages":[{"role":"user","content":"hi"}]}"#,
            ),
            None,
        );
        let body = parse(&response);
        let timings = body.get(b"timings").unwrap();
        assert_eq!(int(timings.get(b"prompt_n").unwrap()), 100);
        assert_eq!(float(timings.get(b"prompt_ms").unwrap()), 500.0);
        assert_eq!(int(timings.get(b"predicted_n").unwrap()), 4);
        assert_eq!(float(timings.get(b"predicted_ms").unwrap()), 1000.0);
        assert_eq!(int(timings.get(b"cache_n").unwrap()), 10);
        assert_eq!(int(timings.get(b"draft_n").unwrap()), 6);
        assert_eq!(int(timings.get(b"draft_n_accepted").unwrap()), 4);
    }

    #[test]
    fn whole_body_carries_tool_calls_and_finish_reason() {
        let mut engine = FakeEngine::new();
        engine.reply = Reply {
            content: Vec::new(),
            finish_reason: "stop".to_string(),
            tool_calls: vec![ToolCall {
                id: b"call_0".to_vec(),
                name: b"get_weather".to_vec(),
                arguments: b"{\"city\":\"Moscow\"}".to_vec(),
            }],
            ..Reply::default()
        };
        let mut backend = backend(engine);
        let response = backend.handle(
            Route::ChatCompletions,
            &request(
                "POST",
                "/v1/chat/completions",
                r#"{"model":"served","messages":[{"role":"user","content":"hi"}]}"#,
            ),
            None,
        );
        let body = parse(&response);
        let choice = body.get(b"choices").unwrap().as_array().unwrap()[0].clone();
        assert_eq!(
            choice.get(b"finish_reason").unwrap().as_str().unwrap(),
            b"tool_calls"
        );
        let calls = choice
            .get(b"message")
            .unwrap()
            .get(b"tool_calls")
            .unwrap()
            .as_array()
            .unwrap();
        assert_eq!(calls.len(), 1);
        let call = calls[0].as_object().unwrap();
        assert_eq!(call.get(b"id").unwrap().as_str().unwrap(), b"call_0");
        assert_eq!(call.get(b"type").unwrap().as_str().unwrap(), b"function");
        let f = call.get(b"function").unwrap().as_object().unwrap();
        assert_eq!(f.get(b"name").unwrap().as_str().unwrap(), b"get_weather");
        assert_eq!(
            f.get(b"arguments").unwrap().as_str().unwrap(),
            b"{\"city\":\"Moscow\"}"
        );
    }

    #[test]
    fn stream_chunks_tool_call_deltas_and_finish_reason() {
        let mut engine = FakeEngine::new();
        engine.reply = Reply {
            content: Vec::new(),
            finish_reason: "stop".to_string(),
            tool_calls: vec![ToolCall {
                id: b"call_0".to_vec(),
                name: b"get_weather".to_vec(),
                arguments: b"{}".to_vec(),
            }],
            ..Reply::default()
        };
        engine.deltas = vec![
            Delta::ToolCall {
                index: 0,
                id: b"call_0".to_vec(),
                name: b"get_weather".to_vec(),
            },
            Delta::Arguments {
                index: 0,
                text: b"{}".to_vec(),
            },
        ];
        let mut backend = backend(engine);
        let response = backend.handle(
            Route::ChatCompletions,
            &request(
                "POST",
                "/v1/chat/completions",
                r#"{"model":"served","stream":true,"messages":[{"role":"user","content":"hi"}]}"#,
            ),
            None,
        );
        let text = String::from_utf8_lossy(&response.body).into_owned();
        assert!(text.contains("\"tool_calls\""), "{text}");
        assert!(text.contains("\"get_weather\""), "{text}");
        assert!(text.contains("\"arguments\": \"{}\""), "{text}");
        assert!(text.contains("\"finish_reason\": \"tool_calls\""), "{text}");
    }

    #[test]
    fn tokenize_prompt_and_detokenize_tokens() {
        let mut backend = backend(FakeEngine::new());
        let response = backend.handle(
            Route::Tokenize,
            &request("POST", "/tokenize", r#"{"prompt":"hi"}"#),
            None,
        );
        assert_eq!(response.status, 200);
        let body = parse(&response);
        assert_eq!(int(body.get(b"count").unwrap()), 2);
        let tokens = body.get(b"tokens").unwrap().as_array().unwrap();
        assert_eq!(int(&tokens[0]), 105);
        assert_eq!(int(&tokens[1]), 106);

        let detok = backend.handle(
            Route::Detokenize,
            &request("POST", "/detokenize", r#"{"tokens":[105,106]}"#),
            None,
        );
        assert_eq!(detok.status, 200);
        assert_eq!(
            parse(&detok).get(b"prompt").unwrap().as_str().unwrap(),
            b"hi"
        );

        let bad = backend.handle(
            Route::Tokenize,
            &request("POST", "/tokenize", "not json"),
            None,
        );
        assert_eq!(bad.status, 400);
        assert!(parse(&bad).get(b"error").is_some());
    }

    #[test]
    fn chat_non_stream_body_matches_the_openai_shape() {
        let mut engine = FakeEngine::new();
        engine.reply = Reply {
            content: b"hello".to_vec(),
            reasoning: b"thinking".to_vec(),
            finish_reason: "stop".to_string(),
            prompt_tokens: 11,
            completion_tokens: 2,
            cached_tokens: 3,
            reasoning_tokens: 1,
            stop_sequence: Some("END".to_string()),
            runtime: Some(Value::String(b"runtime".to_vec())),
            speculative: Some(Value::String(b"spec".to_vec())),
            ..Reply::default()
        };
        let mut backend = backend(engine);
        let response = backend.handle(
            Route::ChatCompletions,
            &request(
                "POST",
                "/v1/chat/completions",
                r#"{"model":"served","messages":[{"role":"user","content":"hi"}]}"#,
            ),
            None,
        );
        assert_eq!(response.status, 200);
        let body = parse(&response);
        assert!(body.get(b"id").unwrap().as_str().unwrap().starts_with(b"chatcmpl-"));
        assert_eq!(
            body.get(b"object").unwrap().as_str().unwrap(),
            b"chat.completion"
        );
        assert_eq!(body.get(b"model").unwrap().as_str().unwrap(), b"served");
        assert_eq!(int(body.get(b"created").unwrap()), 1234);
        let choice = &body.get(b"choices").unwrap().as_array().unwrap()[0];
        assert_eq!(int(choice.get(b"index").unwrap()), 0);
        let message = choice.get(b"message").unwrap();
        assert_eq!(message.get(b"role").unwrap().as_str().unwrap(), b"assistant");
        assert_eq!(message.get(b"content").unwrap().as_str().unwrap(), b"hello");
        assert_eq!(
            message.get(b"reasoning_content").unwrap().as_str().unwrap(),
            b"thinking"
        );
        assert_eq!(
            choice.get(b"finish_reason").unwrap().as_str().unwrap(),
            b"stop"
        );
        let usage = body.get(b"usage").unwrap();
        assert_eq!(int(usage.get(b"prompt_tokens").unwrap()), 11);
        assert_eq!(int(usage.get(b"completion_tokens").unwrap()), 2);
        assert_eq!(int(usage.get(b"total_tokens").unwrap()), 13);
        assert_eq!(
            int(
                usage
                    .get(b"prompt_tokens_details")
                    .unwrap()
                    .get(b"cached_tokens")
                    .unwrap()
            ),
            3
        );
        assert_eq!(
            int(
                usage
                    .get(b"completion_tokens_details")
                    .unwrap()
                    .get(b"reasoning_tokens")
                    .unwrap()
            ),
            1
        );
        assert_eq!(body.get(b"exact_mode").unwrap().as_str().unwrap(), b"exact");
        assert_eq!(
            body.get(b"stop_sequence").unwrap().as_str().unwrap(),
            b"END"
        );
        assert_eq!(
            body.get(b"tensorfold").unwrap().as_str().unwrap(),
            b"runtime"
        );
        assert_eq!(body.get(b"speculative").unwrap().as_str().unwrap(), b"spec");
    }

    #[test]
    fn completions_non_stream_uses_text_and_null_logprobs() {
        let mut engine = FakeEngine::new();
        engine.reply = Reply {
            content: b"world".to_vec(),
            finish_reason: "length".to_string(),
            prompt_tokens: 4,
            completion_tokens: 1,
            ..Reply::default()
        };
        let mut backend = backend(engine);
        let response = backend.handle(
            Route::Completions,
            &request("POST", "/v1/completions", r#"{"prompt":"hi"}"#),
            None,
        );
        assert_eq!(response.status, 200);
        let body = parse(&response);
        assert!(body.get(b"id").unwrap().as_str().unwrap().starts_with(b"cmpl-"));
        assert_eq!(
            body.get(b"object").unwrap().as_str().unwrap(),
            b"text_completion"
        );
        let choice = &body.get(b"choices").unwrap().as_array().unwrap()[0];
        assert_eq!(choice.get(b"text").unwrap().as_str().unwrap(), b"world");
        assert_eq!(
            choice.get(b"finish_reason").unwrap().as_str().unwrap(),
            b"length"
        );
        assert!(choice.get(b"logprobs").unwrap().is_null());
        assert_eq!(body.get(b"exact_mode").unwrap().as_str().unwrap(), b"exact");
    }

    #[test]
    fn stream_sse_emits_role_content_finish_and_done() {
        let mut engine = FakeEngine::new();
        engine.deltas = vec![
            Delta::Reasoning(b"think".to_vec()),
            Delta::Content(b"hello".to_vec()),
        ];
        engine.reply = Reply {
            content: b"hello".to_vec(),
            reasoning: b"think".to_vec(),
            finish_reason: "stop".to_string(),
            prompt_tokens: 5,
            completion_tokens: 2,
            cached_tokens: 1,
            reasoning_tokens: 1,
            ..Reply::default()
        };
        let mut backend = backend(engine);
        let response = backend.handle(
            Route::ChatCompletions,
            &request(
                "POST",
                "/v1/chat/completions",
                r#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#,
            ),
            None,
        );
        assert_eq!(response.status, 200);
        assert_eq!(response.header("Content-Type"), Some("text/event-stream"));
        let text = String::from_utf8(response.body).unwrap();
        assert!(text.contains("\"role\": \"assistant\""));
        assert!(text.contains("\"reasoning_content\": \"think\""));
        assert!(text.contains("\"content\": \"hello\""));
        assert!(text.contains("\"finish_reason\": \"stop\""));
        assert!(text.contains("\"usage\""));
        assert!(text.ends_with("data: [DONE]\n\n"));
    }

    #[test]
    fn stream_separate_usage_emits_usage_only_chunk() {
        let mut engine = FakeEngine::new();
        engine.deltas = vec![Delta::Content(b"hi".to_vec())];
        engine.reply = Reply {
            content: b"hi".to_vec(),
            prompt_tokens: 3,
            completion_tokens: 1,
            ..Reply::default()
        };
        let mut backend = backend(engine);
        let response = backend.handle(
            Route::ChatCompletions,
            &request(
                "POST",
                "/v1/chat/completions",
                r#"{"messages":[{"role":"user","content":"hi"}],"stream":true,"stream_options":{"include_usage":true}}"#,
            ),
            None,
        );
        let text = String::from_utf8(response.body).unwrap();
        assert!(text.contains("\"choices\": []"));
        assert!(text.contains("\"usage\""));
        assert!(text.ends_with("data: [DONE]\n\n"));
    }

    #[test]
    fn plan_refusal_returns_400_error_response() {
        let mut backend = backend(FakeEngine::new());
        let response = backend.handle(
            Route::ChatCompletions,
            &request(
                "POST",
                "/v1/chat/completions",
                r#"{"messages":[{"role":"user","content":"hi"}],"cache_salt":5}"#,
            ),
            None,
        );
        assert_eq!(response.status, 400);
        let body = parse(&response);
        let error = body.get(b"error").unwrap();
        assert_eq!(
            error.get(b"type").unwrap().as_str().unwrap(),
            b"invalid_request_error"
        );
        assert!(error.get(b"message").unwrap().as_str().is_some());
    }

    #[test]
    fn engine_failure_returns_500_fail_response() {
        let mut engine = FakeEngine::new();
        engine.fail = Some(Cx::new(Kind::Server, "the reply failed"));
        let mut backend = backend(engine);
        let response = backend.handle(
            Route::ChatCompletions,
            &request(
                "POST",
                "/v1/chat/completions",
                r#"{"messages":[{"role":"user","content":"hi"}]}"#,
            ),
            None,
        );
        assert_eq!(response.status, 500);
        let body = parse(&response);
        assert_eq!(
            body.get(b"error")
                .unwrap()
                .get(b"message")
                .unwrap()
                .as_str()
                .unwrap(),
            b"the reply failed"
        );
    }

    #[test]
    fn engine_failure_after_deltas_streams_error_frame_and_done() {
        let mut engine = FakeEngine::new();
        engine.deltas = vec![Delta::Content(b"hi".to_vec())];
        engine.fail = Some(Cx::new(Kind::Server, "stream failed"));
        engine.fail_after = Some(1);
        let mut backend = backend(engine);
        let response = backend.handle(
            Route::ChatCompletions,
            &request(
                "POST",
                "/v1/chat/completions",
                r#"{"messages":[{"role":"user","content":"hi"}],"stream":true}"#,
            ),
            None,
        );
        assert_eq!(response.status, 200);
        let text = String::from_utf8(response.body).unwrap();
        assert!(text.contains("\"content\": \"hi\""));
        assert!(text.contains("\"error\""));
        assert!(text.ends_with("data: [DONE]\n\n"));
    }

    #[test]
    fn metrics_request_counter_increments_per_chat_request() {
        let mut backend = backend(FakeEngine::new());
        let key = matched("cli-1");
        let req = request(
            "POST",
            "/v1/chat/completions",
            r#"{"messages":[{"role":"user","content":"hi"}]}"#,
        );
        assert_eq!(
            backend
                .handle(Route::ChatCompletions, &req, Some(&key))
                .status,
            200
        );
        assert_eq!(
            backend
                .handle(Route::ChatCompletions, &req, Some(&key))
                .status,
            200
        );
        assert!(backend
            .metrics
            .lock()
            .unwrap()
            .requests
            .contains(&("cli-1".to_string(), 200, 2)));
    }

    #[test]
    fn unimplemented_route_returns_501() {
        let mut backend = backend(FakeEngine::new());
        let response = backend.handle(Route::Embeddings, &request("POST", "/v1/embeddings", "{}"), None);
        assert_eq!(response.status, 501);
        let body = parse(&response);
        let error = body.get(b"error").unwrap();
        assert_eq!(
            error.get(b"message").unwrap().as_str().unwrap(),
            b"route not implemented by this backend"
        );
        assert_eq!(
            error.get(b"type").unwrap().as_str().unwrap(),
            b"invalid_request_error"
        );
    }
}
