//! Pure request planning for `/v1/chat/completions` and `/v1/completions` and the OpenAI error helpers.
//! Mirrors the request-side parts of `openai.zig` without a live engine or socket.

use tf_json::{Object, Options, Value};

use crate::errors::{Cx, Kind};
use crate::fields;
use crate::grammar_pure;
use crate::py_str::py_str;
use crate::tool_specs;

pub use crate::errors::{error_body, wrap_error};

/// Decodes token ids to their exact text bytes (the server's tokenizer); nested prompt token-id arrays use it.
pub type DecodeIds = fn(&[u32]) -> Vec<u8>;

/// The server capabilities and names the planner checks against.
#[derive(Clone, Debug)]
pub struct PlanConfig {
    pub served_name: String,
    pub model_ids: Vec<String>,
    /// Vocabulary size used to check completion prompt token ids.
    pub vocab: u32,
    pub needs_user_after_tool: bool,
    pub effort_levels: Vec<&'static str>,
    /// Whether this model/backend supports logprobs at all.
    pub logprobs: bool,
    /// Whether each token's exact bytes are available (needed for exact logprob rows).
    pub exact_token_bytes: bool,
    pub prompt_logprobs: bool,
    pub strict: bool,
    pub decode_ids: Option<DecodeIds>,
    /// The engine serves images (`Info.lane_vision` or `Info.vision`): image content parts are passed through to the
    /// template instead of refused.
    pub images: bool,
}

impl Default for PlanConfig {
    fn default() -> Self {
        Self {
            served_name: String::new(),
            model_ids: Vec::new(),
            vocab: 0,
            needs_user_after_tool: false,
            effort_levels: Vec::new(),
            logprobs: false,
            exact_token_bytes: true,
            prompt_logprobs: false,
            strict: false,
            decode_ids: None,
            images: false,
        }
    }
}

impl PlanConfig {
    pub fn new(served_name: &str, vocab: u32) -> Self {
        Self {
            served_name: served_name.to_string(),
            vocab,
            ..Self::default()
        }
    }
}

/// A completion prompt: token ids as given, or the text form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Prompt {
    Text(Vec<u8>),
    Ids(Vec<u32>),
}

/// What a chat or completion route hands the engine.
#[derive(Clone, Debug)]
pub struct ChatInput {
    pub messages: Value,
    pub tools: Vec<Value>,
    pub prompt: Option<Prompt>,
    pub token_ids: bool,
    pub cache_salt: Option<Vec<u8>>,
    pub max_tokens: Option<i64>,
    pub temperature: f64,
    pub fields: Value,
    pub prompt_logprobs: Option<u8>,
    pub logprobs: Option<u8>,
    pub id: Option<Vec<u8>>,
}

impl Default for ChatInput {
    fn default() -> Self {
        Self {
            messages: Value::Array(Vec::new()),
            tools: Vec::new(),
            prompt: None,
            token_ids: false,
            cache_salt: None,
            max_tokens: None,
            temperature: 0.0,
            fields: Value::Object(Object::new()),
            prompt_logprobs: None,
            logprobs: None,
            id: None,
        }
    }
}

/// Everything checked before a reply starts: the engine input and response shape switches.
#[derive(Clone, Debug)]
pub struct Plan {
    pub input: ChatInput,
    pub stream: bool,
    pub separate_usage: bool,
    pub single_tool_call: bool,
    pub named: String,
}

fn field<'a>(v: &'a Value, key: &[u8]) -> Option<&'a Value> {
    match v.get(key) {
        Some(Value::Null) | None => None,
        Some(found) => Some(found),
    }
}

fn truthy_field(v: &Value, key: &[u8]) -> bool {
    v.get(key).is_some_and(Value::truthy)
}

/// `replyModel`: the requested model when this endpoint answers to it, else the served name.
pub fn reply_model(served_name: &str, model_ids: &[String], body: &Value) -> String {
    if let Some(Value::String(m)) = body.get(b"model") {
        if let Ok(requested) = std::str::from_utf8(m) {
            for known in model_ids {
                if known == requested {
                    return requested.to_string();
                }
            }
        }
    }
    served_name.to_string()
}

/// `chatInput`: a chat body checked as a chat completion's is.
pub fn chat_input(config: &PlanConfig, raw: &Value) -> Result<ChatInput, Cx> {
    Ok(plan(raw, true, config)?.input)
}

/// `plan`: everything validated before a reply starts.
pub fn plan(body: &Value, is_chat: bool, config: &PlanConfig) -> Result<Plan, Cx> {
    let body = fields::parse_numbers(body, config.strict)?;
    fields::validate_modalities(&body)?;
    // Rows need each token's exact bytes: a tokenizer whose decoding depends on context cannot give them.
    let asked = if is_chat {
        truthy_field(&body, b"logprobs")
    } else {
        field(&body, b"logprobs").is_some()
    };
    let exact_bytes = asked && config.logprobs && config.exact_token_bytes;
    let logprobs = if is_chat {
        fields::probability_options(&body, exact_bytes)?
    } else {
        fields::legacy_logprobs(&body, exact_bytes)?
    };

    let mut input = ChatInput::default();
    if is_chat {
        input.messages = normalize_messages(
            body.get(b"messages"),
            "system",
            config.needs_user_after_tool,
            config.images,
        )?;
        input.tools = tool_specs::active(body.get(b"tools"), body.get(b"tool_choice"))?;
    } else if let Some(m) = body.get(b"messages") {
        if let Some(items) = m.as_array() {
            if !items.is_empty() {
                input.messages = normalize_messages(
                    Some(m),
                    "system",
                    config.needs_user_after_tool,
                    config.images,
                )?;
            }
        }
    }
    if !is_chat && input.messages.as_array().map_or(true, |items| items.is_empty()) {
        input.prompt = Some(legacy_prompt_with(
            body.get(b"prompt"),
            config.vocab,
            config.decode_ids,
        )?);
    }
    input.token_ids = body.get(b"return_token_ids").is_some_and(Value::truthy);
    if let Some(v) = body.get(b"cache_salt") {
        match v {
            Value::Null => {}
            Value::String(t) if !t.is_empty() => input.cache_salt = Some(t.clone()),
            _ => return Err(Cx::refuse("cache_salt must be a non-empty string")),
        }
    }
    input.max_tokens = max_tokens(&body);
    if let Some(t) = body.get(b"temperature") {
        if t.truthy() {
            input.temperature = match t {
                Value::Float(f) => *f,
                Value::Int(text) | Value::NumberString(text) => {
                    std::str::from_utf8(text)
                        .ok()
                        .and_then(|s| s.parse::<f64>().ok())
                        .unwrap_or(0.0)
                }
                _ => 0.0,
            };
        }
    }

    let mut sampling = Object::new();
    for key in SAMPLING_FIELDS
        .iter()
        .copied()
        .chain(grammar_pure::FIELDS.iter().copied())
    {
        if let Some(v) = body.get(key.as_bytes()) {
            sampling.insert(key.as_bytes().to_vec(), v.clone());
        }
    }
    grammar_refusal(&body)?;
    if !input.tools.is_empty() && tool_specs::choice_requires_call(body.get(b"tool_choice")) {
        sampling.insert_static(b"tool_call_required", Value::Bool(true));
    }
    if let Some(p) = field(&body, b"parallel_tool_calls") {
        if matches!(p, Value::Bool(false)) {
            sampling.insert_static(b"tool_call_single", Value::Bool(true));
        }
    }
    let thinking = fields::thinking_fields(&body, &config.effort_levels)?;
    if let Some(effort) = thinking.effort {
        sampling.insert_static(
            b"reasoning_effort",
            Value::String(effort.into_bytes()),
        );
    }
    if let Some(on) = thinking.enable {
        sampling.insert_static(b"enable_thinking", Value::Bool(on));
    }
    input.fields = Value::Object(sampling);

    let streamed = body.get(b"stream").is_some_and(Value::truthy);
    input.prompt_logprobs =
        fields::prompt_logprobs(&body, !is_chat, streamed, config.prompt_logprobs)?;
    if logprobs.is_some() {
        // Rows describe the plain reply text, so nothing may reshape it.
        let structured = grammar_pure::FIELDS
            .iter()
            .any(|key| truthy_field(&body, key.as_bytes()));
        if !input.tools.is_empty()
            || truthy_field(&body, b"stop")
            || structured
            || truthy_field(&body, b"thinking_budget")
        {
            return Err(Cx::refuse(
                "logprobs support chat without tools, stop strings, structured output or a thinking budget",
            ));
        }
    }
    input.logprobs = logprobs;

    let mut single_tool_call = false;
    if let Some(p) = field(&body, b"parallel_tool_calls") {
        match p {
            Value::Bool(single) => single_tool_call = !*single,
            _ => return Err(Cx::refuse("parallel_tool_calls must be a boolean")),
        }
    }
    let options = body.get(b"stream_options");
    let separate_usage = matches!(
        options,
        Some(Value::Object(o)) if o.get(b"include_usage").is_some_and(Value::truthy)
    );
    Ok(Plan {
        input,
        stream: streamed,
        separate_usage,
        single_tool_call,
        named: reply_model(&config.served_name, &config.model_ids, &body),
    })
}

const SAMPLING_FIELDS: [&str; 10] = [
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "seed",
    "priority",
    "draft",
    "thinking_budget",
    "ignore_eos",
    "stop",
];

fn max_tokens(body: &Value) -> Option<i64> {
    // `body.get("max_tokens") or body.get("max_completion_tokens")`: both are ints or None by now.
    let first = body.get(b"max_tokens");
    let max = if first.is_some_and(Value::truthy) {
        first
    } else {
        body.get(b"max_completion_tokens")
    };
    match max {
        Some(Value::Int(text)) => Some(match std::str::from_utf8(text).ok().and_then(|s| s.parse::<i64>().ok()) {
            Some(n) => n,
            None if text.first() == Some(&b'-') => -1,
            None => i32::MAX as i64,
        }),
        Some(Value::Null) | None => None,
        _ => Some(0),
    }
}

/// A completion's prompt as the model reads it: token ids as given, anything else as text.
pub fn legacy_prompt(prompt: Option<&Value>, vocab: u32) -> Result<Prompt, Cx> {
    legacy_prompt_with(prompt, vocab, None)
}

/// Like `legacy_prompt`, with an optional tokenizer for nested token-id arrays.
pub fn legacy_prompt_with(
    prompt: Option<&Value>,
    vocab: u32,
    decode: Option<DecodeIds>,
) -> Result<Prompt, Cx> {
    let Some(p) = prompt else {
        return Ok(Prompt::Text(Vec::new()));
    };
    if let Value::Array(items) = p {
        if !items.is_empty() && all_ints(items) {
            let mut ids = Vec::with_capacity(items.len());
            for item in items {
                ids.push(prompt_id(vocab, item)?);
            }
            return Ok(Prompt::Ids(ids));
        }
    }
    Ok(Prompt::Text(prompt_text(p, vocab, decode)?))
}

/// A prompt token id, refused unless it is an integer inside the vocabulary.
pub fn prompt_id(vocab: u32, t: &Value) -> Result<u32, Cx> {
    let n = match t {
        Value::Int(text) => std::str::from_utf8(text).ok().and_then(|s| s.parse::<i64>().ok()),
        _ => None,
    };
    let Some(n) = n else {
        return Err(Cx::new(
            Kind::Request,
            format!(
                "prompt token ids must be integers in the valid range 0 to {}",
                vocab as i64 - 1
            ),
        ));
    };
    if n < 0 || n >= vocab as i64 {
        return Err(Cx::new(
            Kind::Request,
            format!(
                "prompt token ids must be integers in the valid range 0 to {}",
                vocab as i64 - 1
            ),
        ));
    }
    Ok(n as u32)
}

fn all_ints(items: &[Value]) -> bool {
    items
        .iter()
        .all(|t| matches!(t, Value::Int(_) | Value::Bool(_)))
}

fn prompt_text(p: &Value, vocab: u32, decode: Option<DecodeIds>) -> Result<Vec<u8>, Cx> {
    match p {
        Value::String(s) => Ok(s.clone()),
        Value::Null => Ok(Vec::new()),
        Value::Array(items) => {
            if !items.is_empty() && all_ints(items) {
                let mut ids = Vec::with_capacity(items.len());
                for item in items {
                    ids.push(prompt_id(vocab, item)?);
                }
                if let Some(decode) = decode {
                    return Ok(decode(&ids));
                }
                return Err(Cx::other("no tokenizer available to decode prompt token ids"));
            }
            let mut out = Vec::new();
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(b'\n');
                }
                out.extend_from_slice(&prompt_text(item, vocab, decode)?);
            }
            Ok(out)
        }
        other => Ok(py_str(other)),
    }
}

const ROLES: [&[u8]; 5] = [b"system", b"developer", b"user", b"assistant", b"tool"];
const TRIM_CHARS: &[u8] = b" \t\n\r\x0b\x0c";

fn is_role(role: Option<&Value>) -> Option<&[u8]> {
    let Value::String(bytes) = role? else {
        return None;
    };
    ROLES
        .iter()
        .any(|name| *name == bytes.as_slice())
        .then(|| bytes.as_slice())
}

fn with_field(obj: &Object, key: &[u8], value: Value) -> Object {
    let mut copy = obj.clone();
    copy.insert(key.to_vec(), value);
    copy
}

fn trim_bytes(mut bytes: &[u8]) -> &[u8] {
    while let Some((&first, rest)) = bytes.split_first() {
        if TRIM_CHARS.contains(&first) {
            bytes = rest;
        } else {
            break;
        }
    }
    while let Some((&last, rest)) = bytes.split_last() {
        if TRIM_CHARS.contains(&last) {
            bytes = rest;
        } else {
            break;
        }
    }
    bytes
}

/// `normalize_messages`: leading system/developer text merged, later ones kept as the late system role; a template
/// needing a user query gains one after a trailing tool run. With `images`, image content parts are kept in the
/// message's content array (the template renders them through its image hook); without, they are refused.
pub fn normalize_messages(
    messages: Option<&Value>,
    late_system: &str,
    needs_user_after_tool: bool,
    images: bool,
) -> Result<Value, Cx> {
    let Some(Value::Array(list)) = messages else {
        return Err(Cx::refuse("messages must be a non-empty list"));
    };
    if list.is_empty() {
        return Err(Cx::refuse("messages must be a non-empty list"));
    }
    let mut out: Vec<Value> = Vec::new();
    let mut instructions: Vec<Object> = Vec::new();
    for message in list {
        let Some(obj) = message.as_object() else {
            return Err(Cx::refuse("each message must be an object"));
        };
        let Some(role) = is_role(obj.get(b"role")) else {
            return Err(Cx::refuse(
                "message role must be system, developer, user, assistant or tool",
            ));
        };
        if fields::has_media(message) {
            return Err(Cx::refuse(
                "this server accepts text only; image, audio and video inputs are unsupported",
            ));
        }
        let content = obj.get(b"content");
        let mut item = if let Some(Value::Array(parts)) = content {
            let mut text: Vec<u8> = Vec::new();
            let mut has_image = false;
            for part in parts {
                let kind = part
                    .as_object()
                    .and_then(|po| po.get(b"type"))
                    .and_then(Value::as_str);
                match kind {
                    Some(b"text") | Some(b"input_text") | Some(b"output_text") => {
                        if let Some(t) = part.get(b"text") {
                            let Value::String(t) = t else {
                                return Err(Cx::refuse(
                                    "a text content part must contain a text string",
                                ));
                            };
                            text.extend_from_slice(t);
                        }
                    }
                    Some(b"image_url") | Some(b"image") | Some(b"input_image") if images => {
                        has_image = true;
                    }
                    _ => {
                        return Err(Cx::refuse(
                            "this server accepts text parts only; image, audio and video inputs are unsupported",
                        ));
                    }
                }
            }
            if has_image {
                obj.clone()
            } else {
                with_field(obj, b"content", Value::String(text))
            }
        } else if content.is_none() || matches!(content, Some(Value::Null)) {
            with_field(obj, b"content", Value::String(Vec::new()))
        } else if !matches!(content, Some(Value::String(_))) {
            return Err(Cx::refuse(
                "message content must be text or an array of text parts",
            ));
        } else {
            obj.clone()
        };
        if role == b"system" || role == b"developer" {
            if out.is_empty() {
                instructions.push(item);
                continue;
            }
            if role != late_system.as_bytes() {
                item = with_field(&item, b"role", Value::String(late_system.as_bytes().to_vec()));
            }
        }
        out.push(Value::Object(item));
    }
    if !instructions.is_empty() {
        let mut joined: Vec<u8> = Vec::new();
        for (i, message) in instructions.iter().enumerate() {
            if i > 0 {
                joined.extend_from_slice(b"\n\n");
            }
            if let Some(Value::String(content)) = message.get(b"content") {
                joined.extend_from_slice(content);
            }
        }
        let mut first = with_field(&instructions[0], b"role", Value::String(b"system".to_vec()));
        first.insert_static(b"content", Value::String(joined));
        out.insert(0, Value::Object(first));
    }
    if needs_user_after_tool {
        let mut has_query = false;
        let mut last_tool: Option<usize> = None;
        for (i, message) in out.iter().enumerate() {
            let Some(role) = message.get(b"role").and_then(Value::as_str) else {
                continue;
            };
            if role == b"user" {
                let content = message.get(b"content");
                let is_query = match content {
                    Some(Value::String(text)) => {
                        let trimmed = trim_bytes(text);
                        !(trimmed.starts_with(b"<tool_response>")
                            && trimmed.ends_with(b"</tool_response>"))
                    }
                    Some(Value::Array(_)) => true,
                    _ => false,
                };
                if is_query {
                    has_query = true;
                }
            } else if role == b"tool" {
                last_tool = Some(i);
            }
        }
        if !has_query {
            let at = last_tool.map_or(out.len(), |i| i + 1);
            let mut turn = Object::new();
            turn.insert_static(b"role", Value::String(b"user".to_vec()));
            turn.insert_static(
                b"content",
                Value::String(b"(tool results above)".to_vec()),
            );
            out.insert(at, Value::Object(turn));
        }
    }
    Ok(Value::Array(out))
}

/// A structured-output request validated as the engine's grammar compiler checks it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GrammarSpec {
    pub kind: grammar_pure::Kind,
    pub text: Vec<u8>,
    pub field: &'static str,
}

fn bare_message(full: &str) -> &str {
    match full.rfind(": line ") {
        Some(at) => &full[..at],
        None => full,
    }
}

fn py_repr_value(v: Option<&Value>) -> String {
    match v {
        None | Some(Value::Null) => "None".to_string(),
        Some(Value::Bool(b)) => {
            if *b {
                "True".to_string()
            } else {
                "False".to_string()
            }
        }
        Some(Value::Int(t)) | Some(Value::NumberString(t)) => {
            String::from_utf8_lossy(t).into_owned()
        }
        Some(Value::Float(f)) => {
            if f.is_nan() {
                "nan".to_string()
            } else if f.is_infinite() {
                if *f > 0.0 { "inf" } else { "-inf" }.to_string()
            } else {
                String::from_utf8_lossy(&tf_json::float_repr(*f)).into_owned()
            }
        }
        Some(Value::String(s)) => tf_engine_host::http_conn::py_repr(s),
        Some(Value::Array(items)) => format!(
            "[{}]",
            items
                .iter()
                .map(|item| py_repr_value(Some(item)))
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Some(Value::Object(obj)) => format!(
            "{{{}}}",
            obj.iter()
                .map(|(k, v)| format!(
                    "{}: {}",
                    tf_engine_host::http_conn::py_repr(k),
                    py_repr_value(Some(v))
                ))
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn schema_text(raw: &Value, where_: &str) -> Result<Vec<u8>, Cx> {
    let mut value = raw.clone();
    if let Value::String(s) = raw {
        match tf_json::parse_text(s) {
            Ok(v) => value = v,
            Err(e) => {
                return Err(Cx::new(
                    Kind::Request,
                    format!("{where_} is not valid JSON: {}", bare_message(&e)),
                ));
            }
        }
    }
    if let Value::Bool(b) = &value {
        value = if *b {
            Value::Object(Object::new())
        } else {
            Value::Null
        };
    }
    if value.as_object().is_none() {
        return Err(Cx::new(
            Kind::Request,
            format!("{where_} must be a JSON schema object"),
        ));
    }
    Ok(tf_json::stringify(
        &value,
        Options {
            ascii: false,
            compact: false,
        },
    ))
}

fn grammar_text(v: &Value, where_: &str) -> Result<Vec<u8>, Cx> {
    match v {
        Value::String(s) if !s.is_empty() => Ok(s.clone()),
        _ => Err(Cx::new(
            Kind::Request,
            format!("{where_} must be a non-empty string"),
        )),
    }
}

fn grammar_choices(v: &Value, where_: &str) -> Result<Vec<u8>, Cx> {
    let ok = matches!(
        v,
        Value::Array(items)
            if !items.is_empty()
                && items.iter().all(|c| matches!(c, Value::String(s) if !s.is_empty()))
    );
    if !ok {
        return Err(Cx::new(
            Kind::Request,
            format!("{where_} must be a non-empty list of non-empty strings"),
        ));
    }
    Ok(tf_json::stringify(
        v,
        Options {
            ascii: false,
            compact: false,
        },
    ))
}

fn grammar_read(kind: grammar_pure::Kind, v: &Value, where_: &str) -> Result<Vec<u8>, Cx> {
    match kind {
        grammar_pure::Kind::JsonSchema => schema_text(v, where_),
        grammar_pure::Kind::Choice => grammar_choices(v, where_),
        _ => grammar_text(v, where_),
    }
}

/// `grammar.spec`: the body's structured-output request, None for plain text.
pub fn grammar_spec(body: &Value) -> Result<Option<GrammarSpec>, Cx> {
    if let Some(rf) = field(body, b"response_format") {
        if rf.as_object().is_none() {
            return Err(Cx::refuse(
                "response_format must be an object such as {\"type\": \"json_object\"}",
            ));
        }
        let kind = rf.get(b"type");
        let name: &[u8] = match kind {
            Some(Value::String(s)) => s,
            _ => b"",
        };
        if name == b"json_object" {
            return Ok(Some(GrammarSpec {
                kind: grammar_pure::Kind::Json,
                text: Vec::new(),
                field: "response_format",
            }));
        }
        if name == b"json_schema" {
            let Some(schema) = rf.get(b"json_schema").and_then(|js| field(js, b"schema")) else {
                return Err(Cx::refuse(
                    "response_format json_schema needs json_schema.schema (a JSON schema object)",
                ));
            };
            return Ok(Some(GrammarSpec {
                kind: grammar_pure::Kind::JsonSchema,
                text: schema_text(schema, "response_format json_schema.schema")?,
                field: "response_format",
            }));
        }
        if name != b"text" {
            return Err(Cx::new(
                Kind::Request,
                format!(
                    "response_format type must be text, json_object or json_schema, not {}",
                    py_repr_value(kind)
                ),
            ));
        }
    }
    let guided: [(&str, grammar_pure::Kind); 4] = [
        ("guided_json", grammar_pure::Kind::JsonSchema),
        ("guided_regex", grammar_pure::Kind::Regex),
        ("guided_choice", grammar_pure::Kind::Choice),
        ("guided_grammar", grammar_pure::Kind::Grammar),
    ];
    for (name, kind) in guided {
        if let Some(v) = field(body, name.as_bytes()) {
            return Ok(Some(GrammarSpec {
                kind,
                text: grammar_read(kind, v, name)?,
                field: name,
            }));
        }
    }
    let Some(so) = field(body, b"structured_outputs") else {
        return Ok(None);
    };
    let Some(so_obj) = so.as_object() else {
        return Err(Cx::refuse(
            "structured_outputs must be an object such as {\"json\": {...}}",
        ));
    };
    let mut given: Vec<&[u8]> = Vec::new();
    for (k, v) in so_obj.iter() {
        if !matches!(v, Value::Null) && !matches!(v, Value::Bool(false)) {
            given.push(k);
        }
    }
    given.sort();
    let known: [(&str, grammar_pure::Kind); 4] = [
        ("json", grammar_pure::Kind::JsonSchema),
        ("regex", grammar_pure::Kind::Regex),
        ("choice", grammar_pure::Kind::Choice),
        ("grammar", grammar_pure::Kind::Grammar),
    ];
    let other: Vec<String> = given
        .iter()
        .filter(|k| {
            !known.iter().any(|(name, _)| name.as_bytes() == **k)
                && **k != b"json_object".as_slice()
        })
        .map(|k| String::from_utf8_lossy(k).into_owned())
        .collect();
    if !other.is_empty() {
        return Err(Cx::new(
            Kind::Request,
            format!(
                "structured_outputs {} is not supported: use json, json_object, regex, choice or grammar",
                other.join(", ")
            ),
        ));
    }
    for k in &given {
        for (name, kind) in known {
            if name.as_bytes() == *k {
                let where_ = format!("structured_outputs.{}", String::from_utf8_lossy(k));
                let v = so_obj.get(*k).unwrap();
                return Ok(Some(GrammarSpec {
                    kind,
                    text: grammar_read(kind, v, &where_)?,
                    field: "structured_outputs",
                }));
            }
        }
    }
    if so_obj.get(b"json_object").is_some_and(Value::truthy) {
        return Ok(Some(GrammarSpec {
            kind: grammar_pure::Kind::Json,
            text: Vec::new(),
            field: "structured_outputs",
        }));
    }
    Ok(None)
}

/// `grammar.refusal`: a malformed grammar, or one beside a required call, refused before any header.
pub fn grammar_refusal(body: &Value) -> Result<(), Cx> {
    let Some(spec) = grammar_spec(body)? else {
        return Ok(());
    };
    if body.get(b"tools").is_some_and(Value::truthy)
        && tool_specs::choice_requires_call(body.get(b"tool_choice"))
    {
        return Err(Cx::new(
            Kind::Request,
            format!(
                "{} cannot be combined with tool_choice \"required\" or a named function: send one",
                spec.field
            ),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::errors::Kind;

    fn json(text: &[u8]) -> Value {
        tf_json::parse(text).unwrap()
    }

    fn config() -> PlanConfig {
        PlanConfig::new("served", 100)
    }

    fn chat(cfg: &PlanConfig, body: &[u8]) -> Result<Plan, Cx> {
        plan(&json(body), true, cfg)
    }

    fn completions(cfg: &PlanConfig, body: &[u8]) -> Result<Plan, Cx> {
        plan(&json(body), false, cfg)
    }

    fn body(extra: &str) -> Vec<u8> {
        format!(
            "{{\"messages\":[{{\"role\":\"user\",\"content\":\"hi\"}}]{extra}}}"
        )
        .into_bytes()
    }

    #[test]
    fn image_parts_pass_through_only_when_images_are_served() {
        let body = br#"{"messages":[{"role":"user","content":[{"type":"text","text":"what is it?"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]}]}"#;
        let cfg = config();
        let refused = chat(&cfg, body).unwrap_err();
        assert_eq!(refused.kind, Kind::Request);
        let mut with_images = config();
        with_images.images = true;
        let p = chat(&with_images, body).unwrap();
        let messages = p.input.messages.as_array().unwrap();
        let parts = messages[0].get(b"content").and_then(Value::as_array).unwrap();
        assert_eq!(parts.len(), 2);
        assert_eq!(
            parts[1].get(b"image_url").and_then(|v| v.get(b"url")).and_then(Value::as_str),
            Some(b"data:image/png;base64,AAAA".as_slice())
        );
        // A text-only message still flattens to a string with images served.
        let p = chat(
            &with_images,
            br#"{"messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}]}"#,
        )
        .unwrap();
        let messages = p.input.messages.as_array().unwrap();
        assert_eq!(
            messages[0].get(b"content").and_then(Value::as_str),
            Some(b"ab".as_slice())
        );
    }

    #[test]
    fn minimal_chat_body_plans_defaults() {
        let cfg = config();
        let p = chat(
            &cfg,
            br#"{"messages":[{"role":"user","content":"hi"}]}"#,
        )
        .unwrap();
        let messages = p.input.messages.as_array().unwrap();
        assert_eq!(messages.len(), 1);
        assert_eq!(
            messages[0].get(b"content").and_then(Value::as_str),
            Some(b"hi".as_slice())
        );
        assert!(p.input.tools.is_empty());
        assert!(p.input.prompt.is_none());
        assert_eq!(p.input.max_tokens, None);
        assert_eq!(p.input.temperature, 0.0);
        assert_eq!(p.input.fields.as_object().unwrap().len(), 0);
        assert!(!p.input.token_ids);
        assert_eq!(p.input.logprobs, None);
        assert_eq!(p.input.prompt_logprobs, None);
        assert_eq!(p.input.cache_salt, None);
        assert_eq!(p.input.id, None);
        assert!(!p.stream);
        assert!(!p.separate_usage);
        assert!(!p.single_tool_call);
        assert_eq!(p.named, "served");
    }

    #[test]
    fn non_object_body_is_refused() {
        let cfg = config();
        let err = plan(&json(b"[]"), true, &cfg).unwrap_err();
        assert_eq!(err.kind, Kind::Other);
        assert_eq!(err.message, "'list' object has no attribute 'get'");

        let err = plan(&json(b"\"x\""), true, &cfg).unwrap_err();
        assert_eq!(err.kind, Kind::Other);
        assert_eq!(err.message, "'str' object has no attribute 'get'");

        let err = chat(&cfg, br#"{"messages":[]}"#).unwrap_err();
        assert_eq!(err.kind, Kind::Request);
        assert_eq!(err.message, "messages must be a non-empty list");
    }

    #[test]
    fn max_tokens_and_max_completion_tokens_precedence() {
        let cfg = config();
        let max = |extra: &str| chat(&cfg, &body(extra)).unwrap().input.max_tokens;
        assert_eq!(max(""), None);
        assert_eq!(max(",\"max_tokens\":5"), Some(5));
        assert_eq!(max(",\"max_completion_tokens\":9"), Some(9));
        assert_eq!(
            max(",\"max_tokens\":5,\"max_completion_tokens\":9"),
            Some(5)
        );
        assert_eq!(
            max(",\"max_tokens\":0,\"max_completion_tokens\":9"),
            Some(9)
        );
        assert_eq!(
            max(",\"max_tokens\":null,\"max_completion_tokens\":9"),
            Some(9)
        );
        assert_eq!(max(",\"max_tokens\":-1"), Some(-1));
        assert_eq!(
            max(",\"max_tokens\":999999999999999999999999999"),
            Some(i32::MAX as i64)
        );
        assert_eq!(
            max(",\"max_tokens\":-999999999999999999999999999"),
            Some(-1)
        );
    }

    #[test]
    fn temperature_uses_the_parsed_number() {
        let cfg = config();
        let temp = |extra: &str| chat(&cfg, &body(extra)).unwrap().input.temperature;
        assert_eq!(temp(""), 0.0);
        assert_eq!(temp(",\"temperature\":0.7"), 0.7);
        assert_eq!(temp(",\"temperature\":\"0.5\""), 0.5);
        assert_eq!(temp(",\"temperature\":0"), 0.0);
        assert_eq!(temp(",\"temperature\":-1"), -1.0);
    }

    #[test]
    fn stream_options_include_usage_sets_separate_usage() {
        let cfg = config();
        let p = chat(
            &cfg,
            &body(",\"stream\":true,\"stream_options\":{\"include_usage\":true}"),
        )
        .unwrap();
        assert!(p.stream);
        assert!(p.separate_usage);

        let p = chat(
            &cfg,
            &body(",\"stream\":true,\"stream_options\":{\"include_usage\":false}"),
        )
        .unwrap();
        assert!(p.stream);
        assert!(!p.separate_usage);

        let p = chat(&cfg, &body(",\"stream_options\":null")).unwrap();
        assert!(!p.separate_usage);
        let p = chat(&cfg, &body(",\"stream_options\":{\"include_usage\":1}")).unwrap();
        assert!(p.separate_usage);
        let p = chat(&cfg, &body(",\"stream_options\":\"x\"")).unwrap();
        assert!(!p.separate_usage);
    }

    #[test]
    fn cache_salt_accepts_non_empty_strings_and_rejects_others() {
        let cfg = config();
        assert_eq!(
            chat(&cfg, &body(",\"cache_salt\":\"abc\""))
                .unwrap()
                .input
                .cache_salt,
            Some(b"abc".to_vec())
        );
        assert_eq!(
            chat(&cfg, &body(",\"cache_salt\":null"))
                .unwrap()
                .input
                .cache_salt,
            None
        );
        for bad in [",\"cache_salt\":\"\"", ",\"cache_salt\":5"] {
            let err = chat(&cfg, &body(bad)).unwrap_err();
            assert_eq!(err.kind, Kind::Request);
            assert_eq!(err.message, "cache_salt must be a non-empty string");
        }
    }

    #[test]
    fn reply_model_prefers_a_known_requested_model_else_served_name() {
        let ids = vec!["m1".to_string(), "m2".to_string()];
        let known = json(br#"{"model":"m2"}"#);
        assert_eq!(reply_model("served", &ids, &known), "m2");
        let other = json(br#"{"model":"other"}"#);
        assert_eq!(reply_model("served", &ids, &other), "served");
        let non_string = json(br#"{"model":5}"#);
        assert_eq!(reply_model("served", &ids, &non_string), "served");
        let absent = json(b"{}");
        assert_eq!(reply_model("served", &ids, &absent), "served");
    }

    #[test]
    fn error_body_and_wrap_error_match_openai_shape() {
        let request = Cx::refuse("bad request");
        assert_eq!(
            String::from_utf8(tf_json::stringify(
                &error_body(&request, Some("messages")),
                Options::default()
            ))
            .unwrap(),
            "{\"message\": \"bad request\", \"type\": \"invalid_request_error\"}"
        );
        let context = Cx::new(Kind::ContextLength, "too long");
        assert_eq!(
            String::from_utf8(tf_json::stringify(
                &error_body(&context, Some("prompt")),
                Options::default()
            ))
            .unwrap(),
            "{\"message\": \"too long\", \"type\": \"invalid_request_error\", \"param\": \"prompt\", \"code\": \"context_length_exceeded\"}"
        );
        let other = Cx::other("boom");
        assert_eq!(
            String::from_utf8(tf_json::stringify(
                &wrap_error(error_body(&other, None)),
                Options::default()
            ))
            .unwrap(),
            "{\"error\": {\"message\": \"boom\"}}"
        );
    }

    fn byte_decoder(ids: &[u32]) -> Vec<u8> {
        ids.iter().map(|&id| id as u8).collect()
    }

    #[test]
    fn nested_prompt_token_ids_are_validated_and_decoded() {
        let cfg = PlanConfig {
            vocab: 200,
            decode_ids: Some(byte_decoder),
            ..config()
        };
        let p = completions(&cfg, br#"{"prompt": ["hello", [104, 101]]}"#).unwrap();
        assert_eq!(
            p.input.prompt,
            Some(Prompt::Text(b"hello\nhe".to_vec()))
        );

        let err = completions(&cfg, br#"{"prompt": [[999]]}"#).unwrap_err();
        assert!(err.message.contains("valid range 0 to 199"));
        assert!(completions(&cfg, br#"{"prompt": [[true]]}"#).is_err());
    }

    #[test]
    fn legacy_prompt_handles_strings_token_ids_and_lists() {
        assert_eq!(
            legacy_prompt(Some(&json(br#""hello""#)), 10).unwrap(),
            Prompt::Text(b"hello".to_vec())
        );
        assert_eq!(
            legacy_prompt(Some(&json(b"[1,2,3]")), 10).unwrap(),
            Prompt::Ids(vec![1, 2, 3])
        );
        assert_eq!(
            legacy_prompt(Some(&json(br#"["a",["b","c"]]"#)), 10).unwrap(),
            Prompt::Text(b"a\nb\nc".to_vec())
        );
        assert_eq!(
            legacy_prompt(Some(&json(b"null")), 10).unwrap(),
            Prompt::Text(Vec::new())
        );
        assert_eq!(legacy_prompt(None, 10).unwrap(), Prompt::Text(Vec::new()));
        assert_eq!(
            legacy_prompt(Some(&json(b"42")), 10).unwrap(),
            Prompt::Text(b"42".to_vec())
        );
        let err = legacy_prompt(Some(&json(b"[1,10]")), 10).unwrap_err();
        assert_eq!(
            err.message,
            "prompt token ids must be integers in the valid range 0 to 9"
        );

        let cfg = config();
        let p = completions(&cfg, br#"{"prompt":[1,2,3]}"#).unwrap();
        assert_eq!(p.input.prompt, Some(Prompt::Ids(vec![1, 2, 3])));
        let p = completions(&cfg, br#"{"prompt":"hi"}"#).unwrap();
        assert_eq!(p.input.prompt, Some(Prompt::Text(b"hi".to_vec())));
    }

    #[test]
    fn logprobs_tools_stop_and_structured_output_restrictions() {
        let mut cfg = config();
        cfg.logprobs = true;
        let messages = r#""messages":[{"role":"user","content":"hi"}]"#;

        let p = chat(&cfg, format!("{{{messages},\"logprobs\":true}}").as_bytes()).unwrap();
        assert_eq!(p.input.logprobs, Some(0));
        let p = chat(
            &cfg,
            format!("{{{messages},\"logprobs\":true,\"top_logprobs\":5}}").as_bytes(),
        )
        .unwrap();
        assert_eq!(p.input.logprobs, Some(5));

        let tools = r#"[{"type":"function","function":{"name":"f"}}]"#;
        let restriction = "logprobs support chat without tools, stop strings, structured output or a thinking budget";
        for extra in [
            format!(",\"tools\":{tools}"),
            ",\"stop\":\"x\"".to_string(),
            ",\"response_format\":{\"type\":\"json_object\"}".to_string(),
            ",\"thinking_budget\":100".to_string(),
        ] {
            let err = chat(
                &cfg,
                format!("{{{messages},\"logprobs\":true{extra}}}").as_bytes(),
            )
            .unwrap_err();
            assert_eq!(err.message, restriction);
        }

        let mut unsupported = config();
        unsupported.logprobs = false;
        let err = chat(
            &unsupported,
            format!("{{{messages},\"logprobs\":true}}").as_bytes(),
        )
        .unwrap_err();
        assert_eq!(
            err.message,
            "logprobs are not supported by this model or backend"
        );

        let mut no_bytes = config();
        no_bytes.logprobs = true;
        no_bytes.exact_token_bytes = false;
        let err = chat(
            &no_bytes,
            format!("{{{messages},\"logprobs\":true}}").as_bytes(),
        )
        .unwrap_err();
        assert_eq!(
            err.message,
            "logprobs are not supported by this model or backend"
        );

        let err = chat(
            &cfg,
            format!("{{{messages},\"top_logprobs\":5}}").as_bytes(),
        )
        .unwrap_err();
        assert_eq!(err.message, "top_logprobs requires logprobs: true");

        let p = chat(
            &cfg,
            format!("{{{messages},\"parallel_tool_calls\":false}}").as_bytes(),
        )
        .unwrap();
        assert!(p.single_tool_call);
        assert_eq!(
            p.input
                .fields
                .get(b"tool_call_single")
                .and_then(Value::as_bool),
            Some(true)
        );
        let err = chat(
            &cfg,
            format!("{{{messages},\"parallel_tool_calls\":\"yes\"}}").as_bytes(),
        )
        .unwrap_err();
        assert_eq!(err.message, "parallel_tool_calls must be a boolean");
    }
}
