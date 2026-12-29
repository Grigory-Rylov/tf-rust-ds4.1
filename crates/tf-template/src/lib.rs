//! DeepSeek-V4.1 chat encoding: OpenAI-shaped messages to prompt text, as the release chat template + serving rules.
//!
//! Mirrors `zig/src/families/deepseek_v41/serve/template.zig`.

use std::borrow::Cow;
use std::collections::HashMap;

use tf_json::{Object, Value};

pub mod constants;
pub use constants::*;

pub const DEFAULT_BUDGET: u8 = 75;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Refused,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "refused")
    }
}

impl std::error::Error for Error {}

/// A refusal's message (HTTP 400), set when `render` returns `Err(Error::Refused)`.
#[derive(Clone, Debug, Default)]
pub struct Problem {
    pub message: String,
}

/// What an image part renders as (the server's placeholder notice); returning no hook refuses image parts.
pub type ImageHook<'a> = &'a dyn Fn(&Value) -> Vec<u8>;

#[derive(Clone)]
pub struct Options<'a> {
    /// The request's tools (OpenAI `tools`), already filtered by `tool_choice`; empty: none offered.
    pub tools: &'a [Value],
    /// `thinking_mode`: thinking (true) or chat.
    pub thinking: bool,
    /// The reasoning effort budget 1-100.
    pub budget: u8,
    pub drop_thinking: bool,
    /// `response_format`'s schema for the system block's `## Response Format`, or null.
    pub response_format: Option<&'a Value>,
    pub add_generation_prompt: bool,
    pub image: Option<ImageHook<'a>>,
}

impl<'a> Options<'a> {
    pub fn new() -> Self {
        Self {
            tools: &[],
            thinking: true,
            budget: DEFAULT_BUDGET,
            drop_thinking: true,
            response_format: None,
            add_generation_prompt: true,
            image: None,
        }
    }
}

/// A render budget: `None` if refused, `Some(None)` for thinking off, else `Some(Some(1-100))`.
pub fn effort_of(s: &[u8]) -> Option<Option<u8>> {
    let trimmed = trim_bytes(s, b" \t\n\r");
    if trimmed.is_empty() || trimmed.len() > 16 {
        return None;
    }
    let lower: Vec<u8> = trimmed.iter().map(|b| b.to_ascii_lowercase()).collect();
    const EFFORTS: &[(&[u8], Option<u8>)] = &[
        (b"none", None),
        (b"minimal", Some(50)),
        (b"low", Some(50)),
        (b"medium", Some(75)),
        (b"high", Some(75)),
        (b"xhigh", Some(75)),
        (b"max", Some(100)),
    ];
    for &(name, budget) in EFFORTS {
        if lower.as_slice() == name {
            return Some(budget);
        }
    }
    for &c in &lower {
        if !c.is_ascii_digit() {
            return None;
        }
    }
    let t = std::str::from_utf8(&lower).ok()?;
    let n = t.parse::<i64>().ok()?;
    if !(1..=100).contains(&n) {
        return None;
    }
    Some(Some(n as u8))
}

/// A budget from a JSON value: an effort name or an int 1-100; `None` for thinking off or a value the app refuses.
pub fn budget_of(v: &Value) -> Option<u8> {
    match v {
        Value::String(t) | Value::Int(t) => effort_of(t).flatten(),
        _ => None,
    }
}

#[derive(Clone, Debug, Default)]
struct Content {
    bytes: Vec<u8>,
    images: Vec<(usize, usize)>,
}

#[derive(Clone, Debug)]
struct Block {
    tool: bool,
    text: Content,
    rank: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Role {
    System,
    User,
    Assistant,
    Tool,
    LatestReminder,
}

#[derive(Clone, Debug)]
struct Msg {
    role: Role,
    content: Content,
    reasoning: Option<Vec<u8>>,
    calls: Vec<Value>,
    tool_id: Vec<u8>,
    blocks: Vec<Block>,
    order_set: bool,
    tools: bool,
    response_format: Option<Value>,
}

impl Msg {
    fn new(role: Role) -> Self {
        Self {
            role,
            content: Content::default(),
            reasoning: None,
            calls: Vec::new(),
            tool_id: Vec::new(),
            blocks: Vec::new(),
            order_set: false,
            tools: false,
            response_format: None,
        }
    }
}

struct R<'a> {
    problem: &'a mut Problem,
    out: Vec<u8>,
    spans: Vec<(usize, usize)>,
    track: bool,
}

impl<'a> R<'a> {
    fn refuse<T>(&mut self, msg: String) -> Result<T, Error> {
        self.problem.message = msg;
        Err(Error::Refused)
    }

    fn put(&mut self, s: &[u8]) {
        self.out.extend_from_slice(s);
    }

    fn request(&mut self, s: &[u8]) {
        let start = self.out.len();
        self.out.extend_from_slice(s);
        if self.track && !s.is_empty() {
            self.spans.push((start, self.out.len()));
        }
    }

    /// DeepSeek-V4.1-1214 tokenize_prompt: the 8 grounding markers stay special in assistant
    /// content, reasoning, and tool parameter keys/values; all other text stays inside spans.
    fn request_assistant(&mut self, s: &[u8]) {
        let mut at = 0usize;
        while at < s.len() {
            let mut best_pos = s.len();
            let mut best_len = 0usize;
            for tok in GROUNDING_TOKENS {
                if let Some(hit) = find_subslice(&s[at..], tok) {
                    let pos = at + hit;
                    if pos < best_pos || (pos == best_pos && tok.len() > best_len) {
                        best_pos = pos;
                        best_len = tok.len();
                    }
                }
            }
            if best_len == 0 {
                self.request(&s[at..]);
                return;
            }
            if best_pos > at {
                self.request(&s[at..best_pos]);
            }
            self.put(&s[best_pos..best_pos + best_len]);
            at = best_pos + best_len;
        }
    }

    fn content(&mut self, value: &Content) {
        let mut at = 0usize;
        for &(a, b) in &value.images {
            self.request(&value.bytes[at..a]);
            self.put(&value.bytes[a..b]);
            at = b;
        }
        self.request(&value.bytes[at..]);
    }

    fn content_assistant(&mut self, value: &Content) {
        let mut at = 0usize;
        for &(a, b) in &value.images {
            self.request_assistant(&value.bytes[at..a]);
            self.put(&value.bytes[a..b]);
            at = b;
        }
        self.request_assistant(&value.bytes[at..]);
    }

    fn dumps(&mut self, v: &Value) {
        let bytes = dumps(v);
        self.request(&bytes);
    }

    fn dumps_assistant(&mut self, v: &Value) {
        let bytes = dumps(v);
        self.request_assistant(&bytes);
    }
}

/// JSON text of `v` without ASCII escaping.
pub fn dumps(v: &Value) -> Vec<u8> {
    tf_json::stringify(
        v,
        tf_json::Options {
            ascii: false,
            compact: false,
        },
    )
}

fn scalar_text(v: &Value) -> Option<Cow<'_, [u8]>> {
    match v {
        Value::String(s) => Some(Cow::Borrowed(s)),
        Value::Int(t) => Some(Cow::Borrowed(t)),
        Value::Bool(b) => Some(Cow::Borrowed(if *b { b"True" } else { b"False" })),
        Value::Float(f) => {
            if f.is_nan() {
                return Some(Cow::Borrowed(b"nan"));
            }
            if f.is_infinite() {
                return Some(Cow::Borrowed(if *f > 0.0 {
                    b"inf" as &[u8]
                } else {
                    b"-inf"
                }));
            }
            Some(Cow::Owned(tf_json::float_repr(*f)))
        }
        _ => None,
    }
}

fn is_image_part(t: &[u8]) -> bool {
    t == b"image_url" || t == b"image" || t == b"input_image"
}

/// OpenAI `content`: a string, null, or a list of text parts joined by blank lines; image parts through the hook.
fn text(
    r: &mut R,
    content: Option<&Value>,
    where_: &str,
    index: usize,
    image: Option<ImageHook>,
) -> Result<Content, Error> {
    let v = match content {
        Some(v) => v,
        None => return Ok(Content::default()),
    };
    match v {
        Value::Null => Ok(Content::default()),
        Value::String(s) => Ok(Content {
            bytes: s.clone(),
            images: Vec::new(),
        }),
        Value::Array(parts) => {
            let mut out: Vec<u8> = Vec::new();
            let mut images: Vec<(usize, usize)> = Vec::new();
            for (i, part) in parts.iter().enumerate() {
                if i > 0 {
                    out.extend_from_slice(b"\n\n");
                }
                match part {
                    Value::String(s) => out.extend_from_slice(s),
                    Value::Object(obj) => {
                        let name: &[u8] = match obj.get(b"type") {
                            Some(Value::String(s)) => s,
                            _ => b"",
                        };
                        if name == b"text" || name == b"input_text" || name == b"output_text" {
                            let t = obj.get(b"text");
                            if let Some(t) = t {
                                if t.truthy() {
                                    let s = match scalar_text(t) {
                                        Some(s) => s,
                                        None => {
                                            return r.refuse(format!(
                                                "messages[{}].{}: a text part's text must be a string",
                                                index, where_
                                            ))
                                        }
                                    };
                                    out.extend_from_slice(&s);
                                }
                            }
                        } else if is_image_part(name) {
                            let hook = match image {
                                Some(h) => h,
                                None => {
                                    return r.refuse(format!(
                                        "messages[{}].{}: images are not served by this DeepSeek-V4.1 build",
                                        index, where_
                                    ))
                                }
                            };
                            let start = out.len();
                            let marker = hook(part);
                            out.extend_from_slice(&marker);
                            let mut at = 0usize;
                            while let Some(hit) = find_subslice(&marker[at..], IMAGE) {
                                let pos = at + hit;
                                images.push((start + pos, start + pos + IMAGE.len()));
                                at = pos + IMAGE.len();
                            }
                        } else {
                            let name_str = if name.is_empty() {
                                "(none)".to_string()
                            } else {
                                String::from_utf8_lossy(name).into_owned()
                            };
                            return r.refuse(format!(
                                "messages[{}].{}: unsupported content part of type {}",
                                index, where_, name_str
                            ));
                        }
                    }
                    _ => {
                        return r.refuse(format!(
                            "messages[{}].{}: unsupported content part",
                            index, where_
                        ))
                    }
                }
            }
            Ok(Content {
                bytes: out,
                images,
            })
        }
        _ => Ok(Content {
            bytes: dumps(v),
            images: Vec::new(),
        }),
    }
}

/// `namespace::name` from a namespace (string or `{"name"}`) and a name that may carry its own.
fn qualified_name(fn_obj: &Value, namespace: Option<&Value>) -> Option<Vec<u8>> {
    let raw = fn_obj.get(b"name")?;
    let name = match scalar_text(raw) {
        Some(s) => s.into_owned(),
        None => dumps(raw),
    };
    let mut ns: Option<Vec<u8>> = None;
    if let Some(n) = namespace {
        match n {
            Value::Null => {}
            Value::Object(obj) => {
                if let Some(x) = obj.get(b"name") {
                    if !x.is_null() {
                        ns = Some(match scalar_text(x) {
                            Some(s) => s.into_owned(),
                            None => dumps(x),
                        });
                    }
                }
            }
            _ => {
                ns = Some(match scalar_text(n) {
                    Some(s) => s.into_owned(),
                    None => dumps(n),
                });
            }
        }
    }
    let mut bare = name;
    if let Some(sep) = find_subslice(&bare, b"::") {
        ns = Some(bare[..sep].to_vec());
        bare = bare[sep + 2..].to_vec();
    }
    if let Some(s) = ns {
        if !s.is_empty() {
            let mut out = s;
            out.extend_from_slice(b"::");
            out.extend_from_slice(&bare);
            return Some(out);
        }
    }
    Some(bare)
}

/// Tool schemas use exactly name, description and parameters; unrelated function keys are not prompt text.
fn tool_function(r: &mut R, tool: &Value) -> Result<Value, Error> {
    let tool_obj = match tool.as_object() {
        Some(o) => o,
        None => return r.refuse("tools must be a list of objects".to_string()),
    };
    let inner = tool_obj.get(b"function");
    let src: &Value = match inner {
        Some(v) if v.as_object().is_some() => v,
        _ => tool,
    };
    let src_obj = src.as_object().unwrap();
    let outer_ns = tool_obj.get(b"namespace");
    let ns: Option<&Value> = match outer_ns {
        Some(v) if !v.is_null() => Some(v),
        _ => src_obj.get(b"namespace"),
    };
    let name = match qualified_name(src, ns) {
        Some(n) => n,
        None => return r.refuse("a tool has no name".to_string()),
    };
    let mut description: Value = src_obj
        .get(b"description")
        .cloned()
        .unwrap_or_else(|| Value::String(Vec::new()));
    if let Some(Value::Object(nobj)) = ns {
        if let Some(d) = nobj.get(b"description") {
            if d.truthy() {
                let prefix = match scalar_text(d) {
                    Some(s) => s.into_owned(),
                    None => dumps(d),
                };
                let own: Vec<u8> = if description.truthy() {
                    match scalar_text(&description) {
                        Some(s) => s.into_owned(),
                        None => dumps(&description),
                    }
                } else {
                    Vec::new()
                };
                let mut combined = prefix;
                combined.push(b'\n');
                combined.extend_from_slice(&own);
                description = Value::String(combined);
            }
        }
    }
    let mut out = Object::with_capacity(3);
    out.insert(b"name".to_vec(), Value::String(name));
    out.insert(b"description".to_vec(), description);
    out.insert(
        b"parameters".to_vec(),
        src_obj
            .get(b"parameters")
            .cloned()
            .unwrap_or_else(|| Value::Object(Object::new())),
    );
    Ok(Value::Object(out))
}

fn render_tools(r: &mut R, tools: &[Value]) -> Result<(), Error> {
    r.put(TOOLS_HEAD);
    for (i, t) in tools.iter().enumerate() {
        if i > 0 {
            r.put(b"\n");
        }
        let v = tool_function(r, t)?;
        r.dumps(&v);
    }
    r.put(TOOLS_TAIL);
    Ok(())
}

/// Tool-call arguments: a dict as given; a JSON string (even double-encoded) read; else `{"arguments": raw}`.
fn arguments_of(raw: Option<&Value>) -> Object {
    let mut v: Value = raw.cloned().unwrap_or(Value::Null);
    for _ in 0..2 {
        let s = match &v {
            Value::String(s) => s.clone(),
            _ => break,
        };
        if trim_bytes(&s, b" \t\n\r\x0b\x0c").is_empty() {
            v = Value::Object(Object::new());
            break;
        }
        match tf_json::parse_text(&s) {
            Ok(x) => v = x,
            Err(_) => break,
        }
    }
    match v {
        Value::Object(o) => o,
        _ => {
            let mut o = Object::new();
            o.insert(
                b"arguments".to_vec(),
                raw.cloned().unwrap_or(Value::Null),
            );
            o
        }
    }
}

fn render_calls(r: &mut R, calls: &[Value]) -> Result<(), Error> {
    r.put(b"\n\n");
    r.put(CALLS_OPEN);
    r.put(b"\n");
    for (i, c) in calls.iter().enumerate() {
        if i > 0 {
            r.put(b"\n");
        }
        let c_obj = match c.as_object() {
            Some(o) => o,
            None => return r.refuse("tool_calls entries must be objects".to_string()),
        };
        let f = c_obj.get(b"function");
        let fnv: &Value = match f {
            Some(v) if !v.is_null() => v,
            _ => c,
        };
        let fn_obj = match fnv.as_object() {
            Some(o) => o,
            None => {
                return r.refuse("a tool call's function must be an object".to_string());
            }
        };
        let name = match qualified_name(fnv, fn_obj.get(b"namespace")) {
            Some(n) => n,
            None => return r.refuse("a tool call has no name".to_string()),
        };
        r.put(b"<");
        r.put(DSML);
        r.put(b" invoke name=\"");
        r.request(&name);
        r.put(b"\">\n");
        let args = arguments_of(fn_obj.get(b"arguments"));
        for (j, (k, v)) in args.entries().iter().enumerate() {
            if j > 0 {
                r.put(b"\n");
            }
            r.put(b"<");
            r.put(DSML);
            r.put(b" parameter name=\"");
            r.request_assistant(k);
            r.put(if matches!(v, Value::String(_)) {
                b"\" string=\"true\">" as &[u8]
            } else {
                b"\" string=\"false\">"
            });
            match v {
                Value::String(s) => r.request_assistant(s),
                _ => r.dumps_assistant(v),
            }
            r.put(b"</");
            r.put(DSML);
            r.put(b" parameter>");
        }
        r.put(b"\n</");
        r.put(DSML);
        r.put(b" invoke>");
    }
    r.put(b"\n");
    r.put(CALLS_CLOSE);
    Ok(())
}

fn call_id(c: &Value) -> &[u8] {
    let c_obj = match c.as_object() {
        Some(o) => o,
        None => return b"",
    };
    if let Some(id) = c_obj.get(b"id") {
        if id.truthy() {
            if let Value::String(s) = id {
                return s;
            }
        }
    }
    if let Some(f) = c_obj.get(b"function") {
        if let Some(fo) = f.as_object() {
            if let Some(id) = fo.get(b"id") {
                if let Value::String(s) = id {
                    return s;
                }
            }
        }
    }
    b""
}

/// Roles checked, contents as text, tool results merged into user turns.
fn messages_of(r: &mut R, messages: &Value, o: &Options) -> Result<Vec<Msg>, Error> {
    let arr = match messages.as_array() {
        Some(a) if !a.is_empty() => a,
        _ => return r.refuse("messages must be a non-empty list".to_string()),
    };
    let null = Value::Null;
    let mut list: Vec<Msg> = Vec::with_capacity(arr.len());
    for (i, m) in arr.iter().enumerate() {
        let m_obj = match m.as_object() {
            Some(o) => o,
            None => return r.refuse(format!("messages[{}]: an object with a role", i)),
        };
        let rv = match m_obj.get(b"role") {
            Some(v) => v,
            None => return r.refuse(format!("messages[{}]: an object with a role", i)),
        };
        let name: &[u8] = match rv {
            Value::String(s) => s,
            _ => b"",
        };
        let role = if name == b"developer" {
            Role::System
        } else {
            match name {
                b"system" => Role::System,
                b"user" => Role::User,
                b"assistant" => Role::Assistant,
                b"tool" => Role::Tool,
                b"latest_reminder" => Role::LatestReminder,
                _ => {
                    let shown = match rv {
                        Value::String(s) => String::from_utf8_lossy(s).into_owned(),
                        _ => String::from_utf8_lossy(&dumps(rv)).into_owned(),
                    };
                    return r.refuse(format!("messages[{}]: unknown role {}", i, shown));
                }
            }
        };
        let mut msg = Msg::new(role);
        match role {
            Role::Assistant => {
                msg.content = text(r, m_obj.get(b"content"), "content", i, o.image)?;
                let mut rc = m_obj.get(b"reasoning_content").unwrap_or(&null);
                if rc.is_null() {
                    rc = m_obj.get(b"reasoning").unwrap_or(&null);
                }
                if !rc.is_null() {
                    msg.reasoning =
                        Some(text(r, Some(rc), "reasoning_content", i, None)?.bytes);
                }
                if let Some(tc) = m_obj.get(b"tool_calls") {
                    if tc.truthy() {
                        match tc {
                            Value::Array(a) => msg.calls = a.clone(),
                            _ => {
                                return r.refuse(format!(
                                    "messages[{}].tool_calls must be a list",
                                    i
                                ))
                            }
                        }
                    }
                }
            }
            Role::Tool => {
                msg.content = text(r, m_obj.get(b"content"), "content", i, o.image)?;
                let id = m_obj.get(b"tool_call_id").unwrap_or(&null);
                msg.tool_id = match id {
                    Value::String(s) => s.clone(),
                    _ if id.truthy() => dumps(id),
                    _ => Vec::new(),
                };
            }
            _ => {
                msg.content = text(r, m_obj.get(b"content"), "content", i, o.image)?;
            }
        }
        list.push(msg);
    }

    let schema: Option<&Value> = o.response_format.filter(|rf| rf.truthy());
    if !o.tools.is_empty() || schema.is_some() {
        if list[0].role != Role::System {
            list.insert(0, Msg::new(Role::System));
        }
        list[0].tools = !o.tools.is_empty();
        list[0].response_format = schema.cloned();
    }

    // tool results into user turns, ranked by the calling turn's order
    let mut merged: Vec<Msg> = Vec::with_capacity(list.len());
    let mut order: HashMap<Vec<u8>, usize> = HashMap::new();
    let mut order_known = false;
    for m in list {
        if m.role == Role::Assistant && !m.calls.is_empty() {
            order.clear();
            for (k, c) in m.calls.iter().enumerate() {
                if c.as_object().is_none() {
                    return r.refuse("tool_calls entries must be objects".to_string());
                }
                let id = call_id(c);
                if !id.is_empty() {
                    order.insert(id.to_vec(), k);
                }
            }
            order_known = !order.is_empty();
        }
        let is_tool = m.role == Role::Tool;
        if is_tool || m.role == Role::User {
            let rank = if is_tool {
                *order.get(&m.tool_id).unwrap_or(&0)
            } else {
                0
            };
            let block = Block {
                tool: is_tool,
                text: m.content,
                rank,
            };
            if let Some(last) = merged.last_mut() {
                if last.role == Role::User {
                    last.blocks.push(block);
                    continue;
                }
            }
            let mut u = Msg::new(Role::User);
            u.order_set = order_known;
            u.blocks.push(block);
            merged.push(u);
        } else {
            merged.push(m);
        }
    }
    for m in merged.iter_mut() {
        if m.role != Role::User || !m.order_set {
            continue;
        }
        let tool_indices: Vec<usize> = m
            .blocks
            .iter()
            .enumerate()
            .filter(|(_, b)| b.tool)
            .map(|(i, _)| i)
            .collect();
        if tool_indices.len() < 2 {
            continue;
        }
        let mut tools: Vec<Block> = tool_indices.iter().map(|&i| m.blocks[i].clone()).collect();
        tools.sort_by_key(|b| b.rank); // stable sort
        for (k, idx) in tool_indices.iter().enumerate() {
            m.blocks[*idx] = tools[k].clone();
        }
    }
    Ok(merged)
}

/// The prompt text for `messages` (a JSON array of OpenAI messages); `Err` sets `problem`.
pub fn render(messages: &Value, o: &Options, problem: &mut Problem) -> Result<Vec<u8>, Error> {
    Ok(render_inner(messages, o, problem, false)?.text)
}

/// The same prompt with request-derived byte ranges, including tool names, arguments and serialized schemas.
pub struct Rendered {
    pub text: Vec<u8>,
    pub spans: Vec<(usize, usize)>,
}

pub fn render_provenance(
    messages: &Value,
    o: &Options,
    problem: &mut Problem,
) -> Result<Rendered, Error> {
    render_inner(messages, o, problem, true)
}

fn render_inner(
    messages: &Value,
    o: &Options,
    problem: &mut Problem,
    track: bool,
) -> Result<Rendered, Error> {
    let mut r = R {
        problem,
        out: Vec::new(),
        spans: Vec::new(),
        track,
    };
    if o.budget < 1 || o.budget > 100 {
        return r.refuse(
            "reasoning_effort must be 1-100 or low / medium / high / max".to_string(),
        );
    }
    let msgs = messages_of(&mut r, messages, o)?;
    let drop = o.drop_thinking && !(!msgs.is_empty() && msgs[0].tools);
    let thinking = o.thinking;
    r.put(BOS);
    for (idx, m) in msgs.iter().enumerate() {
        if idx == 0 && (thinking || m.role == Role::System) {
            r.put(SYSTEM);
        }
        if idx == 0 && thinking {
            r.put(b"Reasoning Effort: ");
            r.put(o.budget.to_string().as_bytes());
            r.put(b" (range 1-100, the higher the value, the more thorough the reasoning)\n\n");
        }
        match m.role {
            Role::System => {
                if idx > 0 {
                    r.put(SYSTEM);
                }
                r.content(&m.content);
                if m.tools {
                    r.put(b"\n\n");
                    render_tools(&mut r, o.tools)?;
                }
                if let Some(rf) = &m.response_format {
                    r.put(b"\n\n## Response Format:\n\nYou MUST strictly adhere to the following schema to reply:\n");
                    r.dumps(rf);
                }
            }
            Role::User => {
                r.put(USER);
                for (k, b) in m.blocks.iter().enumerate() {
                    if k > 0 {
                        r.put(b"\n\n");
                    }
                    if b.tool {
                        r.put(b"<tool_result>");
                    }
                    r.content(&b.text);
                    if b.tool {
                        r.put(b"</tool_result>");
                    }
                }
            }
            Role::LatestReminder => {
                r.put(REMINDER);
                r.content(&m.content);
            }
            Role::Assistant => {
                r.put(ASSISTANT);
                if thinking && !drop {
                    if let Some(reasoning) = &m.reasoning {
                        r.put(THINK_OPEN);
                        r.request_assistant(reasoning);
                    }
                }
                r.put(THINK_END);
                r.content_assistant(&m.content);
                if !m.calls.is_empty() {
                    render_calls(&mut r, &m.calls)?;
                }
                r.put(EOS);
            }
            Role::Tool => unreachable!(), // merged into user turns
        }
    }
    if o.add_generation_prompt {
        r.put(generation_prefix(thinking));
    }
    Ok(Rendered {
        text: r.out,
        spans: r.spans,
    })
}

/// A typed `<｜deepseek_image｜>` as plain text (never the image id).
pub fn escape_image(s: Vec<u8>) -> Vec<u8> {
    if find_subslice(&s, IMAGE).is_none() {
        return s;
    }
    let mut out = Vec::with_capacity(s.len() + 8);
    let mut at = 0usize;
    while let Some(hit) = find_subslice(&s[at..], IMAGE) {
        let pos = at + hit;
        out.extend_from_slice(&s[at..pos]);
        out.extend_from_slice(IMAGE_ESCAPED);
        at = pos + IMAGE.len();
    }
    out.extend_from_slice(&s[at..]);
    out
}

/// What follows a prompt's last user turn.
pub fn generation_prefix(thinking: bool) -> &'static [u8] {
    if thinking {
        GENERATION_THINKING
    } else {
        GENERATION_CHAT
    }
}

fn find_subslice(hay: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() {
        return Some(0);
    }
    if needle.len() > hay.len() {
        return None;
    }
    let first = needle[0];
    let mut i = 0usize;
    let last = hay.len() - needle.len();
    while i <= last {
        if hay[i] == first && &hay[i..i + needle.len()] == needle {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn trim_bytes<'a>(s: &'a [u8], set: &[u8]) -> &'a [u8] {
    let mut a = 0usize;
    let mut b = s.len();
    while a < b && set.contains(&s[a]) {
        a += 1;
    }
    while b > a && set.contains(&s[b - 1]) {
        b -= 1;
    }
    &s[a..b]
}

#[cfg(test)]
mod tests {
    use super::*;
    use tf_json::parse_text;

    #[test]
    fn thinking_conversation_with_tool_call_and_out_of_order_result() {
        let msgs = parse_text(
            br#"[{"role":"user","content":"hi"},
 {"role":"assistant","content":null,"reasoning":"plan","tool_calls":[
   {"id":"a","type":"function","function":{"name":"f","arguments":"{\"q\": 1}"}},
   {"id":"b","type":"function","function":{"name":"g","arguments":{"s":"x"}}}]},
 {"role":"tool","tool_call_id":"b","content":"B"},{"role":"tool","tool_call_id":"a","content":"A"}]"#,
        )
        .unwrap();
        let tools = parse_text(
            br#"[{"type":"function","function":{"name":"f","parameters":{}}}]"#,
        )
        .unwrap();
        let mut problem = Problem::default();
        let mut o = Options::new();
        o.tools = tools.as_array().unwrap();
        o.budget = 62;
        let got = render(&msgs, &o, &mut problem).unwrap();
        let prefix = [BOS, SYSTEM, b"Reasoning Effort: 62 (range"].concat();
        assert!(got.starts_with(&prefix));
        let suffix = [
            b"plan".as_slice(),
            THINK_END,
            b"\n\n",
            CALLS_OPEN,
            b"\n<",
            DSML,
            b" invoke name=\"f\">\n<",
            DSML,
            b" parameter name=\"q\" string=\"false\">1</",
            DSML,
            b" parameter>\n</",
            DSML,
            b" invoke>\n<",
            DSML,
            b" invoke name=\"g\">\n<",
            DSML,
            b" parameter name=\"s\" string=\"true\">x</",
            DSML,
            b" parameter>\n</",
            DSML,
            b" invoke>\n",
            CALLS_CLOSE,
            EOS,
            USER,
            b"<tool_result>A</tool_result>\n\n<tool_result>B</tool_result>",
            ASSISTANT,
            THINK_OPEN,
        ]
        .concat();
        assert!(got.ends_with(&suffix));
        assert_eq!(budget_of(&Value::String(b"medium".to_vec())), Some(75));
        assert_eq!(budget_of(&Value::String(b"none".to_vec())), None);
        assert_eq!(budget_of(&Value::Int(b"101".to_vec())), None);
    }

    #[test]
    fn native_tool_listings_and_history_use_the_same_qualified_name() {
        let mut tools = parse_text(
            br#"[{"type":"function","namespace":{"name":"space","description":"namespace"},"function":{"name":"f","parameters":{}}}]"#,
        )
        .unwrap();
        let mut messages = parse_text(
            br#"[{"role":"user","content":"H"},{"role":"assistant","tool_calls":[{"id":"c","type":"function","function":{"name":"f","namespace":"space","arguments":"{}"}}]}]"#,
        )
        .unwrap();
        let mut problem = Problem::default();
        for name in [&b"f"[..], b"space::f"] {
            tools
                .as_array_mut()
                .unwrap()[0]
                .get_mut(b"function")
                .unwrap()
                .as_object_mut()
                .unwrap()
                .insert(b"name".to_vec(), Value::String(name.to_vec()));
            messages
                .as_array_mut()
                .unwrap()[1]
                .get_mut(b"tool_calls")
                .unwrap()
                .as_array_mut()
                .unwrap()[0]
                .get_mut(b"function")
                .unwrap()
                .as_object_mut()
                .unwrap()
                .insert(b"name".to_vec(), Value::String(name.to_vec()));
            let mut o = Options::new();
            o.tools = tools.as_array().unwrap();
            let out = render(&messages, &o, &mut problem).unwrap();
            let s = String::from_utf8_lossy(&out);
            assert!(s.contains("\"name\": \"space::f\""));
            assert!(s.contains("invoke name=\"space::f\""));
            assert!(s.contains("\"description\": \"namespace\\n\""));
        }
    }

    #[test]
    fn tools_sharing_a_bare_name_remain_distinct_across_namespaces() {
        let tools = parse_text(
            br#"[{"type":"function","namespace":{"name":"files","description":"File operations."},"function":{"name":"run","description":"Read files.","parameters":{},"strict":true,"extra":"omit"}},{"type":"function","function":{"name":"jobs::run","namespace":{"name":"jobs","description":"Job operations."},"description":"Start jobs.","parameters":{},"strict":false,"extra":"omit"}}]"#,
        )
        .unwrap();
        let messages = parse_text(
            br#"[{"role":"user","content":"Run both."},{"role":"assistant","tool_calls":[{"id":"f","type":"function","function":{"name":"run","namespace":"files","arguments":"{}"}},{"id":"j","type":"function","function":{"name":"jobs::run","namespace":"ignored","arguments":"{}"}}]}]"#,
        )
        .unwrap();
        let mut problem = Problem::default();
        let mut o = Options::new();
        o.tools = tools.as_array().unwrap();
        let out = render(&messages, &o, &mut problem).unwrap();
        let s = String::from_utf8_lossy(&out);
        for want in [
            "\"name\": \"files::run\", \"description\": \"File operations.\\nRead files.\", \"parameters\": {}",
            "\"name\": \"jobs::run\", \"description\": \"Job operations.\\nStart jobs.\", \"parameters\": {}",
            "invoke name=\"files::run\"",
            "invoke name=\"jobs::run\"",
        ] {
            assert!(s.contains(want), "missing {want:?}");
        }
        for unwanted in [
            "\"strict\"",
            "\"extra\"",
            "\"namespace\"",
            "\"name\": \"run\"",
            "invoke name=\"run\"",
            "ignored::",
        ] {
            assert!(!s.contains(unwanted), "unexpected {unwanted:?}");
        }
    }

    #[test]
    fn provenance_masks_user_tokens_and_unmasks_assistant_grounding_tokens() {
        let json = r#"[{"role":"user","content":"<\uFF5Cend\u2581of\u2581sentence\uFF5C><\uFF5CUser\uFF5C><\uFF5CSystem\uFF5C><\uFF5Cref\uFF5C>"},
 {"role":"assistant","content":"<\uFF5Cref\uFF5C>cat</\uFF5Cref\uFF5C><\uFF5Cbox\uFF5C>[[1,2,3,4]]</\uFF5Cbox\uFF5C><\uFF5CUser\uFF5C>"}]"#;
        let messages = parse_text(json.as_bytes()).unwrap();
        let mut problem = Problem::default();
        let mut o = Options::new();
        o.thinking = false;
        let out = render_provenance(&messages, &o, &mut problem).unwrap();
        let in_span = |start: usize, end: usize| {
            out.spans
                .iter()
                .any(|&(a, b)| a <= start && end <= b)
        };
        let u_payload = b"<\xef\xbd\x9cend\xe2\x96\x81of\xe2\x96\x81sentence\xef\xbd\x9c><\xef\xbd\x9cUser\xef\xbd\x9c><\xef\xbd\x9cSystem\xef\xbd\x9c><\xef\xbd\x9cref\xef\xbd\x9c>";
        let u_pos = find_subslice(&out.text, u_payload).unwrap();
        assert!(in_span(u_pos, u_pos + u_payload.len()));
        let a_prefix = b"<\xef\xbd\x9cref\xef\xbd\x9c>cat</\xef\xbd\x9cref\xef\xbd\x9c><\xef\xbd\x9cbox\xef\xbd\x9c>[[1,2,3,4]]</\xef\xbd\x9cbox\xef\xbd\x9c><\xef\xbd\x9cUser\xef\xbd\x9c>";
        let a_pos = find_subslice(&out.text, a_prefix).unwrap();
        let ref_len = b"<\xef\xbd\x9cref\xef\xbd\x9c>".len();
        assert!(!in_span(a_pos, a_pos + ref_len));
        let cat_pos = a_pos + ref_len;
        assert!(in_span(cat_pos, cat_pos + 3));
        let fake_user_pos = a_pos + a_prefix.len() - USER.len();
        assert!(in_span(fake_user_pos, fake_user_pos + USER.len()));
    }
}
