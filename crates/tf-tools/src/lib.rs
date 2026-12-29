//! DeepSeek-V4.1 replies: reasoning, content and DSML tool calls, whole (`parse`) or streamed (`Stream`), lenient.
//!
//! Mirrors `zig/src/families/deepseek_v41/serve/tools.zig`.

use std::collections::HashSet;

use tf_json::{Options as JsonOptions, Value};

pub mod scan;
pub mod stream;
pub mod types;

pub use scan::{
    block_tag, hold, invoke_end, invoke_open, param_in, partial, py_rstrip, py_strip, py_strip_bounds,
    Match, TAG_WINDOW,
};
pub use stream::{Delta, Stream};
pub use types::{
    closed_json, fragment, param_value, schema_types, typed_value, TypeSet,
};

use scan::THINK_END;
use types::param_value as value_of_param;

#[derive(Clone, Debug)]
pub struct Arg {
    pub key: Vec<u8>,
    pub value: Value,
}

#[derive(Clone, Debug)]
pub struct Call {
    pub id: Vec<u8>,
    pub name: Vec<u8>,
    pub args: Vec<Arg>,
    pub closed: bool,
}

impl Call {
    pub fn empty() -> Self {
        Self {
            id: Vec::new(),
            name: Vec::new(),
            args: Vec::new(),
            closed: false,
        }
    }

    pub fn new(id: Vec<u8>, name: Vec<u8>) -> Self {
        Self {
            id,
            name,
            args: Vec::new(),
            closed: false,
        }
    }

    /// The arguments as compact JSON (`{}` without any).
    pub fn arguments(&self) -> Vec<u8> {
        if self.args.is_empty() {
            return b"{}".to_vec();
        }
        let mut out = Vec::new();
        for (i, arg) in self.args.iter().enumerate() {
            fragment(&mut out, i == 0, &arg.key, &arg.value);
        }
        out.push(b'}');
        out
    }
}

/// A new call's id (`call_` + 24 hex in the server); `index` counts the reply's calls.
pub struct IdSource {
    make: Option<Box<dyn Fn(usize) -> Vec<u8>>>,
}

impl IdSource {
    pub fn counted() -> Self {
        Self { make: None }
    }

    pub fn custom(f: impl Fn(usize) -> Vec<u8> + 'static) -> Self {
        Self {
            make: Some(Box::new(f)),
        }
    }

    pub fn make(&self, index: usize) -> Vec<u8> {
        match &self.make {
            Some(f) => f(index),
            None => format!("call_{}", index).into_bytes(),
        }
    }
}

impl Default for IdSource {
    fn default() -> Self {
        Self::counted()
    }
}

/// The offered tools by name: their parameter properties, for typing values and matching names.
#[derive(Clone, Debug)]
pub struct Tools {
    pub names: Vec<Vec<u8>>,
    pub props: Vec<Option<Value>>,
    /// Calls to tools not offered go out as calls; false keeps them in the content.
    pub unknown_calls: bool,
}

impl Default for Tools {
    fn default() -> Self {
        Self {
            names: Vec::new(),
            props: Vec::new(),
            unknown_calls: true,
        }
    }
}

impl Tools {
    pub fn init(tools: &[Value]) -> Tools {
        let mut out = Tools::default();
        for tool in tools {
            let tobj = match tool.as_object() {
                Some(o) => o,
                None => continue,
            };
            let inner = tobj.get(b"function");
            let f: &Value = match inner {
                Some(v) if v.as_object().is_some() => v,
                _ => tool,
            };
            let fobj = f.as_object().unwrap();
            let n = match fobj.get(b"name") {
                Some(n) => n,
                None => continue,
            };
            if !n.truthy() {
                continue;
            }
            let name: Vec<u8> = match n {
                Value::String(s) => s.clone(),
                Value::Int(s) => s.clone(),
                _ => tf_json::stringify(
                    n,
                    JsonOptions {
                        ascii: false,
                        compact: false,
                    },
                ),
            };
            let properties: Option<Value> = match fobj.get(b"parameters") {
                Some(Value::Object(pobj)) => match pobj.get(b"properties") {
                    Some(p) if p.truthy() => Some(p.clone()),
                    _ => None,
                },
                _ => None,
            };
            // later tools of the same name replace earlier ones, as a dict does
            if let Some(i) = out.names.iter().position(|seen| seen == &name) {
                out.props[i] = properties;
            } else {
                out.names.push(name);
                out.props.push(properties);
            }
        }
        out
    }

    pub fn offered(&self) -> bool {
        !self.names.is_empty()
    }

    /// The offered name a call means: exact, else case-insensitive, else its last `::` part.
    pub fn known(&self, name: &[u8]) -> Option<usize> {
        for (i, n) in self.names.iter().enumerate() {
            if n.as_slice() == name {
                return Some(i);
            }
        }
        let mut found: Option<usize> = None;
        for (i, n) in self.names.iter().enumerate() {
            if n.as_slice().eq_ignore_ascii_case(name) {
                found = Some(i);
            }
        }
        if found.is_some() {
            return found;
        }
        let tail = match scan::rfind_from(name, b"::") {
            Some(p) => &name[p + 2..],
            None => name,
        };
        for (i, n) in self.names.iter().enumerate() {
            if n.as_slice().eq_ignore_ascii_case(tail) {
                found = Some(i);
            }
        }
        found
    }

    /// The name a call goes out under: the offered name it means, else its own (None for an empty one).
    pub fn resolve<'a>(&'a self, name: &'a [u8]) -> Option<&'a [u8]> {
        if let Some(i) = self.known(name) {
            return Some(&self.names[i]);
        }
        if self.unknown_calls && !name.is_empty() {
            Some(name)
        } else {
            None
        }
    }

    pub fn prop(&self, call_name: &[u8], key: &[u8]) -> Option<&Value> {
        let i = self.known(call_name)?;
        let p = self.props.get(i)?.as_ref()?;
        match p {
            Value::Object(o) => o.get(key),
            _ => None,
        }
    }
}

/// One invoke's parameters read up to `stop`, the first of each name kept.
fn read_params(
    s: &[u8],
    stop: usize,
    tools: &Tools,
    call: &mut Call,
    seen: &mut HashSet<Vec<u8>>,
    pos: &mut usize,
) {
    while let Some(p) = param_in(s, *pos, stop) {
        *pos = p.end;
        if seen.contains(&p.name) {
            continue;
        }
        seen.insert(p.name.clone());
        let value = value_of_param(&p.raw, p.string, tools.prop(&call.name, &p.name));
        call.args.push(Arg {
            key: p.name,
            value,
        });
    }
}

/// The invokes of a calls block's body `s[from..to]`.
fn read_calls(
    s: &[u8],
    from: usize,
    to: usize,
    tools: &Tools,
    ids: &IdSource,
    first_index: usize,
    out: &mut Vec<Call>,
) {
    let mut pos = from;
    while let Some(m) = invoke_open(s, pos, to) {
        let end = invoke_end(s, m.m.end, to);
        let nxt = invoke_open(s, m.m.end, to);
        let stop = if end.is_some()
            && (nxt.is_none() || end.unwrap().start < nxt.as_ref().unwrap().m.start)
        {
            end.unwrap().start
        } else if let Some(n) = &nxt {
            n.m.start
        } else {
            to
        };
        let mut call = Call::new(ids.make(first_index + out.len()), m.name);
        let mut seen: HashSet<Vec<u8>> = HashSet::new();
        let mut p = m.m.end;
        read_params(s, stop, tools, &mut call, &mut seen, &mut p);
        call.closed = end.is_some() && stop == end.unwrap().start;
        let closed = call.closed;
        out.push(call);
        pos = if closed { end.unwrap().end } else { stop };
        if !closed && nxt.is_none() {
            break;
        }
    }
}

#[derive(Clone, Debug)]
pub struct Reply {
    pub reasoning: Vec<u8>,
    pub content: Vec<u8>,
    pub calls: Vec<Call>,
}

pub struct Split<'a> {
    pub reasoning: &'a [u8],
    pub rest_at: usize,
}

fn trim_end_newlines(s: &[u8]) -> &[u8] {
    let mut b = s.len();
    while b > 0 && s[b - 1] == b'\n' {
        b -= 1;
    }
    &s[..b]
}

/// (reasoning, where the rest starts).
pub fn split<'a>(
    text: &'a [u8],
    thinking: bool,
    end: Option<usize>,
    blk: Option<Match>,
) -> Split<'a> {
    if !thinking {
        return Split {
            reasoning: b"",
            rest_at: 0,
        };
    }
    if let Some(e) = end {
        if blk.map_or(true, |b| e < b.start) {
            return Split {
                reasoning: &text[..e],
                rest_at: e + THINK_END.len(),
            };
        }
    }
    if let Some(b) = blk {
        let head = &text[..b.start];
        let r = if head.ends_with(b"\n\n") {
            &head[..head.len() - 2]
        } else {
            trim_end_newlines(head)
        };
        return Split {
            reasoning: r,
            rest_at: r.len(),
        };
    }
    Split {
        reasoning: text,
        rest_at: text.len(),
    }
}

/// A finished reply's parts (end-of-sentence tokens already removed).
pub fn parse(text: &[u8], thinking: bool, tools: &Tools, ids: &IdSource) -> Reply {
    let sp = split(
        text,
        thinking,
        scan::find_from(text, 0, THINK_END),
        block_tag(text, 0, text.len(), false),
    );
    let rest = &text[sp.rest_at..];
    let blk = if tools.offered() {
        block_tag(rest, 0, rest.len(), false)
    } else {
        None
    };
    let b = match blk {
        Some(b) => b,
        None => {
            return Reply {
                reasoning: sp.reasoning.to_vec(),
                content: rest.to_vec(),
                calls: Vec::new(),
            }
        }
    };
    let mut content = &rest[..b.start];
    if content.ends_with(b"\n\n") {
        content = &content[..content.len() - 2];
    }
    let close = block_tag(rest, b.end, rest.len(), true);
    let mut calls: Vec<Call> = Vec::new();
    read_calls(
        rest,
        b.end,
        close.map_or(rest.len(), |c| c.start),
        tools,
        ids,
        0,
        &mut calls,
    );
    let mut usable: Vec<Call> = Vec::new();
    for mut c in calls {
        if let Some(n) = tools.resolve(&c.name) {
            c.name = n.to_vec();
            usable.push(c);
        }
    }
    if usable.is_empty() {
        return Reply {
            reasoning: sp.reasoning.to_vec(),
            content: rest.to_vec(),
            calls: Vec::new(),
        };
    }
    Reply {
        reasoning: sp.reasoning.to_vec(),
        content: content.to_vec(),
        calls: usable,
    }
}

/// Why a tools reply's DSML markup gave no usable call, with <= `NOTE_WINDOW` bytes around its first tag (`note`).
#[derive(Clone, Debug)]
pub struct Note {
    pub at: usize,
    pub reason: Vec<u8>,
    pub window: Vec<u8>,
}

pub const NOTE_WINDOW: usize = 300;
const DSML: &[u8] = b"\xef\xbd\x9cDSML\xef\xbd\x9c";

/// For a reply whose DSML markup `parse` turns into no usable call: the note the server logs; else None.
pub fn note(text: &[u8], thinking: bool, tools: &Tools) -> Option<Note> {
    let hit = scan::find_from(text, 0, DSML)?;
    // the first tag's `<` / `</` when it has one
    let at = if hit >= 2 && text[hit - 2] == b'<' && text[hit - 1] == b'/' {
        hit - 2
    } else if hit >= 1 && text[hit - 1] == b'<' {
        hit - 1
    } else {
        hit
    };
    let reason = note_reason(text, thinking, tools)?;
    Some(Note {
        at,
        reason,
        window: window(text, at, NOTE_WINDOW).to_vec(),
    })
}

fn note_reason(text: &[u8], thinking: bool, tools: &Tools) -> Option<Vec<u8>> {
    if !tools.offered() {
        return Some(b"the request offered no tools".to_vec());
    }
    let sp = split(
        text,
        thinking,
        scan::find_from(text, 0, THINK_END),
        block_tag(text, 0, text.len(), false),
    );
    let rest = &text[sp.rest_at..];
    let b = match block_tag(rest, 0, rest.len(), false) {
        Some(b) => b,
        None => {
            if scan::find_from(rest, 0, DSML).is_none() {
                return Some(b"DSML markup only inside the reasoning (no calls block after it)".to_vec());
            }
            return Some(b"DSML tags but no calls / tool_calls / function_calls block opening tag".to_vec());
        }
    };
    let close = block_tag(rest, b.end, rest.len(), true);
    let mut calls: Vec<Call> = Vec::new();
    let scratch = IdSource::counted();
    read_calls(
        rest,
        b.end,
        close.map_or(rest.len(), |c| c.start),
        tools,
        &scratch,
        0,
        &mut calls,
    );
    if calls.is_empty() {
        if invoke_open(rest, b.end, rest.len()).is_none() {
            return Some(b"a calls block without a complete invoke header".to_vec());
        }
        return Some(b"an invoke that read as no call".to_vec());
    }
    for c in &calls {
        if tools.known(&c.name).is_some() {
            return None; // a usable call: parse emits it
        }
    }
    let mut reason = b"an invoke of a tool the request did not offer: \"".to_vec();
    reason.extend_from_slice(window(&calls[0].name, 0, 64));
    reason.push(b'"');
    if close.is_none() {
        reason.extend_from_slice(b" (calls block not closed)");
    }
    Some(reason)
}

fn utf8_seq_len_or_1(b: u8) -> usize {
    match b {
        0x00..=0x7f => 1,
        0xc0..=0xdf => 2,
        0xe0..=0xef => 3,
        0xf0..=0xf7 => 4,
        _ => 1,
    }
}

/// At most `max` bytes of `s` around `at` (a third before it), cut so no UTF-8 sequence is split.
pub fn window(s: &[u8], at: usize, max: usize) -> &[u8] {
    let p = at.min(s.len());
    let mut lo = p.saturating_sub(max / 3);
    let mut hi = s.len().min(lo + max);
    while lo < hi && s[lo] & 0xc0 == 0x80 {
        lo += 1; // not inside a sequence
    }
    if hi > lo {
        // the last sequence whole: not cut at hi (nor by the end of s itself)
        let mut k = hi - 1;
        while k > lo && s[k] & 0xc0 == 0x80 {
            k -= 1;
        }
        let need = utf8_seq_len_or_1(s[k]);
        if k + need > hi {
            hi = k;
        }
    }
    &s[lo..hi]
}

#[cfg(test)]
mod tests {
    use super::*;
    use tf_json::parse_text;

    fn tag(suffix: &[u8]) -> Vec<u8> {
        let mut v = scan::MARK.to_vec();
        v.extend_from_slice(suffix);
        v
    }

    fn close_tag(suffix: &[u8]) -> Vec<u8> {
        let mut v = scan::MARK_CLOSE.to_vec();
        v.extend_from_slice(suffix);
        v
    }

    fn push(out: &mut Vec<u8>, parts: &[&[u8]]) {
        for p in parts {
            out.extend_from_slice(p);
        }
    }

    #[test]
    fn a_thinking_reply_with_two_calls_streamed_in_pieces_and_parsed_whole_gives_the_same_arguments() {
        let tools_json = parse_text(
            br#"[{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}}}}},
 {"type":"function","function":{"name":"search","parameters":{"properties":{"q":{"type":"string"},"tags":{"type":"array"}}}}}]"#,
        )
        .unwrap();
        let tools = Tools::init(tools_json.as_array().unwrap());
        let mut text = Vec::new();
        push(
            &mut text,
            &[
                b"plan it",
                scan::THINK_END,
                b"Sure.\n\n",
                &tag(b" calls>\n"),
                &tag(b" invoke name=\"get_weather\">\n"),
                &tag(b" parameter name=\"city\" string=\"true\">Paris"),
                &close_tag(b" parameter>\n"),
                &tag(b" parameter name=\"days\" string=\"true\">3"),
                &close_tag(b" parameter>\n"),
                &close_tag(b" invoke>\n"),
                &tag(b" invoke name=\"Search\">\n"),
                &tag(b" parameter name=\"tags\" string=\"false\">[\"a\", [1"),
                &close_tag(b" parameter>\n"),
                &close_tag(b" invoke>\n"),
                &close_tag(b" calls>"),
            ],
        );
        let whole = parse(&text, true, &tools, &IdSource::default());
        assert_eq!(whole.reasoning, b"plan it");
        assert_eq!(whole.content, b"Sure.");
        assert_eq!(whole.calls.len(), 2);
        assert_eq!(whole.calls[0].arguments(), b"{\"city\":\"Paris\",\"days\":3}");
        assert_eq!(whole.calls[1].name, b"search");
        assert_eq!(whole.calls[1].arguments(), b"{\"tags\":[\"a\",[1]]}");

        let mut s = Stream::new(true, tools.clone(), IdSource::default());
        let mut out: Vec<Delta> = Vec::new();
        let mut i = 0usize;
        while i < text.len() {
            i = (i + 3).min(text.len());
            while i < text.len() && text[i] & 0xc0 == 0x80 {
                i += 1;
            }
            s.feed(&text[..i], false, &mut out);
        }
        s.finish(&text, &mut out);
        let mut reasoning = Vec::new();
        let mut content = Vec::new();
        let mut args: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
        for d in out {
            match d {
                Delta::Reasoning(r) => reasoning.extend_from_slice(&r),
                Delta::Content(c) => content.extend_from_slice(&c),
                Delta::Call { .. } => {}
                Delta::Arguments { index, text } => args[index].extend_from_slice(&text),
            }
        }
        assert_eq!(reasoning, b"plan it");
        assert_eq!(content, b"Sure.");
        assert_eq!(args[0], b"{\"city\":\"Paris\",\"days\":3}");
        assert_eq!(args[1], b"{\"tags\":[\"a\",[1]]}");
    }

    #[test]
    fn streamed_keys_and_call_names_outlive_the_text_they_were_read_from() {
        let tools_json = parse_text(
            br#"[{"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"},"timeout":{"type":"integer"}}}}}]"#,
        )
        .unwrap();
        let tools = Tools::init(tools_json.as_array().unwrap());
        let mut text = Vec::new();
        push(
            &mut text,
            &[
                b"ok",
                scan::THINK_END,
                &tag(b" calls>\n"),
                &tag(b" invoke name=\"bash\">\n"),
                &tag(b" parameter name=\"command\" string=\"true\">grep -n 'pub fn stdout' /home/user/.local/opt/zig/lib/std/Io/File.zig | head -40"),
                &close_tag(b" parameter>\n"),
                &tag(b" parameter name=\"timeout\" string=\"false\">30"),
                &close_tag(b" parameter>\n"),
                &close_tag(b" invoke>\n"),
                &close_tag(b" calls>"),
            ],
        );
        let mut s = Stream::new(true, tools.clone(), IdSource::default());
        let mut out: Vec<Delta> = Vec::new();
        let mut i = 0usize;
        while i < text.len() {
            i = (i + 3).min(text.len());
            while i < text.len() && text[i] & 0xc0 == 0x80 {
                i += 1;
            }
            // each feed gets a fresh copy of the prefix, so nothing can keep a reference into it
            let buf = text[..i].to_vec();
            s.feed(&buf, false, &mut out);
        }
        s.finish(&text, &mut out);
        let mut args = Vec::new();
        let mut name: Vec<u8> = Vec::new();
        for d in &out {
            match d {
                Delta::Call { name: n, .. } => name = n.clone(),
                Delta::Arguments { text, .. } => args.extend_from_slice(text),
                _ => {}
            }
        }
        assert_eq!(name, b"bash");
        let want = b"{\"command\":\"grep -n 'pub fn stdout' /home/user/.local/opt/zig/lib/std/Io/File.zig | head -40\",\"timeout\":30}";
        assert_eq!(args, want);
        assert_eq!(s.calls.len(), 1);
        assert_eq!(s.calls[0].arguments(), want);
    }

    #[test]
    fn note_reports_dsml_markup_that_yields_no_call_once_with_a_bounded_window() {
        let tools_json = parse_text(
            br#"[{"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}}]"#,
        )
        .unwrap();
        let tools = Tools::init(tools_json.as_array().unwrap());
        let mut good = Vec::new();
        push(
            &mut good,
            &[
                b"done",
                scan::THINK_END,
                b"ok\n\n",
                &tag(b" calls>\n"),
                &tag(b" invoke name=\"bash\">\n"),
                &tag(b" parameter name=\"command\" string=\"true\">ls"),
                &close_tag(b" parameter>\n"),
                &close_tag(b" invoke>\n"),
                &close_tag(b" calls>"),
            ],
        );
        assert!(note(&good, true, &tools).is_none());
        assert!(note(b"done\x3c/think>All set, nothing more to run.", true, &tools).is_none());

        let mut unknown = Vec::new();
        push(
            &mut unknown,
            &[
                b"x",
                scan::THINK_END,
                &tag(b" calls>\n"),
                &tag(b" invoke name=\"zsh\">\n"),
                &tag(b" parameter name=\"command\" string=\"true\">ls"),
                &close_tag(b" parameter>\n"),
                &close_tag(b" invoke>\n"),
                &close_tag(b" calls>"),
            ],
        );
        let n1 = note(&unknown, true, &tools).unwrap();
        assert!(String::from_utf8_lossy(&n1.reason).contains("did not offer: \"zsh\""));
        assert_eq!(n1.at, 9);

        let stray = tag(b" invoke name=\"bash\">");
        let n2 = note(&stray, false, &tools).unwrap();
        assert_eq!(
            n2.reason,
            b"DSML tags but no calls / tool_calls / function_calls block opening tag"
        );
        assert_eq!(n2.at, 0);
        assert_eq!(n2.window, stray);

        let mut long = Vec::new();
        for _ in 0..400 {
            long.extend_from_slice("é".as_bytes());
        }
        long.extend_from_slice(scan::THINK_END);
        long.extend_from_slice(&tag(b" calls>\n"));
        long.extend_from_slice(&tag(b" invoke name=\"ba"));
        let n3 = note(&long, true, &tools).unwrap();
        assert_eq!(
            n3.reason,
            b"a calls block without a complete invoke header"
        );
        assert!(n3.window.len() <= NOTE_WINDOW);
        assert!(std::str::from_utf8(&n3.window).is_ok());
        assert!(long.ends_with(&n3.window));

        let e = "aé€😀b".as_bytes();
        for at in 0..=e.len() {
            for max in [0usize, 1, 2, 3, 4, 5, 300] {
                let w = window(e, at, max);
                assert!(w.len() <= max);
                assert!(std::str::from_utf8(w).is_ok());
            }
        }
        assert_eq!(window(e, 3, 300), e);
        assert_eq!(window(e, 0, 4), "aé".as_bytes());
        let cut = "ab€".as_bytes();
        assert_eq!(window(&cut[..4], 0, 300), b"ab");
        assert_eq!(window(b"", 0, NOTE_WINDOW), b"");
    }

    #[test]
    fn a_call_to_a_tool_the_request_did_not_offer_goes_out_as_a_call_whole_and_streamed() {
        let tools_json = parse_text(
            br#"[{"type":"function","function":{"name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"}}}}}]"#,
        )
        .unwrap();
        let tools = Tools::init(tools_json.as_array().unwrap());
        let mut text = Vec::new();
        push(
            &mut text,
            &[
                b"look",
                scan::THINK_END,
                b"Here it is.\n\n",
                &tag(b" calls>\n"),
                &tag(b" invoke name=\"take_screenshot\">\n"),
                &tag(b" parameter name=\"full\" string=\"false\">true"),
                &close_tag(b" parameter>\n"),
                &close_tag(b" invoke>\n"),
                &close_tag(b" calls>"),
            ],
        );
        let whole = parse(&text, true, &tools, &IdSource::default());
        assert_eq!(whole.content, b"Here it is.");
        assert_eq!(whole.calls.len(), 1);
        assert_eq!(whole.calls[0].name, b"take_screenshot");
        assert_eq!(whole.calls[0].arguments(), b"{\"full\":true}");

        let mut s = Stream::new(true, tools.clone(), IdSource::default());
        let mut out: Vec<Delta> = Vec::new();
        let mut i = 0usize;
        while i < text.len() {
            i = (i + 5).min(text.len());
            while i < text.len() && text[i] & 0xc0 == 0x80 {
                i += 1;
            }
            s.feed(&text[..i], false, &mut out);
        }
        s.finish(&text, &mut out);
        let mut name: Vec<u8> = Vec::new();
        let mut args = Vec::new();
        let mut content = Vec::new();
        for d in out {
            match d {
                Delta::Call { name: n, .. } => name = n,
                Delta::Arguments { text, .. } => args.extend_from_slice(&text),
                Delta::Content(c) => content.extend_from_slice(&c),
                Delta::Reasoning(_) => {}
            }
        }
        assert_eq!(name, b"take_screenshot");
        assert_eq!(args, b"{\"full\":true}");
        assert_eq!(content, b"Here it is.");

        // a known tool still goes out under its offered spelling
        let mut cased_text = Vec::new();
        push(
            &mut cased_text,
            &[
                &tag(b" calls>\n"),
                &tag(b" invoke name=\"BASH\">\n"),
                &close_tag(b" invoke>\n"),
                &close_tag(b" calls>"),
            ],
        );
        let cased = parse(&cased_text, false, &tools, &IdSource::default());
        assert_eq!(cased.calls[0].name, b"bash");

        // an invoke without a name is not a call: the reply stays text
        let mut nameless = Vec::new();
        push(
            &mut nameless,
            &[
                &tag(b" calls>\n"),
                &tag(b" invoke name=\"\">\n"),
                &close_tag(b" invoke>\n"),
                &close_tag(b" calls>"),
            ],
        );
        let n = parse(&nameless, false, &tools, &IdSource::default());
        assert_eq!(n.calls.len(), 0);
        assert_eq!(n.content, nameless);
    }
}
