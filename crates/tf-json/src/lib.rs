//! Python-compatible JSON for the DeepSeek-V4.1 host layer.
//!
//! Mirrors `zig/src/server/json.zig`, `json_parse.zig`, `json_write.zig`:
//! ordered objects, arbitrary-precision ints, WTF-8 strings (lone surrogates kept as bytes),
//! `json.dumps` separators/escapes and `repr(float)` formatting.

use std::borrow::Cow;
use std::sync::atomic::{AtomicBool, Ordering};
use std::collections::HashMap;

const MAX_DEPTH: usize = 900;
const STRICT_MAX_DEPTH: usize = 64;
const STRICT_STRING_BYTES: usize = 1 << 20;

#[derive(Clone, Debug)]
pub enum Value {
    Null,
    Bool(bool),
    /// Canonical decimal text: Python ints have no size limit.
    Int(Vec<u8>),
    /// Raw number text when parsing with `parse_numbers = false` (Zig `std.json.Value.number_string`).
    NumberString(Vec<u8>),
    Float(f64),
    /// Raw bytes: valid UTF-8 or WTF-8 (a lone surrogate encoded as its three bytes).
    String(Vec<u8>),
    Array(Vec<Value>),
    Object(Object),
}

#[derive(Clone, Debug, Default)]
pub struct Object {
    entries: Vec<(Cow<'static, [u8]>, Value)>,
    index: HashMap<Cow<'static, [u8]>, usize>,
}

impl Object {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            index: HashMap::new(),
        }
    }

    pub fn with_capacity(n: usize) -> Self {
        Self {
            entries: Vec::with_capacity(n),
            index: HashMap::with_capacity(n),
        }
    }

    pub fn get(&self, key: &[u8]) -> Option<&Value> {
        self.index.get(key).map(|&i| &self.entries[i].1)
    }

    pub fn get_mut(&mut self, key: &[u8]) -> Option<&mut Value> {
        let i = *self.index.get(key)?;
        Some(&mut self.entries[i].1)
    }

    /// A repeated key keeps its first place and its last value, as `dict()` does.
    pub fn insert(&mut self, key: impl Into<Cow<'static, [u8]>>, value: Value) {
        let key = key.into();
        if let Some(&i) = self.index.get(key.as_ref()) {
            self.entries[i].1 = value;
            return;
        }
        let i = self.entries.len();
        self.index.insert(key.clone(), i);
        self.entries.push((key, value));
    }

    /// Inserts a static key without allocating: the entry and the index share the `&'static [u8]`.
    pub fn insert_static(&mut self, key: &'static [u8], value: Value) {
        self.insert(Cow::Borrowed(key), value);
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn iter(&self) -> impl Iterator<Item = (&[u8], &Value)> {
        self.entries.iter().map(|(k, v)| (k.as_ref(), v))
    }

    pub fn entries(&self) -> &[(Cow<'static, [u8]>, Value)] {
        &self.entries
    }
}

impl Value {
    pub fn get(&self, key: &[u8]) -> Option<&Value> {
        match self {
            Value::Object(o) => o.get(key),
            _ => None,
        }
    }

    pub fn get_mut(&mut self, key: &[u8]) -> Option<&mut Value> {
        match self {
            Value::Object(o) => o.get_mut(key),
            _ => None,
        }
    }

    pub fn as_array_mut(&mut self) -> Option<&mut Vec<Value>> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_object_mut(&mut self) -> Option<&mut Object> {
        match self {
            Value::Object(o) => Some(o),
            _ => None,
        }
    }

    /// Python truthiness: None, False, 0, 0.0, "", [] and {} are false.
    pub fn truthy(&self) -> bool {
        match self {
            Value::Null => false,
            Value::Bool(b) => *b,
            Value::Int(t) => t.as_slice() != b"0",
            Value::NumberString(t) => t.as_slice() != b"0",
            Value::Float(f) => *f != 0.0,
            Value::String(s) => !s.is_empty(),
            Value::Array(a) => !a.is_empty(),
            Value::Object(o) => !o.is_empty(),
        }
    }

    pub fn as_str(&self) -> Option<&[u8]> {
        match self {
            Value::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&Object> {
        match self {
            Value::Object(o) => Some(o),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn is_null(&self) -> bool {
        matches!(self, Value::Null)
    }

    pub fn str_or<'a>(v: Option<&'a Value>) -> &'a [u8] {
        match v {
            Some(Value::String(s)) => s,
            _ => b"",
        }
    }
}

/// A JSON string literal of `s` (`json.dumps(s)`).
pub fn quote(s: &[u8], o: Options) -> Vec<u8> {
    let mut out = Vec::new();
    write_string(&mut out, s, o);
    out
}

pub fn stringify(v: &Value, o: Options) -> Vec<u8> {
    let mut out = Vec::new();
    write_value(&mut out, v, o);
    out
}

#[derive(Clone, Copy, Debug)]
pub struct Options {
    /// `ensure_ascii`
    pub ascii: bool,
    /// `separators=(",", ":")`
    pub compact: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            ascii: true,
            compact: false,
        }
    }
}

pub fn write_value(out: &mut Vec<u8>, v: &Value, o: Options) {
    match v {
        Value::Null => out.extend_from_slice(b"null"),
        Value::Bool(b) => out.extend_from_slice(if *b { b"true" } else { b"false" }),
        Value::Int(t) => out.extend_from_slice(t),
        Value::NumberString(t) => out.extend_from_slice(t),
        Value::Float(f) => out.extend_from_slice(&float_json(*f)),
        Value::String(s) => write_string(out, s, o),
        Value::Array(items) => {
            out.push(b'[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.extend_from_slice(if o.compact { b"," } else { b", " });
                }
                write_value(out, item, o);
            }
            out.push(b']');
        }
        Value::Object(obj) => {
            out.push(b'{');
            for (i, (k, item)) in obj.entries().iter().enumerate() {
                if i > 0 {
                    out.extend_from_slice(if o.compact { b"," } else { b", " });
                }
                write_string(out, k, o);
                out.extend_from_slice(if o.compact { b":" } else { b": " });
                write_value(out, item, o);
            }
            out.push(b'}');
        }
    }
}

fn hex_lower(out: &mut Vec<u8>, n: u32) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push(HEX[((n >> 12) & 0xf) as usize]);
    out.push(HEX[((n >> 8) & 0xf) as usize]);
    out.push(HEX[((n >> 4) & 0xf) as usize]);
    out.push(HEX[(n & 0xf) as usize]);
}

pub fn write_string(out: &mut Vec<u8>, s: &[u8], o: Options) {
    out.push(b'"');
    let mut i = 0usize;
    let mut plain = 0usize;
    while i < s.len() {
        let c = s[i];
        let short: Option<&[u8]> = match c {
            b'"' => Some(b"\\\""),
            b'\\' => Some(b"\\\\"),
            b'\n' => Some(b"\\n"),
            b'\r' => Some(b"\\r"),
            b'\t' => Some(b"\\t"),
            8 => Some(b"\\b"),
            12 => Some(b"\\f"),
            _ => None,
        };
        if short.is_none() && c >= 0x20 && !(o.ascii && c >= 0x7f) {
            i += 1;
            continue;
        }
        out.extend_from_slice(&s[plain..i]);
        if let Some(e) = short {
            out.extend_from_slice(e);
            i += 1;
        } else if c < 0x80 {
            out.extend_from_slice(b"\\u00");
            out.push(HEX[(c >> 4) as usize]);
            out.push(HEX[(c & 0xf) as usize]);
            i += 1;
        } else {
            // a sequence cut short at the string's end is U+FFFD and consumes only the bytes that are there
            let full = utf8_byte_sequence_length(c);
            let n = full.min(s.len() - i);
            let code = if n < full {
                0xfffd
            } else {
                decode_wtf8(&s[i..i + n])
            };
            if code >= 0x10000 {
                let v = code - 0x10000;
                out.extend_from_slice(b"\\u");
                hex_lower(out, 0xd800 + (v >> 10));
                out.extend_from_slice(b"\\u");
                hex_lower(out, 0xdc00 + (v & 0x3ff));
            } else {
                out.extend_from_slice(b"\\u");
                hex_lower(out, code);
            }
            i += n;
        }
        plain = i;
    }
    out.extend_from_slice(&s[plain..]);
    out.push(b'"');
}

const HEX: &[u8; 16] = b"0123456789abcdef";

fn utf8_byte_sequence_length(first: u8) -> usize {
    match first {
        0x00..=0x7F => 1,
        0xC0..=0xDF => 2,
        0xE0..=0xEF => 3,
        0xF0..=0xF7 => 4,
        _ => 1,
    }
}

fn decode_wtf8(b: &[u8]) -> u32 {
    match b.len() {
        2 => (((b[0] & 0x1f) as u32) << 6) | (b[1] & 0x3f) as u32,
        3 => {
            (((b[0] & 0x0f) as u32) << 12)
                | (((b[1] & 0x3f) as u32) << 6)
                | (b[2] & 0x3f) as u32
        }
        4 => {
            (((b[0] & 0x07) as u32) << 18)
                | (((b[1] & 0x3f) as u32) << 12)
                | (((b[2] & 0x3f) as u32) << 6)
                | (b[3] & 0x3f) as u32
        }
        _ => 0xfffd,
    }
}

/// Python's json float text: repr, with NaN and Infinity spelled as JavaScript does.
pub fn float_json(f: f64) -> Vec<u8> {
    if f.is_nan() {
        return b"NaN".to_vec();
    }
    if f.is_infinite() {
        return if f > 0.0 {
            b"Infinity".to_vec()
        } else {
            b"-Infinity".to_vec()
        };
    }
    float_repr(f)
}

/// `repr(float)`: the shortest round-trip digits, fixed between 1e-4 and 1e16, else exponent form.
pub fn float_repr(f: f64) -> Vec<u8> {
    if f.is_nan() {
        return b"nan".to_vec();
    }
    if f.is_infinite() {
        return if f > 0.0 {
            b"inf".to_vec()
        } else {
            b"-inf".to_vec()
        };
    }
    if f == 0.0 {
        return if f.is_sign_negative() {
            b"-0.0".to_vec()
        } else {
            b"0.0".to_vec()
        };
    }
    let sci = format!("{:e}", f);
    let bytes = sci.as_bytes();
    let negative = bytes[0] == b'-';
    let mut i = if negative { 1 } else { 0 };
    let mut digits: Vec<u8> = Vec::with_capacity(24);
    while i < bytes.len() && bytes[i] != b'e' {
        if bytes[i] != b'.' {
            digits.push(bytes[i]);
        }
        i += 1;
    }
    while digits.len() > 1 && *digits.last().unwrap() == b'0' {
        digits.pop();
    }
    let exp: i32 = std::str::from_utf8(&bytes[i + 1..])
        .ok()
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(0);
    let decpt = exp + 1;
    let n = digits.len();
    let mut out: Vec<u8> = Vec::with_capacity(32);
    if negative {
        out.push(b'-');
    }
    if decpt <= -4 || decpt > 16 {
        out.push(digits[0]);
        if n > 1 {
            out.push(b'.');
            out.extend_from_slice(&digits[1..n]);
        }
        out.push(b'e');
        out.push(if exp < 0 { b'-' } else { b'+' });
        let mag = exp.unsigned_abs();
        if mag < 10 {
            out.push(b'0');
        }
        out.extend_from_slice(mag.to_string().as_bytes());
    } else if decpt <= 0 {
        out.extend_from_slice(b"0.");
        for _ in 0..(-decpt) {
            out.push(b'0');
        }
        out.extend_from_slice(&digits[..n]);
    } else {
        let d = decpt as usize;
        if d >= n {
            out.extend_from_slice(&digits[..n]);
            for _ in 0..d - n {
                out.push(b'0');
            }
            out.extend_from_slice(b".0");
        } else {
            out.extend_from_slice(&digits[..d]);
            out.push(b'.');
            out.extend_from_slice(&digits[d..n]);
        }
    }
    out
}

// -- parser -----------------------------------------------------------------------------------------------------------

static STRICT_INPUT_LIMITS: AtomicBool = AtomicBool::new(false);

/// Sets the strict-input-limits switch (`TENSORFOLD_HTTP_STRICT_INPUT_LIMITS=1`): the engine's `EngineConfig`
/// loads it once at startup, the parser reads it here.
pub fn set_strict_input_limits(on: bool) {
    STRICT_INPUT_LIMITS.store(on, Ordering::Relaxed);
}

/// The strict-input-limits switch, off until `set_strict_input_limits(true)`.
pub fn strict_input_limits() -> bool {
    STRICT_INPUT_LIMITS.load(Ordering::Relaxed)
}

fn strict_enabled() -> bool {
    strict_input_limits()
}

/// Decode `bytes` as UTF-8 (a BOM dropped, surrogates passed) and parse one JSON document.
pub fn parse(bytes: &[u8]) -> Result<Value, String> {
    parse_walk(bytes, true)
}

/// Like `parse`, but numbers are kept as their exact source text (Zig `parse_numbers = false`).
pub fn parse_raw_numbers(bytes: &[u8]) -> Result<Value, String> {
    parse_walk(bytes, false)
}

/// `json.loads` on a Python str: a leading BOM is refused, as for text that was already decoded.
pub fn parse_text(text: &[u8]) -> Result<Value, String> {
    if text.starts_with(b"\xef\xbb\xbf") {
        return Err("Unexpected UTF-8 BOM (decode using utf-8-sig): line 1 column 1 (char 0)".to_string());
    }
    parse(text)
}

fn parse_walk(bytes: &[u8], parse_numbers: bool) -> Result<Value, String> {
    let (text, offset) = if bytes.starts_with(b"\xef\xbb\xbf") {
        (&bytes[3..], 3usize)
    } else {
        (bytes, 0usize)
    };
    if let Some(message) = utf8_error(text, offset) {
        return Err(message);
    }
    let mut p = Parser {
        s: text,
        pos: 0,
        message: String::new(),
        strict: strict_enabled(),
        parse_numbers,
    };
    let start = p.skip(0);
    let value = match p.value(start, 0) {
        Ok(v) => v,
        Err(()) => return Err(p.message),
    };
    let end = p.skip(p.pos);
    if end != text.len() {
        return Err(p.fail("Extra data", end));
    }
    Ok(value)
}

fn decode_error(byte: u8, start: usize, end: usize, reason: &str) -> String {
    if end - start == 1 {
        format!(
            "'utf-8' codec can't decode byte 0x{:02x} in position {}: {}",
            byte, start, reason
        )
    } else {
        format!(
            "'utf-8' codec can't decode bytes in position {}-{}: {}",
            start,
            end - 1,
            reason
        )
    }
}

fn utf8_error(s: &[u8], offset: usize) -> Option<String> {
    let mut i = 0usize;
    while i < s.len() {
        let c = s[i];
        if c < 0x80 {
            i += 1;
            continue;
        }
        let need: usize = if (0xc2..=0xdf).contains(&c) {
            1
        } else if (0xe0..=0xef).contains(&c) {
            2
        } else if (0xf0..=0xf4).contains(&c) {
            3
        } else {
            0
        };
        if need == 0 {
            return Some(decode_error(
                c,
                offset + i,
                offset + i + 1,
                "invalid start byte",
            ));
        }
        for k in 1..=need {
            if i + k >= s.len() {
                return Some(decode_error(
                    c,
                    offset + i,
                    offset + s.len(),
                    "unexpected end of data",
                ));
            }
            let b = s[i + k];
            let (lo, hi) = if k == 1 {
                match c {
                    0xe0 => (0xa0, 0xbf),
                    0xf0 => (0x90, 0xbf),
                    0xf4 => (0x80, 0x8f),
                    _ => (0x80, 0xbf),
                }
            } else {
                (0x80, 0xbf)
            };
            if b < lo || b > hi {
                return Some(decode_error(
                    c,
                    offset + i,
                    offset + i + k,
                    "invalid continuation byte",
                ));
            }
        }
        i += need + 1;
    }
    None
}

struct Parser<'a> {
    s: &'a [u8],
    pos: usize,
    message: String,
    strict: bool,
    parse_numbers: bool,
}

type PResult<T> = Result<T, ()>;

impl<'a> Parser<'a> {
    fn skip(&self, at: usize) -> usize {
        let mut i = at;
        while i < self.s.len()
            && matches!(self.s[i], b' ' | b'\t' | b'\n' | b'\r')
        {
            i += 1;
        }
        i
    }

    /// Records Python's `msg: line L column C (char N)` for a failure at byte `at`.
    fn fail(&self, msg: &str, at: usize) -> String {
        let at = at.min(self.s.len());
        let mut chars = 0usize;
        let mut line = 1usize;
        let mut last_newline: Option<usize> = None;
        for &b in &self.s[..at] {
            if b & 0xc0 == 0x80 {
                continue;
            }
            if b == b'\n' {
                line += 1;
                last_newline = Some(chars);
            }
            chars += 1;
        }
        let column = match last_newline {
            Some(n) => chars - n,
            None => chars + 1,
        };
        format!("{}: line {} column {} (char {})", msg, line, column, chars)
    }

    fn syntax<T>(&mut self, msg: &str, at: usize) -> PResult<T> {
        self.message = self.fail(msg, at);
        Err(())
    }

    fn recursion<T>(&mut self, kind: &str) -> PResult<T> {
        self.message = format!(
            "maximum recursion depth exceeded while decoding a JSON {} from a unicode string",
            kind
        );
        Err(())
    }

    fn value(&mut self, at: usize, depth: usize) -> PResult<Value> {
        if at >= self.s.len() {
            return self.syntax("Expecting value", at);
        }
        match self.s[at] {
            b'"' => Ok(Value::String(self.string(at + 1)?)),
            b'{' => {
                let limit = if self.strict {
                    STRICT_MAX_DEPTH
                } else {
                    MAX_DEPTH
                };
                if depth >= limit {
                    return self.recursion("object");
                }
                self.object(at + 1, depth + 1)
            }
            b'[' => {
                let limit = if self.strict {
                    STRICT_MAX_DEPTH
                } else {
                    MAX_DEPTH
                };
                if depth >= limit {
                    return self.recursion("array");
                }
                self.array(at + 1, depth + 1)
            }
            b'n' => self.word(at, b"null", Value::Null),
            b't' => self.word(at, b"true", Value::Bool(true)),
            b'f' => self.word(at, b"false", Value::Bool(false)),
            b'N' => self.word(at, b"NaN", Value::Float(f64::NAN)),
            b'I' => self.word(at, b"Infinity", Value::Float(f64::INFINITY)),
            b'-' => {
                if self.s[at..].starts_with(b"-Infinity") {
                    self.pos = at + 9;
                    Ok(Value::Float(f64::NEG_INFINITY))
                } else {
                    self.number_at(at)
                }
            }
            _ => self.number_at(at),
        }
    }

    fn word(&mut self, at: usize, text: &[u8], v: Value) -> PResult<Value> {
        if !self.s[at..].starts_with(text) {
            return self.syntax("Expecting value", at);
        }
        self.pos = at + text.len();
        Ok(v)
    }

    fn number_at(&mut self, start: usize) -> PResult<Value> {
        let s = self.s;
        let mut i = start;
        if i < s.len() && s[i] == b'-' {
            i += 1;
        }
        if i < s.len() && (b'1'..=b'9').contains(&s[i]) {
            i += 1;
            while i < s.len() && s[i].is_ascii_digit() {
                i += 1;
            }
        } else if i < s.len() && s[i] == b'0' {
            i += 1;
        } else {
            return self.syntax("Expecting value", start);
        }
        let mut is_float = false;
        if i + 1 < s.len() && s[i] == b'.' && s[i + 1].is_ascii_digit() {
            is_float = true;
            i += 2;
            while i < s.len() && s[i].is_ascii_digit() {
                i += 1;
            }
        }
        if i + 1 < s.len() && (s[i] == b'e' || s[i] == b'E') {
            let e_start = i;
            i += 1;
            if i + 1 < s.len() && (s[i] == b'-' || s[i] == b'+') {
                i += 1;
            }
            while i < s.len() && s[i].is_ascii_digit() {
                i += 1;
            }
            if s[i - 1].is_ascii_digit() {
                is_float = true;
            } else {
                i = e_start;
            }
        }
        self.pos = i;
        let text = &s[start..i];
        if !self.parse_numbers {
            return Ok(Value::NumberString(text.to_vec()));
        }
        if is_float {
            let f = std::str::from_utf8(text)
                .ok()
                .and_then(|t| t.parse::<f64>().ok())
                .unwrap_or(0.0);
            Ok(Value::Float(f))
        } else {
            Ok(Value::Int(self.canonical_int(text)?))
        }
    }

    fn canonical_int(&mut self, text: &[u8]) -> PResult<Vec<u8>> {
        let digits = if text[0] == b'-' {
            text.len() - 1
        } else {
            text.len()
        };
        if digits > 4300 {
            self.message = format!(
                "Exceeds the limit (4300 digits) for integer string conversion: value has {} digits; use sys.set_int_max_str_digits() to increase the limit",
                digits
            );
            return Err(());
        }
        if text == b"-0" {
            Ok(b"0".to_vec())
        } else {
            Ok(text.to_vec())
        }
    }

    fn string_room(&mut self, current: usize, extra: usize, at: usize) -> PResult<()> {
        if self.strict
            && (current > STRICT_STRING_BYTES || extra > STRICT_STRING_BYTES - current)
        {
            return self.syntax("strict JSON string exceeds 1048576 bytes", at);
        }
        Ok(())
    }

    fn string(&mut self, begin: usize) -> PResult<Vec<u8>> {
        self.decode_string(begin)
    }

    fn decode_string(&mut self, begin: usize) -> PResult<Vec<u8>> {
        let s = self.s;
        let mut out: Vec<u8> = Vec::new();
        let mut i = begin;
        loop {
            let chunk_start = i;
            while i < s.len() && s[i] != b'"' && s[i] != b'\\' && s[i] >= 0x20 {
                i += 1;
            }
            if i >= s.len() {
                return self.syntax("Unterminated string starting at", begin - 1);
            }
            if s[i] < 0x20 {
                return self.syntax("Invalid control character at", i);
            }
            if s[i] == b'"' {
                self.string_room(out.len(), i - chunk_start, i)?;
                if out.is_empty() {
                    self.pos = i + 1;
                    return Ok(s[chunk_start..i].to_vec());
                }
                out.extend_from_slice(&s[chunk_start..i]);
                self.pos = i + 1;
                return Ok(out);
            }
            self.string_room(out.len(), i - chunk_start, i)?;
            out.extend_from_slice(&s[chunk_start..i]);
            i += 1; // the backslash
            if i >= s.len() {
                return self.syntax("Unterminated string starting at", begin - 1);
            }
            let c = s[i];
            if c != b'u' {
                let mapped: u8 = match c {
                    b'"' => b'"',
                    b'\\' => b'\\',
                    b'/' => b'/',
                    b'b' => 8,
                    b'f' => 12,
                    b'n' => b'\n',
                    b'r' => b'\r',
                    b't' => b'\t',
                    _ => return self.syntax("Invalid \\escape", i - 1),
                };
                self.string_room(out.len(), 1, i)?;
                out.push(mapped);
                i += 1;
                continue;
            }
            let u_at = i;
            i += 1;
            if i + 4 >= s.len() {
                return self.syntax("Invalid \\uXXXX escape", u_at);
            }
            let mut code: u32 = match hex4(&s[i..i + 4]) {
                Some(v) => v,
                None => return self.syntax("Invalid \\uXXXX escape", u_at),
            };
            i += 4;
            if (0xd800..=0xdbff).contains(&code)
                && i + 6 < s.len()
                && s[i] == b'\\'
                && s[i + 1] == b'u'
            {
                let low = match hex4(&s[i + 2..i + 6]) {
                    Some(v) => v,
                    None => return self.syntax("Invalid \\uXXXX escape", i + 1),
                };
                if (0xdc00..=0xdfff).contains(&low) {
                    code = 0x10000 + ((code - 0xd800) << 10) + (low - 0xdc00);
                    i += 6;
                }
            }
            let mut buf = [0u8; 4];
            let n = wtf8_encode(code, &mut buf);
            self.string_room(out.len(), n, i)?;
            out.extend_from_slice(&buf[..n]);
        }
    }

    fn object(&mut self, after_brace: usize, depth: usize) -> PResult<Value> {
        let mut o = Object::new();
        let mut i = self.skip(after_brace);
        if i < self.s.len() && self.s[i] == b'}' {
            self.pos = i + 1;
            return Ok(Value::Object(o));
        }
        loop {
            if self.strict && o.len() >= 4096 {
                return self.syntax("strict JSON object has too many entries", i);
            }
            if i >= self.s.len() || self.s[i] != b'"' {
                return self.syntax("Expecting property name enclosed in double quotes", i);
            }
            let key = self.string(i + 1)?;
            i = self.skip(self.pos);
            if i >= self.s.len() || self.s[i] != b':' {
                return self.syntax("Expecting ':' delimiter", i);
            }
            i = self.skip(i + 1);
            let v = self.value(i, depth)?;
            o.insert(key, v);
            i = self.skip(self.pos);
            if i < self.s.len() && self.s[i] == b'}' {
                self.pos = i + 1;
                return Ok(Value::Object(o));
            }
            if i >= self.s.len() || self.s[i] != b',' {
                return self.syntax("Expecting ',' delimiter", i);
            }
            let comma = i;
            i = self.skip(i + 1);
            if i < self.s.len() && self.s[i] == b'}' {
                return self.syntax("Illegal trailing comma before end of object", comma);
            }
        }
    }

    fn array(&mut self, after_bracket: usize, depth: usize) -> PResult<Value> {
        let mut list: Vec<Value> = Vec::new();
        let mut i = self.skip(after_bracket);
        if i < self.s.len() && self.s[i] == b']' {
            self.pos = i + 1;
            return Ok(Value::Array(list));
        }
        loop {
            if self.strict && list.len() >= 32768 {
                return self.syntax("strict JSON array has too many entries", i);
            }
            list.push(self.value(i, depth)?);
            i = self.skip(self.pos);
            if i < self.s.len() && self.s[i] == b']' {
                self.pos = i + 1;
                return Ok(Value::Array(list));
            }
            if i >= self.s.len() || self.s[i] != b',' {
                return self.syntax("Expecting ',' delimiter", i);
            }
            let comma = i;
            i = self.skip(i + 1);
            if i < self.s.len() && self.s[i] == b']' {
                return self.syntax("Illegal trailing comma before end of array", comma);
            }
        }
    }
}

fn hex4(h: &[u8]) -> Option<u32> {
    let mut v: u32 = 0;
    for &c in h {
        let d = match c {
            b'0'..=b'9' => (c - b'0') as u32,
            b'a'..=b'f' => (c - b'a' + 10) as u32,
            b'A'..=b'F' => (c - b'A' + 10) as u32,
            _ => return None,
        };
        v = v * 16 + d;
    }
    Some(v)
}

/// UTF-8, with a lone surrogate written as its three bytes (WTF-8) as Python's str keeps it.
pub fn wtf8_encode(code: u32, buf: &mut [u8; 4]) -> usize {
    if code < 0x80 {
        buf[0] = code as u8;
        return 1;
    }
    if code < 0x800 {
        buf[0] = (0xc0 | (code >> 6)) as u8;
        buf[1] = (0x80 | (code & 0x3f)) as u8;
        return 2;
    }
    if code < 0x10000 {
        buf[0] = (0xe0 | (code >> 12)) as u8;
        buf[1] = (0x80 | ((code >> 6) & 0x3f)) as u8;
        buf[2] = (0x80 | (code & 0x3f)) as u8;
        return 3;
    }
    buf[0] = (0xf0 | (code >> 18)) as u8;
    buf[1] = (0x80 | ((code >> 12) & 0x3f)) as u8;
    buf[2] = (0x80 | ((code >> 6) & 0x3f)) as u8;
    buf[3] = (0x80 | (code & 0x3f)) as u8;
    4
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_error_messages() {
        let cases: &[(&[u8], &str)] = &[
            (b"", "Expecting value: line 1 column 1 (char 0)"),
            (
                b"{\"a\":1,}",
                "Illegal trailing comma before end of object: line 1 column 7 (char 6)",
            ),
            (
                b"[1,\n 2,\n x]",
                "Expecting value: line 3 column 2 (char 9)",
            ),
            (
                b"\"\\u12\"",
                "Invalid \\uXXXX escape: line 1 column 3 (char 2)",
            ),
            (
                b"\"\xe2\x82\"",
                "'utf-8' codec can't decode bytes in position 1-2: invalid continuation byte",
            ),
            (
                b"\xff",
                "'utf-8' codec can't decode byte 0xff in position 0: invalid start byte",
            ),
            (b"1.", "Extra data: line 1 column 2 (char 1)"),
            (
                b"\"\xc3\xa9\\x\"",
                "Invalid \\escape: line 1 column 3 (char 2)",
            ),
        ];
        for (input, want) in cases {
            assert_eq!(parse(input).unwrap_err(), *want, "input {:?}", input);
        }
    }

    #[test]
    fn float_repr_matches_python() {
        let cases: &[(f64, &str)] = &[
            (1e16, "1e+16"),
            (1e15, "1000000000000000.0"),
            (0.0001, "0.0001"),
            (0.00001, "1e-05"),
            (100.0, "100.0"),
            (0.1, "0.1"),
            (1.0 / 3.0, "0.3333333333333333"),
            (123456789012345678.0, "1.2345678901234568e+17"),
            (-2.5, "-2.5"),
            (5e-324, "5e-324"),
            (1.7976931348623157e308, "1.7976931348623157e+308"),
            (42.0, "42.0"),
            (f64::NAN, "nan"),
            (f64::INFINITY, "inf"),
            (f64::NEG_INFINITY, "-inf"),
        ];
        for (f, want) in cases {
            assert_eq!(String::from_utf8(float_repr(*f)).unwrap(), *want);
        }
    }

    #[test]
    fn dumps_matches_python() {
        let v = parse(b"{\"a\": [1, 2.50, \"\xc3\xa9\\n\xf0\x9f\x98\x80\x7f\"], \"b\": {}, \"c\": -0}").unwrap();
        assert_eq!(
            stringify(&v, Options::default()),
            b"{\"a\": [1, 2.5, \"\\u00e9\\n\\ud83d\\ude00\\u007f\"], \"b\": {}, \"c\": 0}"
        );
        assert_eq!(
            stringify(&v, Options { ascii: false, compact: true }),
            "{\"a\":[1,2.5,\"\u{e9}\\n\u{1f600}\u{7f}\"],\"b\":{},\"c\":0}".as_bytes()
        );
    }

    #[test]
    fn truncated_utf8_at_string_end_is_fffd() {
        let cases: &[(&[u8], &str)] = &[
            (b"ab\xe2", r#""ab\ufffd""#),
            (b"ab\xe2\x82", r#""ab\ufffd""#),
            (b"\xf0\x9f\x98", r#""\ufffd""#),
            (b"x\xe2\x82\xac", r#""x\u20ac""#),
        ];
        for (input, want) in cases {
            let mut out = Vec::new();
            write_string(&mut out, input, Options::default());
            assert_eq!(String::from_utf8(out).unwrap(), *want);
        }
    }
}
