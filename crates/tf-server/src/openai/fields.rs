//! Request field checks shared by every route: numbers, stops, thinking switches, efforts, probabilities.
//! Mirrors `fields.zig`.

use tf_json::Value;

use crate::errors::{Cx, Kind};

pub const EFFORTS: &[&str] = &["none", "minimal", "low", "medium", "high", "xhigh", "max"];
const EFFORT_ORDER: &[&str] = &["max", "xhigh", "high", "medium", "low", "minimal"];
const INTEGER_FIELDS: &[&str] = &[
    "max_completion_tokens",
    "max_tokens",
    "seed",
    "thinking_budget",
    "top_k",
];
const FLOAT_FIELDS: &[&str] = &[
    "temperature",
    "top_p",
    "min_p",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
];
const MEDIA: &[&str] = &[
    "image",
    "images",
    "image_url",
    "input_image",
    "audio",
    "input_audio",
    "video",
    "video_url",
];
const PY_SPACE: &[u8] = b" \t\n\r\x0b\x0c\x1c\x1d\x1e\x1f";

/// The strict-input-limits switch (`TENSORFOLD_HTTP_STRICT_INPUT_LIMITS=1`), loaded into the JSON parser's flag
/// from the engine config at startup.
pub fn strict_enabled() -> bool {
    tf_json::strict_input_limits()
}

/// `body.get(key)` when present and not null (Python's `body.get(key) is not None`).
fn field<'a>(v: &'a Value, key: &[u8]) -> Option<&'a Value> {
    match v.get(key) {
        Some(Value::Null) | None => None,
        Some(found) => Some(found),
    }
}

fn has(v: &Value, key: &[u8]) -> bool {
    matches!(v, Value::Object(o) if o.get(key).is_some())
}

fn truthy_field(v: &Value, key: &[u8]) -> bool {
    v.get(key).is_some_and(Value::truthy)
}

fn int64(v: &Value) -> Option<i64> {
    match v {
        Value::Int(text) => std::str::from_utf8(text).ok()?.parse::<i64>().ok(),
        Value::NumberString(text) => {
            let s = std::str::from_utf8(text).ok()?;
            if s.bytes().any(|b| matches!(b, b'.' | b'e' | b'E')) {
                return None;
            }
            s.parse::<i64>().ok()
        }
        _ => None,
    }
}

fn value_float(v: &Value) -> Option<f64> {
    match v {
        Value::Int(text) | Value::NumberString(text) => {
            std::str::from_utf8(text).ok()?.parse::<f64>().ok()
        }
        Value::Float(f) => Some(*f),
        _ => None,
    }
}

/// Admit a parsed repetition factor under the engine's declared capability.
pub fn repetition_factor(factor: f64, supported: bool, backend: &str) -> Result<f32, Cx> {
    let effective = factor as f32;
    if !supported && effective != 1.0 {
        return Err(Cx::new(
            Kind::Request,
            format!("repetition_penalty is not supported by backend '{backend}'"),
        ));
    }
    Ok(effective)
}

/// Python's type name for `'<type>' object has no attribute 'get'`.
pub fn type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Int(_) | Value::NumberString(_) => "int",
        Value::Float(_) => "float",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// Python's `bool(fields.get(key))` on the sampling fields.
pub fn flag(f: &Value, key: &str) -> Option<bool> {
    let v = f.get(key.as_bytes())?;
    if v.is_null() {
        return None;
    }
    Some(v.truthy())
}

/// `fields.get` on a body that is not an object fails as Python's AttributeError does.
pub fn require_object(v: &Value) -> Result<(), Cx> {
    if !matches!(v, Value::Object(_)) {
        return Err(Cx::new(
            Kind::Other,
            format!("'{}' object has no attribute 'get'", type_name(v)),
        ));
    }
    Ok(())
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stops {
    pub ignore_eos: bool,
    pub strings: Vec<Vec<u8>>,
}

/// `stop_options`: ignore_eos must be a bool when present; stop a string, a list of them, or null.
pub fn stop_options(fields: &Value, strict: bool) -> Result<Stops, Cx> {
    let mut out = Stops {
        ignore_eos: false,
        strings: Vec::new(),
    };
    if let Some(ignore) = fields.get(b"ignore_eos") {
        match ignore {
            Value::Bool(value) => out.ignore_eos = *value,
            _ => return Err(Cx::refuse("ignore_eos must be a boolean")),
        }
    }
    let Some(stops) = field(fields, b"stop") else {
        return Ok(out);
    };
    match stops {
        Value::String(text) => {
            if strict && text.len() > 256 {
                return Err(Cx::refuse(
                    "strict stop strings are limited to 256 bytes",
                ));
            }
            if text.is_empty() {
                return Err(Cx::refuse(
                    "stop must be a nonempty string, a list of nonempty strings, or null",
                ));
            }
            out.strings.push(text.clone());
        }
        Value::Array(list) => {
            if strict && list.len() > 16 {
                return Err(Cx::refuse("strict requests are limited to 16 stop strings"));
            }
            for item in list {
                let Value::String(text) = item else {
                    return Err(Cx::refuse(
                        "stop must be a nonempty string, a list of nonempty strings, or null",
                    ));
                };
                if text.is_empty() {
                    return Err(Cx::refuse(
                        "stop must be a nonempty string, a list of nonempty strings, or null",
                    ));
                }
                if strict && text.len() > 256 {
                    return Err(Cx::refuse(
                        "strict stop strings are limited to 256 bytes",
                    ));
                }
                out.strings.push(text.clone());
            }
        }
        _ => {
            return Err(Cx::refuse(
                "stop must be a nonempty string, a list of nonempty strings, or null",
            ))
        }
    }
    Ok(out)
}

/// `parse_numbers`: the body with its numeric fields as numbers, or Python's refusal.
pub fn parse_numbers(fields: &Value, strict: bool) -> Result<Value, Cx> {
    require_object(fields)?;
    stop_options(fields, strict)?;
    if let Some(bias) = field(fields, b"logit_bias") {
        let empty_object = matches!(bias, Value::Object(o) if o.is_empty());
        if !empty_object {
            return Err(Cx::refuse(
                "logit_bias is not supported by this server",
            ));
        }
    }
    let mut parsed = match fields {
        Value::Object(o) => o.clone(),
        _ => unreachable!(),
    };
    for name in INTEGER_FIELDS.iter().chain(FLOAT_FIELDS.iter()) {
        let Some(value) = field(fields, name.as_bytes()) else {
            continue;
        };
        let integer = INTEGER_FIELDS.contains(name);
        if strict
            && name.starts_with("max_")
            && name.ends_with("tokens")
            && matches!(value, Value::String(text) if text.len() > 64)
        {
            return Err(Cx::refuse("strict output token limits are 1 to 32768"));
        }
        let number = if integer {
            to_int(value)
        } else {
            to_float(value)
        };
        let Some(n) = number else {
            return Err(Cx::new(
                Kind::Request,
                format!(
                    "{name} must be {} or null",
                    if integer {
                        "an integer"
                    } else {
                        "a finite number"
                    }
                ),
            ));
        };
        if strict && name.starts_with("max_") && name.ends_with("tokens") {
            let count = int64(&n).ok_or_else(|| {
                Cx::refuse("strict output token limits are 1 to 32768")
            })?;
            if !(1..=32768).contains(&count) {
                return Err(Cx::refuse("strict output token limits are 1 to 32768"));
            }
        }
        if *name == "thinking_budget" {
            let count = int64(&n).ok_or_else(|| {
                Cx::refuse("thinking_budget must be an integer from 0 to 4294967295, or null")
            })?;
            if count < 0 || count > u32::MAX as i64 {
                return Err(Cx::refuse(
                    "thinking_budget must be an integer from 0 to 4294967295, or null",
                ));
            }
        }
        let float = value_float(&n).unwrap_or(f64::NAN);
        if *name == "min_p" && !(0.0..=1.0).contains(&float) {
            return Err(Cx::refuse("min_p must be between 0 and 1, or null"));
        }
        if *name == "repetition_penalty" {
            let f = float as f32;
            if !(f > 0.0) || !f.is_finite() {
                return Err(Cx::refuse(
                    "repetition_penalty must be a finite positive float32, or null",
                ));
            }
        } else if name.ends_with("_penalty") && !(-2.0..=2.0).contains(&float) {
            return Err(Cx::new(
                Kind::Request,
                format!("{name} must be between -2 and 2, or null"),
            ));
        }
        let stored = if *name == "top_k" {
            match &n {
                Value::Int(text) if text.first() == Some(&b'-') => {
                    Value::Int(b"0".to_vec())
                }
                _ => n,
            }
        } else {
            n
        };
        parsed.insert(name.as_bytes().to_vec(), stored);
    }
    Ok(Value::Object(parsed))
}

fn to_int(v: &Value) -> Option<Value> {
    match v {
        Value::Int(_) => Some(v.clone()),
        Value::NumberString(text) => {
            let s = std::str::from_utf8(text).ok()?;
            if s.bytes().any(|b| matches!(b, b'.' | b'e' | b'E')) {
                let f: f64 = s.parse().ok()?;
                if !f.is_finite() || f != f.trunc() || f.abs() >= 1e38 {
                    return None;
                }
                Some(Value::Int(format!("{}", f as i128).into_bytes()))
            } else {
                py_int_text(text).map(Value::Int)
            }
        }
        Value::Float(f) => {
            if !f.is_finite() || *f != f.trunc() || f.abs() >= 1e38 {
                return None;
            }
            Some(Value::Int(format!("{}", *f as i128).into_bytes()))
        }
        Value::String(s) => py_int_text(s).map(Value::Int),
        _ => None,
    }
}

fn to_float(v: &Value) -> Option<Value> {
    let f = match v {
        Value::Int(text) | Value::NumberString(text) => {
            std::str::from_utf8(text).ok()?.parse::<f64>().ok()?
        }
        Value::Float(f) => *f,
        Value::String(s) => py_float(s)?,
        _ => return None,
    };
    if f.is_finite() {
        Some(Value::Float(f))
    } else {
        None
    }
}

fn trim_bytes(mut s: &[u8]) -> &[u8] {
    while let Some((&first, rest)) = s.split_first() {
        if PY_SPACE.contains(&first) {
            s = rest;
        } else {
            break;
        }
    }
    while let Some((&last, rest)) = s.split_last() {
        if PY_SPACE.contains(&last) {
            s = rest;
        } else {
            break;
        }
    }
    s
}

/// Digits with single underscores between them, as Python's int() and float() accept.
fn digits_into(s: &[u8], out: &mut Vec<u8>) -> bool {
    if s.is_empty() || !s[0].is_ascii_digit() || !s[s.len() - 1].is_ascii_digit() {
        return false;
    }
    let mut prev_underscore = false;
    for &ch in s {
        if ch == b'_' {
            if prev_underscore {
                return false;
            }
            prev_underscore = true;
            continue;
        }
        if !ch.is_ascii_digit() {
            return false;
        }
        prev_underscore = false;
        out.push(ch);
    }
    true
}

/// `int(text)` as canonical decimal text, or null.
pub fn py_int_text(text: &[u8]) -> Option<Vec<u8>> {
    let mut s = trim_bytes(text);
    let mut negative = false;
    if let Some(&first) = s.first() {
        if first == b'-' || first == b'+' {
            negative = first == b'-';
            s = &s[1..];
        }
    }
    let mut digits = Vec::new();
    if !digits_into(s, &mut digits) {
        return None;
    }
    let trimmed = digits
        .iter()
        .position(|&ch| ch != b'0')
        .map(|at| &digits[at..])
        .unwrap_or(b"");
    if trimmed.is_empty() {
        return Some(b"0".to_vec());
    }
    let mut out = Vec::with_capacity(trimmed.len() + 1);
    if negative {
        out.push(b'-');
    }
    out.extend_from_slice(trimmed);
    Some(out)
}

/// `float(text)`, or null.
pub fn py_float(text: &[u8]) -> Option<f64> {
    let mut s = trim_bytes(text);
    let mut sign = 1.0f64;
    if let Some(&first) = s.first() {
        if first == b'-' || first == b'+' {
            if first == b'-' {
                sign = -1.0;
            }
            s = &s[1..];
        }
    }
    if s.eq_ignore_ascii_case(b"inf") || s.eq_ignore_ascii_case(b"infinity") {
        return Some(sign * f64::INFINITY);
    }
    if s.eq_ignore_ascii_case(b"nan") {
        return Some(f64::NAN);
    }
    if s.len() > 100 {
        return None;
    }
    let e_at = s
        .iter()
        .position(|&ch| ch == b'e' || ch == b'E')
        .unwrap_or(s.len());
    let mantissa = &s[..e_at];
    let dot = mantissa.iter().position(|&ch| ch == b'.');
    let (whole, frac) = match dot {
        Some(at) => (&mantissa[..at], &mantissa[at + 1..]),
        None => (mantissa, &b""[..]),
    };
    if whole.is_empty() && frac.is_empty() {
        return None;
    }
    let mut out = Vec::with_capacity(s.len() + 2);
    if !whole.is_empty() && !digits_into(whole, &mut out) {
        return None;
    }
    if out.is_empty() {
        out.push(b'0');
    }
    out.push(b'.');
    if !frac.is_empty() && !digits_into(frac, &mut out) {
        return None;
    }
    out.push(b'0');
    if e_at < s.len() {
        let mut e = &s[e_at + 1..];
        out.push(b'e');
        if let Some(&first) = e.first() {
            if first == b'-' || first == b'+' {
                out.push(first);
                e = &e[1..];
            }
        }
        if !digits_into(e, &mut out) {
            return None;
        }
    }
    let text = std::str::from_utf8(&out).ok()?;
    let value = text.parse::<f64>().ok()?;
    Some(sign * value)
}

fn thinking_switch(v: Option<&Value>) -> Option<bool> {
    let value = v?;
    match value {
        Value::Bool(b) => Some(*b),
        Value::Object(_) => match value.get(b"type") {
            Some(Value::String(t)) if t.as_slice() == b"enabled" => Some(true),
            Some(Value::String(t)) if t.as_slice() == b"disabled" => Some(false),
            _ => None,
        },
        _ => None,
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Thinking {
    pub effort: Option<String>,
    pub raw_effort: Option<String>,
    pub enable: Option<bool>,
    pub clear: Option<bool>,
}

/// `thinking_fields`: a request's effort and thinking switch where it sets them.
pub fn thinking_fields(body: &Value, levels: &[&str]) -> Result<Thinking, Cx> {
    let mut out = Thinking::default();
    let raw = body.get(b"chat_template_kwargs");
    let kwargs = raw.filter(|value| value.truthy());
    let kw_object = kwargs.is_none() || matches!(kwargs, Some(Value::Object(_)));
    let mut enable: Option<Value> = kwargs.and_then(|k| k.get(b"enable_thinking")).cloned();
    let has_enable = kwargs.is_some_and(|k| has(k, b"enable_thinking"));
    if kw_object && !has_enable {
        if let Some(sw) = thinking_switch(kwargs.and_then(|k| k.get(b"thinking"))) {
            enable = Some(Value::Bool(sw));
        }
    }
    // DeepSeek's own API (and GLM's and Kimi's) switches thinking with a top-level `thinking`; kwargs win.
    let top = if enable.is_none() {
        thinking_switch(body.get(b"thinking"))
    } else {
        None
    };
    let mut effort = field(body, b"reasoning_effort");
    if effort.is_none() && kw_object {
        if let Some(k) = kwargs {
            effort = field(k, b"reasoning_effort");
        }
    }
    if let Some(e) = effort {
        let Value::String(text) = e else {
            return Err(Cx::refuse(
                "reasoning_effort must be none, minimal, low, medium, high, xhigh or max",
            ));
        };
        let Ok(text) = std::str::from_utf8(text) else {
            return Err(Cx::refuse(
                "reasoning_effort must be none, minimal, low, medium, high, xhigh or max",
            ));
        };
        if !is_effort(text) {
            return Err(Cx::refuse(
                "reasoning_effort must be none, minimal, low, medium, high, xhigh or max",
            ));
        }
        out.raw_effort = Some(text.to_string());
        out.effort = Some(coerce_effort(text, levels));
        out.enable = Some(text != "none");
    }
    if kw_object {
        if let Some(on) = &enable {
            out.enable = Some(on.truthy());
            if out.enable == Some(true) && out.effort.as_deref() == Some("none") {
                out.effort = None;
            }
            if out.enable == Some(true) && out.raw_effort.as_deref() == Some("none") {
                out.raw_effort = None;
            }
        }
    }
    if let Some(on) = top {
        out.enable = Some(on);
        if on && out.effort.as_deref() == Some("none") {
            out.effort = None;
        }
        if on && out.raw_effort.as_deref() == Some("none") {
            out.raw_effort = None;
        }
    }
    if kw_object {
        if let Some(k) = kwargs {
            if let Some(clear) = k.get(b"clear_thinking") {
                if !clear.is_null() {
                    let Value::Bool(value) = clear else {
                        return Err(Cx::refuse(
                            "chat_template_kwargs.clear_thinking must be true or false",
                        ));
                    };
                    out.clear = Some(*value);
                }
            }
        }
    }
    Ok(out)
}

fn is_effort(s: &str) -> bool {
    EFFORTS.contains(&s)
}

fn order(name: &str) -> Option<usize> {
    EFFORT_ORDER.iter().position(|&e| e == name)
}

/// The effort a request itself names, on the template's levels; null for none or `none` (never --reasoning-effort).
pub fn named_effort(request: Option<&str>, levels: &[&str]) -> Option<String> {
    let effort = request?;
    if effort == "none" {
        return None;
    }
    Some(coerce_effort(effort, levels))
}

/// The nearest level the template names, ties going higher; xhigh and none stay.
pub fn coerce_effort(effort: &str, levels: &[&str]) -> String {
    if levels.is_empty() {
        if effort == "high" || effort == "max" {
            return "xhigh".to_string();
        }
        if effort == "minimal" {
            return "low".to_string();
        }
        return effort.to_string();
    }
    if levels.contains(&effort) {
        return effort.to_string();
    }
    if effort == "xhigh" || effort == "none" {
        return effort.to_string();
    }
    let Some(want) = order(effort) else {
        return effort.to_string();
    };
    let mut best = effort;
    let mut best_key = (usize::MAX, usize::MAX);
    for &level in levels {
        let Some(at) = order(level) else {
            continue;
        };
        let key = (at.abs_diff(want), at);
        if key < best_key {
            best = level;
            best_key = key;
        }
    }
    best.to_string()
}

/// The efforts a chat template names in quotes (`effort_levels`).
pub fn effort_levels(template: &[u8]) -> Vec<&'static str> {
    let mut found = Vec::new();
    for &name in EFFORT_ORDER {
        let bytes = name.as_bytes();
        let mut at = 0usize;
        while at + bytes.len() <= template.len() {
            let Some(rel) = template[at..]
                .windows(bytes.len())
                .position(|window| window == bytes)
            else {
                break;
            };
            let i = at + rel;
            at = i + 1;
            if i == 0 || i + bytes.len() >= template.len() {
                continue;
            }
            let open = template[i - 1];
            let close = template[i + bytes.len()];
            if (open == b'\'' || open == b'"') && (close == b'\'' || close == b'"') {
                found.push(name);
                break;
            }
        }
    }
    found
}

/// Choices a request may ask for: each is its own engine request on the one prompt.
pub const MOST_CHOICES: u32 = 16;

/// `n`: how many choices, 1 through `MOST_CHOICES` (absent or null: 1).
pub fn choice_count(body: &Value) -> Result<u32, Cx> {
    let Some(n) = field(body, b"n") else {
        return Ok(1);
    };
    let value = if matches!(n, Value::Int(_)) {
        int64(n)
    } else {
        None
    };
    let Some(value) = value else {
        return Err(Cx::refuse("n must be an integer between 1 and 16"));
    };
    if !(1..=MOST_CHOICES as i64).contains(&value) {
        return Err(Cx::refuse("n must be an integer between 1 and 16"));
    }
    Ok(value as u32)
}

/// `n` on a route that serves one reply (Responses, /v1/imprint): 1, absent or null, as before choices.
pub fn single_choice(body: &Value) -> Result<(), Cx> {
    if let Some(n) = field(body, b"n") {
        let is_one = matches!(n, Value::Int(text) if text.as_slice() == b"1");
        if !is_one {
            return Err(Cx::refuse(
                "n must be 1; multiple choices are not supported",
            ));
        }
    }
    Ok(())
}

/// `probability_options`: the `top_logprobs` count when logprobs are asked and `supported`.
pub fn probability_options(body: &Value, supported: bool) -> Result<Option<u8>, Cx> {
    let enabled = field(body, b"logprobs");
    if let Some(e) = enabled {
        if !matches!(e, Value::Bool(_)) {
            return Err(Cx::refuse("logprobs must be a boolean or null"));
        }
    }
    let mut count = 0u8;
    if let Some(top) = field(body, b"top_logprobs") {
        let n = if matches!(top, Value::Int(_)) {
            int64(top)
        } else {
            None
        };
        let Some(n) = n else {
            return Err(Cx::refuse(
                "top_logprobs must be an integer between 0 and 20, or null",
            ));
        };
        if !(0..=20).contains(&n) {
            return Err(Cx::refuse(
                "top_logprobs must be an integer between 0 and 20, or null",
            ));
        }
        if !matches!(enabled, Some(Value::Bool(true))) {
            return Err(Cx::refuse("top_logprobs requires logprobs: true"));
        }
        count = n as u8;
    }
    if !matches!(enabled, Some(Value::Bool(true))) {
        return Ok(None);
    }
    if !supported {
        return Err(Cx::refuse(
            "logprobs are not supported by this model or backend",
        ));
    }
    Ok(Some(count))
}

/// `/v1/completions`' `logprobs`: how many alternatives (0 through 20), or null when not asked.
pub fn legacy_logprobs(body: &Value, supported: bool) -> Result<Option<u8>, Cx> {
    let Some(asked) = field(body, b"logprobs") else {
        return Ok(None);
    };
    let n = if matches!(asked, Value::Int(_)) {
        int64(asked)
    } else {
        None
    };
    let Some(n) = n else {
        return Err(Cx::refuse(
            "logprobs must be an integer between 0 and 20, or null",
        ));
    };
    if !(0..=20).contains(&n) {
        return Err(Cx::refuse(
            "logprobs must be an integer between 0 and 20, or null",
        ));
    }
    if !supported {
        return Err(Cx::refuse(
            "logprobs are not supported by this model or backend",
        ));
    }
    Ok(Some(n as u8))
}

/// vLLM's `prompt_logprobs`: 0 through 20 alternatives on a whole `/v1/completions` reply, or null when not asked.
pub fn prompt_logprobs(
    body: &Value,
    completions: bool,
    streamed: bool,
    supported: bool,
) -> Result<Option<u8>, Cx> {
    let Some(asked) = field(body, b"prompt_logprobs") else {
        return Ok(None);
    };
    let n = if matches!(asked, Value::Int(_)) {
        int64(asked)
    } else {
        None
    };
    let Some(n) = n else {
        return Err(Cx::refuse(
            "prompt_logprobs must be an integer between 0 and 20, or null",
        ));
    };
    if !(0..=20).contains(&n) {
        return Err(Cx::refuse(
            "prompt_logprobs must be an integer between 0 and 20, or null",
        ));
    }
    if !completions || streamed {
        return Err(Cx::refuse(
            "prompt_logprobs are supported on /v1/completions without streaming only",
        ));
    }
    if !supported {
        return Err(Cx::refuse(
            "prompt_logprobs are not supported by this model or backend",
        ));
    }
    Ok(Some(n as u8))
}

/// `validate_modalities`: text in, text out.
pub fn validate_modalities(body: &Value) -> Result<(), Cx> {
    for &key in MEDIA {
        if truthy_field(body, key.as_bytes()) {
            return Err(Cx::refuse(
                "this server accepts and produces text only; image, audio and video are unsupported",
            ));
        }
    }
    let Some(modalities) = field(body, b"modalities") else {
        return Ok(());
    };
    let is_text = matches!(
        modalities,
        Value::Array(items)
            if items.len() == 1
                && matches!(&items[0], Value::String(text) if text.as_slice() == b"text")
    );
    if is_text {
        Ok(())
    } else {
        Err(Cx::refuse(
            "this server accepts and produces text only; image, audio and video are unsupported",
        ))
    }
}

pub fn has_media(message: &Value) -> bool {
    MEDIA
        .iter()
        .any(|key| truthy_field(message, key.as_bytes()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn json(text: &str) -> Value {
        tf_json::parse(text.as_bytes()).unwrap()
    }

    #[test]
    fn efforts_and_numbers_match_the_reference() {
        let levels = ["low", "medium", "xhigh"];
        assert_eq!(coerce_effort("high", &levels), "xhigh");
        assert_eq!(coerce_effort("minimal", &levels), "low");
        assert_eq!(coerce_effort("max", &[]), "xhigh");
        assert_eq!(coerce_effort("none", &levels), "none");
        assert_eq!(named_effort(Some("none"), &levels), None);
        assert_eq!(named_effort(Some("high"), &levels).as_deref(), Some("xhigh"));
        assert_eq!(py_float(b" 1_000.5 "), Some(1000.5));
        assert_eq!(py_float(b"1__0"), None);
        assert_eq!(py_float(b"."), None);
        assert_eq!(py_float(b"1e3"), Some(1000.0));
        assert!(py_float(b"nan").unwrap().is_nan());
        assert_eq!(py_int_text(b" -0_12 "), Some(b"-12".to_vec()));
        assert_eq!(py_int_text(b"8.0"), None);
        assert_eq!(py_int_text(b"+000"), Some(b"0".to_vec()));
        assert_eq!(type_name(&json("null")), "NoneType");
        assert_eq!(type_name(&json("true")), "bool");
        assert_eq!(type_name(&json("[]")), "list");
        assert_eq!(type_name(&json("{}")), "dict");
        assert_eq!(flag(&json(r#"{"a": null, "b": 0, "c": 2}"#), "a"), None);
        assert_eq!(flag(&json(r#"{"a": null, "b": 0, "c": 2}"#), "b"), Some(false));
        assert_eq!(flag(&json(r#"{"a": null, "b": 0, "c": 2}"#), "c"), Some(true));
        assert_eq!(
            require_object(&json("[]")).unwrap_err().message,
            "'list' object has no attribute 'get'"
        );
    }

    #[test]
    fn repetition_factor_rejects_invalid_values_and_accepts_positive_f32() {
        for value in ["0", "-1", "true", "\"nan\"", "\"inf\"", "\"bad\"", "1e-100", "1e100"] {
            let body = json(&format!("{{\"repetition_penalty\":{value}}}"));
            assert_eq!(parse_numbers(&body, false).unwrap_err().kind, Kind::Request);
        }
        for value in ["0.5", "1.0", "3.0", "\"1.1\""] {
            let body = json(&format!("{{\"repetition_penalty\":{value}}}"));
            let parsed = parse_numbers(&body, false).unwrap();
            assert!(matches!(parsed.get(b"repetition_penalty"), Some(Value::Float(_))));
        }
        assert_eq!(repetition_factor(1.00000001, false, "test").unwrap(), 1.0);
        assert_eq!(repetition_factor(0.99999999, false, "test").unwrap(), 1.0);
        assert!(repetition_factor(1.0000002, false, "test").is_err());
    }

    #[test]
    fn stop_options_and_numbers_follow_python_rules() {
        let parsed = parse_numbers(
            &json(r#"{"temperature": "1.5", "max_tokens": "10", "top_k": -2, "stop": ["a", "b"]}"#),
            false,
        )
        .unwrap();
        assert!(matches!(parsed.get(b"temperature"), Some(Value::Float(f)) if *f == 1.5));
        assert!(matches!(parsed.get(b"max_tokens"), Some(Value::Int(t)) if t.as_slice() == b"10"));
        assert!(matches!(parsed.get(b"top_k"), Some(Value::Int(t)) if t.as_slice() == b"0"));
        let stop = parsed.get(b"stop").unwrap().as_array().unwrap();
        assert_eq!(stop.len(), 2);
        assert_eq!(stop[0].as_str(), Some(b"a".as_slice()));
        assert_eq!(stop[1].as_str(), Some(b"b".as_slice()));
        assert_eq!(
            stop_options(&json(r#"{"ignore_eos": true, "stop": "x"}"#), false)
                .unwrap(),
            Stops {
                ignore_eos: true,
                strings: vec![b"x".to_vec()]
            }
        );
        assert_eq!(
            stop_options(&json(r#"{"stop": ""}"#), false).unwrap_err().message,
            "stop must be a nonempty string, a list of nonempty strings, or null"
        );
        assert_eq!(
            stop_options(&json(r#"{"ignore_eos": 1}"#), false).unwrap_err().message,
            "ignore_eos must be a boolean"
        );
        assert_eq!(
            parse_numbers(&json(r#"{"logit_bias": {"1": 2}}"#), false)
                .unwrap_err()
                .message,
            "logit_bias is not supported by this server"
        );
        assert!(parse_numbers(&json(r#"{"logit_bias": {}}"#), false).is_ok());
        assert_eq!(
            parse_numbers(&json(r#"{"min_p": 2}"#), false).unwrap_err().message,
            "min_p must be between 0 and 1, or null"
        );
        assert_eq!(
            parse_numbers(&json(r#"{"presence_penalty": 3}"#), false)
                .unwrap_err()
                .message,
            "presence_penalty must be between -2 and 2, or null"
        );
        assert_eq!(
            parse_numbers(&json(r#"{"max_tokens": 40000}"#), true)
                .unwrap_err()
                .message,
            "strict output token limits are 1 to 32768"
        );
        assert!(parse_numbers(&json(r#"{"temperature": null}"#), false).is_ok());
    }

    #[test]
    fn thinking_fields_cover_kwargs_top_level_and_effort_precedence() {
        let levels = ["low", "medium", "high"];
        let parsed = thinking_fields(
            &json(r#"{"reasoning_effort": "high", "chat_template_kwargs": {"enable_thinking": false}}"#),
            &levels,
        )
        .unwrap();
        assert_eq!(parsed.enable, Some(false));
        assert_eq!(parsed.raw_effort.as_deref(), Some("high"));
        assert_eq!(parsed.effort.as_deref(), Some("high"));

        let parsed = thinking_fields(
            &json(r#"{"thinking": {"type": "enabled"}, "chat_template_kwargs": {"reasoning_effort": "none"}}"#),
            &levels,
        )
        .unwrap();
        assert_eq!(parsed.enable, Some(true));
        assert_eq!(parsed.effort, None);
        assert_eq!(parsed.raw_effort, None);

        let parsed = thinking_fields(
            &json(r#"{"thinking": {"type": "disabled"}, "chat_template_kwargs": {"clear_thinking": true}}"#),
            &levels,
        )
        .unwrap();
        assert_eq!(parsed.enable, Some(false));
        assert_eq!(parsed.clear, Some(true));

        assert!(thinking_fields(&json(r#"{"reasoning_effort": "turbo"}"#), &levels).is_err());
        assert!(thinking_fields(
            &json(r#"{"chat_template_kwargs": {"clear_thinking": 1}}"#),
            &levels
        )
        .is_err());
    }

    #[test]
    fn choices_logprobs_modalities_and_effort_levels() {
        assert_eq!(choice_count(&json("{}")).unwrap(), 1);
        assert_eq!(choice_count(&json(r#"{"n": 16}"#)).unwrap(), 16);
        assert!(choice_count(&json(r#"{"n": 0}"#)).is_err());
        assert!(choice_count(&json(r#"{"n": 17}"#)).is_err());
        assert!(choice_count(&json(r#"{"n": "2"}"#)).is_err());
        assert!(single_choice(&json(r#"{"n": 1}"#)).is_ok());
        assert!(single_choice(&json(r#"{"n": 2}"#)).is_err());

        assert_eq!(probability_options(&json("{}"), true).unwrap(), None);
        assert_eq!(
            probability_options(&json(r#"{"logprobs": true, "top_logprobs": 5}"#), true).unwrap(),
            Some(5)
        );
        assert!(probability_options(&json(r#"{"top_logprobs": 5}"#), true).is_err());
        assert!(probability_options(&json(r#"{"logprobs": true}"#), false).is_err());
        assert_eq!(
            legacy_logprobs(&json(r#"{"logprobs": 3}"#), true).unwrap(),
            Some(3)
        );
        assert!(legacy_logprobs(&json(r#"{"logprobs": true}"#), true).is_err());
        assert_eq!(
            prompt_logprobs(&json(r#"{"prompt_logprobs": 2}"#), true, false, true).unwrap(),
            Some(2)
        );
        assert!(prompt_logprobs(&json(r#"{"prompt_logprobs": 2}"#), true, true, true).is_err());

        assert!(validate_modalities(&json(r#"{"modalities": ["text"]}"#)).is_ok());
        assert!(validate_modalities(&json(r#"{"image_url": "x"}"#)).is_err());
        assert!(has_media(&json(r#"{"image": "x"}"#)));
        assert!(!has_media(&json(r#"{"text": "x"}"#)));

        assert_eq!(
            effort_levels(br#"{"effort": "low"} '"'"'medium'"'"' "xhigh" max"#),
            vec!["xhigh", "medium", "low"]
        );
    }

    #[test]
    fn raw_number_strings_are_normalized_like_parsed_numbers() {
        let raw = tf_json::parse_raw_numbers(br#"{"top_k": -2, "temperature": 0.5}"#).unwrap();
        let parsed = parse_numbers(&raw, false).unwrap();
        assert!(matches!(parsed.get(b"top_k"), Some(Value::Int(t)) if t.as_slice() == b"0"));
        assert!(matches!(parsed.get(b"temperature"), Some(Value::Float(f)) if *f == 0.5));
        let raw = tf_json::parse_raw_numbers(br#"{"max_tokens": 1.5}"#).unwrap();
        assert!(parse_numbers(&raw, false).is_err());
    }
}
