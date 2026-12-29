//! Tool-call parameter values typed by their JSON schema, as the Python server reads them.
//!
//! Mirrors `zig/src/families/deepseek_v41/serve/tool_types.zig`.

use tf_json::{Options as JsonOptions, Value};

use crate::scan::{py_rstrip, py_strip};

// -- values ----------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TypeSet(pub u8);

pub const T_STRING: u8 = 1 << 0;
pub const T_INTEGER: u8 = 1 << 1;
pub const T_NUMBER: u8 = 1 << 2;
pub const T_BOOLEAN: u8 = 1 << 3;
pub const T_ARRAY: u8 = 1 << 4;
pub const T_OBJECT: u8 = 1 << 5;
pub const T_NULL: u8 = 1 << 6;

impl TypeSet {
    pub fn has(self, flag: u8) -> bool {
        self.0 & flag != 0
    }
}

fn type_of_name(name: &[u8]) -> TypeSet {
    let mut t = TypeSet::default();
    match name {
        b"string" => t.0 |= T_STRING,
        b"integer" => t.0 |= T_INTEGER,
        b"number" => t.0 |= T_NUMBER,
        b"boolean" => t.0 |= T_BOOLEAN,
        b"array" => t.0 |= T_ARRAY,
        b"object" => t.0 |= T_OBJECT,
        b"null" => t.0 |= T_NULL,
        _ => {}
    }
    t
}

fn type_of_value(v: &Value) -> TypeSet {
    let flag = match v {
        Value::Bool(_) => T_BOOLEAN,
        Value::Int(_) => T_INTEGER,
        Value::Float(_) | Value::NumberString(_) => T_NUMBER,
        Value::String(_) => T_STRING,
        Value::Array(_) => T_ARRAY,
        Value::Object(_) => T_OBJECT,
        Value::Null => T_NULL,
    };
    TypeSet(flag)
}

fn merge(x: TypeSet, y: TypeSet) -> TypeSet {
    TypeSet(x.0 | y.0)
}

fn any(x: TypeSet) -> bool {
    x.0 != 0
}

/// The JSON types a parameter schema allows, or None when silent; unknown type names give an empty set.
pub fn schema_types(prop: Option<&Value>) -> Option<TypeSet> {
    let p = prop?;
    let obj = p.as_object()?;
    if let Some(kind) = obj.get(b"type") {
        if let Value::String(s) = kind {
            return Some(type_of_name(s));
        }
        if let Value::Array(arr) = kind {
            if !arr.is_empty() && arr.iter().all(|k| matches!(k, Value::String(_))) {
                let mut t = TypeSet::default();
                for k in arr {
                    if let Value::String(s) = k {
                        t = merge(t, type_of_name(s));
                    }
                }
                return Some(t);
            }
        }
    }
    for key in [b"anyOf".as_slice(), b"oneOf"] {
        if let Some(members) = obj.get(key) {
            if let Value::Array(arr) = members {
                if !arr.is_empty() {
                    let mut t = TypeSet::default();
                    for m in arr {
                        t = merge(t, schema_types(Some(m))?);
                    }
                    return Some(t);
                }
            }
        }
    }
    if let Some(e) = obj.get(b"enum") {
        if let Value::Array(arr) = e {
            if !arr.is_empty() {
                let mut t = TypeSet::default();
                for v in arr {
                    t = merge(t, type_of_value(v));
                }
                return Some(t);
            }
        }
    }
    if let Some(c) = obj.get(b"const") {
        return Some(type_of_value(c));
    }
    None
}

fn fits(v: &Value, t: TypeSet) -> bool {
    let k = type_of_value(v);
    let overlap = TypeSet(k.0 & t.0);
    any(overlap) || (k.has(T_INTEGER) && t.has(T_NUMBER))
}

/// `text` with the arrays and objects it left open closed, or None if it does not only stop short.
pub fn closed_json(text: &[u8]) -> Option<Vec<u8>> {
    let mut closers: Vec<u8> = Vec::new();
    let mut in_string = false;
    let mut escaped = false;
    for &c in text {
        if in_string {
            if escaped {
                escaped = false;
            } else {
                escaped = c == b'\\';
                in_string = c != b'"';
            }
        } else if c == b'"' {
            in_string = true;
        } else if c == b'[' || c == b'{' {
            closers.push(if c == b'[' { b']' } else { b'}' });
        } else if c == b']' || c == b'}' {
            match closers.pop() {
                Some(open) if open == c => {}
                _ => return None,
            }
        }
    }
    if closers.is_empty() || in_string {
        return None;
    }
    closers.reverse();
    let mut out = py_rstrip(text).to_vec();
    out.extend_from_slice(&closers);
    Some(out)
}

fn loads(text: &[u8]) -> Option<Value> {
    tf_json::parse_text(text).ok()
}

/// An integral float as an integer; None past i128 (kept a float).
fn integral(f: f64) -> Option<Value> {
    if !f.is_finite() || f.abs() >= 1.7e38 {
        return None;
    }
    Some(Value::Int((f as i128).to_string().into_bytes()))
}

/// A value read by its parameter schema.
pub fn typed_value(raw: &[u8], prop: Option<&Value>) -> Value {
    let types = match schema_types(prop) {
        Some(t) => t,
        None => return loads(raw).unwrap_or_else(|| Value::String(raw.to_vec())),
    };
    if types.has(T_STRING) {
        if types.has(T_NULL) && py_strip(raw) == b"null" {
            return Value::Null;
        }
        return Value::String(raw.to_vec());
    }
    let text = py_strip(raw);
    let mut candidates: Vec<Value> = Vec::new();
    if let Some(v) = loads(text) {
        candidates.push(v);
    }
    if types.has(T_ARRAY) || types.has(T_OBJECT) {
        if let Some(fixed) = closed_json(text) {
            if let Some(v) = loads(&fixed) {
                candidates.push(v);
            }
        }
    }
    if let Some(Value::String(s)) = candidates.first() {
        let s = s.clone();
        if let Some(v) = loads(py_strip(&s)) {
            candidates.push(v);
        }
    }
    if text == b"True" {
        candidates.push(Value::Bool(true));
    }
    if text == b"False" {
        candidates.push(Value::Bool(false));
    }
    if text == b"None" {
        candidates.push(Value::Null);
    }
    for mut v in candidates {
        if let Value::Float(f) = v {
            if types.has(T_INTEGER)
                && !types.has(T_NUMBER)
                && f.is_finite()
                && f.floor() == f
            {
                if let Some(n) = integral(f) {
                    v = n;
                }
            }
        }
        if fits(&v, types) {
            return v;
        }
    }
    Value::String(raw.to_vec())
}

/// A parameter's value from its text, `string` flag and schema.
pub fn param_value(raw: &[u8], string: bool, prop: Option<&Value>) -> Value {
    let types = schema_types(prop);
    if string {
        if types.is_none() || types.unwrap().has(T_STRING) {
            return Value::String(raw.to_vec());
        }
        return typed_value(raw, prop);
    }
    if let Some(v) = loads(raw) {
        return v;
    }
    if let Some(fixed) = closed_json(py_strip(raw)) {
        if let Some(v) = loads(&fixed) {
            return v;
        }
    }
    if types.is_some() {
        typed_value(raw, prop)
    } else {
        Value::String(raw.to_vec())
    }
}

/// `{` (the first) or `,`, the key, `:`, the compact value.
pub fn fragment(out: &mut Vec<u8>, first: bool, key: &[u8], v: &Value) {
    out.push(if first { b'{' } else { b',' });
    tf_json::write_string(
        out,
        key,
        JsonOptions {
            ascii: false,
            compact: false,
        },
    );
    out.push(b':');
    tf_json::write_value(
        out,
        v,
        JsonOptions {
            ascii: false,
            compact: true,
        },
    );
}
