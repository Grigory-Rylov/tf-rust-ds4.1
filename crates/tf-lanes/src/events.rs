//! The decision log in the Python recorder's format: one JSON line an event, keys sorted, floats as their bits.
use std::fmt::{self, Write as _};

#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    Null,
    Bool(bool),
    Int(i64),
    Uint(u64),
    Str(String),
    U32s(Vec<u32>),
    I32s(Vec<i32>),
    I64s(Vec<i64>),
    U64s(Vec<u64>),
    List(Vec<Value>),
    Obj(Vec<Field>),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Field {
    pub k: String,
    pub v: Value,
}

pub fn f(k: &str, v: Value) -> Field {
    Field { k: k.to_string(), v }
}

/// A double as its IEEE bits, the way the recorder writes floats.
pub fn bits(x: f64) -> Value {
    Value::Uint(x.to_bits())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EventError {
    NoSuchField,
}

impl fmt::Display for EventError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EventError::NoSuchField => f.write_str("no such field"),
        }
    }
}

impl std::error::Error for EventError {}

#[derive(Clone, Debug, Default)]
pub struct Log {
    pub events: Vec<Vec<Field>>,
}

impl Log {
    pub fn new() -> Self {
        Self { events: Vec::new() }
    }

    /// Record an event (deep-copied); its index lets the loop fill a token it reads later.
    pub fn add(&mut self, fields: &[Field]) -> usize {
        self.events.push(fields.to_vec());
        self.events.len() - 1
    }

    pub fn set(&mut self, event: usize, k: &str, v: Value) -> Result<(), EventError> {
        for x in &mut self.events[event] {
            if x.k == k {
                x.v = v;
                return Ok(());
            }
        }
        Err(EventError::NoSuchField)
    }

    /// One event as the recorder's JSON line (no newline).
    pub fn line(&self, event: usize) -> String {
        let mut out = String::new();
        write_obj(&mut out, &self.events[event]);
        out
    }
}

fn write_obj(out: &mut String, fields: &[Field]) {
    let mut order: Vec<usize> = (0..fields.len()).collect();
    order.sort_by(|&a, &b| fields[a].k.as_bytes().cmp(fields[b].k.as_bytes()));
    out.push('{');
    for (i, &idx) in order.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        write_str(out, &fields[idx].k);
        out.push(':');
        write_value(out, &fields[idx].v);
    }
    out.push('}');
}

fn write_str(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            c if (c as u32) <= 9 || (11..=31).contains(&(c as u32)) => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn write_ints<T: fmt::Display>(out: &mut String, s: &[T]) {
    out.push('[');
    for (i, x) in s.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{}", x);
    }
    out.push(']');
}

fn write_value(out: &mut String, v: &Value) {
    match v {
        Value::Null => out.push_str("null"),
        Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        Value::Int(x) => {
            let _ = write!(out, "{}", x);
        }
        Value::Uint(x) => {
            let _ = write!(out, "{}", x);
        }
        Value::Str(s) => write_str(out, s),
        Value::U32s(s) => write_ints(out, s),
        Value::I32s(s) => write_ints(out, s),
        Value::I64s(s) => write_ints(out, s),
        Value::U64s(s) => write_ints(out, s),
        Value::List(s) => {
            out.push('[');
            for (i, x) in s.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                write_value(out, x);
            }
            out.push(']');
        }
        Value::Obj(s) => write_obj(out, s),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lines_sort_keys_like_json_dumps_sort_keys_true() {
        let mut log = Log::new();
        let i = log.add(&[
            f("stream", Value::Str("g".into())),
            f("ev", Value::Str("plan".into())),
            f("n", Value::Int(2)),
            f("tree", Value::Bool(false)),
            f("got", Value::U32s(vec![1, 2])),
            f("cut", Value::Null),
        ]);
        let text = log.line(i);
        assert_eq!(
            text,
            "{\"cut\":null,\"ev\":\"plan\",\"got\":[1,2],\"n\":2,\"stream\":\"g\",\"tree\":false}"
        );
    }
}
