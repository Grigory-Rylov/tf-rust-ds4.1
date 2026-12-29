//! `echo` on /v1/completions: whether a request asks for no reply tokens.

use tf_json::Value;

fn field<'a>(v: &'a Value, key: &[u8]) -> Option<&'a Value> {
    match v.get(key) {
        Some(Value::Null) | None => None,
        Some(x) => Some(x),
    }
}

fn truthy_field(v: &Value, key: &[u8]) -> bool {
    v.get(key).is_some_and(Value::truthy)
}

/// The body asks for no reply tokens: a `max_tokens` or `max_completion_tokens` of 0, and neither asks for more.
pub fn no_tokens(body: &Value) -> bool {
    if truthy_field(body, b"max_tokens") || truthy_field(body, b"max_completion_tokens") {
        return false;
    }
    field(body, b"max_tokens").is_some() || field(body, b"max_completion_tokens").is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn json(text: &[u8]) -> Value {
        tf_json::parse(text).unwrap()
    }

    #[test]
    fn no_tokens_detects_zero_max_tokens_and_null_or_absent_forms() {
        assert!(no_tokens(&json(br#"{"max_tokens":0}"#)));
        assert!(no_tokens(&json(br#"{"max_completion_tokens":0}"#)));
        assert!(no_tokens(&json(br#"{"max_tokens":0,"max_completion_tokens":null}"#)));
        assert!(!no_tokens(&json(br#"{"max_tokens":1}"#)));
        assert!(!no_tokens(&json(br#"{"max_tokens":0,"max_completion_tokens":5}"#)));
        assert!(!no_tokens(&json(br#"{}"#)));
        assert!(!no_tokens(&json(br#"{"max_tokens":null}"#)));
        assert!(!no_tokens(&json(br#"{"max_completion_tokens":null}"#)));
    }
}
