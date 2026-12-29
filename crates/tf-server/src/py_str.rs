//! Python `str(v)` for request values, as `tool_specs.pyStr` formats them.

use tf_json::{Options, Value};

pub fn py_str(v: &Value) -> Vec<u8> {
    match v {
        Value::String(s) => s.clone(),
        Value::Int(t) | Value::NumberString(t) => t.clone(),
        Value::Bool(b) => {
            if *b {
                b"True".to_vec()
            } else {
                b"False".to_vec()
            }
        }
        Value::Null => b"None".to_vec(),
        Value::Float(f) => tf_json::float_repr(*f),
        Value::Array(_) | Value::Object(_) => tf_json::stringify(v, Options::default()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn json(text: &[u8]) -> Value {
        tf_json::parse(text).unwrap()
    }

    #[test]
    fn py_str_matches_python_string_forms() {
        assert_eq!(py_str(&json(br#""hi""#)), b"hi");
        assert_eq!(py_str(&json(b"42")), b"42");
        assert_eq!(py_str(&json(b"true")), b"True");
        assert_eq!(py_str(&json(b"false")), b"False");
        assert_eq!(py_str(&json(b"null")), b"None");
        assert_eq!(py_str(&json(b"2.5")), b"2.5");
        assert_eq!(py_str(&json(br#"[1,"a"]"#)), b"[1, \"a\"]");
        assert_eq!(py_str(&json(br#"{"k":null}"#)), b"{\"k\": null}");
    }
}
