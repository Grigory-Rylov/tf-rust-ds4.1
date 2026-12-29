//! Content, role and reasoning deltas shared by the reply and wire endpoints.

use tf_json::{Object, Value};

pub fn delta_of(key: &str, text: &str) -> Value {
    let mut o = Object::new();
    o.insert(key.as_bytes().to_vec(), Value::String(text.as_bytes().to_vec()));
    Value::Object(o)
}

pub fn role() -> Value {
    delta_of("role", "assistant")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn role_delta_is_the_assistant_role() {
        let v = role();
        let o = v.as_object().unwrap();
        assert_eq!(o.len(), 1);
        assert_eq!(o.get(b"role").unwrap().as_str().unwrap(), b"assistant");
    }
}
