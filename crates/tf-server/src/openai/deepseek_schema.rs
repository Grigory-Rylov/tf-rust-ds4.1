//! The native DeepSeek renderer's response-format envelope, independent of tokenizer loading.

use tf_json::{Object, Value};

/// `schema_for_prompt`: what `## Response Format` shows for a `response_format`, or None.
pub fn schema_for(rf: &Value) -> Option<Value> {
    let rf_obj = rf.as_object()?;
    let kind = rf_obj.get(b"type")?;
    let kind = kind.as_str()?;
    if kind == b"json_object" {
        let mut o = Object::new();
        o.insert(b"type".to_vec(), Value::String(b"object".to_vec()));
        return Some(Value::Object(o));
    }
    if kind != b"json_schema" {
        return None;
    }
    let js = rf_obj.get(b"json_schema")?;
    let js_obj = js.as_object()?;
    let schema = js_obj.get(b"schema").or_else(|| js_obj.get(b"json_schema"))?;
    if let Some(text) = schema.as_str() {
        return tf_json::parse_text(text).ok();
    }
    Some(schema.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_object_and_json_schema_envelopes() {
        let rf = tf_json::parse(br#"{"type":"json_object"}"#).unwrap();
        let schema = schema_for(&rf).unwrap();
        let o = schema.as_object().unwrap();
        assert_eq!(o.len(), 1);
        assert_eq!(o.get(b"type").unwrap().as_str().unwrap(), b"object");

        let rf = tf_json::parse(br#"{"type":"json_schema","json_schema":{"schema":{"type":"array"}}}"#).unwrap();
        let schema = schema_for(&rf).unwrap();
        assert_eq!(
            schema.as_object().unwrap().get(b"type").unwrap().as_str().unwrap(),
            b"array"
        );

        let rf = tf_json::parse(br#"{"type":"json_schema","json_schema":{"json_schema":"{\"type\":\"string\"}"}}"#).unwrap();
        let schema = schema_for(&rf).unwrap();
        assert_eq!(
            schema.as_object().unwrap().get(b"type").unwrap().as_str().unwrap(),
            b"string"
        );

        // A non-string schema is returned as-is, like the Zig reference.
        let rf = tf_json::parse(br#"{"type":"json_schema","json_schema":{"schema":5}}"#).unwrap();
        assert!(matches!(schema_for(&rf), Some(Value::Int(t)) if t.as_slice() == b"5"));

        for bad in [
            &br#"{"type":"json_schema","json_schema":{"schema":"not json"}}"#[..],
            b"{\"type\":\"json_schema\",\"json_schema\":{\"schema\":\"\xef\xbb\xbf{\\\"type\\\":\\\"string\\\"}\"}}",
            br#"{"type":"json_schema"}"#,
            br#"{"type":5}"#,
            br#"[]"#,
            br#"{"type":"text"}"#,
        ] {
            let rf = tf_json::parse(bad).unwrap();
            assert!(schema_for(&rf).is_none());
        }
    }
}
