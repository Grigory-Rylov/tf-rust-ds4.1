//! OpenAI request-body sampling-field copying and prediction parsing from `openai.zig`.

use tf_json::{Object, Value};

/// The body's sampling and grammar fields: the first fields the chat route renders and samples with.
pub const COPIED_FIELDS: [&str; 25] = [
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "presence_penalty",
    "frequency_penalty",
    "repetition_penalty",
    "seed",
    "priority",
    "model",
    "draft",
    "kv_transfer_params",
    "thinking_budget",
    "ignore_eos",
    "return_token_ids",
    "return_progress",
    "stop",
    "grammar_budget",
    "deadline_s",
    "response_format",
    "guided_json",
    "guided_regex",
    "guided_choice",
    "guided_grammar",
    "structured_outputs",
];

pub fn copied_fields(body: &Value) -> Object {
    let mut sampling = Object::new();
    for k in COPIED_FIELDS {
        if let Some(v) = body.get(k.as_bytes()) {
            sampling.insert(k.as_bytes().to_vec(), v.clone());
        }
    }
    sampling
}

/// Parse OpenAI `prediction`: `{"type": "content", "content": "..." | [{"type": "text", "text": "..."}]}`.
/// Malformed or oversized (>4 MiB) predictions are silently ignored.
pub fn parse_prediction(raw: Option<&Value>) -> Vec<Vec<u8>> {
    let Some(obj) = raw else {
        return Vec::new();
    };
    let Value::Object(obj) = obj else {
        return Vec::new();
    };
    let Some(Value::String(kind)) = obj.get(b"type") else {
        return Vec::new();
    };
    if kind != b"content" {
        return Vec::new();
    }
    let Some(content) = obj.get(b"content") else {
        return Vec::new();
    };
    const MAX_BYTES: usize = 4 * 1024 * 1024;
    match content {
        Value::String(s) => {
            if s.is_empty() || s.len() > MAX_BYTES {
                Vec::new()
            } else {
                vec![s.clone()]
            }
        }
        Value::Array(arr) => {
            let mut parts = Vec::new();
            let mut total = 0usize;
            for item in arr {
                let Value::Object(item) = item else { continue };
                let Some(Value::String(itype)) = item.get(b"type") else {
                    continue;
                };
                if itype != b"text" {
                    continue;
                }
                let Some(Value::String(txt)) = item.get(b"text") else {
                    continue;
                };
                if txt.is_empty() {
                    continue;
                }
                if total + txt.len() > MAX_BYTES {
                    break;
                }
                total += txt.len();
                parts.push(txt.clone());
            }
            parts
        }
        _ => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::grammar_pure;

    fn json(text: &[u8]) -> Value {
        tf_json::parse(text).unwrap()
    }

    #[test]
    fn copied_fields_keep_known_keys_and_order() {
        let body = json(
            br#"{"model":"m","temperature":0.5,"unknown":1,"stop":null,"response_format":{"type":"text"}}"#,
        );
        let out = copied_fields(&body);
        let keys: Vec<Vec<u8>> = out.iter().map(|(k, _)| k.to_vec()).collect();
        assert_eq!(
            keys,
            vec![
                b"temperature".to_vec(),
                b"model".to_vec(),
                b"stop".to_vec(),
                b"response_format".to_vec()
            ]
        );
        assert!(out.get(b"stop").unwrap().is_null());
        assert!(out.get(b"unknown").is_none());
    }

    #[test]
    fn prediction_accepts_strings_and_text_parts_and_ignores_malformed() {
        assert_eq!(
            parse_prediction(Some(&json(
                br#"{"type":"content","content":"hello"}"#
            ))),
            vec![b"hello".to_vec()]
        );
        assert_eq!(
            parse_prediction(Some(&json(
                br#"{"type":"content","content":[{"type":"text","text":"a"},{"type":"image_url"},{"type":"text","text":""},{"type":"text","text":"b"}]}"#
            ))),
            vec![b"a".to_vec(), b"b".to_vec()]
        );
        for bad in [
            &br#"{"type":"other","content":"x"}"#[..],
            br#"{"type":"content","content":""}"#,
            br#"{"type":"content","content":5}"#,
            br#"[]"#,
            br#"{"content":"x"}"#,
        ] {
            assert!(parse_prediction(Some(&json(bad))).is_empty());
        }
        assert!(parse_prediction(None).is_empty());
        // Oversized array stops before the part that would exceed 4 MiB.
        let big = vec![b'a'; 4 * 1024 * 1024];
        let mut obj = Object::new();
        obj.insert(b"type".to_vec(), Value::String(b"content".to_vec()));
        let mut first = Object::new();
        first.insert(b"type".to_vec(), Value::String(b"text".to_vec()));
        first.insert(b"text".to_vec(), Value::String(big.clone()));
        let mut second = Object::new();
        second.insert(b"type".to_vec(), Value::String(b"text".to_vec()));
        second.insert(b"text".to_vec(), Value::String(b"b".to_vec()));
        obj.insert(
            b"content".to_vec(),
            Value::Array(vec![Value::Object(first), Value::Object(second)]),
        );
        assert_eq!(parse_prediction(Some(&Value::Object(obj))), vec![big]);
        assert_eq!(grammar_pure::FIELDS.len(), 6);
    }
}
