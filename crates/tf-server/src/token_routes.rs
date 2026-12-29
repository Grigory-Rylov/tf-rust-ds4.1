//! vLLM's `/tokenize` and `/detokenize` (the ids the chat and completion routes would run).
//! Mirrors `tokens.zig` tokenize/detokenize/post and the token SHA helpers.

use tf_json::{Object, Options, Value};

use crate::errors::{Cx, Kind};
use crate::Response;

/// A tokenizer failure, classified as the Zig tokenizer's error set.
#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenizeError {
    #[error("Template")]
    Template,
    #[error("OutOfMemory")]
    OutOfMemory,
    #[error("Unknown")]
    Unknown,
}

/// The server's text tokenizer: ids for text and text for ids.
pub trait Tokenizer {
    fn encode(&self, text: &[u8], special: bool) -> Result<Vec<u32>, TokenizeError>;
    fn decode(&self, ids: &[u32]) -> Result<Vec<u8>, TokenizeError>;
    fn token_string(&self, id: u32) -> Result<Vec<u8>, TokenizeError>;
    fn vocab_size(&self) -> u32;
}

/// SHA-256 over the decimal token ids joined by commas, as 64 lowercase hex characters.
pub fn token_sha256(tokens: &[u32]) -> String {
    String::from_utf8(crate::tokens::token_sha256(tokens)).expect("hex is ASCII")
}

/// The existing short token fingerprint remains available to clients.
pub fn token_sha(tokens: &[u32]) -> String {
    token_sha256(tokens)[..12].to_string()
}

fn flag(body: &Value, name: &str, default: bool) -> Result<bool, Cx> {
    match body.get(name.as_bytes()) {
        None => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(Cx::refuse(format!("{name} must be a boolean"))),
    }
}

fn tokenize_error(error: TokenizeError) -> Cx {
    match error {
        TokenizeError::Template | TokenizeError::Unknown => {
            Cx::other("the tokenizer cannot encode this prompt")
        }
        TokenizeError::OutOfMemory => Cx::other("the tokenizer ran out of memory"),
    }
}

fn decode_error(error: TokenizeError) -> Cx {
    match error {
        TokenizeError::OutOfMemory => Cx::other("the tokenizer ran out of memory"),
        TokenizeError::Template | TokenizeError::Unknown => {
            Cx::other("the tokenizer cannot decode these tokens")
        }
    }
}

fn int_value(n: i64) -> Value {
    Value::Int(n.to_string().into_bytes())
}

/// Tokenizes a request body: `messages` through the chat-template callback, or `prompt` directly.
pub fn tokenize_body(
    body: &Value,
    tok: &dyn Tokenizer,
    messages_ids: Option<&dyn Fn(&Value, bool) -> Result<Vec<u32>, Cx>>,
    max_model_len: Option<u32>,
) -> Result<Value, Cx> {
    if body.as_object().is_none() {
        return Err(Cx::refuse("the request body must be a JSON object"));
    }
    let strings = flag(body, "return_token_strs", false)?;
    let ids = if let Some(messages) = body.get(b"messages") {
        let generation = flag(body, "add_generation_prompt", true)?;
        let render = messages_ids
            .ok_or_else(|| Cx::other("messages tokenization is not available"))?;
        render(messages, generation)?
    } else {
        let text = body
            .get(b"prompt")
            .and_then(Value::as_str)
            .ok_or_else(|| Cx::refuse("prompt must be a string (or send messages)"))?;
        let special = flag(body, "add_special_tokens", true)?;
        tok.encode(text, special).map_err(tokenize_error)?
    };

    let mut o = Object::new();
    o.insert(b"count".to_vec(), int_value(ids.len() as i64));
    o.insert(
        b"max_model_len".to_vec(),
        match max_model_len {
            Some(limit) if limit > 0 => int_value(limit as i64),
            _ => Value::Null,
        },
    );
    o.insert(
        b"tokens".to_vec(),
        Value::Array(ids.iter().map(|&id| int_value(id as i64)).collect()),
    );
    if strings {
        let strs = ids
            .iter()
            .map(|&id| {
                let bytes = tok.token_string(id).unwrap_or_default();
                Value::String(String::from_utf8_lossy(&bytes).into_owned().into_bytes())
            })
            .collect();
        o.insert(b"token_strs".to_vec(), Value::Array(strs));
    }
    Ok(Value::Object(o))
}

fn tokens_array(value: &Value) -> Option<&[Value]> {
    let array = value.as_array()?;
    if array.len() == 1 {
        if let Some(inner) = array[0].as_array() {
            return Some(inner);
        }
    }
    Some(array)
}

/// Detokenizes a request body's token ids into their prompt text.
pub fn detokenize_body(body: &Value, tok: &dyn Tokenizer) -> Result<Value, Cx> {
    if body.as_object().is_none() {
        return Err(Cx::refuse("the request body must be a JSON object"));
    }
    let value = body.get(b"tokens").unwrap_or(&Value::Null);
    let array = tokens_array(value)
        .ok_or_else(|| Cx::refuse("tokens must be a list of integer token ids (one prompt a request)"))?;
    let vocab = tok.vocab_size();
    let mut ids = Vec::with_capacity(array.len());
    for item in array {
        let Value::Int(text) = item else {
            return Err(Cx::refuse(
                "tokens must be a list of integer token ids (one prompt a request)",
            ));
        };
        let n = std::str::from_utf8(text)
            .ok()
            .and_then(|s| s.parse::<i64>().ok())
            .unwrap_or(-1);
        if n < 0 || n >= vocab as i64 {
            return Err(Cx::refuse(format!(
                "tokens token ids must be in the vocabulary's range 0 to {}",
                vocab as i64 - 1
            )));
        }
        ids.push(n as u32);
    }
    let text = tok.decode(&ids).map_err(decode_error)?;
    let mut o = Object::new();
    o.insert(b"prompt".to_vec(), Value::String(text));
    Ok(Value::Object(o))
}

fn error_response(cx: &Cx) -> Response {
    let mut error = Object::new();
    error.insert(
        b"message".to_vec(),
        Value::String(cx.message.as_bytes().to_vec()),
    );
    error.insert(
        b"type".to_vec(),
        Value::String(b"invalid_request_error".to_vec()),
    );
    let mut wrapped = Object::new();
    wrapped.insert(b"error".to_vec(), Value::Object(error));
    let status = if cx.kind == Kind::Capacity { 503 } else { 400 };
    Response::json(
        status,
        tf_json::stringify(&Value::Object(wrapped), Options::default()),
    )
}

/// The `/tokenize` JSON reply: 200 with the token ids, or the wrapped 400/503 refusal.
pub fn tokenize_response(
    body: &Value,
    tok: &dyn Tokenizer,
    messages_ids: Option<&dyn Fn(&Value, bool) -> Result<Vec<u32>, Cx>>,
    max_model_len: Option<u32>,
) -> Response {
    match tokenize_body(body, tok, messages_ids, max_model_len) {
        Ok(value) => Response::json(
            200,
            tf_json::stringify(&value, Options::default()),
        ),
        Err(cx) => error_response(&cx),
    }
}

/// The `/detokenize` JSON reply: 200 with the prompt, or the wrapped 400/503 refusal.
pub fn detokenize_response(body: &Value, tok: &dyn Tokenizer) -> Response {
    match detokenize_body(body, tok) {
        Ok(value) => Response::json(
            200,
            tf_json::stringify(&value, Options::default()),
        ),
        Err(cx) => error_response(&cx),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockTokenizer {
        vocab: u32,
    }

    impl MockTokenizer {
        fn new() -> Self {
            Self { vocab: 1000 }
        }
    }

    impl Tokenizer for MockTokenizer {
        fn encode(&self, text: &[u8], special: bool) -> Result<Vec<u32>, TokenizeError> {
            if text == b"boom" {
                return Err(TokenizeError::Template);
            }
            let mut ids: Vec<u32> = text.iter().map(|&b| b as u32).collect();
            if special {
                ids.insert(0, 1);
            }
            Ok(ids)
        }

        fn decode(&self, ids: &[u32]) -> Result<Vec<u8>, TokenizeError> {
            Ok(ids.iter().map(|&id| id as u8).collect())
        }

        fn token_string(&self, id: u32) -> Result<Vec<u8>, TokenizeError> {
            if id == 0 {
                return Err(TokenizeError::Unknown);
            }
            Ok(id.to_string().into_bytes())
        }

        fn vocab_size(&self) -> u32 {
            self.vocab
        }
    }

    fn parse(json: &str) -> Value {
        tf_json::parse(json.as_bytes()).unwrap()
    }

    #[test]
    fn token_sha_matches_zig_goldens() {
        let ids = [1u32, 23, 456, 0xffff_ffff];
        assert_eq!(
            token_sha256(&ids),
            "59ce3a8d28d46b5fe396be42f190dd3dd26a64b88007ad56d7cd3609fd42bf8c"
        );
        assert_eq!(token_sha(&ids), &token_sha256(&ids)[..12]);
        assert_eq!(
            token_sha256(&[]),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_ne!(token_sha256(&[1, 23]), token_sha256(&[12, 3]));
    }

    #[test]
    fn tokenizes_prompt_string() {
        let tok = MockTokenizer::new();
        let body = parse(r#"{"prompt":"hi"}"#);
        let out = tokenize_body(&body, &tok, None, Some(4096)).unwrap();
        assert_eq!(
            out.get(b"count").unwrap().as_str(),
            None
        );
        assert_eq!(
            tf_json::stringify(&out, Options::default()),
            br#"{"count": 3, "max_model_len": 4096, "tokens": [1, 104, 105]}"#
        );
    }

    #[test]
    fn tokenizes_prompt_without_special_and_without_limit() {
        let tok = MockTokenizer::new();
        let body = parse(r#"{"prompt":"hi","add_special_tokens":false}"#);
        let out = tokenize_body(&body, &tok, None, None).unwrap();
        assert_eq!(
            tf_json::stringify(&out, Options::default()),
            br#"{"count": 2, "max_model_len": null, "tokens": [104, 105]}"#
        );
    }

    #[test]
    fn tokenizes_messages_through_callback() {
        let tok = MockTokenizer::new();
        let body = parse(r#"{"messages":[{"role":"user","content":"hi"}]}"#);
        let callback = |messages: &Value, generation: bool| -> Result<Vec<u32>, Cx> {
            let has = messages.as_array().map(|a| a.len()).unwrap_or(0);
            let mut ids = vec![has as u32, u32::from(generation)];
            ids.push(7);
            Ok(ids)
        };
        let out = tokenize_body(&body, &tok, Some(&callback), Some(128)).unwrap();
        assert_eq!(
            tf_json::stringify(&out, Options::default()),
            br#"{"count": 3, "max_model_len": 128, "tokens": [1, 1, 7]}"#
        );

        let body = parse(r#"{"messages":[],"add_generation_prompt":false}"#);
        let out = tokenize_body(&body, &tok, Some(&callback), None).unwrap();
        assert_eq!(
            tf_json::stringify(&out, Options::default()),
            br#"{"count": 3, "max_model_len": null, "tokens": [0, 0, 7]}"#
        );
    }

    #[test]
    fn validates_boolean_flags() {
        let tok = MockTokenizer::new();
        for (body, field) in [
            (r#"{"prompt":"hi","return_token_strs":1}"#, "return_token_strs"),
            (r#"{"prompt":"hi","add_special_tokens":"yes"}"#, "add_special_tokens"),
            (r#"{"messages":[],"add_generation_prompt":0}"#, "add_generation_prompt"),
        ] {
            let err = tokenize_body(&parse(body), &tok, None, None).unwrap_err();
            assert_eq!(err.kind, Kind::Request);
            assert_eq!(err.message, format!("{field} must be a boolean"));
        }
    }

    #[test]
    fn returns_token_strings_when_requested() {
        let tok = MockTokenizer::new();
        let body = parse(r#"{"prompt":"hi","return_token_strs":true,"add_special_tokens":false}"#);
        let out = tokenize_body(&body, &tok, None, None).unwrap();
        assert_eq!(
            tf_json::stringify(&out, Options::default()),
            br#"{"count": 2, "max_model_len": null, "tokens": [104, 105], "token_strs": ["104", "105"]}"#
        );
    }

    #[test]
    fn detokenizes_flat_and_single_nested_arrays() {
        let tok = MockTokenizer::new();
        let out = detokenize_body(&parse(r#"{"tokens":[104,105]}"#), &tok).unwrap();
        assert_eq!(
            tf_json::stringify(&out, Options::default()),
            br#"{"prompt": "hi"}"#
        );
        let out = detokenize_body(&parse(r#"{"tokens":[[104,105]]}"#), &tok).unwrap();
        assert_eq!(
            tf_json::stringify(&out, Options::default()),
            br#"{"prompt": "hi"}"#
        );
    }

    #[test]
    fn detokenize_rejects_non_array_non_integer_and_out_of_range_tokens() {
        let tok = MockTokenizer::new();
        let err = detokenize_body(&parse(r#"{"tokens":"hi"}"#), &tok).unwrap_err();
        assert_eq!(
            err.message,
            "tokens must be a list of integer token ids (one prompt a request)"
        );
        let err = detokenize_body(&parse(r#"{"tokens":[1,"2"]}"#), &tok).unwrap_err();
        assert_eq!(
            err.message,
            "tokens must be a list of integer token ids (one prompt a request)"
        );
        let err = detokenize_body(&parse(r#"{"tokens":[1000]}"#), &tok).unwrap_err();
        assert_eq!(
            err.message,
            "tokens token ids must be in the vocabulary's range 0 to 999"
        );
        let err = detokenize_body(&parse(r#"{"tokens":[-1]}"#), &tok).unwrap_err();
        assert_eq!(
            err.message,
            "tokens token ids must be in the vocabulary's range 0 to 999"
        );
    }

    #[test]
    fn responses_report_200_and_wrapped_400_and_503_errors() {
        let tok = MockTokenizer::new();
        let ok = tokenize_response(&parse(r#"{"prompt":"hi"}"#), &tok, None, None);
        assert_eq!(ok.status, 200);

        let bad = tokenize_response(&parse(r#"{"prompt":5}"#), &tok, None, None);
        assert_eq!(bad.status, 400);
        let body = tf_json::parse(&bad.body).unwrap();
        assert_eq!(
            tf_json::stringify(&body, Options::default()),
            br#"{"error": {"message": "prompt must be a string (or send messages)", "type": "invalid_request_error"}}"#
        );

        let capacity = |_m: &Value, _g: bool| -> Result<Vec<u32>, Cx> {
            Err(Cx::wait("overloaded", "busy"))
        };
        let busy = tokenize_response(&parse(r#"{"messages":[]}"#), &tok, Some(&capacity), None);
        assert_eq!(busy.status, 503);
        let body = tf_json::parse(&busy.body).unwrap();
        assert_eq!(
            body.get(b"error").unwrap().get(b"type").unwrap().as_str(),
            Some(&b"invalid_request_error"[..])
        );

        let detok_bad = detokenize_response(&parse(r#"{"tokens":[1000]}"#), &tok);
        assert_eq!(detok_bad.status, 400);
    }
}
