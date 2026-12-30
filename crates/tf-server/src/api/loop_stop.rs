//! `--loop-guard-stop`: the finish reason and the error a reply carries when the loop guard ended it in its reasoning.

use tf_json::{Object, Value};

/// OpenAI's finish reason for a reply the server ended before its answer, which OpenAI-compatible clients all parse.
pub const FINISH_REASON: &str = "content_filter";

/// The error's `code`, which a client keys on.
pub const CODE: &str = "reasoning_loop";

/// OpenAI's error object for a stopped reply: beside a whole reply's choices, or as a stream's last event.
pub fn error_body(period: u32) -> Value {
    let message = format!(
        "the loop guard ended the reply in its reasoning, which repeated a {period}-token cycle: no answer or tool calls follow (--loop-guard-stop)"
    );
    let mut o = Object::new();
    o.insert(b"message".to_vec(), Value::String(message.into_bytes()));
    o.insert(b"type".to_vec(), Value::String(b"server_error".to_vec()));
    o.insert(b"param".to_vec(), Value::Null);
    o.insert(b"code".to_vec(), Value::String(CODE.as_bytes().to_vec()));
    Value::Object(o)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_body_carries_the_period_and_code() {
        let body = error_body(7);
        let obj = body.as_object().unwrap();
        assert_eq!(
            obj.get(b"message").unwrap().as_str().unwrap(),
            b"the loop guard ended the reply in its reasoning, which repeated a 7-token cycle: no answer or tool calls follow (--loop-guard-stop)"
        );
        assert_eq!(obj.get(b"type").unwrap().as_str().unwrap(), b"server_error");
        assert!(obj.get(b"param").unwrap().is_null());
        assert_eq!(obj.get(b"code").unwrap().as_str().unwrap(), b"reasoning_loop");
        assert_eq!(FINISH_REASON, "content_filter");
    }
}
