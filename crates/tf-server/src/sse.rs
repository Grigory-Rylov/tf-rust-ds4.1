//! Server-sent events exactly as the Python server frames them: head, `data:` frames, typed `event:` frames, `[DONE]`.

use tf_json::{Options, Value};

use crate::Response;

/// 200 with `text/event-stream`; the connection closes after the stream.
pub fn open() -> Response {
    Response::new(200, Vec::new())
        .with_header("Content-Type", "text/event-stream")
        .with_header("Cache-Control", "no-cache")
        .with_header("Connection", "close")
}

/// `data: {json}\n\n` (json.dumps defaults).
pub fn data_line(payload: &Value) -> Vec<u8> {
    let text = tf_json::stringify(payload, Options::default());
    let mut out = Vec::with_capacity(text.len() + 8);
    out.extend_from_slice(b"data: ");
    out.extend_from_slice(&text);
    out.extend_from_slice(b"\n\n");
    out
}

pub fn done_line() -> &'static [u8] {
    b"data: [DONE]\n\n"
}

/// `: keepalive\n\n`: an SSE comment idle clients skip.
pub fn comment_line() -> &'static [u8] {
    b": keepalive\n\n"
}

/// `event: KIND\ndata: {json}\n\n` (Responses and Messages events).
pub fn event_line(kind: &str, payload: &Value) -> Vec<u8> {
    let text = tf_json::stringify(payload, Options::default());
    let mut out = Vec::with_capacity(kind.len() + text.len() + 16);
    out.extend_from_slice(b"event: ");
    out.extend_from_slice(kind.as_bytes());
    out.extend_from_slice(b"\ndata: ");
    out.extend_from_slice(&text);
    out.extend_from_slice(b"\n\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use tf_json::{Object, Value};

    fn sample() -> Value {
        let mut o = Object::new();
        o.insert(b"id".to_vec(), Value::String(b"x".to_vec()));
        o.insert(b"n".to_vec(), Value::Int(b"2".to_vec()));
        Value::Object(o)
    }

    #[test]
    fn open_headers_match_the_sse_response() {
        let response = open();
        assert_eq!(response.status, 200);
        assert_eq!(response.header("Content-Type"), Some("text/event-stream"));
        assert_eq!(response.header("Cache-Control"), Some("no-cache"));
        assert_eq!(response.header("Connection"), Some("close"));
        assert!(response.body.is_empty());
    }

    #[test]
    fn frames_match_the_python_server() {
        assert_eq!(
            String::from_utf8(data_line(&sample())).unwrap(),
            "data: {\"id\": \"x\", \"n\": 2}\n\n"
        );
        assert_eq!(done_line(), b"data: [DONE]\n\n");
        assert_eq!(comment_line(), b": keepalive\n\n");
        assert_eq!(
            String::from_utf8(event_line("response.output_text.delta", &sample())).unwrap(),
            "event: response.output_text.delta\ndata: {\"id\": \"x\", \"n\": 2}\n\n"
        );
    }
}
