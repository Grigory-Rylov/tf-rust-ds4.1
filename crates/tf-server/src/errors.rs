//! A request's refusal: Python's RequestError family, or another exception's bare message.
//! Mirrors `errors.zig` and `openai.zig` errorBody/wrapError.

use tf_json::{Object, Options, Value};

use crate::Response;

pub const CONTEXT_LIMIT: &str = "This server's maximum context length is";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// RequestError: 400, `{"message", "type": "invalid_request_error"}`.
    Request,
    /// ContextLengthError: as request, plus `param` and `code: context_length_exceeded`.
    ContextLength,
    /// Missing optional runtime library for an enabled feature: 501.
    Unimplemented,
    /// CapacityError: 503, retry shortly.
    Capacity,
    /// Any other exception (ValueError, KeyError...): 400 with `{"message"}` only.
    Other,
    /// An exception while the reply runs: 500 with `{"message"}`, or a stream's server_error event.
    Server,
}

impl Kind {
    pub fn status(self) -> u16 {
        match self {
            Kind::Unimplemented => 501,
            Kind::Capacity => 503,
            Kind::Server => 500,
            _ => 400,
        }
    }
}

/// A refusal's kind, message and optional wait/handover code.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Cx {
    pub kind: Kind,
    pub message: String,
    /// The bounded wait code a retryable refusal carries; None on a request refusal.
    pub code: Option<String>,
    /// The request field a refusal names (a Responses socket's error event reads it).
    pub param: Option<String>,
    /// A handover refusal's own status (403, 404, 409 or 422), beside its code.
    pub handover_status: Option<u16>,
}

impl Default for Cx {
    fn default() -> Self {
        Self {
            kind: Kind::Request,
            message: String::new(),
            code: None,
            param: None,
            handover_status: None,
        }
    }
}

impl Cx {
    pub fn new(kind: Kind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
            ..Self::default()
        }
    }

    pub fn refuse(message: impl Into<String>) -> Self {
        Self::new(Kind::Request, message)
    }

    /// A capacity refusal that names its wait: the engine had no room, so the request can be sent again.
    pub fn wait(code: impl Into<String>, message: impl Into<String>) -> Self {
        let mut cx = Self::new(Kind::Capacity, message);
        cx.code = Some(code.into());
        cx
    }

    /// A handover refused with its documented status and code.
    pub fn handover(status: u16, code: impl Into<String>, message: impl Into<String>) -> Self {
        let mut cx = Self::new(Kind::Request, message);
        cx.handover_status = Some(status);
        cx.code = Some(code.into());
        cx
    }

    pub fn other(message: impl Into<String>) -> Self {
        Self::new(Kind::Other, message)
    }

    pub fn with_param(mut self, param: impl Into<String>) -> Self {
        self.param = Some(param.into());
        self
    }

    pub fn status(&self) -> u16 {
        if let Some(status) = self.handover_status {
            return status;
        }
        self.kind.status()
    }
}

/// The status a refused run sends: the request's own, or 500 for a server kind.
pub fn fail_status(cx: &Cx) -> u16 {
    if cx.kind != Kind::Other && cx.kind != Kind::Server {
        cx.status()
    } else {
        500
    }
}

/// `error_body`: OpenAI's error object, with param and code where clients key on them.
pub fn error_body(cx: &Cx, param: Option<&str>) -> Value {
    let mut o = Object::new();
    o.insert(
        b"message".to_vec(),
        Value::String(cx.message.as_bytes().to_vec()),
    );
    if cx.kind == Kind::Other || cx.kind == Kind::Server {
        return Value::Object(o);
    }
    o.insert(
        b"type".to_vec(),
        Value::String(b"invalid_request_error".to_vec()),
    );
    if cx.kind == Kind::ContextLength {
        o.insert(
            b"param".to_vec(),
            match param {
                Some(p) => Value::String(p.as_bytes().to_vec()),
                None => Value::Null,
            },
        );
    }
    let code = cx
        .code
        .as_deref()
        .or(if cx.kind == Kind::ContextLength {
            Some("context_length_exceeded")
        } else {
            None
        });
    if let Some(code) = code {
        o.insert(
            b"code".to_vec(),
            Value::String(code.as_bytes().to_vec()),
        );
    }
    Value::Object(o)
}

pub fn wrap_error(body: Value) -> Value {
    let mut o = Object::new();
    o.insert(b"error".to_vec(), body);
    Value::Object(o)
}

/// The JSON error reply for a refusal: `cx.status()` and `{"error": error_body}`.
pub fn error_response(cx: &Cx, param: Option<&str>) -> Response {
    let body = wrap_error(error_body(cx, param));
    Response::json(
        cx.status(),
        tf_json::stringify(&body, Options::default()),
    )
}

/// The JSON reply for a run failure: `fail_status(cx)` with the same error body.
pub fn fail_response(cx: &Cx, param: Option<&str>) -> Response {
    let body = wrap_error(error_body(cx, param));
    Response::json(
        fail_status(cx),
        tf_json::stringify(&body, Options::default()),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn statuses_match_the_refusal_kinds() {
        assert_eq!(Kind::Request.status(), 400);
        assert_eq!(Kind::ContextLength.status(), 400);
        assert_eq!(Kind::Unimplemented.status(), 501);
        assert_eq!(Kind::Other.status(), 400);
        assert_eq!(Kind::Capacity.status(), 503);
        assert_eq!(Kind::Server.status(), 500);
        assert_eq!(Cx::refuse("x").status(), 400);
        assert_eq!(Cx::wait("overloaded", "busy").status(), 503);
        let handover = Cx::handover(409, "handover_conflict", "conflict");
        assert_eq!(handover.status(), 409);
        assert_eq!(fail_status(&handover), 409);
        assert_eq!(fail_status(&Cx::other("boom")), 500);
        assert_eq!(fail_status(&Cx::new(Kind::Server, "failed")), 500);
    }

    #[test]
    fn error_bodies_match_the_openai_shape() {
        let request = Cx::refuse("bad request");
        assert_eq!(
            String::from_utf8(tf_json::stringify(
                &error_body(&request, Some("messages")),
                Options::default()
            ))
            .unwrap(),
            "{\"message\": \"bad request\", \"type\": \"invalid_request_error\"}"
        );

        let context = Cx::new(Kind::ContextLength, "too long");
        assert_eq!(
            String::from_utf8(tf_json::stringify(
                &error_body(&context, Some("messages")),
                Options::default()
            ))
            .unwrap(),
            "{\"message\": \"too long\", \"type\": \"invalid_request_error\", \"param\": \"messages\", \"code\": \"context_length_exceeded\"}"
        );
        assert_eq!(
            String::from_utf8(tf_json::stringify(
                &error_body(&context, None),
                Options::default()
            ))
            .unwrap(),
            "{\"message\": \"too long\", \"type\": \"invalid_request_error\", \"param\": null, \"code\": \"context_length_exceeded\"}"
        );

        let other = Cx::other("boom");
        assert_eq!(
            String::from_utf8(tf_json::stringify(
                &wrap_error(error_body(&other, None)),
                Options::default()
            ))
            .unwrap(),
            "{\"error\": {\"message\": \"boom\"}}"
        );
        let server = Cx::new(Kind::Server, "failed");
        assert_eq!(
            String::from_utf8(tf_json::stringify(
                &error_body(&server, None),
                Options::default()
            ))
            .unwrap(),
            "{\"message\": \"failed\"}"
        );

        let wait = Cx::wait("overloaded", "busy");
        assert_eq!(
            String::from_utf8(tf_json::stringify(
                &error_body(&wait, None),
                Options::default()
            ))
            .unwrap(),
            "{\"message\": \"busy\", \"type\": \"invalid_request_error\", \"code\": \"overloaded\"}"
        );
        let mut custom_context = Cx::new(Kind::ContextLength, "too long")
            .with_param("messages");
        custom_context.code = Some("custom_code".to_string());
        assert_eq!(
            String::from_utf8(tf_json::stringify(
                &error_body(&custom_context, Some("messages")),
                Options::default()
            ))
            .unwrap(),
            "{\"message\": \"too long\", \"type\": \"invalid_request_error\", \"param\": \"messages\", \"code\": \"custom_code\"}"
        );
        let handover = Cx::handover(422, "handover_invalid", "bad handover");
        assert_eq!(
            String::from_utf8(tf_json::stringify(
                &error_body(&handover, None),
                Options::default()
            ))
            .unwrap(),
            "{\"message\": \"bad handover\", \"type\": \"invalid_request_error\", \"code\": \"handover_invalid\"}"
        );
    }

    #[test]
    fn responses_use_the_refusal_status_and_json_content_type() {
        let response = error_response(&Cx::new(Kind::Capacity, "busy"), None);
        assert_eq!(response.status, 503);
        assert_eq!(response.header("Content-Type"), Some("application/json"));
        assert_eq!(
            String::from_utf8(response.body).unwrap(),
            "{\"error\": {\"message\": \"busy\", \"type\": \"invalid_request_error\"}}"
        );
        let failed = fail_response(&Cx::other("boom"), None);
        assert_eq!(failed.status, 500);
        assert_eq!(
            String::from_utf8(failed.body).unwrap(),
            "{\"error\": {\"message\": \"boom\"}}"
        );
    }
}
