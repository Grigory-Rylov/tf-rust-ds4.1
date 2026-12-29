//! The key gate before any route: a server's and a router's, with 401 for a gated path without a valid key.
//! Mirrors `auth_gate.zig` and `auth_scope_reply.zig`.

use tf_engine_host::http_conn::RequestHead;

use crate::auth::{self, Denial};
use crate::key_store::{Matched, Store};
use crate::{Request, Response};

/// The outcome of the key gate: either the request may proceed with its matched key (if any), or a refusal reply.
pub enum Admit {
    Allowed(Option<Matched>),
    Denied(Response),
}

/// Whether `request` may go on to its route; a refusal is returned here.
pub fn admit(store: Option<&Store>, request: &Request) -> Admit {
    admit_with_switch(store, request, false)
}

/// Same as `admit`, knowing whether the host serves `POST /v1/switch` so an admin key gets 404 when it is off.
pub fn admit_with_switch(store: Option<&Store>, request: &Request, has_switch: bool) -> Admit {
    let Some(store) = store else {
        return Admit::Allowed(None);
    };
    if request.method() == b"OPTIONS" || !store.enabled() {
        return Admit::Allowed(None);
    }
    let matched = store.match_identity(
        single_header(&request.head, "Authorization"),
        single_header(&request.head, "x-api-key"),
    );
    if !auth::gated_request(request.method(), request.path(), store.metrics_open()) {
        return Admit::Allowed(matched);
    }
    let path = auth::route_path(request.path());
    // A Responses WebSocket upgrade opens with an inference key; the socket checks each response.create again.
    let upgrade = ws_requested(&request.head) && responses_root(path);
    // With --allow-switch off and an admin key, /v1/switch is main's unknown path, never a scope 403.
    let switch_off = path == b"/v1/switch"
        && !has_switch
        && matched
            .as_ref()
            .is_some_and(|key| key.scopes.admin);
    if let Some(key) = &matched {
        if switch_off
            || auth::allows(key.scopes, request.method(), request.path())
            || (upgrade && auth::allows_upgrade(key.scopes))
        {
            return Admit::Allowed(Some(key.clone()));
        }
        // A key without this route's scope is refused before its body is read or a parked model wakes.
        return Admit::Denied(deny_response(
            messages_path(path),
            Denial::Route,
        ));
    }
    Admit::Denied(unauthorized_response(messages_path(path)))
}

/// A header that appears exactly once; none or several read as absent (as the key match reads them).
fn single_header<'a>(head: &'a RequestHead, name: &str) -> Option<&'a [u8]> {
    if head.header_count(name) != 1 {
        return None;
    }
    head.header(name)
}

fn header_has_token(head: &RequestHead, name: &str, token: &[u8]) -> bool {
    for header in &head.headers {
        if !header.name.eq_ignore_ascii_case(name) {
            continue;
        }
        for part in header.value.split(|&ch| ch == b',') {
            let mut part = part;
            while let Some((&first, rest)) = part.split_first() {
                if first == b' ' || first == b'\t' {
                    part = rest;
                } else {
                    break;
                }
            }
            while let Some((&last, rest)) = part.split_last() {
                if last == b' ' || last == b'\t' {
                    part = rest;
                } else {
                    break;
                }
            }
            if part.eq_ignore_ascii_case(token) {
                return true;
            }
        }
    }
    false
}

fn ws_requested(head: &RequestHead) -> bool {
    header_has_token(head, "Upgrade", b"websocket")
        && header_has_token(head, "Connection", b"upgrade")
}

fn responses_root(path: &[u8]) -> bool {
    path == b"/v1/responses" || path == b"/responses"
}

fn messages_path(path: &[u8]) -> bool {
    matches!(
        path,
        b"/v1/messages" | b"/v1/messages/count_tokens" | b"/messages" | b"/messages/count_tokens"
    )
}

fn unauthorized_response(anthropic_shape: bool) -> Response {
    let body = if anthropic_shape {
        "{\"type\": \"error\", \"error\": {\"type\": \"authentication_error\", \"message\": \"A valid API key is required\"}}"
    } else {
        "{\"error\": {\"message\": \"A valid API key is required\", \"type\": \"invalid_request_error\", \"param\": null, \"code\": \"invalid_api_key\"}}"
    };
    Response::new(401, body.as_bytes().to_vec())
        .with_header("WWW-Authenticate", "Bearer")
        .with_header("Content-Type", "application/json")
        .with_header("Connection", "close")
}

/// The 403 body for `reason`: a Responses socket sends it as an error event.
pub fn denial_text(anthropic_shape: bool, reason: Denial) -> &'static [u8] {
    if anthropic_shape {
        return b"{\"type\": \"error\", \"error\": {\"type\": \"permission_error\", \"message\": \"This API key does not permit this operation\"}}";
    }
    match reason {
        Denial::Route => {
            b"{\"error\": {\"message\": \"This API key does not permit this operation\", \"type\": \"permission_error\", \"param\": null, \"code\": \"insufficient_scope\"}}"
        }
        Denial::ResponseHistory => {
            b"{\"error\": {\"message\": \"This API key cannot read stored responses: send the whole conversation without previous_response_id\", \"type\": \"permission_error\", \"param\": \"previous_response_id\", \"code\": \"insufficient_scope\"}}"
        }
        Denial::ResponseStorage => {
            b"{\"error\": {\"message\": \"This API key cannot store responses: send \\\"store\\\": false\", \"type\": \"permission_error\", \"param\": \"store\", \"code\": \"insufficient_scope\"}}"
        }
        Denial::ExecutionWitness => {
            b"{\"error\": {\"message\": \"This API key cannot read the execution witness: send the request without execution_witness\", \"type\": \"permission_error\", \"param\": \"execution_witness\", \"code\": \"insufficient_scope\"}}"
        }
        Denial::ConfidentialHistory => {
            b"{\"error\": {\"message\": \"This server is --confidential and keeps no responses: send the whole conversation without previous_response_id\", \"type\": \"permission_error\", \"param\": \"previous_response_id\", \"code\": \"confidential\"}}"
        }
        Denial::ConfidentialStorage => {
            b"{\"error\": {\"message\": \"This server is --confidential and keeps no responses: send \\\"store\\\": false\", \"type\": \"permission_error\", \"param\": \"store\", \"code\": \"confidential\"}}"
        }
    }
}

pub fn deny_response(anthropic_shape: bool, reason: Denial) -> Response {
    Response::new(403, denial_text(anthropic_shape, reason).to_vec())
        .with_header("Content-Type", "application/json")
        .with_header("Connection", "close")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::Scopes;
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};
    use tf_engine_host::http_conn::Header;

    fn request(method: &str, path: &str, headers: &[(&str, &str)]) -> Request {
        Request {
            head: RequestHead {
                method: method.as_bytes().to_vec(),
                path: path.as_bytes().to_vec(),
                version: "HTTP/1.1".to_string(),
                headers: headers
                    .iter()
                    .map(|(name, value)| Header {
                        name: (*name).to_string(),
                        value: value.as_bytes().to_vec(),
                    })
                    .collect(),
                close: false,
            },
            body: Vec::new(),
        }
    }

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "tf-auth-gate-{tag}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn keyed_store(file: Option<&str>) -> Store {
        let mut problem = String::new();
        let keys = if file.is_none() {
            vec!["sk-admin".to_string()]
        } else {
            Vec::new()
        };
        Store::init(
            &keys,
            "",
            file,
            false,
            &mut problem,
        )
        .unwrap()
    }

    #[test]
    fn keyless_and_options_requests_pass_and_public_paths_ignore_bad_keys() {
        let store = keyed_store(None);
        assert!(matches!(
            admit(Some(&store), &request("GET", "/v1/models", &[])),
            Admit::Denied(_)
        ));
        assert!(matches!(
            admit(Some(&store), &request("OPTIONS", "/v1/models", &[])),
            Admit::Allowed(None)
        ));
        assert!(matches!(
            admit(None, &request("GET", "/v1/models", &[])),
            Admit::Allowed(None)
        ));
        assert!(matches!(
            admit(
                Some(&store),
                &request("GET", "/health", &[("Authorization", "Bearer wrong")])
            ),
            Admit::Allowed(None)
        ));
        let disabled = Store::init(&[], "", None, false, &mut String::new()).unwrap();
        assert!(matches!(
            admit(Some(&disabled), &request("GET", "/v1/models", &[])),
            Admit::Allowed(None)
        ));
    }

    #[test]
    fn missing_and_insufficient_keys_get_401_and_403_in_route_shape() {
        let store = keyed_store(None);
        let Admit::Denied(response) = admit(Some(&store), &request("GET", "/v1/models", &[])) else {
            panic!("expected denial");
        };
        assert_eq!(response.status, 401);
        assert_eq!(response.header("WWW-Authenticate"), Some("Bearer"));
        assert_eq!(response.header("Connection"), Some("close"));
        assert_eq!(
            String::from_utf8(response.body).unwrap(),
            "{\"error\": {\"message\": \"A valid API key is required\", \"type\": \"invalid_request_error\", \"param\": null, \"code\": \"invalid_api_key\"}}"
        );

        let Admit::Denied(messages) = admit(Some(&store), &request("POST", "/v1/messages", &[])) else {
            panic!("expected denial");
        };
        assert_eq!(messages.status, 401);
        assert_eq!(
            String::from_utf8(messages.body).unwrap(),
            "{\"type\": \"error\", \"error\": {\"type\": \"authentication_error\", \"message\": \"A valid API key is required\"}}"
        );

        let Admit::Allowed(Some(key)) = admit(
            Some(&store),
            &request(
                "POST",
                "/v1/chat/completions",
                &[("Authorization", "Bearer sk-admin")],
            ),
        ) else {
            panic!("admin should pass");
        };
        assert_eq!(key.label, "cli-1");

        let dir = temp_dir("scopes");
        let path = dir.join("keys");
        fs::write(&path, "ro[read]: sk-read\nsw[switch]: sk-switch\n").unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
        let scoped = keyed_store(Some(path.to_str().unwrap()));
        let Admit::Allowed(Some(read)) = admit(
            Some(&scoped),
            &request("GET", "/v1/models", &[("x-api-key", "sk-read")]),
        ) else {
            panic!("read key should list models");
        };
        assert_eq!(
            read.scopes,
            Scopes {
                read: true,
                listed: true,
                ..Scopes::default()
            }
        );
        let Admit::Denied(denied) = admit(
            Some(&scoped),
            &request(
                "POST",
                "/v1/chat/completions",
                &[("x-api-key", "sk-read")],
            ),
        ) else {
            panic!("read key must not infer");
        };
        assert_eq!(denied.status, 403);
        assert_eq!(
            String::from_utf8(denied.body).unwrap(),
            "{\"error\": {\"message\": \"This API key does not permit this operation\", \"type\": \"permission_error\", \"param\": null, \"code\": \"insufficient_scope\"}}"
        );
        let Admit::Denied(anthropic) = admit(
            Some(&scoped),
            &request("POST", "/v1/messages", &[("x-api-key", "sk-read")]),
        ) else {
            panic!("read key must not use messages");
        };
        assert_eq!(
            String::from_utf8(anthropic.body).unwrap(),
            "{\"type\": \"error\", \"error\": {\"type\": \"permission_error\", \"message\": \"This API key does not permit this operation\"}}"
        );
        // Explicit switch grant works, while the unscoped admin bit does not switch.
        assert!(matches!(
            admit_with_switch(
                Some(&scoped),
                &request("POST", "/v1/switch", &[("x-api-key", "sk-switch")]),
                true
            ),
            Admit::Allowed(Some(_))
        ));
        assert!(matches!(
            admit_with_switch(
                Some(&scoped),
                &request("POST", "/v1/switch", &[("x-api-key", "sk-switch")]),
                false
            ),
            Admit::Allowed(Some(_))
        ));
        assert!(matches!(
            admit_with_switch(
                Some(&store),
                &request("POST", "/v1/switch", &[("x-api-key", "sk-admin")]),
                true
            ),
            Admit::Denied(_)
        ));
        // With switch off, an admin key passes the gate so the route can answer 404 unknown.
        assert!(matches!(
            admit_with_switch(
                Some(&store),
                &request("POST", "/v1/switch", &[("x-api-key", "sk-admin")]),
                false
            ),
            Admit::Allowed(Some(_))
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn responses_websocket_upgrade_accepts_inference_and_rejects_read_only() {
        let dir = temp_dir("ws");
        let path = dir.join("keys");
        fs::write(&path, "inf[inference]: sk-inf\nro[read]: sk-read\n").unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
        let store = keyed_store(Some(path.to_str().unwrap()));
        let headers = [
            ("x-api-key", "sk-inf"),
            ("Upgrade", "websocket"),
            ("Connection", "keep-alive, Upgrade"),
        ];
        assert!(matches!(
            admit(Some(&store), &request("GET", "/v1/responses", &headers)),
            Admit::Allowed(Some(_))
        ));
        let mut read_headers = headers;
        read_headers[0] = ("x-api-key", "sk-read");
        assert!(matches!(
            admit(Some(&store), &request("GET", "/v1/responses", &read_headers)),
            Admit::Denied(_)
        ));
        // A response id path is not the WebSocket root.
        assert!(matches!(
            admit(
                Some(&store),
                &request("GET", "/v1/responses/abc", &headers)
            ),
            Admit::Denied(_)
        ));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn denial_texts_match_the_reference_for_every_reason() {
        let cases = [
            (
                Denial::Route,
                "{\"error\": {\"message\": \"This API key does not permit this operation\", \"type\": \"permission_error\", \"param\": null, \"code\": \"insufficient_scope\"}}",
            ),
            (
                Denial::ResponseHistory,
                "{\"error\": {\"message\": \"This API key cannot read stored responses: send the whole conversation without previous_response_id\", \"type\": \"permission_error\", \"param\": \"previous_response_id\", \"code\": \"insufficient_scope\"}}",
            ),
            (
                Denial::ResponseStorage,
                "{\"error\": {\"message\": \"This API key cannot store responses: send \\\"store\\\": false\", \"type\": \"permission_error\", \"param\": \"store\", \"code\": \"insufficient_scope\"}}",
            ),
            (
                Denial::ExecutionWitness,
                "{\"error\": {\"message\": \"This API key cannot read the execution witness: send the request without execution_witness\", \"type\": \"permission_error\", \"param\": \"execution_witness\", \"code\": \"insufficient_scope\"}}",
            ),
            (
                Denial::ConfidentialHistory,
                "{\"error\": {\"message\": \"This server is --confidential and keeps no responses: send the whole conversation without previous_response_id\", \"type\": \"permission_error\", \"param\": \"previous_response_id\", \"code\": \"confidential\"}}",
            ),
            (
                Denial::ConfidentialStorage,
                "{\"error\": {\"message\": \"This server is --confidential and keeps no responses: send \\\"store\\\": false\", \"type\": \"permission_error\", \"param\": \"store\", \"code\": \"confidential\"}}",
            ),
        ];
        for (reason, expected) in cases {
            assert_eq!(denial_text(false, reason), expected.as_bytes());
        }
        assert_eq!(
            denial_text(true, Denial::Route),
            b"{\"type\": \"error\", \"error\": {\"type\": \"permission_error\", \"message\": \"This API key does not permit this operation\"}}"
        );
    }
}
