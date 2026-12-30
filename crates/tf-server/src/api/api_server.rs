//! API server layer: key gate, route classification, unknown/unsupported replies and backend dispatch.
//! Mirrors the order of `server.zig` `Conn._authenticate` + `routes.dispatch` without owning an engine.

use crate::auth_gate::{admit_with_switch, Admit};
use crate::key_store::{Matched, Store};
use crate::router::{self, Route};
use crate::{Request, Response};

/// The engine/server implementation behind the API layer; all known routes reach this after the key gate.
pub trait ApiBackend {
    fn handle(&self, route: Route, request: &Request, key: Option<&Matched>) -> Response;

    /// Like [`ApiBackend::handle`], with the connection's writer: a streaming route writes its head
    /// and frames to `out` and returns `Ok(None)` (the connection closes); a plain route delegates
    /// to [`ApiBackend::handle`].
    fn handle_with(
        &self,
        route: Route,
        request: &Request,
        key: Option<&Matched>,
        _out: &mut dyn std::io::Write,
    ) -> std::io::Result<Option<Response>> {
        Ok(Some(self.handle(route, request, key)))
    }
}

/// Key gate + dispatcher over a pluggable backend.
pub struct ApiServer<B> {
    backend: B,
    store: Option<Store>,
    has_switch: bool,
}

impl<B: ApiBackend> ApiServer<B> {
    pub fn new(backend: B, store: Option<Store>, has_switch: bool) -> Self {
        Self {
            backend,
            store,
            has_switch,
        }
    }

    pub fn backend(&self) -> &B {
        &self.backend
    }

    pub fn backend_mut(&mut self) -> &mut B {
        &mut self.backend
    }

    pub fn store(&self) -> Option<&Store> {
        self.store.as_ref()
    }

    pub fn handle(&self, request: Request) -> Response {
        let key = match admit_with_switch(self.store.as_ref(), &request, self.has_switch) {
            Admit::Allowed(key) => key,
            Admit::Denied(response) => return response,
        };
        let route = router::classify(request.method(), request.path());
        match route {
            Route::Unknown => router::unknown_response(request.path()),
            Route::UnsupportedMethod => router::unsupported_method_response(request.method()),
            route => self.backend.handle(route, &request, key.as_ref()),
        }
    }

    /// Like [`ApiServer::handle`], but a streaming route may write its head and frames to `out`;
    /// `Ok(None)` means it did and the connection closes.
    pub fn handle_with<W: std::io::Write>(
        &self,
        request: Request,
        out: &mut W,
    ) -> std::io::Result<Option<Response>> {
        let key = match admit_with_switch(self.store.as_ref(), &request, self.has_switch) {
            Admit::Allowed(key) => key,
            Admit::Denied(response) => return Ok(Some(response)),
        };
        let route = router::classify(request.method(), request.path());
        match route {
            Route::Unknown => Ok(Some(router::unknown_response(request.path()))),
            Route::UnsupportedMethod => Ok(Some(router::unsupported_method_response(request.method()))),
            route => self.backend.handle_with(route, &request, key.as_ref(), out),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::auth::{Scopes, FULL};
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::path::PathBuf;
    use std::time::{SystemTime, UNIX_EPOCH};
    use tf_engine_host::http_conn::{Header, RequestHead};

    struct FakeBackend {
        last: std::cell::RefCell<Option<(Route, Option<String>, Option<Scopes>)>>,
    }

    impl FakeBackend {
        fn new() -> Self {
            Self { last: std::cell::RefCell::new(None) }
        }

        fn last(&self) -> Option<(Route, Option<String>, Option<Scopes>)> {
            self.last.borrow().clone()
        }
    }

    impl ApiBackend for FakeBackend {
        fn handle(&self, route: Route, _request: &Request, key: Option<&Matched>) -> Response {
            *self.last.borrow_mut() = Some((
                route,
                key.map(|k| k.label.clone()),
                key.map(|k| k.scopes),
            ));
            Response::json(200, b"{\"ok\": true}".to_vec())
        }
    }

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
            "tf-api-server-{tag}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn keyless_server_routes_known_paths_and_rejects_unknown_and_unsupported() {
        let mut server = ApiServer::new(FakeBackend::new(), None, false);
        let response = server.handle(request("GET", "/v1/models", &[]));
        assert_eq!(response.status, 200);
        assert_eq!(
            server.backend().last(),
            Some((Route::Models, None, None))
        );

        assert_eq!(
            server.handle(request("GET", "/health", &[])).status,
            200
        );
        assert_eq!(
            server.backend().last().as_ref().unwrap().0,
            Route::Health
        );

        let unknown = server.handle(request("GET", "/nope", &[]));
        assert_eq!(unknown.status, 404);
        assert_eq!(
            String::from_utf8(unknown.body).unwrap(),
            "{\"error\": {\"message\": \"unknown path /nope\"}}"
        );

        let unsupported = server.handle(request("PATCH", "/health", &[]));
        assert_eq!(unsupported.status, 501);
        assert!(String::from_utf8(unsupported.body)
            .unwrap()
            .contains("Unsupported method ('PATCH')"));
    }

    #[test]
    fn keyed_server_gates_before_route_dispatch_and_passes_the_matched_key() {
        let mut problem = String::new();
        let store = Store::init(
            &["sk-admin".to_string()],
            "",
            None,
            false,
            &mut problem,
        )
        .unwrap();
        let mut server = ApiServer::new(FakeBackend::new(), Some(store), true);

        let missing = server.handle(request("GET", "/v1/models", &[]));
        assert_eq!(missing.status, 401);
        assert!(server.backend().last().is_none());

        // Public health ignores the key and does not need one.
        assert_eq!(
            server.handle(request("GET", "/health", &[])).status,
            200
        );
        assert_eq!(server.backend().last().as_ref().unwrap().1, None);

        // Unknown paths are gated too: 401 without a key, 404 with one.
        assert_eq!(server.handle(request("GET", "/nope", &[])).status, 401);
        let unknown = server.handle(request(
            "GET",
            "/nope",
            &[("Authorization", "Bearer sk-admin")],
        ));
        assert_eq!(unknown.status, 404);

        let ok = server.handle(request(
            "POST",
            "/v1/chat/completions",
            &[("Authorization", "Bearer sk-admin")],
        ));
        assert_eq!(ok.status, 200);
        assert_eq!(
            server.backend().last(),
            Some((Route::ChatCompletions, Some("cli-1".to_string()), Some(FULL)))
        );
    }

    #[test]
    fn restricted_key_is_denied_before_the_backend_runs() {
        let dir = temp_dir("restricted");
        let path = dir.join("keys");
        fs::write(&path, "ro[read]: sk-read\n").unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();
        let mut problem = String::new();
        let store = Store::init(
            &[],
            "",
            Some(path.to_str().unwrap()),
            false,
            &mut problem,
        )
        .unwrap();
        let mut server = ApiServer::new(FakeBackend::new(), Some(store), false);

        let denied = server.handle(request(
            "POST",
            "/v1/chat/completions",
            &[("x-api-key", "sk-read")],
        ));
        assert_eq!(denied.status, 403);
        assert!(server.backend().last().is_none());

        let ok = server.handle(request(
            "GET",
            "/v1/models",
            &[("x-api-key", "sk-read")],
        ));
        assert_eq!(ok.status, 200);
        let last = server.backend().last();
        let (route, label, scopes) = last.as_ref().unwrap();
        assert_eq!(route, &Route::Models);
        assert_eq!(label.as_deref(), Some("ro"));
        assert_eq!(
            *scopes,
            Some(Scopes {
                read: true,
                listed: true,
                ..Scopes::default()
            })
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
