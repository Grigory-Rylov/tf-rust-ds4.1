//! API route gating, key scopes, video-route shapes and key digests.
//! Mirrors the pure parts of `auth.zig`, `auth_scope.zig`, `video_route.zig` and `video_jobs_types.validId`.

use std::net::IpAddr;

use sha2::{Digest, Sha256};
use tf_json::Value;

pub const LISTING: &[&[u8]] = &[
    b"/models",
    b"/v1/models",
    b"/v1/voices",
    b"/v1/audio/controls",
    b"/v1/audio/decoders",
    b"/api/tags",
    b"/api/ps",
    b"/api/version",
];

pub const READING: &[&[u8]] = &[
    b"/memory",
    b"/v1/memory",
    b"/metrics",
    b"/v1/metrics",
    b"/v1/load",
    b"/stats",
    b"/dashboard",
    b"/myelin",
    b"/v1/myelin/status",
    b"/v1/myelin/events",
    b"/v1/myelin/source",
    b"/v1/myelin/receipts",
    b"/v1/myelin/graph",
    b"/v1/myelin/export-pckg",
    b"/v1/benchmark/manifest",
    b"/api/show",
    b"/v1/execution/witness",
];

pub const INFERRING: &[&[u8]] = &[
    b"/chat/completions",
    b"/v1/chat/completions",
    b"/completions",
    b"/v1/completions",
    b"/messages",
    b"/v1/messages",
    b"/messages/count_tokens",
    b"/v1/messages/count_tokens",
    b"/responses",
    b"/v1/responses",
    b"/tokenize",
    b"/v1/tokenize",
    b"/detokenize",
    b"/v1/detokenize",
    b"/v1/audio/speech",
    b"/v1/audio/edit",
    b"/v1/audio/edit/align",
    b"/v1/embeddings",
    b"/v1/images/generations",
    b"/decisions",
    b"/v1/decisions",
    b"/systemone",
    b"/v1/systemone",
    b"/rerank",
    b"/v1/rerank",
    b"/ocr",
    b"/v1/ocr",
    b"/v2/rerank",
    b"/score",
    b"/v1/score",
    b"/api/chat",
    b"/api/generate",
    b"/api/embed",
    b"/api/embeddings",
    b"/api/show",
    b"/apply-template",
    b"/v1/apply-template",
    b"/responses/input_tokens",
    b"/v1/responses/input_tokens",
];

const PUBLIC_ASSETS: &[&[u8]] = &[
    b"data.js", b"panel.js", b"flat.js", b"scene.js", b"tower.js", b"fx.js", b"bloom.js",
    b"layout.js",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scopes {
    pub inference: bool,
    pub read: bool,
    pub admin: bool,
    pub switching: bool,
    pub listed: bool,
}

/// Every key without a scope list, from a flag, the environment or a plain file line.
pub const FULL: Scopes = Scopes {
    inference: false,
    read: false,
    admin: true,
    switching: false,
    listed: false,
};

impl Default for Scopes {
    fn default() -> Self {
        Self {
            inference: false,
            read: false,
            admin: false,
            switching: false,
            listed: false,
        }
    }
}

impl Scopes {
    pub fn bits(self) -> u8 {
        u8::from(self.inference)
            | (u8::from(self.read) << 1)
            | (u8::from(self.admin) << 2)
            | (u8::from(self.switching) << 3)
            | (u8::from(self.listed) << 4)
    }

    pub fn from_bits(bits: u8) -> Self {
        Self {
            inference: bits & 1 != 0,
            read: bits & 2 != 0,
            admin: bits & 4 != 0,
            switching: bits & 8 != 0,
            listed: bits & 16 != 0,
        }
    }
}

/// `POST /v1/switch` is never implied by an unscoped key: it needs an explicit `[switch]` or `[admin]`.
pub fn may_switch(scopes: Scopes) -> bool {
    scopes.listed && (scopes.admin || scopes.switching)
}

/// Automatic learning takes an admin key's turns (no keys: every turn), any key's only with TF_SLIDE_AUTO_ALL.
pub fn learns_from(scopes: Scopes, auto_all: bool) -> bool {
    scopes.admin || auto_all
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Label {
    pub name: String,
    pub scopes: Scopes,
}

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScopeParseError {
    #[error("InvalidLabel")]
    InvalidLabel,
    #[error("InvalidScopes")]
    InvalidScopes,
}

fn valid_label(label: &str) -> bool {
    if label.is_empty() || label.len() > 64 {
        return false;
    }
    label
        .bytes()
        .all(|ch| ch.is_ascii_alphanumeric() || ch == b'_' || ch == b'.' || ch == b'-')
}

/// A file label: `name`, or `name[inference]`, `name[read]`, `name[inference,read]`, `name[admin]`.
pub fn parse_label(raw: &str) -> Result<Label, ScopeParseError> {
    let Some(bracket) = raw.find('[') else {
        if !valid_label(raw) {
            return Err(ScopeParseError::InvalidLabel);
        }
        return Ok(Label {
            name: raw.to_string(),
            scopes: FULL,
        });
    };
    let name = &raw[..bracket];
    if !valid_label(name) {
        return Err(ScopeParseError::InvalidLabel);
    }
    if raw.len() < bracket + 3 || !raw.ends_with(']') {
        return Err(ScopeParseError::InvalidScopes);
    }
    let mut bits = 0u8;
    for member in raw[bracket + 1..raw.len() - 1].split(',') {
        let text = member.trim_matches([' ', '\t']);
        let bit = match text {
            "inference" => 1u8,
            "read" => 2u8,
            "admin" => 4u8,
            "switch" => 8u8,
            _ => return Err(ScopeParseError::InvalidScopes),
        };
        if bits & bit != 0 {
            return Err(ScopeParseError::InvalidScopes);
        }
        bits |= bit;
    }
    if bits & 4 != 0 && bits & (1 | 2 | 8) != 0 {
        return Err(ScopeParseError::InvalidScopes);
    }
    Ok(Label {
        name: name.to_string(),
        scopes: Scopes::from_bits(bits | 16),
    })
}

fn one_of(route: &[u8], names: &[&[u8]]) -> bool {
    names.iter().any(|name| route == *name)
}

/// A request path without its query and trailing slashes.
pub fn route_path(raw: &[u8]) -> &[u8] {
    let q = raw.iter().position(|&b| b == b'?').unwrap_or(raw.len());
    let mut path = &raw[..q];
    while path.last() == Some(&b'/') {
        path = &path[..path.len() - 1];
    }
    path
}

fn public_asset(path: &[u8]) -> bool {
    path.strip_prefix(b"/slide/")
        .is_some_and(|rest| PUBLIC_ASSETS.iter().any(|name| rest == *name))
}

/// Every route needs a key except the explicit public page, health and opened metrics paths.
pub fn gated(raw_path: &[u8], metrics_open: bool) -> bool {
    let path = route_path(raw_path);
    if path.is_empty() || path == b"/health" || path == b"/slide" || public_asset(path) {
        return false;
    }
    if metrics_open
        && (path == b"/metrics" || path == b"/v1/metrics" || path == b"/v1/load")
    {
        return false;
    }
    true
}

pub fn gated_request(method: &[u8], raw_path: &[u8], metrics_open: bool) -> bool {
    method != b"GET" || gated(raw_path, metrics_open)
}

/// Whether `host` is a loopback address (a server without keys warns otherwise).
pub fn loopback(host: &str) -> bool {
    if host.eq_ignore_ascii_case("localhost") {
        return true;
    }
    match host.parse::<IpAddr>() {
        // Zig's IpAddress.parse refuses the IPv4-mapped form, so `loopback` never sees it.
        Ok(IpAddr::V6(v6)) => {
            let b = v6.octets();
            if b[..10] == [0u8; 10] && b[10] == 0xff && b[11] == 0xff {
                return false;
            }
            loopback_address(IpAddr::V6(v6))
        }
        Ok(ip) => loopback_address(ip),
        Err(_) => false,
    }
}

pub fn loopback_address(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => v4.octets()[0] == 127,
        IpAddr::V6(v6) => {
            let b = v6.octets();
            v6 == std::net::Ipv6Addr::LOCALHOST
                || (b[..10] == [0u8; 10] && b[10] == 0xff && b[11] == 0xff && b[12] == 127)
        }
    }
}

fn unicode_space(cp: char) -> bool {
    matches!(
        cp,
        ' ' | '\u{85}'
            | '\u{a0}'
            | '\u{1680}'
            | '\u{2000}'..='\u{200a}'
            | '\u{2028}'
            | '\u{2029}'
            | '\u{202f}'
            | '\u{205f}'
            | '\u{3000}'
    )
}

/// SHA-256 of a server key, preserving main's acceptance of any-length UTF-8 without C0 controls or Unicode whitespace.
pub fn digest_key(key: &[u8]) -> Option<[u8; 32]> {
    if key.is_empty() {
        return None;
    }
    let text = std::str::from_utf8(key).ok()?;
    for ch in text.chars() {
        if (ch as u32) < 32 || unicode_space(ch) {
            return None;
        }
    }
    let digest = Sha256::digest(key);
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    Some(out)
}

/// A managed-start key is 1-256 UTF-8 bytes whose scalars fit Latin-1 and exclude whitespace or controls.
pub fn valid_key(key: &[u8]) -> bool {
    if key.is_empty() || key.len() > 256 {
        return false;
    }
    let Ok(text) = std::str::from_utf8(key) else {
        return false;
    };
    for ch in text.chars() {
        let cp = ch as u32;
        if cp > 0xff || cp < 0x20 || (0x7f..=0x9f).contains(&cp) || unicode_space(ch) {
            return false;
        }
    }
    true
}

/// The id in GET /v1/models/{id} or /models/{id}, still escaped; a path ending in /models stays the listing's alias.
pub fn model_id(route: &[u8]) -> Option<&[u8]> {
    if route.ends_with(b"/models") {
        return None;
    }
    for head in [&b"/v1/models/"[..], &b"/models/"[..]] {
        if route.len() > head.len() && route.starts_with(head) {
            return Some(&route[head.len()..]);
        }
    }
    None
}

/// The routes a PUT reaches as it would by POST: SGLang's rerank route takes both.
pub fn put_route(route: &[u8]) -> bool {
    route == b"/v1/rerank" || route == b"/rerank"
}

/// A key that may open a Responses WebSocket: admin, or inference (each create is checked again over the socket).
pub fn allows_upgrade(scopes: Scopes) -> bool {
    scopes.admin || scopes.inference
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Denial {
    Route,
    ResponseHistory,
    ResponseStorage,
    ExecutionWitness,
    ConfidentialHistory,
    ConfidentialStorage,
}

/// The stored Responses are the server's, so a restricted key's request, and any under --confidential, is stateless.
pub fn response_denial(scopes: Scopes, confidential: bool, body: &Value) -> Option<Denial> {
    if (scopes.admin && !confidential) || !matches!(body, Value::Object(_)) {
        return None;
    }
    if let Some(parent) = body.get(b"previous_response_id") {
        if !parent.is_null() {
            return Some(if confidential {
                Denial::ConfidentialHistory
            } else {
                Denial::ResponseHistory
            });
        }
    }
    let Some(store) = body.get(b"store") else {
        return Some(if confidential {
            Denial::ConfidentialStorage
        } else {
            Denial::ResponseStorage
        });
    };
    if !matches!(store, Value::Bool(false)) {
        return Some(if confidential {
            Denial::ConfidentialStorage
        } else {
            Denial::ResponseStorage
        });
    }
    None
}

/// The witness is read-scoped, so a reply binds it only for a key that may read it: admin, or one with read.
pub fn witness_denial(scopes: Scopes, body: &Value) -> Option<Denial> {
    if scopes.admin || scopes.read || !matches!(body, Value::Object(_)) {
        return None;
    }
    match body.get(b"execution_witness") {
        Some(Value::Bool(true)) => Some(Denial::ExecutionWitness),
        _ => None,
    }
}

/// A gated request a key may make: the route as the dispatcher reads it, matched exactly, never by suffix.
pub fn allows(scopes: Scopes, method: &[u8], raw_path: &[u8]) -> bool {
    let route = route_path(raw_path);
    if route == b"/v1/switch" {
        return method == b"POST" && may_switch(scopes);
    }
    if scopes.admin {
        return true;
    }
    if route.starts_with(b"/v1/images/jobs/") {
        if method == b"GET" {
            return scopes.inference || scopes.read;
        }
        if method == b"DELETE" {
            return scopes.admin;
        }
        return scopes.inference && method == b"POST";
    }
    if method == b"GET" {
        if (scopes.inference || scopes.read)
            && (one_of(route, LISTING) || model_id(route).is_some())
        {
            return true;
        }
        if scopes.inference && video_route::allowed(method, raw_path) {
            return true;
        }
        return scopes.read && one_of(route, READING);
    }
    if method == b"DELETE" {
        return scopes.inference && video_route::allowed(method, raw_path);
    }
    if method == b"POST" {
        return scopes.inference
            && (one_of(route, INFERRING)
                || route == b"/v1/images/jobs"
                || video_route::allowed(method, raw_path));
    }
    scopes.inference && method == b"PUT" && put_route(route)
}

pub mod video_route {
    pub const ID_PREFIX: &[u8] = b"video_";
    pub const ID_LEN: usize = 6 + 32;
    const PREFIX: &[u8] = b"/v1/videos/";

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum Kind {
        Status,
        Content,
        Cancel,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Node<'a> {
        pub id: &'a [u8],
        pub kind: Kind,
    }

    pub fn valid_id(id: &[u8]) -> bool {
        id.len() == ID_LEN
            && id.starts_with(ID_PREFIX)
            && id[ID_PREFIX.len()..]
                .iter()
                .all(|&ch| ch.is_ascii_digit() || (b'a'..=b'f').contains(&ch))
    }

    /// The path with its query stripped, but trailing slashes kept: aliases are not video routes.
    pub fn raw_path(path: &[u8]) -> &[u8] {
        let q = path.iter().position(|&b| b == b'?').unwrap_or(path.len());
        &path[..q]
    }

    /// Every path that starts at the video namespace, including malformed ones the routes reject.
    pub fn looks_like(path: &[u8]) -> bool {
        let route = raw_path(path);
        route == b"/v1/videos" || route.starts_with(PREFIX)
    }

    /// `POST /v1/videos` only: the namespace root.
    pub fn creates(path: &[u8]) -> bool {
        raw_path(path) == b"/v1/videos"
    }

    /// The id and verb behind `/v1/videos/{id}[/content|/cancel]`, or None for an invalid shape.
    pub fn node(path: &[u8]) -> Option<Node<'_>> {
        let route = raw_path(path);
        let rest = route.strip_prefix(PREFIX)?;
        if rest.is_empty() {
            return None;
        }
        let slash = rest.iter().position(|&b| b == b'/');
        let id = slash.map_or(rest, |at| &rest[..at]);
        if !valid_id(id) {
            return None;
        }
        let Some(at) = slash else {
            return Some(Node {
                id,
                kind: Kind::Status,
            });
        };
        let tail = &rest[at + 1..];
        if tail.is_empty() {
            return None;
        }
        if tail == b"content" {
            return Some(Node {
                id,
                kind: Kind::Content,
            });
        }
        if tail == b"cancel" {
            return Some(Node {
                id,
                kind: Kind::Cancel,
            });
        }
        None
    }

    /// POST /v1/videos/{id}/cancel names one job.
    pub fn cancel_path(path: &[u8]) -> Option<&[u8]> {
        let n = node(path)?;
        if n.kind == Kind::Cancel {
            Some(n.id)
        } else {
            None
        }
    }

    /// The scope's exact grant: only these five method/path shapes reach a video handler.
    pub fn allowed(method: &[u8], path: &[u8]) -> bool {
        let n = node(path);
        if method == b"POST" {
            return creates(path)
                || n.is_some_and(|x| x.kind == Kind::Cancel);
        }
        if method == b"GET" {
            return n.is_some_and(|x| x.kind == Kind::Status || x.kind == Kind::Content);
        }
        if method == b"DELETE" {
            return n.is_some_and(|x| x.kind == Kind::Status);
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gates_and_digests_match_the_reference() {
        assert!(gated(b"/v1/models", false));
        assert!(!gated(b"/health", false));
        assert!(gated(b"/memory?reset_peak=1", true));
        assert!(gated(b"/v1/memory/", true));
        assert!(!gated(b"/metrics/", true));
        assert!(gated(b"/alternative/chat/completions", false));
        assert!(digest_key(b"has space").is_none());
        assert!(digest_key(b"").is_none());
        assert!(digest_key(b"sk-ok").is_some());
        assert!(loopback("127.0.0.1") && loopback("::1") && !loopback("0.0.0.0"));
        assert!(!loopback("::ffff:127.0.0.1"));
        assert!(!loopback("::ffff:7f00:1"));
        assert!(loopback_address("::ffff:127.0.0.1".parse().unwrap()));
        assert!(!loopback("10.0.0.1"));
        assert!(gated_request(b"POST", b"/health", true));
        assert!(!gated_request(b"GET", b"/health", false));
    }

    #[test]
    fn delete_routes_are_gated_and_public_slide_assets_are_not() {
        for path in [
            &b"/v1/slide/fact/2"[..],
            &b"/v1/slide/fact/2/"[..],
            &b"/v1/slide/fact/2?x=1"[..],
        ] {
            assert!(gated(path, false));
            assert!(gated(path, true));
        }
        assert!(!gated(b"/slide/data.js", false));
        assert!(gated(b"/slide/other.js", false));
    }

    #[test]
    fn labels_and_scopes_parse_with_duplicate_and_admin_rules() {
        assert_eq!(
            parse_label("ops").unwrap(),
            Label {
                name: "ops".to_string(),
                scopes: FULL
            }
        );
        let l = parse_label("ops[inference, read]").unwrap();
        assert_eq!((l.name.as_str(), l.scopes.inference, l.scopes.read, l.scopes.listed), ("ops", true, true, true));
        assert_eq!(
            parse_label("ops[admin]").unwrap().scopes,
            Scopes::from_bits(4 | 16)
        );
        assert!(parse_label("ops[switch]").unwrap().scopes.switching);
        assert_eq!(parse_label("ops[inference,inference]"), Err(ScopeParseError::InvalidScopes));
        assert_eq!(parse_label("ops[admin,inference]"), Err(ScopeParseError::InvalidScopes));
        assert_eq!(parse_label("ops[]"), Err(ScopeParseError::InvalidScopes));
        assert_eq!(parse_label("bad name[read]"), Err(ScopeParseError::InvalidLabel));
        assert_eq!(parse_label("bad!name"), Err(ScopeParseError::InvalidLabel));

        let listed_admin = Scopes::from_bits(4 | 16);
        assert!(may_switch(listed_admin));
        assert!(!may_switch(FULL));
        assert!(may_switch(Scopes::from_bits(8 | 16)));
        assert!(learns_from(listed_admin, false));
        assert!(learns_from(Scopes::from_bits(1 | 16), true));
        assert!(!learns_from(Scopes::from_bits(1 | 16), false));
    }

    #[test]
    fn scope_allows_matches_exact_routes_and_methods() {
        let inference = Scopes::from_bits(1 | 16);
        let read = Scopes::from_bits(2 | 16);
        let switch = Scopes::from_bits(8 | 16);
        let listed_admin = Scopes::from_bits(4 | 16);

        assert!(allows(FULL, b"POST", b"/v1/chat/completions"));
        assert!(allows(inference, b"POST", b"/v1/chat/completions"));
        assert!(!allows(inference, b"GET", b"/metrics"));
        assert!(allows(read, b"GET", b"/metrics/"));
        assert!(!allows(read, b"POST", b"/v1/chat/completions"));
        assert!(allows(inference, b"GET", b"/v1/models"));
        assert!(allows(read, b"GET", b"/v1/models/my-model"));
        assert!(!allows(read, b"GET", b"/v1/model/my-model/extra"));
        assert!(allows(inference, b"PUT", b"/v1/rerank"));
        assert!(!allows(inference, b"PUT", b"/v1/chat/completions"));
        assert!(allows(switch, b"POST", b"/v1/switch"));
        assert!(!allows(FULL, b"POST", b"/v1/switch"));
        assert!(allows(listed_admin, b"POST", b"/v1/switch"));
        assert!(allows(inference, b"GET", b"/v1/images/jobs/123"));
        assert!(allows(read, b"GET", b"/v1/images/jobs/123"));
        assert!(allows(inference, b"POST", b"/v1/images/jobs/123"));
        assert!(!allows(inference, b"DELETE", b"/v1/images/jobs/123"));
        assert!(allows(listed_admin, b"DELETE", b"/v1/images/jobs/123"));
    }

    #[test]
    fn video_routes_match_only_the_five_shapes() {
        let id = "video_0123456789abcdef0123456789abcdef";
        let path = format!("/v1/videos/{id}");
        assert!(video_route::valid_id(id.as_bytes()));
        assert!(!video_route::valid_id(b"video_XYZ"));
        assert!(video_route::looks_like(b"/v1/videos"));
        assert!(video_route::looks_like(b"/v1/videos/bad"));
        assert!(!video_route::looks_like(b"/v1/videosx"));
        assert!(video_route::creates(b"/v1/videos?x=1"));
        assert_eq!(
            video_route::node(path.as_bytes()),
            Some(video_route::Node {
                id: id.as_bytes(),
                kind: video_route::Kind::Status
            })
        );
        let content = format!("{path}/content");
        assert_eq!(video_route::node(content.as_bytes()).unwrap().kind, video_route::Kind::Content);
        let cancel = format!("{path}/cancel");
        assert_eq!(video_route::cancel_path(cancel.as_bytes()), Some(id.as_bytes()));
        assert_eq!(video_route::node(format!("{path}/").as_bytes()), None);
        assert!(video_route::allowed(b"POST", b"/v1/videos"));
        assert!(video_route::allowed(b"GET", content.as_bytes()));
        assert!(video_route::allowed(b"DELETE", path.as_bytes()));
        assert!(!video_route::allowed(b"DELETE", content.as_bytes()));
        assert!(!video_route::allowed(b"PUT", path.as_bytes()));

        let inference = Scopes::from_bits(1 | 16);
        assert!(allows(inference, b"GET", content.as_bytes()));
        assert!(allows(inference, b"POST", cancel.as_bytes()));
        assert!(allows(inference, b"DELETE", path.as_bytes()));
    }

    #[test]
    fn upgrade_and_response_denials_follow_the_scope_rules() {
        let inference = Scopes::from_bits(1 | 16);
        let read = Scopes::from_bits(2 | 16);
        let listed_admin = Scopes::from_bits(4 | 16);
        assert!(allows_upgrade(FULL));
        assert!(allows_upgrade(listed_admin));
        assert!(allows_upgrade(inference));
        assert!(!allows_upgrade(read));
        assert!(!allows_upgrade(Scopes::from_bits(8 | 16)));

        let body = |text: &str| tf_json::parse(text.as_bytes()).unwrap();
        let none = body("{}");
        let stored = body(r#"{"store": true}"#);
        let stateless = body(r#"{"store": false}"#);
        let history = body(r#"{"previous_response_id": "resp_1"}"#);

        assert_eq!(response_denial(FULL, false, &history), None);
        assert_eq!(response_denial(FULL, true, &none), Some(Denial::ConfidentialStorage));
        assert_eq!(response_denial(FULL, true, &stored), Some(Denial::ConfidentialStorage));
        assert_eq!(response_denial(FULL, true, &stateless), None);
        assert_eq!(
            response_denial(FULL, true, &history),
            Some(Denial::ConfidentialHistory)
        );
        assert_eq!(response_denial(read, false, &none), Some(Denial::ResponseStorage));
        assert_eq!(response_denial(read, false, &stored), Some(Denial::ResponseStorage));
        assert_eq!(response_denial(read, false, &stateless), None);
        assert_eq!(response_denial(read, false, &history), Some(Denial::ResponseHistory));
        assert_eq!(
            response_denial(read, true, &history),
            Some(Denial::ConfidentialHistory)
        );
        assert_eq!(response_denial(read, true, &none), Some(Denial::ConfidentialStorage));
        let array = body("[]");
        assert_eq!(response_denial(inference, false, &array), None);

        let witness = body(r#"{"execution_witness": true}"#);
        let no_witness = body(r#"{"execution_witness": false}"#);
        assert_eq!(witness_denial(FULL, &witness), None);
        assert_eq!(witness_denial(read, &witness), None);
        assert_eq!(witness_denial(inference, &witness), Some(Denial::ExecutionWitness));
        assert_eq!(witness_denial(inference, &no_witness), None);
        assert_eq!(witness_denial(inference, &none), None);
    }

    #[test]
    fn managed_keys_are_latin1_without_whitespace_or_controls() {
        assert!(valid_key(b"sk-abc"));
        assert!(!valid_key(b""));
        assert!(!valid_key(b"has space"));
        assert!(!valid_key(b"\x7f"));
        assert!(!valid_key("caf\u{100}".as_bytes()));
        assert!(valid_key("caf\u{e9}".as_bytes()));
    }
}

// Domain submodules.
pub mod auth_gate;
pub mod identity;
pub mod key_store;
