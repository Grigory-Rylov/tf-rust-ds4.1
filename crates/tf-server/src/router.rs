//! Method/path classification and API error bodies.
//! Mirrors the pure dispatch shapes of `routes.zig` (handler bodies stay outside this module).

use tf_engine_host::http_conn::{latin1_string, py_repr};
use tf_json::{Object, Options, Value};

use crate::auth::{self, video_route};
use crate::Response;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Route {
    Health,
    Models,
    Model(String),
    Metrics,
    Stats,
    ChatCompletions,
    Completions,
    Embeddings,
    Rerank,
    Responses,
    ResponsesInputTokens,
    Messages,
    MessagesCountTokens,
    Tokenize,
    Detokenize,
    AudioSpeech,
    AudioEdit,
    AudioEditAlign,
    ImagesGenerations,
    ImagesJobs,
    ImagesJob(String),
    ImagesJobStatus(String),
    ImagesJobContent { id: String, index: usize },
    ImagesJobCancel(String),
    Decisions,
    SystemOne,
    Ocr,
    Score,
    ApplyTemplate,
    ApiChat,
    ApiGenerate,
    ApiEmbed,
    ApiEmbeddings,
    ApiTags,
    ApiShow,
    ApiPs,
    ApiVersion,
    Switch,
    VideoCreate,
    VideoStatus(String),
    VideoContent(String),
    VideoCancel(String),
    VideoDelete(String),
    VideoNotFound,
    VideoMethodError,
    SlideGraph,
    SlideFacts,
    SlideFact(String),
    Unknown,
    UnsupportedMethod,
}

fn matches(route: &[u8], names: &[&[u8]]) -> bool {
    names.iter().any(|name| route == *name)
}

fn valid_media_id(id: &[u8]) -> bool {
    id.len() == 38
        && id.starts_with(b"media-")
        && id[6..]
            .iter()
            .all(|ch| ch.is_ascii_digit() || (b'a'..=b'f').contains(ch))
}

fn images_job_item(route: &[u8]) -> Option<&[u8]> {
    let id = route.strip_prefix(b"/v1/images/jobs/")?;
    valid_media_id(id).then_some(id)
}

fn images_job_cancel(route: &[u8]) -> Option<&[u8]> {
    let rest = route.strip_prefix(b"/v1/images/jobs/")?;
    let id = rest.strip_suffix(b"/cancel")?;
    valid_media_id(id).then_some(id)
}

fn images_job_content(route: &[u8]) -> Option<(&[u8], usize)> {
    let rest = route.strip_prefix(b"/v1/images/jobs/")?;
    const MARKER: &[u8] = b"/content/";
    let at = rest
        .windows(MARKER.len())
        .position(|window| window == MARKER)?;
    let id = &rest[..at];
    if !valid_media_id(id) {
        return None;
    }
    let text = &rest[at + MARKER.len()..];
    if text.is_empty() {
        return None;
    }
    let index = std::str::from_utf8(text).ok()?.parse::<usize>().ok()?;
    Some((id, index))
}

pub fn classify(method: &[u8], raw_path: &[u8]) -> Route {
    let route = auth::route_path(raw_path);
    match method {
        b"GET" => classify_get(route, raw_path),
        b"POST" => classify_post(route, raw_path),
        b"DELETE" => classify_delete(route, raw_path),
        b"PUT" if auth::put_route(route) => Route::Rerank,
        _ => Route::UnsupportedMethod,
    }
}

fn classify_get(route: &[u8], raw_path: &[u8]) -> Route {
    if route.is_empty() || route == b"/health" {
        return Route::Health;
    }
    if route == b"/metrics" || route == b"/v1/metrics" {
        return Route::Metrics;
    }
    if route == b"/stats" {
        return Route::Stats;
    }
    if let Some((id, index)) = images_job_content(route) {
        return Route::ImagesJobContent {
            id: latin1_string(id),
            index,
        };
    }
    if let Some(id) = images_job_item(route) {
        return Route::ImagesJobStatus(latin1_string(id));
    }
    if video_route::looks_like(raw_path) {
        return match video_route::node(raw_path) {
            Some(node) => match node.kind {
                video_route::Kind::Status => Route::VideoStatus(latin1_string(node.id)),
                video_route::Kind::Content => Route::VideoContent(latin1_string(node.id)),
                video_route::Kind::Cancel => Route::VideoMethodError,
            },
            None => Route::VideoNotFound,
        };
    }
    if route == b"/api/tags" {
        return Route::ApiTags;
    }
    if route == b"/api/show" {
        return Route::ApiShow;
    }
    if route == b"/api/ps" {
        return Route::ApiPs;
    }
    if route == b"/api/version" {
        return Route::ApiVersion;
    }
    if let Some(id) = auth::model_id(route) {
        return Route::Model(latin1_string(id));
    }
    if route.ends_with(b"/models") {
        return Route::Models;
    }
    Route::Unknown
}

fn classify_post(route: &[u8], raw_path: &[u8]) -> Route {
    if video_route::creates(raw_path) {
        return Route::VideoCreate;
    }
    if video_route::looks_like(raw_path) {
        return match video_route::cancel_path(raw_path) {
            Some(id) => Route::VideoCancel(latin1_string(id)),
            None => Route::VideoNotFound,
        };
    }
    if let Some(id) = images_job_cancel(route) {
        return Route::ImagesJobCancel(latin1_string(id));
    }
    if route == b"/v1/images/jobs" {
        return Route::ImagesJobs;
    }
    if route.ends_with(b"/chat/completions") {
        return Route::ChatCompletions;
    }
    if route.ends_with(b"/completions") {
        return Route::Completions;
    }
    if route == b"/v1/embeddings" {
        return Route::Embeddings;
    }
    if matches(route, &[b"/rerank", b"/v1/rerank", b"/v2/rerank"]) {
        return Route::Rerank;
    }
    if matches(route, &[b"/responses", b"/v1/responses"]) {
        return Route::Responses;
    }
    if matches(route, &[b"/responses/input_tokens", b"/v1/responses/input_tokens"]) {
        return Route::ResponsesInputTokens;
    }
    if matches(route, &[b"/messages", b"/v1/messages"]) {
        return Route::Messages;
    }
    if matches(route, &[b"/messages/count_tokens", b"/v1/messages/count_tokens"]) {
        return Route::MessagesCountTokens;
    }
    if matches(route, &[b"/tokenize", b"/v1/tokenize"]) {
        return Route::Tokenize;
    }
    if matches(route, &[b"/detokenize", b"/v1/detokenize"]) {
        return Route::Detokenize;
    }
    if route == b"/v1/audio/speech" {
        return Route::AudioSpeech;
    }
    if route == b"/v1/audio/edit" {
        return Route::AudioEdit;
    }
    if route == b"/v1/audio/edit/align" {
        return Route::AudioEditAlign;
    }
    if route == b"/v1/images/generations" {
        return Route::ImagesGenerations;
    }
    if route.ends_with(b"/decisions") {
        return Route::Decisions;
    }
    if route.ends_with(b"/systemone") {
        return Route::SystemOne;
    }
    if matches(route, &[b"/ocr", b"/v1/ocr"]) {
        return Route::Ocr;
    }
    if matches(route, &[b"/score", b"/v1/score"]) {
        return Route::Score;
    }
    if matches(route, &[b"/apply-template", b"/v1/apply-template"]) {
        return Route::ApplyTemplate;
    }
    if route == b"/api/chat" {
        return Route::ApiChat;
    }
    if route == b"/api/generate" {
        return Route::ApiGenerate;
    }
    if route == b"/api/embed" {
        return Route::ApiEmbed;
    }
    if route == b"/api/embeddings" {
        return Route::ApiEmbeddings;
    }
    if route == b"/api/show" {
        return Route::ApiShow;
    }
    if route == b"/v1/switch" {
        return Route::Switch;
    }
    Route::Unknown
}

fn classify_delete(route: &[u8], raw_path: &[u8]) -> Route {
    if route == b"/v1/slide/graph" {
        return Route::SlideGraph;
    }
    if route == b"/v1/slide/facts" {
        return Route::SlideFacts;
    }
    if let Some(id) = route.strip_prefix(b"/v1/slide/fact/") {
        if !id.is_empty() {
            return Route::SlideFact(latin1_string(id));
        }
    }
    if video_route::looks_like(raw_path) {
        return match video_route::node(raw_path) {
            Some(node) if node.kind == video_route::Kind::Status => {
                Route::VideoDelete(latin1_string(node.id))
            }
            Some(_) => Route::VideoMethodError,
            None => Route::VideoNotFound,
        };
    }
    if let Some(id) = images_job_item(route) {
        return Route::ImagesJob(latin1_string(id));
    }
    Route::Unknown
}

fn obj(entries: Vec<(&[u8], Value)>) -> Value {
    let mut o = Object::new();
    for (key, value) in entries {
        o.insert(key.to_vec(), value);
    }
    Value::Object(o)
}

/// The API's own error shape: message, type, param and code, wrapped in `{"error": ...}`.
pub fn error_value(message: &str, kind: &str, code: &str) -> Value {
    let err = obj(vec![
        (b"message", Value::String(message.as_bytes().to_vec())),
        (b"type", Value::String(kind.as_bytes().to_vec())),
        (b"param", Value::Null),
        (b"code", Value::String(code.as_bytes().to_vec())),
    ]);
    obj(vec![(b"error", err)])
}

/// `json.dumps(payload)` sent as a JSON reply.
pub fn send_value(status: u16, value: &Value) -> Response {
    Response::json(status, tf_json::stringify(value, Options::default()))
}

pub fn error_body(message: &str, kind: &str, code: &str) -> Vec<u8> {
    tf_json::stringify(&error_value(message, kind, code), Options::default())
}

/// `routes.unknown`: `{"error": {"message": "unknown path <latin1 path>"}}`.
pub fn unknown_response(path: &[u8]) -> Response {
    let message = format!("unknown path {}", latin1_string(path));
    let quoted = tf_json::quote(message.as_bytes(), Options::default());
    let body = format!(
        "{{\"error\": {{\"message\": {}}}}}",
        String::from_utf8_lossy(&quoted)
    );
    Response::json(404, body.into_bytes())
}

/// `routes.zig` unsupported method: 501 with the HTML error page naming Python's `repr(method)`.
pub fn unsupported_method_response(method: &[u8]) -> Response {
    let message = format!("Unsupported method ({})", py_repr(method));
    crate::error_page(501, Some(&message), None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn get_routes_classify_health_models_metrics_and_videos() {
        assert_eq!(classify(b"GET", b"/"), Route::Health);
        assert_eq!(classify(b"GET", b"/health/"), Route::Health);
        assert_eq!(classify(b"GET", b"/v1/models"), Route::Models);
        assert_eq!(classify(b"GET", b"/models"), Route::Models);
        assert_eq!(
            classify(b"GET", b"/v1/models/my-model?x=1"),
            Route::Model("my-model".to_string())
        );
        assert_eq!(classify(b"GET", b"/foo/models"), Route::Models);
        assert_eq!(classify(b"GET", b"/metrics"), Route::Metrics);
        assert_eq!(classify(b"GET", b"/stats"), Route::Stats);
        assert_eq!(classify(b"GET", b"/api/tags"), Route::ApiTags);
        assert_eq!(classify(b"GET", b"/api/show"), Route::ApiShow);
        assert_eq!(classify(b"GET", b"/api/ps"), Route::ApiPs);
        assert_eq!(classify(b"GET", b"/api/version"), Route::ApiVersion);

        let id = "video_0123456789abcdef0123456789abcdef";
        assert_eq!(
            classify(b"GET", format!("/v1/videos/{id}").as_bytes()),
            Route::VideoStatus(id.to_string())
        );
        assert_eq!(
            classify(b"GET", format!("/v1/videos/{id}/content").as_bytes()),
            Route::VideoContent(id.to_string())
        );
        assert_eq!(
            classify(b"GET", format!("/v1/videos/{id}/cancel").as_bytes()),
            Route::VideoMethodError
        );
        assert_eq!(classify(b"GET", b"/v1/videos/bad"), Route::VideoNotFound);
        assert_eq!(classify(b"GET", b"/v1/videos"), Route::VideoNotFound);

        let media = "media-0123456789abcdef0123456789abcdef";
        assert_eq!(
            classify(b"GET", format!("/v1/images/jobs/{media}").as_bytes()),
            Route::ImagesJobStatus(media.to_string())
        );
        assert_eq!(
            classify(
                b"GET",
                format!("/v1/images/jobs/{media}/content/2").as_bytes()
            ),
            Route::ImagesJobContent {
                id: media.to_string(),
                index: 2
            }
        );
        assert_eq!(
            classify(b"GET", b"/v1/images/jobs/media-abc"),
            Route::Unknown
        );
        assert_eq!(classify(b"GET", b"/nope"), Route::Unknown);
    }

    #[test]
    fn post_put_and_delete_routes_cover_inference_media_and_switch() {
        assert_eq!(
            classify(b"POST", b"/v1/chat/completions"),
            Route::ChatCompletions
        );
        assert_eq!(
            classify(b"POST", b"/chat/completions?x=1"),
            Route::ChatCompletions
        );
        assert_eq!(
            classify(b"POST", b"/alternative/chat/completions"),
            Route::ChatCompletions
        );
        assert_eq!(classify(b"POST", b"/v1/completions"), Route::Completions);
        assert_eq!(classify(b"POST", b"/foo/completions"), Route::Completions);
        assert_eq!(classify(b"POST", b"/foo/decisions"), Route::Decisions);
        assert_eq!(classify(b"POST", b"/foo/systemone"), Route::SystemOne);
        assert_eq!(classify(b"POST", b"/v1/embeddings"), Route::Embeddings);
        assert_eq!(classify(b"POST", b"/v2/rerank"), Route::Rerank);
        assert_eq!(classify(b"PUT", b"/v1/rerank"), Route::Rerank);
        assert_eq!(classify(b"PUT", b"/v1/chat/completions"), Route::UnsupportedMethod);
        assert_eq!(classify(b"POST", b"/v1/responses"), Route::Responses);
        assert_eq!(
            classify(b"POST", b"/v1/responses/input_tokens"),
            Route::ResponsesInputTokens
        );
        assert_eq!(classify(b"POST", b"/v1/messages"), Route::Messages);
        assert_eq!(
            classify(b"POST", b"/v1/messages/count_tokens"),
            Route::MessagesCountTokens
        );
        assert_eq!(classify(b"POST", b"/v1/tokenize"), Route::Tokenize);
        assert_eq!(classify(b"POST", b"/v1/detokenize"), Route::Detokenize);
        assert_eq!(classify(b"POST", b"/v1/audio/speech"), Route::AudioSpeech);
        assert_eq!(classify(b"POST", b"/v1/audio/edit"), Route::AudioEdit);
        assert_eq!(
            classify(b"POST", b"/v1/audio/edit/align"),
            Route::AudioEditAlign
        );
        assert_eq!(
            classify(b"POST", b"/v1/images/generations"),
            Route::ImagesGenerations
        );
        assert_eq!(classify(b"POST", b"/v1/images/jobs"), Route::ImagesJobs);
        let media = "media-0123456789abcdef0123456789abcdef";
        assert_eq!(
            classify(
                b"POST",
                format!("/v1/images/jobs/{media}/cancel").as_bytes()
            ),
            Route::ImagesJobCancel(media.to_string())
        );
        assert_eq!(
            classify(b"POST", format!("/v1/images/jobs/{media}").as_bytes()),
            Route::Unknown
        );
        assert_eq!(
            classify(b"POST", b"/v1/images/jobs/abc"),
            Route::Unknown
        );
        assert_eq!(classify(b"POST", b"/v1/switch"), Route::Switch);
        assert_eq!(classify(b"POST", b"/api/chat"), Route::ApiChat);
        assert_eq!(classify(b"POST", b"/api/generate"), Route::ApiGenerate);
        assert_eq!(classify(b"POST", b"/api/embed"), Route::ApiEmbed);
        assert_eq!(classify(b"POST", b"/api/embeddings"), Route::ApiEmbeddings);
        assert_eq!(classify(b"POST", b"/api/show"), Route::ApiShow);
        assert_eq!(classify(b"PATCH", b"/v1/chat/completions"), Route::UnsupportedMethod);

        let id = "video_0123456789abcdef0123456789abcdef";
        assert_eq!(classify(b"POST", b"/v1/videos"), Route::VideoCreate);
        assert_eq!(
            classify(b"POST", format!("/v1/videos/{id}/cancel").as_bytes()),
            Route::VideoCancel(id.to_string())
        );
        assert_eq!(classify(b"POST", b"/v1/videos/bad"), Route::VideoNotFound);
        assert_eq!(
            classify(b"POST", format!("/v1/videos/{id}").as_bytes()),
            Route::VideoNotFound
        );
        assert_eq!(
            classify(b"POST", format!("/v1/videos/{id}/content").as_bytes()),
            Route::VideoNotFound
        );
        assert_eq!(
            classify(b"DELETE", format!("/v1/videos/{id}").as_bytes()),
            Route::VideoDelete(id.to_string())
        );
        assert_eq!(
            classify(b"DELETE", format!("/v1/videos/{id}/content").as_bytes()),
            Route::VideoMethodError
        );
        assert_eq!(
            classify(b"DELETE", format!("/v1/videos/{id}/cancel").as_bytes()),
            Route::VideoMethodError
        );
        assert_eq!(classify(b"DELETE", b"/v1/videos/bad"), Route::VideoNotFound);
        assert_eq!(classify(b"DELETE", b"/v1/videos"), Route::VideoNotFound);
        assert_eq!(
            classify(b"DELETE", format!("/v1/images/jobs/{media}").as_bytes()),
            Route::ImagesJob(media.to_string())
        );
        assert_eq!(
            classify(b"DELETE", b"/v1/images/jobs/media-abc"),
            Route::Unknown
        );
        assert_eq!(
            classify(
                b"DELETE",
                format!("/v1/images/jobs/{media}/cancel").as_bytes()
            ),
            Route::Unknown
        );
        assert_eq!(
            classify(
                b"DELETE",
                format!("/v1/images/jobs/{media}/content/0").as_bytes()
            ),
            Route::Unknown
        );
        assert_eq!(classify(b"DELETE", b"/v1/slide/graph"), Route::SlideGraph);
        assert_eq!(classify(b"DELETE", b"/v1/slide/facts"), Route::SlideFacts);
        assert_eq!(
            classify(b"DELETE", b"/v1/slide/fact/2"),
            Route::SlideFact("2".to_string())
        );
    }

    #[test]
    fn error_values_and_unknown_paths_match_the_api_shape() {
        let body = String::from_utf8(error_body("bad request", "invalid_request_error", "bad")).unwrap();
        assert_eq!(
            body,
            "{\"error\": {\"message\": \"bad request\", \"type\": \"invalid_request_error\", \"param\": null, \"code\": \"bad\"}}"
        );
        let response = unknown_response(b"/nope");
        assert_eq!(response.status, 404);
        assert_eq!(response.header("Content-Type"), Some("application/json"));
        assert_eq!(
            String::from_utf8(response.body).unwrap(),
            "{\"error\": {\"message\": \"unknown path /nope\"}}"
        );
        let sent = send_value(200, &error_value("x", "y", "z"));
        assert_eq!(sent.status, 200);
        assert_eq!(sent.header("Content-Type"), Some("application/json"));

        let unsupported = unsupported_method_response(b"PATCH");
        assert_eq!(unsupported.status, 501);
        assert_eq!(
            unsupported.header("Content-Type"),
            Some("text/html;charset=utf-8")
        );
        assert_eq!(unsupported.header("Connection"), Some("close"));
        let body = String::from_utf8(unsupported.body).unwrap();
        assert!(body.contains("Unsupported method ('PATCH')"));
    }
}
