//! Minimal HTTP/1.1 server transport over the pure request parser in `tf_engine_host::http_conn`.
//! Keeps the Python server's head/body framing rules and keep-alive semantics; handlers are pluggable.

use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

// Domains.
pub mod api;
pub mod auth;
pub mod openai;

// The crate-root paths the rest of the workspace imports.
pub use api::api_server;
pub use api::backend;
pub use api::clock;
pub use api::errors;
pub use api::loop_stop;
pub use api::metrics;
pub use api::router;
pub use api::sse;
pub use api::status;
pub use api::status_routes;
pub use api::token_routes;
pub use auth::auth_gate;
pub use auth::identity;
pub use auth::key_store;
pub use openai::cached_tokens;
pub use openai::chat_delta;
pub use openai::chat_input;
pub use openai::choices;
pub use openai::chunk_plan;
pub use openai::completion_echo;
pub use openai::deepseek_schema;
pub use openai::fields;
pub use openai::gguf_refusal;
pub use openai::grammar_budget;
pub use openai::grammar_pure;
pub use openai::json_body;
pub use openai::openai_fields;
pub use openai::openai_plan;
pub use openai::prompt_budget;
pub use openai::py_str;
pub use openai::schema_normalize;
pub use openai::structural_tag;
pub use openai::thinking;
pub use openai::tokens;
pub use openai::tool_specs;
pub use openai::vision_markers;


use tf_engine_host::http_conn::{
    self, BodyPlan, BodyRefusal, HeadRefusal, RequestHead, BODY_LIMIT, METADATA_LIMIT, MAX_LINE,
};

pub const READ_TIMEOUT: Duration = Duration::from_secs(120);
pub const WRITE_TIMEOUT: Duration = Duration::from_secs(300);

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    pub head: RequestHead,
    pub body: Vec<u8>,
}

impl Request {
    pub fn method(&self) -> &[u8] {
        &self.head.method
    }

    pub fn path(&self) -> &[u8] {
        &self.head.path
    }

    pub fn version(&self) -> &str {
        &self.head.version
    }

    pub fn header(&self, name: &str) -> Option<&[u8]> {
        self.head.header(name)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Response {
    pub status: u16,
    /// Optional status-line phrase; None uses `http_conn::reason(status)`.
    pub status_text: Option<String>,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl Response {
    pub fn new(status: u16, body: impl Into<Vec<u8>>) -> Self {
        Self {
            status,
            status_text: None,
            headers: Vec::new(),
            body: body.into(),
        }
    }

    pub fn json(status: u16, body: impl Into<Vec<u8>>) -> Self {
        Self::new(status, body).with_header("Content-Type", "application/json")
    }

    pub fn text(status: u16, body: impl Into<Vec<u8>>) -> Self {
        Self::new(status, body).with_header("Content-Type", "text/plain; charset=utf-8")
    }

    pub fn with_header(mut self, name: &str, value: &str) -> Self {
        self.headers.push((name.to_string(), value.to_string()));
        self
    }

    pub fn with_status_text(mut self, phrase: &str) -> Self {
        self.status_text = Some(phrase.to_string());
        self
    }

    pub fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(n, _)| n.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }
}

fn error_response(code: u16, message: Option<&str>, explain: Option<&str>) -> Response {
    let msg = message.unwrap_or_else(|| http_conn::reason(code));
    let explain = explain.unwrap_or_else(|| http_conn::description(code));
    let page = format!(
        "<!DOCTYPE HTML>\n<html lang=\"en\">\n    <head>\n        <meta charset=\"utf-8\">\n        <style type=\"text/css\">\n            :root {{\n                color-scheme: light dark;\n            }}\n        </style>\n        <title>Error response</title>\n    </head>\n    <body>\n        <h1>Error response</h1>\n        <p>Error code: {code}</p>\n        <p>Message: {}.</p>\n        <p>Error code explanation: {code} - {}.</p>\n    </body>\n</html>\n",
        http_conn::html_escape(msg),
        http_conn::html_escape(explain)
    );
    Response::new(code, page.into_bytes())
        .with_status_text(msg)
        .with_header("Content-Type", "text/html;charset=utf-8")
        .with_header("Connection", "close")
}

/// The server's HTML error page, as `http_conn.sendError` writes it.
pub fn error_page(code: u16, message: Option<&str>, explain: Option<&str>) -> Response {
    error_response(code, message, explain)
}

fn refusal_response(refusal: &HeadRefusal) -> Response {
    error_response(
        refusal.code,
        refusal.message.as_deref(),
        refusal.explain.as_deref(),
    )
}

fn is_ws(b: u8) -> bool {
    matches!(
        b,
        b' ' | b'\t'
            | b'\n'
            | b'\r'
            | 0x0b
            | 0x0c
            | 0x1c
            | 0x1d
            | 0x1e
            | 0x1f
            | 0x85
            | 0xa0
    )
}

fn token_count(line: &[u8]) -> usize {
    let mut count = 0;
    let mut i = 0;
    while i < line.len() {
        while i < line.len() && is_ws(line[i]) {
            i += 1;
        }
        let start = i;
        while i < line.len() && !is_ws(line[i]) {
            i += 1;
        }
        if i > start {
            count += 1;
        }
    }
    count
}

fn trim_end_http_ws(mut s: &[u8]) -> &[u8] {
    while let Some((&b, r)) = s.split_last() {
        if b == b' ' || b == b'\t' {
            s = r;
        } else {
            break;
        }
    }
    s
}

fn trailer_name(line: &[u8]) -> bool {
    let mut i = 0;
    while i < line.len() {
        let ch = line[i];
        if !(ch.is_ascii_alphanumeric() || b"!#$%&'*+.^_`|~-".contains(&ch)) {
            break;
        }
        i += 1;
    }
    i > 0 && i < line.len() && line[i] == b':'
}

struct ConnIo<S> {
    stream: S,
    pending: Vec<u8>,
}

impl<S: Read + Write> ConnIo<S> {
    fn new(stream: S) -> Self {
        Self {
            stream,
            pending: Vec::new(),
        }
    }

    fn read_more(&mut self) -> io::Result<usize> {
        let mut buf = [0u8; 8192];
        let n = self.stream.read(&mut buf)?;
        if n > 0 {
            self.pending.extend_from_slice(&buf[..n]);
        }
        Ok(n)
    }

    /// Reads one line up to `max_line` bytes (Zig `readLine(max_line + 1)`); a longer line is cut at
    /// `max_line + 1` so the parser returns 414/431 without waiting for a newline.
    fn read_line_max(&mut self, max_line: usize) -> io::Result<Vec<u8>> {
        let cap = max_line + 1;
        loop {
            if let Some(pos) = self.pending.iter().position(|&b| b == b'\n') {
                let len = pos + 1;
                let take = len.min(cap);
                return Ok(self.pending.drain(..take).collect());
            }
            if self.pending.len() >= cap {
                return Ok(self.pending.drain(..cap).collect());
            }
            if self.read_more()? == 0 {
                return Ok(std::mem::take(&mut self.pending));
            }
        }
    }

    /// Reads one request head line-by-line, leaving any following body bytes pending.
    fn read_head(&mut self) -> io::Result<Vec<u8>> {
        let mut head = self.read_line_max(MAX_LINE)?;
        if head.is_empty()
            || head.len() > MAX_LINE
            || head.iter().all(|&b| is_ws(b))
            || token_count(&head) == 2
        {
            return Ok(head);
        }
        let mut header_lines = 0usize;
        loop {
            let line = self.read_line_max(MAX_LINE)?;
            if line.len() > MAX_LINE
                || line.is_empty()
                || !line.ends_with(b"\r\n")
                || header_lines > http_conn::MAX_HEADERS
            {
                head.extend_from_slice(&line);
                return Ok(head);
            }
            header_lines += 1;
            let blank = line == b"\r\n";
            head.extend_from_slice(&line);
            if blank {
                return Ok(head);
            }
        }
    }

    fn read_line_limited(&mut self, limit: usize) -> io::Result<Option<Vec<u8>>> {
        loop {
            if let Some(pos) = self.pending.iter().position(|&b| b == b'\n') {
                let len = pos + 1;
                if len > limit {
                    return Ok(None);
                }
                return Ok(Some(self.pending.drain(..len).collect()));
            }
            if self.pending.len() > limit {
                return Ok(None);
            }
            if self.read_more()? == 0 {
                return Ok(None);
            }
        }
    }

    fn read_exact_bytes(&mut self, n: usize) -> io::Result<Option<Vec<u8>>> {
        while self.pending.len() < n {
            if self.read_more()? == 0 {
                return Ok(None);
            }
        }
        Ok(Some(self.pending.drain(..n).collect()))
    }

    fn read_body(
        &mut self,
        head: &RequestHead,
        max: usize,
    ) -> io::Result<Result<Vec<u8>, BodyRefusal>> {
        let plan = match http_conn::plan_body(&head.headers, &head.version, max) {
            Ok(p) => p,
            Err(e) => return Ok(Err(e)),
        };
        match plan {
            BodyPlan::Empty => Ok(Ok(Vec::new())),
            BodyPlan::Fixed(size) => {
                let Some(bytes) = self.read_exact_bytes(size as usize)? else {
                    return Ok(Err(BodyRefusal {
                        message: "incomplete request body".to_string(),
                    }));
                };
                Ok(http_conn::parse_body(
                    &head.headers,
                    &head.version,
                    &bytes,
                    max,
                ))
            }
            BodyPlan::Chunked => match self.read_chunked_wire(max)? {
                Ok(wire) => Ok(http_conn::parse_body(
                    &head.headers,
                    &head.version,
                    &wire,
                    max,
                )),
                Err(e) => Ok(Err(e)),
            },
        }
    }

    fn read_chunked_wire(
        &mut self,
        max: usize,
    ) -> io::Result<Result<Vec<u8>, BodyRefusal>> {
        let mut wire = Vec::new();
        let mut framing = 0usize;
        let mut body_len: u64 = 0;
        loop {
            let Some(line) = self.read_line_limited(METADATA_LIMIT + 1)? else {
                return Ok(Err(BodyRefusal {
                    message: "invalid or oversized chunked request framing".to_string(),
                }));
            };
            if line.len() > METADATA_LIMIT || !line.ends_with(b"\r\n") {
                return Ok(Err(BodyRefusal {
                    message: "invalid or oversized chunked request framing".to_string(),
                }));
            }
            wire.extend_from_slice(&line);
            let head = &line[..line.len() - 2];
            framing += head.len() + 2;
            if framing > METADATA_LIMIT {
                return Ok(Err(BodyRefusal {
                    message: "chunk metadata exceeds the request framing limit".to_string(),
                }));
            }
            let size_text = match head.iter().position(|&b| b == b';') {
                Some(i) => trim_end_http_ws(&head[..i]),
                None => head,
            };
            if size_text.is_empty() || !size_text.iter().all(u8::is_ascii_hexdigit) {
                return Ok(Err(BodyRefusal {
                    message: "invalid chunk size".to_string(),
                }));
            }
            let size = std::str::from_utf8(size_text)
                .ok()
                .and_then(|s| u64::from_str_radix(s, 16).ok())
                .unwrap_or(u64::MAX);
            if size > max as u64 || body_len.saturating_add(size) > max as u64 {
                return Ok(Err(BodyRefusal {
                    message: http_conn::body_limit_message(max),
                }));
            }
            if size == 0 {
                loop {
                    let Some(trailer_line) = self.read_line_limited(METADATA_LIMIT + 1)? else {
                        return Ok(Err(BodyRefusal {
                            message: "invalid or oversized chunked request framing".to_string(),
                        }));
                    };
                    if trailer_line.len() > METADATA_LIMIT || !trailer_line.ends_with(b"\r\n") {
                        return Ok(Err(BodyRefusal {
                            message: "invalid or oversized chunked request framing".to_string(),
                        }));
                    }
                    wire.extend_from_slice(&trailer_line);
                    let trailer = &trailer_line[..trailer_line.len() - 2];
                    framing += trailer.len() + 2;
                    if framing > METADATA_LIMIT
                        || (!trailer.is_empty() && !trailer_name(trailer))
                    {
                        return Ok(Err(BodyRefusal {
                            message: "invalid or oversized request trailers".to_string(),
                        }));
                    }
                    if trailer.is_empty() {
                        return Ok(Ok(wire));
                    }
                }
            }
            body_len += size;
            let Some(data) = self.read_exact_bytes(size as usize)? else {
                return Ok(Err(BodyRefusal {
                    message: "incomplete request body".to_string(),
                }));
            };
            wire.extend_from_slice(&data);
            let Some(crlf) = self.read_exact_bytes(2)? else {
                return Ok(Err(BodyRefusal {
                    message: "incomplete request body".to_string(),
                }));
            };
            if crlf != b"\r\n" {
                return Ok(Err(BodyRefusal {
                    message: "invalid chunk terminator".to_string(),
                }));
            }
            wire.extend_from_slice(&crlf);
            framing += 2;
            if framing > METADATA_LIMIT {
                return Ok(Err(BodyRefusal {
                    message: "chunk metadata exceeds the request framing limit".to_string(),
                }));
            }
        }
    }
}

fn write_response<S: Write>(
    stream: &mut S,
    version: &str,
    method: &[u8],
    response: &Response,
    close: bool,
) -> io::Result<()> {
    if version == "HTTP/0.9" {
        if method != b"HEAD" {
            stream.write_all(&response.body)?;
        }
        return stream.flush();
    }
    let phrase = response
        .status_text
        .as_deref()
        .unwrap_or_else(|| http_conn::reason(response.status));
    let mut out = Vec::with_capacity(256 + response.body.len());
    out.extend_from_slice(format!("HTTP/1.1 {} {}\r\n", response.status, phrase).as_bytes());
    out.extend_from_slice(b"Server: TensorFold\r\n");
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    out.extend_from_slice(format!("Date: {}\r\n", http_conn::http_date(now)).as_bytes());
    for (name, value) in &response.headers {
        if name.eq_ignore_ascii_case("Content-Length") {
            continue;
        }
        if name.eq_ignore_ascii_case("Connection")
            && (value.eq_ignore_ascii_case("close")
                || value.eq_ignore_ascii_case("keep-alive"))
        {
            continue;
        }
        out.extend_from_slice(format!("{name}: {value}\r\n").as_bytes());
    }
    out.extend_from_slice(format!("Content-Length: {}\r\n", response.body.len()).as_bytes());
    if close {
        out.extend_from_slice(b"Connection: close\r\n");
    } else if version == "HTTP/1.0" {
        out.extend_from_slice(b"Connection: keep-alive\r\n");
    }
    out.extend_from_slice(b"\r\n");
    if method != b"HEAD" {
        out.extend_from_slice(&response.body);
    }
    stream.write_all(&out)?;
    stream.flush()
}

/// Writes an HTTP/1.1 head for a streaming body: no Content-Length and `Connection: close`; the
/// caller writes the body frames and the connection closes when its handler returns `None`.
pub(crate) fn write_stream_head<S: Write + ?Sized>(
    stream: &mut S,
    status: u16,
    headers: &[(&str, &str)],
) -> io::Result<()> {
    let mut out = Vec::with_capacity(256);
    out.extend_from_slice(
        format!("HTTP/1.1 {} {}\r\n", status, http_conn::reason(status)).as_bytes(),
    );
    out.extend_from_slice(b"Server: TensorFold\r\n");
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0);
    out.extend_from_slice(format!("Date: {}\r\n", http_conn::http_date(now)).as_bytes());
    for (name, value) in headers {
        out.extend_from_slice(format!("{name}: {value}\r\n").as_bytes());
    }
    out.extend_from_slice(b"\r\n");
    stream.write_all(&out)?;
    stream.flush()
}

/// Serves one connection until close or EOF, handing the handler the connection's writer: a
/// streaming route writes its own head and frames there and returns `None` (the connection then
/// closes); `Some(response)` is written as an ordinary response. Generic over the stream so tests
/// can drive it in memory.
pub fn serve_connection_with<S, F>(stream: S, handler: &mut F) -> io::Result<()>
where
    S: Read + Write,
    F: FnMut(Request, &mut S) -> io::Result<Option<Response>>,
{
    let mut conn = ConnIo::new(stream);
    loop {
        let head_bytes = conn.read_head()?;
        if head_bytes.is_empty() {
            return Ok(());
        }
        let head = match http_conn::parse_request_head(&head_bytes) {
            Ok(Some(head)) => head,
            Ok(None) => return Ok(()),
            Err(refusal) => {
                let resp = refusal_response(&refusal);
                let (method, version) = refusal_framing(&head_bytes, refusal.code);
                write_response(&mut conn.stream, &version, &method, &resp, true)?;
                return Ok(());
            }
        };
        let body = match conn.read_body(&head, BODY_LIMIT)? {
            Ok(body) => body,
            Err(refusal) => {
                let resp = error_response(400, Some(&refusal.message), None);
                write_response(&mut conn.stream, &head.version, &head.method, &resp, true)?;
                return Ok(());
            }
        };

        let version = head.version.clone();
        let method = head.method.clone();
        let mut close = head.close || version == "HTTP/0.9";
        let request = Request { head, body };
        let outcome = handler(request, &mut conn.stream)?;
        let Some(response) = outcome else {
            return Ok(());
        };
        for (name, value) in &response.headers {
            if !name.eq_ignore_ascii_case("Connection") {
                continue;
            }
            if value.eq_ignore_ascii_case("close") {
                close = true;
            } else if value.eq_ignore_ascii_case("keep-alive") {
                close = false;
            }
        }
        write_response(&mut conn.stream, &version, &method, &response, close)?;
        if close {
            return Ok(());
        }
    }
}

/// Serves one connection until close or EOF. Generic over the stream so tests can drive it in memory.
pub fn serve_connection<S: Read + Write, F: FnMut(Request) -> Response>(
    stream: S,
    handler: &mut F,
) -> io::Result<()> {
    serve_connection_with(stream, &mut |request, _out: &mut S| Ok(Some(handler(request))))
}

/// Accepts connections and serves each on its own thread.
pub fn serve<F>(listener: TcpListener, handler: F) -> io::Result<()>
where
    F: Fn(Request) -> Response + Send + Sync + 'static,
{
    let handler = Arc::new(handler);
    for stream in listener.incoming() {
        let stream: TcpStream = match stream {
            Ok(stream) => stream,
            Err(e) => {
                eprintln!("tf-server: accept error: {e}");
                std::thread::sleep(Duration::from_millis(10));
                continue;
            }
        };
        let _ = stream.set_nodelay(true);
        let _ = stream.set_read_timeout(Some(READ_TIMEOUT));
        let _ = stream.set_write_timeout(Some(WRITE_TIMEOUT));
        let handler = Arc::clone(&handler);
        std::thread::spawn(move || {
            let mut stream = stream;
            let mut h = |req| handler(req);
            if let Err(e) = serve_connection(&mut stream, &mut h) {
                eprintln!("tf-server: connection error: {e}");
            }
        });
    }
    Ok(())
}

/// Recovers the method and version the parser saw before a head refusal, so HEAD bodies and HTTP/0.9
/// body-only errors follow the reference.
fn refusal_framing(head_bytes: &[u8], code: u16) -> (Vec<u8>, String) {
    if code == 414 {
        return (b"GET".to_vec(), "HTTP/1.1".to_string());
    }
    let first_end = head_bytes
        .iter()
        .position(|&b| b == b'\n')
        .map(|i| i + 1)
        .unwrap_or(head_bytes.len());
    let line = &head_bytes[..first_end];
    let line = line.strip_suffix(b"\n").unwrap_or(line);
    let line = line.strip_suffix(b"\r").unwrap_or(line);
    let tokens = split_tokens(line);
    let method = tokens
        .first()
        .map(|t| t.to_vec())
        .unwrap_or_else(|| b"GET".to_vec());
    let version = if tokens.len() == 2 {
        "HTTP/0.9".to_string()
    } else if tokens.len() >= 3 {
        let last = tokens[tokens.len() - 1];
        match http_conn::parse_version(last) {
            Some((major, _)) if major <= 1 => String::from_utf8_lossy(last).into_owned(),
            _ => "HTTP/0.9".to_string(),
        }
    } else {
        "HTTP/0.9".to_string()
    };
    (method, version)
}

fn split_tokens(line: &[u8]) -> Vec<&[u8]> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < line.len() {
        while i < line.len() && is_ws(line[i]) {
            i += 1;
        }
        let start = i;
        while i < line.len() && !is_ws(line[i]) {
            i += 1;
        }
        if i > start {
            out.push(&line[start..i]);
        }
    }
    out
}

/// A small in-memory stream for transport tests.
#[cfg(test)]
struct TestStream {
    input: Vec<u8>,
    pos: usize,
    output: Vec<u8>,
}

#[cfg(test)]
impl Read for TestStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = (self.input.len() - self.pos).min(buf.len());
        buf[..n].copy_from_slice(&self.input[self.pos..self.pos + n]);
        self.pos += n;
        Ok(n)
    }
}

#[cfg(test)]
impl Write for TestStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.output.extend_from_slice(buf);
        Ok(buf.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(input: &[u8], mut handler: impl FnMut(Request) -> Response) -> Vec<u8> {
        let mut stream = TestStream {
            input: input.to_vec(),
            pos: 0,
            output: Vec::new(),
        };
        serve_connection(&mut stream, &mut handler).unwrap();
        stream.output
    }

    fn body_of(output: &[u8]) -> &[u8] {
        let i = output.windows(4).position(|w| w == b"\r\n\r\n").unwrap();
        &output[i + 4..]
    }

    #[test]
    fn get_json_and_keep_alive_handle_pipelined_requests() {
        let input = b"GET /health HTTP/1.1\r\nHost: x\r\n\r\nGET /two HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n";
        let output = run(input, |req| {
            Response::json(200, format!("{{\"path\":\"{}\"}}", String::from_utf8_lossy(req.path())))
        });
        let text = String::from_utf8_lossy(&output);
        assert_eq!(text.matches("HTTP/1.1 200 OK").count(), 2);
        assert_eq!(text.matches("Content-Type: application/json").count(), 2);
        assert!(text.contains("{\"path\":\"/health\"}"));
        assert!(text.contains("{\"path\":\"/two\"}"));
        assert!(text.contains("Connection: close"));
        assert!(text.contains("Server: TensorFold"));
        assert!(text.contains("Date: "));
        assert!(text.contains("Content-Length: 18"));
    }

    #[test]
    fn fixed_and_chunked_request_bodies_reach_the_handler_decoded() {
        let fixed = run(
            b"POST /echo HTTP/1.1\r\nContent-Length: 5\r\n\r\nhello",
            |req| Response::text(200, req.body),
        );
        assert_eq!(body_of(&fixed), b"hello");
        assert!(String::from_utf8_lossy(&fixed).contains("HTTP/1.1 200 OK"));

        let chunked = run(
            b"POST /echo HTTP/1.1\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n0\r\n\r\n",
            |req| Response::text(200, req.body),
        );
        assert_eq!(body_of(&chunked), b"hello");
    }

    #[test]
    fn head_requests_keep_content_length_but_write_no_body() {
        let output = run(b"HEAD /x HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n", |_| {
            Response::text(200, "abc")
        });
        let text = String::from_utf8_lossy(&output);
        assert!(text.contains("Content-Length: 3"));
        assert!(text.ends_with("\r\n\r\n"));
    }

    #[test]
    fn malformed_heads_and_bodies_get_error_pages_and_close() {
        let bad_head = run(b"GET /x HTTP/1.1\r\n Host: x\r\n\r\n", |_| {
            panic!("handler must not run")
        });
        let text = String::from_utf8_lossy(&bad_head);
        assert!(text.starts_with("HTTP/1.1 400 Malformed HTTP headers\r\n"));
        assert!(text.contains("Connection: close"));
        assert!(text.contains("<p>Error code: 400</p>"));

        let bad_body = run(
            b"POST /x HTTP/1.1\r\nContent-Length: 5\r\nTransfer-Encoding: chunked\r\n\r\n0\r\n\r\n",
            |_| panic!("handler must not run"),
        );
        let text = String::from_utf8_lossy(&bad_body);
        assert!(text.starts_with("HTTP/1.1 400 "));
        assert!(text.contains("Content-Length and Transfer-Encoding cannot be combined"));
        assert!(text.contains("Connection: close"));
    }

    #[test]
    fn http_09_writes_only_the_body_and_closes() {
        let output = run(b"GET /old\r\n", |req| {
            assert_eq!(req.version(), "HTTP/0.9");
            assert_eq!(req.path(), b"/old");
            Response::text(200, "ok")
        });
        assert_eq!(output, b"ok");
    }

    #[test]
    fn bare_lf_malformed_heads_and_oversized_request_lines_do_not_hang() {
        let bad = run(b"GET /x HTTP/1.1\r\nHost: a\n\r\n", |_| panic!("no handler"));
        let text = String::from_utf8_lossy(&bad);
        assert!(text.starts_with("HTTP/1.1 400 Incomplete or malformed request headers\r\n"));
        assert!(text.contains("Connection: close"));

        let mut huge = Vec::from(&b"GET /"[..]);
        huge.extend(std::iter::repeat(b'a').take(70_000));
        huge.extend_from_slice(b" HTTP/1.1\r\n");
        let resp = run(&huge, |_| panic!("no handler"));
        assert!(String::from_utf8_lossy(&resp).starts_with("HTTP/1.1 414 URI Too Long\r\n"));
    }

    #[test]
    fn refusals_keep_head_method_and_http09_body_only_framing() {
        let head = run(
            b"HEAD /x HTTP/1.1\r\n Host: x\r\n\r\n",
            |_| panic!("no handler"),
        );
        let text = String::from_utf8_lossy(&head);
        assert!(text.starts_with("HTTP/1.1 400 Malformed HTTP headers\r\n"));
        assert!(text.ends_with("\r\n\r\n"));
        assert!(text.contains("Content-Length: "));

        let old = run(b"POST /x\r\n", |_| panic!("no handler"));
        assert!(old.starts_with(b"<!DOCTYPE HTML>"));
        assert!(!String::from_utf8_lossy(&old).contains("HTTP/1.1"));
    }

    #[test]
    fn large_heads_within_per_line_limits_are_accepted() {
        let mut input = Vec::from(&b"GET /big HTTP/1.1\r\n"[..]);
        for name in ["X-A", "X-B", "X-C"] {
            input.extend_from_slice(name.as_bytes());
            input.extend_from_slice(b": ");
            input.extend(std::iter::repeat(b'v').take(50_000));
            input.extend_from_slice(b"\r\n");
        }
        input.extend_from_slice(b"\r\n");
        let output = run(&input, |_| Response::text(200, "ok"));
        assert!(String::from_utf8_lossy(&output).starts_with("HTTP/1.1 200 OK\r\n"));
    }

    #[test]
    fn non_close_connection_headers_are_forwarded() {
        let output = run(
            b"GET /upgrade HTTP/1.1\r\nConnection: close\r\n\r\n",
            |_| Response::text(200, "x").with_header("Connection", "Upgrade"),
        );
        let text = String::from_utf8_lossy(&output);
        assert!(text.contains("Connection: Upgrade"));
        assert!(text.contains("Connection: close"));
    }

    #[test]
    fn response_connection_header_overrides_the_request_close_rule() {
        let output = run(
            b"GET /x HTTP/1.0\r\n\r\nGET /y HTTP/1.0\r\n\r\n",
            |req| {
                if req.path() == b"/x" {
                    Response::text(200, "x").with_header("Connection", "keep-alive")
                } else {
                    Response::text(200, "y").with_header("Connection", "close")
                }
            },
        );
        let text = String::from_utf8_lossy(&output);
        assert_eq!(text.matches("HTTP/1.1 200 OK").count(), 2);
        assert!(text.contains("Connection: keep-alive"));
        assert!(text.contains("Connection: close"));
    }
}

/// The crate's single error type: every module error converts into it.
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error(transparent)]
    ScopeParse(#[from] auth::ScopeParseError),
    #[error(transparent)]
    KeyStore(#[from] key_store::KeyStoreError),
    #[error(transparent)]
    Tokenize(#[from] token_routes::TokenizeError),
}

