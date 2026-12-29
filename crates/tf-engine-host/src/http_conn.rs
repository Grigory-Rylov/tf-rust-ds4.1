//! Bounded HTTP/1.1 request head and body parsing, as the Python server and `http_conn.zig`/`http_body.zig` refuse them.
//! Pure in-memory slice; socket transport is layered on top.

use std::fmt;

pub const MAX_LINE: usize = 65536;
pub const MAX_HEADERS: usize = 100;
pub const BODY_LIMIT: usize = 32 * 1024 * 1024;
pub const UNREAD_BODY_LIMIT: usize = 64 * 1024;
pub const METADATA_LIMIT: usize = 65536;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Header {
    pub name: String,
    pub value: Vec<u8>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestHead {
    pub method: Vec<u8>,
    pub path: Vec<u8>,
    pub version: String,
    pub headers: Vec<Header>,
    pub close: bool,
}

impl RequestHead {
    /// Python's `headers.get(name)`: the first value, any case.
    pub fn header(&self, name: &str) -> Option<&[u8]> {
        self.headers
            .iter()
            .find(|h| h.name.eq_ignore_ascii_case(name))
            .map(|h| h.value.as_slice())
    }

    pub fn header_count(&self, name: &str) -> usize {
        self.headers
            .iter()
            .filter(|h| h.name.eq_ignore_ascii_case(name))
            .count()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HeadRefusal {
    pub code: u16,
    pub message: Option<String>,
    pub explain: Option<String>,
}

impl fmt::Display for HeadRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let phrase = self
            .message
            .as_deref()
            .unwrap_or_else(|| reason(self.code));
        write!(f, "{} {}", self.code, phrase)
    }
}

impl std::error::Error for HeadRefusal {}

fn refusal(
    code: u16,
    message: Option<String>,
    explain: Option<String>,
) -> HeadRefusal {
    HeadRefusal {
        code,
        message,
        explain,
    }
}

/// Bytes read as ISO-8859-1, re-encoded as UTF-8 (Python decodes request lines so).
pub fn latin1_string(bytes: &[u8]) -> String {
    bytes.iter().map(|&b| char::from(b)).collect()
}

/// Python's `repr` of a latin-1 decoded string.
pub fn py_repr(bytes: &[u8]) -> String {
    let single = bytes.contains(&b'\'');
    let double = bytes.contains(&b'"');
    let q = if single && !double { '"' } else { '\'' };
    let mut out = String::new();
    out.push(q);
    for &b in bytes {
        match b {
            b'\\' => out.push_str("\\\\"),
            b'\t' => out.push_str("\\t"),
            b'\n' => out.push_str("\\n"),
            b'\r' => out.push_str("\\r"),
            _ if b as char == q => {
                out.push('\\');
                out.push(b as char);
            }
            _ if b < 0x20 || (0x7f..=0xa0).contains(&b) || b == 0xad => {
                out.push_str(&format!("\\x{b:02x}"));
            }
            _ if b >= 0x80 => out.push(char::from(b)),
            _ => out.push(b as char),
        }
    }
    out.push(q);
    out
}

pub fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(ch),
        }
    }
    out
}

pub fn parse_version(v: &[u8]) -> Option<(u64, u64)> {
    let rest = v.strip_prefix(b"HTTP/")?;
    let mut parts = rest.split(|&b| b == b'.');
    let major = parts.next()?;
    let minor = parts.next()?;
    if parts.next().is_some() {
        return None;
    }
    let parse = |part: &[u8]| -> Option<u64> {
        if part.is_empty() || part.len() > 10 || !part.iter().all(u8::is_ascii_digit) {
            return None;
        }
        std::str::from_utf8(part).ok()?.parse().ok()
    };
    Some((parse(major)?, parse(minor)?))
}

pub fn reason(code: u16) -> &'static str {
    match code {
        100 => "Continue",
        101 => "Switching Protocols",
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        414 => "URI Too Long",
        429 => "Too Many Requests",
        422 => "Unprocessable Entity",
        426 => "Upgrade Required",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        501 => "Not Implemented",
        503 => "Service Unavailable",
        505 => "HTTP Version Not Supported",
        _ => "",
    }
}

pub fn description(code: u16) -> &'static str {
    match code {
        400 => "Bad request syntax or unsupported method",
        404 => "Nothing matches the given URI",
        414 => "URI is too long",
        431 => "The server is unwilling to process the request because its header fields are too large",
        501 => "Server does not support this operation",
        505 => "Cannot fulfill request",
        _ => "",
    }
}

/// RFC 1123 date in GMT, as `email.utils.formatdate(usegmt=True)`.
pub fn http_date(epoch_secs: i64) -> String {
    let secs = epoch_secs.max(0);
    let days = secs / 86400;
    let sod = secs % 86400;
    let (year, month, day) = civil_from_days(days);
    const DAYS: [&str; 7] = ["Thu", "Fri", "Sat", "Sun", "Mon", "Tue", "Wed"];
    const MONTHS: [&str; 12] = [
        "Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    ];
    let weekday = DAYS[(days.rem_euclid(7)) as usize];
    format!(
        "{weekday}, {day:02} {} {year} {:02}:{:02}:{:02} GMT",
        MONTHS[(month - 1) as usize],
        sod / 3600,
        (sod % 3600) / 60,
        sod % 60
    )
}

fn civil_from_days(z: i64) -> (i64, i64, i64) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let mut y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    y += i64::from(m <= 2);
    (y, m, d)
}

fn is_token_char(ch: u8) -> bool {
    ch.is_ascii_alphanumeric() || b"!#$%&'*+-.^_`|~".contains(&ch)
}

fn header_name(name: &[u8]) -> bool {
    !name.is_empty() && name.iter().all(|&ch| is_token_char(ch))
}

fn header_value(value: &[u8]) -> bool {
    value
        .iter()
        .all(|&ch| (ch >= 0x20 || ch == b'\t') && ch != 0x7f)
}

fn split_ws(line: &[u8]) -> Vec<&[u8]> {
    let is_ws = |b: u8| {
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
    };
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

fn trim_ascii_ws(mut s: &[u8]) -> &[u8] {
    while let Some((&b, r)) = s.split_first() {
        if b == b' ' || b == b'\t' {
            s = r;
        } else {
            break;
        }
    }
    while let Some((&b, r)) = s.split_last() {
        if b == b' ' || b == b'\t' {
            s = r;
        } else {
            break;
        }
    }
    s
}

fn trim_crlf(mut line: &[u8]) -> &[u8] {
    while let Some((&last, rest)) = line.split_last() {
        if last == b'\r' || last == b'\n' {
            line = rest;
        } else {
            break;
        }
    }
    line
}

/// Parses one complete request head (request line plus header lines ending with a blank line).
/// `Ok(None)` is a closed/empty request; `Err` is the refusal the connection would send.
pub fn parse_request_head(input: &[u8]) -> Result<Option<RequestHead>, HeadRefusal> {
    let first_end = input.iter().position(|&b| b == b'\n');
    let (raw_line, rest) = match first_end {
        Some(i) => (&input[..=i], &input[i + 1..]),
        None => (input, &input[input.len()..]),
    };
    if raw_line.len() > MAX_LINE {
        return Err(refusal(414, None, None));
    }
    if raw_line.is_empty() {
        return Ok(None);
    }

    let line = trim_crlf(raw_line);
    let words = split_ws(line);
    if words.is_empty() {
        return Ok(None);
    }

    let mut close = true;
    let mut version = "HTTP/0.9".to_string();
    if words.len() >= 3 {
        let raw_version = words[words.len() - 1];
        let Some((major, minor)) = parse_version(raw_version) else {
            return Err(refusal(
                400,
                Some(format!(
                    "Bad request version ({})",
                    py_repr(raw_version)
                )),
                None,
            ));
        };
        if major > 1 || (major == 1 && minor >= 1) {
            close = false;
        }
        if major >= 2 {
            return Err(refusal(
                505,
                Some(format!(
                    "Invalid HTTP version ({})",
                    latin1_string(&raw_version[5..])
                )),
                None,
            ));
        }
        version = String::from_utf8_lossy(raw_version).into_owned();
    }
    if words.len() < 2 || words.len() > 3 {
        return Err(refusal(
            400,
            Some(format!("Bad request syntax ({})", py_repr(line))),
            None,
        ));
    }

    let method = words[0].to_vec();
    let mut path = words[1].to_vec();
    if path.starts_with(b"//") {
        let trimmed = path.iter().position(|&b| b != b'/').unwrap_or(path.len());
        let mut collapsed = vec![b'/'];
        collapsed.extend_from_slice(&path[trimmed..]);
        path = collapsed;
    }

    if words.len() == 2 {
        if method != b"GET" {
            return Err(refusal(
                400,
                Some(format!(
                    "Bad HTTP/0.9 request type ({})",
                    py_repr(&method)
                )),
                None,
            ));
        }
        return Ok(Some(RequestHead {
            method,
            path,
            version,
            headers: Vec::new(),
            close,
        }));
    }

    let headers = parse_header_block(rest)?;
    let mut close = close;
    if let Some(connection) = headers
        .iter()
        .find(|h| h.name.eq_ignore_ascii_case("Connection"))
        .map(|h| h.value.as_slice())
    {
        if connection.eq_ignore_ascii_case(b"close") {
            close = true;
        } else if connection.eq_ignore_ascii_case(b"keep-alive") {
            close = false;
        }
    }
    Ok(Some(RequestHead {
        method,
        path,
        version,
        headers,
        close,
    }))
}

fn parse_header_block(mut rest: &[u8]) -> Result<Vec<Header>, HeadRefusal> {
    let mut lines: Vec<&[u8]> = Vec::new();
    loop {
        let (line, next) = match rest.iter().position(|&b| b == b'\n') {
            Some(i) => (&rest[..=i], &rest[i + 1..]),
            None => (rest, &rest[rest.len()..]),
        };
        rest = next;
        if line.len() > MAX_LINE {
            return Err(refusal(
                431,
                Some("Line too long".to_string()),
                Some("got more than 65536 bytes when reading header line".to_string()),
            ));
        }
        if line.is_empty() || !line.ends_with(b"\r\n") {
            return Err(refusal(
                400,
                Some("Incomplete or malformed request headers".to_string()),
                None,
            ));
        }
        if lines.len() > MAX_HEADERS {
            return Err(refusal(
                431,
                Some("Too many headers".to_string()),
                Some("got more than 100 headers".to_string()),
            ));
        }
        lines.push(line);
        if line == b"\r\n" {
            break;
        }
    }

    let mut headers = Vec::new();
    for line in lines {
        if line == b"\r\n" {
            break;
        }
        if line[0] == b' ' || line[0] == b'\t' {
            return Err(refusal(
                400,
                Some("Malformed HTTP headers".to_string()),
                None,
            ));
        }
        let Some(colon) = line.iter().position(|&b| b == b':') else {
            return Err(refusal(
                400,
                Some("Malformed HTTP headers".to_string()),
                None,
            ));
        };
        let name = &line[..colon];
        let value = trim_ascii_ws(&line[colon + 1..line.len() - 2]);
        if !header_name(name) || !header_value(value) {
            return Err(refusal(
                400,
                Some("Malformed HTTP headers".to_string()),
                None,
            ));
        }
        headers.push(Header {
            name: String::from_utf8_lossy(name).into_owned(),
            value: value.to_vec(),
        });
    }
    Ok(headers)
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BodyRefusal {
    pub message: String,
}

impl fmt::Display for BodyRefusal {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for BodyRefusal {}

fn body_refusal(message: impl Into<String>) -> BodyRefusal {
    BodyRefusal {
        message: message.into(),
    }
}

fn is_space(ch: u8) -> bool {
    matches!(
        ch,
        b' ' | b'\t'
            | b'\n'
            | b'\r'
            | 0x0b
            | 0x0c
            | 0x1c..=0x1f
            | 0x85
            | 0xa0
    )
}

fn strip_space(s: &[u8]) -> &[u8] {
    let mut start = 0;
    let mut end = s.len();
    while start < end && is_space(s[start]) {
        start += 1;
    }
    while end > start && is_space(s[end - 1]) {
        end -= 1;
    }
    &s[start..end]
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

pub fn body_limit_message(max: usize) -> String {
    if max >= 1024 * 1024 {
        format!("request body exceeds the {} MiB limit", max / (1024 * 1024))
    } else {
        format!("request body exceeds the {} KiB limit", max / 1024)
    }
}

fn too_big_message(max: usize) -> String {
    body_limit_message(max)
}

fn read_meta_line<'a>(input: &'a [u8]) -> Option<(&'a [u8], &'a [u8])> {
    let nl = input.iter().position(|&b| b == b'\n')?;
    let line = &input[..=nl];
    if line.len() > METADATA_LIMIT || !line.ends_with(b"\r\n") {
        return None;
    }
    Some((&line[..line.len() - 2], &input[nl + 1..]))
}

/// How the transport must frame a request body before `parse_body` sees it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyPlan {
    Empty,
    Fixed(u64),
    Chunked,
}

/// Validates the framing headers and returns how many body bytes (or wire chunks) to read.
pub fn plan_body(
    headers: &[Header],
    version: &str,
    max: usize,
) -> Result<BodyPlan, BodyRefusal> {
    let too_big = too_big_message(max);
    let transfers = headers
        .iter()
        .any(|h| h.name.eq_ignore_ascii_case("Transfer-Encoding"));
    let lengths = headers
        .iter()
        .any(|h| h.name.eq_ignore_ascii_case("Content-Length"));

    if transfers {
        if lengths {
            return Err(body_refusal(
                "Content-Length and Transfer-Encoding cannot be combined",
            ));
        }
        let mut codings = 0usize;
        let mut chunked = true;
        for h in headers {
            if !h.name.eq_ignore_ascii_case("Transfer-Encoding") {
                continue;
            }
            for coding in h.value.split(|&b| b == b',') {
                codings += 1;
                if !strip_space(coding).eq_ignore_ascii_case(b"chunked") {
                    chunked = false;
                }
            }
        }
        if !chunked || codings != 1 || version != "HTTP/1.1" {
            return Err(body_refusal(
                "unsupported request Transfer-Encoding; expected chunked over HTTP/1.1",
            ));
        }
        return Ok(BodyPlan::Chunked);
    }

    if !lengths {
        return Ok(BodyPlan::Empty);
    }

    let mut size: Option<u64> = None;
    for h in headers {
        if !h.name.eq_ignore_ascii_case("Content-Length") {
            continue;
        }
        for raw in h.value.split(|&b| b == b',') {
            let value = strip_space(raw);
            if value.is_empty() || value.len() > 4300 {
                return Err(body_refusal("invalid Content-Length"));
            }
            if !value.iter().all(u8::is_ascii_digit) {
                return Err(body_refusal("invalid Content-Length"));
            }
            let n = std::str::from_utf8(value)
                .ok()
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(u64::MAX);
            if let Some(prev) = size {
                if prev != n {
                    return Err(body_refusal("conflicting Content-Length values"));
                }
            }
            size = Some(n);
        }
    }
    let size = size.unwrap_or(0);
    if size > max as u64 {
        return Err(body_refusal(too_big));
    }
    Ok(BodyPlan::Fixed(size))
}

/// Parses a request body under the same fixed-length/chunked rules as `http_body.zig`.
pub fn parse_body(
    headers: &[Header],
    version: &str,
    input: &[u8],
    max: usize,
) -> Result<Vec<u8>, BodyRefusal> {
    match plan_body(headers, version, max)? {
        BodyPlan::Empty => Ok(Vec::new()),
        BodyPlan::Fixed(size) => {
            let size = size as usize;
            if input.len() < size {
                return Err(body_refusal("incomplete request body"));
            }
            Ok(input[..size].to_vec())
        }
        BodyPlan::Chunked => parse_chunked(input, max, &too_big_message(max)),
    }
}

fn parse_chunked(
    mut input: &[u8],
    max: usize,
    too_big: &str,
) -> Result<Vec<u8>, BodyRefusal> {
    let mut body = Vec::new();
    let mut framing = 0usize;
    loop {
        let Some((head, rest)) = read_meta_line(input) else {
            return Err(body_refusal(
                "invalid or oversized chunked request framing",
            ));
        };
        input = rest;
        framing += head.len() + 2;
        if framing > METADATA_LIMIT {
            return Err(body_refusal(
                "chunk metadata exceeds the request framing limit",
            ));
        }
        let size_text = match head.iter().position(|&b| b == b';') {
            Some(i) => trim_end_http_ws(&head[..i]),
            None => head,
        };
        if size_text.is_empty() {
            return Err(body_refusal("invalid chunk size"));
        }
        if !size_text.iter().all(u8::is_ascii_hexdigit) {
            return Err(body_refusal("invalid chunk size"));
        }
        let size = std::str::from_utf8(size_text)
            .ok()
            .and_then(|s| u64::from_str_radix(s, 16).ok())
            .unwrap_or(u64::MAX);
        if size > max as u64 || body.len() as u64 + size > max as u64 {
            return Err(body_refusal(too_big));
        }
        let size = size as usize;
        if size == 0 {
            loop {
                let Some((trailer, rest)) = read_meta_line(input) else {
                    return Err(body_refusal(
                        "invalid or oversized chunked request framing",
                    ));
                };
                input = rest;
                framing += trailer.len() + 2;
                if framing > METADATA_LIMIT
                    || (!trailer.is_empty() && !trailer_name(trailer))
                {
                    return Err(body_refusal("invalid or oversized request trailers"));
                }
                if trailer.is_empty() {
                    return Ok(body);
                }
            }
        }
        if input.len() < size {
            return Err(body_refusal("incomplete request body"));
        }
        body.extend_from_slice(&input[..size]);
        input = &input[size..];
        framing += 2;
        if framing > METADATA_LIMIT {
            return Err(body_refusal(
                "chunk metadata exceeds the request framing limit",
            ));
        }
        if input.len() < 2 {
            return Err(body_refusal("incomplete request body"));
        }
        if &input[..2] != b"\r\n" {
            return Err(body_refusal("invalid chunk terminator"));
        }
        input = &input[2..];
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn versions_reasons_and_dates_match_python() {
        assert_eq!(parse_version(b"HTTP/1.1"), Some((1, 1)));
        assert_eq!(parse_version(b"HTTP/1.0"), Some((1, 0)));
        assert_eq!(parse_version(b"HTTP/2.0"), Some((2, 0)));
        assert_eq!(parse_version(b"HTTP/1.1.0"), None);
        assert_eq!(parse_version(b"HTTP/1"), None);
        assert_eq!(parse_version(b"HTTP/a.1"), None);
        assert_eq!(parse_version(b"HTTP/12345678901.1"), None);
        assert_eq!(reason(414), "URI Too Long");
        assert_eq!(reason(426), "Upgrade Required");
        assert_eq!(description(431), "The server is unwilling to process the request because its header fields are too large");
        assert_eq!(http_date(0), "Thu, 01 Jan 1970 00:00:00 GMT");
        assert_eq!(http_date(1_700_000_000), "Tue, 14 Nov 2023 22:13:20 GMT");
    }

    #[test]
    fn latin1_repr_and_html_escaping_match_the_reference() {
        assert_eq!(latin1_string(b"a\x80"), "a\u{80}");
        assert_eq!(py_repr(b"a'b"), "\"a'b\"");
        assert_eq!(py_repr(b"a\"b"), "'a\"b'");
        assert_eq!(py_repr(b"a'\"b"), "'a\\'\"b'");
        assert_eq!(py_repr(b"a\\b\t\n\r\x01\x7f\x80"), "'a\\\\b\\t\\n\\r\\x01\\x7f\\x80'");
        assert_eq!(py_repr(b"\xa1"), "'\u{a1}'");
        assert_eq!(html_escape("a<b>&c"), "a&lt;b&gt;&amp;c");
    }

    fn hdr(name: &str, value: &[u8]) -> Header {
        Header {
            name: name.to_string(),
            value: value.to_vec(),
        }
    }

    #[test]
    fn request_heads_parse_versions_paths_headers_and_close_rules() {
        let head = parse_request_head(
            b"GET //v1//models HTTP/1.1\r\nHost: x\r\nConnection: keep-alive\r\nContent-Length:  5 \r\n\r\n",
        )
        .unwrap()
        .unwrap();
        assert_eq!(head.method, b"GET");
        assert_eq!(head.path, b"/v1//models");
        assert_eq!(head.version, "HTTP/1.1");
        assert!(!head.close);
        assert_eq!(head.header("content-length"), Some(&b"5"[..]));
        assert_eq!(head.header_count("HOST"), 1);

        let head = parse_request_head(b"POST /x HTTP/1.0\r\nConnection: close\r\n\r\n")
            .unwrap()
            .unwrap();
        assert!(head.close);
        let head = parse_request_head(b"GET /x HTTP/1.0\r\n\r\n").unwrap().unwrap();
        assert!(head.close);
        let head = parse_request_head(b"GET /x\r\n").unwrap().unwrap();
        assert_eq!(head.version, "HTTP/0.9");
        assert!(head.close);
        assert!(head.headers.is_empty());
        assert_eq!(parse_request_head(b"").unwrap(), None);
        assert_eq!(parse_request_head(b"\r\n").unwrap(), None);
    }

    #[test]
    fn request_head_refusals_match_the_reference_codes() {
        let err = parse_request_head(b"GET /x HTTP/9\r\n\r\n").unwrap_err();
        assert_eq!(err.code, 400);
        assert_eq!(err.message.as_deref(), Some("Bad request version ('HTTP/9')"));

        let err = parse_request_head(b"GET /x HTTP/2.0\r\n\r\n").unwrap_err();
        assert_eq!(err.code, 505);
        assert_eq!(err.message.as_deref(), Some("Invalid HTTP version (2.0)"));

        let err = parse_request_head(b"POST /x\r\n").unwrap_err();
        assert_eq!(err.code, 400);
        assert_eq!(err.message.as_deref(), Some("Bad HTTP/0.9 request type ('POST')"));

        let err = parse_request_head(b"GET /x y HTTP/1.1\r\n\r\n").unwrap_err();
        assert_eq!(err.code, 400);
        assert!(err.message.unwrap().starts_with("Bad request syntax ("));

        let err = parse_request_head(b"GET /x HTTP/1.1\r\nHost: x\r\n").unwrap_err();
        assert_eq!(err.code, 400);
        assert_eq!(err.message.as_deref(), Some("Incomplete or malformed request headers"));

        let err = parse_request_head(b"GET /x HTTP/1.1\r\n Host: x\r\n\r\n").unwrap_err();
        assert_eq!(err.code, 400);
        assert_eq!(err.message.as_deref(), Some("Malformed HTTP headers"));

        let err = parse_request_head(b"GET /x HTTP/1.1\r\nBad Name: x\r\n\r\n").unwrap_err();
        assert_eq!(err.code, 400);
        assert_eq!(err.message.as_deref(), Some("Malformed HTTP headers"));

        let mut many = Vec::from(&b"GET /x HTTP/1.1\r\n"[..]);
        for _ in 0..101 {
            many.extend_from_slice(b"X: y\r\n");
        }
        many.extend_from_slice(b"\r\n");
        let err = parse_request_head(&many).unwrap_err();
        assert_eq!(err.code, 431);
        assert_eq!(err.message.as_deref(), Some("Too many headers"));

        let mut long = Vec::from(&b"GET /x HTTP/1.1\r\nX: "[..]);
        long.extend(std::iter::repeat(b'a').take(MAX_LINE));
        long.extend_from_slice(b"\r\n\r\n");
        let err = parse_request_head(&long).unwrap_err();
        assert_eq!(err.code, 431);
        assert_eq!(err.message.as_deref(), Some("Line too long"));

        let mut long_line = vec![b'a'; MAX_LINE + 1];
        long_line.extend_from_slice(b"\r\n");
        let err = parse_request_head(&long_line).unwrap_err();
        assert_eq!(err.code, 414);
    }

    #[test]
    fn body_fixed_length_and_absent_headers() {
        let headers = vec![hdr("Content-Length", b"5")];
        assert_eq!(parse_body(&headers, "HTTP/1.1", b"helloNEXT", BODY_LIMIT), Ok(b"hello".to_vec()));
        assert_eq!(
            parse_body(&headers, "HTTP/1.1", b"hell", BODY_LIMIT).unwrap_err().message,
            "incomplete request body"
        );
        assert_eq!(parse_body(&[], "HTTP/1.1", b"ignored", BODY_LIMIT), Ok(Vec::new()));

        let dup = vec![
            hdr("Content-Length", b"5, 5"),
            hdr("content-length", b"5"),
        ];
        assert_eq!(parse_body(&dup, "HTTP/1.1", b"hello", BODY_LIMIT), Ok(b"hello".to_vec()));
        let conflict = vec![hdr("Content-Length", b"5, 6")];
        assert_eq!(
            parse_body(&conflict, "HTTP/1.1", b"hello", BODY_LIMIT).unwrap_err().message,
            "conflicting Content-Length values"
        );
        let bad = vec![hdr("Content-Length", b"5x")];
        assert_eq!(
            parse_body(&bad, "HTTP/1.1", b"hello", BODY_LIMIT).unwrap_err().message,
            "invalid Content-Length"
        );
    }

    #[test]
    fn body_chunked_framing_and_limits() {
        let headers = vec![hdr("Transfer-Encoding", b"chunked")];
        assert_eq!(
            parse_body(&headers, "HTTP/1.1", b"5\r\nhello\r\n0\r\n\r\n", BODY_LIMIT),
            Ok(b"hello".to_vec())
        );
        assert_eq!(
            parse_body(
                &headers,
                "HTTP/1.1",
                b"5;ext=1\r\nhello\r\n0\r\nTrailer: x\r\n\r\n",
                BODY_LIMIT
            ),
            Ok(b"hello".to_vec())
        );
        assert_eq!(
            parse_body(&headers, "HTTP/1.0", b"0\r\n\r\n", BODY_LIMIT)
                .unwrap_err()
                .message,
            "unsupported request Transfer-Encoding; expected chunked over HTTP/1.1"
        );
        assert_eq!(
            parse_body(&headers, "HTTP/1.1", b"5\r\nhello\r\n0\r\n\r\n", 4)
                .unwrap_err()
                .message,
            "request body exceeds the 0 KiB limit"
        );
        let big = vec![hdr("Content-Length", (1024 * 1024 + 1).to_string().as_bytes())];
        assert_eq!(
            parse_body(&big, "HTTP/1.1", b"", 1024 * 1024)
                .unwrap_err()
                .message,
            "request body exceeds the 1 MiB limit"
        );
        assert_eq!(
            parse_body(&headers, "HTTP/1.1", b"1\r\nxXX0\r\n\r\n", BODY_LIMIT)
                .unwrap_err()
                .message,
            "invalid chunk terminator"
        );
        let both = vec![hdr("Transfer-Encoding", b"chunked"), hdr("Content-Length", b"1")];
        assert_eq!(
            parse_body(&both, "HTTP/1.1", b"0\r\n\r\n", BODY_LIMIT).unwrap_err().message,
            "Content-Length and Transfer-Encoding cannot be combined"
        );
        let mut framing = Vec::new();
        for _ in 0..3 {
            framing.extend(std::iter::repeat(b'0').take(32000));
            framing.extend_from_slice(b"1\r\na\r\n");
        }
        framing.extend_from_slice(b"0\r\n\r\n");
        assert!(parse_body(&headers, "HTTP/1.1", &framing, BODY_LIMIT).is_err());
    }

    #[test]
    fn chunk_extensions_and_raw_latin1_header_bytes_follow_zig_semantics() {
        let te = vec![hdr("Transfer-Encoding", b"chunked")];
        assert_eq!(
            parse_body(
                &te,
                "HTTP/1.1",
                b"5 \t;ext=1\r\nhello\r\n0\r\n\r\n",
                BODY_LIMIT
            ),
            Ok(b"hello".to_vec())
        );

        let cl_raw = vec![hdr("Content-Length", b"5\x85")];
        assert_eq!(
            parse_body(&cl_raw, "HTTP/1.1", b"hello", BODY_LIMIT),
            Ok(b"hello".to_vec())
        );
        let te_raw = vec![hdr("Transfer-Encoding", b"\x85chunked\xa0")];
        assert_eq!(
            parse_body(&te_raw, "HTTP/1.1", b"5\r\nhello\r\n0\r\n\r\n", BODY_LIMIT),
            Ok(b"hello".to_vec())
        );
    }

    #[test]
    fn head_refusal_display_uses_the_refusal_phrase_like_send_error() {
        assert_eq!(
            refusal(
                431,
                Some("Line too long".to_string()),
                Some("explain".to_string())
            )
            .to_string(),
            "431 Line too long"
        );
        assert_eq!(refusal(431, None, None).to_string(), "431 Request Header Fields Too Large");
    }
}
