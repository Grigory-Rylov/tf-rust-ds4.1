//! Chat input text extraction and thinking-budget resolution from `chat.zig`.

use tf_json::Value;

fn field<'a>(v: &'a Value, key: &[u8]) -> Option<&'a Value> {
    match v.get(key) {
        Some(Value::Null) | None => None,
        Some(x) => Some(x),
    }
}

fn str_field<'a>(v: &'a Value, key: &[u8]) -> Option<&'a [u8]> {
    match v.get(key) {
        Some(Value::String(s)) => Some(s),
        _ => None,
    }
}

fn trim_content(bytes: &[u8]) -> &[u8] {
    let mut start = 0;
    let mut end = bytes.len();
    while start < end && matches!(bytes[start], b' ' | b'\t' | b'\r' | b'\n') {
        start += 1;
    }
    while end > start && matches!(bytes[end - 1], b' ' | b'\t' | b'\r' | b'\n') {
        end -= 1;
    }
    &bytes[start..end]
}

/// The trimmed text of a message's `content`: a string or the `text` parts of an array joined by newlines.
pub fn extract_msg_text(msg: &Value) -> Option<Vec<u8>> {
    let content = field(msg, b"content")?;
    match content {
        Value::String(s) => {
            let t = trim_content(s);
            if t.is_empty() {
                None
            } else {
                Some(t.to_vec())
            }
        }
        Value::Array(parts) => {
            let mut buf: Vec<u8> = Vec::new();
            for part in parts {
                if let Some(s) = str_field(part, b"text") {
                    if !buf.is_empty() {
                        buf.push(b'\n');
                    }
                    buf.extend_from_slice(s);
                }
            }
            let t = trim_content(&buf);
            if t.is_empty() {
                None
            } else {
                Some(t.to_vec())
            }
        }
        _ => None,
    }
}

/// Extracts the trimmed text of the latest user message.
pub fn last_user_text(messages: &Value) -> Option<Vec<u8>> {
    let Value::Array(items) = messages else {
        return None;
    };
    if items.is_empty() {
        return None;
    }
    for msg in items.iter().rev() {
        let Some(role) = str_field(msg, b"role") else {
            continue;
        };
        if role != b"user" {
            continue;
        }
        return extract_msg_text(msg);
    }
    None
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exchange {
    pub prev_assistant: Option<Vec<u8>>,
    pub user: Vec<u8>,
}

/// Extracts the latest `(prev_assistant, user)` exchange.
pub fn last_exchange(messages: &Value) -> Option<Exchange> {
    let Value::Array(items) = messages else {
        return None;
    };
    if items.is_empty() {
        return None;
    }
    let mut user_idx = None;
    let mut user_txt = Vec::new();
    for i in (0..items.len()).rev() {
        let msg = &items[i];
        let Some(role) = str_field(msg, b"role") else {
            continue;
        };
        if role == b"user" {
            user_txt = extract_msg_text(msg)?;
            user_idx = Some(i);
            break;
        }
    }
    let ui = user_idx?;
    let mut prev_asst = None;
    for j in (0..ui).rev() {
        let msg = &items[j];
        let Some(role) = str_field(msg, b"role") else {
            continue;
        };
        if role == b"assistant" {
            prev_asst = extract_msg_text(msg);
            break;
        }
    }
    Some(Exchange {
        prev_assistant: prev_asst,
        user: user_txt,
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ThinkingBudgetConfig {
    pub thinking_budget: i64,
    pub thinking_budget_low: i64,
    pub thinking_budget_medium: i64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidBudget;

fn ascii_eq_ignore_case(a: &[u8], b: &[u8]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.eq_ignore_ascii_case(y))
}

fn int64(v: &Value) -> Option<i64> {
    match v {
        Value::Int(text) => std::str::from_utf8(text).ok()?.parse::<i64>().ok(),
        _ => None,
    }
}

/// The reasoning budget of a request without an explicit thinking_budget: its requested effort's
/// (--thinking-budget-low/-medium), else --thinking-budget.
pub fn effort_budget(config: ThinkingBudgetConfig, effort: Option<&[u8]>) -> i64 {
    let Some(e) = effort else {
        return config.thinking_budget;
    };
    let named = if ascii_eq_ignore_case(e, b"low") || ascii_eq_ignore_case(e, b"minimal") {
        config.thinking_budget_low
    } else if ascii_eq_ignore_case(e, b"medium") {
        config.thinking_budget_medium
    } else {
        0
    };
    if named > 0 {
        named
    } else {
        config.thinking_budget
    }
}

/// An explicit thinking_budget (including 0) takes precedence and is not overridden by per-effort defaults.
pub fn resolve_thinking_budget(
    config: ThinkingBudgetConfig,
    budget_field: Option<&Value>,
    requested_effort: Option<&[u8]>,
) -> Result<u32, InvalidBudget> {
    if let Some(bf) = budget_field {
        if !bf.is_null() {
            let explicit = int64(bf).ok_or(InvalidBudget)?;
            if explicit < 0 || explicit > u32::MAX as i64 {
                return Err(InvalidBudget);
            }
            if explicit > 0 {
                return Ok(explicit as u32);
            }
        }
    }
    let eff = effort_budget(config, requested_effort);
    if eff <= 0 {
        return Ok(0);
    }
    Ok(eff.min(u32::MAX as i64) as u32)
}

fn is_image_part(name: &[u8]) -> bool {
    name == b"image_url" || name == b"image" || name == b"input_image"
}

/// The `url` of an image part: the part's own `url`, or the `url` inside its `image_url` / `image` / `input_image`
/// value (a string or an object).
fn image_part_url(part: &Value) -> Option<&[u8]> {
    if let Some(s) = str_field(part, b"url") {
        return Some(s);
    }
    for key in [b"image_url".as_slice(), b"image", b"input_image"] {
        match part.get(key) {
            Some(Value::String(s)) => return Some(s),
            Some(v) => {
                if let Some(s) = str_field(v, b"url") {
                    return Some(s);
                }
            }
            None => {}
        }
    }
    None
}

/// Each image part of `messages` in order (`image_url` / `image` / `input_image` content parts): its `url` (a
/// `data:` URL), or an empty slice when the part carries none.
pub fn image_parts(messages: &Value) -> Vec<Vec<u8>> {
    let mut out = Vec::new();
    let Value::Array(items) = messages else {
        return out;
    };
    for msg in items {
        let Some(Value::Array(parts)) = msg.get(b"content") else {
            continue;
        };
        for part in parts {
            let Some(t) = str_field(part, b"type") else {
                continue;
            };
            if !is_image_part(t) {
                continue;
            }
            out.push(image_part_url(part).map(|u| u.to_vec()).unwrap_or_default());
        }
    }
    out
}

fn base64_value(c: u8) -> Option<u32> {
    match c {
        b'A'..=b'Z' => Some((c - b'A') as u32),
        b'a'..=b'z' => Some((c - b'a' + 26) as u32),
        b'0'..=b'9' => Some((c - b'0' + 52) as u32),
        b'+' | b'-' => Some(62),
        b'/' | b'_' => Some(63),
        _ => None,
    }
}

/// Base64 (standard or URL-safe alphabet, optional padding, ASCII whitespace ignored).
pub fn base64_decode(input: &[u8]) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(input.len() / 4 * 3 + 3);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for &c in input {
        if matches!(c, b'\n' | b'\r' | b' ' | b'\t') {
            continue;
        }
        if c == b'=' {
            break;
        }
        let v = base64_value(c)?;
        buf = (buf << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buf >> bits) as u8);
            buf &= (1u32 << bits) - 1;
        }
    }
    Some(out)
}

/// A `data:<mime>;base64,<payload>` URL's decoded bytes.
pub fn decode_data_url(url: &[u8]) -> Option<Vec<u8>> {
    let rest = url.strip_prefix(b"data:")?;
    let comma = rest.iter().position(|&b| b == b',')?;
    let meta = &rest[..comma];
    if !meta.ends_with(b";base64") {
        return None;
    }
    base64_decode(&rest[comma + 1..])
}

#[cfg(test)]
mod tests {
    use super::*;

    fn json(text: &[u8]) -> Value {
        tf_json::parse(text).unwrap()
    }

    #[test]
    fn image_parts_keeps_order_and_urls() {
        let m = json(
            br#"[{"role":"user","content":[{"type":"text","text":"a"},{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}},{"type":"input_image","image_url":"data:image/jpeg;base64,AA=="}]},{"role":"user","content":"plain"},{"role":"user","content":[{"type":"image"}]}]"#,
        );
        assert_eq!(
            image_parts(&m),
            vec![
                b"data:image/png;base64,AAAA".to_vec(),
                b"data:image/jpeg;base64,AA==".to_vec(),
                Vec::new(),
            ]
        );
        assert!(image_parts(&json(br#"[{"role":"user","content":"plain"}]"#)).is_empty());
    }

    #[test]
    fn data_urls_decode_base64() {
        assert_eq!(decode_data_url(b"data:image/png;base64,AAAA"), Some(vec![0, 0, 0]));
        assert_eq!(decode_data_url(b"data:image/png;base64,AA=="), Some(vec![0]));
        assert_eq!(decode_data_url(b"data:image/png;base64,AA"), Some(vec![0]));
        assert_eq!(decode_data_url(b"data:image/png;base64,QUJD"), Some(b"ABC".to_vec()));
        assert_eq!(decode_data_url(b"data:image/png;base64,QU\nJD"), Some(b"ABC".to_vec()));
        assert_eq!(decode_data_url(b"https://x/y.png"), None);
        assert_eq!(decode_data_url(b"data:image/png,raw"), None);
        assert_eq!(decode_data_url(b"data:image/png;base64,!!!"), None);
        assert_eq!(base64_decode(b"-_8"), Some(vec![0xfb, 0xff]));
    }

    #[test]
    fn message_text_extraction_and_exchange() {
        let messages = json(
            br#"[{"role":"user","content":"  first  "},{"role":"assistant","content":" answer "},{"role":"user","content":[{"type":"text","text":"a"},{"type":"image_url"},{"type":"text","text":"b"}]}]"#,
        );
        assert_eq!(
            last_user_text(&messages),
            Some(b"a\nb".to_vec())
        );
        assert_eq!(
            last_exchange(&messages),
            Some(Exchange {
                prev_assistant: Some(b"answer".to_vec()),
                user: b"a\nb".to_vec(),
            })
        );
        let only_user = json(br#"[{"role":"user","content":"   "}]"#);
        assert_eq!(last_user_text(&only_user), None);
        assert_eq!(last_exchange(&only_user), None);
        assert_eq!(last_user_text(&json(br#"{"role":"user"}"#)), None);
        assert_eq!(last_user_text(&json(br#"[]"#)), None);
        let trailing = json(br#"[{"role":"user","content":"hi"},{"content":"no role"}]"#);
        assert_eq!(last_user_text(&trailing), Some(b"hi".to_vec()));
    }

    #[test]
    fn effort_and_resolve_thinking_budget_rules() {
        let c = ThinkingBudgetConfig {
            thinking_budget: 0,
            thinking_budget_low: 1024,
            thinking_budget_medium: 4096,
        };
        assert_eq!(effort_budget(c, Some(b"low")), 1024);
        assert_eq!(effort_budget(c, Some(b"minimal")), 1024);
        assert_eq!(effort_budget(c, Some(b"Medium")), 4096);
        assert_eq!(effort_budget(c, Some(b"high")), 0);
        assert_eq!(effort_budget(c, None), 0);
        let c2 = ThinkingBudgetConfig {
            thinking_budget: 8000,
            thinking_budget_low: 0,
            thinking_budget_medium: 4096,
        };
        assert_eq!(effort_budget(c2, Some(b"low")), 8000);
        assert_eq!(
            resolve_thinking_budget(
                ThinkingBudgetConfig {
                    thinking_budget: 8000,
                    ..c
                },
                Some(&Value::Int(b"0".to_vec())),
                Some(b"low")
            ),
            Ok(1024)
        );
        assert_eq!(
            resolve_thinking_budget(
                ThinkingBudgetConfig {
                    thinking_budget: 8000,
                    ..c
                },
                Some(&Value::Int(b"0".to_vec())),
                Some(b"high")
            ),
            Ok(8000)
        );
        assert_eq!(
            resolve_thinking_budget(c, Some(&Value::Int(b"256".to_vec())), Some(b"low")),
            Ok(256)
        );
        for bad in [b"-1".as_slice(), b"4294967296", b"9223372036854775808"] {
            assert_eq!(
                resolve_thinking_budget(c, Some(&Value::Int(bad.to_vec())), Some(b"low")),
                Err(InvalidBudget)
            );
        }
        assert_eq!(resolve_thinking_budget(c, None, Some(b"low")), Ok(1024));
        assert_eq!(
            resolve_thinking_budget(c, Some(&Value::Null), Some(b"medium")),
            Ok(4096)
        );
        assert_eq!(
            resolve_thinking_budget(
                ThinkingBudgetConfig {
                    thinking_budget: 8000,
                    ..c
                },
                None,
                Some(b"high")
            ),
            Ok(8000)
        );
    }
}
