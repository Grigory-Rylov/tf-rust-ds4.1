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

#[cfg(test)]
mod tests {
    use super::*;

    fn json(text: &[u8]) -> Value {
        tf_json::parse(text).unwrap()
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
