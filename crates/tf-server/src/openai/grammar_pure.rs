//! Pure structured-output checks from `grammar.zig`: vocabulary lookup and nesting limits.

use tf_json::Value;

pub const FIELDS: [&str; 6] = [
    "response_format",
    "guided_json",
    "guided_regex",
    "guided_choice",
    "guided_grammar",
    "structured_outputs",
];

/// The most bytes a grammar's text may be: xgrammar compiles it under one lock, in time that grows with its square.
pub const MAX_TEXT: usize = 512 * 1024;
pub const MAX_NESTING: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Json,
    JsonSchema,
    Regex,
    Choice,
    Grammar,
    StructuralTag,
}

fn int64(v: &Value) -> Option<i64> {
    match v {
        Value::Int(text) => std::str::from_utf8(text).ok()?.parse::<i64>().ok(),
        Value::NumberString(text) => {
            let s = std::str::from_utf8(text).ok()?;
            if s.bytes().any(|b| matches!(b, b'.' | b'e' | b'E')) {
                return None;
            }
            s.parse::<i64>().ok()
        }
        _ => None,
    }
}

/// The text vocabulary within the grammar ABI range: text_config, llm_config, then root.
pub fn vocab_size(cfg: &Value) -> Option<u32> {
    for part in [cfg.get(b"text_config"), cfg.get(b"llm_config"), Some(cfg)] {
        let Some(p) = part else { continue };
        let Some(v) = p.get(b"vocab_size") else {
            continue;
        };
        let Some(n) = int64(v) else { continue };
        if n > 0 && n <= i32::MAX as i64 {
            return Some(n as u32);
        }
    }
    None
}

/// Reject recursive-descent inputs before they reach xgrammar's fixed-size compile-thread stack.
pub fn check_nesting(kind: Kind, text: &[u8], field: &str) -> Result<(), String> {
    if !matches!(kind, Kind::Grammar | Kind::Regex) {
        return Ok(());
    }
    let mut depth: usize = 0;
    let mut quote: Option<u8> = None;
    let mut escaped = false;
    let mut character_class = false;
    for &ch in text {
        if escaped {
            escaped = false;
            continue;
        }
        if ch == b'\\' {
            escaped = true;
            continue;
        }
        if let Some(q) = quote {
            if ch == q {
                quote = None;
            }
            continue;
        }
        if kind == Kind::Grammar && (ch == b'"' || ch == b'\'') {
            quote = Some(ch);
            continue;
        }
        if kind == Kind::Regex {
            if ch == b'[' && !character_class {
                character_class = true;
                continue;
            }
            if ch == b']' && character_class {
                character_class = false;
                continue;
            }
            if character_class {
                continue;
            }
        }
        if ch == b'(' {
            depth += 1;
            if depth > MAX_NESTING {
                return Err(format!(
                    "{field}: nesting exceeds the {MAX_NESTING}-level limit"
                ));
            }
        } else if ch == b')' {
            depth = depth.saturating_sub(1);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn json(text: &[u8]) -> Value {
        tf_json::parse(text).unwrap()
    }

    #[test]
    fn grammar_vocabulary_reads_nested_text_and_root_precedence() {
        let cases: [(&[u8], Option<u32>); 18] = [
            (br#"{"vocab_size":32000}"#, Some(32000)),
            (
                br#"{"text_config":{"vocab_size":32001},"vocab_size":32000}"#,
                Some(32001),
            ),
            (br#"{"text_config":{},"vocab_size":32000}"#, Some(32000)),
            (
                br#"{"text_config":null,"vocab_size":32000}"#,
                Some(32000),
            ),
            (
                br#"{"llm_config":{"vocab_size":131072},"vocab_size":32000}"#,
                Some(131072),
            ),
            (
                br#"{"llm_config":null,"vocab_size":32000}"#,
                Some(32000),
            ),
            (
                br#"{"text_config":{"vocab_size":-1},"llm_config":{"vocab_size":131072}}"#,
                Some(131072),
            ),
            (br#"{"vocab_size":2147483647}"#, Some(2147483647)),
            (br#"{"vocab_size":2147483648}"#, None),
            (br#"{"vocab_size":4294967295}"#, None),
            (
                br#"{"text_config":{"vocab_size":2147483648},"llm_config":{"vocab_size":131072}}"#,
                Some(131072),
            ),
            (
                br#"{"text_config":{"vocab_size":32001},"llm_config":{"vocab_size":131072},"vocab_size":32000}"#,
                Some(32001),
            ),
            (br#"{}"#, None),
            (br#"{"vocab_size":-1}"#, None),
            (br#"{"vocab_size":0}"#, None),
            (br#"{"vocab_size":4294967296}"#, None),
            (br#"{"vocab_size":"131072"}"#, None),
            (br#"{"vocab_size":true}"#, None),
        ];
        for (text, want) in cases {
            assert_eq!(vocab_size(&json(text)), want, "{}", String::from_utf8_lossy(text));
        }
        let omni = json(
            br#"{"model_type":"nemotron_h_omni","llm_config":{"model_type":"nemotron_h","vocab_size":131072}}"#,
        );
        assert_eq!(vocab_size(&omni), Some(131072));
    }

    #[test]
    fn grammar_and_regex_nesting_is_refused_before_compiler_recursion() {
        let deep = vec![b'('; MAX_NESTING + 1];
        assert_eq!(
            check_nesting(Kind::Grammar, &deep, "grammar"),
            Err(format!(
                "grammar: nesting exceeds the {MAX_NESTING}-level limit"
            ))
        );
        assert!(check_nesting(Kind::JsonSchema, &deep, "schema").is_ok());
        let bounded = vec![b'('; MAX_NESTING];
        assert!(check_nesting(Kind::Regex, &bounded, "regex").is_ok());
        assert!(check_nesting(Kind::Grammar, b"root ::= \"((((((((\"", "grammar").is_ok());
        assert!(check_nesting(Kind::Regex, b"[()\\\\(]{2}", "regex").is_ok());
    }
}
