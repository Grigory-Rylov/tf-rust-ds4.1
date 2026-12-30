//! Opt-in request prompt limits, checked before joining, decoding or reply fan-out.
//! Mirrors `prompt_budget.zig`.

use tf_json::Value;

use crate::errors::{Cx, Kind};

pub const MAX_BYTES: usize = 1 << 20;
pub const MAX_TOKENS: usize = 32768;
const MAX_DEPTH: usize = 64;

fn over_bytes() -> Cx {
    Cx::new(Kind::Request, "strict prompt source exceeds 1048576 bytes")
}

fn add(a: usize, b: usize) -> Result<usize, Cx> {
    let total = a.checked_add(b).ok_or_else(over_bytes)?;
    if total > MAX_BYTES {
        return Err(over_bytes());
    }
    Ok(total)
}

fn bytes(value: &Value, depth: usize) -> Result<usize, Cx> {
    if depth >= MAX_DEPTH {
        return Err(Cx::new(
            Kind::Request,
            "strict prompt nesting exceeds 64 levels",
        ));
    }
    match value {
        Value::String(s) => Ok(s.len()),
        Value::Array(items) => {
            let mut total = 0usize;
            for item in items {
                total = add(total, bytes(item, depth + 1)?)?;
            }
            Ok(total)
        }
        Value::Object(o) => {
            let mut total = 0usize;
            for (key, item) in o.iter() {
                total = add(total, key.len())?;
                if matches!(
                    key,
                    b"image_url"
                        | b"video_url"
                        | b"file"
                        | b"input_file"
                        | b"file_data"
                        | b"data"
                        | b"url"
                ) {
                    continue;
                }
                total = add(total, bytes(item, depth + 1)?)?;
            }
            Ok(total)
        }
        _ => Ok(0),
    }
}

pub fn check(value: Option<&Value>, extra: &[u8], strict: bool) -> Result<(), Cx> {
    if !strict {
        return Ok(());
    }
    let mut total = extra.len();
    if let Some(v) = value {
        total = add(total, bytes(v, 0)?)?;
    }
    if total > MAX_BYTES {
        return Err(over_bytes());
    }
    Ok(())
}

pub fn ids(count: usize, strict: bool) -> Result<(), Cx> {
    if strict && count > MAX_TOKENS {
        return Err(Cx::new(
            Kind::Request,
            "strict prompt token count exceeds 32768",
        ));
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
    fn strict_prompt_limits_refuse_large_and_deep_values() {
        let big = Value::String(vec![b'a'; MAX_BYTES + 1]);
        assert!(check(Some(&big), b"", false).is_ok());
        assert_eq!(
            check(Some(&big), b"", true).unwrap_err().message,
            "strict prompt source exceeds 1048576 bytes"
        );
        let exact = Value::String(vec![b'a'; MAX_BYTES]);
        assert!(check(Some(&exact), b"", true).is_ok());
        assert!(check(Some(&exact), b"x", true).is_err());

        let mut nested = json(b"1");
        for _ in 0..64 {
            nested = Value::Array(vec![nested]);
        }
        assert_eq!(
            check(Some(&nested), b"", true).unwrap_err().message,
            "strict prompt nesting exceeds 64 levels"
        );

        // Keys whose values are not counted: image_url, video_url, file, input_file, file_data, data, url.
        let skipped = json(
            br#"{"image_url":"x","video_url":"x","file":"x","input_file":"x","file_data":"x","data":"x","url":"x"}"#,
        );
        assert!(check(Some(&skipped), b"", true).is_ok());
        let counted = json(br#"{"other":"x"}"#);
        assert!(check(Some(&counted), b"", true).is_ok());
        assert!(check(None, &vec![b'a'; MAX_BYTES + 1], true).is_err());
    }

    #[test]
    fn strict_prompt_token_count_limit() {
        assert!(ids(MAX_TOKENS, true).is_ok());
        assert_eq!(
            ids(MAX_TOKENS + 1, true).unwrap_err().message,
            "strict prompt token count exceeds 32768"
        );
        assert!(ids(MAX_TOKENS + 1, false).is_ok());
    }
}
