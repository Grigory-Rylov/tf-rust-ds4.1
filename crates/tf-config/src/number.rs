//! Exact unsigned integer admission from config JSON (Zig: `families/deepseek_v41/config_number.zig`).

use tf_json::Value;

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum NumError {
    #[error("BadConfig")]
    BadConfig,
    #[error("InvalidCharacter")]
    InvalidCharacter,
    #[error("InvalidNumber")]
    InvalidNumber,
    #[error("Overflow")]
    Overflow,
}

/// The number's text: raw JSON number text or a string.
pub fn number_text(v: &Value) -> Result<&[u8], NumError> {
    match v {
        Value::NumberString(s) | Value::String(s) => Ok(s.as_slice()),
        _ => Err(NumError::BadConfig),
    }
}

fn parse_i32_text(s: &[u8]) -> Result<i32, NumError> {
    if s.is_empty() {
        return Err(NumError::InvalidCharacter);
    }
    let (negative, start) = match s[0] {
        b'-' => (true, 1),
        b'+' => (false, 1),
        _ => (false, 0),
    };
    if start == s.len() {
        return Err(NumError::InvalidCharacter);
    }
    let mut n: i64 = 0;
    for &c in &s[start..] {
        if !c.is_ascii_digit() {
            return Err(NumError::InvalidCharacter);
        }
        n = n * 10 + (c - b'0') as i64;
        let limit = i32::MAX as i64 + i64::from(negative);
        if n > limit {
            return Err(NumError::Overflow);
        }
    }
    let v = if negative { -n } else { n };
    if v < i32::MIN as i64 || v > i32::MAX as i64 {
        return Err(NumError::Overflow);
    }
    Ok(v as i32)
}

fn unsigned_generic(text: &[u8], max: u128) -> Result<u128, NumError> {
    if text.is_empty() {
        return Err(NumError::InvalidCharacter);
    }
    let mut start: usize = 0;
    let negative = text[0] == b'-';
    if negative || text[0] == b'+' {
        start = 1;
    }
    let exp_pos = text[start..]
        .iter()
        .position(|&c| c == b'e' || c == b'E')
        .map(|p| start + p)
        .unwrap_or(text.len());
    let exponent: i64 = if exp_pos < text.len() {
        parse_i32_text(&text[exp_pos + 1..])? as i64
    } else {
        0
    };
    let mut digits: u64 = 0;
    let mut fractional: u64 = 0;
    let mut dot = false;
    let mut nonzero = false;
    for &ch in &text[start..exp_pos] {
        if ch == b'.' && !dot {
            dot = true;
            continue;
        }
        if !ch.is_ascii_digit() {
            return Err(NumError::InvalidCharacter);
        }
        digits += 1;
        if dot {
            fractional += 1;
        }
        nonzero = nonzero || ch != b'0';
    }
    if digits == 0 {
        return Err(NumError::InvalidCharacter);
    }
    if !nonzero {
        return Ok(0);
    }
    if negative {
        return Err(NumError::Overflow);
    }
    let scale = exponent - fractional as i64;
    let discarded: u64 = if scale < 0 { (-scale) as u64 } else { 0 };
    if discarded >= digits {
        return Err(NumError::InvalidNumber);
    }
    let kept = digits - discarded;
    let mut n: u128 = 0;
    let mut index: u64 = 0;
    for &ch in &text[start..exp_pos] {
        if ch == b'.' {
            continue;
        }
        if index < kept {
            let digit = (ch - b'0') as u128;
            if n > (max - digit) / 10 {
                return Err(NumError::Overflow);
            }
            n = n * 10 + digit;
        } else if ch != b'0' {
            return Err(NumError::InvalidNumber);
        }
        index += 1;
    }
    // Any nonzero ordinary integer overflows after at most 20 decimal shifts.
    if scale > 20 {
        return Err(NumError::Overflow);
    }
    let mut shift: i64 = 0;
    while shift < scale {
        if n > max / 10 {
            return Err(NumError::Overflow);
        }
        n *= 10;
        shift += 1;
    }
    Ok(n)
}

pub fn unsigned_u32(v: &Value) -> Result<u32, NumError> {
    let text = number_text(v)?;
    Ok(unsigned_generic(text, u32::MAX as u128)? as u32)
}

pub fn unsigned_u64(v: &Value) -> Result<u64, NumError> {
    let text = number_text(v)?;
    Ok(unsigned_generic(text, u64::MAX as u128)? as u64)
}
