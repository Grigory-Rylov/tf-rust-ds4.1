//! Bounds check for prepared-pack JSON before parsing. Mirrors `prepared_json.zig`.

pub const MANIFEST_LIMIT: usize = 1 << 28;
pub const CONFIG_LIMIT: usize = 1 << 24;
pub const DEPTH_LIMIT: usize = 64;
pub const ITEM_LIMIT: usize = 1 << 24;

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreparedJsonError {
    #[error("PreparedJsonTooLarge")]
    PreparedJsonTooLarge,
    #[error("PreparedJsonTooDeep")]
    PreparedJsonTooDeep,
    #[error("BadPreparedManifest")]
    BadPreparedManifest,
}

pub type Result<T, E = PreparedJsonError> = std::result::Result<T, E>;

pub fn check(bytes: &[u8], size_limit: usize) -> Result<()> {
    if bytes.len() > size_limit {
        return Err(PreparedJsonError::PreparedJsonTooLarge);
    }
    let mut stack = [0u8; DEPTH_LIMIT];
    let mut depth = 0usize;
    let mut items = 0usize;
    let mut quoted = false;
    let mut escaped = false;
    for &c in bytes {
        if quoted {
            if escaped {
                escaped = false;
            } else if c == b'\\' {
                escaped = true;
            } else if c == b'"' {
                quoted = false;
            }
            continue;
        }
        match c {
            b'"' => quoted = true,
            b'{' | b'[' => {
                if depth == stack.len() {
                    return Err(PreparedJsonError::PreparedJsonTooDeep);
                }
                stack[depth] = c;
                depth += 1;
                items += 1;
            }
            b'}' | b']' => {
                if depth == 0 {
                    return Err(PreparedJsonError::BadPreparedManifest);
                }
                depth -= 1;
                let open = if c == b'}' { b'{' } else { b'[' };
                if stack[depth] != open {
                    return Err(PreparedJsonError::BadPreparedManifest);
                }
            }
            b',' | b':' => items += 1,
            _ => {}
        }
        if items > ITEM_LIMIT {
            return Err(PreparedJsonError::PreparedJsonTooLarge);
        }
    }
    if quoted || depth != 0 {
        return Err(PreparedJsonError::BadPreparedManifest);
    }
    Ok(())
}
