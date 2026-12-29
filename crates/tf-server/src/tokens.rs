//! The reply's token ids hashed: drafted and `"draft": false` replies must match.
//! Mirrors `tokens.zig` tokenSha256/tokenSha.

use sha2::{Digest, Sha256};

fn hex_lower(bytes: &[u8]) -> Vec<u8> {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = Vec::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize]);
        out.push(HEX[(b & 0x0f) as usize]);
    }
    out
}

/// SHA-256 over the decimal ids joined by commas, as 64 lowercase hex bytes.
pub fn token_sha256(tokens: &[u32]) -> Vec<u8> {
    let mut h = Sha256::new();
    for (i, &t) in tokens.iter().enumerate() {
        if i > 0 {
            h.update(b",");
        }
        h.update(t.to_string().as_bytes());
    }
    hex_lower(&h.finalize())
}

/// The existing short token fingerprint remains available to clients.
pub fn token_sha(tokens: &[u32]) -> Vec<u8> {
    token_sha256(tokens)[..12].to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_token_sha_hashes_decimal_ids_with_commas() {
        let ids = [1u32, 23, 456, 0xffff_ffff];
        assert_eq!(
            String::from_utf8(token_sha256(&ids)).unwrap(),
            "59ce3a8d28d46b5fe396be42f190dd3dd26a64b88007ad56d7cd3609fd42bf8c"
        );
        assert_eq!(token_sha256(&ids)[..12], token_sha(&ids)[..]);
        assert_eq!(
            String::from_utf8(token_sha256(&[])).unwrap(),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_ne!(token_sha256(&[1, 23]), token_sha256(&[12, 3]));
    }
}
