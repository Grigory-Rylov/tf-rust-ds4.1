//! Rust port of TensorFold's DeepSeek-V4.1 tokenizer.
//!
//! Mirrors:
//! - `zig/src/core/tokenizer/unicode.zig` + `unicode_data.zig`
//! - `zig/src/families/deepseek_v41/serve/encoder.zig`
//! - `zig/src/families/deepseek_v41/serve/tokenizer.zig`

pub mod encoder;
pub mod tokenizer;
pub mod unicode;
pub mod unicode_data;

pub use encoder::Encoder;
pub use tokenizer::{
    Detokenizer, Hit, Id, LoadError, Merges, Tokenizer, TokenizerError, Trie, CJK, CRLF, L, M,
    MISSING, N, P, S, WS,
};

#[cfg(test)]
mod tests {
    use super::*;

    const MINI_JSON: &str = r#"{"added_tokens":[{"id":9,"content":"<s>","special":true,"normalized":false},{"id":10,"content":"<u>","special":false,"normalized":true}],
 "model":{"type":"BPE","vocab":{"a":0,"b":1,"Ġ":2,"ab":3,"Ġa":4,"Ġab":5,"1":6,"2":7,"12":8},"merges":["Ġ a","a b","Ġa b","1 2"]}}"#;

    #[test]
    fn byte_level_bpe_with_merges_in_rank_order_and_decode() {
        let t = Tokenizer::parse(MINI_JSON).unwrap();
        let ids = t.encode_alloc("ab ab<s>121<u>".as_bytes());
        assert_eq!(ids, vec![3, 5, 9, 8, 6, 10]);
        let text = t.decode_alloc(&ids);
        assert_eq!(String::from_utf8(text).unwrap(), "ab ab<s>121<u>");
    }

    #[test]
    fn detokenizer_holds_a_split_character_and_replaces_invalid_bytes() {
        let mut d = Detokenizer::new();
        let mut out = Vec::new();
        for &b in b"\xe4\xbd" {
            d.byte(b, &mut out);
        }
        assert!(d.pending() && out.is_empty());
        d.byte(0xa0, &mut out);
        assert_eq!(String::from_utf8(out.clone()).unwrap(), "你");
        for &b in b"\xe4x\xff\xf0\x9f" {
            d.byte(b, &mut out);
        }
        d.flush(&mut out);
        assert_eq!(
            String::from_utf8(out).unwrap(),
            "你\u{FFFD}x\u{FFFD}\u{FFFD}"
        );
    }

    #[test]
    fn unicode_categories_and_spaces_follow_unicode_16() {
        use unicode::*;
        assert_eq!(category('A' as u32), LU);
        assert_eq!(category(0x4E00), LO);
        assert_eq!(category(0x105C0), LO);
        assert_eq!(category(0x323B0), CN);
        assert_eq!(category(0x1F600), SO);
        assert_eq!(category(0x10FFFD), CO);
        assert!(is_space(0x3000) && is_space(0x85) && is_space(0x2029));
        assert!(!is_space(0x200B) && !is_space(0x1C));
    }

    #[test]
    fn out_of_range_ids_decode_to_nothing() {
        let t = Tokenizer::parse(MINI_JSON).unwrap();
        assert_eq!(t.decode_alloc(&[u32::MAX, 999]), Vec::<u8>::new());
        assert_eq!(t.token_string(999), "");
        assert!(!t.is_special(999));
    }
}

/// The crate's single error type: every module error converts into it.
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error(transparent)]
    Tokenizer(#[from] tokenizer::TokenizerError),
    #[error(transparent)]
    Load(#[from] tokenizer::LoadError),
}

