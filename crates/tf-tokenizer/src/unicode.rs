//! Unicode tables and helpers for the tokenizer.
//!
//! Mirrors `zig/src/core/tokenizer/unicode.zig` (Unicode 16.0.0 general categories and White_Space).

use crate::unicode_data::{CATEGORIES, CATEGORY_RUNS};

/// General category index into `CATEGORIES`.
pub const CN: u8 = 0;
pub const LU: u8 = 1;
pub const LL: u8 = 2;
pub const LT: u8 = 3;
pub const LM: u8 = 4;
pub const LO: u8 = 5;
pub const MN: u8 = 6;
pub const MC: u8 = 7;
pub const ME: u8 = 8;
pub const ND: u8 = 9;
pub const NL: u8 = 10;
pub const NO: u8 = 11;
pub const PC: u8 = 12;
pub const PD: u8 = 13;
pub const PS: u8 = 14;
pub const PE: u8 = 15;
pub const PI: u8 = 16;
pub const PF: u8 = 17;
pub const PO: u8 = 18;
pub const SM: u8 = 19;
pub const SC: u8 = 20;
pub const SK: u8 = 21;
pub const SO: u8 = 22;
pub const ZS: u8 = 23;
pub const ZL: u8 = 24;
pub const ZP: u8 = 25;
pub const CC: u8 = 26;
pub const CF: u8 = 27;
pub const CS: u8 = 28;
pub const CO: u8 = 29;

const fn bit(cat: u8) -> u32 {
    1u32 << cat
}

pub const LETTER: u32 = bit(LU) | bit(LL) | bit(LT) | bit(LM) | bit(LO);
pub const MARK: u32 = bit(MN) | bit(MC) | bit(ME);
pub const NUMBER: u32 = bit(ND) | bit(NL) | bit(NO);
pub const PUNCTUATION: u32 = bit(PC) | bit(PD) | bit(PS) | bit(PE) | bit(PI) | bit(PF) | bit(PO);
pub const SYMBOL: u32 = bit(SM) | bit(SC) | bit(SK) | bit(SO);
pub const SEPARATOR: u32 = bit(ZS) | bit(ZL) | bit(ZP);
pub const OTHER: u32 = bit(CC) | bit(CF) | bit(CS) | bit(CO) | bit(CN);

/// General category of `cp`.
pub fn category(cp: u32) -> u8 {
    let runs = &CATEGORY_RUNS;
    let mut lo = 0usize;
    let mut hi = runs.len();
    while hi - lo > 1 {
        let mid = (lo + hi) / 2;
        if (runs[mid] >> 5) <= cp {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    (runs[lo] & 31) as u8
}

/// White_Space: Oniguruma's `\s` and Rust's `char::is_whitespace` agree on this set.
pub fn is_space(cp: u32) -> bool {
    if cp < 0x80 {
        return (9..=13).contains(&cp) || cp == 32;
    }
    cp == 0x85 || (bit(category(cp)) & SEPARATOR != 0)
}

/// Decodes one character of valid UTF-8 at byte offset `i`.
#[inline]
pub fn decode_at(s: &[u8], i: usize) -> (u32, usize) {
    let b = s[i];
    if b < 0x80 {
        (b as u32, 1)
    } else if b < 0xE0 {
        (
            ((b & 0x1F) as u32) << 6 | (s[i + 1] & 0x3F) as u32,
            2,
        )
    } else if b < 0xF0 {
        (
            ((b & 0x0F) as u32) << 12
                | ((s[i + 1] & 0x3F) as u32) << 6
                | (s[i + 2] & 0x3F) as u32,
            3,
        )
    } else {
        (
            ((b & 0x07) as u32) << 18
                | ((s[i + 1] & 0x3F) as u32) << 12
                | ((s[i + 2] & 0x3F) as u32) << 6
                | (s[i + 3] & 0x3F) as u32,
            4,
        )
    }
}

/// Name of a category index (for tests/diagnostics).
pub fn category_name(cat: u8) -> &'static str {
    CATEGORIES[cat as usize]
}
