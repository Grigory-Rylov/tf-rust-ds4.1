//! Rust port of TensorFold DeepSeek-V4.1's Engram host core.
//!
//! Mirrors `zig/src/families/deepseek_v41/engram_hash.zig`, `engram_host.zig`
//! and the pure parts of `engram_rows.zig` (row quantization, header, table).

use std::fmt;

pub mod hash;
pub mod host;
pub mod rows;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngramError {
    InvalidEngramMetadata,
    InvalidEngramTokenizer,
    InvalidEngramTokenMap,
    InvalidEngramToken,
    InvalidEngramCompressedId,
    InvalidEngramChunk,
    BadEngramHost,
    NotEngram,
    NotEngramShard,
    BadEngramShard,
    EngramRowOutsideShard,
    InvalidEngramTable,
}

impl fmt::Display for EngramError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for EngramError {}

pub type Result<T, E = EngramError> = std::result::Result<T, E>;

pub use hash::{History, Layer, TokenMap};
pub use host::{Host, RowSource};
