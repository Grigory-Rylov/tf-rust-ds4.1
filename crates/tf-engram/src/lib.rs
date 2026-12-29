//! Rust port of TensorFold DeepSeek-V4.1's Engram host core.
//!
//! Mirrors `zig/src/families/deepseek_v41/engram_hash.zig`, `engram_host.zig`
//! and the pure parts of `engram_rows.zig` (row quantization, header, table).


pub mod hash;
pub mod host;
pub mod rows;

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngramError {
    #[error("InvalidEngramMetadata")]
    InvalidEngramMetadata,
    #[error("InvalidEngramTokenizer")]
    InvalidEngramTokenizer,
    #[error("InvalidEngramTokenMap")]
    InvalidEngramTokenMap,
    #[error("InvalidEngramToken")]
    InvalidEngramToken,
    #[error("InvalidEngramCompressedId")]
    InvalidEngramCompressedId,
    #[error("InvalidEngramChunk")]
    InvalidEngramChunk,
    #[error("BadEngramHost")]
    BadEngramHost,
    #[error("NotEngram")]
    NotEngram,
    #[error("NotEngramShard")]
    NotEngramShard,
    #[error("BadEngramShard")]
    BadEngramShard,
    #[error("EngramRowOutsideShard")]
    EngramRowOutsideShard,
    #[error("InvalidEngramTable")]
    InvalidEngramTable,
}


pub type Result<T, E = EngramError> = std::result::Result<T, E>;

pub use hash::{History, Layer, TokenMap};
pub use host::{Host, RowSource};
/// The crate's single error type.
pub type EngineError = EngramError;

