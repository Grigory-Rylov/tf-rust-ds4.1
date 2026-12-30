//! Launch shape shared by the Metal checkpoint check and the CSA2 prompt encoder.
//! Mirrors `attn_shape.zig`.

/// Heads per simdgroup in the Metal CSA2 prompt kernel.
pub const HEADS_PER_GROUP: u32 = 2;

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttnShapeError {
    #[error("UnsupportedAttentionHeadCount")]
    UnsupportedAttentionHeadCount,
}

pub fn check(heads: u32) -> Result<(), AttnShapeError> {
    if heads == 0 || heads % HEADS_PER_GROUP != 0 {
        return Err(AttnShapeError::UnsupportedAttentionHeadCount);
    }
    Ok(())
}
