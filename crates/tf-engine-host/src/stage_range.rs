//! The text-only 32/8 DeepSeek-V4.1 split: CUDA front (layers 0..31) -> Metal tail (layers 32..39 + head).
//! Mirrors `stage_range.zig`.

use tf_config::{Config, Format};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Rank {
    SparkA,
    SparkB,
    Studio,
}

impl Rank {
    pub const fn index(self) -> usize {
        match self {
            Rank::SparkA => 0,
            Rank::SparkB => 1,
            Rank::Studio => 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub first: u32,
    pub end: u32,
}

pub const RANGES: [Range; 3] = [
    Range { first: 0, end: 14 },
    Range { first: 14, end: 32 },
    Range { first: 32, end: 40 },
];
pub const FRONT_END: u32 = 32;
pub const MAX_CONTEXT: u32 = 1_048_576;
pub const MAX_WINDOW: u32 = 128;

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum StageError {
    #[error("UnsupportedStageCheckpoint")]
    UnsupportedStageCheckpoint,
}

pub fn validate(c: &Config) -> Result<(), StageError> {
    if c.format != Format::Exl3
        || c.layers != RANGES[2].end
        || c.hidden != 5120
        || c.hc_mult != 4
        || c.head_dim != 512
        || c.index_dim != 128
        || c.candidate_source != 20
        || c.candidate_blocks != 2048
        || c.candidate_block_size != 8
        || c.compress_ratio(20) != 1
        || c.kv_source(RANGES[2].first) != Some(20)
        || !c.is_index_source(RANGES[1].first)
        || !c.is_index_source(RANGES[2].first)
    {
        return Err(StageError::UnsupportedStageCheckpoint);
    }
    Ok(())
}
