//! Neutral table identities for resident separate arrays and packed per-rank rows.
//! Mirrors the pure host parts of `engram_tables.zig`.

use tf_config::Config;
use tf_engram::host::{Host, MAX_COLS, MAX_LAYERS, MAX_NGRAM};
use tf_engram::EngramError;
use tf_safetensors::DType;

use crate::pack::{Info, Pack, PackError};

/// A rank's packed rows of one Engram layer: rank `rank` of `world`, global rows `[lo, hi)` of `total`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub rank: u32,
    pub world: u32,
    pub lo: u64,
    pub hi: u64,
    pub total: u64,
}

impl Span {
    /// The whole table as rank 0 of 1.
    pub fn whole(rows: u64) -> Self {
        Self {
            rank: 0,
            world: 1,
            lo: 0,
            hi: rows,
            total: rows,
        }
    }
}

/// Rank `rank` of `world`'s global rows of Engram layer `layer`: its whole hash columns
/// (`engram_host.head_shard`).
pub fn rank_rows(c: &Config, layer: u32, rank: u32, world: u32) -> Result<Span, EngramError> {
    let ids = &c.engram_layers;
    let li = ids
        .iter()
        .position(|&l| l == layer)
        .ok_or(EngramError::NotEngram)?;
    if world == 0
        || rank >= world
        || ids.len() > MAX_LAYERS
        || c.engram_max_ngram < 2
        || c.engram_max_ngram > MAX_NGRAM as u32
    {
        return Err(EngramError::BadEngramHost);
    }
    let mut h = Host {
        layer_ids: ids.clone(),
        max_ngram: c.engram_max_ngram,
        heads: c.engram_heads,
        token_map: Vec::new(),
        pad_id: 0,
        map_bytes: None,
        mult: [[0; MAX_NGRAM]; MAX_LAYERS],
        primes: [[0; MAX_COLS]; MAX_LAYERS],
        offsets: [[0; MAX_COLS]; MAX_LAYERS],
    };
    let n = h.cols();
    if n == 0 || n > MAX_COLS as u32 {
        return Err(EngramError::BadEngramHost);
    }
    h.layout(c.engram_vocab);
    let total = (h.offsets[li][n as usize - 1] + h.primes[li][n as usize - 1]) as u64;
    let (h0, nh) = h.head_shard(rank, world);
    let at = |col: u32| -> u64 {
        if col < n {
            h.offsets[li][col as usize] as u64
        } else {
            total
        }
    };
    Ok(Span {
        rank,
        world,
        lo: at(h0),
        hi: at(h0 + nh),
        total,
    })
}

/// One Engram layer's E4M3 code table and its rowwise E8M0 scales.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub layer: u32,
    pub rows: u64,
    pub weight: Info,
    pub scale: Info,
}

impl Plan {
    pub fn from_pack(pack: &Pack, layer: u32, rows: u64) -> Result<Plan, PackError> {
        if rows == 0 || rows > u32::MAX as u64 {
            return Err(PackError::InvalidEngramTable);
        }
        let rows = rows as usize;
        let weight = pack.need(&format!("layers.{layer}.engram.embed.weight"))?;
        let scale = pack.need(&format!("layers.{layer}.engram.embed.scale"))?;
        if !weight.is(DType::F8E4M3, &[rows, 256]) || !scale.is(DType::F8E8M0, &[rows, 8]) {
            return Err(PackError::InvalidEngramTable);
        }
        Ok(Plan {
            layer,
            rows: rows as u64,
            weight,
            scale,
        })
    }
}
