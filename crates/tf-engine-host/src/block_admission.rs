//! Decode admission bounds every scratch dimension before emitting a view or launch.
//! Mirrors `block_admission.zig`.

use tf_config::Config;

use crate::partition;

pub const BMQ: u32 = 32;

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockAdmissionError {
    #[error("BadWorld")]
    BadWorld,
    #[error("UnsupportedPrefillHeads")]
    UnsupportedPrefillHeads,
    #[error("InvalidBlock")]
    InvalidBlock,
}

/// Serving needs the even split: three ranks plan and write rank files, but have no exchanges yet.
pub fn serving(c: &Config, world: u32) -> Result<(), BlockAdmissionError> {
    if world == 0 || c.heads % world != 0 || c.o_groups % world != 0 {
        return Err(BlockAdmissionError::BadWorld);
    }
    Ok(())
}

pub fn native_prefill(c: &Config, world: u32) -> Result<(), BlockAdmissionError> {
    if world == 0 || c.heads % world != 0 {
        return Err(BlockAdmissionError::BadWorld);
    }
    let tile = BMQ;
    let heads_per_rank = c.heads / world;
    if heads_per_rank != 16 && heads_per_rank % tile != 0 {
        return Err(BlockAdmissionError::UnsupportedPrefillHeads);
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Options {
    pub world: u32,
    pub rank: u32,
    pub expert_rows: i64,
    pub dspark_rows: i64,
    pub branch_rows: i64,
    pub prefill_rows: i64,
    pub image_rows: i64,
    pub expert_topp: Option<f64>,
}

pub fn options(
    c: &Config,
    o: Options,
    layers: &[u32],
    n: i64,
) -> Result<(), BlockAdmissionError> {
    let part = partition::expert_share(c, o.rank as usize, o.world as usize)
        .map_err(|_| BlockAdmissionError::InvalidBlock)?;
    if o.expert_rows < 0
        || o.dspark_rows < 0
        || o.branch_rows < 0
        || o.prefill_rows < 0
        || o.image_rows < -1
    {
        return Err(BlockAdmissionError::InvalidBlock);
    }
    for &l in layers {
        if l >= c.all_layers() {
            return Err(BlockAdmissionError::InvalidBlock);
        }
        let rows = if c.is_backbone(l) {
            o.expert_rows
        } else {
            o.dspark_rows
        };
        if rows < n {
            return Err(BlockAdmissionError::InvalidBlock);
        }
    }
    for (rows, cap) in [
        (o.expert_rows, c.topk as i64 + 1),
        (o.dspark_rows, c.dspark_topk as i64 + 1),
    ] {
        let slots = rows
            .checked_mul(cap)
            .ok_or(BlockAdmissionError::InvalidBlock)?;
        let width = (8 * part.len as i64).max(c.hidden as i64);
        let items = slots
            .checked_mul(width)
            .ok_or(BlockAdmissionError::InvalidBlock)?;
        items
            .checked_mul(4)
            .ok_or(BlockAdmissionError::InvalidBlock)?;
    }
    if let Some(p) = o.expert_topp {
        if !p.is_finite() || p <= 0.0 || p > 1.0 {
            return Err(BlockAdmissionError::InvalidBlock);
        }
    }
    Ok(())
}

pub fn tensor(shape: &[i64], bytes: u64) -> Result<(), BlockAdmissionError> {
    let mut elements: i64 = 1;
    for &dim in shape.iter().rev() {
        if dim < 0 {
            return Err(BlockAdmissionError::InvalidBlock);
        }
        elements = elements
            .checked_mul(dim)
            .ok_or(BlockAdmissionError::InvalidBlock)?;
    }
    (elements as u64)
        .checked_mul(bytes)
        .ok_or(BlockAdmissionError::InvalidBlock)?;
    Ok(())
}

pub fn view(
    shape: &[i64],
    stride: &[i64],
    offset: i64,
    bytes: u64,
) -> Result<(), BlockAdmissionError> {
    if shape.len() != stride.len() || offset < 0 {
        return Err(BlockAdmissionError::InvalidBlock);
    }
    for (&n, &s) in shape.iter().zip(stride) {
        if n < 0 || s < 0 {
            return Err(BlockAdmissionError::InvalidBlock);
        }
    }
    if shape.contains(&0) {
        return Ok(());
    }
    let mut last: u64 = 0;
    for (&n, &s) in shape.iter().zip(stride) {
        let reach = (n as u64 - 1)
            .checked_mul(s as u64)
            .ok_or(BlockAdmissionError::InvalidBlock)?;
        last = last
            .checked_add(reach)
            .ok_or(BlockAdmissionError::InvalidBlock)?;
    }
    let count = last
        .checked_add(1)
        .ok_or(BlockAdmissionError::InvalidBlock)?;
    let size = count
        .checked_mul(bytes)
        .ok_or(BlockAdmissionError::InvalidBlock)?;
    (offset as u64)
        .checked_add(size)
        .ok_or(BlockAdmissionError::InvalidBlock)?;
    Ok(())
}
