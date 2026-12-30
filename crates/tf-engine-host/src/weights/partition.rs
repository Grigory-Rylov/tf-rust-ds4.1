//! Tensor-parallel width shares: whole 128-column blocks (EXL3) or 64-column MMA blocks (release FP8).
//! Mirrors the pure share rules of `partition.zig`.

use tf_config::{Config, Format};

use crate::exl3_layout::{Exl3LayoutError, Group, Part, Span, Split};
use crate::mesh_shard::canon_partition;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Share {
    pub lo: u32,
    pub len: u32,
}

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartitionError {
    #[error("SplitNotOnBlocks")]
    SplitNotOnBlocks,
    #[error("SplitNotOnGroups")]
    SplitNotOnGroups,
}

/// A rank's whole 128-column blocks of `width`, the remainder to the low ranks.
pub fn share(width: u32, rank: usize, world: usize) -> Result<Share, PartitionError> {
    share_on(width, 128, rank, world)
}

/// A rank's whole `unit`-column blocks of `width`, the remainder to the low ranks.
pub fn share_on(
    width: u32,
    unit: u32,
    rank: usize,
    world: usize,
) -> Result<Share, PartitionError> {
    if world == 0
        || unit == 0
        || rank >= world
        || width % unit != 0
        || ((width / unit) as usize) < world
    {
        return Err(PartitionError::SplitNotOnBlocks);
    }
    let blocks = (width / unit) as usize;
    let base = blocks / world;
    let extra = blocks % world;
    let lo = (rank * base + rank.min(extra)) * unit as usize;
    let len = (base + usize::from(rank < extra)) * unit as usize;
    Ok(Share {
        lo: lo as u32,
        len: len as u32,
    })
}

/// The expert-width block a format's kernels split on: EXL3 tiles are 128 wide, the release's MMA blocks 64.
pub fn expert_unit(format: Format) -> u32 {
    match format {
        Format::Exl3 => 128,
        Format::ReleaseFp8 => 64,
    }
}

/// A rank's share of the routed and shared experts' width for the checkpoint's format.
pub fn expert_share(c: &Config, rank: usize, world: usize) -> Result<Share, PartitionError> {
    share_on(c.expert_width, expert_unit(c.format), rank, world)
}

/// A rank's whole output groups by canon's rule: heads, `wq_b` columns and `wo_b` rows all follow them.
pub fn output_groups(groups: u32, rank: usize, world: usize) -> Result<Share, PartitionError> {
    if world == 0 || world > 256 || rank >= world || groups < world as u32 {
        return Err(PartitionError::SplitNotOnGroups);
    }
    let weights = vec![1u64; world];
    let ranges = canon_partition(groups, &weights);
    let r = ranges[rank];
    Ok(Share {
        lo: r.begin,
        len: r.len(),
    })
}

/// A rank's slice of `width` elements laid out by output group.
pub fn output_share(
    width: u32,
    groups: u32,
    rank: usize,
    world: usize,
) -> Result<Share, PartitionError> {
    if groups == 0 || width % groups != 0 {
        return Err(PartitionError::SplitNotOnGroups);
    }
    let g = output_groups(groups, rank, world)?;
    let per = width / groups;
    Ok(Share {
        lo: g.lo * per,
        len: g.len * per,
    })
}

pub fn group(
    g: Group,
    split: Split,
    rank: u32,
    world: u32,
) -> Result<Part, Exl3LayoutError> {
    if split == Split::Whole {
        return g.part(split, rank, world);
    }
    let width = if split == Split::Row { g.k() } else { g.n() };
    let s = share(width, rank as usize, world as usize)
        .map_err(|_| Exl3LayoutError::SplitNotOnBlocks)?;
    slice(g, split, s, rank, world)
}

/// `group`, with the split following whole output groups and still on whole blocks.
pub fn output_group(
    g: Group,
    split: Split,
    groups: u32,
    rank: u32,
    world: u32,
) -> Result<Part, Exl3LayoutError> {
    if split == Split::Whole {
        return g.part(split, rank, world);
    }
    let width = if split == Split::Row { g.k() } else { g.n() };
    let s = output_share(width, groups, rank as usize, world as usize)
        .map_err(|_| Exl3LayoutError::SplitNotOnBlocks)?;
    if s.lo % 128 != 0 || s.len % 128 != 0 {
        return Err(Exl3LayoutError::SplitNotOnBlocks);
    }
    slice(g, split, s, rank, world)
}

fn slice(
    g: Group,
    split: Split,
    s: Share,
    rank: u32,
    world: u32,
) -> Result<Part, Exl3LayoutError> {
    let mut p = g.part(Split::Whole, rank, world)?;
    let tiles = s.len / 16;
    if split == Split::Row {
        p.group.k_tiles = tiles;
        let row = g.n_tiles as u64 * g.tile_bytes();
        p.trellis = Span {
            offset: (s.lo / 16) as u64 * row,
            len: tiles as u64 * row,
            stride: 0,
            count: 1,
        };
        p.suh = Span {
            offset: 2 * s.lo as u64,
            len: 2 * s.len as u64,
            stride: 0,
            count: 1,
        };
    } else {
        p.group.n_tiles = tiles;
        p.trellis = Span {
            offset: (s.lo / 16) as u64 * g.tile_bytes(),
            len: tiles as u64 * g.tile_bytes(),
            stride: g.n_tiles as u64 * g.tile_bytes(),
            count: g.k_tiles as u64,
        };
        p.svh = Span {
            offset: 2 * s.lo as u64,
            len: 2 * s.len as u64,
            stride: 0,
            count: 1,
        };
    }
    Ok(p)
}
