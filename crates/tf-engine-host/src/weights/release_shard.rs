//! The release format's cuts, declared once on the mesh: output groups, expert width and ids, vocabulary.
//! Mirrors `release_shard.zig`.

use tf_config::Config;

use crate::mesh_shard::{range, Axis, Decl, Error as ShardError, Group, Kind};
use crate::partition::Share;

/// Expert-width elements a rank takes whole: two 32-wide blocks, the K step of the release's MMA tiles.
pub const EXPERT_UNIT: u64 = 64;
/// Vocabulary rows a rank takes whole (the logits gather's blocks).
pub const VOCAB_UNIT: u64 = 128;

/// One rank's cuts of the release: tensor-parallel shares and the expert ids it holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cuts {
    /// whole output groups: wq_b rows, wo_a groups, wo_b columns and the sinks follow them
    pub groups: Share,
    /// each expert's and the shared expert's width (w1 / w3 rows, w2 columns)
    pub width: Share,
    /// the expert ids whose weights this rank holds (every expert at expert degree 1)
    pub ids: Share,
    /// the head's and the embedding's rows
    pub vocab: Share,
}

impl Cuts {
    /// Rank `rank` of a tensor group of `world` (pipeline stages plan their own blocks; expert degree 1).
    pub fn of(c: &Config, rank: u32, world: u32) -> Result<Cuts, ShardError> {
        Self::at(
            c,
            crate::mesh_shard::tensor_group(rank, world),
            Group {
                axis: Axis::Expert,
                rank: 0,
                world: 1,
                first: 0,
                stride: 1,
            },
            c.experts,
        )
    }

    /// The cuts of `tensor`'s rank, and of `experts`' rank over `count` experts.
    pub fn at(
        c: &Config,
        tensor: Group,
        experts: Group,
        count: u32,
    ) -> Result<Cuts, ShardError> {
        Ok(Cuts {
            groups: span(Decl::new(Kind::Column, 1), c.o_groups, tensor)?,
            width: span(
                Decl::new(Kind::Column, EXPERT_UNIT),
                c.expert_width,
                tensor,
            )?,
            ids: span(Decl::new(Kind::Column, 1), count, experts)?,
            vocab: span(Decl::new(Kind::Vocab, VOCAB_UNIT), c.vocab, tensor)?,
        })
    }

    /// The rank's rows of a matrix laid out by output group (`width` elements, `groups` equal parts).
    pub fn by_groups(&self, width: u32, groups: u32) -> Share {
        let per = width / groups;
        Share {
            lo: self.groups.lo * per,
            len: self.groups.len * per,
        }
    }
}

fn span(d: Decl, extent: u32, g: Group) -> Result<Share, ShardError> {
    let r = range(&d, extent as u64, g)?;
    Ok(Share {
        lo: r.lo as u32,
        len: r.len() as u32,
    })
}
