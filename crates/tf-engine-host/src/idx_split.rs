//! TF_DS_IDX_SPLIT: the keyed indexer layers' long rows split by columns over a run's nodes (prompt.zig indexer). The
//! layers before the candidate source take each row's k largest int64 keys (index_score's: a score's bits above its
//! inverted column) and their columns ascending (topk_select_pruned). Every node holds the same index keys and runs
//! the same chunk, so each one scored every column. Split, node g of W scores whole 64-column tiles [c0, c0 + n) of
//! each row with the same launches on the same row blocks (index_score of a column range: its columns' own score bits,
//! each key's column counted from c0), keeps their k largest keys (topk_select_pruned's tile step, then torch's top-k)
//! and moves them to the row's columns (ops.keysRebase: the keys the served scores hold there); the nodes all-gather
//! those keys and topk_select takes the k largest of the W k. Each of a row's k largest keys is among its node's k
//! largest (fewer than k keys of that node's columns lie above it), so the same k keys, and the same columns out, as
//! the served selection over the whole row.
//! Mirrors `families/dsv41/idx_split.zig`.

use std::fmt;

use crate::cuda_runtime::Stream;
use crate::ops::{Ops, OpsError};
use crate::tri::{self, Tri, TritonLaunch};
use crate::tri_index::{self, IndexK, PrunedBufs, TopK, TopKError};

/// TF_DS_IDX_SPLIT=1's least row width (a keyed layer's compressed entries): from it the scores a node leaves to the
/// others outweigh the all-gather and the merge (tf-dsv41-split-bench).
pub const DEFAULT_MIN: usize = 32768;

/// The columns a node scores: [c0, c0 + n).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub c0: usize,
    pub n: usize,
}

/// Node g of `world`'s columns of a row of n: whole 64-column tiles from the row's start, the last node the rest.
pub fn span(n: usize, world: usize, g: usize) -> Span {
    let w = tri::cdiv(tri::cdiv(n, world) as usize, tri_index::TILE) as usize * tri_index::TILE;
    let c0 = n.min(g * w);
    Span {
        c0,
        n: n.min(c0 + w) - c0,
    }
}

/// A row's visible columns among a node's (vis: the row's).
pub fn node_vis(vis: usize, sp: Span) -> i64 {
    vis.saturating_sub(sp.c0).min(sp.n) as i64
}

/// The index keys of a node's columns: the cache's rows from c0 (FP4: codes ID/2 bytes a row, scales ID/32).
pub fn node_keys(k: IndexK, c0: usize, id: usize) -> IndexK {
    match k {
        IndexK::Fp4 { codes, scales } => IndexK::Fp4 {
            codes: codes + (c0 * id / 2) as u64,
            scales: scales + (c0 * id / 32) as u64,
        },
        IndexK::Bf16(p) => IndexK::Bf16(p + (c0 * id * 2) as u64),
    }
}

/// A split's failure: the node's columns are fewer than k, or a launch/top-k step failed.
#[derive(Debug)]
pub enum SplitError {
    SplitTooNarrow,
    Ops(OpsError),
    TopK(TopKError),
}

impl fmt::Display for SplitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SplitError::SplitTooNarrow => write!(f, "split too narrow"),
            SplitError::Ops(e) => write!(f, "{e}"),
            SplitError::TopK(e) => write!(f, "top-k: {e}"),
        }
    }
}

impl std::error::Error for SplitError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            SplitError::SplitTooNarrow => None,
            SplitError::Ops(e) => Some(e),
            SplitError::TopK(e) => Some(e.as_ref()),
        }
    }
}

impl From<OpsError> for SplitError {
    fn from(e: OpsError) -> Self {
        SplitError::Ops(e)
    }
}

impl From<TopKError> for SplitError {
    fn from(e: TopKError) -> Self {
        SplitError::TopK(e)
    }
}

/// A node's part of a chunk's rows (q [rows, IH, ID] fp4_qd's bytes, w [rows, IH], vis [rows] the node's: nodeVis):
/// index_score's keys and tile maxima of its columns in the served row blocks of rb rows (the same blocks, so a row
/// takes the same kernel as served), each block's k largest keys (tri_index.topKeysPruned) into top [rows, k], then
/// moved to the row's columns. keys and tmax: a row block's scratch, as the served path's; vis_blk (int64 [rb]): a
/// block's vis when its view is not 16-byte aligned (prompt.zig visBlock: the kit's variants take VIS aligned).
/// Every TritonLaunch plan is passed to `run` at the call site in launch order, so the eager row copies and the
/// rebase keep their place on the stream.
#[allow(clippy::too_many_arguments)]
pub fn node_top(
    t: &Tri,
    o: &Ops<'_>,
    s: &Stream<'_>,
    q: u64,
    k: IndexK,
    w: u64,
    vis: u64,
    vis_blk: u64,
    sp: Span,
    keys: u64,
    tmax: u64,
    bufs: PrunedBufs,
    top: TopK,
    out: u64,
    rows: usize,
    rb: usize,
    kk: usize,
    ih: usize,
    id: usize,
    run: &mut dyn FnMut(&TritonLaunch) -> Result<(), SplitError>,
) -> Result<(), SplitError> {
    if sp.n < kk {
        return Err(SplitError::SplitTooNarrow);
    }
    let kx = node_keys(k, sp.c0, id);
    let mut r0 = 0usize;
    while r0 < rows {
        let m = rows.min(r0 + rb) - r0;
        let view = vis + (r0 * 8) as u64;
        let vr = if view % 16 == 0 {
            view
        } else {
            o.copy_rows(s, view, m * 8, vis_blk, m * 8, m * 8, 1)?;
            vis_blk
        };
        let plan = tri_index::index_score(
            t,
            q + (r0 * ih * id * 2) as u64,
            kx,
            w + (r0 * ih * 2) as u64,
            vr,
            sp.n,
            keys,
            None,
            true,
            Some(tmax),
            false,
            m,
            ih,
            id,
        );
        run(&plan)?;
        tri_index::top_keys_pruned(
            t,
            keys,
            sp.n,
            tmax,
            kk,
            out + (r0 * kk * 8) as u64,
            bufs,
            top,
            m,
            sp.n,
            &mut |plan| run(plan).map_err(|e| Box::new(e) as TopKError),
        )
        .map_err(SplitError::TopK)?;
        r0 += rb;
    }
    o.keys_rebase(s, out, kk, kk, sp.n, sp.c0, rows)?;
    Ok(())
}

/// The k largest of the nodes' keys: parts [world, rows, k] int64 (node after node, as the all-gather lands them) into
/// merged [rows, world * k], then topk_select's torch steps (torch's top-k and _topk_finish, as the served selection
/// ends) -> out [rows, k]: the k largest keys' columns ascending, -1 at or past vis (the row's). Every TritonLaunch
/// plan is passed to `run` at the call site in launch order.
#[allow(clippy::too_many_arguments)]
pub fn merge(
    t: &Tri,
    o: &Ops<'_>,
    s: &Stream<'_>,
    parts: u64,
    merged: u64,
    world: usize,
    rows: usize,
    kk: usize,
    vis: u64,
    out: u64,
    top: TopK,
    run: &mut dyn FnMut(&TritonLaunch) -> Result<(), SplitError>,
) -> Result<(), SplitError> {
    for g in 0..world {
        o.copy_rows(
            s,
            parts + (g * rows * kk * 8) as u64,
            kk * 8,
            merged + (g * kk * 8) as u64,
            world * kk * 8,
            kk * 8,
            rows,
        )?;
    }
    for plan in tri_index::topk_select_torch(
        t,
        merged,
        world * kk,
        kk,
        vis,
        out,
        top,
        rows,
        world * kk,
    )? {
        run(&plan)?;
    }
    Ok(())
}

/// tf_ds_keys_rebase_kernel's arithmetic on one key (the tests' host model): a node's key of its column j (from c0,
/// below n) as the row's, its score word kept; a pad as it was.
pub fn rebase_key(key: i64, n: usize, c0: usize) -> i64 {
    let u = key as u64;
    if 0xFFFF_FFFFu64 - (u & 0xFFFF_FFFF) >= n as u64 {
        return key;
    }
    (u - c0 as u64) as i64
}

// -- tests: the merge's argument on the host --------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

/// index_score's key of score x at column j (tf_ds_score_key, signed).
fn score_key(x: f32, j: usize) -> i64 {
    let mut bits = x.to_bits();
    if bits == 0x8000_0000 {
        bits = 0;
    }
    let sb = bits as i32;
    let ordered = if sb < 0 { sb ^ 0x7FFF_FFFF } else { sb };
    let high = (ordered as u32) as u64;
    ((high << 32) | (0xFFFF_FFFFu64 - j as u64)) as i64
}

/// topk_select on the host: the k largest keys' columns ascending, -1 at or past vis.
fn select(keys: &[i64], k: usize, vis: usize) -> Vec<i64> {
    let mut sorted = keys.to_vec();
    sorted.sort_unstable_by(|a, b| b.cmp(a));
    let mut cols: Vec<i64> = sorted[..k]
        .iter()
        .map(|&key| (0xFFFF_FFFFu64 - ((key as u64) & 0xFFFF_FFFF)) as i64)
        .collect();
    cols.sort_unstable();
    for c in &mut cols {
        if *c >= vis as i64 {
            *c = -1;
        }
    }
    cols
}

/// A small deterministic PRNG (SplitMix64) for the randomized merge cases.
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn uint_less_than_u8(&mut self, bound: u8) -> u8 {
        (self.next_u64() % bound as u64) as u8
    }

    /// Uniform in [0, 1).
    fn float_norm(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32)
    }
}

/// One row of n keys: topk_select's columns over the whole row against the nodes' merged k largest.
fn merge_case(rng: &mut Rng, world: usize, n: usize, k: usize, case: usize) {
    // scores with ties (a few values), -0 and -inf; rows that see all, most, barely k or fewer than k of the columns;
    // the columns past vis -inf keys, or in odd cases a pad (no column) through each tile wholly past vis
    let vis: usize = match case % 4 {
        0 => n,
        1 => n - n / 3,
        2 => k + case,
        _ => k / 2 + case,
    };
    let pads = case % 2 == 1;
    let pad: i64 = i64::MIN;
    let mut keys = vec![0i64; n];
    for (j, key) in keys.iter_mut().enumerate() {
        let x: f32 = match rng.uint_less_than_u8(8) {
            0 => rng.uint_less_than_u8(4) as f32,
            1 => -0.0,
            2 => f32::NEG_INFINITY,
            _ => rng.float_norm(),
        };
        *key = if pads && (j / tri_index::TILE) * tri_index::TILE >= vis {
            pad
        } else {
            score_key(if j < vis { x } else { f32::NEG_INFINITY }, j)
        };
    }
    let want = select(&keys, k, vis);
    let mut merged: Vec<i64> = Vec::new();
    for g in 0..world {
        // the node's keys: the row's score words above its own inverted columns (pads as they are), its k largest
        let sp = span(n, world, g);
        let mut local = vec![0i64; sp.n];
        for (j, key) in local.iter_mut().enumerate() {
            let row = keys[sp.c0 + j];
            *key = if row == pad {
                pad
            } else {
                (row & !0xFFFF_FFFFi64) | (0xFFFF_FFFFu64 - j as u64) as i64
            };
        }
        local.sort_unstable_by(|a, b| b.cmp(a));
        for &key in &local[..k] {
            let moved = rebase_key(key, sp.n, sp.c0);
            // the key the row holds at its column
            if key != pad {
                let j = (0xFFFF_FFFFu64 - ((key as u64) & 0xFFFF_FFFF)) as usize;
                assert_eq!(keys[sp.c0 + j], moved);
            }
            merged.push(moved);
        }
    }
    let got = select(&merged, k, vis);
    assert_eq!(want, got);
}

    #[test]
    fn a_nodes_columns_whole_tiles_every_column_once_the_last_node_the_rest() {
        for n in [32768usize, 32769, 100_000, 524_287, 4096] {
            for world in [2usize, 4] {
                let mut next = 0usize;
                for g in 0..world {
                    let sp = span(n, world, g);
                    assert_eq!(next, sp.c0);
                    assert_eq!(0, sp.c0 % tri_index::TILE);
                    next = sp.c0 + sp.n;
                }
                assert_eq!(n, next);
            }
        }
        assert_eq!(Span { c0: 24576, n: 8192 }, span(32768, 4, 3));
        assert_eq!(Span { c0: 16384, n: 16384 }, span(32768, 2, 1));
        assert_eq!(0i64, node_vis(1000, Span { c0: 2048, n: 2048 }));
        assert_eq!(952i64, node_vis(3000, Span { c0: 2048, n: 2048 }));
        assert_eq!(2048i64, node_vis(9000, Span { c0: 2048, n: 2048 }));
    }

    #[test]
    fn a_nodes_keys_moved_to_the_rows_columns_the_rows_keys_there_pads_as_they_were() {
        let c0 = 8192usize;
        let n = 4096usize;
        assert_eq!(
            score_key(1.5, c0 + 7),
            rebase_key(score_key(1.5, 7), n, c0)
        );
        assert_eq!(
            score_key(f32::NEG_INFINITY, c0 + 150),
            rebase_key(score_key(f32::NEG_INFINITY, 150), n, c0)
        );
        assert_eq!(
            score_key(-0.0, c0 + n - 1),
            rebase_key(score_key(-0.0, n - 1), n, c0)
        );
        // the largest score word over the smallest inverted column: no borrow into it
        assert_eq!(
            score_key(f32::INFINITY, c0 + n - 1),
            rebase_key(score_key(f32::INFINITY, n - 1), n, c0)
        );
        // no column of the node's: as it was
        assert_eq!(score_key(2.0, n), rebase_key(score_key(2.0, n), n, c0));
        assert_eq!(i64::MIN, rebase_key(i64::MIN, n, c0));
    }

    #[test]
    fn every_nodes_k_largest_keys_moved_and_merged_select_the_rows_columns_as_topk_select_over_the_whole_row() {
        let mut rng = Rng::new(0x1d5_9117);
        for world in [2usize, 4] {
            for n in [4096usize, 5000, 12_345] {
                for case in 0..16 {
                    merge_case(&mut rng, world, n, 64, case);
                }
            }
        }
    }
}
