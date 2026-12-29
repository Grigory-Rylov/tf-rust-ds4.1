//! The indexer launches: the compressed keys' scores (a row a program in decode windows, row tiles in prompt
//! chunks), their top-k keys and tile maxima, the pool-only keys and the selection, each as its Python wrapper does.
//! Mirrors `tri_index.zig`.

use std::ffi::c_void;

use crate::aot_key::{self, ptr as p, Arg, Const};
use crate::tri::{self, Tri, TritonLaunch};

/// kernels.DECODE_ROWS: calls of at most this many rows take the row-invariant kernels.
pub const DECODE_ROWS: usize = 16;
/// The score kernels' key tile: index_score's bn and TOPK_PRUNE_BN (the tile maxima's).
pub const TILE: usize = 64;
/// kernels.TOPK_FUSED_MAX: keys a row the fused selection takes at most.
pub const TOPK_FUSED_MAX: usize = 4096;
/// kernels.IDX_RB with IDX_TREE on: prompt chunks' scores one row a program.
const IDX_RB: usize = 1;
/// What topk_select_pruned's `every` holds in each row: a visible count past every tile position.
pub const EVERY_VIS: i64 = 1 << 40;

fn ci(name: &str, v: usize) -> Const {
    aot_key::ci(name, v as i64)
}

fn cb(name: &str, v: bool) -> Const {
    aot_key::ci(name, v as i64)
}

fn int(name: &str, v: usize) -> Arg {
    aot_key::int(name, v as i32)
}

/// kernels._pow2.
fn pow2(n: usize) -> bool {
    n > 0 && n & (n - 1) == 0
}

/// index_score's k: the indexer's keys, a packed FP4 pair (codes u8 [N, ID/2], E8M0 scales u8 [N, ID/32]) or bf16 [N, ID].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IndexK {
    Fp4 { codes: u64, scales: u64 },
    Bf16(u64),
}

impl IndexK {
    fn ty(self) -> &'static str {
        if matches!(self, IndexK::Fp4 { .. }) {
            "*u8"
        } else {
            "*bf16"
        }
    }

    fn codes(self) -> u64 {
        match self {
            IndexK::Fp4 { codes, .. } => codes,
            IndexK::Bf16(a) => a,
        }
    }

    fn scales(self) -> u64 {
        match self {
            IndexK::Fp4 { scales, .. } => scales,
            IndexK::Bf16(a) => a,
        }
    }
}

/// index_keys' cand: the candidate pool's block mask (bool [R, >= cdiv(n, cand_block)], read as u8) and its row stride.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Cand {
    pub mask: u64,
    pub stride: usize,
}

/// index_score: q [R, IH, ID], k, w [R, IH], vis [R] -> out [R, n] fp32 scores; `keys`: int64 keys; `tmax`: tile maxima.
#[allow(clippy::too_many_arguments)]
pub fn index_score(
    t: &Tri,
    q: u64,
    k: IndexK,
    w: u64,
    vis: u64,
    n: usize,
    out: u64,
    base: Option<u64>,
    keys: bool,
    tmax: Option<u64>,
    rowwise: bool,
    rows: usize,
    ih: usize,
    id: usize,
) -> TritonLaunch {
    let nt = tri::cdiv(n, TILE);
    let ot: &str = if keys { "*i64" } else { "*fp32" };
    // tmax [R, cdiv(n, 64)] int64 (its maxima only with keys); without it the kernel gets out there
    let tm = p(
        "TMAX",
        if tmax.is_some() { "*i64" } else { ot },
        tmax.unwrap_or(out),
    );
    if rows <= DECODE_ROWS || rowwise {
        // base [R]: each row's first pool row (concurrent rounds); vis stands in for it and for the candidate mask
        // HAS_CAND, CB and DEAD_PAD at the kernel's defaults (index_score passes none of them)
        // SKIP_DEAD: switch "tile_skip" (served on), a tile wholly at or past vis skips its dots
        return t.run(
            "_index_score",
            [tri::u(rows), nt, 1],
            vec![
                p("Q", "*bf16", q),
                p("K", k.ty(), k.codes()),
                p("KS", k.ty(), k.scales()),
                p("Wt", "*bf16", w),
                p("VIS", "*i64", vis),
                p("OUT", ot, out),
                int("n", n),
                p("KB", "*i64", base.unwrap_or(vis)),
                p("CAND", "*i64", vis),
                int("cs", 0),
                tm,
                int("nt", nt as usize),
            ],
            vec![
                ci("IH", ih),
                ci("ID", id),
                ci("BN", TILE),
                cb("PACKED", matches!(k, IndexK::Fp4 { .. })),
                cb("HAS_BASE", base.is_some()),
                t.pdl_const(),
                cb("HAS_CAND", false),
                ci("CB", 8),
                cb("KEYS", keys),
                cb("HAS_TMAX", tmax.is_some() && keys),
                cb("SKIP_DEAD", true),
                cb("DEAD_PAD", false),
            ],
        );
    }
    assert!(base.is_none());
    t.run(
        "_index_score_rows",
        [tri::cdiv(rows, IDX_RB), nt, 1],
        vec![
            p("Q", "*bf16", q),
            p("K", k.ty(), k.codes()),
            p("KS", k.ty(), k.scales()),
            p("Wt", "*bf16", w),
            p("VIS", "*i64", vis),
            p("OUT", ot, out),
            int("n", n),
            int("rows", rows),
            tm,
            int("nt", nt as usize),
        ],
        vec![
            ci("IH", ih),
            ci("ID", id),
            ci("BN", TILE),
            ci("RB", IDX_RB),
            cb("PACKED", matches!(k, IndexK::Fp4 { .. })),
            cb("KEYS", keys),
            cb("HAS_TMAX", tmax.is_some() && keys),
            cb("TREE", true),
        ],
    )
}

/// index_keys: index_score's int64 keys (decode windows), apply_candidates' mask folded in; pruned_k: topk_select_pruned's k.
#[allow(clippy::too_many_arguments)]
pub fn index_keys(
    t: &Tri,
    q: u64,
    k: IndexK,
    w: u64,
    vis: u64,
    n: usize,
    base: Option<u64>,
    cand: Option<Cand>,
    cand_block: usize,
    tmax: Option<u64>,
    pruned_k: usize,
    out: u64,
    rows: usize,
    ih: usize,
    id: usize,
) -> TritonLaunch {
    assert!(rows <= DECODE_ROWS);
    let nt = tri::cdiv(n, TILE);
    // switch "tile_skip" (served on): dead tiles skip their dots, and write no keys when only the pruned selection reads
    let skip = true;
    // the mask as u8 (cand.view(torch.uint8)), its row stride; without one vis stands in, stride 0
    let cv = match cand {
        Some(m) => p("CAND", "*u8", m.mask),
        None => p("CAND", "*i64", vis),
    };
    let cs: usize = match cand {
        Some(m) => m.stride,
        None => 0,
    };
    t.run(
        "_index_score",
        [tri::u(rows), nt, 1],
        vec![
            p("Q", "*bf16", q),
            p("K", k.ty(), k.codes()),
            p("KS", k.ty(), k.scales()),
            p("Wt", "*bf16", w),
            p("VIS", "*i64", vis),
            p("OUT", "*i64", out),
            int("n", n),
            p("KB", "*i64", base.unwrap_or(vis)),
            cv,
            int("cs", cs),
            p("TMAX", "*i64", tmax.unwrap_or(out)),
            int("nt", nt as usize),
        ],
        vec![
            ci("IH", ih),
            ci("ID", id),
            ci("BN", TILE),
            cb("PACKED", matches!(k, IndexK::Fp4 { .. })),
            cb("HAS_BASE", base.is_some()),
            t.pdl_const(),
            cb("HAS_CAND", cand.is_some()),
            ci("CB", cand_block),
            cb("KEYS", true),
            cb("HAS_TMAX", tmax.is_some()),
            cb("SKIP_DEAD", skip),
            cb(
                "DEAD_PAD",
                skip && tmax.is_some() && prunes(n, pruned_k),
            ),
        ],
    )
}

/// index_keys_cand: the keys of the pool's blocks only, cblk [R, nblk] i32 (-1: none; row stride cbs) -> out [R, nblk * CB].
#[allow(clippy::too_many_arguments)]
pub fn index_keys_cand(
    t: &Tri,
    q: u64,
    k: IndexK,
    w: u64,
    vis: u64,
    n: usize,
    cblk: u64,
    cbs: usize,
    nblk: usize,
    cand_block: usize,
    base: Option<u64>,
    out: u64,
    rows: usize,
    ih: usize,
    id: usize,
) -> TritonLaunch {
    assert!(rows <= DECODE_ROWS);
    let nout = nblk * cand_block;
    t.run(
        "_index_score_cand",
        [tri::u(rows), tri::cdiv(nout, TILE), 1],
        vec![
            p("Q", "*bf16", q),
            p("K", k.ty(), k.codes()),
            p("KS", k.ty(), k.scales()),
            p("Wt", "*bf16", w),
            p("VIS", "*i64", vis),
            p("OUT", "*i64", out),
            int("n", n),
            int("nout", nout),
            p("KB", "*i64", base.unwrap_or(vis)),
            p("CBLK", "*i32", cblk),
            int("cbs", cbs),
        ],
        vec![
            ci("IH", ih),
            ci("ID", id),
            ci("BN", TILE),
            cb("PACKED", matches!(k, IndexK::Fp4 { .. })),
            cb("HAS_BASE", base.is_some()),
            ci("CB", cand_block),
            t.pdl_const(),
        ],
    )
}

/// The torch top-k callback's error type.
pub type TopKError = Box<dyn std::error::Error>;

/// torch's top-k, topk_select's one step that is no Triton launch: keys.topk(k, sorted=False).values into top [R, k] int64.
#[derive(Clone, Copy)]
pub struct TopK {
    pub top: u64,
    pub ctx: Option<*mut c_void>,
    pub run: fn(
        Option<*mut c_void>,
        &Tri,
        u64,
        usize,
        usize,
        usize,
        usize,
        u64,
    ) -> Result<(), TopKError>,
}

/// topk_select: keys int64 [R, n] (row stride ks) -> out [R, k] int64, the k largest keys' indices sorted, -1 past vis[r].
#[allow(clippy::too_many_arguments)]
pub fn topk_select(
    t: &Tri,
    keys: u64,
    ks: usize,
    k: usize,
    vis: u64,
    out: u64,
    top: TopK,
    rows: usize,
    n: usize,
) -> Result<Vec<TritonLaunch>, TopKError> {
    // switch "topk_fused" (served on): one launch a row for power-of-two k <= n <= TOPK_FUSED_MAX, contiguous int64 keys
    if pow2(n) && pow2(k) && k <= n && n <= TOPK_FUSED_MAX && (ks == n || rows <= 1) {
        return Ok(vec![t.run(
            "_topk_sel",
            [tri::u(rows), 1, 1],
            vec![
                p("KEYS", "*i64", keys),
                p("VIS", "*i64", vis),
                p("OUT", "*i64", out),
            ],
            vec![ci("N", n), ci("KK", k), t.pdl_const()],
        )]);
    }
    topk_select_torch(t, keys, ks, k, vis, out, top, rows, n)
}

/// topk_select's steps past the fused selection, whatever n: torch's top-k into top.top, then _topk_finish.
#[allow(clippy::too_many_arguments)]
pub fn topk_select_torch(
    t: &Tri,
    keys: u64,
    ks: usize,
    k: usize,
    vis: u64,
    out: u64,
    top: TopK,
    rows: usize,
    n: usize,
) -> Result<Vec<TritonLaunch>, TopKError> {
    (top.run)(top.ctx, t, keys, ks, rows, n, k, top.top)?;
    Ok(vec![t.run(
        "_topk_finish",
        [tri::u(rows), 1, 1],
        vec![
            p("TOP", "*i64", top.top),
            p("VIS", "*i64", vis),
            p("OUT", "*i64", out),
        ],
        vec![ci("KK", k), t.pdl_const()],
    )])
}

/// prunes: topk_select_pruned searches tiles for rows of n keys (more than TOPK_FUSED_MAX keys and more than k tiles).
pub fn prunes(n: usize, k: usize) -> bool {
    // switch "topk_prune" (served on)
    k > 0 && n > TOPK_FUSED_MAX && tri::cdiv(n, TILE) > tri::u(k)
}

/// topk_select_pruned's buffers: tpos [R, k], cand [R, k * 64], every [>= R] all every_vis (constant: filled once).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PrunedBufs {
    pub tpos: u64,
    pub cand: u64,
    pub every: u64,
}

/// topk_select with the launches run in order through `run` (so a torch top-k step never runs before the Triton
/// launches it reads from).
#[allow(clippy::too_many_arguments)]
fn run_topk_select<F: FnMut(&TritonLaunch) -> Result<(), TopKError>>(
    t: &Tri,
    keys: u64,
    ks: usize,
    k: usize,
    vis: u64,
    out: u64,
    top: TopK,
    rows: usize,
    n: usize,
    run: &mut F,
) -> Result<(), TopKError> {
    // switch "topk_fused" (served on): one launch a row for power-of-two k <= n <= TOPK_FUSED_MAX, contiguous int64 keys
    if pow2(n) && pow2(k) && k <= n && n <= TOPK_FUSED_MAX && (ks == n || rows <= 1) {
        return run(&t.run(
            "_topk_sel",
            [tri::u(rows), 1, 1],
            vec![
                p("KEYS", "*i64", keys),
                p("VIS", "*i64", vis),
                p("OUT", "*i64", out),
            ],
            vec![ci("N", n), ci("KK", k), t.pdl_const()],
        ));
    }
    (top.run)(top.ctx, t, keys, ks, rows, n, k, top.top)?;
    run(&t.run(
        "_topk_finish",
        [tri::u(rows), 1, 1],
        vec![
            p("TOP", "*i64", top.top),
            p("VIS", "*i64", vis),
            p("OUT", "*i64", out),
        ],
        vec![ci("KK", k), t.pdl_const()],
    ))
}

/// topk_select_pruned: topk_select(keys, k, vis) from the k 64-key tiles whose maxima tmax [R, cdiv(n, 64)] are largest.
#[allow(clippy::too_many_arguments)]
pub fn topk_select_pruned<F: FnMut(&TritonLaunch) -> Result<(), TopKError>>(
    t: &Tri,
    keys: u64,
    ks: usize,
    tmax: u64,
    k: usize,
    vis: u64,
    out: u64,
    bufs: PrunedBufs,
    top: TopK,
    rows: usize,
    n: usize,
    run: &mut F,
) -> Result<(), TopKError> {
    // kernels.py also falls back to topk_select when keys.stride(1) != 1: every caller's keys have unit column stride
    if !prunes(n, k) {
        return run_topk_select(t, keys, ks, k, vis, out, top, rows, n, run);
    }
    lead_tiles_run(t, keys, ks, tmax, k, bufs, top, rows, n, run)?;
    run_topk_select(
        t,
        bufs.cand,
        k * TILE,
        k,
        vis,
        out,
        top,
        rows,
        k * TILE,
        run,
    )
}

/// topk_select_pruned's tile step: the k tiles whose maxima tmax are largest (tpos), their keys into cand [R, k * 64].
#[allow(clippy::too_many_arguments)]
fn lead_tiles_run<F: FnMut(&TritonLaunch) -> Result<(), TopKError>>(
    t: &Tri,
    keys: u64,
    ks: usize,
    tmax: u64,
    k: usize,
    bufs: PrunedBufs,
    top: TopK,
    rows: usize,
    n: usize,
    run: &mut F,
) -> Result<(), TopKError> {
    let nt = tri::cdiv(n, TILE);
    run_topk_select(
        t,
        tmax,
        nt as usize,
        k,
        bufs.every,
        bufs.tpos,
        top,
        rows,
        nt as usize,
        run,
    )?;
    run(&t.run(
        "_gather_tiles",
        [tri::u(rows), tri::u(k), 1],
        vec![
            p("KEYS", "*i64", keys),
            p("TPOS", "*i64", bufs.tpos),
            p("OUT", "*i64", bufs.cand),
            int("n", n),
            int("ks", ks),
        ],
        vec![ci("BN", TILE), ci("KK", k), t.pdl_const()],
    ))
}

/// TF_DS_IDX_SPLIT (idx_split.zig): topk_select_pruned's k largest keys themselves, not their columns: the tile step,
/// then torch's top-k of the k tiles' keys into out [R, k] (rows k apart, the set in no particular order); torch's
/// top-k of every key when n does not prune. The same k keys topk_select_pruned takes its columns from.
#[allow(clippy::too_many_arguments)]
pub fn top_keys_pruned<F: FnMut(&TritonLaunch) -> Result<(), TopKError>>(
    t: &Tri,
    keys: u64,
    ks: usize,
    tmax: u64,
    k: usize,
    out: u64,
    bufs: PrunedBufs,
    top: TopK,
    rows: usize,
    n: usize,
    run: &mut F,
) -> Result<(), TopKError> {
    if !prunes(n, k) {
        return (top.run)(top.ctx, t, keys, ks, rows, n, k, out);
    }
    lead_tiles_run(t, keys, ks, tmax, k, bufs, top, rows, n, run)?;
    (top.run)(top.ctx, t, bufs.cand, k * TILE, rows, k * TILE, k, out)
}

/// score_keys: fp32 scores [R, n] (contiguous) -> out [R, n] int64 keys; tmax: each 64-key tile's largest [R, cdiv(n, 64)].
pub fn score_keys(
    t: &Tri,
    score: u64,
    tmax: Option<u64>,
    out: u64,
    rows: usize,
    n: usize,
) -> TritonLaunch {
    t.run(
        "_score_keys",
        [tri::u(rows), tri::cdiv(n, 1024), 1],
        vec![
            p("S", "*fp32", score),
            p("OUT", "*i64", out),
            int("n", n),
            p("TMAX", "*i64", tmax.unwrap_or(out)),
            int("nt", tri::cdiv(n, TILE) as usize),
        ],
        vec![
            ci("BN", 1024),
            cb("HAS_TMAX", tmax.is_some()),
            ci("TB", TILE),
            t.pdl_const(),
        ],
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aot_key::{ci as const_i, int as i, ptr};
    use std::sync::atomic::{AtomicUsize, Ordering};

    fn no_topk(
        _: Option<*mut c_void>,
        _: &Tri,
        _: u64,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: u64,
    ) -> Result<(), TopKError> {
        Ok(())
    }

    fn count_topk(
        ctx: Option<*mut c_void>,
        _: &Tri,
        _: u64,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: u64,
    ) -> Result<(), TopKError> {
        let c = unsafe { &*(ctx.unwrap() as *const AtomicUsize) };
        c.fetch_add(1, Ordering::SeqCst);
        Ok(())
    }

    fn fail_topk(
        _: Option<*mut c_void>,
        _: &Tri,
        _: u64,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: u64,
    ) -> Result<(), TopKError> {
        Err("topk failed".into())
    }

    fn log_topk(
        ctx: Option<*mut c_void>,
        _: &Tri,
        _: u64,
        _: usize,
        _: usize,
        _: usize,
        _: usize,
        _: u64,
    ) -> Result<(), TopKError> {
        let log = unsafe { &*(ctx.unwrap() as *const std::sync::Mutex<Vec<String>>) };
        log.lock().unwrap().push("torch".to_string());
        Ok(())
    }

    #[test]
    fn index_score_decode_fp4_with_keys_and_tmax() {
        let t = Tri::default();
        let l = index_score(
            &t,
            0x10,
            IndexK::Fp4 {
                codes: 0x100,
                scales: 0x200,
            },
            0x20,
            0x30,
            200,
            0x40,
            Some(0x50),
            true,
            Some(0x60),
            false,
            4,
            32,
            512,
        );
        assert_eq!(l.name, "_index_score");
        assert_eq!(l.grid, [4, 4, 1]);
        assert_eq!(
            l.args,
            vec![
                ptr("Q", "*bf16", 0x10),
                ptr("K", "*u8", 0x100),
                ptr("KS", "*u8", 0x200),
                ptr("Wt", "*bf16", 0x20),
                ptr("VIS", "*i64", 0x30),
                ptr("OUT", "*i64", 0x40),
                i("n", 200),
                ptr("KB", "*i64", 0x50),
                ptr("CAND", "*i64", 0x30),
                i("cs", 0),
                ptr("TMAX", "*i64", 0x60),
                i("nt", 4),
            ]
        );
        assert_eq!(
            l.consts,
            vec![
                const_i("IH", 32),
                const_i("ID", 512),
                const_i("BN", 64),
                const_i("PACKED", 1),
                const_i("HAS_BASE", 1),
                const_i("PDL", 1),
                const_i("HAS_CAND", 0),
                const_i("CB", 8),
                const_i("KEYS", 1),
                const_i("HAS_TMAX", 1),
                const_i("SKIP_DEAD", 1),
                const_i("DEAD_PAD", 0),
            ]
        );
    }

    #[test]
    fn index_score_prompt_chunks_uses_rows_variant() {
        let t = Tri::default();
        let l = index_score(
            &t,
            0x10,
            IndexK::Bf16(0x100),
            0x20,
            0x30,
            200,
            0x40,
            None,
            false,
            None,
            false,
            17,
            32,
            512,
        );
        assert_eq!(l.name, "_index_score_rows");
        assert_eq!(l.grid, [17, 4, 1]);
        assert_eq!(
            l.args,
            vec![
                ptr("Q", "*bf16", 0x10),
                ptr("K", "*bf16", 0x100),
                ptr("KS", "*bf16", 0x100),
                ptr("Wt", "*bf16", 0x20),
                ptr("VIS", "*i64", 0x30),
                ptr("OUT", "*fp32", 0x40),
                i("n", 200),
                i("rows", 17),
                ptr("TMAX", "*fp32", 0x40),
                i("nt", 4),
            ]
        );
        assert_eq!(
            l.consts,
            vec![
                const_i("IH", 32),
                const_i("ID", 512),
                const_i("BN", 64),
                const_i("RB", 1),
                const_i("PACKED", 0),
                const_i("KEYS", 0),
                const_i("HAS_TMAX", 0),
                const_i("TREE", 1),
            ]
        );
        // rowwise forces the row kernel even for small row counts
        let l = index_score(
            &t,
            0x10,
            IndexK::Bf16(0x100),
            0x20,
            0x30,
            64,
            0x40,
            None,
            false,
            None,
            true,
            4,
            32,
            512,
        );
        assert_eq!(l.name, "_index_score");
    }

    #[test]
    fn index_keys_with_candidate_mask_and_pruned_pad() {
        let t = Tri::default();
        let l = index_keys(
            &t,
            0x10,
            IndexK::Bf16(0x100),
            0x20,
            0x30,
            200,
            Some(0x50),
            Some(Cand {
                mask: 0x70,
                stride: 128,
            }),
            8,
            Some(0x80),
            512,
            0x40,
            4,
            32,
            512,
        );
        assert_eq!(l.name, "_index_score");
        assert_eq!(l.grid, [4, 4, 1]);
        assert_eq!(
            l.args,
            vec![
                ptr("Q", "*bf16", 0x10),
                ptr("K", "*bf16", 0x100),
                ptr("KS", "*bf16", 0x100),
                ptr("Wt", "*bf16", 0x20),
                ptr("VIS", "*i64", 0x30),
                ptr("OUT", "*i64", 0x40),
                i("n", 200),
                ptr("KB", "*i64", 0x50),
                ptr("CAND", "*u8", 0x70),
                i("cs", 128),
                ptr("TMAX", "*i64", 0x80),
                i("nt", 4),
            ]
        );
        assert_eq!(
            l.consts,
            vec![
                const_i("IH", 32),
                const_i("ID", 512),
                const_i("BN", 64),
                const_i("PACKED", 0),
                const_i("HAS_BASE", 1),
                const_i("PDL", 1),
                const_i("HAS_CAND", 1),
                const_i("CB", 8),
                const_i("KEYS", 1),
                const_i("HAS_TMAX", 1),
                const_i("SKIP_DEAD", 1),
                const_i("DEAD_PAD", 0),
            ]
        );
        // n > 4096 and more than k tiles: DEAD_PAD set; no mask: vis stands in
        let l = index_keys(
            &t,
            0x10,
            IndexK::Bf16(0x100),
            0x20,
            0x30,
            8192,
            None,
            None,
            8,
            Some(0x80),
            4,
            0x40,
            4,
            32,
            512,
        );
        assert_eq!(l.args[8], ptr("CAND", "*i64", 0x30));
        assert_eq!(l.args[9], i("cs", 0));
        assert_eq!(l.consts[6], const_i("HAS_CAND", 0));
        assert_eq!(l.consts[11], const_i("DEAD_PAD", 1));
    }

    #[test]
    fn index_keys_cand_launch() {
        let t = Tri::default();
        let l = index_keys_cand(
            &t,
            0x10,
            IndexK::Fp4 {
                codes: 0x100,
                scales: 0x200,
            },
            0x20,
            0x30,
            200,
            0x90,
            64,
            2,
            8,
            None,
            0x40,
            4,
            32,
            512,
        );
        assert_eq!(l.name, "_index_score_cand");
        assert_eq!(l.grid, [4, 1, 1]);
        assert_eq!(
            l.args,
            vec![
                ptr("Q", "*bf16", 0x10),
                ptr("K", "*u8", 0x100),
                ptr("KS", "*u8", 0x200),
                ptr("Wt", "*bf16", 0x20),
                ptr("VIS", "*i64", 0x30),
                ptr("OUT", "*i64", 0x40),
                i("n", 200),
                i("nout", 16),
                ptr("KB", "*i64", 0x30),
                ptr("CBLK", "*i32", 0x90),
                i("cbs", 64),
            ]
        );
        assert_eq!(
            l.consts,
            vec![
                const_i("IH", 32),
                const_i("ID", 512),
                const_i("BN", 64),
                const_i("PACKED", 1),
                const_i("HAS_BASE", 0),
                const_i("CB", 8),
                const_i("PDL", 1),
            ]
        );
    }

    #[test]
    fn topk_select_fused_vs_torch() {
        let t = Tri::default();
        let top = TopK {
            top: 0x400,
            ctx: None,
            run: no_topk,
        };
        // 256 keys, k=4: fused
        let out = topk_select(&t, 0x100, 256, 4, 0x200, 0x300, top, 4, 256).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(
            out[0],
            TritonLaunch {
                name: "_topk_sel".into(),
                grid: [4, 1, 1],
                args: vec![
                    ptr("KEYS", "*i64", 0x100),
                    ptr("VIS", "*i64", 0x200),
                    ptr("OUT", "*i64", 0x300),
                ],
                consts: vec![const_i("N", 256), const_i("KK", 4), const_i("PDL", 1)],
            }
        );
        // non-power-of-two n: torch + _topk_finish
        let calls = AtomicUsize::new(0);
        let top_count = TopK {
            top: 0x400,
            ctx: Some(&calls as *const _ as *mut c_void),
            run: count_topk,
        };
        let out = topk_select(&t, 0x100, 200, 4, 0x200, 0x300, top_count, 4, 200).unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(out.len(), 1);
        assert_eq!(
            out[0],
            TritonLaunch {
                name: "_topk_finish".into(),
                grid: [4, 1, 1],
                args: vec![
                    ptr("TOP", "*i64", 0x400),
                    ptr("VIS", "*i64", 0x200),
                    ptr("OUT", "*i64", 0x300),
                ],
                consts: vec![const_i("KK", 4), const_i("PDL", 1)],
            }
        );
        // n > TOPK_FUSED_MAX: torch even for power-of-two n
        let out = topk_select(&t, 0x100, 8192, 4, 0x200, 0x300, top, 2, 8192).unwrap();
        assert_eq!(out[0].name, "_topk_finish");
        // error propagates
        let fail = TopK {
            top: 0x400,
            ctx: None,
            run: fail_topk,
        };
        assert!(topk_select(&t, 0x100, 200, 4, 0x200, 0x300, fail, 4, 200).is_err());
    }

    #[test]
    fn prunes_rule() {
        assert!(prunes(8192, 4));
        assert!(!prunes(4096, 4));
        assert!(!prunes(8192, 0));
        assert!(!prunes(8192, 128));
        assert!(prunes(8256, 128)); // cdiv(8256,64)=129 > 128
    }

    #[test]
    fn topk_select_pruned_launches_tile_gather_and_select() {
        let t = Tri::default();
        let top = TopK {
            top: 0x800,
            ctx: None,
            run: no_topk,
        };
        let bufs = PrunedBufs {
            tpos: 0x500,
            cand: 0x600,
            every: 0x700,
        };
        let mut out = Vec::new();
        topk_select_pruned(
            &t,
            0x100,
            8192,
            0x200,
            4,
            0x300,
            0x400,
            bufs,
            top,
            2,
            8192,
            &mut |l| {
                out.push(l.clone());
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(out.len(), 3);
        assert_eq!(
            out[0],
            TritonLaunch {
                name: "_topk_sel".into(),
                grid: [2, 1, 1],
                args: vec![
                    ptr("KEYS", "*i64", 0x200),
                    ptr("VIS", "*i64", 0x700),
                    ptr("OUT", "*i64", 0x500),
                ],
                consts: vec![const_i("N", 128), const_i("KK", 4), const_i("PDL", 1)],
            }
        );
        assert_eq!(
            out[1],
            TritonLaunch {
                name: "_gather_tiles".into(),
                grid: [2, 4, 1],
                args: vec![
                    ptr("KEYS", "*i64", 0x100),
                    ptr("TPOS", "*i64", 0x500),
                    ptr("OUT", "*i64", 0x600),
                    i("n", 8192),
                    i("ks", 8192),
                ],
                consts: vec![const_i("BN", 64), const_i("KK", 4), const_i("PDL", 1)],
            }
        );
        assert_eq!(
            out[2],
            TritonLaunch {
                name: "_topk_sel".into(),
                grid: [2, 1, 1],
                args: vec![
                    ptr("KEYS", "*i64", 0x600),
                    ptr("VIS", "*i64", 0x300),
                    ptr("OUT", "*i64", 0x400),
                ],
                consts: vec![const_i("N", 256), const_i("KK", 4), const_i("PDL", 1)],
            }
        );
        // no pruning: falls back to topk_select (here non-pow2 n -> torch + finish)
        out.clear();
        topk_select_pruned(
            &t,
            0x100,
            200,
            0x200,
            4,
            0x300,
            0x400,
            bufs,
            top,
            2,
            200,
            &mut |l| {
                out.push(l.clone());
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].name, "_topk_finish");
    }

    #[test]
    fn top_keys_pruned_calls_torch_and_gathers_tiles() {
        let t = Tri::default();
        let calls = AtomicUsize::new(0);
        let top = TopK {
            top: 0,
            ctx: Some(&calls as *const _ as *mut c_void),
            run: count_topk,
        };
        let bufs = PrunedBufs {
            tpos: 0x500,
            cand: 0x600,
            every: 0x700,
        };
        // pruned: tile select (fused _topk_sel) + gather, then torch top-k of the candidates
        let mut out = Vec::new();
        top_keys_pruned(
            &t,
            0x100,
            8192,
            0x200,
            4,
            0x400,
            bufs,
            top,
            2,
            8192,
            &mut |l| {
                out.push(l.clone());
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 1);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].name, "_topk_sel");
        assert_eq!(out[1].name, "_gather_tiles");
        // not pruned: only torch's top-k, no launch
        out.clear();
        top_keys_pruned(
            &t,
            0x100,
            200,
            0x200,
            4,
            0x400,
            bufs,
            top,
            2,
            200,
            &mut |l| {
                out.push(l.clone());
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert!(out.is_empty());
    }

    #[test]
    fn pruned_topk_runs_torch_after_the_tile_launches() {
        let t = Tri::default();
        let log = std::sync::Mutex::new(Vec::<String>::new());
        let top = TopK {
            top: 0,
            ctx: Some(&log as *const _ as *mut c_void),
            run: log_topk,
        };
        let bufs = PrunedBufs {
            tpos: 0x500,
            cand: 0x600,
            every: 0x700,
        };
        let mut record = |l: &TritonLaunch| {
            log.lock().unwrap().push(l.name.clone());
            Ok::<(), TopKError>(())
        };
        // k=3 is not a power of two, so each topk_select takes torch then _topk_finish.
        topk_select_pruned(
            &t,
            0x100,
            8192,
            0x200,
            3,
            0x300,
            0x400,
            bufs,
            top,
            2,
            8192,
            &mut record,
        )
        .unwrap();
        assert_eq!(
            *log.lock().unwrap(),
            vec![
                "torch",
                "_topk_finish",
                "_gather_tiles",
                "torch",
                "_topk_finish"
            ]
        );
        log.lock().unwrap().clear();
        top_keys_pruned(
            &t,
            0x100,
            8192,
            0x200,
            3,
            0x400,
            bufs,
            top,
            2,
            8192,
            &mut record,
        )
        .unwrap();
        assert_eq!(
            *log.lock().unwrap(),
            vec!["torch", "_topk_finish", "_gather_tiles", "torch"]
        );
    }

    #[test]
    fn score_keys_launch() {
        let t = Tri::default();
        let l = score_keys(&t, 0x100, Some(0x200), 0x300, 4, 200);
        assert_eq!(l.name, "_score_keys");
        assert_eq!(l.grid, [4, 1, 1]);
        assert_eq!(
            l.args,
            vec![
                ptr("S", "*fp32", 0x100),
                ptr("OUT", "*i64", 0x300),
                i("n", 200),
                ptr("TMAX", "*i64", 0x200),
                i("nt", 4),
            ]
        );
        assert_eq!(
            l.consts,
            vec![
                const_i("BN", 1024),
                const_i("HAS_TMAX", 1),
                const_i("TB", 64),
                const_i("PDL", 1),
            ]
        );
        let l = score_keys(&Tri { pdl: false }, 0x100, None, 0x300, 4, 200);
        assert_eq!(l.args[3], ptr("TMAX", "*i64", 0x300));
        assert_eq!(l.consts[1], const_i("HAS_TMAX", 0));
        assert_eq!(l.consts[3], const_i("PDL", 0));
    }
}
