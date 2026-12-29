//! Markov loop of the DSpark drafter and the EXL3 prompt GEMM.
//! Mirrors `families/dsv41/tri_markov.zig`.

use crate::aot_key::{self, int, ptr as p, Const};
use crate::tri::{Tri, TritonLaunch};

/// markov.BN: vocabulary entries a dot (V / world is a multiple of it).
pub const BN: usize = 64;
/// markov.SUB: dots a bias program, one after another.
pub const SUB: usize = 4;
/// markov.BC: vocabulary entries a scoring program.
pub const BC: usize = 1024;
/// markov.NP: _bias rows a launch at most (tl.dot's smallest N); a step's rows are its streams (local_best runs NP-row pieces).
pub const NP: usize = 16;
/// markov.CACHE_ROWS: the cached bias rows (TF_DS_MARKOV_CACHE unset in the served lane: 256).
pub const CACHE_ROWS: usize = 256;

/// prefill.HAD_SCALE: 1 / sqrt(128).
pub const HAD_SCALE: f32 = 0.08838834764831845;
/// prefill.BN: a GEMM program's columns, one Hadamard block.
pub const GEMM_BN: usize = 128;

/// The prompt GEMM's output dtype: the caller's out tensor's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutType {
    Bf16,
    Fp32,
}

/// The rank / world of a TP split (the part of `plan.Split` the Markov loop reads).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Split {
    pub rank: usize,
    pub world: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MarkovError {
    VocabSplit,
    Overflow,
}

impl std::fmt::Display for MarkovError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MarkovError::VocabSplit => write!(f, "vocabulary does not split across ranks"),
            MarkovError::Overflow => write!(f, "launch parameter overflows its integer type"),
        }
    }
}

impl std::error::Error for MarkovError {}

fn ci(name: &str, v: usize) -> Result<Const, MarkovError> {
    let v = i64::try_from(v).map_err(|_| MarkovError::Overflow)?;
    Ok(aot_key::ci(name, v))
}

fn as_u32(x: usize) -> Result<u32, MarkovError> {
    u32::try_from(x).map_err(|_| MarkovError::Overflow)
}

fn as_i32(x: usize) -> Result<i32, MarkovError> {
    i32::try_from(x).map_err(|_| MarkovError::Overflow)
}

fn iarg(name: &str, v: usize) -> Result<aot_key::Arg, MarkovError> {
    Ok(int(name, as_i32(v)?))
}

fn cdiv(a: usize, b: usize) -> Result<u32, MarkovError> {
    as_u32(a.div_ceil(b))
}

fn pow2(n: usize) -> Result<usize, MarkovError> {
    n.max(1)
        .checked_next_power_of_two()
        .ok_or(MarkovError::Overflow)
}

/// Markov._scratch(N): pv fp32 and pi int32 [N, n_part], send fp32 [N, 4] (zeroed), the staging rows fp16 [N, cols].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scratch {
    pub pv: u64,
    pub pi: u64,
    pub send: u64,
    pub stage: u64,
}

/// markov.Markov: one drafter's Markov loop on one rank: the head rows it scores, the cached bias rows, every token's slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Markov {
    /// markov_head [V, rank] fp16
    pub head: u64,
    /// markov_embed [V, rank] bf16
    pub emb: u64,
    /// int32 [V], every entry -1: the slot table before fill
    pub none: u64,
    /// int32 [V]: a token's cached row, -1 none
    pub slot: u64,
    /// fp16 [rows, cols]: the cached bias rows (fill)
    pub cache: u64,
    pub world: usize,
    pub rank_dim: usize,
    pub split: bool,
    pub n_cols: usize,
    pub segs: usize,
    pub seg0: usize,
    pub cols: usize,
    pub b_tiles: usize,
    pub s_tiles: usize,
    pub n_part: usize,
    pub bp: usize,
    /// the head's logits one row of lg_w columns a row (a 2D node's quarter, draft2d.zig); 0: TP2's [segs, rows, n_cols]
    pub lg_w: usize,
}

impl Markov {
    /// Markov.__init__'s geometry for rank s.rank of s.world (head and emb [V, rank]); fill then makes the cached rows.
    pub fn init(c: &tf_config::Config, s: Split, head: u64, emb: u64, none: u64) -> Result<Markov, MarkovError> {
        let world = s.world;
        // TF_DS_MARKOV_SPLIT unset in the served lane: each rank scores its own vocabulary part whenever TP > 1
        let split = world > 1;
        let vocab = c.vocab as usize;
        let n_cols = vocab.checked_div(world).ok_or(MarkovError::VocabSplit)?;
        if n_cols.checked_mul(world) != Some(vocab) || n_cols % BN != 0 {
            return Err(MarkovError::VocabSplit);
        }
        let segs = if split { 1 } else { world };
        let s_tiles = cdiv(n_cols, BC)? as usize;
        let cols = segs.checked_mul(n_cols).ok_or(MarkovError::Overflow)?;
        let n_part = s_tiles.checked_mul(segs).ok_or(MarkovError::Overflow)?;
        Ok(Markov {
            head,
            emb,
            none,
            slot: none,
            cache: 0,
            world,
            rank_dim: c.dspark_markov_rank as usize,
            split,
            n_cols,
            segs,
            seg0: if split { s.rank } else { 0 },
            cols,
            b_tiles: cdiv(n_cols, BN * SUB)? as usize,
            s_tiles,
            n_part,
            bp: pow2(n_part)?,
            lg_w: 0,
        })
    }

    /// Markov.bias: _bias for n rows (tokens tok[r * t_stride] int64) into out [n, cols] fp16 (row stride o_row), each row whose token has no slot.
    #[allow(clippy::too_many_arguments)]
    pub fn bias(
        &self,
        t: &Tri,
        tok: u64,
        t_stride: usize,
        slot: u64,
        out: u64,
        o_row: usize,
        n: usize,
    ) -> Result<TritonLaunch, MarkovError> {
        Ok(t.run(
            "_bias",
            [as_u32(self.b_tiles)?, as_u32(self.segs)?, 1],
            vec![
                p("TOK", "*i64", tok),
                iarg("t_stride", t_stride)?,
                p("SLOT", "*i32", slot),
                p("EMB", "*bf16", self.emb),
                p("HEAD", "*fp16", self.head),
                p("OUT", "*fp16", out),
                iarg("o_row", o_row)?,
                iarg("n_rows", n)?,
                iarg("n_cols", self.n_cols)?,
                iarg("seg0", self.seg0)?,
            ],
            vec![
                ci("BN", BN)?,
                ci("SUB", SUB)?,
                ci("RANK", self.rank_dim)?,
                ci("NP", NP)?,
                t.pdl_const(),
            ],
        ))
    }

    /// Markov.fill: k tokens' rows (tok int64 [k]) into cache fp16 [max(k, 1), cols], NP a launch, slots none; slot int32 [V] (tok[j] -> j) is the caller's.
    pub fn fill(
        &mut self,
        t: &Tri,
        tok: u64,
        k: usize,
        cache: u64,
        slot: u64,
    ) -> Result<Vec<TritonLaunch>, MarkovError> {
        let mut launches = Vec::new();
        let mut r0 = 0;
        while r0 < k {
            let rows = (k - r0).min(NP);
            launches.push(self.bias(
                t,
                tok + (8 * r0) as u64,
                1,
                self.none,
                cache + (2 * r0 * self.cols) as u64,
                self.cols,
                rows,
            )?);
            r0 += NP;
        }
        self.cache = cache;
        self.slot = slot;
        Ok(launches)
    }

    /// Markov.local_best: step i of out [N, steps + 1] int64 (row stride ts) on this rank's columns: out[:, i + 1], or the returned send [N, 4] (split).
    /// Returns the planned launches (bias pieces, _score, _finish) and the send address when the split scatters.
    #[allow(clippy::too_many_arguments)]
    pub fn local_best(
        &self,
        t: &Tri,
        lg: u64,
        out: u64,
        ts: usize,
        n: usize,
        block: usize,
        i: usize,
        sc: Scratch,
    ) -> Result<(Vec<TritonLaunch>, Option<u64>), MarkovError> {
        let nc = self.n_cols;
        let lw = if self.lg_w != 0 { self.lg_w } else { nc }; // the logits' row width
        let l_seg = if self.lg_w != 0 {
            nc
        } else {
            n * block * nc
        }; // a segment's offset in them
        let tok = out + (8 * i) as u64;
        // _bias takes NP rows a launch (its tl.dot's N): a step of more streams runs it in NP-row pieces, as fill does;
        // a row's bias is its own (the rows of one launch never mix), so the pieces give the same bits as one launch
        let mut launches = Vec::new();
        let mut r0 = 0;
        while r0 < n {
            let rows = (n - r0).min(NP);
            launches.push(self.bias(
                t,
                tok + (8 * r0 * ts) as u64,
                ts,
                self.slot,
                sc.stage + (2 * r0 * self.cols) as u64,
                self.cols,
                rows,
            )?);
            r0 += NP;
        }
        launches.push(t.run(
            "_score",
            [as_u32(self.s_tiles)?, as_u32(self.segs)?, 1],
            vec![
                p("LG", "*fp32", lg + (4 * i * lw) as u64),
                iarg("l_seg", l_seg)?,
                iarg("l_row", block * lw)?,
                p("TOK", "*i64", tok),
                iarg("t_stride", ts)?,
                p("SLOT", "*i32", self.slot),
                p("CACHE", "*fp16", self.cache),
                iarg("c_row", self.cols)?,
                p("STAGE", "*fp16", sc.stage),
                iarg("s_row", self.cols)?,
                p("PV", "*fp32", sc.pv),
                p("PI", "*i32", sc.pi),
                iarg("n_rows", n)?,
                iarg("n_cols", nc)?,
                iarg("seg0", self.seg0)?,
                iarg("n_part", self.n_part)?,
            ],
            vec![ci("BC", BC)?, t.pdl_const()],
        ));
        launches.push(t.run(
            "_finish",
            [as_u32(n)?, 1, 1],
            vec![
                p("PV", "*fp32", sc.pv),
                p("PI", "*i32", sc.pi),
                iarg("n_part", self.n_part)?,
                p("OUT", "*i64", out + (8 * (i + 1)) as u64),
                iarg("o_stride", ts)?,
                p("SEND", "*fp32", sc.send),
                iarg("send", self.split as usize)?,
            ],
            vec![ci("BP", self.bp)?, t.pdl_const()],
        ));
        Ok((launches, if self.split { Some(sc.send) } else { None }))
    }

    /// Markov.pick: out[:, i + 1] (out [N, steps + 1] int64, row stride ts) from every rank's (value, index) bests g [world, N, 4] fp32.
    #[allow(clippy::too_many_arguments)]
    pub fn pick(
        &self,
        t: &Tri,
        g: u64,
        world: usize,
        out: u64,
        ts: usize,
        n: usize,
        i: usize,
    ) -> Result<TritonLaunch, MarkovError> {
        Ok(t.run(
            "_pick",
            [as_u32(n)?, 1, 1],
            vec![
                p("G", "*fp32", g),
                iarg("n_rows", n)?,
                p("OUT", "*i64", out + (8 * (i + 1)) as u64),
                iarg("o_stride", ts)?,
            ],
            vec![ci("WORLD", world)?, t.pdl_const()],
        ))
    }

}

/// prefill.matmul's _gemm after the extension's rot_in (xh fp16 [M, K]) and unpack (wq fp16 [K, N]): out [M, N] (row stride os) = (xh wq) H SCALE svh + bias.
#[allow(clippy::too_many_arguments)]
pub fn matmul(
    t: &Tri,
    xh: u64,
    wq: u64,
    h: u64,
    svh: u64,
    bias: Option<u64>,
    out: u64,
    out_type: OutType,
    os: usize,
    m: usize,
    k: usize,
    n: usize,
) -> Result<TritonLaunch, MarkovError> {
    // TF_EXL3_PREFILL_TILES unset in the served lane: tiles() is 128 rows, a 32-wide K step, 8 warps, 4 stages and groups of 8 for every shape
    let bm: usize = 128;
    let bk: usize = 32;
    let group: usize = 8;
    let ty = match out_type {
        OutType::Bf16 => "*bf16",
        OutType::Fp32 => "*fp32",
    };
    let gx = cdiv(m, bm)?
        .checked_mul(as_u32(n / GEMM_BN)?)
        .ok_or(MarkovError::Overflow)?;
    Ok(t.run(
        "_gemm",
        [gx, 1, 1],
        vec![
            p("X", "*fp16", xh),
            p("W", "*fp16", wq),
            p("H", "*bf16", h),
            p("SVH", "*fp16", svh),
            p("BIAS", "*fp16", bias.unwrap_or(svh)),
            p("OUT", ty, out),
            iarg("M", m)?,
            iarg("o_stride", os)?,
        ],
        vec![
            ci("K", k)?,
            ci("N", n)?,
            ci("BM", bm)?,
            ci("BK", bk)?,
            ci("GROUP", group)?,
            ci("HAS_BIAS", bias.is_some() as usize)?,
            aot_key::cf("SCALE", HAD_SCALE),
        ],
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aot_key::{cf as const_f, ci as const_i, int as i, ptr};
    use tf_config::Config;

    const TP2: Split = Split { rank: 0, world: 2 };
    const TP1: Split = Split { rank: 0, world: 1 };

    fn tp2(rank: usize) -> Split {
        Split { rank, world: 2 }
    }

    #[test]
    fn init_tp2_ranks_and_tp1_geometry() {
        let cfg = Config::default();
        let m0 = Markov::init(&cfg, tp2(0), 0x100, 0x200, 0x300).unwrap();
        assert_eq!(m0.head, 0x100);
        assert_eq!(m0.emb, 0x200);
        assert_eq!(m0.none, 0x300);
        assert_eq!(m0.slot, 0x300);
        assert_eq!(m0.cache, 0);
        assert_eq!(m0.lg_w, 0);
        assert_eq!(m0.world, 2);
        assert_eq!(m0.rank_dim, 256);
        assert!(m0.split);
        assert_eq!(m0.n_cols, 64640);
        assert_eq!(m0.segs, 1);
        assert_eq!(m0.seg0, 0);
        assert_eq!(m0.cols, 64640);
        assert_eq!(m0.b_tiles, 253);
        assert_eq!(m0.s_tiles, 64);
        assert_eq!(m0.n_part, 64);
        assert_eq!(m0.bp, 64);

        let m1 = Markov::init(&cfg, tp2(1), 0x100, 0x200, 0x300).unwrap();
        assert_eq!(m1.seg0, 1);
        assert_eq!(m1.n_cols, 64640);
        assert_eq!(m1.cols, 64640);
        assert_eq!(m1.n_part, 64);
        assert_eq!(m1.bp, 64);

        let m = Markov::init(&cfg, TP1, 0x100, 0x200, 0x300).unwrap();
        assert!(!m.split);
        assert_eq!(m.world, 1);
        assert_eq!(m.n_cols, 129280);
        assert_eq!(m.segs, 1);
        assert_eq!(m.seg0, 0);
        assert_eq!(m.cols, 129280);
        assert_eq!(m.b_tiles, 505);
        assert_eq!(m.s_tiles, 127);
        assert_eq!(m.n_part, 127);
        assert_eq!(m.bp, 128);
    }

    #[test]
    fn init_rejects_vocab_split() {
        // vocab not divisible by world
        let cfg = Config {
            vocab: 129281,
            ..Config::default()
        };
        assert_eq!(
            Markov::init(&cfg, TP2, 0, 0, 0),
            Err(MarkovError::VocabSplit)
        );
        // n_cols divisible by world but not a multiple of BN
        let cfg = Config {
            vocab: 130,
            ..Config::default()
        };
        assert_eq!(
            Markov::init(&cfg, TP2, 0, 0, 0),
            Err(MarkovError::VocabSplit)
        );
        // TP1: vocab not a multiple of BN
        assert_eq!(
            Markov::init(&cfg, TP1, 0, 0, 0),
            Err(MarkovError::VocabSplit)
        );
    }

    #[test]
    fn bias_launch_exact() {
        let t = Tri::default();
        let m = Markov::init(&Config::default(), tp2(1), 0x100, 0x200, 0x300).unwrap();
        let l = m
            .bias(&t, 0x500, 8, 0x400, 0x600, 64640, 3)
            .unwrap();
        assert_eq!(
            l,
            TritonLaunch {
                name: "_bias".into(),
                grid: [253, 1, 1],
                args: vec![
                    ptr("TOK", "*i64", 0x500),
                    i("t_stride", 8),
                    ptr("SLOT", "*i32", 0x400),
                    ptr("EMB", "*bf16", 0x200),
                    ptr("HEAD", "*fp16", 0x100),
                    ptr("OUT", "*fp16", 0x600),
                    i("o_row", 64640),
                    i("n_rows", 3),
                    i("n_cols", 64640),
                    i("seg0", 1),
                ],
                consts: vec![
                    const_i("BN", 64),
                    const_i("SUB", 4),
                    const_i("RANK", 256),
                    const_i("NP", 16),
                    const_i("PDL", 1),
                ],
            }
        );
        let off = m.bias(&Tri { pdl: false }, 0x500, 8, 0x400, 0x600, 64640, 3).unwrap();
        assert_eq!(off.consts[4], const_i("PDL", 0));
    }

    #[test]
    fn fill_np_row_pieces_and_sets_cache_and_slot() {
        let t = Tri::default();
        let mut m = Markov::init(&Config::default(), TP2, 0x100, 0x200, 0x300).unwrap();
        let launches = m.fill(&t, 0x1000, 20, 0x2000, 0x3000).unwrap();
        assert_eq!(launches.len(), 2);
        assert_eq!(
            launches[0],
            TritonLaunch {
                name: "_bias".into(),
                grid: [253, 1, 1],
                args: vec![
                    ptr("TOK", "*i64", 0x1000),
                    i("t_stride", 1),
                    ptr("SLOT", "*i32", 0x300),
                    ptr("EMB", "*bf16", 0x200),
                    ptr("HEAD", "*fp16", 0x100),
                    ptr("OUT", "*fp16", 0x2000),
                    i("o_row", 64640),
                    i("n_rows", 16),
                    i("n_cols", 64640),
                    i("seg0", 0),
                ],
                consts: vec![
                    const_i("BN", 64),
                    const_i("SUB", 4),
                    const_i("RANK", 256),
                    const_i("NP", 16),
                    const_i("PDL", 1),
                ],
            }
        );
        assert_eq!(
            launches[1],
            TritonLaunch {
                name: "_bias".into(),
                grid: [253, 1, 1],
                args: vec![
                    ptr("TOK", "*i64", 0x1080),
                    i("t_stride", 1),
                    ptr("SLOT", "*i32", 0x300),
                    ptr("EMB", "*bf16", 0x200),
                    ptr("HEAD", "*fp16", 0x100),
                    ptr("OUT", "*fp16", 0x2000 + 2 * 16 * 64640),
                    i("o_row", 64640),
                    i("n_rows", 4),
                    i("n_cols", 64640),
                    i("seg0", 0),
                ],
                consts: vec![
                    const_i("BN", 64),
                    const_i("SUB", 4),
                    const_i("RANK", 256),
                    const_i("NP", 16),
                    const_i("PDL", 1),
                ],
            }
        );
        assert_eq!(m.cache, 0x2000);
        assert_eq!(m.slot, 0x3000);

        // k = 0 plans nothing but still records the cache and slot
        let mut m = Markov::init(&Config::default(), TP2, 0, 0, 0).unwrap();
        assert!(m.fill(&t, 0x1000, 0, 0x2000, 0x3000).unwrap().is_empty());
        assert_eq!(m.cache, 0x2000);
        assert_eq!(m.slot, 0x3000);
    }

    #[test]
    fn local_best_split_pieces_scores_finishes_and_returns_send() {
        let t = Tri::default();
        let mut m = Markov::init(&Config::default(), tp2(1), 0x100, 0x200, 0x300).unwrap();
        m.slot = 0x100;
        m.cache = 0x200;
        let sc = Scratch {
            pv: 0x5000,
            pi: 0x5100,
            send: 0x5200,
            stage: 0x5300,
        };
        let (launches, send) = m
            .local_best(&t, 0x3000, 0x4000, 4, 20, 5, 2, sc)
            .unwrap();
        assert_eq!(send, Some(0x5200));
        assert_eq!(launches.len(), 4);

        // bias pieces
        assert_eq!(
            launches[0],
            TritonLaunch {
                name: "_bias".into(),
                grid: [253, 1, 1],
                args: vec![
                    ptr("TOK", "*i64", 0x4010),
                    i("t_stride", 4),
                    ptr("SLOT", "*i32", 0x100),
                    ptr("EMB", "*bf16", 0x200),
                    ptr("HEAD", "*fp16", 0x100),
                    ptr("OUT", "*fp16", 0x5300),
                    i("o_row", 64640),
                    i("n_rows", 16),
                    i("n_cols", 64640),
                    i("seg0", 1),
                ],
                consts: vec![
                    const_i("BN", 64),
                    const_i("SUB", 4),
                    const_i("RANK", 256),
                    const_i("NP", 16),
                    const_i("PDL", 1),
                ],
            }
        );
        assert_eq!(
            launches[1],
            TritonLaunch {
                name: "_bias".into(),
                grid: [253, 1, 1],
                args: vec![
                    ptr("TOK", "*i64", 0x4010 + 8 * 16 * 4),
                    i("t_stride", 4),
                    ptr("SLOT", "*i32", 0x100),
                    ptr("EMB", "*bf16", 0x200),
                    ptr("HEAD", "*fp16", 0x100),
                    ptr("OUT", "*fp16", 0x5300 + 2 * 16 * 64640),
                    i("o_row", 64640),
                    i("n_rows", 4),
                    i("n_cols", 64640),
                    i("seg0", 1),
                ],
                consts: vec![
                    const_i("BN", 64),
                    const_i("SUB", 4),
                    const_i("RANK", 256),
                    const_i("NP", 16),
                    const_i("PDL", 1),
                ],
            }
        );

        // _score: lg_w 0 -> lw = nc, l_seg = n * block * nc, l_row = block * nc
        assert_eq!(
            launches[2],
            TritonLaunch {
                name: "_score".into(),
                grid: [64, 1, 1],
                args: vec![
                    ptr("LG", "*fp32", 0x3000 + 4 * 2 * 64640),
                    i("l_seg", 20 * 5 * 64640),
                    i("l_row", 5 * 64640),
                    ptr("TOK", "*i64", 0x4010),
                    i("t_stride", 4),
                    ptr("SLOT", "*i32", 0x100),
                    ptr("CACHE", "*fp16", 0x200),
                    i("c_row", 64640),
                    ptr("STAGE", "*fp16", 0x5300),
                    i("s_row", 64640),
                    ptr("PV", "*fp32", 0x5000),
                    ptr("PI", "*i32", 0x5100),
                    i("n_rows", 20),
                    i("n_cols", 64640),
                    i("seg0", 1),
                    i("n_part", 64),
                ],
                consts: vec![const_i("BC", 1024), const_i("PDL", 1)],
            }
        );

        // _finish
        assert_eq!(
            launches[3],
            TritonLaunch {
                name: "_finish".into(),
                grid: [20, 1, 1],
                args: vec![
                    ptr("PV", "*fp32", 0x5000),
                    ptr("PI", "*i32", 0x5100),
                    i("n_part", 64),
                    ptr("OUT", "*i64", 0x4018),
                    i("o_stride", 4),
                    ptr("SEND", "*fp32", 0x5200),
                    i("send", 1),
                ],
                consts: vec![const_i("BP", 64), const_i("PDL", 1)],
            }
        );
    }

    #[test]
    fn local_best_tp1_returns_none_and_honors_lg_w() {
        let t = Tri::default();
        let mut m = Markov::init(&Config::default(), TP1, 0x100, 0x200, 0x300).unwrap();
        m.slot = 0x100;
        m.cache = 0x200;
        m.lg_w = 128;
        let sc = Scratch {
            pv: 0x5000,
            pi: 0x5100,
            send: 0x5200,
            stage: 0x5300,
        };
        let (launches, send) = m
            .local_best(&t, 0x3000, 0x4000, 4, 3, 5, 0, sc)
            .unwrap();
        assert_eq!(send, None);
        assert_eq!(launches.len(), 3);

        // one bias piece for 3 rows
        assert_eq!(
            launches[0],
            TritonLaunch {
                name: "_bias".into(),
                grid: [505, 1, 1],
                args: vec![
                    ptr("TOK", "*i64", 0x4000),
                    i("t_stride", 4),
                    ptr("SLOT", "*i32", 0x100),
                    ptr("EMB", "*bf16", 0x200),
                    ptr("HEAD", "*fp16", 0x100),
                    ptr("OUT", "*fp16", 0x5300),
                    i("o_row", 129280),
                    i("n_rows", 3),
                    i("n_cols", 129280),
                    i("seg0", 0),
                ],
                consts: vec![
                    const_i("BN", 64),
                    const_i("SUB", 4),
                    const_i("RANK", 256),
                    const_i("NP", 16),
                    const_i("PDL", 1),
                ],
            }
        );

        // _score: lg_w 128 -> lw = 128, l_seg = nc, l_row = block * lw
        assert_eq!(
            launches[1],
            TritonLaunch {
                name: "_score".into(),
                grid: [127, 1, 1],
                args: vec![
                    ptr("LG", "*fp32", 0x3000),
                    i("l_seg", 129280),
                    i("l_row", 5 * 128),
                    ptr("TOK", "*i64", 0x4000),
                    i("t_stride", 4),
                    ptr("SLOT", "*i32", 0x100),
                    ptr("CACHE", "*fp16", 0x200),
                    i("c_row", 129280),
                    ptr("STAGE", "*fp16", 0x5300),
                    i("s_row", 129280),
                    ptr("PV", "*fp32", 0x5000),
                    ptr("PI", "*i32", 0x5100),
                    i("n_rows", 3),
                    i("n_cols", 129280),
                    i("seg0", 0),
                    i("n_part", 127),
                ],
                consts: vec![const_i("BC", 1024), const_i("PDL", 1)],
            }
        );

        // _finish: split is false -> send 0
        assert_eq!(
            launches[2],
            TritonLaunch {
                name: "_finish".into(),
                grid: [3, 1, 1],
                args: vec![
                    ptr("PV", "*fp32", 0x5000),
                    ptr("PI", "*i32", 0x5100),
                    i("n_part", 127),
                    ptr("OUT", "*i64", 0x4008),
                    i("o_stride", 4),
                    ptr("SEND", "*fp32", 0x5200),
                    i("send", 0),
                ],
                consts: vec![const_i("BP", 128), const_i("PDL", 1)],
            }
        );
    }

    #[test]
    fn pick_launch_exact() {
        let t = Tri::default();
        let m = Markov::init(&Config::default(), tp2(1), 0x100, 0x200, 0x300).unwrap();
        assert_eq!(
            m.pick(&t, 0x9000, 2, 0x4000, 4, 3, 0).unwrap(),
            TritonLaunch {
                name: "_pick".into(),
                grid: [3, 1, 1],
                args: vec![
                    ptr("G", "*fp32", 0x9000),
                    i("n_rows", 3),
                    ptr("OUT", "*i64", 0x4008),
                    i("o_stride", 4),
                ],
                consts: vec![const_i("WORLD", 2), const_i("PDL", 1)],
            }
        );
    }

    #[test]
    fn matmul_bf16_and_fp32_with_and_without_bias() {
        let t = Tri::default();
        let scale = const_f("SCALE", HAD_SCALE);
        assert_eq!(HAD_SCALE.to_bits(), 0x3db504f3);

        let bf16 = matmul(
            &t,
            0x100,
            0x200,
            0x300,
            0x400,
            None,
            0x500,
            OutType::Bf16,
            1024,
            256,
            5120,
            1024,
        )
        .unwrap();
        assert_eq!(
            bf16,
            TritonLaunch {
                name: "_gemm".into(),
                grid: [16, 1, 1],
                args: vec![
                    ptr("X", "*fp16", 0x100),
                    ptr("W", "*fp16", 0x200),
                    ptr("H", "*bf16", 0x300),
                    ptr("SVH", "*fp16", 0x400),
                    ptr("BIAS", "*fp16", 0x400),
                    ptr("OUT", "*bf16", 0x500),
                    i("M", 256),
                    i("o_stride", 1024),
                ],
                consts: vec![
                    const_i("K", 5120),
                    const_i("N", 1024),
                    const_i("BM", 128),
                    const_i("BK", 32),
                    const_i("GROUP", 8),
                    const_i("HAS_BIAS", 0),
                    scale.clone(),
                ],
            }
        );
        assert!(!bf16.consts.iter().any(|c| c.name == "PDL"));

        let fp32 = matmul(
            &t,
            0x100,
            0x200,
            0x300,
            0x400,
            Some(0x600),
            0x700,
            OutType::Fp32,
            2048,
            129,
            5120,
            256,
        )
        .unwrap();
        assert_eq!(
            fp32,
            TritonLaunch {
                name: "_gemm".into(),
                grid: [4, 1, 1],
                args: vec![
                    ptr("X", "*fp16", 0x100),
                    ptr("W", "*fp16", 0x200),
                    ptr("H", "*bf16", 0x300),
                    ptr("SVH", "*fp16", 0x400),
                    ptr("BIAS", "*fp16", 0x600),
                    ptr("OUT", "*fp32", 0x700),
                    i("M", 129),
                    i("o_stride", 2048),
                ],
                consts: vec![
                    const_i("K", 5120),
                    const_i("N", 256),
                    const_i("BM", 128),
                    const_i("BK", 32),
                    const_i("GROUP", 8),
                    const_i("HAS_BIAS", 1),
                    scale.clone(),
                ],
            }
        );
    }

    #[test]
    fn overflowing_launch_scalars_are_reported() {
        let t = Tri::default();
        let m = Markov::init(&Config::default(), TP2, 0, 0, 0).unwrap();
        assert_eq!(
            m.bias(&t, 0, 0, 0, 0, 0, usize::MAX),
            Err(MarkovError::Overflow)
        );
        assert_eq!(
            matmul(
                &t,
                0,
                0,
                0,
                0,
                None,
                0,
                OutType::Bf16,
                0,
                usize::MAX,
                0,
                128,
            ),
            Err(MarkovError::Overflow)
        );
    }
}
