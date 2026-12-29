//! The model's pure planning pieces: prompt/round limits, switches, snapshot and extent copies, draft absorb items.
//! Mirrors the pure parts of `families/dsv41/model.zig` and the row views it indexes.

use crate::environment::Env;

pub const CHUNK_ROWS: usize = 4096;
pub const WAVE_ROWS: usize = 2048;
pub const RESUME_ROWS: usize = 2048;
pub const MAX_STREAMS: usize = 32;
pub const MAX_STREAMS_DEFAULT: usize = 4;
pub const RING_BYTES: usize = 4456448;
pub const PROMPT_RAW_ROWS: usize = 64;
pub const ROUND_MAX_ROWS: usize = 64;
pub const ROUND_DEFAULT_ROWS: usize = 16;
pub const BUCKET_MIN: usize = 1024;
pub const MAX_CLOCKS: usize = 512;

/// graph.py bucket_for: the context bucket of a round whose deepest row sees n positions, in a pool of `cap`.
pub fn bucket_for(n: usize, cap: usize) -> usize {
    let mut b = BUCKET_MIN;
    while b < n {
        b *= 2;
    }
    b.min(cap.max(BUCKET_MIN))
}

/// `TF_DS_WAVES=1`: a prompt pass of more than wave_rows rows runs as two waves.
pub fn waves_on(get: &impl Env) -> bool {
    get.get("TF_DS_WAVES").as_deref() == Some("1")
}

/// `TF_DS_2D_GU=parity`: the 2D split's experts with half the gate / up blocks a pair.
pub fn parity_gu(get: &impl Env) -> bool {
    get.get("TF_DS_2D_GU").as_deref() == Some("parity")
}

/// `TF_DS_PAR_ONE`: unset or anything but "0" runs the parity split's decode gate / up in one launch.
pub fn par_one(get: &impl Env) -> bool {
    get.get("TF_DS_PAR_ONE").as_deref() != Some("0")
}

/// `TF_DS_CLOCK_RATIO`: the compress ratio whose layers mode 3 times, 2 unless set or invalid.
pub fn clock_ratio(get: &impl Env) -> u8 {
    get.get("TF_DS_CLOCK_RATIO")
        .and_then(|v| v.parse::<u8>().ok())
        .unwrap_or(2)
}

#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    pub model_dir: String,
    pub cache_dir: String,
    pub kit_dir: String,
    pub aot_dir: Option<String>,
    pub rank: u32,
    pub world: u32,
    pub master: [u8; 4],
    pub port: u16,
    pub engram_dir: Option<String>,
    pub token_map: Option<String>,
    pub pool: usize,
    pub context: usize,
    pub drafts: bool,
    pub rdma_devices: Option<String>,
    pub rdma_kernels: Option<String>,
    pub graphs: bool,
    pub side: bool,
    pub prefetch: bool,
    pub engram_aio: bool,
    pub arena_bytes: usize,
    pub round_rows: usize,
    pub streams: usize,
    pub round_ms: Option<Vec<f64>>,
    pub vision_bias: Option<String>,
}

impl Options {
    pub fn new(model_dir: impl Into<String>, cache_dir: impl Into<String>, kit_dir: impl Into<String>) -> Self {
        Self {
            model_dir: model_dir.into(),
            cache_dir: cache_dir.into(),
            kit_dir: kit_dir.into(),
            aot_dir: None,
            rank: 0,
            world: 1,
            master: [0; 4],
            port: 0,
            engram_dir: None,
            token_map: None,
            pool: 1 << 18,
            context: 0,
            drafts: true,
            rdma_devices: None,
            rdma_kernels: None,
            graphs: false,
            side: false,
            prefetch: false,
            engram_aio: false,
            arena_bytes: 0,
            round_rows: ROUND_DEFAULT_ROWS,
            streams: MAX_STREAMS_DEFAULT,
            round_ms: None,
            vision_bias: None,
        }
    }
}

/// A window of a concurrent round: its first row, its rows, its stream's ids through the window.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Window {
    pub row: usize,
    pub n: usize,
    pub seq: Vec<i32>,
}

/// A round's row inputs and the windows it serves.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Rows {
    pub ids: Vec<i64>,
    pub pos: Vec<i64>,
    pub base: i64,
    pub end: i64,
    pub slots: Option<Vec<i64>>,
    pub bases: Option<Vec<i64>>,
    pub ends: Option<Vec<i64>>,
    pub windows: Option<Vec<Window>>,
}

impl Rows {
    pub fn slot_of(&self, i: usize) -> i64 {
        self.slots.as_ref().map_or(0, |v| v[i])
    }

    pub fn base_of(&self, i: usize) -> i64 {
        self.bases.as_ref().map_or(self.base, |v| v[i])
    }

    pub fn end_of(&self, i: usize) -> i64 {
        self.ends.as_ref().map_or(self.end, |v| v[i])
    }
}

/// An absorb_many item: a drafting stream's slot, its window rows' taps and the window's position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftItem {
    pub slot: usize,
    pub taps: u64,
    pub n: usize,
    pub start: usize,
}

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ModelPlanError {
    #[error("BadRound")]
    BadRound,
    #[error("BadSlot")]
    BadSlot,
    #[error("BadChunk")]
    BadChunk,
    #[error("BadView")]
    BadView,
}

/// Validates a round's row inputs and returns its context bucket (the deepest row + 1, in `pool_cap`).
pub fn round_bucket(rows: &Rows, round_rows: usize, pool_cap: usize) -> Result<usize, ModelPlanError> {
    let r = rows.ids.len();
    if r == 0 || r > round_rows || rows.pos.len() != r {
        return Err(ModelPlanError::BadRound);
    }
    let mut deepest = 0usize;
    for &p in &rows.pos {
        if p < 0 {
            return Err(ModelPlanError::BadRound);
        }
        deepest = deepest.max(p as usize + 1);
    }
    Ok(bucket_for(deepest, pool_cap))
}

/// Cuts a round's layers before each Engram layer: the stretches (first, end) the forward runs.
pub fn engram_stretches(has_engram: &[bool]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut li = 0usize;
    while li < has_engram.len() {
        let mut end = li + 1;
        while end < has_engram.len() && !has_engram[end] {
            end += 1;
        }
        out.push((li, end));
        li = end;
    }
    out
}

/// The drafter items `verify` absorbs after a round: one per window whose stream drafts.
pub fn absorb_items(
    rows: &Rows,
    absorb: &[bool],
    taps_base: u64,
    taps_w: usize,
) -> Result<Vec<DraftItem>, ModelPlanError> {
    let wins = rows.windows.as_ref().ok_or(ModelPlanError::BadRound)?;
    if wins.len() != absorb.len() {
        return Err(ModelPlanError::BadRound);
    }
    let slots = rows.slots.as_ref().ok_or(ModelPlanError::BadRound)?;
    let mut items = Vec::new();
    for (win, &yes) in wins.iter().zip(absorb) {
        if !yes {
            continue;
        }
        if win.row >= rows.pos.len() || win.row >= slots.len() || slots[win.row] < 0 {
            return Err(ModelPlanError::BadRound);
        }
        if items.len() >= MAX_STREAMS {
            return Err(ModelPlanError::BadRound);
        }
        let slot = usize::try_from(slots[win.row]).map_err(|_| ModelPlanError::BadSlot)?;
        items.push(DraftItem {
            slot,
            taps: taps_base + (win.row * taps_w * 2) as u64,
            n: win.n,
            start: rows.pos[win.row] as usize,
        });
    }
    Ok(items)
}

/// A kept prompt state's own bytes: one slot's window ring of every layer and positional stores of every ratio-2 layer.
pub fn snap_bytes(
    rings_len: usize,
    ring_bytes: usize,
    raw_rows: usize,
    head_dim: usize,
    raw_kv_live: &[u64],
    raw_score_live: &[u64],
) -> usize {
    let pb = raw_rows * head_dim * 4;
    let mut n = rings_len * ring_bytes;
    for (&k, &sc) in raw_kv_live.iter().zip(raw_score_live) {
        if k != 0 {
            n += pb;
        }
        if sc != 0 {
            n += pb;
        }
    }
    n
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyOp {
    pub src: u64,
    pub dst: u64,
    pub bytes: usize,
}

/// Slot `slot`'s own state into `buf` (`save`) or back from it, in the stream's order.
pub fn snap_copy_ops(
    rings: &[u64],
    ring_bytes: usize,
    raw_kv_live: &[u64],
    raw_score_live: &[u64],
    raw_rows: usize,
    head_dim: usize,
    slot: usize,
    buf: u64,
    save: bool,
) -> Vec<CopyOp> {
    let pb = raw_rows * head_dim * 4;
    let mut ops = Vec::new();
    let mut at = buf;
    let state = |live: u64, kept: u64, bytes: usize| {
        if save {
            CopyOp {
                src: live,
                dst: kept,
                bytes,
            }
        } else {
            CopyOp {
                src: kept,
                dst: live,
                bytes,
            }
        }
    };
    for &r in rings {
        ops.push(state(r + (slot * ring_bytes) as u64, at, ring_bytes));
        at += ring_bytes as u64;
    }
    for (&k, &sc) in raw_kv_live.iter().zip(raw_score_live) {
        for live in [k, sc] {
            if live != 0 {
                ops.push(state(live + (slot * pb) as u64, at, pb));
                at += pb as u64;
            }
        }
    }
    ops
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExtentLayer {
    pub has_comp_wkv: bool,
    pub ratio: usize,
    pub has_idx_wk: bool,
    pub comp_codes: u64,
    pub comp_scales: u64,
    pub idx_codes: u64,
    pub idx_scales: u64,
}

/// Compressed rows of positions [0, at) of the extent at `from` copied into the extent at `to`.
pub fn copy_extent_ops(
    layers: &[ExtentLayer],
    from: usize,
    to: usize,
    at: usize,
    head_dim: usize,
    index_head_dim: usize,
) -> Result<Vec<CopyOp>, ModelPlanError> {
    let mut ops = Vec::new();
    for lay in layers {
        if !lay.has_comp_wkv {
            continue;
        }
        let r = lay.ratio;
        if r == 0 || from % r != 0 || to % r != 0 || at % r != 0 {
            return Err(ModelPlanError::BadView);
        }
        let n = at / r;
        let mut span = |plane: u64, row: usize| {
            let off = row as u64;
            ops.push(CopyOp {
                src: plane + (from / r) as u64 * off,
                dst: plane + (to / r) as u64 * off,
                bytes: n * row,
            });
        };
        span(lay.comp_codes, head_dim / 2);
        span(lay.comp_scales, head_dim / 16);
        if lay.has_idx_wk {
            span(lay.idx_codes, index_head_dim / 2);
            span(lay.idx_scales, index_head_dim / 32);
        }
    }
    Ok(ops)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FillKind {
    Single,
    Pair,
}

/// Validates a fill chunk and picks a single pass or the two-wave pair.
pub fn fill_chunk_kind(
    seq_len: usize,
    start: usize,
    n: usize,
    waves: bool,
) -> Result<FillKind, ModelPlanError> {
    if n == 0 || n > CHUNK_ROWS || seq_len != start + n {
        return Err(ModelPlanError::BadChunk);
    }
    if waves && n > WAVE_ROWS {
        Ok(FillKind::Pair)
    } else {
        Ok(FillKind::Single)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: std::collections::HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        move |k: &str| map.get(k).cloned()
    }

    #[test]
    fn round_bucket_validates_rows_and_cuts_at_engram_layers() {
        let rows = Rows {
            ids: vec![1, 2],
            pos: vec![0, 1024],
            ..Rows::default()
        };
        assert_eq!(round_bucket(&rows, 16, 4096), Ok(2048));
        assert_eq!(round_bucket(&rows, 1, 4096), Err(ModelPlanError::BadRound));
        let mut bad = rows.clone();
        bad.pos = vec![0];
        assert_eq!(round_bucket(&bad, 16, 4096), Err(ModelPlanError::BadRound));
        bad.pos = vec![0, -1];
        assert_eq!(round_bucket(&bad, 16, 4096), Err(ModelPlanError::BadRound));

        assert_eq!(engram_stretches(&[]), vec![]);
        assert_eq!(engram_stretches(&[false, false]), vec![(0, 2)]);
        assert_eq!(engram_stretches(&[true, false, true, false]), vec![(0, 2), (2, 4)]);
        assert_eq!(engram_stretches(&[false, true, false]), vec![(0, 1), (1, 3)]);
    }

    #[test]
    fn round_bucket_rounds_to_powers_of_two_and_respects_the_pool() {
        assert_eq!(bucket_for(0, 4096), 1024);
        assert_eq!(bucket_for(1024, 4096), 1024);
        assert_eq!(bucket_for(1025, 4096), 2048);
        assert_eq!(bucket_for(1500, 4096), 2048);
        assert_eq!(bucket_for(5000, 4096), 4096);
        assert_eq!(bucket_for(5000, 100), 1024);
    }

    #[test]
    fn switches_match_the_environment() {
        assert!(waves_on(&env(&[("TF_DS_WAVES", "1")])));
        assert!(!waves_on(&env(&[])));
        assert!(!waves_on(&env(&[("TF_DS_WAVES", "true")])));
        assert!(parity_gu(&env(&[("TF_DS_2D_GU", "parity")])));
        assert!(!parity_gu(&env(&[])));
        assert!(par_one(&env(&[])));
        assert!(!par_one(&env(&[("TF_DS_PAR_ONE", "0")])));
        assert_eq!(clock_ratio(&env(&[])), 2);
        assert_eq!(clock_ratio(&env(&[("TF_DS_CLOCK_RATIO", "4")])), 4);
        assert_eq!(clock_ratio(&env(&[("TF_DS_CLOCK_RATIO", "x")])), 2);
    }

    #[test]
    fn snapshot_bytes_and_copy_ops_follow_the_ring_and_raw_stores() {
        let pb = 64 * 128 * 4;
        assert_eq!(snap_bytes(2, 100, 64, 128, &[1, 0], &[0, 1]), 200 + 2 * pb);
        let ops = snap_copy_ops(&[0x1000, 0x2000], 100, &[0x3000, 0], &[0, 0x4000], 64, 128, 3, 0x9000, true);
        assert_eq!(ops.len(), 4);
        assert_eq!(ops[0], CopyOp { src: 0x1000 + 300, dst: 0x9000, bytes: 100 });
        assert_eq!(ops[1], CopyOp { src: 0x2000 + 300, dst: 0x9000 + 100, bytes: 100 });
        assert_eq!(ops[2], CopyOp { src: 0x3000 + 3 * pb as u64, dst: 0x9000 + 200, bytes: pb });
        assert_eq!(ops[3], CopyOp { src: 0x4000 + 3 * pb as u64, dst: 0x9000 + 200 + pb as u64, bytes: pb });

        let back = snap_copy_ops(&[0x1000], 100, &[0], &[0], 64, 128, 1, 0x9000, false);
        assert_eq!(back[0], CopyOp { src: 0x9000, dst: 0x1000 + 100, bytes: 100 });
    }

    #[test]
    fn extent_copies_check_ratios_and_emit_the_plane_spans() {
        let lay = ExtentLayer {
            has_comp_wkv: true,
            ratio: 2,
            has_idx_wk: true,
            comp_codes: 0x1000,
            comp_scales: 0x2000,
            idx_codes: 0x3000,
            idx_scales: 0x4000,
        };
        let ops = copy_extent_ops(&[lay], 4, 8, 12, 128, 64).unwrap();
        assert_eq!(ops.len(), 4);
        assert_eq!(ops[0], CopyOp { src: 0x1000 + 2 * 64, dst: 0x1000 + 4 * 64, bytes: 6 * 64 });
        assert_eq!(ops[1], CopyOp { src: 0x2000 + 2 * 8, dst: 0x2000 + 4 * 8, bytes: 6 * 8 });
        assert_eq!(ops[2], CopyOp { src: 0x3000 + 2 * 32, dst: 0x3000 + 4 * 32, bytes: 6 * 32 });
        assert_eq!(ops[3], CopyOp { src: 0x4000 + 2 * 2, dst: 0x4000 + 4 * 2, bytes: 6 * 2 });
        assert_eq!(
            copy_extent_ops(&[lay], 3, 8, 12, 128, 64),
            Err(ModelPlanError::BadView)
        );
        let mut skipped = lay;
        skipped.has_comp_wkv = false;
        assert!(copy_extent_ops(&[skipped], 3, 8, 12, 128, 64).unwrap().is_empty());
    }

    #[test]
    fn fill_chunk_validation_and_wave_selection() {
        assert_eq!(fill_chunk_kind(10, 0, 10, false), Ok(FillKind::Single));
        assert_eq!(fill_chunk_kind(4096, 0, 4096, true), Ok(FillKind::Pair));
        assert_eq!(fill_chunk_kind(2048, 0, 2048, true), Ok(FillKind::Single));
        assert_eq!(fill_chunk_kind(10, 0, 0, false), Err(ModelPlanError::BadChunk));
        assert_eq!(fill_chunk_kind(10, 0, 11, false), Err(ModelPlanError::BadChunk));
        assert_eq!(fill_chunk_kind(4097, 0, 4097, false), Err(ModelPlanError::BadChunk));
    }

    #[test]
    fn absorb_items_use_the_window_row_taps_and_position() {
        let rows = Rows {
            ids: vec![0; 4],
            pos: vec![10, 20, 30, 40],
            slots: Some(vec![1, 2, 3, 4]),
            windows: Some(vec![
                Window { row: 0, n: 2, seq: vec![] },
                Window { row: 2, n: 3, seq: vec![] },
            ]),
            ..Rows::default()
        };
        let items = absorb_items(&rows, &[true, false], 0x1000, 16).unwrap();
        assert_eq!(
            items,
            vec![DraftItem { slot: 1, taps: 0x1000, n: 2, start: 10 }]
        );
        let items = absorb_items(&rows, &[true, true], 0x1000, 16).unwrap();
        assert_eq!(items[1], DraftItem { slot: 3, taps: 0x1000 + 2 * 16 * 2, n: 3, start: 30 });
        assert_eq!(
            absorb_items(&rows, &[true], 0, 16),
            Err(ModelPlanError::BadRound)
        );
        let mut no_windows = rows.clone();
        no_windows.windows = None;
        assert_eq!(
            absorb_items(&no_windows, &[], 0, 16),
            Err(ModelPlanError::BadRound)
        );
    }
}
