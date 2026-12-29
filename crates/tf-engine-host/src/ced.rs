//! CED bounded replay prefill: the replay rules and the stash bookkeeping (host only).
//! Mirrors the pure host parts of `ced.zig`.

use tf_config::Config;

use crate::forward_types::{KEEP, RING};

pub const REPLAY_ROWS: u32 = crate::forward_types::REPLAY_ROWS;
pub const KEEP_ROWS: u32 = KEEP;
pub const RING_ROWS: u32 = RING;

/// snapshot and piece alignment
pub const GRID: u64 = 16;
/// a prompt snapshot needs this many tokens
pub const SESSION_MIN: u64 = 64;
/// session tag prefill field: the fast prefill path, prompt snapshots only; exact-tag (0) turn entries never resume
pub const TAG_FAST: u32 = 1 << 8;
/// with the CED field (replay mode index << 4): replay entries never resume full ones
pub const TAG: u32 = TAG_FAST | (1 << 4);

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum CedError {
    #[error("NoDecoder")]
    NoDecoder,
    #[error("EngramInDecoder")]
    EngramInDecoder,
    #[error("StashGap")]
    StashGap,
}

/// The first ratio-1 layer: must be a kv source, and no decoder layer may be an Engram layer.
pub fn decoder_start(cfg: &Config) -> Result<u32, CedError> {
    let mut d = cfg.layers;
    for i in 0..cfg.layers {
        if cfg.compress_ratio(i) == 1 {
            d = i;
            break;
        }
    }
    if d >= cfg.layers || !cfg.is_kv_source(d) {
        return Err(CedError::NoDecoder);
    }
    for &l in &cfg.engram_layers {
        if l >= d {
            return Err(CedError::EngramInDecoder);
        }
    }
    Ok(d)
}

/// The decoder replay of a prompt whose prefilled part ends at `end` (= n - 1): rows `[r0, end)`, m = end - r0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tail {
    pub r0: u64,
    pub m: u32,
}

pub fn tail_of(end: u64) -> Tail {
    let m = end.min(KEEP as u64) as u32;
    Tail { r0: end - m as u64, m }
}

/// The last grid point strictly before a prompt's end.
pub fn snapshot_point(n: u64) -> u64 {
    if n > 0 {
        (n - 1) / GRID * GRID
    } else {
        0
    }
}

/// Where a prompt of `n` tokens resumed at `cached` is snapshotted, or null.
pub fn save_point(n: u64, cached: u64) -> Option<u64> {
    let s = snapshot_point(n);
    if s > cached && s >= SESSION_MIN {
        Some(s)
    } else {
        None
    }
}

/// A suffix rule: how many rows the decoder's first layer consumes, and whether those rows are the full forward's.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rule {
    pub rows: u32,
    pub exact: bool,
}

/// The exact rule for `kept` rows: the cone's rows, which the full forward's bits match.
pub fn rule(cfg: &Config, kept: u32) -> Result<Rule, CedError> {
    Ok(Rule {
        rows: suffix_rows(cfg, kept)?,
        exact: true,
    })
}

/// The decoder suffix cone: the rows the encoder's last layer must produce for the decoder to stay exact.
pub fn suffix_rows(cfg: &Config, kept: u32) -> Result<u32, CedError> {
    let d = decoder_start(cfg)?;
    Ok(kept + (cfg.layers - d) * (cfg.window - 1))
}

/// Every row: an encoder layer is not cone-limited.
pub const ALL_ROWS: u32 = u32::MAX;

/// The rows layer `layer` computes over a prompt of `n` rows: its cone's, or all of them for an encoder layer.
pub fn layer_rows_of(cfg: &Config, kept: u32, layer: u32, n: u32) -> Result<u32, CedError> {
    let rows = layer_rows(cfg, kept, layer)?;
    Ok(if rows == ALL_ROWS { n } else { rows.min(n) })
}

fn layer_rows(cfg: &Config, kept: u32, layer: u32) -> Result<u32, CedError> {
    let d = decoder_start(cfg)?;
    if layer < d {
        return Ok(ALL_ROWS);
    }
    Ok(kept + (cfg.layers - 1 - layer) * (cfg.window - 1))
}

/// The replay before a save at S: the cone's rows `[S - R, S)`, or null when the segment since `cached` is shorter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Replay {
    pub r0: u64,
    pub s: u64,
}

pub fn snapshot_replay_with(
    cfg: &Config,
    n: u64,
    cached: u64,
    kept: u32,
) -> Result<Option<Replay>, CedError> {
    let Some(s) = save_point(n, cached) else {
        return Ok(None);
    };
    if s < cached {
        return Ok(None);
    }
    let r = suffix_rows(cfg, kept)? as u64;
    if s - cached < r {
        return Ok(None);
    }
    Ok(Some(Replay { r0: s - r, s }))
}

/// The replay before a save at S under the release config: the cone's rows `[S - R, S)`, or null when too short.
pub fn snapshot_replay(n: u64, cached: u64, kept: u32) -> Result<Option<Replay>, CedError> {
    let cfg = Config::default();
    snapshot_replay_with(&cfg, n, cached, kept)
}

/// The drafter hand-off before the first verify row: one ingest of the last `window` taps rows from `row0` at `start`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Handoff {
    pub start: u64,
    pub row0: u32,
    pub n: u32,
}

pub fn handoff(at: u64, rows: u32, window: u32) -> Option<Handoff> {
    if rows == 0 || window == 0 {
        return None;
    }
    let skip = rows.saturating_sub(window);
    Some(Handoff {
        start: at + skip as u64,
        row0: skip,
        n: rows - skip,
    })
}

/// One contiguous run of positions in the ring: rows `[row, row + n)` hold positions `[at, at + n)` of a range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub row: u32,
    pub n: u32,
    pub at: u32,
}

/// Positions `[a, b)` (at most `RING`) as at most two contiguous ring runs; `at` counts from a.
pub fn spans(a: u64, b: u64) -> Vec<Span> {
    debug_assert!(b >= a && b - a <= RING as u64);
    let total = (b - a) as u32;
    if total == 0 {
        return Vec::new();
    }
    let r = (a % RING as u64) as u32;
    let first = total.min(RING - r);
    let first_span = Span {
        row: r,
        n: first,
        at: 0,
    };
    if first == total {
        return vec![first_span];
    }
    vec![
        first_span,
        Span {
            row: 0,
            n: total - first,
            at: first,
        },
    ]
}

/// The stash roles (streams [ring, 4 D], normed input, fp32 pre / post [ring, 4], comb [ring, 16]) in glue-step order.
pub const ROLES: [&str; 5] = [
    "s.ced.x",
    "s.ced.out",
    "s.ced.pre",
    "s.ced.post",
    "s.ced.comb",
];
