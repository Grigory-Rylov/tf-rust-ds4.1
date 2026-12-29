//! sample.cu's keyed draws: candidate count, the Rule struct layout, and launch planning.
//! Mirrors the pure parts of `cuda/sample.zig`.

use crate::cuda_abi::Dim3;
use crate::cuda_launch::{Args, Config};

/// exact_sampling.MARGIN: candidates read beyond top_k.
pub const MARGIN: usize = 8;
/// The most candidates one keyed program ranks.
pub const MAX_CANDIDATES: usize = 256;

/// Candidates a draw takes from `vocab` columns.
pub fn count(k: usize, vocab: usize) -> usize {
    vocab.min(k + MARGIN)
}

/// sample.cu's Rule: the seed, 1 / T, top_p, the candidates' near window, ln(min_p) and top_k (0: off).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rule {
    pub seed: u64,
    pub inv_t: f32,
    pub top_p: f32,
    pub near: f32,
    pub min_log: f32,
    pub top_k: u32,
    pub pad: u32,
}

impl Rule {
    pub fn new(seed: u64, inv_t: f32, top_p: f32, near: f32, min_log: f32, top_k: u32) -> Self {
        Self {
            seed,
            inv_t,
            top_p,
            near,
            min_log,
            top_k,
            pad: 0,
        }
    }
}

pub const DRAW_FN: &str = "tf_draw";
pub const DRAW_IDS_FN: &str = "tf_draw_ids";
pub const LOGPROB_ROWS_FN: &str = "tf_logprob_rows";

#[derive(Default)]
pub struct Launch {
    pub function: &'static str,
    pub config: Config,
    pub args: Args,
}

/// Row r of bf16 logits drawn at position meta[0] + r + 1 + offset; columns are `ids` token ids if given.
#[allow(clippy::too_many_arguments)]
pub fn draw(
    logits: u64,
    vocab: usize,
    rule_ptr: u64,
    meta: u64,
    offset: usize,
    out: u64,
    rows: usize,
    ids: Option<u64>,
    prob: Option<u64>,
) -> Launch {
    let mut args = Args::new();
    args.add(logits);
    args.add(vocab as u32);
    args.add(rule_ptr);
    args.add(meta);
    args.add(offset as i32);
    args.add(out);
    if let Some(x) = ids {
        args.add(x);
    }
    args.add(prob.unwrap_or(0));
    Launch {
        function: if ids.is_some() { DRAW_IDS_FN } else { DRAW_FN },
        config: Config {
            grid: Dim3 {
                x: rows as u32,
                y: 1,
                z: 1,
            },
            block: Dim3 { x: 1024, y: 1, z: 1 },
            ..Config::default()
        },
        args,
    }
}

/// Each bf16 logits row's logprob words at `out`: its pick in `picks`, its `k` best tokens, its rank if `rank`.
pub fn logprob_rows(
    logits: u64,
    vocab: usize,
    picks: u64,
    k: u8,
    rank: bool,
    out: u64,
    rows: usize,
) -> Launch {
    let mut args = Args::new();
    args.add(logits);
    args.add(vocab as u32);
    args.add(picks);
    args.add(k as u32);
    args.add(u32::from(rank));
    args.add(out);
    Launch {
        function: LOGPROB_ROWS_FN,
        config: Config {
            grid: Dim3 {
                x: rows as u32,
                y: 1,
                z: 1,
            },
            block: Dim3 { x: 1024, y: 1, z: 1 },
            ..Config::default()
        },
        args,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rule_layout_matches_the_kernels() {
        assert_eq!(std::mem::size_of::<Rule>(), 32);
        let r = Rule::new((1u64 << 63) | 5, 2.0, 0.9, 20.0, -3.0, 7);
        let bytes = unsafe {
            std::slice::from_raw_parts(&r as *const Rule as *const u8, std::mem::size_of::<Rule>())
        };
        assert_eq!(u64::from_le_bytes(bytes[0..8].try_into().unwrap()), (1u64 << 63) | 5);
        assert_eq!(f32::from_le_bytes(bytes[8..12].try_into().unwrap()), 2.0);
        assert_eq!(f32::from_le_bytes(bytes[12..16].try_into().unwrap()), 0.9);
        assert_eq!(f32::from_le_bytes(bytes[16..20].try_into().unwrap()), 20.0);
        assert_eq!(f32::from_le_bytes(bytes[20..24].try_into().unwrap()), -3.0);
        assert_eq!(u32::from_le_bytes(bytes[24..28].try_into().unwrap()), 7);
        assert_eq!(u32::from_le_bytes(bytes[28..32].try_into().unwrap()), 0);
        assert_eq!(count(20, 131072), 28);
        assert_eq!(count(300, 131072), 308);
        assert_eq!(count(20, 10), 10);
    }

    #[test]
    fn draw_and_logprob_rows_launch_plans() {
        let d = draw(0x10, 131072, 0x20, 0x30, 4, 0x40, 3, None, None);
        assert_eq!(d.function, DRAW_FN);
        assert_eq!(d.config.grid, Dim3 { x: 3, y: 1, z: 1 });
        assert_eq!(d.config.block, Dim3 { x: 1024, y: 1, z: 1 });
        assert_eq!(d.args.len(), 7);
        assert_eq!(d.args.integer(1), Some(131072));
        assert_eq!(d.args.integer(4), Some(4));
        assert_eq!(d.args.integer(6), Some(0));
        assert_eq!(d.args.integer(7), None);

        let di = draw(0x10, 10, 0x20, 0x30, 4, 0x40, 1, Some(0x50), Some(0x60));
        assert_eq!(di.function, DRAW_IDS_FN);
        assert_eq!(di.args.len(), 8);
        assert_eq!(di.args.integer(6), Some(0x50));
        assert_eq!(di.args.integer(7), Some(0x60));

        let lp = logprob_rows(0x10, 100, 0x20, 5, true, 0x30, 2);
        assert_eq!(lp.function, LOGPROB_ROWS_FN);
        assert_eq!(lp.args.len(), 6);
        assert_eq!(lp.args.integer(3), Some(5));
        assert_eq!(lp.args.integer(4), Some(1));
    }
}
