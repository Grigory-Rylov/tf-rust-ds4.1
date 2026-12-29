//! experts.route's plan on experts.cu's kernels: routed pairs grouped by expert into items.
//! Mirrors the pure parts of `cuda/grouped.zig`.

use crate::cuda_abi::Dim3;
use crate::cuda_launch::{Args, Config};

/// Pairs the one-block plan takes; wider plans rank in blocks of 1024 pairs.
pub const SMALL: usize = 1024;

/// experts.max_items: an item per used expert plus one per `tile` pairs past its first.
pub fn max_items(pairs: usize, experts: usize, tile: usize) -> usize {
    pairs.min(experts) + pairs / tile
}

/// Scratch the plan writes: members, items (expert, first, count), counts, and the wide path's rank and hist.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub members: u64,
    pub items: u64,
    pub counts: u64,
    pub rank: u64,
    pub hist: u64,
}

pub const SYMBOL_PLAN: &str = "_ZN10tf_experts11plan_kernelEPKiiiiPiS2_S2_";
pub const SYMBOL_RANK: &str = "_ZN10tf_experts9plan_rankEPKiiiPiS2_";
pub const SYMBOL_OFFSETS: &str = "_ZN10tf_experts12plan_offsetsEiiiPiS0_S0_";
pub const SYMBOL_SCATTER: &str = "_ZN10tf_experts12plan_scatterEPKiiiS1_S1_Pi";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    PlanSmall,
    PlanRank,
    PlanOffsets,
    PlanScatter,
}

#[derive(Default)]
pub struct Launch {
    pub stage: Option<Stage>,
    pub config: Config,
    pub args: Args,
}

fn go(stage: Stage, grid: usize, block: u32, args: Args) -> Launch {
    Launch {
        stage: Some(stage),
        config: Config {
            grid: Dim3 {
                x: grid as u32,
                y: 1,
                z: 1,
            },
            block: Dim3 {
                x: block,
                y: 1,
                z: 1,
            },
            ..Config::default()
        },
        args,
    }
}

/// experts.route: `pairs` int32 expert ids at `picks` grouped into items of at most `tile` pairs.
pub fn route(picks: u64, pairs: usize, count: usize, tile: usize, p: Plan) -> Vec<Launch> {
    if pairs <= SMALL {
        let mut a = Args::new();
        a.add(picks);
        for v in [pairs, count, tile] {
            a.add(v as i32);
        }
        for v in [p.members, p.items, p.counts] {
            a.add(v);
        }
        return vec![go(Stage::PlanSmall, 1, 1024, a)];
    }
    let nblk = (pairs + 1023) / 1024;
    let mut a = Args::new();
    a.add(picks);
    a.add(pairs as i32);
    a.add(count as i32);
    a.add(p.rank);
    a.add(p.hist);
    let mut b = Args::new();
    for v in [nblk, count, tile] {
        b.add(v as i32);
    }
    for v in [p.hist, p.items, p.counts] {
        b.add(v);
    }
    let mut c = Args::new();
    c.add(picks);
    c.add(pairs as i32);
    c.add(count as i32);
    for v in [p.rank, p.hist, p.members] {
        c.add(v);
    }
    vec![
        go(Stage::PlanRank, nblk, 1024, a),
        go(Stage::PlanOffsets, 1, 1024, b),
        go(Stage::PlanScatter, (pairs + 255) / 256, 256, c),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_capacity_as_experts_max_items() {
        assert_eq!(max_items(7, 385, 16), 7);
        assert_eq!(max_items(2100, 385, 64), 385 + 2100 / 64);
        assert_eq!(max_items(21, 385, 16), 22);
    }

    #[test]
    fn small_and_wide_routes_use_the_expected_grids_and_arguments() {
        let p = Plan {
            members: 11,
            items: 12,
            counts: 13,
            rank: 14,
            hist: 15,
        };
        let small = route(0x100, 7, 385, 16, p);
        assert_eq!(small.len(), 1);
        assert_eq!(small[0].stage, Some(Stage::PlanSmall));
        assert_eq!(small[0].config.grid, Dim3 { x: 1, y: 1, z: 1 });
        assert_eq!(small[0].config.block, Dim3 { x: 1024, y: 1, z: 1 });
        assert_eq!(small[0].args.len(), 7);
        assert_eq!(small[0].args.integer(0), Some(0x100));
        assert_eq!(small[0].args.integer(1), Some(7));
        assert_eq!(small[0].args.integer(3), Some(16));
        assert_eq!(small[0].args.integer(4), Some(11));
        assert_eq!(small[0].args.integer(6), Some(13));

        let wide = route(0x200, 2100, 385, 64, p);
        assert_eq!(wide.len(), 3);
        assert_eq!(wide[0].stage, Some(Stage::PlanRank));
        assert_eq!(wide[0].config.grid.x, 3);
        assert_eq!(wide[0].config.block.x, 1024);
        assert_eq!(wide[0].args.integer(4), Some(15));
        assert_eq!(wide[1].stage, Some(Stage::PlanOffsets));
        assert_eq!(wide[1].config.grid.x, 1);
        assert_eq!(wide[1].args.integer(0), Some(3));
        assert_eq!(wide[1].args.integer(5), Some(13));
        assert_eq!(wide[2].stage, Some(Stage::PlanScatter));
        assert_eq!(wide[2].config.grid.x, (2100 + 255) / 256);
        assert_eq!(wide[2].config.block.x, 256);
        assert_eq!(wide[2].args.integer(5), Some(11));
    }
}
