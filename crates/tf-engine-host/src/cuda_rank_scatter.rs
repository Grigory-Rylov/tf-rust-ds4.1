//! A reduce-scatter by rows in rank order: whole rows, rank shares, scratch sizing and the rank-sum launch.
//! Mirrors the pure parts of `cuda/rank_scatter.zig`.

use crate::cuda_abi::Dim3;
use crate::cuda_launch::{Args, Config};

/// Rank `rank`'s rows [lo, hi): whole rows, the first `rows % world` ranks one more.
pub fn share(rows: usize, world: usize, rank: usize) -> [usize; 2] {
    let base = rows / world;
    let extra = rows % world;
    let lo = rank * base + rank.min(extra);
    [lo, lo + base + usize::from(rank < extra)]
}

/// Bytes of the receive buffer `run` needs: a slot of the largest share for every rank.
pub fn scratch_bytes(rows: usize, world: usize, width: usize) -> usize {
    world * ((rows + world - 1) / world) * width * 4
}

/// One peer's send/recv addresses and element counts for the row reduce-scatter.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transfer {
    pub peer: usize,
    pub count: usize,
    pub send: u64,
    pub slot: u64,
}

/// The peer transfers `run` issues before the rank sum; the own rank is skipped.
pub fn transfers(
    rows: usize,
    world: usize,
    rank: usize,
    width: usize,
    partial: u64,
    scratch: u64,
) -> Vec<Transfer> {
    let mine = share(rows, world, rank);
    let n = (mine[1] - mine[0]) * width;
    let mut out = Vec::with_capacity(world.saturating_sub(1));
    for peer in 0..world {
        if peer == rank {
            continue;
        }
        let theirs = share(rows, world, peer);
        let count = (theirs[1] - theirs[0]) * width;
        let send = partial + (theirs[0] * width * 4) as u64;
        let slot = scratch + (peer * n * 4) as u64;
        out.push(Transfer {
            peer,
            count,
            send,
            slot,
        });
    }
    out
}

pub const SYMBOL_RANK_SUM: &str = "tf_rank_sum";

#[derive(Default)]
pub struct Launch {
    pub config: Config,
    pub args: Args,
}

/// out[i]: the ranks' terms added rank 0 first, `peers`' slot r (n apart) for every rank but `rank`, `own` for it.
pub fn rank_sum(
    peers: u64,
    own: u64,
    world: usize,
    rank: usize,
    n: usize,
    out: u64,
) -> Launch {
    let mut args = Args::new();
    for v in [peers, own] {
        args.add(v);
    }
    args.add(world as i32);
    args.add(rank as i32);
    args.add(n as i64);
    args.add(out);
    let blocks = ((n + 255) / 256).min(4096) as u32;
    Launch {
        config: Config {
            grid: Dim3 {
                x: blocks,
                y: 1,
                z: 1,
            },
            block: Dim3 { x: 256, y: 1, z: 1 },
            ..Config::default()
        },
        args,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shares_cover_rows_in_rank_order() {
        for rows in [0usize, 1, 4, 64, 2047, 2048] {
            for world in 1..6 {
                let mut at = 0usize;
                for r in 0..world {
                    let s = share(rows, world, r);
                    assert_eq!(at, s[0]);
                    assert_eq!(rows / world + usize::from(r < rows % world), s[1] - s[0]);
                    at = s[1];
                }
                assert_eq!(rows, at);
            }
        }
        assert_eq!(share(2048, 3, 0), [0, 683]);
        assert_eq!(share(2048, 3, 2), [1366, 2048]);
        assert_eq!(share(2047, 3, 1), [683, 1365]);
        assert_eq!(scratch_bytes(2048, 3, 4096), 3 * 683 * 4096 * 4);
    }

    #[test]
    fn transfers_and_rank_sum_plan() {
        let t = transfers(2048, 3, 1, 4, 0x1000, 0x2000);
        assert_eq!(t.len(), 2);
        assert_eq!(t[0].peer, 0);
        assert_eq!(t[0].count, 683 * 4);
        assert_eq!(t[0].send, 0x1000);
        assert_eq!(t[0].slot, 0x2000);
        assert_eq!(t[1].peer, 2);
        assert_eq!(t[1].count, 682 * 4);
        assert_eq!(t[1].send, 0x1000 + 1366 * 4 * 4);
        assert_eq!(t[1].slot, 0x2000 + 2 * 683 * 4 * 4);

        let l = rank_sum(0x10, 0x20, 3, 1, 2048 * 4, 0x30);
        assert_eq!(l.config.grid, Dim3 { x: (8192 + 255) / 256, y: 1, z: 1 });
        assert_eq!(l.config.block, Dim3 { x: 256, y: 1, z: 1 });
        assert_eq!(l.args.len(), 6);
        assert_eq!(l.args.integer(0), Some(0x10));
        assert_eq!(l.args.integer(2), Some(3));
        assert_eq!(l.args.integer(3), Some(1));
        assert_eq!(l.args.integer(4), Some(8192));
        assert_eq!(l.args.integer(5), Some(0x30));
        let cap = rank_sum(0, 0, 2, 0, 4096 * 256 * 4, 0);
        assert_eq!(cap.config.grid.x, 4096);
    }
}
