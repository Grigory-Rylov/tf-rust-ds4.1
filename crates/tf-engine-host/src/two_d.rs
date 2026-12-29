//! The exact 2D-TP4 split's pure planning: node `g = 2 p + r` is TP2 rank `r` of pair `p`.
//! Mirrors `prompt2d.zig`, `round2d.zig`, `draft2d.zig` and `ring2d.zig`.

use tf_config::Config;

use crate::rank_wants::Split;

/// The largest number of rows a decode round runs (round.zig `max_rows`).
pub const ROUND_ROWS: usize = 64;

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum TwoDError {
    #[error("UnsupportedWorld")]
    UnsupportedWorld,
    #[error("NotA2DSplit")]
    NotA2DSplit,
    #[error("UnequalPartialSplits")]
    UnequalPartialSplits,
    #[error("UnequalParityParts")]
    UnequalParityParts,
    #[error("NotFloat4")]
    NotFloat4,
}

/// The split of node `g` of `world` nodes: TP over 1 or 2, the 2D split over 4.
pub fn split(g: u32, world: u32) -> Result<Split, TwoDError> {
    match world {
        1 | 2 => Ok(Split::new(g, world)),
        4 => Ok(Split {
            rank: g % 2,
            world: 2,
            pair: Some(g / 2),
            ..Split::new(g % 2, 2)
        }),
        _ => Err(TwoDError::UnsupportedWorld),
    }
}

/// What the ranks of a run must agree on, checked at the start from the model's options.
/// Mirrors prompt2d.zig's extern Settings (48 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Settings {
    pub magic: u32,
    pub world: u32,
    pub streams: u32,
    pub round_rows: u32,
    pub rails: u32,
    pub drafts: u32,
    pub replay_floor: u32,
    pub idx_split: u32,
    pub neighbor_rdma: u32,
    pub reserved: u32,
    pub pool: u64,
}

impl Settings {
    pub const TAG: u32 = 0x31345344; // "DS41"

    /// What follower `rank` (its Settings `self`) would have to change to follow rank 0's `lead`,
    /// in words ("" when none).
    pub fn differ(&self, lead: &Settings, rank: u32) -> String {
        let mut out = String::new();
        let mut push = |clause: String| {
            if !out.is_empty() {
                out.push_str("; ");
            }
            out.push_str(&clause);
        };
        if self.world != lead.world {
            push(format!(
                "rank {rank} runs WORLD {} and rank 0 {}",
                self.world, lead.world
            ));
        }
        if self.streams < lead.streams {
            push(format!(
                "rank {rank} holds {} streams and rank 0 serves {}: start rank {rank} with --streams {} (or TF_DS_STREAMS={})",
                self.streams, lead.streams, lead.streams, lead.streams
            ));
        }
        if self.pool < lead.pool {
            push(format!(
                "rank {rank}'s pool holds {} positions and rank 0's {} (its --context, or TF_DS_WINDOW): start rank {rank} with --pool {}",
                self.pool, lead.pool, lead.pool
            ));
        }
        if self.round_rows != lead.round_rows {
            push(format!(
                "rank {rank} runs rounds of {} rows and rank 0 {}: start rank {rank} with --round-rows {} (or TF_DS_ROUND_ROWS={})",
                self.round_rows, lead.round_rows, lead.round_rows, lead.round_rows
            ));
        }
        if self.rails != lead.rails {
            push(format!(
                "rank {rank} has {} RDMA devices and rank 0 {} (TF_RDMA_DEVICES): give rank {rank} as many with --rdma",
                self.rails, lead.rails
            ));
        }
        if self.drafts != lead.drafts {
            push(format!(
                "rank {rank} {} the drafter and rank 0 {}: start rank {rank} with --drafts {}",
                if self.drafts != 0 { "loads" } else { "does not load" },
                if lead.drafts != 0 { "does" } else { "does not" },
                lead.drafts
            ));
        }
        if self.replay_floor != lead.replay_floor {
            push(format!(
                "rank {rank} has TF_DS_REPLAY_FLOOR={} and rank 0 {}: set the same on every rank",
                self.replay_floor, lead.replay_floor
            ));
        }
        if self.idx_split != lead.idx_split {
            push(format!(
                "rank {rank} splits the keyed indexer rows from {} columns and rank 0 from {} (TF_DS_IDX_SPLIT, 0: unset): set the same on every rank",
                self.idx_split, lead.idx_split
            ));
        }
        if self.neighbor_rdma != lead.neighbor_rdma {
            push(format!(
                "rank {rank} has TF_DS_NEIGHBOR_RDMA={} and rank 0 {}: set the same on every rank",
                self.neighbor_rdma, lead.neighbor_rdma
            ));
        }
        out
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            magic: Self::TAG,
            world: 0,
            streams: 0,
            round_rows: 0,
            rails: 0,
            drafts: 0,
            replay_floor: 0,
            idx_split: 0,
            neighbor_rdma: 0,
            reserved: 0,
            pool: 0,
        }
    }
}

fn len(r: Option<[usize; 2]>) -> usize {
    match r {
        Some(x) => x[1] - x[0],
        None => 0,
    }
}

/// A 2D node's part of the prompt path and decode rounds: the pairs' widths of each split
/// output and the exchange buffer byte sizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Geometry {
    pub r: usize,
    pub p: usize,
    /// The heads here (its pair's half of the rank's).
    pub heads: usize,
    /// wo_a's output a pair (its groups x o_lora): pair 0's, pair 1's.
    pub uw: [usize; 2],
    /// wo_b's output columns a pair.
    pub ow: [usize; 2],
    /// gate / up's columns a pair.
    pub gu: [usize; 2],
    /// down's output columns a pair.
    pub dw: [usize; 2],
    /// Engram wkv's output columns a pair (0 without an Engram layer).
    pub ew: [usize; 2],
    /// The head's vocabulary columns a pair.
    pub hw: [usize; 2],
    /// The parity split's rest width (0 without parity).
    pub ir: usize,
    /// The largest part a node sends.
    pub part_bytes: usize,
    /// [4, rows, widest] where the all-gathers land.
    pub parts: usize,
    /// This node's part at the wider pair's width.
    pub pad: usize,
    /// bf16 [cap, uw0 + uw1]: the rank's wo_a output.
    pub u_full: usize,
    /// fp16 [max(cap, ROUND_ROWS) * slots, gu0 + gu1 + ir]: the rank's expert intermediate.
    pub xd_full: usize,
    /// fp16 [ROUND_ROWS, uw[p]]: a round's half of wo_b's rotated input rows.
    pub own: usize,
}

impl Geometry {
    /// The widths from the split (both pairs') and the buffer sizes for chunks of up to `cap` rows.
    pub fn new(c: &Config, s: Split, cap: usize) -> Result<Geometry, TwoDError> {
        let p = s.pair.ok_or(TwoDError::NotA2DSplit)? as usize;
        let s0 = s.at_pair(0);
        let s1 = s.at_pair(1);
        let x0 = s0.expert_parts(c);
        let x1 = s1.expert_parts(c);
        let heads = s.head_span(c).1;
        let o_lora = c.o_lora as usize;
        let uw = [
            s0.wo_a_groups(c).1 * o_lora,
            s1.wo_a_groups(c).1 * o_lora,
        ];
        let ow = [len(s0.wo_b_cols(c)), len(s1.wo_b_cols(c))];
        let gu = [len(Some(x0.gu)), len(Some(x1.gu))];
        let dw = [len(x0.dcols), len(x1.dcols)];
        let engram = !c.engram_layers.is_empty();
        let ew = if engram {
            [len(s0.engram_cols(c)), len(s1.engram_cols(c))]
        } else {
            [0, 0]
        };
        let hw = [len(Some(s0.head_cols(c))), len(Some(s1.head_cols(c)))];
        if ow[0] != dw[0] || ow[1] != dw[1] {
            return Err(TwoDError::UnequalPartialSplits);
        }
        let ir = x0.rest.map(|r| r[1] - r[0]).unwrap_or(0);
        if ir != 0 && gu[0] != gu[1] {
            return Err(TwoDError::UnequalParityParts);
        }
        let slots = c.topk as usize + 1;
        let biggest = (cap * ow[0].max(ow[1]) * 4)
            .max(cap * ew[0].max(ew[1]) * 4)
            .max(cap * uw[0].max(uw[1]) * 2)
            .max(cap * slots * gu[0].max(gu[1]) * 2)
            .max(hw[0].max(hw[1]) * 4);
        let round_rows = ROUND_ROWS;
        Ok(Geometry {
            r: s.rank as usize,
            p,
            heads,
            uw,
            ow,
            gu,
            dw,
            ew,
            hw,
            ir,
            part_bytes: biggest,
            parts: 4 * biggest,
            pad: biggest,
            u_full: cap * (uw[0] + uw[1]) * 2,
            xd_full: cap.max(round_rows) * slots * (gu[0] + gu[1] + ir) * 2,
            own: round_rows * uw[p] * 2,
        })
    }
}

/// wo_a's epilogue rotation output, as exl3_linear.zig's RotOut.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RotOut {
    pub suh: u64,
    pub xh: u64,
    pub ldr: i64,
    pub off: u32,
}

/// wo_a's epilogue rotation for its group at u's column `col` (wo_2d's fold): wo_b's rotated
/// input rows of this node's half, into `own` fp16 with wo_b's suh at that half.
pub fn wo_rot(geom: &Geometry, suh: u64, own: u64, col: usize) -> RotOut {
    let at = if geom.p == 0 { 0 } else { geom.uw[0] };
    RotOut {
        suh: suh + at as u64 * 2,
        xh: own,
        ldr: geom.uw[geom.p] as i64,
        off: col as u32,
    }
}

/// This node's vocabulary quarter: its first column and width (rank 0's half first, each half
/// pair 0's part first).
pub fn quarter(geom: &Geometry) -> [usize; 2] {
    let half = geom.hw[0] + geom.hw[1];
    [
        geom.r * half + if geom.p == 0 { 0 } else { geom.hw[0] },
        geom.hw[geom.p],
    ]
}

/// Where node `q`'s word lands: (TP2 rank, pair).
pub fn owner(q: u32) -> [u32; 2] {
    [q % 2, q / 2]
}

/// A byte count in float4s (16-byte units).
pub fn float4s(bytes: usize) -> Result<u32, TwoDError> {
    if bytes % 16 != 0 {
        return Err(TwoDError::NotFloat4);
    }
    u32::try_from(bytes / 16).map_err(|_| TwoDError::NotFloat4)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> Config {
        Config::default()
    }

    #[test]
    fn split_over_worlds_1_2_4_and_unsupported() {
        assert_eq!(split(1, 2).unwrap(), Split::new(1, 2));
        assert_eq!(
            split(2, 4).unwrap(),
            Split {
                pair: Some(1),
                ..Split::new(0, 2)
            }
        );
        assert_eq!(
            split(3, 4).unwrap(),
            Split {
                pair: Some(1),
                ..Split::new(1, 2)
            }
        );
        assert_eq!(split(0, 1).unwrap(), Split::new(0, 1));
        assert_eq!(split(0, 3), Err(TwoDError::UnsupportedWorld));
    }

    #[test]
    fn settings_differ_clauses() {
        let served = Settings {
            world: 2,
            streams: 8,
            round_rows: 16,
            rails: 2,
            drafts: 1,
            replay_floor: 1,
            pool: 524288,
            ..Settings::default()
        };
        assert_eq!(served.magic, 0x31345344);
        assert_eq!(served.differ(&served, 1), "");
        let mut more = served;
        more.streams = 16;
        more.pool = 1 << 20;
        assert_eq!(more.differ(&served, 1), "");
        let mut four = served;
        four.streams = 4;
        assert_eq!(
            four.differ(&served, 1),
            "rank 1 holds 4 streams and rank 0 serves 8: start rank 1 with --streams 8 (or TF_DS_STREAMS=8)"
        );
        let mut other = served;
        other.round_rows = 48;
        other.replay_floor = 0;
        other.pool = 262144;
        other.rails = 0;
        other.drafts = 0;
        let words = other.differ(&served, 3);
        for s in [
            "--pool 524288",
            "--round-rows 16",
            "--rdma",
            "--drafts 1",
            "TF_DS_REPLAY_FLOOR=0 and rank 0 1",
        ] {
            assert!(words.contains(s), "missing {s}: {words}");
        }
        assert_eq!(words.matches("; ").count(), 4);
        assert_eq!(std::mem::size_of::<Settings>(), 48);

        let served4 = Settings {
            world: 4,
            streams: 16,
            round_rows: 48,
            rails: 2,
            drafts: 1,
            replay_floor: 0,
            pool: 1 << 21,
            ..Settings::default()
        };
        let mut lead = served4;
        lead.idx_split = 32768;
        assert_eq!(lead.differ(&lead, 2), "");
        assert_eq!(
            served4.differ(&lead, 2),
            "rank 2 splits the keyed indexer rows from 0 columns and rank 0 from 32768 (TF_DS_IDX_SPLIT, 0: unset): set the same on every rank"
        );

        let mut off = served4;
        off.neighbor_rdma = 0;
        let mut on = off;
        on.neighbor_rdma = 1;
        assert_eq!(
            off.differ(&on, 1),
            "rank 1 has TF_DS_NEIGHBOR_RDMA=0 and rank 0 1: set the same on every rank"
        );
        assert_eq!(
            on.differ(&off, 1),
            "rank 1 has TF_DS_NEIGHBOR_RDMA=1 and rank 0 0: set the same on every rank"
        );
    }

    #[test]
    fn geometry_widths_for_tp2_and_node_3_pair_1() {
        let c = cfg();
        // TP2 rank 1: the plain slices; there is no 2D node geometry.
        let tp2 = split(1, 2).unwrap();
        assert_eq!(tp2.head_span(&c), (32, 32));
        assert_eq!(tp2.wo_a_groups(&c), (4, 4));
        assert_eq!(tp2.wo_b_cols(&c), None);
        assert_eq!(tp2.expert_parts(&c).gu, [1152, 2304]);
        assert_eq!(tp2.engram_cols(&c), None);
        assert_eq!(tp2.head_cols(&c), [64640, 129280]);
        assert_eq!(
            Geometry::new(&c, tp2, 64),
            Err(TwoDError::NotA2DSplit)
        );

        // node 3 = rank 1 of pair 1: the second part of each, pair 0 the larger one of an odd block count.
        let n3 = split(3, 4).unwrap();
        let g = Geometry::new(&c, n3, 64).unwrap();
        assert_eq!(g.r, 1);
        assert_eq!(g.p, 1);
        assert_eq!(g.heads, 16);
        assert_eq!(g.uw, [2048, 2048]);
        assert_eq!(g.ow, [2560, 2560]);
        assert_eq!(g.gu, [640, 512]);
        assert_eq!(g.dw, [2560, 2560]);
        assert_eq!(g.ew, [12800, 12800]);
        assert_eq!(g.hw, [32384, 32256]);
        assert_eq!(g.ir, 0);
        assert_eq!(g.part_bytes, 64 * 12800 * 4);
        assert_eq!(g.parts, 4 * g.part_bytes);
        assert_eq!(g.pad, g.part_bytes);
        assert_eq!(g.u_full, 64 * (2048 + 2048) * 2);
        assert_eq!(g.xd_full, 64 * 7 * (640 + 512) * 2);
        assert_eq!(g.own, 64 * 2048 * 2);

        // parity: equal gate / up widths and the rest block added to the intermediate.
        let mut n3p = n3;
        n3p.parity = true;
        let p = Geometry::new(&c, n3p, 64).unwrap();
        assert_eq!(p.gu, [512, 512]);
        assert_eq!(p.ir, 128);
        assert_eq!(p.xd_full, 64 * 7 * (512 + 512 + 128) * 2);
    }

    #[test]
    fn wo_rot_uses_each_pairs_half_of_the_rank_suh() {
        let c = cfg();
        let mut g = Geometry::new(&c, split(3, 4).unwrap(), 64).unwrap();
        g.own = 0x7000;
        g.p = 0;
        assert_eq!(
            wo_rot(&g, 0x10000, g.own as u64, 1024),
            RotOut {
                suh: 0x10000,
                xh: 0x7000,
                ldr: 2048,
                off: 1024,
            }
        );
        g.p = 1;
        assert_eq!(
            wo_rot(&g, 0x10000, g.own as u64, 0),
            RotOut {
                suh: 0x10000 + 2048 * 2,
                xh: 0x7000,
                ldr: 2048,
                off: 0,
            }
        );
    }

    #[test]
    fn a_2d_nodes_markov_quarter_and_ring_ranks() {
        let c = cfg();
        let mut g = Geometry::new(&c, split(3, 4).unwrap(), 64).unwrap();
        // DeepSeek-V4.1's vocabulary: 1,010 blocks of 128, a TP2 half 505 (pair 0: 253, pair 1: 252).
        g.hw = [253 * 128, 252 * 128];
        let firsts = [0, 505, 253, 758]; // node g = 2 p + r: (r0 p0) (r1 p0) (r0 p1) (r1 p1)
        for (g_node, first) in firsts.into_iter().enumerate() {
            g.r = g_node % 2;
            g.p = g_node / 2;
            let q = quarter(&g);
            assert_eq!(q[0], first * 128);
            assert_eq!(q[1], g.hw[g.p]);
        }
        assert_eq!(owner(3), [1, 1]);
        assert_eq!(owner(2), [0, 1]);
        assert_eq!(float4s(10), Err(TwoDError::NotFloat4));
        assert_eq!(float4s(2560 * 4), Ok(640));
    }
}
