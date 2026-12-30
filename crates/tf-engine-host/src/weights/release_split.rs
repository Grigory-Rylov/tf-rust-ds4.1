//! The release projections' fixed K split: a pure function of a projection's K and its rank's N, never of rows.
//! Mirrors `release_split.zig`.

/// Columns a decode CTA of the projection kernels covers (two warps of 32).
pub const CTA_COLS: usize = 64;
/// GB10's SMs: a split stops once the CTAs of one launch fill them.
pub const SMS: usize = 48;
/// The most slices, and the least K a slice keeps.
pub const MOST: usize = 8;
pub const LEAST_K: usize = 512;

/// Slices of K for a projection of K inputs and N outputs: 1, 2, 4 or 8, each a whole number of 32-wide groups.
pub fn split(k: usize, n: usize) -> u32 {
    let ctas = (n + CTA_COLS - 1) / CTA_COLS;
    let mut s: usize = 1;
    while s < MOST
        && ctas * s < SMS
        && (k / 32) % (2 * s) == 0
        && k / (2 * s) >= LEAST_K
    {
        s *= 2;
    }
    s as u32
}

/// The world-4 projections the release serves, with the split each takes.
pub struct Served {
    pub name: &'static str,
    pub k: usize,
    pub n: usize,
    pub s: u32,
}

pub const SERVED: [Served; 14] = [
    Served { name: "wq_a", k: 5120, n: 1280, s: 4 },
    Served { name: "wkv", k: 5120, n: 512, s: 8 },
    Served { name: "wq_b", k: 1280, n: 8192, s: 1 },
    Served { name: "ix_wq_b", k: 1280, n: 4096, s: 1 },
    Served { name: "wo_a group", k: 4096, n: 1024, s: 4 },
    Served { name: "wo_b", k: 2048, n: 5120, s: 1 },
    Served { name: "shared w1/w3", k: 5120, n: 576, s: 8 },
    Served { name: "shared w2", k: 576, n: 5120, s: 1 },
    Served { name: "engram wkv", k: 6144, n: 25600, s: 1 },
    Served { name: "dspark main_proj", k: 15360, n: 5120, s: 1 },
    Served { name: "head ranks 0-1", k: 5120, n: 32384, s: 1 },
    Served { name: "head ranks 2-3", k: 5120, n: 32256, s: 1 },
    Served { name: "compressor ratio 2", k: 5120, n: 512, s: 8 },
    Served { name: "ix_wk", k: 512, n: 128, s: 1 },
];
