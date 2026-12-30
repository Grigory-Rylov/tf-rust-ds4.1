//! EXLR8 lane projections and row-stored dense matrices: job layouts and launch plans.
//! Mirrors `cuda/exlr8.zig` and the pure parts of `core/exlr8_job.zig`.

use crate::cuda_abi::Dim3;
use crate::cuda_launch::{Args, Config};

pub const MAX_ROWS: usize = 16;
/// "No table entry" in a job: no input scales, output scales, signs or block scale.
pub const NONE: u32 = 0xFFFF_FFFF;
pub const CAPACITIES: [usize; 5] = [1, 2, 4, 8, 16];
/// (row capacity, sets) of the split kernels.
pub const SPLITS: [(usize, usize); 5] = [(1, 2), (1, 4), (2, 2), (2, 4), (4, 2)];
pub const DENSE_INT4_IN: u32 = 12;

pub const ROTATE_FN: &str = "tf_exlr8_rotate";
pub const COMBINE_FN: &str = "tf_exlr8_combine";
pub const CODEBOOK_FN: &str = "tf_exlr8_weights";
pub const TILE_CODES_FN: &str = "tf_exlr8_tile_codes";
pub const DENSE_DECODE_FN: &str = "tf_exlr8_dense_decode";

/// The capacity kernel for `rows` (1-16) by its index in `CAPACITIES`.
pub fn capacity(rows: usize) -> usize {
    CAPACITIES
        .iter()
        .position(|&c| rows <= c)
        .expect("rows out of range")
}

/// Sets for `count` jobs of `blocks` blocks at `rows` rows.
pub fn sets(count: usize, blocks: usize, rows: usize) -> usize {
    if count == 0 || blocks < 32 || rows > 4 {
        return 1;
    }
    if count <= 24 && rows <= 2 {
        return 4;
    }
    if count <= 160 {
        2
    } else {
        1
    }
}

/// The split kernel for `rows` (1-16) over `s` sets by its index in `SPLITS`; `None` runs the one-set kernel.
pub fn split(rows: usize, s: usize) -> Option<usize> {
    if s < 2 {
        return None;
    }
    let cap = CAPACITIES[capacity(rows)];
    SPLITS
        .iter()
        .position(|&(c, k)| c == cap && k == s)
}

pub fn project_fn(cap: usize) -> String {
    format!("tf_exlr8_project_{cap}")
}

pub fn split_fn(rows: usize, sets: usize) -> String {
    format!("tf_exlr8_split_{rows}_{sets}")
}

pub fn dense_fn(cap: usize) -> String {
    format!("tf_exlr8_dense_{cap}")
}

/// 128 output columns over `blocks` input blocks of 128; block b's 64 tiles start at byte bases[base + b].
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Job {
    pub k: u32,
    pub blocks: u32,
    pub base: u32,
    pub in_scale: u32,
    pub out_scale: u32,
    pub out_sign: u32,
    pub out_block: u32,
    pub x_col: u32,
    pub y_col: u32,
    pub raw: u32,
    pub members: u32,
    pub count: u32,
}

impl Default for Job {
    fn default() -> Self {
        Self {
            k: 0,
            blocks: 0,
            base: 0,
            in_scale: NONE,
            out_scale: NONE,
            out_sign: NONE,
            out_block: NONE,
            x_col: 0,
            y_col: 0,
            raw: 0,
            members: 0,
            count: 0,
        }
    }
}

impl Job {
    pub fn new(k: u32, blocks: u32, base: u32) -> Self {
        Self {
            k,
            blocks,
            base,
            ..Self::default()
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rows {
    pub rows: u32,
    pub x_stride: u32,
    pub y_stride: u32,
    pub y_f32: u32,
}

/// r = (x * signs * scale) H0 per 128-block; slots sit slot_cols apart; with `scales` each reads its own scale offset.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rotate {
    pub rows: u32,
    pub x_stride: u32,
    pub x_col: u32,
    pub x_f32: u32,
    pub r_stride: u32,
    pub r_col: u32,
    pub sign: u32,
    pub scale: u32,
    pub slot_cols: u32,
    pub scales: u32,
    pub row_slots: u32,
    pub pad1: u32,
}

impl Default for Rotate {
    fn default() -> Self {
        Self {
            rows: 0,
            x_stride: 0,
            x_col: 0,
            x_f32: 0,
            r_stride: 0,
            r_col: 0,
            sign: NONE,
            scale: NONE,
            slot_cols: 0,
            scales: 0,
            row_slots: 0,
            pad1: 0,
        }
    }
}

/// y = signs 2^-7 ((sum_e w_e sv_e z_e) H0) per row and 128-block; z rows hold the slots z_slot floats apart.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Combine {
    pub rows: u32,
    pub slots: u32,
    pub z_stride: u32,
    pub y_stride: u32,
    pub y_f32: u32,
    pub sign: u32,
    pub z_slot: u32,
    pub per_row: u32,
}

impl Default for Combine {
    fn default() -> Self {
        Self {
            rows: 0,
            slots: 0,
            z_stride: 0,
            y_stride: 0,
            y_f32: 0,
            sign: NONE,
            z_slot: 0,
            per_row: 0,
        }
    }
}

/// Rows [out0, out0 + outs) of a matrix over inputs [in0, in0 + ins); w, s: byte offsets of its data and scales.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DenseJob {
    pub format: u32,
    pub out0: u32,
    pub outs: u32,
    pub in0: u32,
    pub ins: u32,
    pub out_total: u32,
    pub in_total: u32,
    pub x_col: u32,
    pub y_col: u32,
    pub pad0: u32,
    pub pad1: u32,
    pub pad2: u32,
    pub w: u64,
    pub s: u64,
}

/// A dense dispatch's threadgroups: (job, 32-row block) pairs, every job's blocks in order.
pub fn dense_groups(jobs: &[DenseJob]) -> Vec<[u32; 2]> {
    let mut out = Vec::new();
    for (i, j) in jobs.iter().enumerate() {
        for b in 0..((j.outs + 31) / 32) {
            out.push([i as u32, b]);
        }
    }
    out
}

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exlr8Error {
    #[error("InvalidRows")]
    InvalidRows,
    #[error("InvalidJobs")]
    InvalidJobs,
}

pub struct Launch {
    pub function: String,
    pub config: Config,
    pub args: Args,
}

fn launch(function: String, grid: Dim3, block_x: u32, args: Args) -> Launch {
    Launch {
        function,
        config: Config {
            grid,
            block: Dim3 {
                x: block_x,
                y: 1,
                z: 1,
            },
            ..Config::default()
        },
        args,
    }
}

/// One warp per (row, 128-block, slot); `slot_scales` when a.scales is set, else 0.
#[allow(clippy::too_many_arguments)]
pub fn rotate(
    x: u64,
    signs: u64,
    halves: u64,
    r: u64,
    slot_scales: u64,
    a: Rotate,
    blocks: usize,
    slots: usize,
) -> Result<Launch, Exlr8Error> {
    if a.rows == 0 || blocks == 0 || slots == 0 || ((a.scales != 0) != (slot_scales != 0)) {
        return Err(Exlr8Error::InvalidRows);
    }
    let mut args = Args::new();
    for p in [x, signs, halves] {
        args.add(p);
    }
    args.add(a);
    for p in [r, slot_scales] {
        args.add(p);
    }
    Ok(launch(
        ROTATE_FN.to_string(),
        Dim3 {
            x: blocks as u32,
            y: a.rows,
            z: slots as u32,
        },
        32,
        args,
    ))
}

/// One block of 256 sets threads a job over 1-16 rows (`rows` holds the count); one set where no split kernel fits.
#[allow(clippy::too_many_arguments)]
pub fn project(
    x: u64,
    weights: u64,
    bases: u64,
    halves: u64,
    signs: u64,
    jobs: u64,
    rows: Rows,
    y: u64,
    members: u64,
    count: usize,
    sets: usize,
) -> Result<Launch, Exlr8Error> {
    if rows.rows == 0 || rows.rows as usize > MAX_ROWS || count == 0 {
        return Err(Exlr8Error::InvalidRows);
    }
    let mut args = Args::new();
    for p in [x, weights, bases, halves, signs, jobs] {
        args.add(p);
    }
    args.add(rows);
    for p in [y, members] {
        args.add(p);
    }
    let cap = CAPACITIES[capacity(rows.rows as usize)];
    if let Some(i) = split(rows.rows as usize, sets) {
        let (r, s) = SPLITS[i];
        return Ok(launch(
            split_fn(r as usize, s),
            Dim3 {
                x: count as u32,
                y: 1,
                z: 1,
            },
            (256 * sets) as u32,
            args,
        ));
    }
    Ok(launch(
        project_fn(cap),
        Dim3 {
            x: count as u32,
            y: 1,
            z: 1,
        },
        256,
        args,
    ))
}

/// One warp per (row, 128-block) over `blocks` output blocks; sv holds each slot's block-scale offset.
#[allow(clippy::too_many_arguments)]
pub fn combine(
    z: u64,
    weights: u64,
    sv: u64,
    halves: u64,
    signs: u64,
    a: Combine,
    blocks: usize,
    y: u64,
) -> Result<Launch, Exlr8Error> {
    if a.rows == 0 || a.slots == 0 || blocks == 0 {
        return Err(Exlr8Error::InvalidRows);
    }
    let mut args = Args::new();
    for p in [z, weights, sv, halves, signs] {
        args.add(p);
    }
    args.add(a);
    args.add(y);
    Ok(launch(
        COMBINE_FN.to_string(),
        Dim3 {
            x: blocks as u32,
            y: a.rows,
            z: 1,
        },
        32,
        args,
    ))
}

/// Each run's 64 tiles as E4M3 codes (a 128 x 128 row-major block a run) into `out`.
pub fn tile_codes(
    weights: u64,
    bases: u64,
    width: u32,
    runs: usize,
    out: u64,
) -> Result<Launch, Exlr8Error> {
    if runs == 0 || !(2..=4).contains(&width) {
        return Err(Exlr8Error::InvalidJobs);
    }
    let mut args = Args::new();
    args.add(weights);
    args.add(bases);
    args.add(width);
    args.add(out);
    Ok(launch(
        TILE_CODES_FN.to_string(),
        Dim3 {
            x: 64,
            y: runs as u32,
            z: 1,
        },
        32,
        args,
    ))
}

/// Every codebook state's weight (65536 fp32) into `out`.
pub fn codebook(out: u64) -> Launch {
    let mut args = Args::new();
    args.add(out);
    launch(
        CODEBOOK_FN.to_string(),
        Dim3 { x: 256, y: 1, z: 1 },
        256,
        args,
    )
}

/// Blocks of 256 threads, one a (job, 32-row block) group, over 1-16 rows of fp32 input.
pub fn dense_project(
    x: u64,
    weights: u64,
    jobs: u64,
    groups: u64,
    count: usize,
    rows: Rows,
    y: u64,
) -> Result<Launch, Exlr8Error> {
    if rows.rows == 0 || rows.rows as usize > MAX_ROWS || count == 0 {
        return Err(Exlr8Error::InvalidRows);
    }
    let mut args = Args::new();
    for p in [x, weights, jobs, groups] {
        args.add(p);
    }
    args.add(rows);
    args.add(y);
    let cap = CAPACITIES[capacity(rows.rows as usize)];
    Ok(launch(
        dense_fn(cap),
        Dim3 {
            x: count as u32,
            y: 1,
            z: 1,
        },
        256,
        args,
    ))
}

/// The first job's weights as fp32 rows (outs x ins) into `out`, as the kernels decode them.
pub fn dense_decode(
    weights: u64,
    jobs: u64,
    outs: u32,
    ins: u32,
    out: u64,
) -> Result<Launch, Exlr8Error> {
    if ins == 0 || ins % 128 != 0 || outs == 0 {
        return Err(Exlr8Error::InvalidJobs);
    }
    let mut args = Args::new();
    args.add(weights);
    args.add(jobs);
    args.add(out);
    Ok(launch(
        DENSE_DECODE_FN.to_string(),
        Dim3 {
            x: ins / 128,
            y: outs,
            z: 1,
        },
        32,
        args,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_and_job_grouping_match_the_reference() {
        assert_eq!(std::mem::size_of::<DenseJob>(), 64);
        assert_eq!(std::mem::size_of::<Job>(), 48);
        assert_eq!(std::mem::size_of::<Rows>(), 16);
        assert_eq!(std::mem::size_of::<Rotate>(), 48);
        assert_eq!(std::mem::size_of::<Combine>(), 32);

        let jobs = [
            DenseJob { format: 3, outs: 64, w: 0, ..DenseJob::default() },
            DenseJob { format: 6, outs: 33, w: 0, ..DenseJob::default() },
        ];
        let g = dense_groups(&jobs);
        assert_eq!(g.len(), 4);
        assert_eq!(g[3], [1, 1]);
    }

    #[test]
    fn capacity_sets_and_split_match_the_reference() {
        assert_eq!(capacity(1), 0);
        assert_eq!(capacity(3), 2);
        assert_eq!(capacity(9), 4);
        assert_eq!(sets(48, 64, 1), 2);
        assert_eq!(sets(24, 64, 2), 4);
        assert_eq!(sets(48, 64, 3), 2);
        assert_eq!(sets(432, 8, 1), 1);
        assert_eq!(sets(144, 48, 1), 2);
        assert_eq!(sets(288, 48, 1), 1);
        assert_eq!(sets(0, 48, 1), 1);
        assert_eq!(split(3, 2), Some(4));
        assert_eq!(split(3, 4), None);
        assert_eq!(split(1, 1), None);
    }

    #[test]
    fn launch_plans_validate_and_pick_the_split_kernel() {
        let r = Rotate { rows: 2, scales: 1, ..Rotate::default() };
        let p = rotate(1, 2, 3, 4, 5, r, 7, 3).unwrap();
        assert_eq!(p.function, ROTATE_FN);
        assert_eq!(p.config.grid, Dim3 { x: 7, y: 2, z: 3 });
        assert_eq!(p.config.block.x, 32);
        assert!(rotate(1, 2, 3, 4, 0, r, 7, 3).is_err());

        let rows = Rows { rows: 3, ..Rows::default() };
        let p = project(1, 2, 3, 4, 5, 6, rows, 7, 8, 10, 2).unwrap();
        assert_eq!(p.function, "tf_exlr8_split_4_2");
        assert_eq!(p.config.block.x, 512);
        let p = project(1, 2, 3, 4, 5, 6, rows, 7, 8, 10, 4).unwrap();
        assert_eq!(p.function, "tf_exlr8_project_4");
        assert_eq!(p.config.block.x, 256);
        assert!(project(0, 0, 0, 0, 0, 0, Rows { rows: 17, ..Rows::default() }, 0, 0, 1, 1).is_err());

        let c = Combine { rows: 2, slots: 4, ..Combine::default() };
        let p = combine(1, 2, 3, 4, 5, c, 8, 9).unwrap();
        assert_eq!(p.config.grid, Dim3 { x: 8, y: 2, z: 1 });
        assert_eq!(p.function, COMBINE_FN);

        let t = tile_codes(1, 2, 4, 3, 4).unwrap();
        assert_eq!(t.config.grid, Dim3 { x: 64, y: 3, z: 1 });
        assert!(tile_codes(0, 0, 1, 1, 0).is_err());
        assert_eq!(codebook(1).config.grid, Dim3 { x: 256, y: 1, z: 1 });

        let p = dense_project(1, 2, 3, 4, 5, Rows { rows: 1, ..Rows::default() }, 6).unwrap();
        assert_eq!(p.function, "tf_exlr8_dense_1");
        let p = dense_decode(1, 2, 4, 256, 3).unwrap();
        assert_eq!(p.config.grid, Dim3 { x: 2, y: 4, z: 1 });
        assert!(dense_decode(0, 0, 4, 100, 0).is_err());
        assert!(dense_decode(0, 0, 4, 0, 0).is_err());
        assert_eq!(Job::default().in_scale, NONE);
        assert_eq!(Job::default().out_block, NONE);
        assert_eq!(Job::new(1, 2, 3).in_scale, NONE);
    }
}
