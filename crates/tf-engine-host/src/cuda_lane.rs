//! Pure launch-plan construction for the lane matmul and the NVFP4/FP8 prompt GEMM.
//! Mirrors the pure parts of `cuda/qmmf.zig` and `cuda/nvfp4.zig`.

use crate::cuda_abi::Dim3;
use crate::cuda_launch::{Args, Config, LaunchPlan};
use crate::nvfp4::{self, PromptMode};
use crate::qmmf::{self, Mode, Out, Weight};

/// The lane's loaded-kernel capabilities needed to choose a launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lane {
    pub clusters: bool,
}

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaneError {
    #[error("FormatMismatch")]
    FormatMismatch,
    #[error("EpilogueNotBuilt")]
    EpilogueNotBuilt,
    #[error("Invalid")]
    Invalid,
}

/// The launches one lane matmul call performs and the slice-partial bytes it needs.
pub struct LanePlan {
    pub launches: Vec<LaunchPlan>,
    pub part_bytes: usize,
}

fn plain_config(grid_x: u32, block_x: u32, shared: u32) -> Config {
    Config {
        grid: Dim3 {
            x: grid_x,
            y: 1,
            z: 1,
        },
        block: Dim3 {
            x: block_x,
            y: 1,
            z: 1,
        },
        shared,
        ..Config::default()
    }
}

/// Decode rows: out (m, n) bf16 or fp32 (FP4 only), fp32 sums; `part` holds `part_bytes`.
pub fn lane_plan(
    lane: &Lane,
    x: u64,
    ldx: usize,
    m: usize,
    w: &Weight,
    y: u64,
    out: Out,
    part: u64,
) -> Result<LanePlan, LaneError> {
    if out == Out::F32 && w.mode != Mode::Fp4 {
        return Err(LaneError::EpilogueNotBuilt);
    }
    let p = qmmf::plan(m, w.n as usize, w.k as usize, lane.clusters);
    let wide = out == Out::F32;
    let function = qmmf::symbol(w.mode, p.bm, p.cluster, p.fused, wide);
    let rows_t = (m + p.bm as usize - 1) / p.bm as usize;
    let band = qmmf::tile_band(m, w.k as usize, p.bm);
    let mut args = Args::new();
    args.add(x);
    args.add(w.codes);
    args.add(w.scales);
    args.add(w.scale);
    args.add(y);
    args.add(if p.reduce { part } else { 0u64 });
    args.add(m as i32);
    args.add(w.n as i32);
    args.add(w.k as i32);
    args.add(p.sk as i32);
    args.add(w.npad as i32);
    args.add(if m == 1 { w.k as i32 } else { ldx as i32 });
    args.add(band as i32);
    let config = Config {
        grid: Dim3 {
            x: (rows_t * ((w.n as usize + 63) / 64)) as u32,
            y: 1,
            z: if p.fused { 1 } else { p.sk },
        },
        block: Dim3 {
            x: 128,
            y: 1,
            z: 1,
        },
        shared: qmmf::shared_bytes(w.mode, p.bm),
        cluster: if p.cluster {
            Some(Dim3 {
                x: 1,
                y: 1,
                z: p.sk,
            })
        } else {
            None
        },
        ..Config::default()
    };
    let mut launches = vec![LaunchPlan::new(function, config, args)];
    if p.reduce {
        let total = m * w.n as usize;
        let mut r = Args::new();
        r.add(part);
        r.add(y);
        r.add(total as i64);
        r.add(p.sk as i32);
        r.add(w.scale);
        launches.push(LaunchPlan::new(
            qmmf::REDUCE_SYMBOLS[out.index()],
            plain_config(((total + 255) / 256) as u32, 256, 0),
            r,
        ));
    }
    Ok(LanePlan {
        launches,
        part_bytes: qmmf::part_bytes(lane.clusters, m, *w),
    })
}

/// Prompt rows: out (m, n) bf16 or fp32 (FP4 only) by the prompt GEMM.
pub fn prompt_plan(
    x: u64,
    ldx: usize,
    m: usize,
    w: &Weight,
    y: u64,
    out: Out,
) -> Result<LaunchPlan, LaneError> {
    let mode = match w.mode {
        Mode::Fp4 => PromptMode::Fp4,
        Mode::Fp8 => PromptMode::Fp8,
        _ => return Err(LaneError::FormatMismatch),
    };
    let symbol_index = match (mode, out) {
        (PromptMode::Fp4, Out::Bf16) => 0,
        (PromptMode::Fp8, Out::Bf16) => 1,
        (PromptMode::Fp4, Out::F32) => 2,
        (PromptMode::Fp8, Out::F32) => return Err(LaneError::EpilogueNotBuilt),
    };
    let rows_t = (m + nvfp4::PROMPT_BM - 1) / nvfp4::PROMPT_BM;
    let band = (12usize << 20) / (nvfp4::PROMPT_BM * w.k as usize * 2);
    let band = 1.max(rows_t.min(band));
    let mut args = Args::new();
    args.add(x);
    args.add(w.codes);
    args.add(w.scales);
    args.add(w.scale);
    args.add(y);
    args.add(m as i32);
    args.add(w.n as i32);
    args.add(w.k as i32);
    args.add(w.npad as i32);
    args.add(if m == 1 { w.k as i32 } else { ldx as i32 });
    args.add(band as i32);
    let grid = rows_t * ((w.n as usize + nvfp4::PROMPT_BN - 1) / nvfp4::PROMPT_BN);
    Ok(LaunchPlan::new(
        nvfp4::prompt_symbols()[symbol_index],
        plain_config(
            grid as u32,
            128,
            nvfp4::prompt_shared_bytes(mode),
        ),
        args,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arg<T: Copy>(a: &mut Args, i: usize) -> T {
        let ptrs = a.pointers().unwrap();
        unsafe { *(*ptrs.add(i) as *const T) }
    }

    fn fp4_weight() -> Weight {
        Weight::new(Mode::Fp4, 0x111, 0x222, 0.5, 2560, 6144, 2560)
    }

    #[test]
    fn lane_plan_builds_fp4_f32_main_and_reduce_launches() {
        let lane = Lane { clusters: false };
        let w = fp4_weight();
        let mut plan = lane_plan(&lane, 0x10, 0, 3, &w, 0x20, Out::F32, 0x30).unwrap();
        assert_eq!(plan.launches.len(), 2);
        assert_eq!(plan.part_bytes, 8 * 3 * 2560 * 4);

        let main = &mut plan.launches[0];
        assert_eq!(
            main.function,
            "_ZN7tf_qmmf11qmmf_kernelILi0ELi16ELi64ELi1ELi4ELi4ELb1ELb0ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii"
        );
        assert_eq!(main.config.grid, Dim3 { x: 40, y: 1, z: 8 });
        assert_eq!(main.config.block, Dim3 { x: 128, y: 1, z: 1 });
        assert_eq!(main.config.shared, qmmf::shared_bytes(Mode::Fp4, 16));
        assert_eq!(main.config.cluster, None);
        assert!(!main.config.pdl);
        assert_eq!(main.args.len(), 13);
        assert_eq!(main.args.integer(0), Some(0x10));
        assert_eq!(main.args.integer(1), Some(0x111));
        assert_eq!(main.args.integer(2), Some(0x222));
        assert_eq!(arg::<f32>(&mut main.args, 3), 0.5);
        assert_eq!(main.args.integer(4), Some(0x20));
        assert_eq!(main.args.integer(5), Some(0x30));
        assert_eq!(main.args.integer(6), Some(3));
        assert_eq!(main.args.integer(7), Some(2560));
        assert_eq!(main.args.integer(8), Some(6144));
        assert_eq!(main.args.integer(9), Some(8));
        assert_eq!(main.args.integer(10), Some(2560));
        assert_eq!(main.args.integer(11), Some(0));
        assert_eq!(main.args.integer(12), Some(1));

        let reduce = &mut plan.launches[1];
        assert_eq!(reduce.function, qmmf::REDUCE_SYMBOLS[Out::F32.index()]);
        assert_eq!(reduce.config.grid, Dim3 { x: 30, y: 1, z: 1 });
        assert_eq!(reduce.config.block, Dim3 { x: 256, y: 1, z: 1 });
        assert_eq!(reduce.config.shared, 0);
        assert_eq!(reduce.args.len(), 5);
        assert_eq!(reduce.args.integer(0), Some(0x30));
        assert_eq!(reduce.args.integer(1), Some(0x20));
        assert_eq!(reduce.args.integer(2), Some(3 * 2560));
        assert_eq!(reduce.args.integer(3), Some(8));
        assert_eq!(arg::<f32>(&mut reduce.args, 4), 0.5);
    }

    #[test]
    fn lane_plan_clusters_and_uses_k_as_row_stride_for_one_row() {
        let lane = Lane { clusters: true };
        let w = fp4_weight();
        let mut plan = lane_plan(&lane, 0x10, 0, 3, &w, 0x20, Out::Bf16, 0).unwrap();
        assert_eq!(plan.launches.len(), 1);
        assert_eq!(plan.part_bytes, 0);
        let main = &mut plan.launches[0];
        assert_eq!(
            main.function,
            qmmf::symbol(Mode::Fp4, 16, true, false, false)
        );
        assert_eq!(main.config.grid, Dim3 { x: 40, y: 1, z: 8 });
        assert_eq!(main.config.cluster, Some(Dim3 { x: 1, y: 1, z: 8 }));
        assert_eq!(main.args.integer(5), Some(0));

        let mut one = lane_plan(&lane, 0x10, 7, 1, &w, 0x20, Out::Bf16, 0).unwrap();
        let main = &mut one.launches[0];
        assert_eq!(main.args.integer(6), Some(1));
        assert_eq!(main.args.integer(11), Some(6144));
    }

    #[test]
    fn prompt_plan_picks_symbols_shared_bytes_and_band() {
        let w = Weight::new(Mode::Fp4, 0x11, 0x22, 0.25, 10304, 2688, 10368);
        let mut plan = prompt_plan(0x10, 0, 300, &w, 0x20, Out::Bf16).unwrap();
        assert_eq!(plan.function, nvfp4::prompt_symbols()[0]);
        assert_eq!(plan.config.grid, Dim3 { x: 243, y: 1, z: 1 });
        assert_eq!(plan.config.block, Dim3 { x: 128, y: 1, z: 1 });
        assert_eq!(plan.config.shared, nvfp4::prompt_shared_bytes(PromptMode::Fp4));
        assert_eq!(plan.config.shared, 41984);
        assert_eq!(plan.args.len(), 11);
        assert_eq!(plan.args.integer(0), Some(0x10));
        assert_eq!(plan.args.integer(1), Some(0x11));
        assert_eq!(plan.args.integer(2), Some(0x22));
        assert_eq!(arg::<f32>(&mut plan.args, 3), 0.25);
        assert_eq!(plan.args.integer(4), Some(0x20));
        assert_eq!(plan.args.integer(5), Some(300));
        assert_eq!(plan.args.integer(6), Some(10304));
        assert_eq!(plan.args.integer(7), Some(2688));
        assert_eq!(plan.args.integer(8), Some(10368));
        assert_eq!(plan.args.integer(9), Some(0));
        assert_eq!(plan.args.integer(10), Some(3));

        let fp32 = prompt_plan(0x10, 0, 300, &w, 0x20, Out::F32).unwrap();
        assert_eq!(fp32.function, nvfp4::prompt_symbols()[2]);
        assert_eq!(fp32.config.shared, 41984);

        let w8 = Weight::new(Mode::Fp8, 0x11, 0x22, 0.25, 10304, 2688, 10368);
        let fp8 = prompt_plan(0x10, 0, 300, &w8, 0x20, Out::Bf16).unwrap();
        assert_eq!(fp8.function, nvfp4::prompt_symbols()[1]);
        assert_eq!(fp8.config.shared, nvfp4::prompt_shared_bytes(PromptMode::Fp8));
        assert_eq!(fp8.config.shared, 49152);

        let one = prompt_plan(0x10, 7, 1, &w, 0x20, Out::Bf16).unwrap();
        assert_eq!(one.args.integer(9), Some(2688));
    }

    #[test]
    fn format_and_epilogue_errors_precede_launch_plans() {
        let fp8g = Weight::new(Mode::Fp8g, 0, 0, 1.0, 2560, 6144, 2560);
        assert_eq!(
            prompt_plan(0, 0, 3, &fp8g, 0, Out::Bf16).err(),
            Some(LaneError::FormatMismatch)
        );
        let bf16 = Weight::new(Mode::Bf16, 0, 0, 1.0, 2560, 6144, 2560);
        assert_eq!(
            prompt_plan(0, 0, 3, &bf16, 0, Out::Bf16).err(),
            Some(LaneError::FormatMismatch)
        );
        let fp8 = Weight::new(Mode::Fp8, 0, 0, 1.0, 2560, 6144, 2560);
        assert_eq!(
            prompt_plan(0, 0, 3, &fp8, 0, Out::F32).err(),
            Some(LaneError::EpilogueNotBuilt)
        );
        let lane = Lane { clusters: true };
        assert_eq!(
            lane_plan(&lane, 0, 0, 3, &fp8g, 0, Out::F32, 0).err(),
            Some(LaneError::EpilogueNotBuilt)
        );
        assert!(lane_plan(&lane, 0, 0, 3, &fp8g, 0, Out::Bf16, 0).is_ok());
    }
}
