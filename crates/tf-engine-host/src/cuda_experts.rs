//! Grouped experts behind one call: formats, packing, prompt tiles, grids and launch plans.
//! Mirrors the pure parts of `cuda/experts.zig`.

use crate::cuda_abi::Dim3;
use crate::cuda_grouped::Plan;
use crate::cuda_launch::{Args, Config};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Affine4,
    Fp8g,
    Nvfp4,
}

/// One layer's experts on the device as each format's make() lays them out.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Layer {
    pub format: Format,
    pub up: u64,
    pub down: u64,
    pub up_scale: u64,
    pub down_scale: u64,
    pub width: usize,
    pub dims: usize,
    pub experts: usize,
    pub limit: f32,
    pub relu2: bool,
}

/// A call's epilogue: up with its format's activation, down to fp32 or bf16 sums.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(usize)]
pub enum Epi {
    Up = 0,
    DownF32 = 1,
    DownBf16 = 2,
}

impl Epi {
    pub fn index(self) -> usize {
        self as usize
    }
}

/// The rows in: bf16 `x` rows `stride` apart; `slots` pairs a row for up.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rows {
    pub x: u64,
    pub stride: usize,
    pub slots: usize,
}

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertError {
    #[error("FormatNotLoaded")]
    FormatNotLoaded,
    #[error("EpilogueNotBuilt")]
    EpilogueNotBuilt,
    #[error("OptionNotBuilt")]
    OptionNotBuilt,
}

/// Pairs a prompt item holds, per format.
pub fn prompt_tile(format: Format) -> usize {
    match format {
        Format::Affine4 | Format::Fp8g | Format::Nvfp4 => 64,
    }
}

#[derive(Default)]
pub struct Launch {
    pub function: &'static str,
    pub config: Config,
    pub args: Args,
}

fn grid_config(grid: usize, block: u32, shared: u32) -> Config {
    Config {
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
        shared,
        ..Config::default()
    }
}

pub mod affine4_symbols {
    pub const UP: &str = "_ZN10tf_experts13expert_kernelILi64ELi1ELi1ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_Pvif";
    pub const DOWN: &str = "_ZN10tf_experts13expert_kernelILi64ELi1ELi0ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_Pvif";
    pub const PRE_UP: &str = "_ZN18tf_experts_prefill14prefill_kernelILi64ELi1ELi1ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_Pvif";
    pub const PRE_DOWN: &str = "_ZN18tf_experts_prefill14prefill_kernelILi64ELi1ELi3ELi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4iiPKiS8_S8_Pvif";
    pub const PACK: &str = "_ZN15tf_experts_pack11pack_kernelILi2EEEvPKjPKtS4_Pjiiii";
}

pub const AFFINE4_PROMPT_SMEM: u32 = 38400; // Pre<64, 1, 2, 2, 4>: three stages of 800 uint4

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Affine4View {
    pub ptr: u64,
    pub kg: usize,
    pub n: usize,
}

/// The table a call reads: up takes D inputs to NI outputs, down NI to D; K in groups of 64.
pub fn affine4_view(layer: &Layer, up: bool) -> Affine4View {
    if up {
        Affine4View {
            ptr: layer.up,
            kg: layer.dims / 64,
            n: layer.width,
        }
    } else {
        Affine4View {
            ptr: layer.down,
            kg: layer.width / 64,
            n: layer.dims,
        }
    }
}

/// Bytes of e experts' blocks for n outputs from k inputs ([E][n/32][k/64][288] int32).
pub fn affine4_bytes(count: usize, n: usize, k: usize) -> usize {
    count * (n / 32) * (k / 64) * 288 * 4
}

fn affine4_args(
    x: u64,
    x_stride: usize,
    slots: usize,
    w: u64,
    kg: usize,
    nb: usize,
    p: Plan,
    out: u64,
    n: usize,
) -> Args {
    let mut a = Args::new();
    a.add(x);
    a.add(x_stride as i32);
    a.add(slots as i32);
    a.add(w);
    a.add(kg as i32);
    a.add(nb as i32);
    for v in [p.items, p.counts, p.members, out] {
        a.add(v);
    }
    a.add(n as i32);
    a.add(0.0f32);
    a
}

/// experts.run (decode form): `up` takes token rows (relu^2, bf16 out), else pair rows (fp32 out).
#[allow(clippy::too_many_arguments)]
pub fn affine4_run_plan(
    up: bool,
    x: u64,
    x_stride: usize,
    slots: usize,
    w: u64,
    kg: usize,
    nb: usize,
    p: Plan,
    out: u64,
    n: usize,
    max_units: usize,
    resident: [usize; 2],
) -> Option<Launch> {
    let grid = ((max_units + 3) / 4).min(resident[usize::from(!up)]);
    if grid < 1 {
        return None;
    }
    Some(Launch {
        function: if up {
            affine4_symbols::UP
        } else {
            affine4_symbols::DOWN
        },
        config: grid_config(grid, 128, 0),
        args: affine4_args(x, x_stride, slots, w, kg, nb, p, out, n),
    })
}

/// experts.prefill: 64 pairs x 128 columns a CTA; `up` relu^2, else bf16 sums (epilogue 3).
#[allow(clippy::too_many_arguments)]
pub fn affine4_prompt_plan(
    up: bool,
    x: u64,
    x_stride: usize,
    slots: usize,
    w: u64,
    kg: usize,
    nb: usize,
    p: Plan,
    out: u64,
    n: usize,
    max_items: usize,
) -> Option<Launch> {
    let grid = max_items * ((nb + 3) / 4);
    if grid < 1 {
        return None;
    }
    Some(Launch {
        function: if up {
            affine4_symbols::PRE_UP
        } else {
            affine4_symbols::PRE_DOWN
        },
        config: grid_config(grid, 256, AFFINE4_PROMPT_SMEM),
        args: affine4_args(x, x_stride, slots, w, kg, nb, p, out, n),
    })
}

/// experts.make: e experts' MLX words (n, k/8), scales and biases (n, k/64) on the device into `out`'s blocks.
#[allow(clippy::too_many_arguments)]
pub fn affine4_pack_plan(
    words: u64,
    scales: u64,
    biases: u64,
    out: u64,
    count: usize,
    n: usize,
    k: usize,
) -> Launch {
    let kg = k / 64;
    let nb = n / 32;
    let mut a = Args::new();
    for v in [words, scales, biases, out] {
        a.add(v);
    }
    for v in [n, k / 8, kg, nb] {
        a.add(v as i32);
    }
    Launch {
        function: affine4_symbols::PACK,
        config: Config {
            grid: Dim3 {
                x: kg as u32,
                y: nb as u32,
                z: count as u32,
            },
            block: Dim3 { x: 288, y: 1, z: 1 },
            ..Config::default()
        },
        args: a,
    }
}

/// Affine-4 decode options: down_bf16 and skip/limit are not built for this format.
pub fn affine4_decode_check(epi: Epi, skip: i32, limit: f32) -> Result<(), ExpertError> {
    if epi == Epi::DownBf16 {
        return Err(ExpertError::EpilogueNotBuilt);
    }
    if skip >= 0 || limit != 0.0 {
        return Err(ExpertError::OptionNotBuilt);
    }
    Ok(())
}

/// Affine-4 prompt options: down_f32 and skip/limit are not built for this format.
pub fn affine4_prompt_check(epi: Epi, skip: i32, limit: f32) -> Result<(), ExpertError> {
    if epi == Epi::DownF32 {
        return Err(ExpertError::EpilogueNotBuilt);
    }
    if skip >= 0 || limit != 0.0 {
        return Err(ExpertError::OptionNotBuilt);
    }
    Ok(())
}

pub mod fp8_symbols {
    pub const GATE_UP: &str = "_ZN14tf_fp8_experts17fp8_expert_kernelILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
    pub const DOWN_F32: &str = "_ZN14tf_fp8_experts17fp8_expert_kernelILi1ELi0ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
    pub const DOWN_BF16: &str = "_ZN14tf_fp8_experts17fp8_expert_kernelILi1ELi3ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
    pub const P_GATE_UP: &str = "_ZN14tf_fp8_experts24fp8_expert_prompt_kernelILi2ELi2ELi2ELi2EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
    pub const P_DOWN_F32: &str = "_ZN14tf_fp8_experts24fp8_expert_prompt_kernelILi1ELi0ELi4ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
    pub const P_DOWN_BF16: &str = "_ZN14tf_fp8_experts24fp8_expert_prompt_kernelILi1ELi3ELi4ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
}

pub const FP8_COLS: usize = 32;
pub const FP8_BLOCK: usize = 128;

/// Block-FP8 decode/prompt grid, bounded by `resident` blocks.
pub fn fp8_grid(
    layer: &Layer,
    epi: Epi,
    items: usize,
    prompt: bool,
    resident: usize,
) -> Option<usize> {
    let gate = epi == Epi::Up;
    let nb = (if gate { layer.width } else { layer.dims }) / FP8_COLS;
    let grid = if prompt {
        let cw = if gate { 2 } else { 4 };
        items * (nb / cw)
    } else {
        (items * nb + 3) / 4
    };
    let grid = grid.min(resident);
    (grid >= 1).then_some(grid)
}

/// e4m3 [n, k] of one expert as int32 [n/32][k/32][32][2][4]: lane (gq, t)'s half h, tile j.
pub fn fp8_pack_one(out: &mut [u32], w: &[u8], n: usize, k: usize) {
    assert!(n % FP8_BLOCK == 0 && k % FP8_BLOCK == 0);
    assert_eq!(out.len(), n * k / 4);
    assert_eq!(w.len(), n * k);
    let mut i = 0usize;
    for cb in 0..n / FP8_COLS {
        for g in 0..k / 32 {
            for gq in 0..8 {
                for t in 0..4 {
                    for h in 0..2 {
                        for j in 0..4 {
                            let row = cb * FP8_COLS + j * 8 + gq;
                            let word = row * (k / 4) + g * 8 + h * 4 + t;
                            let at = word * 4;
                            out[i] = u32::from_le_bytes(w[at..at + 4].try_into().unwrap());
                            i += 1;
                        }
                    }
                }
            }
        }
    }
}

/// Gate and up interleaved per (column block, k32 group): [n/32][k/32][2][32][2][4].
pub fn fp8_pack_gate_up(
    out: &mut [u32],
    gate: &[u8],
    up: &[u8],
    n: usize,
    k: usize,
) {
    let half = n * k / 4;
    assert_eq!(out.len(), 2 * half);
    let mut g = vec![0u32; half];
    let mut u = vec![0u32; half];
    fp8_pack_one(&mut g, gate, n, k);
    fp8_pack_one(&mut u, up, n, k);
    let unit = 32 * 2 * 4;
    for b in 0..half / unit {
        out[(2 * b) * unit..(2 * b + 1) * unit].copy_from_slice(&g[b * unit..(b + 1) * unit]);
        out[(2 * b + 1) * unit..(2 * b + 2) * unit].copy_from_slice(&u[b * unit..(b + 1) * unit]);
    }
}

pub mod nvfp4_symbols {
    pub const GATE_UP: &str = "_ZN16tf_nvfp4_experts19nvfp4_expert_kernelILi2ELi2ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
    pub const DOWN_F32: &str = "_ZN16tf_nvfp4_experts19nvfp4_expert_kernelILi1ELi0ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
    pub const DOWN_BF16: &str = "_ZN16tf_nvfp4_experts19nvfp4_expert_kernelILi1ELi3ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
    pub const UP_RELU2: &str = "_ZN16tf_nvfp4_experts19nvfp4_expert_kernelILi1ELi1ELi4EEEvPK13__nv_bfloat16iiPK5uint4PKfiiPKiSA_SA_Pvifi";
    pub const PROMPT: [&str; 3] = [
        "tf_nvfp4_prompt_relu2",
        "tf_nvfp4_prompt_swiglu",
        "tf_nvfp4_prompt_down",
    ];
}

pub const NVFP4_COLS: usize = 32;
pub const NVFP4_WORDS: usize = 144;
pub const NVFP4_PROMPT_WN: [usize; 3] = [8, 4, 8];

/// Prompt4<M, 4, 1, WN>'s dynamic shared bytes: stages of 64 rows' 64 inputs, then WN x 2 blocks of `parts`.
pub fn nvfp4_prompt_smem(parts: usize, wn: usize) -> u32 {
    let stage = ((64 * 8 + wn * 2 * parts * 36) * 16) as u32;
    let stages = if stage * 4 <= 49152 {
        4
    } else if stage * 3 <= 49152 {
        3
    } else {
        2
    };
    stages * stage
}

/// Bytes of `count` experts' blocks for n outputs from k inputs: [E][n/32][k/32][parts][144] int32.
pub fn nvfp4_bytes(count: usize, n: usize, k: usize, parts: usize) -> usize {
    count * (n / NVFP4_COLS) * (k / 32) * parts * NVFP4_WORDS * 4
}

/// Where input 16h + 4t + q of a lane's word sits: nibble 2h + q/2 + 4(q%2) (fp4pair's field order).
fn nvfp4_slot(h: usize, q: usize) -> u32 {
    4 * (2 * h + q / 2 + 4 * (q % 2)) as u32
}

fn nvfp4_pack_part(
    out: &mut [u32],
    parts: usize,
    part: usize,
    codes: &[u8],
    scales: &[u8],
    n: usize,
    k: usize,
) {
    let kg = k / 32;
    assert!(n % NVFP4_COLS == 0 && k % 32 == 0);
    assert_eq!(out.len(), n / NVFP4_COLS * kg * parts * NVFP4_WORDS);
    assert_eq!(codes.len(), n * k / 2);
    assert_eq!(scales.len(), n * k / 16);
    assert!(part < parts);
    for cb in 0..n / NVFP4_COLS {
        for g in 0..kg {
            let block = ((cb * kg + g) * parts + part) * NVFP4_WORDS;
            for gq in 0..8 {
                for t in 0..4 {
                    for j in 0..4 {
                        let row = cb * NVFP4_COLS + j * 8 + gq;
                        let mut w: u32 = 0;
                        for h in 0..2 {
                            for q in 0..4 {
                                let input = g * 32 + h * 16 + t * 4 + q;
                                let byte = codes[row * (k / 2) + input / 2];
                                let nib: u32 = if input & 1 == 0 {
                                    (byte & 0xF) as u32
                                } else {
                                    (byte >> 4) as u32
                                };
                                w |= nib << nvfp4_slot(h, q);
                            }
                        }
                        out[block + (gq * 4 + t) * 4 + j] = w;
                    }
                }
            }
            let mut sc = [0u8; 64];
            for t in 0..4 {
                for h in 0..2 {
                    for j in 0..4 {
                        for c in 0..2 {
                            let row = cb * NVFP4_COLS + j * 8 + t * 2 + c;
                            sc[((t * 2 + h) * 4 + j) * 2 + c] =
                                scales[row * (k / 16) + g * 2 + h];
                        }
                    }
                }
            }
            for i in 0..16 {
                out[block + 128 + i] =
                    u32::from_le_bytes(sc[i * 4..i * 4 + 4].try_into().unwrap());
            }
        }
    }
}

/// One expert's words [n, k/2] (low nibble first) and e4m3 scales [n, k/16] as blocks [n/32][k/32][144].
pub fn nvfp4_pack_one(out: &mut [u32], codes: &[u8], scales: &[u8], n: usize, k: usize) {
    nvfp4_pack_part(out, 1, 0, codes, scales, n, k);
}

/// Gate and up interleaved as make() stacks them, [n/32][k/32][2][144].
pub fn nvfp4_pack_gate_up(
    out: &mut [u32],
    gate_codes: &[u8],
    gate_scales: &[u8],
    up_codes: &[u8],
    up_scales: &[u8],
    n: usize,
    k: usize,
) {
    nvfp4_pack_part(out, 2, 0, gate_codes, gate_scales, n, k);
    nvfp4_pack_part(out, 2, 1, up_codes, up_scales, n, k);
}

fn nvfp4_args(
    input: Rows,
    layer: &Layer,
    gate: bool,
    p: Plan,
    out: u64,
    skip: i32,
) -> Args {
    let mut a = Args::new();
    a.add(input.x);
    a.add(input.stride as i32);
    a.add(if gate { input.slots } else { 0 } as i32);
    a.add(if gate { layer.up } else { layer.down });
    a.add(if gate { layer.up_scale } else { layer.down_scale });
    a.add(((if gate { layer.dims } else { layer.width }) / 32) as i32);
    a.add(((if gate { layer.width } else { layer.dims }) / NVFP4_COLS) as i32);
    for v in [p.items, p.counts, p.members, out] {
        a.add(v);
    }
    a.add((if gate { layer.width } else { layer.dims }) as i32);
    a.add(if gate { layer.limit } else { 0.0 });
    a.add(skip);
    a
}

/// NVFP4 decode rows on a plan of at most `items` items, bounded by `resident` blocks.
#[allow(clippy::too_many_arguments)]
pub fn nvfp4_decode_plan(
    layer: &Layer,
    epi: Epi,
    input: Rows,
    p: Plan,
    out: u64,
    items: usize,
    skip: i32,
    resident: usize,
) -> Option<Launch> {
    let gate = epi == Epi::Up;
    let nb = (if gate { layer.width } else { layer.dims }) / NVFP4_COLS;
    let ei = if gate && layer.relu2 {
        3
    } else {
        epi.index()
    };
    let grid = ((items * nb + 3) / 4).min(resident);
    if grid < 1 {
        return None;
    }
    let function = [
        nvfp4_symbols::GATE_UP,
        nvfp4_symbols::DOWN_F32,
        nvfp4_symbols::DOWN_BF16,
        nvfp4_symbols::UP_RELU2,
    ][ei];
    Some(Launch {
        function,
        config: grid_config(grid, 128, 0),
        args: nvfp4_args(input, layer, gate, p, out, skip),
    })
}

/// Prompt rows on a plan of at most `items` items of 64 pairs: up (relu^2 or SwiGLU by the layer), bf16 sums down.
#[allow(clippy::too_many_arguments)]
pub fn nvfp4_prompt_plan(
    layer: &Layer,
    epi: Epi,
    input: Rows,
    p: Plan,
    out: u64,
    items: usize,
    skip: i32,
) -> Result<Option<Launch>, ExpertError> {
    if epi == Epi::DownF32 {
        return Err(ExpertError::EpilogueNotBuilt);
    }
    let gate = epi == Epi::Up;
    let parts = if gate && !layer.relu2 { 2 } else { 1 };
    let nb = (if gate { layer.width } else { layer.dims }) / NVFP4_COLS;
    if items < 1 {
        return Ok(None);
    }
    let fi = if !gate {
        2
    } else if layer.relu2 {
        0
    } else {
        1
    };
    let wn = NVFP4_PROMPT_WN[fi];
    let grid = items * ((nb + wn - 1) / wn);
    Ok(Some(Launch {
        function: nvfp4_symbols::PROMPT[fi],
        config: grid_config(grid, (wn * 32) as u32, nvfp4_prompt_smem(parts, wn)),
        args: nvfp4_args(input, layer, gate, p, out, skip),
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layer(format: Format) -> Layer {
        Layer {
            format,
            up: 0x100,
            down: 0x200,
            up_scale: 0x300,
            down_scale: 0x400,
            width: 64,
            dims: 128,
            experts: 2,
            limit: 0.0,
            relu2: false,
        }
    }

    #[test]
    fn prompt_tile_and_affine4_views_and_bytes() {
        assert_eq!(prompt_tile(Format::Affine4), 64);
        assert_eq!(prompt_tile(Format::Fp8g), 64);
        assert_eq!(prompt_tile(Format::Nvfp4), 64);
        let l = layer(Format::Affine4);
        assert_eq!(
            affine4_view(&l, true),
            Affine4View {
                ptr: 0x100,
                kg: 2,
                n: 64
            }
        );
        assert_eq!(
            affine4_view(&l, false),
            Affine4View {
                ptr: 0x200,
                kg: 1,
                n: 128
            }
        );
        assert_eq!(affine4_bytes(2, 64, 128), 2 * 2 * 2 * 288 * 4);
    }

    #[test]
    fn affine4_run_prompt_and_pack_plans() {
        let p = Plan {
            members: 11,
            items: 12,
            counts: 13,
            rank: 14,
            hist: 15,
        };
        let r = affine4_run_plan(true, 0x10, 64, 2, 0x20, 2, 4, p, 0x30, 64, 10, [7, 5])
            .unwrap();
        assert_eq!(r.function, affine4_symbols::UP);
        assert_eq!(r.config.grid, Dim3 { x: 3, y: 1, z: 1 });
        assert_eq!(r.config.block, Dim3 { x: 128, y: 1, z: 1 });
        assert_eq!(r.args.len(), 12);
        assert_eq!(r.args.integer(0), Some(0x10));
        assert_eq!(r.args.integer(1), Some(64));
        assert_eq!(r.args.integer(2), Some(2));
        assert_eq!(r.args.integer(6), Some(12));
        assert_eq!(r.args.integer(9), Some(0x30));
        assert_eq!(r.args.integer(10), Some(64));
        let d = affine4_run_plan(false, 0, 0, 0, 0, 0, 0, p, 0, 0, 4, [7, 5]).unwrap();
        assert_eq!(d.function, affine4_symbols::DOWN);
        assert_eq!(d.config.grid.x, 1);
        assert!(affine4_run_plan(true, 0, 0, 0, 0, 0, 0, p, 0, 0, 0, [0, 5]).is_none());

        let pr = affine4_prompt_plan(true, 0, 0, 0, 0, 2, 4, p, 0, 64, 3).unwrap();
        assert_eq!(pr.function, affine4_symbols::PRE_UP);
        assert_eq!(pr.config.grid.x, 3 * 1);
        assert_eq!(pr.config.block.x, 256);
        assert_eq!(pr.config.shared, AFFINE4_PROMPT_SMEM);
        let pr2 = affine4_prompt_plan(false, 0, 0, 0, 0, 2, 5, p, 0, 0, 2).unwrap();
        assert_eq!(pr2.function, affine4_symbols::PRE_DOWN);
        assert_eq!(pr2.config.grid.x, 4);

        let pk = affine4_pack_plan(1, 2, 3, 4, 2, 64, 128);
        assert_eq!(pk.function, affine4_symbols::PACK);
        assert_eq!(
            pk.config.grid,
            Dim3 {
                x: 2,
                y: 2,
                z: 2
            }
        );
        assert_eq!(pk.config.block.x, 288);
        assert_eq!(pk.args.integer(4), Some(64));
        assert_eq!(pk.args.integer(7), Some(2));
    }

    #[test]
    fn affine4_option_checks_match_the_reference() {
        assert!(affine4_decode_check(Epi::Up, -1, 0.0).is_ok());
        assert_eq!(
            affine4_decode_check(Epi::DownBf16, -1, 0.0),
            Err(ExpertError::EpilogueNotBuilt)
        );
        assert_eq!(
            affine4_decode_check(Epi::Up, 0, 0.0),
            Err(ExpertError::OptionNotBuilt)
        );
        assert_eq!(
            affine4_decode_check(Epi::Up, -1, 1.0),
            Err(ExpertError::OptionNotBuilt)
        );
        assert!(affine4_prompt_check(Epi::DownBf16, -1, 0.0).is_ok());
        assert_eq!(
            affine4_prompt_check(Epi::DownF32, -1, 0.0),
            Err(ExpertError::EpilogueNotBuilt)
        );
    }

    #[test]
    fn a_packed_fp8_expert_puts_each_word_where_the_python_pack_does() {
        let n = 128usize;
        let k = 128usize;
        let w: Vec<u8> = (0..n * k).map(|i| (i * 31 + 7) as u8).collect();
        let mut out = vec![0u32; n * k / 4];
        fp8_pack_one(&mut out, &w, n, k);
        // (cb 1, g 2, gq 5, t 3, h 1, j 2): row 32 + 16 + 5 = 53, word 2 * 8 + 4 + 3 = 23
        let idx = (((((1 * 4 + 2) * 8 + 5) * 4 + 3) * 2 + 1) * 4) + 2;
        let at = (53 * (k / 4) + 23) * 4;
        let word = u32::from_le_bytes(w[at..at + 4].try_into().unwrap());
        assert_eq!(out[idx], word);
        assert_eq!(out.len(), 4096);
    }

    #[test]
    fn fp8_grid_uses_prompt_column_warps_and_resident_bound() {
        let l = Layer {
            width: 64,
            dims: 128,
            ..layer(Format::Fp8g)
        };
        assert_eq!(fp8_grid(&l, Epi::Up, 2, false, 100), Some(1));
        assert_eq!(fp8_grid(&l, Epi::Up, 2, true, 100), Some(2));
        assert_eq!(fp8_grid(&l, Epi::DownF32, 2, true, 100), Some(2));
        assert_eq!(fp8_grid(&l, Epi::Up, 2, false, 1), Some(1));
        assert_eq!(fp8_grid(&l, Epi::Up, 0, false, 100), None);
    }

    #[test]
    fn a_packed_nvfp4_block_puts_each_nibble_and_scale_where_the_python_pack_does() {
        let n = 64usize;
        let k = 64usize;
        let codes: Vec<u8> = (0..n * k / 2).map(|i| (i * 29 + 3) as u8).collect();
        let scales: Vec<u8> = (0..n * k / 16).map(|i| (i * 7 + 1) as u8).collect();
        let mut out = vec![0u32; n / 32 * (k / 32) * NVFP4_WORDS];
        nvfp4_pack_one(&mut out, &codes, &scales, n, k);
        // block (cb 1, g 1), lane gq 3, t 2, tile j 1: row 32 + 8 + 3 = 43; input 32 + 16 + 8 + 3
        let w = out[(1 * 2 + 1) * NVFP4_WORDS + (3 * 4 + 2) * 4 + 1];
        let nib = codes[43 * 32 + 59 / 2] >> 4;
        assert_eq!(nib as u32, (w >> nvfp4_slot(1, 3)) & 0xF);
        let sc = &out[(1 * 2 + 1) * NVFP4_WORDS + 128..(1 * 2 + 1) * NVFP4_WORDS + 144];
        let sc_bytes: Vec<u8> = sc.iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(scales[44 * 4 + 3], sc_bytes[((2 * 2 + 1) * 4 + 1) * 2]);
    }

    #[test]
    fn pack_gate_up_stacks_gate_and_up_per_column_and_k32_group() {
        let n = 64usize;
        let k = 64usize;
        let mut codes = [vec![0u8; n * k / 2], vec![0u8; n * k / 2]];
        let mut scales = [vec![0u8; n * k / 16], vec![0u8; n * k / 16]];
        for m in 0..2 {
            for (i, c) in codes[m].iter_mut().enumerate() {
                *c = (i * 29 + 3 + m * 101) as u8;
            }
            for (i, c) in scales[m].iter_mut().enumerate() {
                *c = (i * 7 + 1 + m * 13) as u8;
            }
        }
        let one_len = n / 32 * (k / 32) * NVFP4_WORDS;
        let mut one = [vec![0u32; one_len], vec![0u32; one_len]];
        for m in 0..2 {
            nvfp4_pack_one(&mut one[m], &codes[m], &scales[m], n, k);
        }
        let mut both = vec![0u32; 2 * one_len];
        nvfp4_pack_gate_up(
            &mut both,
            &codes[0],
            &scales[0],
            &codes[1],
            &scales[1],
            n,
            k,
        );
        for b in 0..one_len / NVFP4_WORDS {
            for m in 0..2 {
                assert_eq!(
                    &one[m][b * NVFP4_WORDS..(b + 1) * NVFP4_WORDS],
                    &both[(2 * b + m) * NVFP4_WORDS..(2 * b + m + 1) * NVFP4_WORDS]
                );
            }
        }
    }

    #[test]
    fn nvfp4_sizes_smem_and_launch_plans() {
        assert_eq!(nvfp4_bytes(2, 64, 96, 1), 2 * 2 * 3 * 144 * 4);
        assert_eq!(nvfp4_prompt_smem(1, 8), 2 * 17408);
        assert_eq!(nvfp4_prompt_smem(2, 4), 2 * 17408);
        assert_eq!(nvfp4_prompt_smem(1, 4), 3 * 12800);
        assert_eq!(nvfp4_bytes(2, 64, 96, 1), 2 * 2 * 3 * 144 * 4);

        let l = Layer {
            width: 64,
            dims: 128,
            relu2: true,
            ..layer(Format::Nvfp4)
        };
        let p = Plan {
            members: 11,
            items: 12,
            counts: 13,
            rank: 14,
            hist: 15,
        };
        let d = nvfp4_decode_plan(
            &l,
            Epi::Up,
            Rows {
                x: 0x10,
                stride: 64,
                slots: 2,
            },
            p,
            0x20,
            4,
            -1,
            100,
        )
        .unwrap();
        assert_eq!(d.function, nvfp4_symbols::UP_RELU2);
        assert_eq!(d.config.grid.x, (4 * 2 + 3) / 4);
        assert_eq!(d.config.block.x, 128);
        assert_eq!(d.args.len(), 14);
        assert_eq!(d.args.integer(0), Some(0x10));
        assert_eq!(d.args.integer(3), Some(0x100));
        assert_eq!(d.args.integer(7), Some(12));
        assert_eq!(d.args.integer(9), Some(11));
        assert_eq!(d.args.integer(10), Some(0x20));
        assert_eq!(d.args.integer(11), Some(64));

        let pr = nvfp4_prompt_plan(
            &l,
            Epi::Up,
            Rows {
                x: 0,
                stride: 64,
                slots: 2,
            },
            p,
            0x20,
            2,
            -1,
        )
        .unwrap()
        .unwrap();
        assert_eq!(pr.function, nvfp4_symbols::PROMPT[0]);
        assert_eq!(pr.config.grid.x, 2 * ((2 + 7) / 8));
        assert_eq!(pr.config.block.x, 256);
        assert_eq!(pr.config.shared, nvfp4_prompt_smem(1, 8));
        assert!(matches!(
            nvfp4_prompt_plan(&l, Epi::DownF32, Rows::default(), p, 0, 1, -1),
            Err(ExpertError::EpilogueNotBuilt)
        ));
        let sw = Layer {
            relu2: false,
            ..l
        };
        let pr2 = nvfp4_prompt_plan(&sw, Epi::Up, Rows::default(), p, 0, 2, -1)
            .unwrap()
            .unwrap();
        assert_eq!(pr2.function, nvfp4_symbols::PROMPT[1]);
        assert_eq!(pr2.config.block.x, 128);
        assert_eq!(pr2.config.shared, nvfp4_prompt_smem(2, 4));
    }
}
