//! NVFP4 checkpoint packing and prompt-tile constants: host-side packers matching the CUDA kernels.
//! Mirrors the pure parts of `cuda/nvfp4.zig`.

pub const GROUP: usize = 64;

/// Rows padded as qmm.pack pads them: whole 128-row blocks.
pub fn padded(n: usize) -> usize {
    (n + 127) / 128 * 128
}

/// Codes [n, k/2] (low nibble first) as qmm.pack tiles them: int32 words [npad/64][k/64][8][32][2], rows past n zero.
pub fn pack_words(out: &mut [u32], codes: &[u8], n: usize, k: usize) {
    let npad = padded(n);
    let kg = k / GROUP;
    assert_eq!(out.len(), npad / 64 * kg * 512);
    assert_eq!(codes.len(), n * k / 2);
    assert_eq!(k % GROUP, 0);
    const OFFS: [usize; 8] = [0, 8, 16, 24, 1, 9, 17, 25];
    for (idx, o) in out.iter_mut().enumerate() {
        let v = idx & 1;
        let lane = (idx >> 1) & 31;
        let j = (idx >> 6) & 7;
        let tg = idx >> 9;
        let g = tg % kg;
        let row = (tg / kg) * 64 + j * 8 + (lane >> 2);
        let mut word: u32 = 0;
        if row < n {
            for (p, off) in OFFS.iter().enumerate() {
                let input = g * 64 + 32 * v + 2 * (lane & 3) + off;
                let byte = codes[row * (k / 2) + input / 2];
                let nib: u32 = if input & 1 == 0 {
                    (byte & 0xF) as u32
                } else {
                    (byte >> 4) as u32
                };
                word |= nib << (4 * p);
            }
        }
        *o = word;
    }
}

/// e4m3 scales [n, k/16] as a 64-column tile's scales together [npad/64][k/64][64][4], rows past n zero.
pub fn pack_scales(out: &mut [u8], scales: &[u8], n: usize, k: usize) {
    let npad = padded(n);
    let kg = k / GROUP;
    assert_eq!(out.len(), npad * (k / 16));
    assert_eq!(scales.len(), n * (k / 16));
    for t in 0..npad / 64 {
        for g in 0..kg {
            for c in 0..64 {
                for q in 0..4 {
                    let row = t * 64 + c;
                    out[((t * kg + g) * 64 + c) * 4 + q] = if row < n {
                        scales[row * (k / 16) + g * 4 + q]
                    } else {
                        0
                    };
                }
            }
        }
    }
}

/// The prompt tile's shared bytes (`prompt16.cu Tile<MODE, 128, 128, 2, 2, 2>::SMEM`).
pub const PROMPT_BM: usize = 128;
pub const PROMPT_BN: usize = 128;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PromptMode {
    Fp4,
    Fp8,
}

pub fn prompt_shared_bytes(mode: PromptMode) -> u32 {
    let w: u32 = match mode {
        PromptMode::Fp4 => (PROMPT_BN * GROUP / 2) as u32,
        PromptMode::Fp8 => (PROMPT_BN * GROUP) as u32,
    };
    let s: u32 = match mode {
        PromptMode::Fp4 => (PROMPT_BN * 4) as u32,
        PromptMode::Fp8 => 0,
    };
    let raw = (PROMPT_BM * GROUP * 2) as u32 + w + s;
    2 * ((raw + 127) / 128 * 128)
}

/// The mangled prompt kernel instance names in order: FP4 bf16, FP8 bf16, FP4 fp32.
pub fn prompt_symbols() -> [&'static str; 3] {
    [
        "_ZN11tf_prompt1613prompt_kernelILi0ELi128ELi128ELi2ELi2ELi2ELb0EEEvPK13__nv_bfloat16PKhS5_fPviiiiii",
        "_ZN11tf_prompt1613prompt_kernelILi1ELi128ELi128ELi2ELi2ELi2ELb0EEEvPK13__nv_bfloat16PKhS5_fPviiiiii",
        "_ZN11tf_prompt1613prompt_kernelILi0ELi128ELi128ELi2ELi2ELi2ELb1EEEvPK13__nv_bfloat16PKhS5_fPviiiiii",
    ]
}

/// The prompt GEMM's row band for `m` rows of width `k` under a 12 MiB shared-memory cap.
pub fn prompt_band(m: usize, k: usize) -> usize {
    let rows_t = (m + PROMPT_BM - 1) / PROMPT_BM;
    1.max(rows_t.min((12usize << 20) / (PROMPT_BM * k * 2)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_prompt_tiles_shared_bytes_and_instance_names() {
        assert_eq!(prompt_shared_bytes(PromptMode::Fp4), 41984);
        assert_eq!(prompt_shared_bytes(PromptMode::Fp8), 49152);
        assert_eq!(
            prompt_symbols()[0],
            "_ZN11tf_prompt1613prompt_kernelILi0ELi128ELi128ELi2ELi2ELi2ELb0EEEvPK13__nv_bfloat16PKhS5_fPviiiiii"
        );
        assert_eq!(
            prompt_symbols()[2],
            "_ZN11tf_prompt1613prompt_kernelILi0ELi128ELi128ELi2ELi2ELi2ELb1EEEvPK13__nv_bfloat16PKhS5_fPviiiiii"
        );
    }

    #[test]
    fn word_tiling_reads_each_nibble_where_qmm_pack_puts_it() {
        let n = 130usize;
        let k = 128usize;
        let codes: Vec<u8> = (0..n * k / 2).map(|i| (i * 13 + 5) as u8).collect();
        let mut out = vec![0u32; padded(n) / 64 * (k / GROUP) * 512];
        pack_words(&mut out, &codes, n, k);
        // idx: v 1, lane 6, j 2, g 1, t 0 -> row 2 * 8 + 1 = 17; its nibble p 4 is input 64 + 32 + 2 * 2 + 1 = 101
        let idx = (((0 * 2 + 1) * 8 + 2) * 32 + 6) * 2 + 1;
        let byte = codes[17 * (k / 2) + 101 / 2];
        assert_eq!((byte >> 4) as u32, (out[idx] >> 16) & 0xF);
        assert_eq!(out[((2 * 2 + 0) * 8 + 4) * 64], 0); // row 128 + 32 = 160: padding
    }

    #[test]
    fn scale_tiles_keep_a_columns_four_scales_of_each_64_inputs_together() {
        let n = 2usize;
        let k = 128usize;
        let s: Vec<u8> = (0..n * k / 16).map(|i| (i + 1) as u8).collect();
        let mut out = vec![0u8; 128 * k / 16];
        pack_scales(&mut out, &s, n, k);
        assert_eq!(s[1 * 8 + 4 + 2], out[((0 * 2 + 1) * 64 + 1) * 4 + 2]); // row 1, group 1, quarter 2
        assert_eq!(out[((0 * 2 + 0) * 64 + 5) * 4], 0); // row 5: padding
    }
}
