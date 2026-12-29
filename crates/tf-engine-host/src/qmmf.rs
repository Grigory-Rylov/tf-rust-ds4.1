//! The lane matmul's packed formats, shape-driven launch plan, kernel names and host BF16 packer.
//! Mirrors the pure parts of `cuda/qmmf.zig`.

pub const GROUP: usize = 64;
pub const FUSED_ROWS: usize = 256;
pub const BN: usize = 64;
pub const THREADS: usize = 128;
pub const ROW_TILES: [u32; 3] = [16, 32, 64];

/// The packed formats (`qmmf.cu Mode`): FP4 with e4m3 scales a 16, e4m3 with one scale or fp32 a 64, and bf16.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Mode {
    Fp4 = 0,
    Fp8 = 1,
    Fp8g = 3,
    Bf16 = 4,
}

pub const MODES: [Mode; 4] = [Mode::Fp4, Mode::Fp8, Mode::Fp8g, Mode::Bf16];

pub fn mode_index(mode: Mode) -> usize {
    MODES.iter().position(|m| *m == mode).unwrap()
}

/// The dynamic shared bytes of a BM-row tile (`qmmf.cu Tile<MODE, BM, 64, 1, 4, 4>::SMEM`).
pub fn shared_bytes(mode: Mode, bm: u32) -> u32 {
    let w: u32 = match mode {
        Mode::Fp4 => (BN * GROUP / 2) as u32,
        Mode::Fp8 | Mode::Fp8g => (BN * GROUP) as u32,
        Mode::Bf16 => (BN * GROUP * 2) as u32,
    };
    let s: u32 = if matches!(mode, Mode::Fp4 | Mode::Fp8g) {
        (BN * 4) as u32
    } else {
        0
    };
    let stage = (bm * GROUP as u32 * 2 + w + s + 127) / 128 * 128;
    let partials = (bm / 16) * 2 * 4 * THREADS as u32 * 4;
    (4 * stage).max(partials)
}

/// K slices for an (n, k) weight, from the shape alone so a row's bits never depend on the row count (`qmm.split_k`).
pub fn split_k(n: usize, k: usize) -> u32 {
    let tiles = (n + BN - 1) / BN;
    let groups = k / GROUP;
    let mut sk: usize = 1;
    while sk < 8 && tiles * sk < 192 && groups % (sk * 2) == 0 && groups / (sk * 2) >= 8 {
        sk *= 2;
    }
    sk as u32
}

/// The row tile: 16 or 32 rows, else 64-row tiles side by side (`qmm.bucket`).
pub fn bucket(m: usize) -> u32 {
    if m <= 16 {
        16
    } else if m <= 32 {
        32
    } else {
        64
    }
}

/// A packed projection on the device: codes or words, scale tiles, the tensor scale, its shape, its input scale (act).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Weight {
    pub mode: Mode,
    pub codes: u64,
    pub scales: u64,
    pub scale: f32,
    pub n: u32,
    pub k: u32,
    pub npad: u32,
    pub act: f32,
}

impl Weight {
    pub fn new(mode: Mode, codes: u64, scales: u64, scale: f32, n: u32, k: u32, npad: u32) -> Self {
        Self {
            mode,
            codes,
            scales,
            scale,
            n,
            k,
            npad,
            act: 0.0,
        }
    }
}

/// What one call launches, from the shapes alone: tile, slices, cluster or reduce (`qmmf_cuda`'s choice).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    pub bm: u32,
    pub sk: u32,
    pub fused: bool,
    pub cluster: bool,
    pub reduce: bool,
}

pub fn plan(m: usize, n: usize, k: usize, clusters: bool) -> Plan {
    let sk = split_k(n, k);
    let fused = sk > 1 && m >= FUSED_ROWS;
    let cluster = !fused && sk > 1 && sk <= 8 && clusters;
    Plan {
        bm: if fused { 64 } else { bucket(m) },
        sk,
        fused,
        cluster,
        reduce: !fused && sk > 1 && !cluster,
    }
}

/// `qmmf.cu`'s instance names, per mode: row tiles 16, 32, 64 (each plain, then with a cluster), then the fused kernel.
pub fn symbol(mode: Mode, bm: u32, cluster: bool, fused: bool, wide: bool) -> String {
    format!(
        "_ZN7tf_qmmf11qmmf_kernelILi{}ELi{}ELi64ELi1ELi4ELi4ELb{}ELb{}ELb{}EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii",
        mode as u8,
        bm,
        u8::from(wide),
        u8::from(cluster),
        u8::from(fused)
    )
}

pub const REDUCE_SYMBOLS: [&str; 2] = [
    "_ZN7tf_qmmf13reduce_kernelILb0EEEvPKfPvxif",
    "_ZN7tf_qmmf13reduce_kernelILb1EEEvPKfPvxif",
];

/// What a call writes: bf16 rows, or the fp32 sums unrounded (FP4 only, a tensor-parallel rank's partial rows).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Out {
    Bf16,
    F32,
}

impl Out {
    pub fn index(self) -> usize {
        match self {
            Out::Bf16 => 0,
            Out::F32 => 1,
        }
    }
}

/// Slice partials a call needs (fp32 [sk][m][n]) when it reduces them, else 0.
pub fn part_bytes(clusters: bool, m: usize, w: Weight) -> usize {
    let p = plan(m, w.n as usize, w.k as usize, clusters);
    if p.reduce {
        p.sk as usize * m * w.n as usize * 4
    } else {
        0
    }
}

/// The row band a call launches under a 12 MiB shared-memory cap.
pub fn tile_band(m: usize, k: usize, bm: u32) -> usize {
    let rows_t = (m + bm as usize - 1) / bm as usize;
    1.max(rows_t.min((12usize << 20) / (bm as usize * k * 2)))
}

/// bf16 [n, k] in the BF16 mode's order [npad/64][k/64][8][4][32][4]: n8 tile, k16 step, lane, b0 then b1 halves.
pub fn pack_bf16(out: &mut [u16], w: &[u16], n: usize, k: usize) {
    let npad = (n + 127) / 128 * 128;
    assert_eq!(out.len(), npad * k);
    assert_eq!(w.len(), n * k);
    assert_eq!(k % GROUP, 0);
    for (i, o) in out.iter_mut().enumerate() {
        let e = i % 4;
        let lane = (i / 4) % 32;
        let kt = (i / 128) % 4;
        let jj = (i / 512) % 8;
        let tg = i / 4096;
        let row = (tg / (k / GROUP)) * 64 + jj * 8 + lane / 4;
        let col = (tg % (k / GROUP)) * GROUP + kt * 16 + 2 * (lane % 4) + (e & 1) + 8 * (e >> 1);
        *o = if row < n { w[row * k + col] } else { 0 };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_packing_puts_each_lanes_b0_and_b1_pairs_where_the_m16n8k16_b_fragment_reads_them() {
        let n = 70usize;
        let k = 128usize;
        let w: Vec<u16> = (0..n * k).map(|i| (i * 7 + 3) as u16).collect();
        let mut out = vec![0u16; 128 * k];
        pack_bf16(&mut out, &w, n, k);
        // tile 0, group 1, n8 tile 5, k16 step 2, lane 13: row 40 + 3 = 43, k0 = 64 + 32 + 2 * 1 = 98
        let at = (((1 * 8 + 5) * 4 + 2) * 32 + 13) * 4;
        assert_eq!(
            &out[at..at + 4],
            &[w[43 * k + 98], w[43 * k + 99], w[43 * k + 106], w[43 * k + 107]]
        );
        assert_eq!(w[63 * k + 6], out[(((0 * 8 + 7) * 4 + 0) * 32 + 31) * 4]); // row 56 + 7 = 63
        assert_eq!(out[(((2 * 8 + 1) * 4 + 0) * 32 + 31) * 4], 0); // row 64 + 8 + 7: padding
    }

    #[test]
    fn tile_shared_bytes_slices_and_row_tiles_as_the_python_host_picks_them() {
        assert_eq!(shared_bytes(Mode::Fp8g, 16), 25600);
        assert_eq!(shared_bytes(Mode::Fp8g, 32), 33792);
        assert_eq!(shared_bytes(Mode::Fp8g, 64), 50176);
        assert_eq!(shared_bytes(Mode::Fp4, 16), 17408);
        assert_eq!(shared_bytes(Mode::Fp4, 32), 25600);
        assert_eq!(shared_bytes(Mode::Fp4, 64), 41984);
        assert_eq!(shared_bytes(Mode::Fp8, 16), 24576); // no scale tile: 4 x (2048 + 4096)
        assert_eq!(shared_bytes(Mode::Bf16, 16), 40960); // 4 x (2048 + 8192)
        assert_eq!(shared_bytes(Mode::Bf16, 64), 65536);
        assert_eq!(split_k(7168, 2560), 2);
        assert_eq!(split_k(2560, 6144), 8);
        assert_eq!(split_k(512, 2560), 4);
        assert_eq!(split_k(2560, 512), 1);
        assert_eq!(split_k(32768, 2560), 1);
        assert_eq!(bucket(1), 16);
        assert_eq!(bucket(17), 32);
        assert_eq!(bucket(300), 64);
        let p = plan(300, 2560, 6144, true);
        assert!(p.fused && p.bm == 64 && !p.cluster && !p.reduce);
        let q = plan(3, 2560, 6144, true);
        assert!(!q.fused && q.cluster && q.bm == 16 && q.sk == 8);
        let r = plan(3, 2560, 6144, false);
        assert!(r.reduce && !r.cluster);
    }

    #[test]
    fn instance_names_are_qmmf_cus() {
        assert_eq!(
            symbol(Mode::Fp8g, 16, true, false, false),
            "_ZN7tf_qmmf11qmmf_kernelILi3ELi16ELi64ELi1ELi4ELi4ELb0ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii"
        );
        assert_eq!(
            symbol(Mode::Fp4, 64, false, true, false),
            "_ZN7tf_qmmf11qmmf_kernelILi0ELi64ELi64ELi1ELi4ELi4ELb0ELb0ELb1EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii"
        );
        assert_eq!(
            symbol(Mode::Fp4, 32, true, false, true),
            "_ZN7tf_qmmf11qmmf_kernelILi0ELi32ELi64ELi1ELi4ELi4ELb1ELb1ELb0EEEvPK13__nv_bfloat16PKhS5_fPvPfiiiiiii"
        );
    }
}
