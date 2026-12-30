//! norms.cu's RMS norm, residual and gated rows: kind numbering, vector-width rules and launch planning.
//! Mirrors the pure parts of `cuda/norms.zig`.

use crate::cuda_abi::Dim3;
use crate::cuda_launch::{row_threads, Args, Config};

/// Element kinds, numbered as the kernels number them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    F32 = 0,
    F16 = 1,
    Bf16 = 2,
}

impl Kind {
    pub fn backing(self) -> i32 {
        self as i32
    }
}

pub const THREADS: u32 = 1024;
pub const VEC_THREADS: u32 = 256;
pub const VEC_MOST: usize = 4;

pub const RMS_FN: &str = "tf_rms_rows";
pub const ADD_RMS_FN: &str = "tf_add_rms_rows";
pub const RMS_BF16_FN: &str = "tf_rms_rows_bf16";
pub const ADD_RMS_BF16_FN: &str = "tf_add_rms_rows_bf16";
pub const ADD_RMS_H_FN: &str = "tf_add_rms_rows_bf16h";
pub const ADD_RMS_H_F32W_FN: &str = "tf_add_rms_rows_bf16h_f32w";
pub const GATED_FNS: [&str; 3] = [
    "tf_gated_rms_rows_64",
    "tf_gated_rms_rows_128",
    "tf_gated_rms_rows_256",
];

/// The 16-byte forms take a bf16 row by its width alone: a multiple of 8 within VEC_MOST * 8 * VNT.
pub fn vector_width(width: usize) -> bool {
    width % 8 == 0 && width <= VEC_MOST * 8 * VEC_THREADS as usize
}

/// Every address 16-byte aligned, as the 16-byte forms load.
pub fn aligned(ptrs: &[u64]) -> bool {
    ptrs.iter().all(|p| p % 16 == 0)
}

fn vector_ok(width: usize, ptrs: &[u64]) -> bool {
    vector_width(width) && aligned(ptrs)
}

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormError {
    #[error("Misaligned")]
    Misaligned,
    #[error("RowShape")]
    RowShape,
}

#[derive(Default)]
pub struct Launch {
    pub function: &'static str,
    pub config: Config,
    pub args: Args,
}

fn rows_config(rows: usize, threads: u32) -> Config {
    Config {
        grid: Dim3 {
            x: rows as u32,
            y: 1,
            z: 1,
        },
        block: Dim3 {
            x: threads,
            y: 1,
            z: 1,
        },
        ..Config::default()
    }
}

/// `rows` rows of `width`: y = x * rsqrt(mean(x^2) + eps) * w (w null: no weight), fp32 weights.
#[allow(clippy::too_many_arguments)]
pub fn rms(
    x: u64,
    x_kind: Kind,
    w: Option<u64>,
    y: u64,
    y_kind: Kind,
    rows: usize,
    width: usize,
    eps: f32,
) -> Result<Option<Launch>, NormError> {
    if rows == 0 {
        return Ok(None);
    }
    if x_kind == Kind::Bf16 && y_kind == Kind::Bf16 && vector_width(width) {
        if !aligned(&[x, y, w.unwrap_or(0)]) {
            return Err(NormError::Misaligned);
        }
        let mut args = Args::new();
        args.add(x);
        args.add(w.unwrap_or(0));
        args.add(y);
        args.add(width as i32);
        args.add(eps);
        return Ok(Some(Launch {
            function: RMS_BF16_FN,
            config: rows_config(rows, VEC_THREADS),
            args,
        }));
    }
    let mut args = Args::new();
    args.add(x);
    args.add(x_kind.backing());
    args.add(w.unwrap_or(0));
    args.add(y);
    args.add(y_kind.backing());
    args.add(width as i32);
    args.add(eps);
    Ok(Some(Launch {
        function: RMS_FN,
        config: rows_config(rows, THREADS),
        args,
    }))
}

/// The residual step: res (fp32, in place) += rms(x) * w1 (w1 null: res += x), then y = rms(res) * w2.
#[allow(clippy::too_many_arguments)]
pub fn add_rms(
    x: u64,
    x_kind: Kind,
    res: u64,
    w1: Option<u64>,
    w2: u64,
    y: u64,
    y_kind: Kind,
    rows: usize,
    width: usize,
    eps: f32,
) -> Result<Option<Launch>, NormError> {
    if rows == 0 {
        return Ok(None);
    }
    if x_kind == Kind::Bf16 && y_kind == Kind::Bf16 && vector_width(width) {
        if !aligned(&[x, y, res, w1.unwrap_or(0), w2]) {
            return Err(NormError::Misaligned);
        }
        let mut args = Args::new();
        args.add(x);
        args.add(res);
        args.add(w1.unwrap_or(0));
        args.add(w2);
        args.add(y);
        args.add(width as i32);
        args.add(eps);
        return Ok(Some(Launch {
            function: ADD_RMS_BF16_FN,
            config: rows_config(rows, VEC_THREADS),
            args,
        }));
    }
    let mut args = Args::new();
    args.add(x);
    args.add(x_kind.backing());
    args.add(res);
    args.add(w1.unwrap_or(0));
    args.add(w2);
    args.add(y);
    args.add(y_kind.backing());
    args.add(width as i32);
    args.add(eps);
    Ok(Some(Launch {
        function: ADD_RMS_FN,
        config: rows_config(rows, THREADS),
        args,
    }))
}

/// bf16 residual: h = bf16(x + r) (r null: h = x), y = bf16(rms(h) * w); xs (or null): y's 64-value sums.
#[allow(clippy::too_many_arguments)]
pub fn add_rms_h(
    x: u64,
    r: Option<u64>,
    w: u64,
    w_kind: Kind,
    h: u64,
    y: u64,
    xs: Option<u64>,
    rows: usize,
    width: usize,
    eps: f32,
) -> Result<Option<Launch>, NormError> {
    if width % 64 != 0
        || !vector_ok(width, &[x, r.unwrap_or(0), w, h, y])
        || w_kind == Kind::F16
    {
        return Err(NormError::RowShape);
    }
    if rows == 0 {
        return Ok(None);
    }
    let mut args = Args::new();
    for v in [x, r.unwrap_or(0), w, h, y, xs.unwrap_or(0)] {
        args.add(v);
    }
    args.add(width as i32);
    args.add(eps);
    Ok(Some(Launch {
        function: if w_kind == Kind::Bf16 {
            ADD_RMS_H_FN
        } else {
            ADD_RMS_H_F32W_FN
        },
        config: rows_config(rows, VEC_THREADS),
        args,
    }))
}

/// Per head (dv 64/128/256): out = bf16(silu(z) * rms(y) * w), y/z rows at strides y_ld/z_ld; xs: 64-value sums.
#[allow(clippy::too_many_arguments)]
pub fn gated_rms(
    y: u64,
    y_ld: usize,
    z: u64,
    z_ld: usize,
    w: u64,
    out: u64,
    xs: Option<u64>,
    rows: usize,
    heads: usize,
    dv: usize,
    eps: f32,
) -> Result<Option<Launch>, NormError> {
    let which = match dv {
        64 => 0usize,
        128 => 1,
        256 => 2,
        _ => return Err(NormError::RowShape),
    };
    if y_ld % 8 != 0 || z_ld % 8 != 0 || !vector_ok(8, &[y, z, w, out]) {
        return Err(NormError::RowShape);
    }
    if rows == 0 || heads == 0 {
        return Ok(None);
    }
    let mut args = Args::new();
    args.add(y);
    args.add(y_ld as i64);
    args.add(z);
    args.add(z_ld as i64);
    for v in [w, out, xs.unwrap_or(0)] {
        args.add(v);
    }
    args.add(heads as i32);
    args.add(eps);
    let t = row_threads(rows, 256, 32);
    let per_block = (t / (dv as u32 / 8)).max(1);
    let config = Config {
        grid: Dim3 {
            x: rows as u32,
            y: ((heads + per_block as usize - 1) / per_block as usize) as u32,
            z: 1,
        },
        block: Dim3 { x: t, y: 1, z: 1 },
        ..Config::default()
    };
    Ok(Some(Launch {
        function: GATED_FNS[which],
        config,
        args,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kinds_keep_the_kernels_numbering() {
        assert_eq!(Kind::F32.backing(), 0);
        assert_eq!(Kind::F16.backing(), 1);
        assert_eq!(Kind::Bf16.backing(), 2);
        assert!(vector_width(8));
        assert!(vector_width(8192));
        assert!(!vector_width(8200));
        assert!(!vector_width(12));
        assert!(aligned(&[0, 16, 32]));
        assert!(!aligned(&[0, 8]));
    }

    #[test]
    fn rms_bf16_vector_path_and_generic_path() {
        let l = rms(0, Kind::Bf16, Some(16), 32, Kind::Bf16, 4, 128, 1e-5)
            .unwrap()
            .unwrap();
        assert_eq!(l.function, RMS_BF16_FN);
        assert_eq!(l.config.block.x, 256);
        assert_eq!(l.args.len(), 5);
        assert_eq!(l.args.integer(3), Some(128));
        assert!(matches!(
            rms(8, Kind::Bf16, None, 32, Kind::Bf16, 4, 128, 1e-5),
            Err(NormError::Misaligned)
        ));
        let gen = rms(8, Kind::F32, None, 32, Kind::F32, 4, 127, 1e-5)
            .unwrap()
            .unwrap();
        assert_eq!(gen.function, RMS_FN);
        assert_eq!(gen.config.block.x, 1024);
        assert_eq!(gen.args.integer(1), Some(0));
        assert_eq!(gen.args.integer(4), Some(0));
        assert!(rms(0, Kind::F32, None, 0, Kind::F32, 0, 64, 0.0).unwrap().is_none());
    }

    #[test]
    fn residual_h_and_gated_plans() {
        let a = add_rms(0, Kind::Bf16, 16, Some(32), 48, 64, Kind::Bf16, 2, 64, 1e-5)
            .unwrap()
            .unwrap();
        assert_eq!(a.function, ADD_RMS_BF16_FN);
        assert_eq!(a.args.len(), 7);
        assert_eq!(a.args.integer(2), Some(32));

        let h = add_rms_h(0, Some(16), 32, Kind::Bf16, 48, 64, Some(80), 1, 64, 1e-5)
            .unwrap()
            .unwrap();
        assert_eq!(h.function, ADD_RMS_H_FN);
        assert_eq!(h.args.len(), 8);
        assert_eq!(h.args.integer(5), Some(80));
        let hf = add_rms_h(0, None, 32, Kind::F32, 48, 64, None, 1, 64, 1e-5)
            .unwrap()
            .unwrap();
        assert_eq!(hf.function, ADD_RMS_H_F32W_FN);
        assert!(matches!(
            add_rms_h(0, None, 32, Kind::F16, 48, 64, None, 1, 64, 1e-5),
            Err(NormError::RowShape)
        ));
        assert!(matches!(
            add_rms_h(0, None, 32, Kind::Bf16, 48, 64, None, 1, 32, 1e-5),
            Err(NormError::RowShape)
        ));

        let g = gated_rms(0, 64, 16, 64, 32, 48, None, 2, 4, 128, 1e-5)
            .unwrap()
            .unwrap();
        assert_eq!(g.function, GATED_FNS[1]);
        assert_eq!(g.config.block.x, 32);
        assert_eq!(g.config.grid, Dim3 { x: 2, y: 2, z: 1 });
        assert_eq!(g.args.integer(1), Some(64));
        assert_eq!(g.args.integer(7), Some(4));
        assert!(matches!(
            gated_rms(0, 64, 16, 64, 32, 48, None, 1, 1, 96, 0.0),
            Err(NormError::RowShape)
        ));
        let big = gated_rms(0, 64, 16, 64, 32, 48, None, 32, 8, 64, 1e-5)
            .unwrap()
            .unwrap();
        assert_eq!(big.config.block.x, 256);
        assert_eq!(big.config.grid.y, 1);
    }
}
