//! embed_rows.cu launch planning: token rows from 4-bit affine (groups of 64) or bf16 tables.
//! Mirrors the pure parts of `cuda/embed_rows.zig`.

use crate::cuda_abi::Dim3;
use crate::cuda_launch::{Args, Config};

pub const THREADS: u32 = 256;
pub const AFFINE4_FN: &str = "tf_embed_rows_affine4";
pub const BF16_FN: &str = "tf_embed_rows_bf16";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RowShape {
    RowShape,
}

#[derive(Default)]
pub struct Launch {
    pub config: Config,
    pub args: Args,
}

/// out [rows, d] bf16 from ids (i32 [rows]): w u32 [vocab, d / 8], scales and biases bf16 [vocab, d / 64].
pub fn affine4(
    ids: u64,
    w: u64,
    scales: u64,
    biases: u64,
    out: u64,
    rows: usize,
    d: usize,
) -> Result<Option<Launch>, RowShape> {
    if d % 64 != 0 || out % 16 != 0 {
        return Err(RowShape::RowShape);
    }
    if rows == 0 {
        return Ok(None);
    }
    let mut args = Args::new();
    for v in [ids, w, scales, biases, out] {
        args.add(v);
    }
    args.add(d as i32);
    let config = Config {
        grid: Dim3 {
            x: rows as u32,
            y: ((d / 8 + THREADS as usize - 1) / THREADS as usize) as u32,
            z: 1,
        },
        block: Dim3 { x: THREADS, y: 1, z: 1 },
        ..Config::default()
    };
    Ok(Some(Launch { config, args }))
}

/// out [rows, d] = w [vocab, d] bf16 rows at ids.
pub fn bf16(
    ids: u64,
    w: u64,
    out: u64,
    rows: usize,
    d: usize,
) -> Result<Option<Launch>, RowShape> {
    if d % 8 != 0 || out % 16 != 0 || w % 16 != 0 {
        return Err(RowShape::RowShape);
    }
    if rows == 0 {
        return Ok(None);
    }
    let mut args = Args::new();
    for v in [ids, w, out] {
        args.add(v);
    }
    args.add(d as i32);
    let config = Config {
        grid: Dim3 {
            x: rows as u32,
            y: ((d / 8 + THREADS as usize - 1) / THREADS as usize) as u32,
            z: 1,
        },
        block: Dim3 { x: THREADS, y: 1, z: 1 },
        ..Config::default()
    };
    Ok(Some(Launch { config, args }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn affine4_and_bf16_shapes_and_launch_grids() {
        let l = affine4(0x1000, 0x2000, 0x3000, 0x4000, 0x5000, 3, 128)
            .unwrap()
            .unwrap();
        assert_eq!(l.config.grid, Dim3 { x: 3, y: 1, z: 1 });
        assert_eq!(l.config.block, Dim3 { x: 256, y: 1, z: 1 });
        assert_eq!(l.args.len(), 6);
        assert_eq!(l.args.integer(0), Some(0x1000));
        assert_eq!(l.args.integer(4), Some(0x5000));
        assert_eq!(l.args.integer(5), Some(128));

        let wide = affine4(0, 0, 0, 0, 0, 2, 64 * 257).unwrap().unwrap();
        assert_eq!(wide.config.grid, Dim3 { x: 2, y: 9, z: 1 });
        assert!(affine4(0, 0, 0, 0, 0, 1, 63).is_err());
        assert!(affine4(0, 0, 0, 0, 8, 1, 64).is_err());
        assert!(affine4(0, 0, 0, 0, 0, 0, 64).unwrap().is_none());

        let b = bf16(0x10, 0x20, 0x30, 2, 64).unwrap().unwrap();
        assert_eq!(b.config.grid, Dim3 { x: 2, y: 1, z: 1 });
        assert_eq!(b.args.len(), 4);
        assert_eq!(b.args.integer(3), Some(64));
        assert!(bf16(0x10, 8, 0x30, 1, 8).is_err());
        assert!(bf16(0x10, 0x20, 0x30, 0, 8).unwrap().is_none());
    }
}
