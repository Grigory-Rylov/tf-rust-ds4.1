//! Vision towers' shared glue: pointwise/layernorm/bias launches, pixel unshuffle, casts, and full attention.
//! Mirrors the pure plans of `cuda/vit.zig`.

use crate::cuda_abi::Dim3;
use crate::cuda_launch::{Args, Config};

pub const THREADS: usize = 256;
/// The widest LayerNorm row: NT * MAXE.
pub const NORM_MOST: usize = 8 * THREADS;
pub const WORKSPACE_BYTES: usize = 32 << 20;

pub const LAYER_NORM_FN: &str = "tf_vit_layer_norm";
pub const POINTWISE_FN: &str = "tf_vit_pointwise";
pub const BIAS_FN: &str = "tf_vit_bias";
pub const UNSHUFFLE_FN: &str = "tf_vit_unshuffle";
pub const CAST_FN: &str = "tf_vit_cast";
pub const POSITION_ADD_FN: &str = "tf_vit_position_add";

/// What tf_vit_pointwise applies to a Linear's output: nothing, torch's tanh GELU, its exact (erf) GELU, or relu^2.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Act {
    None = 0,
    GeluTanh = 1,
    Gelu = 2,
    Relu2 = 3,
}

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum VitError {
    #[error("RowShape")]
    RowShape,
    #[error("UnsupportedShape")]
    UnsupportedShape,
}

pub struct Launch {
    pub function: &'static str,
    pub config: Config,
    pub args: Args,
}

fn blocks(n: usize, by: usize) -> usize {
    (n + by - 1) / by
}

fn go(function: &'static str, x: usize, y: usize, args: Args) -> Option<Launch> {
    if x == 0 || y == 0 {
        return None;
    }
    Some(Launch {
        function,
        config: Config {
            grid: Dim3 {
                x: x as u32,
                y: y as u32,
                z: 1,
            },
            block: Dim3 {
                x: THREADS as u32,
                y: 1,
                z: 1,
            },
            ..Config::default()
        },
        args,
    })
}

/// y = LayerNorm(x) * w + b over rows up to 2048 wide.
pub fn layer_norm(
    x: u64,
    w: u64,
    b: u64,
    y: u64,
    rows: usize,
    width: usize,
    eps: f32,
) -> Result<Option<Launch>, VitError> {
    if width > NORM_MOST {
        return Err(VitError::RowShape);
    }
    let mut args = Args::new();
    for p in [x, w, b, y] {
        args.add(p);
    }
    args.add(width as i32);
    args.add(eps);
    Ok(go(LAYER_NORM_FN, rows, 1, args))
}

/// o [count] = x (a Linear's bf16 output) through `act`, then plus r when given; x or r may be o.
pub fn pointwise(
    x: u64,
    r: Option<u64>,
    o: u64,
    count: usize,
    act: Act,
) -> Option<Launch> {
    let mut args = Args::new();
    for p in [x, r.unwrap_or(0), o] {
        args.add(p);
    }
    args.add(count as i64);
    args.add(act as i32);
    go(POINTWISE_FN, blocks(count, THREADS), 1, args)
}

/// o [rows, n] = bf16(acc + b), acc f32.
pub fn bias(acc: u64, b: u64, o: u64, rows: usize, n: usize) -> Option<Launch> {
    let mut args = Args::new();
    for p in [acc, b, o] {
        args.add(p);
    }
    args.add(n as i32);
    go(BIAS_FN, rows, blocks(n, THREADS), args)
}

/// y [h/2 * w/2, 4c] = the projector's pixel unshuffle of x [h * w, c], an even grid.
pub fn unshuffle(
    x: u64,
    y: u64,
    h: usize,
    w: usize,
    c: usize,
) -> Result<Option<Launch>, VitError> {
    if h % 2 != 0 || w % 2 != 0 {
        return Err(VitError::RowShape);
    }
    let mut args = Args::new();
    args.add(x);
    args.add(y);
    args.add(w as i32);
    args.add(c as i32);
    Ok(go(UNSHUFFLE_FN, h * w / 4, 1, args))
}

/// y [count] = bf16(x), x f32, rounded to nearest even.
pub fn cast(x: u64, y: u64, count: usize) -> Option<Launch> {
    let mut args = Args::new();
    args.add(x);
    args.add(y);
    args.add(count as i64);
    go(CAST_FN, blocks(count, THREADS), 1, args)
}

/// o [h * w, c] = bf16(x + bf16(the table [side * side, c] resized to the longer side's square, y < h, x < w)).
pub fn position_add(
    x: u64,
    table: u64,
    o: u64,
    h: usize,
    w: usize,
    side: usize,
    c: usize,
) -> Option<Launch> {
    let mut args = Args::new();
    for p in [x, table, o] {
        args.add(p);
    }
    for n in [w, h.max(w), side, c] {
        args.add(n as i32);
    }
    go(POSITION_ADD_FN, h * w, 1, args)
}

/// prefill_attention.cu's full_kernel<D, WARPS, slots>, or vision_kernel<D, WARPS> without slots: 16 rows a warp.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Full {
    pub dim: usize,
    pub warps: u32,
    pub slots: u32,
}

impl Full {
    pub fn symbol(&self) -> String {
        let p = "_ZN20tf_prefill_attention";
        let t = "EEEvPK13__nv_bfloat16PS1_iif";
        if self.slots == 0 {
            format!("{p}13vision_kernelILi{}ELi{}{t}", self.dim, self.warps)
        } else {
            format!(
                "{p}11full_kernelILi{}ELi{}ELi{}{t}",
                self.dim, self.warps, self.slots
            )
        }
    }

    pub fn rows(&self) -> usize {
        16 * self.warps as usize
    }

    pub fn smem(&self) -> u32 {
        if self.slots == 0 {
            (2 * 2 * 64 * (self.dim / 8 + 1) * 16) as u32
        } else {
            self.slots * 32 * 16 * 16
        }
    }
}

/// A tower's attention by head dim: SigLIP2's 72, and RADIO's 80 (full_kernel's bits in one barrier a tile).
pub const FULLS: [Full; 2] = [
    Full {
        dim: 72,
        warps: 8,
        slots: 8,
    },
    Full {
        dim: 80,
        warps: 8,
        slots: 0,
    },
];

/// The mangled entry symbols of `FULLS`, in the same order.
pub const FULL_SYMBOLS: [&str; 2] = [
    "_ZN20tf_prefill_attention11full_kernelILi72ELi8ELi8EEEvPK13__nv_bfloat16PS1_iif",
    "_ZN20tf_prefill_attention13vision_kernelILi80ELi8EEEvPK13__nv_bfloat16PS1_iif",
];

/// Every row of a picture over every key (no mask), a block a head and 128 rows.
pub fn attention(
    qkv: u64,
    out: u64,
    rows: usize,
    heads: usize,
    dim: usize,
    scale: f32,
) -> Result<Option<Launch>, VitError> {
    let (i, f) = FULLS
        .iter()
        .enumerate()
        .find(|(_, f)| f.dim == dim)
        .map(|(i, f)| (i, *f))
        .ok_or(VitError::UnsupportedShape)?;
    if rows == 0 {
        return Ok(None);
    }
    let mut args = Args::new();
    args.add(qkv);
    args.add(out);
    args.add(rows as i32);
    args.add(heads as i32);
    args.add(scale);
    Ok(Some(Launch {
        function: FULL_SYMBOLS[i],
        config: Config {
            grid: Dim3 {
                x: blocks(rows, f.rows()) as u32,
                y: heads as u32,
                z: 1,
            },
            block: Dim3 {
                x: 32 * f.warps,
                y: 1,
                z: 1,
            },
            shared: f.smem(),
            ..Config::default()
        },
        args,
    }))
}

/// cvt.rn.bf16.f32 of a finite value.
pub fn bf16(x: f32) -> u16 {
    let u = x.to_bits();
    ((u + 0x7fff + ((u >> 16) & 1)) >> 16) as u16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_rounds_to_nearest_even() {
        assert_eq!(bf16(1.0), 0x3f80);
        assert_eq!(bf16(f32::from_bits(0x3f808000)), 0x3f80);
        assert_eq!(bf16(f32::from_bits(0x3f818000)), 0x3f82);
        assert_eq!(bf16(f32::from_bits(0x3f808001)), 0x3f81);
    }

    #[test]
    fn vit_plans_follow_the_reference_grids_and_arguments() {
        assert!(matches!(
            layer_norm(0, 0, 0, 0, 1, NORM_MOST + 1, 1e-5),
            Err(VitError::RowShape)
        ));
        let ln = layer_norm(1, 2, 3, 4, 8, 768, 1e-5).unwrap().unwrap();
        assert_eq!(ln.function, LAYER_NORM_FN);
        assert_eq!(ln.config.grid, Dim3 { x: 8, y: 1, z: 1 });
        assert_eq!(ln.config.block.x, 256);
        assert_eq!(ln.args.len(), 6);
        assert_eq!(ln.args.integer(4), Some(768));

        let p = pointwise(1, None, 2, 513, Act::GeluTanh).unwrap();
        assert_eq!(p.config.grid, Dim3 { x: 3, y: 1, z: 1 });
        assert_eq!(p.args.integer(1), Some(0));
        assert_eq!(p.args.integer(3), Some(513));
        assert_eq!(p.args.integer(4), Some(1));
        assert!(pointwise(0, None, 0, 0, Act::None).is_none());

        assert!(bias(1, 2, 3, 7, 0).is_none());
        let b = bias(1, 2, 3, 7, 513).unwrap();
        assert_eq!(b.config.grid, Dim3 { x: 7, y: 3, z: 1 });
        assert_eq!(b.args.integer(3), Some(513));

        assert!(matches!(
            unshuffle(0, 0, 3, 4, 8),
            Err(VitError::RowShape)
        ));
        let u = unshuffle(1, 2, 16, 16, 32).unwrap().unwrap();
        assert_eq!(u.config.grid, Dim3 { x: 64, y: 1, z: 1 });
        assert_eq!(u.args.integer(2), Some(16));
        assert_eq!(u.args.integer(3), Some(32));

        let c = cast(1, 2, 257).unwrap();
        assert_eq!(c.config.grid.x, 2);
        assert_eq!(c.args.integer(2), Some(257));

        let pos = position_add(1, 2, 3, 16, 16, 27, 768).unwrap();
        assert_eq!(pos.config.grid, Dim3 { x: 256, y: 1, z: 1 });
        assert_eq!(pos.args.integer(3), Some(16));
        assert_eq!(pos.args.integer(4), Some(16));
        assert_eq!(pos.args.integer(5), Some(27));
        assert_eq!(pos.args.integer(6), Some(768));
    }

    #[test]
    fn attention_symbols_and_geometry_match_prefill_attention() {
        let siglip = FULLS[0];
        assert_eq!(FULL_SYMBOLS[0], siglip.symbol());
        assert_eq!(
            siglip.symbol(),
            "_ZN20tf_prefill_attention11full_kernelILi72ELi8ELi8EEEvPK13__nv_bfloat16PS1_iif"
        );
        assert_eq!(siglip.rows(), 128);
        assert_eq!(siglip.smem(), 8 * 32 * 16 * 16);

        let radio = FULLS[1];
        assert_eq!(FULL_SYMBOLS[1], radio.symbol());
        assert_eq!(
            radio.symbol(),
            "_ZN20tf_prefill_attention13vision_kernelILi80ELi8EEEvPK13__nv_bfloat16PS1_iif"
        );
        assert_eq!(radio.rows(), 128);
        assert_eq!(radio.smem(), 2 * 2 * 64 * (80 / 8 + 1) * 16);

        let a = attention(1, 2, 257, 12, 72, 0.25).unwrap().unwrap();
        assert_eq!(a.function, siglip.symbol());
        assert_eq!(a.config.grid, Dim3 { x: 3, y: 12, z: 1 });
        assert_eq!(a.config.block.x, 256);
        assert_eq!(a.config.shared, siglip.smem());
        assert_eq!(a.args.integer(2), Some(257));
        assert_eq!(a.args.integer(3), Some(12));
        assert!(attention(1, 2, 257, 12, 64, 0.25).is_err());
        assert!(attention(1, 2, 0, 12, 72, 0.25).unwrap().is_none());
    }
}
