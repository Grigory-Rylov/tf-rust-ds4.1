//! Pure host plans of the vision tower and aligner (`vit.zig`'s Tower.encode / span_rows): the span's token rows,
//! scratch layout, and the span kernel's launch plan.
//!
//! Ported from `families/dsv41/vit.zig`.

use crate::cuda_abi::Dim3;
use crate::cuda_launch::{Args, Config, LaunchPlan};
use crate::picture::TokenType;

pub const DIM: usize = 1024;
pub const HEADS: usize = 16;
pub const LAYERS: usize = 32;
pub const INTER: usize = 2816;
pub const PATCH_IN: usize = 3 * 14 * 14;
pub const MODEL_DIM: usize = 5120;
pub const UNFOLD_DIM: usize = DIM * 9;
pub const EPS: f32 = 1e-6;
pub const THETA: f32 = 10000.0;
pub const SPAN_SYMBOL: &str = "tf_ds_vspan_kernel";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VitError {
    EmptySpan,
    SpanTooLong,
    Overflow,
}

impl std::fmt::Display for VitError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            VitError::EmptySpan => f.write_str("vit: empty image span"),
            VitError::SpanTooLong => f.write_str("vit: image span exceeds 4096 tokens"),
            VitError::Overflow => f.write_str("vit: shape overflows the kernel's 32-bit fields"),
        }
    }
}

impl std::error::Error for VitError {}

/// Blocks of `threads` for `count` items: ceil, and 0 for 0.
pub fn blocks_for(count: usize, threads: usize) -> u32 {
    assert!(threads > 0);
    count.div_ceil(threads) as u32
}

/// Each span token's aligner row: the running image index for IMAGE tokens, 0 otherwise.
pub fn span_row_of(types: &[TokenType]) -> Vec<i32> {
    let mut row_of = Vec::with_capacity(types.len());
    let mut r = 0i32;
    for &ty in types {
        row_of.push(if ty == TokenType::Image {
            let at = r;
            r += 1;
            at
        } else {
            0
        });
    }
    row_of
}

/// The span's scratch layout: the types (u8) at 0, each token's aligner row (i32) 256-byte aligned after them,
/// and the total bytes.
pub fn span_scratch(t: usize) -> (usize, usize, usize) {
    let types_at = 0;
    let rows_at = t.div_ceil(256) * 256;
    let total = rows_at + t * 4;
    (types_at, rows_at, total)
}

/// Tower.span_rows: the image span's rows bf16 [t, model_dim] into `out`, the delimiters' learned embeddings
/// around the aligner's rows at `rows`.
pub fn span_rows_plan(
    types_at: u64,
    rows: u64,
    image_start: u64,
    image_newline: u64,
    image_end: u64,
    out: u64,
    t: usize,
    model_dim: usize,
    rows_at: u64,
) -> Result<LaunchPlan, VitError> {
    if t == 0 {
        return Err(VitError::EmptySpan);
    }
    if t > crate::vision_plan::MAX_SPAN {
        return Err(VitError::SpanTooLong);
    }
    let count = t.checked_mul(model_dim).ok_or(VitError::Overflow)?;
    if count > u32::MAX as usize * 256 {
        return Err(VitError::Overflow);
    }
    if model_dim > i32::MAX as usize || t > i32::MAX as usize {
        return Err(VitError::Overflow);
    }
    let mut args = Args::new();
    for p in [
        types_at,
        rows,
        image_start,
        image_newline,
        image_end,
        out,
    ] {
        args.add(p);
    }
    args.add(t as i32);
    args.add(model_dim as i32);
    args.add(rows_at);
    Ok(LaunchPlan::new(
        SPAN_SYMBOL,
        Config {
            grid: Dim3 {
                x: blocks_for(count, 256),
                y: 1,
                z: 1,
            },
            block: Dim3 {
                x: 256,
                y: 1,
                z: 1,
            },
            ..Config::default()
        },
        args,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constants_match_the_reference() {
        assert_eq!(DIM, 1024);
        assert_eq!(HEADS, 16);
        assert_eq!(LAYERS, 32);
        assert_eq!(INTER, 2816);
        assert_eq!(PATCH_IN, 588);
        assert_eq!(MODEL_DIM, 5120);
        assert_eq!(UNFOLD_DIM, 9216);
        assert_eq!(EPS, 1e-6);
        assert_eq!(THETA, 10000.0);
        assert_eq!(SPAN_SYMBOL, "tf_ds_vspan_kernel");
    }

    #[test]
    fn blocks_for_rounds_up_and_zero_is_zero() {
        assert_eq!(blocks_for(0, 256), 0);
        assert_eq!(blocks_for(1, 256), 1);
        assert_eq!(blocks_for(256, 256), 1);
        assert_eq!(blocks_for(257, 256), 2);
        assert_eq!(blocks_for(1024, 64), 16);
        assert_eq!(blocks_for(1025, 64), 17);
    }

    #[test]
    fn span_row_of_counts_only_image_tokens() {
        use TokenType::*;
        let types = [Start, Image, Image, Newline, Image, Newline, End];
        assert_eq!(span_row_of(&types), vec![0, 0, 1, 0, 2, 0, 0]);
        assert_eq!(span_row_of(&[]), Vec::<i32>::new());
        assert_eq!(span_row_of(&[Start, End]), vec![0, 0]);
    }

    #[test]
    fn span_scratch_aligns_rows_to_256() {
        assert_eq!(span_scratch(0), (0, 0, 0));
        assert_eq!(span_scratch(1), (0, 256, 260));
        assert_eq!(span_scratch(255), (0, 256, 1276));
        assert_eq!(span_scratch(256), (0, 256, 1280));
        assert_eq!(span_scratch(257), (0, 512, 1540));
        assert_eq!(span_scratch(4096), (0, 4096, 4096 + 4096 * 4));
    }

    #[test]
    fn span_plan_grid_and_args() {
        let plan = span_rows_plan(0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 3, MODEL_DIM, 0x70)
            .unwrap();
        assert_eq!(plan.function, SPAN_SYMBOL);
        assert_eq!(
            plan.config.grid,
            Dim3 {
                x: blocks_for(3 * MODEL_DIM, 256),
                y: 1,
                z: 1
            }
        );
        assert_eq!(plan.config.block, Dim3 { x: 256, y: 1, z: 1 });
        assert_eq!(plan.config.shared, 0);
        assert_eq!(plan.args.len(), 9);
        for (i, expect) in [0x10u64, 0x20, 0x30, 0x40, 0x50, 0x60]
            .into_iter()
            .enumerate()
        {
            assert_eq!(plan.args.integer(i), Some(expect));
        }
        assert_eq!(plan.args.integer(6), Some(3));
        assert_eq!(plan.args.integer(7), Some(MODEL_DIM as u64));
        assert_eq!(plan.args.integer(8), Some(0x70));
    }

    #[test]
    fn span_plan_rejects_empty_and_too_long() {
        assert!(matches!(
            span_rows_plan(0, 0, 0, 0, 0, 0, 0, MODEL_DIM, 0),
            Err(VitError::EmptySpan)
        ));
        assert!(matches!(
            span_rows_plan(0, 0, 0, 0, 0, 0, 4097, MODEL_DIM, 0),
            Err(VitError::SpanTooLong)
        ));
        assert_eq!(
            span_rows_plan(0, 0, 0, 0, 0, 0, 4096, MODEL_DIM, 0)
                .unwrap()
                .config
                .grid
                .x,
            blocks_for(4096 * MODEL_DIM, 256)
        );
    }
}
