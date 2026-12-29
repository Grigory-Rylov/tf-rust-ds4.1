//! Pure Triton launch plans from the captured AOT set.
//! Mirrors the launch wrappers in `tri.zig`: same grid, arguments, constexprs and PDL.

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::aot_key::{self, Arg, Const};

/// kernels.decode_rows(): the most rows a call takes the row-invariant decode kernels with now (16 unless a
/// concurrent round raises it, as Zig's mutable `tri.decode_rows`).
pub const DECODE_ROWS_DEFAULT: usize = 16;
static DECODE_ROWS: AtomicUsize = AtomicUsize::new(DECODE_ROWS_DEFAULT);

pub fn decode_rows() -> usize {
    DECODE_ROWS.load(Ordering::Relaxed)
}

pub fn set_decode_rows(rows: usize) {
    DECODE_ROWS.store(rows, Ordering::Relaxed);
}

/// A planned Triton launch: function name, grid, arguments and constexprs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TritonLaunch {
    pub name: String,
    pub grid: [u32; 3],
    pub args: Vec<Arg>,
    pub consts: Vec<Const>,
}

/// The launch context: whether kernels are launched as programmatic dependent launches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tri {
    pub pdl: bool,
}

impl Default for Tri {
    fn default() -> Self {
        Self { pdl: true }
    }
}

impl Tri {
    /// The PDL constexpr a wrapper passes when its kernel takes one.
    pub fn pdl_const(&self) -> Const {
        aot_key::ci("PDL", self.pdl as i64)
    }

    /// Record a launch with the given name, grid, arguments and constexprs.
    pub fn run(
        &self,
        name: &str,
        grid: [u32; 3],
        args: Vec<Arg>,
        consts: Vec<Const>,
    ) -> TritonLaunch {
        TritonLaunch {
            name: name.to_string(),
            grid,
            args,
            consts,
        }
    }
}

pub fn u(x: usize) -> u32 {
    u32::try_from(x).expect("launch grid dimension exceeds u32")
}

/// Checked scalar argument conversion: a value beyond i32 traps instead of wrapping.
pub fn as_i32(x: usize) -> i32 {
    i32::try_from(x).expect("launch scalar exceeds i32")
}

pub fn cdiv(a: usize, b: usize) -> u32 {
    u(a.div_ceil(b))
}

pub fn pow2(n: usize) -> usize {
    n.max(1).next_power_of_two()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arithmetic_and_defaults() {
        assert_eq!(u(7), 7);
        assert_eq!(cdiv(0, 32), 0);
        assert_eq!(cdiv(1, 32), 1);
        assert_eq!(cdiv(32, 32), 1);
        assert_eq!(cdiv(33, 32), 2);
        assert_eq!(pow2(0), 1);
        assert_eq!(pow2(1), 1);
        assert_eq!(pow2(3), 4);
        assert_eq!(pow2(8), 8);
        let t = Tri::default();
        assert!(t.pdl);
        assert_eq!(decode_rows(), DECODE_ROWS_DEFAULT);
        assert_eq!(t.pdl_const(), aot_key::ci("PDL", 1));
        let off = Tri { pdl: false };
        assert_eq!(off.pdl_const(), aot_key::ci("PDL", 0));
        let l = t.run("k", [1, 2, 3], vec![aot_key::int("n", 4)], vec![off.pdl_const()]);
        assert_eq!(l.name, "k");
        assert_eq!(l.grid, [1, 2, 3]);
        assert_eq!(l.args, vec![aot_key::int("n", 4)]);
        assert_eq!(l.consts, vec![aot_key::ci("PDL", 0)]);
    }
}
