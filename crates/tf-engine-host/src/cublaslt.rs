#![allow(non_snake_case, non_upper_case_globals)]
//! cuBLASLt by dlopen, for the bf16 linears with a bias the served build runs through torch (nn.Linear's addmm: torch's
//! gemm_and_bias): the vision tower's patch embed, wqkv and wo, the aligner's two linears. torch hands cuBLASLt its
//! cuBLAS handle as the Lt handle, a 1 MiB workspace, COMPUTE_32F with fp32 scale, TRANSA T (TRANSB T for an input that
//! is a transposed view), EPILOGUE_BIAS with the bias pointer, alignment preferences of each pointer, and takes the
//! first heuristic result (the recording's cuBLASLt log, level 5); the same calls on the same library pick the same
//! kernel, so the bytes are torch's.
//! Mirrors `families/dsv41/cublaslt.zig`.

use std::ffi::{c_int, c_void, CString};
use std::fmt;
use std::ptr::null_mut;

use crate::cublas::Blas;
use crate::cuda_abi::Stream;

pub type Status = c_int;
type Ptr = *mut c_void;

const r_16bf: c_int = 14; // CUDA_R_16BF
const r_32f: c_int = 0; // CUDA_R_32F
const compute_32f: c_int = 68; // CUBLAS_COMPUTE_32F

const desc_transa: c_int = 3;
const desc_transb: c_int = 4;
const desc_epilogue: c_int = 7;
const desc_bias_pointer: c_int = 8;
const epilogue_bias: u32 = 4;

const pref_max_workspace: c_int = 1;
const pref_align_a: c_int = 5;
const pref_align_b: c_int = 6;
const pref_align_c: c_int = 7;
const pref_align_d: c_int = 8;

/// torch's cuBLASLt workspace for these calls (the log's workSpaceSizeInBytes).
pub const workspace_bytes: usize = 1 << 20;

/// cublasLtMatmulHeuristicResult_t: the algorithm (64 bytes), its workspace, status, waves, reserved words.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Heuristic {
    pub algo: [u64; 8],
    pub workspace: usize,
    pub state: c_int,
    pub waves: f32,
    pub reserved: [c_int; 4],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CublasLtError {
    LibraryUnavailable,
    MissingSymbol(String),
    CublasLtFailed(Status),
    NoAlgorithm,
}

impl fmt::Display for CublasLtError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CublasLtError::LibraryUnavailable => write!(f, "cuBLASLt library unavailable"),
            CublasLtError::MissingSymbol(name) => write!(f, "cuBLASLt symbol {name} missing"),
            CublasLtError::CublasLtFailed(s) => write!(f, "cuBLASLt status {s}"),
            CublasLtError::NoAlgorithm => write!(f, "cuBLASLt found no algorithm"),
        }
    }
}

impl std::error::Error for CublasLtError {}

/// The cublasLt entry points used here, each field its exported symbol name.
pub struct Api {
    pub cublasLtMatmulDescCreate: unsafe extern "C" fn(*mut Ptr, c_int, c_int) -> Status,
    pub cublasLtMatmulDescDestroy: unsafe extern "C" fn(Ptr) -> Status,
    pub cublasLtMatmulDescSetAttribute:
        unsafe extern "C" fn(Ptr, c_int, *const c_void, usize) -> Status,
    pub cublasLtMatrixLayoutCreate: unsafe extern "C" fn(*mut Ptr, c_int, u64, u64, i64) -> Status,
    pub cublasLtMatrixLayoutDestroy: unsafe extern "C" fn(Ptr) -> Status,
    pub cublasLtMatmulPreferenceCreate: unsafe extern "C" fn(*mut Ptr) -> Status,
    pub cublasLtMatmulPreferenceDestroy: unsafe extern "C" fn(Ptr) -> Status,
    pub cublasLtMatmulPreferenceSetAttribute:
        unsafe extern "C" fn(Ptr, c_int, *const c_void, usize) -> Status,
    #[allow(clippy::too_many_arguments)]
    pub cublasLtMatmulAlgoGetHeuristic: unsafe extern "C" fn(
        Ptr,
        Ptr,
        Ptr,
        Ptr,
        Ptr,
        Ptr,
        Ptr,
        c_int,
        *mut Heuristic,
        *mut c_int,
    ) -> Status,
    #[allow(clippy::too_many_arguments)]
    pub cublasLtMatmul: unsafe extern "C" fn(
        Ptr,
        Ptr,
        *const f32,
        u64,
        Ptr,
        u64,
        Ptr,
        *const f32,
        u64,
        Ptr,
        u64,
        Ptr,
        *const [u64; 8],
        u64,
        usize,
        Stream,
    ) -> Status,
}

fn symbol<F: Copy>(lib: *mut c_void, name: &str) -> Result<F, CublasLtError> {
    let cname = CString::new(name).map_err(|_| CublasLtError::MissingSymbol(name.to_string()))?;
    let p = unsafe { libc::dlsym(lib, cname.as_ptr()) };
    if p.is_null() {
        return Err(CublasLtError::MissingSymbol(name.to_string()));
    }
    assert_eq!(
        std::mem::size_of::<F>(),
        std::mem::size_of::<*mut c_void>()
    );
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, F>(&p) })
}

fn load_api(lib: *mut c_void) -> Result<Api, CublasLtError> {
    Ok(Api {
        cublasLtMatmulDescCreate: symbol(lib, "cublasLtMatmulDescCreate")?,
        cublasLtMatmulDescDestroy: symbol(lib, "cublasLtMatmulDescDestroy")?,
        cublasLtMatmulDescSetAttribute: symbol(lib, "cublasLtMatmulDescSetAttribute")?,
        cublasLtMatrixLayoutCreate: symbol(lib, "cublasLtMatrixLayoutCreate")?,
        cublasLtMatrixLayoutDestroy: symbol(lib, "cublasLtMatrixLayoutDestroy")?,
        cublasLtMatmulPreferenceCreate: symbol(lib, "cublasLtMatmulPreferenceCreate")?,
        cublasLtMatmulPreferenceDestroy: symbol(lib, "cublasLtMatmulPreferenceDestroy")?,
        cublasLtMatmulPreferenceSetAttribute: symbol(lib, "cublasLtMatmulPreferenceSetAttribute")?,
        cublasLtMatmulAlgoGetHeuristic: symbol(lib, "cublasLtMatmulAlgoGetHeuristic")?,
        cublasLtMatmul: symbol(lib, "cublasLtMatmul")?,
    })
}

/// torch's _getAlignment: the largest power of two up to 256 dividing the address (0 is 256-aligned).
pub fn alignment(p: u64) -> u32 {
    let mut a: u32 = 256;
    while p % a as u64 != 0 {
        a /= 2;
    }
    a
}

/// One matrix layout's cublasLtMatrixLayoutCreate arguments.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LayoutSpec {
    pub dtype: c_int,
    pub rows: u64,
    pub cols: u64,
    pub ld: i64,
}

/// The pure arguments of one linear_bias call: descriptor attributes, the three layouts and the preference settings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LinearBiasPlan {
    pub transa: c_int,
    pub transb: c_int,
    pub epilogue: u32,
    pub a: LayoutSpec,
    pub b: LayoutSpec,
    pub c: LayoutSpec,
    pub align_a: u32,
    pub align_b: u32,
    pub align_c: u32,
    pub align_d: u32,
    pub max_workspace: u64,
    pub matmul_workspace: u64,
}

impl LinearBiasPlan {
    /// nn.Linear of x bf16 and w bf16 [n, k] with bias b bf16 [n]: out bf16 [rows, n]. x is [rows, k] row-major
    /// (x_t false: B rows k, cols rows, ld k, TRANSB N) or a transposed view of a [k, rows] buffer (x_t true: B rows
    /// rows, cols k, ld rows, TRANSB T).
    pub fn new(
        x: u64,
        x_t: bool,
        w: u64,
        out: u64,
        rows: usize,
        k: usize,
        n: usize,
        workspace: u64,
    ) -> LinearBiasPlan {
        let transa = 1;
        let transb = if x_t { 1 } else { 0 };
        let a = LayoutSpec {
            dtype: r_16bf,
            rows: k as u64,
            cols: n as u64,
            ld: k as i64,
        };
        let b = if x_t {
            LayoutSpec {
                dtype: r_16bf,
                rows: rows as u64,
                cols: k as u64,
                ld: rows as i64,
            }
        } else {
            LayoutSpec {
                dtype: r_16bf,
                rows: k as u64,
                cols: rows as u64,
                ld: k as i64,
            }
        };
        let c = LayoutSpec {
            dtype: r_16bf,
            rows: n as u64,
            cols: rows as u64,
            ld: n as i64,
        };
        let aa = alignment(w);
        let ab = alignment(x);
        let ac = alignment(out);
        LinearBiasPlan {
            transa,
            transb,
            epilogue: epilogue_bias,
            a,
            b,
            c,
            align_a: aa,
            align_b: ab,
            align_c: ac,
            align_d: ac,
            max_workspace: workspace_bytes as u64,
            matmul_workspace: workspace,
        }
    }
}

/// A created cuBLASLt object destroyed when the guard drops, even on an error path.
struct Owned {
    destroy: unsafe extern "C" fn(Ptr) -> Status,
    ptr: Ptr,
}

impl Drop for Owned {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = (self.destroy)(self.ptr);
            }
        }
    }
}

pub struct Lt {
    lib: *mut c_void,
    api: Api,
    /// the cuBLAS handle, as torch passes it
    handle: Ptr,
    stream: Stream,
    workspace: u64,
}

impl Lt {
    /// The CUDA 13 soname first, then the unversioned link name. A missing symbol refuses the whole open without
    /// retrying the other soname.
    pub fn open(b: &Blas, stream: Stream, workspace: u64) -> Result<Lt, CublasLtError> {
        for path in ["libcublasLt.so.13", "libcublasLt.so"] {
            match Self::open_path(path, b.handle(), stream, workspace) {
                Ok(l) => return Ok(l),
                Err(CublasLtError::LibraryUnavailable) => continue,
                Err(e) => return Err(e),
            }
        }
        Err(CublasLtError::LibraryUnavailable)
    }

    fn open_path(
        path: &str,
        handle: Ptr,
        stream: Stream,
        workspace: u64,
    ) -> Result<Lt, CublasLtError> {
        let cpath = CString::new(path).map_err(|_| CublasLtError::LibraryUnavailable)?;
        let lib = unsafe { libc::dlopen(cpath.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
        if lib.is_null() {
            return Err(CublasLtError::LibraryUnavailable);
        }
        match load_api(lib) {
            Ok(api) => Ok(Lt {
                lib,
                api,
                handle,
                stream,
                workspace,
            }),
            Err(e) => {
                unsafe { libc::dlclose(lib) };
                Err(e)
            }
        }
    }

    /// Closes the library (Drop does the same, once).
    pub fn close(self) {
        drop(self);
    }

    fn check(s: Status) -> Result<(), CublasLtError> {
        if s == 0 {
            Ok(())
        } else {
            eprintln!("cuBLASLt status {s}");
            Err(CublasLtError::CublasLtFailed(s))
        }
    }

    /// torch's gemm_and_bias for a bf16 linear with bias, as the recording's cuBLASLt log shows it.
    #[allow(clippy::too_many_arguments)]
    pub fn linear_bias(
        &self,
        x: u64,
        x_t: bool,
        w: u64,
        b: u64,
        out: u64,
        rows: usize,
        k: usize,
        n: usize,
    ) -> Result<(), CublasLtError> {
        let a = &self.api;
        let plan = LinearBiasPlan::new(x, x_t, w, out, rows, k, n, self.workspace);

        let mut pref: Ptr = null_mut();
        Self::check(unsafe { (a.cublasLtMatmulPreferenceCreate)(&mut pref) })?;
        let _pref = Owned {
            destroy: a.cublasLtMatmulPreferenceDestroy,
            ptr: pref,
        };

        let mut desc: Ptr = null_mut();
        Self::check(unsafe { (a.cublasLtMatmulDescCreate)(&mut desc, compute_32f, r_32f) })?;
        let _desc = Owned {
            destroy: a.cublasLtMatmulDescDestroy,
            ptr: desc,
        };

        let ta: c_int = plan.transa;
        let tb: c_int = plan.transb;
        let ep: u32 = plan.epilogue;
        Self::check(unsafe {
            (a.cublasLtMatmulDescSetAttribute)(
                desc,
                desc_transa,
                &ta as *const c_int as *const c_void,
                4,
            )
        })?;
        Self::check(unsafe {
            (a.cublasLtMatmulDescSetAttribute)(
                desc,
                desc_transb,
                &tb as *const c_int as *const c_void,
                4,
            )
        })?;
        Self::check(unsafe {
            (a.cublasLtMatmulDescSetAttribute)(
                desc,
                desc_epilogue,
                &ep as *const u32 as *const c_void,
                4,
            )
        })?;
        Self::check(unsafe {
            (a.cublasLtMatmulDescSetAttribute)(
                desc,
                desc_bias_pointer,
                &b as *const u64 as *const c_void,
                8,
            )
        })?;

        fn layout(a: &Api, s: LayoutSpec) -> Result<Owned, CublasLtError> {
            let mut ptr: Ptr = null_mut();
            Lt::check(unsafe {
                (a.cublasLtMatrixLayoutCreate)(&mut ptr, s.dtype, s.rows, s.cols, s.ld)
            })?;
            Ok(Owned {
                destroy: a.cublasLtMatrixLayoutDestroy,
                ptr,
            })
        }

        let la = layout(a, plan.a)?;
        let lb = layout(a, plan.b)?;
        let lc = layout(a, plan.c)?;

        let ws: u64 = plan.max_workspace;
        Self::check(unsafe {
            (a.cublasLtMatmulPreferenceSetAttribute)(
                pref,
                pref_max_workspace,
                &ws as *const u64 as *const c_void,
                8,
            )
        })?;
        for (attr, value) in [
            (pref_align_a, plan.align_a),
            (pref_align_b, plan.align_b),
            (pref_align_c, plan.align_c),
            (pref_align_d, plan.align_d),
        ] {
            Self::check(unsafe {
                (a.cublasLtMatmulPreferenceSetAttribute)(
                    pref,
                    attr,
                    &value as *const u32 as *const c_void,
                    4,
                )
            })?;
        }

        let mut h = Heuristic::default();
        let mut got: c_int = 0;
        Self::check(unsafe {
            (a.cublasLtMatmulAlgoGetHeuristic)(
                self.handle,
                desc,
                la.ptr,
                lb.ptr,
                lc.ptr,
                lc.ptr,
                pref,
                1,
                &mut h,
                &mut got,
            )
        })?;
        if got == 0 {
            return Err(CublasLtError::NoAlgorithm);
        }
        let one: f32 = 1.0;
        let zero: f32 = 0.0;
        Self::check(unsafe {
            (a.cublasLtMatmul)(
                self.handle,
                desc,
                &one,
                w,
                la.ptr,
                x,
                lb.ptr,
                &zero,
                out,
                lc.ptr,
                out,
                lc.ptr,
                &h.algo,
                plan.matmul_workspace,
                workspace_bytes,
                self.stream,
            )
        })?;
        Ok(())
    }
}

impl Drop for Lt {
    fn drop(&mut self) {
        if !self.lib.is_null() {
            unsafe { libc::dlclose(self.lib) };
            self.lib = null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn heuristic_layout_matches_cublaslt() {
        assert_eq!(std::mem::size_of::<Heuristic>(), 96);
        assert_eq!(std::mem::offset_of!(Heuristic, algo), 0);
        assert_eq!(std::mem::offset_of!(Heuristic, workspace), 64);
        assert_eq!(std::mem::offset_of!(Heuristic, state), 72);
        assert_eq!(std::mem::offset_of!(Heuristic, waves), 76);
        assert_eq!(std::mem::offset_of!(Heuristic, reserved), 80);
    }

    #[test]
    fn alignment_is_the_largest_power_of_two_up_to_256_dividing_the_address() {
        assert_eq!(alignment(0), 256);
        assert_eq!(alignment(256), 256);
        assert_eq!(alignment(0x1000), 256);
        assert_eq!(alignment(0x180), 128);
        assert_eq!(alignment(128), 128);
        assert_eq!(alignment(64), 64);
        assert_eq!(alignment(32), 32);
        assert_eq!(alignment(2), 2);
        assert_eq!(alignment(1), 1);
        assert_eq!(alignment(3), 1);
        assert_eq!(alignment(0x101), 1);
    }

    #[test]
    fn missing_library_is_reported() {
        let e = Lt::open_path(
            "/nonexistent/libcublasLt.so.13",
            null_mut(),
            null_mut(),
            0,
        )
        .err()
        .unwrap();
        assert_eq!(e, CublasLtError::LibraryUnavailable);
        assert_eq!(e.to_string(), "cuBLASLt library unavailable");
        assert_eq!(
            CublasLtError::MissingSymbol("foo".to_string()).to_string(),
            "cuBLASLt symbol foo missing"
        );
        assert_eq!(
            CublasLtError::CublasLtFailed(3).to_string(),
            "cuBLASLt status 3"
        );
        assert_eq!(
            CublasLtError::NoAlgorithm.to_string(),
            "cuBLASLt found no algorithm"
        );
    }

    #[test]
    fn linear_bias_plan_carries_torch_s_layouts_and_preferences() {
        // x_t false: B [k, rows] row-major, ld k, TRANSB N
        let p = LinearBiasPlan::new(0x80, false, 0x40, 0x20, 17, 1024, 3072, 64);
        assert_eq!(p.transa, 1);
        assert_eq!(p.transb, 0);
        assert_eq!(p.epilogue, 4);
        assert_eq!(
            p.a,
            LayoutSpec {
                dtype: r_16bf,
                rows: 1024,
                cols: 3072,
                ld: 1024
            }
        );
        assert_eq!(
            p.b,
            LayoutSpec {
                dtype: r_16bf,
                rows: 1024,
                cols: 17,
                ld: 1024
            }
        );
        assert_eq!(
            p.c,
            LayoutSpec {
                dtype: r_16bf,
                rows: 3072,
                cols: 17,
                ld: 3072
            }
        );
        assert_eq!(p.align_a, alignment(0x40));
        assert_eq!(p.align_b, alignment(0x80));
        assert_eq!(p.align_c, alignment(0x20));
        assert_eq!(p.align_d, p.align_c);
        assert_eq!(p.max_workspace, 1 << 20);
        assert_eq!(p.matmul_workspace, 64);
        assert_eq!((p.align_a, p.align_b, p.align_c), (64, 128, 32));

        // x_t true: B [rows, k] row-major view of a [k, rows] buffer, ld rows, TRANSB T
        let p = LinearBiasPlan::new(0x80, true, 0x40, 0x20, 10, 9216, 5120, 0);
        assert_eq!(p.transb, 1);
        assert_eq!(
            p.b,
            LayoutSpec {
                dtype: r_16bf,
                rows: 10,
                cols: 9216,
                ld: 10
            }
        );
        assert_eq!(
            p.a,
            LayoutSpec {
                dtype: r_16bf,
                rows: 9216,
                cols: 5120,
                ld: 9216
            }
        );
        assert_eq!(
            p.c,
            LayoutSpec {
                dtype: r_16bf,
                rows: 5120,
                cols: 10,
                ld: 5120
            }
        );
    }
}
