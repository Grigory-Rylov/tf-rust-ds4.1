#![allow(non_snake_case, non_upper_case_globals)]
//! cuBLAS (not Lt) by dlopen, for the fp32 GEMMs the served build runs through torch.matmul: the MoE gate's logits and
//! the indexer's weights of prompt chunks, the DSpark confidence head. torch calls cublasSgemm_v2 on one handle with
//! CUBLAS_DEFAULT_MATH and a 32 MiB workspace (the recording's cuBLAS log); the same call on the same library picks the
//! same algorithm.
//! Mirrors `families/dsv41/cublas.zig`.

use std::ffi::{c_int, c_void, CString};
use std::fmt;
use std::ptr::null_mut;

use crate::cuda_abi::Stream;

pub type Status = c_int;
pub type Handle = *mut c_void;
pub type D = u64;

/// cublasOperation_t.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Op {
    N = 0,
    T = 1,
}

/// CUBLAS_DEFAULT_MATH: torch's handle setting.
pub const default_math: c_int = 0;

/// torch's default cuBLAS workspace on this GPU (the recorded cublasSetWorkspace_v2 size).
pub const workspace_bytes: usize = 32 << 20;

/// cudaDataType_t: CUDA_R_16BF.
pub const CUDA_R_16BF: c_int = 14;
/// cublasComputeType_t: COMPUTE_32F.
pub const COMPUTE_32F: c_int = 68;
/// cublasGemmAlgo_t: CUBLAS_GEMM_DEFAULT_TENSOR_OP.
pub const GEMM_DEFAULT_TENSOR_OP: c_int = 99;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CublasError {
    LibraryUnavailable,
    MissingSymbol(String),
    CublasFailed(Status),
}

impl fmt::Display for CublasError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CublasError::LibraryUnavailable => write!(f, "cuBLAS library unavailable"),
            CublasError::MissingSymbol(name) => write!(f, "cuBLAS symbol {name} missing"),
            CublasError::CublasFailed(s) => write!(f, "cuBLAS status {s}"),
        }
    }
}

impl std::error::Error for CublasError {}

type FnCreate = unsafe extern "C" fn(*mut Handle) -> Status;
type FnDestroy = unsafe extern "C" fn(Handle) -> Status;
type FnSetStream = unsafe extern "C" fn(Handle, Stream) -> Status;
type FnSetWorkspace = unsafe extern "C" fn(Handle, D, usize) -> Status;
type FnSetMathMode = unsafe extern "C" fn(Handle, c_int) -> Status;
type FnSgemm = unsafe extern "C" fn(
    Handle,
    Op,
    Op,
    c_int,
    c_int,
    c_int,
    *const f32,
    D,
    c_int,
    D,
    c_int,
    *const f32,
    D,
    c_int,
) -> Status;
type FnGemmEx = unsafe extern "C" fn(
    Handle,
    Op,
    Op,
    c_int,
    c_int,
    c_int,
    *const c_void,
    D,
    c_int,
    c_int,
    D,
    c_int,
    c_int,
    *const c_void,
    D,
    c_int,
    c_int,
    c_int,
    c_int,
) -> Status;

pub struct Api {
    pub cublasCreate_v2: FnCreate,
    pub cublasDestroy_v2: FnDestroy,
    pub cublasSetStream_v2: FnSetStream,
    pub cublasSetWorkspace_v2: FnSetWorkspace,
    pub cublasSetMathMode: FnSetMathMode,
    pub cublasSgemm_v2: FnSgemm,
    pub cublasGemmEx: FnGemmEx,
}

fn symbol<F: Copy>(lib: *mut c_void, name: &str) -> Result<F, CublasError> {
    let cname = CString::new(name).map_err(|_| CublasError::MissingSymbol(name.to_string()))?;
    let p = unsafe { libc::dlsym(lib, cname.as_ptr()) };
    if p.is_null() {
        return Err(CublasError::MissingSymbol(name.to_string()));
    }
    assert_eq!(
        std::mem::size_of::<F>(),
        std::mem::size_of::<*mut c_void>()
    );
    Ok(unsafe { std::mem::transmute_copy::<*mut c_void, F>(&p) })
}

fn load_api(lib: *mut c_void) -> Result<Api, CublasError> {
    Ok(Api {
        cublasCreate_v2: symbol(lib, "cublasCreate_v2")?,
        cublasDestroy_v2: symbol(lib, "cublasDestroy_v2")?,
        cublasSetStream_v2: symbol(lib, "cublasSetStream_v2")?,
        cublasSetWorkspace_v2: symbol(lib, "cublasSetWorkspace_v2")?,
        cublasSetMathMode: symbol(lib, "cublasSetMathMode")?,
        cublasSgemm_v2: symbol(lib, "cublasSgemm_v2")?,
        cublasGemmEx: symbol(lib, "cublasGemmEx")?,
    })
}

fn dim(x: usize) -> c_int {
    c_int::try_from(x).expect("cuBLAS dimension exceeds i32")
}

/// The exact arguments of one cublasGemmEx call (alpha and beta are f32 values passed by address).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GemmExArgs {
    pub transa: Op,
    pub transb: Op,
    pub m: c_int,
    pub n: c_int,
    pub k: c_int,
    pub alpha: f32,
    pub a: D,
    pub a_type: c_int,
    pub lda: c_int,
    pub b: D,
    pub b_type: c_int,
    pub ldb: c_int,
    pub beta: f32,
    pub c: D,
    pub c_type: c_int,
    pub ldc: c_int,
    pub compute_type: c_int,
    pub algo: c_int,
}

impl GemmExArgs {
    /// nn.Linear without a bias of x bf16 [rows, k] and w bf16 [n, k]: out bf16 [rows, n], as torch issues it
    /// (cublasGemmEx: transa T, transb N, m = n, n = rows, lda = ldb = k, ldc = n, fp32 alpha 1 and beta 0, bf16
    /// operands, COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP; the recording's cuBLAS log for the vision MLP).
    pub fn linear_bf16(x: u64, w: u64, out: u64, rows: usize, k: usize, n: usize) -> GemmExArgs {
        GemmExArgs {
            transa: Op::T,
            transb: Op::N,
            m: dim(n),
            n: dim(rows),
            k: dim(k),
            alpha: 1.0,
            a: w,
            a_type: CUDA_R_16BF,
            lda: dim(k),
            b: x,
            b_type: CUDA_R_16BF,
            ldb: dim(k),
            beta: 0.0,
            c: out,
            c_type: CUDA_R_16BF,
            ldc: dim(n),
            compute_type: COMPUTE_32F,
            algo: GEMM_DEFAULT_TENSOR_OP,
        }
    }

    /// The raw entry point with alpha and beta in caller locals, as the C API takes them by address.
    unsafe fn call(&self, f: FnGemmEx, handle: Handle) -> Status {
        let alpha: f32 = self.alpha;
        let beta: f32 = self.beta;
        f(
            handle,
            self.transa,
            self.transb,
            self.m,
            self.n,
            self.k,
            &alpha as *const f32 as *const c_void,
            self.a,
            self.a_type,
            self.lda,
            self.b,
            self.b_type,
            self.ldb,
            &beta as *const f32 as *const c_void,
            self.c,
            self.c_type,
            self.ldc,
            self.compute_type,
            self.algo,
        )
    }
}

/// The exact arguments of one cublasSgemm_v2 call (alpha and beta are f32 values passed by address).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GemmArgs {
    pub transa: Op,
    pub transb: Op,
    pub m: c_int,
    pub n: c_int,
    pub k: c_int,
    pub alpha: f32,
    pub a: D,
    pub lda: c_int,
    pub b: D,
    pub ldb: c_int,
    pub beta: f32,
    pub c: D,
    pub ldc: c_int,
}

impl GemmArgs {
    /// torch.matmul of x [rows, k] fp32 (row-major) and w [n, k] fp32 transposed: out [rows, n] fp32, as torch issues
    /// it (column-major C^T = W x^T: transa T, transb N, m = n, n = rows, lda = ldb = k, ldc = n, alpha 1, beta 0).
    pub fn xw_t(x: u64, w: u64, out: u64, rows: usize, k: usize, n: usize) -> GemmArgs {
        GemmArgs {
            transa: Op::T,
            transb: Op::N,
            m: dim(n),
            n: dim(rows),
            k: dim(k),
            alpha: 1.0,
            a: w,
            lda: dim(k),
            b: x,
            ldb: dim(k),
            beta: 0.0,
            c: out,
            ldc: dim(n),
        }
    }

    /// xw_t in row blocks of `step` rows (the last block takes the rest): cuBLAS picks its algorithm (tiles, split-K)
    /// from the shape, so a pass longer than `step` gives each row the bits of the `step`-row call a `step`-row pass
    /// makes.
    pub fn xw_t_rows(
        x: u64,
        w: u64,
        out: u64,
        rows: usize,
        k: usize,
        n: usize,
        step: usize,
    ) -> Vec<GemmArgs> {
        assert!(step > 0, "step must be positive");
        let mut blocks = Vec::new();
        let mut at = 0usize;
        while at < rows {
            let r = step.min(rows - at);
            blocks.push(GemmArgs::xw_t(
                x + (at * k * 4) as u64,
                w,
                out + (at * n * 4) as u64,
                r,
                k,
                n,
            ));
            at += step;
        }
        blocks
    }

    /// torch.matmul of x [rows, k] fp32 (row-major) and v [1, k] fp32 transposed (the DSpark confidence head): out
    /// [rows] fp32. A [k, 1] column is contiguous by torch's rules (a size-1 dimension's stride is not checked), so
    /// torch issues C^T = v^T x^T untransposed: transa N, transb N, m = 1, n = rows, lda = 1, ldb = k, ldc = 1 (cuBLAS
    /// runs it as a batched dot product).
    pub fn xv(x: u64, v: u64, out: u64, rows: usize, k: usize) -> GemmArgs {
        GemmArgs {
            transa: Op::N,
            transb: Op::N,
            m: 1,
            n: dim(rows),
            k: dim(k),
            alpha: 1.0,
            a: v,
            lda: 1,
            b: x,
            ldb: dim(k),
            beta: 0.0,
            c: out,
            ldc: 1,
        }
    }

    /// The raw entry point with alpha and beta in caller locals, as the C API takes them by address.
    unsafe fn call(&self, f: FnSgemm, handle: Handle) -> Status {
        let alpha: f32 = self.alpha;
        let beta: f32 = self.beta;
        f(
            handle,
            self.transa,
            self.transb,
            self.m,
            self.n,
            self.k,
            &alpha,
            self.a,
            self.lda,
            self.b,
            self.ldb,
            &beta,
            self.c,
            self.ldc,
        )
    }
}

/// One handle bound to a stream, with torch's workspace size and math mode.
pub struct Blas {
    lib: *mut c_void,
    api: Api,
    handle: Handle,
}

impl Blas {
    /// torch's default cuBLAS workspace on this GPU (the recorded cublasSetWorkspace_v2 size).
    pub const workspace_bytes: usize = workspace_bytes;

    /// The raw cuBLAS handle (cuBLASLt uses it as its own handle, as torch does).
    pub fn handle(&self) -> Handle {
        self.handle
    }

    /// The CUDA 13 soname first, then the unversioned link name.
    pub fn open(stream: Stream, workspace: u64) -> Result<Blas, CublasError> {
        for path in ["libcublas.so.13", "libcublas.so"] {
            match Self::open_path(path, stream, workspace) {
                Ok(b) => return Ok(b),
                Err(CublasError::LibraryUnavailable) => continue,
                Err(e) => return Err(e),
            }
        }
        Err(CublasError::LibraryUnavailable)
    }

    pub fn open_path(path: &str, stream: Stream, workspace: u64) -> Result<Blas, CublasError> {
        let cpath = CString::new(path).map_err(|_| CublasError::LibraryUnavailable)?;
        let lib = unsafe { libc::dlopen(cpath.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
        if lib.is_null() {
            return Err(CublasError::LibraryUnavailable);
        }
        let api = match load_api(lib) {
            Ok(api) => api,
            Err(e) => {
                unsafe { libc::dlclose(lib) };
                return Err(e);
            }
        };
        let mut b = Blas {
            lib,
            api,
            handle: null_mut(),
        };
        let create = b.api.cublasCreate_v2;
        let r = unsafe { create(&mut b.handle) };
        b.check(r)?;
        let set_stream = b.api.cublasSetStream_v2;
        let r = unsafe { set_stream(b.handle, stream) };
        b.check(r)?;
        let set_workspace = b.api.cublasSetWorkspace_v2;
        let r = unsafe { set_workspace(b.handle, workspace, workspace_bytes) };
        b.check(r)?;
        let set_math = b.api.cublasSetMathMode;
        let r = unsafe { set_math(b.handle, default_math) };
        b.check(r)?;
        Ok(b)
    }

    /// Destroys the handle and closes the library (Drop does the same, once).
    pub fn close(self) {
        drop(self);
    }

    fn check(&self, s: Status) -> Result<(), CublasError> {
        if s == 0 {
            Ok(())
        } else {
            eprintln!("cuBLAS status {s}");
            Err(CublasError::CublasFailed(s))
        }
    }

    /// nn.Linear without a bias of x bf16 [rows, k] and w bf16 [n, k]: out bf16 [rows, n], as torch issues it
    /// (cublasGemmEx: transa T, transb N, m = n, n = rows, lda = ldb = k, ldc = n, fp32 alpha 1 and beta 0, bf16
    /// operands, COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP; the recording's cuBLAS log for the vision MLP).
    pub fn linear_bf16(
        &self,
        x: u64,
        w: u64,
        out: u64,
        rows: usize,
        k: usize,
        n: usize,
    ) -> Result<(), CublasError> {
        let args = GemmExArgs::linear_bf16(x, w, out, rows, k, n);
        self.check(unsafe { args.call(self.api.cublasGemmEx, self.handle) })
    }

    /// torch.matmul of x [rows, k] fp32 (row-major) and w [n, k] fp32 transposed: out [rows, n] fp32, as torch issues
    /// it (column-major C^T = W x^T: transa T, transb N, m = n, n = rows, lda = ldb = k, ldc = n, alpha 1, beta 0).
    pub fn xw_t(
        &self,
        x: u64,
        w: u64,
        out: u64,
        rows: usize,
        k: usize,
        n: usize,
    ) -> Result<(), CublasError> {
        let args = GemmArgs::xw_t(x, w, out, rows, k, n);
        self.check(unsafe { args.call(self.api.cublasSgemm_v2, self.handle) })
    }

    /// xw_t in row blocks of `step` rows (the last block takes the rest): cuBLAS picks its algorithm (tiles, split-K)
    /// from the shape, so a pass longer than `step` gives each row the bits of the `step`-row call a `step`-row pass
    /// makes.
    pub fn xw_t_rows(
        &self,
        x: u64,
        w: u64,
        out: u64,
        rows: usize,
        k: usize,
        n: usize,
        step: usize,
    ) -> Result<(), CublasError> {
        for args in GemmArgs::xw_t_rows(x, w, out, rows, k, n, step) {
            self.check(unsafe { args.call(self.api.cublasSgemm_v2, self.handle) })?;
        }
        Ok(())
    }

    /// torch.matmul of x [rows, k] fp32 (row-major) and v [1, k] fp32 transposed (the DSpark confidence head): out
    /// [rows] fp32. A [k, 1] column is contiguous by torch's rules (a size-1 dimension's stride is not checked), so
    /// torch issues C^T = v^T x^T untransposed: transa N, transb N, m = 1, n = rows, lda = 1, ldb = k, ldc = 1 (cuBLAS
    /// runs it as a batched dot product).
    pub fn xv(&self, x: u64, v: u64, out: u64, rows: usize, k: usize) -> Result<(), CublasError> {
        let args = GemmArgs::xv(x, v, out, rows, k);
        self.check(unsafe { args.call(self.api.cublasSgemm_v2, self.handle) })
    }
}

impl Drop for Blas {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            let _ = unsafe { (self.api.cublasDestroy_v2)(self.handle) };
            self.handle = null_mut();
        }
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
    fn linear_bf16_issues_torch_s_bf16_gemm_ex_arguments() {
        let a = GemmExArgs::linear_bf16(0x1000, 0x2000, 0x3000, 5, 16, 7);
        assert_eq!(a.transa, Op::T);
        assert_eq!(a.transb, Op::N);
        assert_eq!((a.m, a.n, a.k), (7, 5, 16));
        assert_eq!((a.alpha, a.beta), (1.0, 0.0));
        assert_eq!((a.a, a.b, a.c), (0x2000, 0x1000, 0x3000));
        assert_eq!((a.a_type, a.b_type, a.c_type), (14, 14, 14));
        assert_eq!((a.lda, a.ldb, a.ldc), (16, 16, 7));
        assert_eq!(a.compute_type, 68);
        assert_eq!(a.algo, 99);
    }

    #[test]
    fn xw_t_issues_torch_s_column_major_transposed_gemm_arguments() {
        let a = GemmArgs::xw_t(0x1000, 0x2000, 0x3000, 5, 16, 7);
        assert_eq!(a.transa, Op::T);
        assert_eq!(a.transb, Op::N);
        assert_eq!((a.m, a.n, a.k), (7, 5, 16));
        assert_eq!((a.alpha, a.beta), (1.0, 0.0));
        assert_eq!((a.a, a.b, a.c), (0x2000, 0x1000, 0x3000));
        assert_eq!((a.lda, a.ldb, a.ldc), (16, 16, 7));
    }

    #[test]
    fn xw_t_rows_splits_row_blocks_at_their_byte_offsets() {
        let blocks = GemmArgs::xw_t_rows(0x1000, 0x2000, 0x3000, 10, 3, 2, 4);
        assert_eq!(blocks.len(), 3);
        assert_eq!((blocks[0].n, blocks[0].a, blocks[0].c), (4, 0x2000, 0x3000));
        assert_eq!((blocks[1].n, blocks[1].a, blocks[1].c), (4, 0x2000, 0x3020));
        assert_eq!((blocks[2].n, blocks[2].a, blocks[2].c), (2, 0x2000, 0x3040));
        assert_eq!(blocks[1].b, 0x1000 + 4 * 3 * 4);
        assert_eq!(blocks[2].b, 0x1000 + 8 * 3 * 4);
        for b in &blocks {
            assert_eq!((b.transa, b.transb), (Op::T, Op::N));
            assert_eq!((b.m, b.k, b.lda, b.ldb, b.ldc), (2, 3, 3, 3, 2));
            assert_eq!((b.alpha, b.beta), (1.0, 0.0));
        }
    }

    #[test]
    fn xv_issues_a_batched_dot_product_as_torch_does() {
        let a = GemmArgs::xv(0x1000, 0x2000, 0x3000, 5, 7);
        assert_eq!(a.transa, Op::N);
        assert_eq!(a.transb, Op::N);
        assert_eq!((a.m, a.n, a.k), (1, 5, 7));
        assert_eq!((a.alpha, a.beta), (1.0, 0.0));
        assert_eq!((a.a, a.b, a.c), (0x2000, 0x1000, 0x3000));
        assert_eq!((a.lda, a.ldb, a.ldc), (1, 7, 1));
    }

    #[test]
    fn abi_constants_match_the_cublas_headers_and_missing_library_is_reported() {
        assert_eq!(Op::N as i32, 0);
        assert_eq!(Op::T as i32, 1);
        assert_eq!(default_math, 0);
        assert_eq!(workspace_bytes, 32 << 20);
        assert_eq!(Blas::workspace_bytes, 32 << 20);
        assert!(matches!(
            Blas::open_path("/nonexistent/libcublas.so.13", null_mut(), 0),
            Err(CublasError::LibraryUnavailable)
        ));
        let err = CublasError::CublasFailed(13);
        assert_eq!(err.to_string(), "cuBLAS status 13");
        assert_eq!(
            CublasError::MissingSymbol("cublasGemmEx".to_string()).to_string(),
            "cuBLAS symbol cublasGemmEx missing"
        );
    }
}
