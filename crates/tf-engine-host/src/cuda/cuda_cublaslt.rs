#![allow(non_snake_case)]
//! cuBLASLt opened at run time: descriptors, layouts, heuristics and matmul, fp32 compute only.
//! Mirrors `cuda/cublaslt.zig`.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::ptr::null_mut;

use crate::cuda_abi::{DevicePtr, Stream};

pub type Status = c_int;
pub type Handle = *mut c_void;
pub type MatmulDesc = *mut c_void;
pub type Layout = *mut c_void;
pub type Preference = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Algo {
    pub data: [u64; 8],
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Heuristic {
    pub algo: Algo,
    pub workspace_size: usize,
    pub state: Status,
    pub waves_count: f32,
    pub reserved: [c_int; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum DataType {
    F32 = 0,
    F16 = 2,
    Bf16 = 14,
}

pub const COMPUTE_32F: c_int = 68;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Op {
    N = 0,
    T = 1,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum Order {
    Col = 0,
    Row = 1,
}

pub const DESC_TRANSA: c_int = 3;
pub const DESC_TRANSB: c_int = 4;
pub const DESC_EPILOGUE: c_int = 7;
pub const DESC_BIAS_POINTER: c_int = 8;
pub const LAYOUT_ORDER: c_int = 1;
pub const PREF_MAX_WORKSPACE_BYTES: c_int = 1;

/// What D gets after the product: nothing, or a bias over its columns added in f32 before D's one rounding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Epilogue {
    None = 1,
    Bias = 4,
}

impl Epilogue {
    pub fn backing(self) -> u32 {
        self as u32
    }
}

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum CublasError {
    #[error("LibraryUnavailable")]
    LibraryUnavailable,
    #[error("MissingSymbol")]
    MissingSymbol,
    #[error("CublasFailed")]
    CublasFailed,
    #[error("NoAlgorithm")]
    NoAlgorithm,
    #[error("Invalid")]
    Invalid,
}

pub type Api = CublasApi;

#[repr(C)]
pub struct CublasApi {
    pub cublasLtCreate: unsafe extern "C" fn(*mut Handle) -> Status,
    pub cublasLtDestroy: unsafe extern "C" fn(Handle) -> Status,
    pub cublasLtGetVersion: unsafe extern "C" fn() -> usize,
    pub cublasLtGetStatusName: unsafe extern "C" fn(Status) -> *const c_char,
    pub cublasLtMatmulDescCreate:
        unsafe extern "C" fn(*mut MatmulDesc, c_int, DataType) -> Status,
    pub cublasLtMatmulDescDestroy: unsafe extern "C" fn(MatmulDesc) -> Status,
    pub cublasLtMatmulDescSetAttribute:
        unsafe extern "C" fn(MatmulDesc, c_int, *const c_void, usize) -> Status,
    pub cublasLtMatrixLayoutCreate:
        unsafe extern "C" fn(*mut Layout, DataType, u64, u64, i64) -> Status,
    pub cublasLtMatrixLayoutDestroy: unsafe extern "C" fn(Layout) -> Status,
    pub cublasLtMatrixLayoutSetAttribute:
        unsafe extern "C" fn(Layout, c_int, *const c_void, usize) -> Status,
    pub cublasLtMatmulPreferenceCreate: unsafe extern "C" fn(*mut Preference) -> Status,
    pub cublasLtMatmulPreferenceDestroy: unsafe extern "C" fn(Preference) -> Status,
    pub cublasLtMatmulPreferenceSetAttribute:
        unsafe extern "C" fn(Preference, c_int, *const c_void, usize) -> Status,
    #[allow(clippy::too_many_arguments)]
    pub cublasLtMatmulAlgoGetHeuristic: unsafe extern "C" fn(
        Handle,
        MatmulDesc,
        Layout,
        Layout,
        Layout,
        Layout,
        Preference,
        c_int,
        *mut Heuristic,
        *mut c_int,
    ) -> Status,
    #[allow(clippy::too_many_arguments)]
    pub cublasLtMatmulAlgoCheck: unsafe extern "C" fn(
        Handle,
        MatmulDesc,
        Layout,
        Layout,
        Layout,
        Layout,
        *const Algo,
        *mut Heuristic,
    ) -> Status,
    #[allow(clippy::too_many_arguments)]
    pub cublasLtMatmul: unsafe extern "C" fn(
        Handle,
        MatmulDesc,
        *const c_void,
        DevicePtr,
        Layout,
        DevicePtr,
        Layout,
        *const c_void,
        DevicePtr,
        Layout,
        DevicePtr,
        Layout,
        *const Algo,
        DevicePtr,
        usize,
        Stream,
    ) -> Status,
}

unsafe fn symbol<F: Copy>(lib: *mut c_void, name: &str) -> Result<F, CublasError> {
    let cname = CString::new(name).map_err(|_| CublasError::MissingSymbol)?;
    let p = libc::dlsym(lib, cname.as_ptr());
    if p.is_null() {
        return Err(CublasError::MissingSymbol);
    }
    assert_eq!(std::mem::size_of::<F>(), std::mem::size_of::<*mut c_void>());
    Ok(std::mem::transmute_copy::<*mut c_void, F>(&p))
}

macro_rules! load_api {
    ($base:expr, $lib:expr, $($name:ident),* $(,)?) => {
        $(
            let f = unsafe { symbol($lib, stringify!($name))? };
            unsafe { std::ptr::addr_of_mut!((*$base).$name).write(f); }
        )*
    };
}

pub struct Library {
    lib: *mut c_void,
    pub api: CublasApi,
}

impl Library {
    /// The CUDA 13 soname first, then the unversioned link name.
    pub fn open() -> Result<Library, CublasError> {
        for path in ["libcublasLt.so.13", "libcublasLt.so"] {
            match Self::open_path(path) {
                Ok(lib) => return Ok(lib),
                Err(CublasError::LibraryUnavailable) => continue,
                Err(e) => return Err(e),
            }
        }
        Err(CublasError::LibraryUnavailable)
    }

    pub fn open_path(path: &str) -> Result<Library, CublasError> {
        let cpath = CString::new(path).map_err(|_| CublasError::LibraryUnavailable)?;
        let lib = unsafe { libc::dlopen(cpath.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
        if lib.is_null() {
            return Err(CublasError::LibraryUnavailable);
        }
        match Self::load(lib) {
            Ok(api) => Ok(Library { lib, api }),
            Err(e) => {
                unsafe { libc::dlclose(lib) };
                Err(e)
            }
        }
    }

    fn load(lib: *mut c_void) -> Result<CublasApi, CublasError> {
        let mut api = std::mem::MaybeUninit::<CublasApi>::uninit();
        let base = api.as_mut_ptr();
        load_api!(
            base,
            lib,
            cublasLtCreate,
            cublasLtDestroy,
            cublasLtGetVersion,
            cublasLtGetStatusName,
            cublasLtMatmulDescCreate,
            cublasLtMatmulDescDestroy,
            cublasLtMatmulDescSetAttribute,
            cublasLtMatrixLayoutCreate,
            cublasLtMatrixLayoutDestroy,
            cublasLtMatrixLayoutSetAttribute,
            cublasLtMatmulPreferenceCreate,
            cublasLtMatmulPreferenceDestroy,
            cublasLtMatmulPreferenceSetAttribute,
            cublasLtMatmulAlgoGetHeuristic,
            cublasLtMatmulAlgoCheck,
            cublasLtMatmul,
        );
        Ok(unsafe { api.assume_init() })
    }

    pub fn check(&self, s: Status, what: &str) -> Result<(), CublasError> {
        if s == 0 {
            return Ok(());
        }
        let p = unsafe { (self.api.cublasLtGetStatusName)(s) };
        let name = if p.is_null() {
            "?".to_string()
        } else {
            unsafe { CStr::from_ptr(p) }
                .to_string_lossy()
                .into_owned()
        };
        eprintln!("{what}: {name} ({s})");
        Err(CublasError::CublasFailed)
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        unsafe {
            libc::dlclose(self.lib);
        }
    }
}

/// One row-major bf16 product D[m,n] = X[m,k] . W[n,k]^T (a torch Linear), fp32 accumulate, bf16 or fp32 out.
pub struct Linear<'a> {
    lt: &'a Library,
    handle: Handle,
    desc: MatmulDesc,
    a: Layout,
    b: Layout,
    c: Layout,
    pref: Preference,
    algo: Algo,
    workspace_need: usize,
    epilogue: Epilogue,
}

/// A fused epilogue is kept when AlgoCheck accepts it within the workspace limit; returns the new need.
pub fn fused_workspace_need(
    current_need: usize,
    checked_state: Status,
    checked_need: usize,
    limit: usize,
) -> Option<usize> {
    if checked_state == 0 && checked_need <= limit {
        Some(current_need.max(checked_need))
    } else {
        None
    }
}

impl<'a> Linear<'a> {
    /// Picks the heuristic's first algorithm for this shape once; `workspace_limit` bounds what it may ask for.
    pub fn init(
        lt: &'a Library,
        m: u64,
        n: u64,
        k: u64,
        out: DataType,
        workspace_limit: usize,
    ) -> Result<Self, CublasError> {
        Self::init_epilogue(lt, m, n, k, out, workspace_limit, Epilogue::None)
    }

    /// `init`'s plan, its algorithm also running `epilogue` when it supports it.
    #[allow(clippy::too_many_arguments)]
    pub fn init_epilogue(
        lt: &'a Library,
        m: u64,
        n: u64,
        k: u64,
        out: DataType,
        workspace_limit: usize,
        epilogue: Epilogue,
    ) -> Result<Self, CublasError> {
        let mut me = Linear {
            lt,
            handle: null_mut(),
            desc: null_mut(),
            a: null_mut(),
            b: null_mut(),
            c: null_mut(),
            pref: null_mut(),
            algo: Algo::default(),
            workspace_need: 0,
            epilogue: Epilogue::None,
        };
        let api = &lt.api;
        lt.check(unsafe { (api.cublasLtCreate)(&mut me.handle) }, "cublasLtCreate")?;
        lt.check(
            unsafe { (api.cublasLtMatmulDescCreate)(&mut me.desc, COMPUTE_32F, DataType::F32) },
            "cublasLtMatmulDescCreate",
        )?;
        let ta: c_int = Op::T as c_int;
        let tb: c_int = Op::N as c_int;
        lt.check(
            unsafe {
                (api.cublasLtMatmulDescSetAttribute)(
                    me.desc,
                    DESC_TRANSA,
                    &ta as *const c_int as *const c_void,
                    std::mem::size_of::<c_int>(),
                )
            },
            "set transa",
        )?;
        lt.check(
            unsafe {
                (api.cublasLtMatmulDescSetAttribute)(
                    me.desc,
                    DESC_TRANSB,
                    &tb as *const c_int as *const c_void,
                    std::mem::size_of::<c_int>(),
                )
            },
            "set transb",
        )?;
        // column-major view: D^T[n,m] = W[n,k] (stored k x n, transposed) . X^T[k,m]
        lt.check(
            unsafe {
                (api.cublasLtMatrixLayoutCreate)(&mut me.a, DataType::Bf16, k, n, k as i64)
            },
            "layout W",
        )?;
        lt.check(
            unsafe {
                (api.cublasLtMatrixLayoutCreate)(&mut me.b, DataType::Bf16, k, m, k as i64)
            },
            "layout X",
        )?;
        lt.check(
            unsafe {
                (api.cublasLtMatrixLayoutCreate)(&mut me.c, out, n, m, n as i64)
            },
            "layout D",
        )?;
        lt.check(
            unsafe { (api.cublasLtMatmulPreferenceCreate)(&mut me.pref) },
            "cublasLtMatmulPreferenceCreate",
        )?;
        let limit: u64 = workspace_limit as u64;
        lt.check(
            unsafe {
                (api.cublasLtMatmulPreferenceSetAttribute)(
                    me.pref,
                    PREF_MAX_WORKSPACE_BYTES,
                    &limit as *const u64 as *const c_void,
                    std::mem::size_of::<u64>(),
                )
            },
            "set workspace",
        )?;
        let mut found = [Heuristic::default(); 1];
        let mut count: c_int = 0;
        lt.check(
            unsafe {
                (api.cublasLtMatmulAlgoGetHeuristic)(
                    me.handle,
                    me.desc,
                    me.a,
                    me.b,
                    me.c,
                    me.c,
                    me.pref,
                    1,
                    found.as_mut_ptr(),
                    &mut count,
                )
            },
            "cublasLtMatmulAlgoGetHeuristic",
        )?;
        if count < 1 || found[0].state != 0 {
            return Err(CublasError::NoAlgorithm);
        }
        me.algo = found[0].algo;
        me.workspace_need = found[0].workspace_size;
        me.epilogue = Epilogue::None;
        if epilogue != Epilogue::None {
            me.fuse(epilogue, workspace_limit)?;
        }
        Ok(me)
    }

    /// Fuses `epilogue` into the chosen algorithm when it supports it within `workspace_limit`.
    fn fuse(&mut self, epilogue: Epilogue, workspace_limit: usize) -> Result<(), CublasError> {
        let api = &self.lt.api;
        let e: u32 = epilogue.backing();
        self.lt.check(
            unsafe {
                (api.cublasLtMatmulDescSetAttribute)(
                    self.desc,
                    DESC_EPILOGUE,
                    &e as *const u32 as *const c_void,
                    std::mem::size_of::<u32>(),
                )
            },
            "set epilogue",
        )?;
        let mut checked = Heuristic::default();
        let res = unsafe {
            (api.cublasLtMatmulAlgoCheck)(
                self.handle,
                self.desc,
                self.a,
                self.b,
                self.c,
                self.c,
                &self.algo,
                &mut checked,
            )
        };
        if res == 0 {
            if let Some(need) = fused_workspace_need(
                self.workspace_need,
                checked.state,
                checked.workspace_size,
                workspace_limit,
            ) {
                self.epilogue = epilogue;
                self.workspace_need = need;
                return Ok(());
            }
        }
        let none: u32 = Epilogue::None.backing();
        self.lt.check(
            unsafe {
                (api.cublasLtMatmulDescSetAttribute)(
                    self.desc,
                    DESC_EPILOGUE,
                    &none as *const u32 as *const c_void,
                    std::mem::size_of::<u32>(),
                )
            },
            "unset epilogue",
        )
    }

    /// D = X . W^T on `stream`; the workspace must hold `workspace_need` bytes.
    #[allow(clippy::too_many_arguments)]
    pub fn run(
        &self,
        x: DevicePtr,
        w: DevicePtr,
        d: DevicePtr,
        workspace: DevicePtr,
        workspace_len: usize,
        stream: Stream,
    ) -> Result<(), CublasError> {
        if workspace_len < self.workspace_need {
            return Err(CublasError::Invalid);
        }
        let one: f32 = 1.0;
        let zero: f32 = 0.0;
        let api = &self.lt.api;
        self.lt.check(
            unsafe {
                (api.cublasLtMatmul)(
                    self.handle,
                    self.desc,
                    &one as *const f32 as *const c_void,
                    w,
                    self.a,
                    x,
                    self.b,
                    &zero as *const f32 as *const c_void,
                    d,
                    self.c,
                    d,
                    self.c,
                    &self.algo,
                    workspace,
                    workspace_len,
                    stream,
                )
            },
            "cublasLtMatmul",
        )
    }

    /// D = X . W^T + bias (bias [n], D's type) on a plan that fused `.bias`, one rounding to D.
    #[allow(clippy::too_many_arguments)]
    pub fn run_bias(
        &self,
        x: DevicePtr,
        w: DevicePtr,
        bias: DevicePtr,
        d: DevicePtr,
        workspace: DevicePtr,
        workspace_len: usize,
        stream: Stream,
    ) -> Result<(), CublasError> {
        if self.epilogue != Epilogue::Bias {
            return Err(CublasError::Invalid);
        }
        let api = &self.lt.api;
        self.lt.check(
            unsafe {
                (api.cublasLtMatmulDescSetAttribute)(
                    self.desc,
                    DESC_BIAS_POINTER,
                    &bias as *const DevicePtr as *const c_void,
                    std::mem::size_of::<DevicePtr>(),
                )
            },
            "set bias",
        )?;
        self.run(x, w, d, workspace, workspace_len, stream)
    }

    pub fn workspace_need(&self) -> usize {
        self.workspace_need
    }

    pub fn epilogue(&self) -> Epilogue {
        self.epilogue
    }
}

impl Drop for Linear<'_> {
    fn drop(&mut self) {
        let api = &self.lt.api;
        unsafe {
            if !self.pref.is_null() {
                let _ = (api.cublasLtMatmulPreferenceDestroy)(self.pref);
            }
            if !self.c.is_null() {
                let _ = (api.cublasLtMatrixLayoutDestroy)(self.c);
            }
            if !self.b.is_null() {
                let _ = (api.cublasLtMatrixLayoutDestroy)(self.b);
            }
            if !self.a.is_null() {
                let _ = (api.cublasLtMatrixLayoutDestroy)(self.a);
            }
            if !self.desc.is_null() {
                let _ = (api.cublasLtMatmulDescDestroy)(self.desc);
            }
            if !self.handle.is_null() {
                let _ = (api.cublasLtDestroy)(self.handle);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_sizes_and_values_match_cublaslt() {
        assert_eq!(std::mem::size_of::<Algo>(), 64);
        assert_eq!(std::mem::size_of::<Heuristic>(), 96);
        assert_eq!(std::mem::offset_of!(Heuristic, workspace_size), 64);
        assert_eq!(std::mem::offset_of!(Heuristic, state), 72);
        assert_eq!(std::mem::offset_of!(Heuristic, waves_count), 76);
        assert_eq!(std::mem::offset_of!(Heuristic, reserved), 80);
        assert_eq!(COMPUTE_32F, 68);
        assert_eq!(DataType::Bf16 as c_int, 14);
        assert_eq!(Epilogue::None.backing(), 1);
        assert_eq!(Epilogue::Bias.backing(), 4);
        assert_eq!(DESC_TRANSA, 3);
        assert_eq!(DESC_TRANSB, 4);
        assert_eq!(DESC_EPILOGUE, 7);
        assert_eq!(DESC_BIAS_POINTER, 8);
    }

    #[test]
    fn fused_epilogue_keeps_algorithm_only_when_valid_within_limit() {
        assert_eq!(fused_workspace_need(100, 0, 50, 1000), Some(100));
        assert_eq!(fused_workspace_need(100, 0, 500, 1000), Some(500));
        assert_eq!(fused_workspace_need(100, 0, 1001, 1000), None);
        assert_eq!(fused_workspace_need(100, 1, 50, 1000), None);
    }

    #[test]
    fn missing_library_is_refused() {
        assert_eq!(
            Library::open_path("/nonexistent/libcublasLt-does-not-exist.so").err(),
            Some(CublasError::LibraryUnavailable)
        );
    }
}
