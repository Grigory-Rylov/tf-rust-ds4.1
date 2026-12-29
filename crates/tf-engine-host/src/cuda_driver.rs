//! The CUDA driver opened at run time: libcuda.so.1's versioned entry points in one table, and checked calls.
//! Mirrors `cuda/driver.zig`.

use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::mem::MaybeUninit;
use std::os::unix::ffi::OsStrExt;
use std::ptr::addr_of_mut;

use crate::cuda_abi::{self, Api, Device, Result as CudaResult};

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum CudaError {
    #[error("DriverUnavailable")]
    DriverUnavailable,
    #[error("MissingSymbol")]
    MissingSymbol,
    #[error("CudaFailed")]
    CudaFailed,
    #[error("OutOfDeviceMemory")]
    OutOfDeviceMemory,
    #[error("NotReady")]
    NotReady,
    #[error("NotFound")]
    NotFound,
    #[error("Invalid")]
    Invalid,
}

/// Classifies a failed call's result code; NOT_READY is a state, not a failure.
pub fn classify_result(res: CudaResult) -> Result<(), CudaError> {
    if res == cuda_abi::SUCCESS {
        return Ok(());
    }
    if res == cuda_abi::ERROR_NOT_READY {
        return Err(CudaError::NotReady);
    }
    Err(match res {
        2 => CudaError::OutOfDeviceMemory,
        cuda_abi::ERROR_NOT_FOUND => CudaError::NotFound,
        _ => CudaError::CudaFailed,
    })
}

unsafe fn symbol<F: Copy>(lib: *mut c_void, name: &str) -> Result<F, CudaError> {
    let cname = CString::new(name).map_err(|_| CudaError::MissingSymbol)?;
    let p = libc::dlsym(lib, cname.as_ptr());
    if p.is_null() {
        return Err(CudaError::MissingSymbol);
    }
    assert_eq!(
        std::mem::size_of::<F>(),
        std::mem::size_of::<*mut c_void>()
    );
    Ok(std::mem::transmute_copy::<*mut c_void, F>(&p))
}

macro_rules! load_api {
    ($base:expr, $lib:expr, $($name:ident),* $(,)?) => {
        $(
            let f = unsafe { symbol($lib, stringify!($name))? };
            unsafe { addr_of_mut!((*$base).$name).write(f); }
        )*
    };
}

pub struct Driver {
    lib: *mut c_void,
    pub api: Api,
}

// The API table is immutable after open; the driver handle is safe to share.
unsafe impl Send for Driver {}
unsafe impl Sync for Driver {}

impl Driver {
    pub fn open() -> Result<Driver, CudaError> {
        Self::open_path("libcuda.so.1")
    }

    /// Resolves every field of `abi.Api` by its exact name; a missing symbol refuses the whole driver. cuInit runs
    /// first, so a profiler's injection (Nsight Systems' CUPTI, loaded by cuInit) is in place when the entry points are
    /// resolved. TF_CUDA_PROC_ADDRESS=1: the launches (cuLaunchKernel, cuLaunchKernelEx, cuGraphLaunch) through
    /// cuGetProcAddress at CUDA 12.0's versions, the table such an injection hooks.
    pub fn open_path(path: &str) -> Result<Driver, CudaError> {
        let cpath = CString::new(path).map_err(|_| CudaError::DriverUnavailable)?;
        let lib = unsafe { libc::dlopen(cpath.as_ptr(), libc::RTLD_LAZY | libc::RTLD_LOCAL) };
        if lib.is_null() {
            return Err(CudaError::DriverUnavailable);
        }
        match Self::load_from_lib(lib) {
            Ok(api) => Ok(Driver { lib, api }),
            Err(e) => {
                unsafe { libc::dlclose(lib) };
                Err(e)
            }
        }
    }

    fn load_from_lib(lib: *mut c_void) -> Result<Api, CudaError> {
        let cu_init: unsafe extern "C" fn(c_uint) -> CudaResult =
            unsafe { symbol(lib, "cuInit")? };
        let cu_get_error_name: unsafe extern "C" fn(CudaResult, *mut *const c_char) -> CudaResult =
            unsafe { symbol(lib, "cuGetErrorName")? };
        let cu_get_error_string: unsafe extern "C" fn(CudaResult, *mut *const c_char) -> CudaResult =
            unsafe { symbol(lib, "cuGetErrorString")? };
        let init_res = unsafe { cu_init(0) };
        if init_res != cuda_abi::SUCCESS {
            if init_res != cuda_abi::ERROR_NOT_READY {
                let mut name_ptr: *const c_char = std::ptr::null();
                let name = if unsafe { cu_get_error_name(init_res, &mut name_ptr) }
                    == cuda_abi::SUCCESS
                    && !name_ptr.is_null()
                {
                    unsafe { CStr::from_ptr(name_ptr) }
                        .to_string_lossy()
                        .into_owned()
                } else {
                    "CUDA_ERROR_UNKNOWN_CODE".to_string()
                };
                let mut text_ptr: *const c_char = std::ptr::null();
                let text = if unsafe { cu_get_error_string(init_res, &mut text_ptr) }
                    == cuda_abi::SUCCESS
                    && !text_ptr.is_null()
                {
                    unsafe { CStr::from_ptr(text_ptr) }
                        .to_string_lossy()
                        .into_owned()
                } else {
                    String::new()
                };
                eprintln!("cuInit: {name} ({init_res}) {text}");
            }
            classify_result(init_res)?;
        }

        let mut api = MaybeUninit::<Api>::uninit();
        let base = api.as_mut_ptr();
        unsafe {
            addr_of_mut!((*base).cuInit).write(cu_init);
            addr_of_mut!((*base).cuGetErrorName).write(cu_get_error_name);
            addr_of_mut!((*base).cuGetErrorString).write(cu_get_error_string);
        }
        load_api!(
            base,
            lib,
            cuDriverGetVersion,
            cuDeviceGet,
            cuDeviceGetCount,
            cuDeviceGetName,
            cuDeviceGetAttribute,
            cuDeviceTotalMem_v2,
            cuDevicePrimaryCtxRetain,
            cuDevicePrimaryCtxRelease_v2,
            cuCtxSetCurrent,
            cuCtxGetCurrent,
            cuCtxSynchronize,
            cuMemGetInfo_v2,
            cuMemAlloc_v2,
            cuMemFree_v2,
            cuMemHostAlloc,
            cuMemHostGetDevicePointer_v2,
            cuMemFreeHost,
            cuMemHostRegister_v2,
            cuMemHostUnregister,
            cuMemcpyHtoD_v2,
            cuMemcpyDtoH_v2,
            cuMemcpyDtoD_v2,
            cuMemcpyHtoDAsync_v2,
            cuMemcpyDtoHAsync_v2,
            cuMemcpyDtoDAsync_v2,
            cuMemcpy2DAsync_v2,
            cuMemsetD8_v2,
            cuMemsetD32_v2,
            cuMemsetD8Async,
            cuMemsetD32Async,
            cuStreamCreate,
            cuStreamDestroy_v2,
            cuStreamSynchronize,
            cuStreamWaitEvent,
            cuStreamQuery,
            cuEventCreate,
            cuEventDestroy_v2,
            cuEventRecord,
            cuEventSynchronize,
            cuEventQuery,
            cuEventElapsedTime,
            cuModuleLoadData,
            cuModuleLoadDataEx,
            cuModuleUnload,
            cuModuleGetFunction,
            cuModuleGetGlobal_v2,
            cuFuncGetAttribute,
            cuFuncSetAttribute,
            cuFuncSetCacheConfig,
            cuOccupancyMaxActiveBlocksPerMultiprocessor,
            cuLaunchKernel,
            cuLaunchKernelEx,
            cuStreamBeginCapture_v2,
            cuStreamEndCapture,
            cuStreamIsCapturing,
            cuGraphCreate,
            cuGraphDestroy,
            cuGraphAddKernelNode_v2,
            cuGraphKernelNodeGetParams_v2,
            cuGraphKernelNodeSetParams_v2,
            cuGraphAddDependencies,
            cuGraphGetNodes,
            cuGraphInstantiateWithFlags,
            cuGraphUpload,
            cuGraphLaunch,
            cuGraphExecDestroy,
            cuGraphExecUpdate_v2,
            cuGraphExecKernelNodeSetParams_v2,
            cuGetErrorName,
            cuGetErrorString,
        );
        let mut api = unsafe { api.assume_init() };
        if std::env::var_os("TF_CUDA_PROC_ADDRESS")
            .is_some_and(|v| v.as_bytes().first() == Some(&b'1'))
        {
            let get: unsafe extern "C" fn(
                *const c_char,
                *mut *mut c_void,
                c_int,
                u64,
                *mut c_int,
            ) -> CudaResult = unsafe { symbol(lib, "cuGetProcAddress_v2")? };
            for name in ["cuLaunchKernel", "cuLaunchKernelEx", "cuGraphLaunch"] {
                let cname = CString::new(name).map_err(|_| CudaError::MissingSymbol)?;
                let mut p: *mut c_void = std::ptr::null_mut();
                let mut status: c_int = 0;
                let res = unsafe { get(cname.as_ptr(), &mut p, 12000, 0, &mut status) };
                if res == cuda_abi::SUCCESS && status == 0 && !p.is_null() {
                    unsafe {
                        match name {
                            "cuLaunchKernel" => {
                                api.cuLaunchKernel = std::mem::transmute(p);
                            }
                            "cuLaunchKernelEx" => {
                                api.cuLaunchKernelEx = std::mem::transmute(p);
                            }
                            "cuGraphLaunch" => {
                                api.cuGraphLaunch = std::mem::transmute(p);
                            }
                            _ => {}
                        }
                    }
                }
            }
        }
        Ok(api)
    }

    pub fn check(&self, res: CudaResult, what: &str) -> Result<(), CudaError> {
        if res == cuda_abi::SUCCESS {
            return Ok(());
        }
        if res == cuda_abi::ERROR_NOT_READY {
            return Err(CudaError::NotReady);
        }
        eprintln!(
            "{what}: {} ({res}) {}",
            self.error_name(res),
            self.error_text(res)
        );
        Err(match res {
            2 => CudaError::OutOfDeviceMemory,
            cuda_abi::ERROR_NOT_FOUND => CudaError::NotFound,
            _ => CudaError::CudaFailed,
        })
    }

    pub fn error_name(&self, res: CudaResult) -> String {
        let mut s: *const c_char = std::ptr::null();
        if unsafe { (self.api.cuGetErrorName)(res, &mut s) } != cuda_abi::SUCCESS {
            return "CUDA_ERROR_UNKNOWN_CODE".to_string();
        }
        if s.is_null() {
            return "CUDA_ERROR_UNKNOWN_CODE".to_string();
        }
        unsafe { CStr::from_ptr(s) }
            .to_string_lossy()
            .into_owned()
    }

    pub fn error_text(&self, res: CudaResult) -> String {
        let mut s: *const c_char = std::ptr::null();
        if unsafe { (self.api.cuGetErrorString)(res, &mut s) } != cuda_abi::SUCCESS {
            return String::new();
        }
        if s.is_null() {
            return String::new();
        }
        unsafe { CStr::from_ptr(s) }
            .to_string_lossy()
            .into_owned()
    }

    /// The driver's CUDA version as 1000 * major + 10 * minor.
    pub fn version(&self) -> Result<c_int, CudaError> {
        let mut v: c_int = 0;
        self.check(unsafe { (self.api.cuDriverGetVersion)(&mut v) }, "cuDriverGetVersion")?;
        Ok(v)
    }

    pub fn device_count(&self) -> Result<c_int, CudaError> {
        let mut n: c_int = 0;
        self.check(unsafe { (self.api.cuDeviceGetCount)(&mut n) }, "cuDeviceGetCount")?;
        Ok(n)
    }

    /// Device `ordinal`'s compute capability as 10 * major + minor, read without making a context.
    pub fn capability(&self, ordinal: c_int) -> Result<u32, CudaError> {
        let mut dev: Device = 0;
        self.check(
            unsafe { (self.api.cuDeviceGet)(&mut dev, ordinal) },
            "cuDeviceGet",
        )?;
        let mut major: c_int = 0;
        let mut minor: c_int = 0;
        self.check(
            unsafe {
                (self.api.cuDeviceGetAttribute)(
                    &mut major,
                    cuda_abi::DeviceAttribute::ComputeCapabilityMajor,
                    dev,
                )
            },
            "cuDeviceGetAttribute",
        )?;
        self.check(
            unsafe {
                (self.api.cuDeviceGetAttribute)(
                    &mut minor,
                    cuda_abi::DeviceAttribute::ComputeCapabilityMinor,
                    dev,
                )
            },
            "cuDeviceGetAttribute",
        )?;
        Ok((10 * major + minor) as u32)
    }

    /// Device `ordinal`'s name ("NVIDIA GB10"), read without making a context.
    pub fn device_name<'a>(
        &self,
        ordinal: c_int,
        buf: &'a mut [u8],
    ) -> Result<&'a [u8], CudaError> {
        if buf.len() < 2 {
            return Err(CudaError::Invalid);
        }
        let len = c_int::try_from(buf.len()).map_err(|_| CudaError::Invalid)?;
        let mut dev: Device = 0;
        self.check(
            unsafe { (self.api.cuDeviceGet)(&mut dev, ordinal) },
            "cuDeviceGet",
        )?;
        self.check(
            unsafe { (self.api.cuDeviceGetName)(buf.as_mut_ptr(), len, dev) },
            "cuDeviceGetName",
        )?;
        let end = buf.iter().position(|b| *b == 0).unwrap_or(buf.len());
        Ok(&buf[..end])
    }
}

impl Drop for Driver {
    fn drop(&mut self) {
        unsafe {
            libc::dlclose(self.lib);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn result_classification_matches_driver_errors() {
        assert_eq!(classify_result(0), Ok(()));
        assert_eq!(classify_result(600), Err(CudaError::NotReady));
        assert_eq!(classify_result(2), Err(CudaError::OutOfDeviceMemory));
        assert_eq!(classify_result(500), Err(CudaError::NotFound));
        assert_eq!(classify_result(1), Err(CudaError::CudaFailed));
        assert_eq!(classify_result(-1), Err(CudaError::CudaFailed));
    }

    #[test]
    fn missing_driver_path_is_refused() {
        assert_eq!(
            Driver::open_path("/nonexistent/libcuda-does-not-exist.so").err(),
            Some(CudaError::DriverUnavailable)
        );
    }
}
