//! NCCL opened at run time for tensor-parallel ranks: communicators and the collectives the lane engines use.
//! Mirrors `cuda/nccl.zig`.

use std::ffi::{c_char, c_int, c_void, CStr};
use std::ptr::null_mut;

use crate::cuda_abi::{DevicePtr, Stream};

pub type ResultCode = c_int;
pub type Comm = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UniqueId {
    pub internal: [u8; 128],
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum DataType {
    I8 = 0,
    U8 = 1,
    I32 = 2,
    U32 = 3,
    I64 = 4,
    U64 = 5,
    F16 = 6,
    F32 = 7,
    F64 = 8,
    Bf16 = 9,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum RedOp {
    Sum = 0,
    Prod = 1,
    Max = 2,
    Min = 3,
    Avg = 4,
}

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum NcclError {
    #[error("LibraryUnavailable")]
    LibraryUnavailable,
    #[error("{0}")]
    MissingSymbol(&'static str),
    #[error("NcclFailed")]
    NcclFailed,
    #[error("NoCommId")]
    NoCommId,
    #[error("BadWorld")]
    BadWorld,
}

type FnGetVersion = unsafe extern "C" fn(*mut c_int) -> ResultCode;
type FnGetUniqueId = unsafe extern "C" fn(*mut UniqueId) -> ResultCode;
type FnCommInitRank = unsafe extern "C" fn(*mut Comm, c_int, UniqueId, c_int) -> ResultCode;
type FnCommInitAll = unsafe extern "C" fn(*mut Comm, c_int, *const c_int) -> ResultCode;
type FnCommDestroy = unsafe extern "C" fn(Comm) -> ResultCode;
type FnGetErrorString = unsafe extern "C" fn(ResultCode) -> *const c_char;
type FnAllReduce = unsafe extern "C" fn(
    DevicePtr,
    DevicePtr,
    usize,
    DataType,
    RedOp,
    Comm,
    Stream,
) -> ResultCode;
type FnAllGather =
    unsafe extern "C" fn(DevicePtr, DevicePtr, usize, DataType, Comm, Stream) -> ResultCode;
type FnBroadcast =
    unsafe extern "C" fn(DevicePtr, DevicePtr, usize, DataType, c_int, Comm, Stream) -> ResultCode;
type FnSend = unsafe extern "C" fn(DevicePtr, usize, DataType, c_int, Comm, Stream) -> ResultCode;
type FnRecv = unsafe extern "C" fn(DevicePtr, usize, DataType, c_int, Comm, Stream) -> ResultCode;
type FnGroupStart = unsafe extern "C" fn() -> ResultCode;
type FnGroupEnd = unsafe extern "C" fn() -> ResultCode;

pub struct Api {
    pub nccl_get_version: FnGetVersion,
    pub nccl_get_unique_id: FnGetUniqueId,
    pub nccl_comm_init_rank: FnCommInitRank,
    pub nccl_comm_init_all: FnCommInitAll,
    pub nccl_comm_destroy: FnCommDestroy,
    pub nccl_get_error_string: FnGetErrorString,
    pub nccl_all_reduce: FnAllReduce,
    pub nccl_all_gather: FnAllGather,
    pub nccl_broadcast: FnBroadcast,
    pub nccl_send: FnSend,
    pub nccl_recv: FnRecv,
    pub nccl_group_start: FnGroupStart,
    pub nccl_group_end: FnGroupEnd,
}

fn symbol<T>(handle: *mut c_void, name: &'static [u8]) -> Result<T, NcclError> {
    let p = unsafe { libc::dlsym(handle, name.as_ptr() as *const c_char) };
    if p.is_null() {
        let text = std::str::from_utf8(&name[..name.len().saturating_sub(1)]).unwrap_or("?");
        return Err(NcclError::MissingSymbol(text));
    }
    assert_eq!(std::mem::size_of::<T>(), std::mem::size_of::<*mut c_void>());
    Ok(unsafe { std::mem::transmute_copy(&p) })
}

fn load_api(handle: *mut c_void) -> Result<Api, NcclError> {
    Ok(Api {
        nccl_get_version: symbol(handle, b"ncclGetVersion\0")?,
        nccl_get_unique_id: symbol(handle, b"ncclGetUniqueId\0")?,
        nccl_comm_init_rank: symbol(handle, b"ncclCommInitRank\0")?,
        nccl_comm_init_all: symbol(handle, b"ncclCommInitAll\0")?,
        nccl_comm_destroy: symbol(handle, b"ncclCommDestroy\0")?,
        nccl_get_error_string: symbol(handle, b"ncclGetErrorString\0")?,
        nccl_all_reduce: symbol(handle, b"ncclAllReduce\0")?,
        nccl_all_gather: symbol(handle, b"ncclAllGather\0")?,
        nccl_broadcast: symbol(handle, b"ncclBroadcast\0")?,
        nccl_send: symbol(handle, b"ncclSend\0")?,
        nccl_recv: symbol(handle, b"ncclRecv\0")?,
        nccl_group_start: symbol(handle, b"ncclGroupStart\0")?,
        nccl_group_end: symbol(handle, b"ncclGroupEnd\0")?,
    })
}

pub struct Library {
    handle: *mut c_void,
    pub api: Api,
}

impl Library {
    pub fn open() -> Result<Library, NcclError> {
        Self::open_path("libnccl.so.2")
    }

    pub fn open_path(path: &str) -> Result<Library, NcclError> {
        let cpath = std::ffi::CString::new(path).map_err(|_| NcclError::LibraryUnavailable)?;
        let handle = unsafe { libc::dlopen(cpath.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };
        if handle.is_null() {
            return Err(NcclError::LibraryUnavailable);
        }
        match load_api(handle) {
            Ok(api) => Ok(Library { handle, api }),
            Err(e) => {
                unsafe { libc::dlclose(handle) };
                Err(e)
            }
        }
    }

    pub fn close(self) {
        drop(self);
    }

    pub fn check(&self, r: ResultCode, what: &str) -> Result<(), NcclError> {
        if r == 0 {
            Ok(())
        } else {
            let s = self.error_string(r).unwrap_or_else(|| "?".to_string());
            eprintln!("{what}: {s} ({r})");
            Err(NcclError::NcclFailed)
        }
    }

    pub fn error_string(&self, r: ResultCode) -> Option<String> {
        let p = unsafe { (self.api.nccl_get_error_string)(r) };
        if p.is_null() {
            None
        } else {
            Some(unsafe { CStr::from_ptr(p) }.to_string_lossy().into_owned())
        }
    }

    /// NCCL's version as 10000 * major + 100 * minor + patch.
    pub fn version(&self) -> Result<c_int, NcclError> {
        let mut v: c_int = 0;
        self.check(unsafe { (self.api.nccl_get_version)(&mut v) }, "ncclGetVersion")?;
        Ok(v)
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { libc::dlclose(self.handle) };
            self.handle = null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn abi_types_match_nccl_and_missing_library_is_reported() {
        assert_eq!(std::mem::size_of::<UniqueId>(), 128);
        assert_eq!(DataType::U8 as i32, 1);
        assert_eq!(RedOp::Sum as i32, 0);
        assert!(matches!(
            Library::open_path("/nonexistent/libnccl.so.2"),
            Err(NcclError::LibraryUnavailable)
        ));
    }
}
