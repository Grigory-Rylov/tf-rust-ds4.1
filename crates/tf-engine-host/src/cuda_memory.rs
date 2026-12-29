//! Device memory and pinned host memory, each owned by one value; copies and fills, blocking or on a stream.
//! Mirrors `cuda/memory.zig`.

use std::ffi::c_void;
use std::ptr::null_mut;

use crate::cuda_abi::{self, DevicePtr};
use crate::cuda_driver::{CudaError, Driver};
use crate::cuda_memory_usage::{freed_device, freed_host, held_device, held_host};
use crate::cuda_runtime::Stream;

/// Validates a `[offset, offset + n)` span of a `len`-byte buffer; returns the byte offset.
pub fn checked_span(len: usize, offset: usize, n: usize) -> Option<usize> {
    if offset > len || n > len - offset {
        None
    } else {
        Some(offset)
    }
}

pub struct DeviceBuffer<'a> {
    d: &'a Driver,
    ptr: DevicePtr,
    len: usize,
    borrowed: bool,
}

impl<'a> DeviceBuffer<'a> {
    /// `len` bytes, 256-byte aligned by the driver; zero bytes allocate nothing and hold address 0.
    pub fn alloc(d: &'a Driver, len: usize) -> Result<Self, CudaError> {
        let mut p: DevicePtr = 0;
        if len > 0 {
            d.check(unsafe { (d.api.cuMemAlloc_v2)(&mut p, len) }, "cuMemAlloc")?;
        }
        held_device(len);
        Ok(Self {
            d,
            ptr: p,
            len,
            borrowed: false,
        })
    }

    /// Allocates and fills from host bytes in one call.
    pub fn from_host(d: &'a Driver, bytes: &[u8]) -> Result<Self, CudaError> {
        let b = Self::alloc(d, bytes.len())?;
        b.upload(0, bytes)?;
        Ok(b)
    }

    /// A span of memory another value owns (a carveout's): dropping leaves it alone.
    pub fn borrowed(d: &'a Driver, ptr: DevicePtr, len: usize) -> Self {
        Self {
            d,
            ptr,
            len,
            borrowed: true,
        }
    }

    pub fn ptr(&self) -> DevicePtr {
        self.ptr
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The device address `offset` bytes in; out of range is refused.
    pub fn at(&self, offset: usize) -> Result<DevicePtr, CudaError> {
        if offset > self.len {
            return Err(CudaError::Invalid);
        }
        Ok(self.ptr + offset as DevicePtr)
    }

    fn span(&self, offset: usize, n: usize) -> Result<DevicePtr, CudaError> {
        let at = checked_span(self.len, offset, n).ok_or(CudaError::Invalid)?;
        Ok(self.ptr + at as DevicePtr)
    }

    /// Returns once the bytes have landed: a pageable copy can return early, and non-blocking streams won't wait.
    pub fn upload(&self, offset: usize, bytes: &[u8]) -> Result<(), CudaError> {
        let dst = self.span(offset, bytes.len())?;
        if bytes.is_empty() {
            return Ok(());
        }
        self.d.check(
            unsafe {
                (self.d.api.cuMemcpyHtoD_v2)(dst, bytes.as_ptr() as *const c_void, bytes.len())
            },
            "cuMemcpyHtoD",
        )?;
        self.d.check(
            unsafe { (self.d.api.cuStreamSynchronize)(null_mut()) },
            "cuStreamSynchronize",
        )
    }

    pub fn download(&self, offset: usize, out: &mut [u8]) -> Result<(), CudaError> {
        let src = self.span(offset, out.len())?;
        if out.is_empty() {
            return Ok(());
        }
        self.d.check(
            unsafe {
                (self.d.api.cuMemcpyDtoH_v2)(out.as_mut_ptr() as *mut c_void, src, out.len())
            },
            "cuMemcpyDtoH",
        )
    }

    /// Asynchronous only when `bytes` is pinned (HostBuffer); pageable memory makes the driver stage it.
    pub fn upload_async(
        &self,
        offset: usize,
        bytes: &[u8],
        stream: &Stream<'_>,
    ) -> Result<(), CudaError> {
        let dst = self.span(offset, bytes.len())?;
        if bytes.is_empty() {
            return Ok(());
        }
        self.d.check(
            unsafe {
                (self.d.api.cuMemcpyHtoDAsync_v2)(
                    dst,
                    bytes.as_ptr() as *const c_void,
                    bytes.len(),
                    stream.handle(),
                )
            },
            "cuMemcpyHtoDAsync",
        )
    }

    pub fn download_async(
        &self,
        offset: usize,
        out: &mut [u8],
        stream: &Stream<'_>,
    ) -> Result<(), CudaError> {
        let src = self.span(offset, out.len())?;
        if out.is_empty() {
            return Ok(());
        }
        self.d.check(
            unsafe {
                (self.d.api.cuMemcpyDtoHAsync_v2)(
                    out.as_mut_ptr() as *mut c_void,
                    src,
                    out.len(),
                    stream.handle(),
                )
            },
            "cuMemcpyDtoHAsync",
        )
    }

    pub fn copy_from(
        &self,
        offset: usize,
        src: DevicePtr,
        n: usize,
        stream: Option<&Stream<'_>>,
    ) -> Result<(), CudaError> {
        let dst = self.span(offset, n)?;
        if n == 0 {
            return Ok(());
        }
        match stream {
            Some(s) => self.d.check(
                unsafe { (self.d.api.cuMemcpyDtoDAsync_v2)(dst, src, n, s.handle()) },
                "cuMemcpyDtoDAsync",
            ),
            None => self.d.check(
                unsafe { (self.d.api.cuMemcpyDtoD_v2)(dst, src, n) },
                "cuMemcpyDtoD",
            ),
        }
    }

    pub fn fill8(&self, value: u8, stream: Option<&Stream<'_>>) -> Result<(), CudaError> {
        if self.len == 0 {
            return Ok(());
        }
        match stream {
            Some(s) => self.d.check(
                unsafe {
                    (self.d.api.cuMemsetD8Async)(self.ptr, value, self.len, s.handle())
                },
                "cuMemsetD8Async",
            ),
            None => self.d.check(
                unsafe { (self.d.api.cuMemsetD8_v2)(self.ptr, value, self.len) },
                "cuMemsetD8",
            ),
        }
    }

    /// Fills whole 32-bit words; the length must be a multiple of four.
    pub fn fill32(&self, value: u32, stream: Option<&Stream<'_>>) -> Result<(), CudaError> {
        if self.len % 4 != 0 {
            return Err(CudaError::Invalid);
        }
        if self.len == 0 {
            return Ok(());
        }
        let words = self.len / 4;
        match stream {
            Some(s) => self.d.check(
                unsafe {
                    (self.d.api.cuMemsetD32Async)(self.ptr, value, words, s.handle())
                },
                "cuMemsetD32Async",
            ),
            None => self.d.check(
                unsafe { (self.d.api.cuMemsetD32_v2)(self.ptr, value, words) },
                "cuMemsetD32",
            ),
        }
    }
}

impl Drop for DeviceBuffer<'_> {
    fn drop(&mut self) {
        if !self.borrowed {
            if self.ptr != 0 {
                unsafe {
                    let _ = (self.d.api.cuMemFree_v2)(self.ptr);
                }
            }
            freed_device(self.len);
        }
    }
}

/// Page-locked host memory: the only host memory an asynchronous copy can read or write without staging.
pub struct HostBuffer<'a> {
    d: &'a Driver,
    ptr: *mut c_void,
    len: usize,
}

impl<'a> HostBuffer<'a> {
    pub fn alloc(d: &'a Driver, len: usize) -> Result<Self, CudaError> {
        Self::alloc_flags(d, len, cuda_abi::HOST_ALLOC_PORTABLE)
    }

    /// Pinned memory kernels write directly (mapped into the device's address space).
    pub fn alloc_mapped(d: &'a Driver, len: usize) -> Result<Self, CudaError> {
        Self::alloc_flags(
            d,
            len,
            cuda_abi::HOST_ALLOC_PORTABLE | cuda_abi::HOST_ALLOC_DEVICEMAP,
        )
    }

    fn alloc_flags(d: &'a Driver, len: usize, flags: u32) -> Result<Self, CudaError> {
        if len == 0 {
            return Err(CudaError::Invalid);
        }
        let mut p: *mut c_void = null_mut();
        d.check(
            unsafe { (d.api.cuMemHostAlloc)(&mut p, len, flags) },
            "cuMemHostAlloc",
        )?;
        held_host(len);
        Ok(Self { d, ptr: p, len })
    }

    /// The device address of a mapped buffer.
    pub fn device(&self) -> Result<DevicePtr, CudaError> {
        let mut p: DevicePtr = 0;
        self.d.check(
            unsafe {
                (self.d.api.cuMemHostGetDevicePointer_v2)(&mut p, self.ptr, 0)
            },
            "cuMemHostGetDevicePointer",
        )?;
        Ok(p)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }

    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr as *mut u8, self.len) }
    }
}

impl Drop for HostBuffer<'_> {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.d.api.cuMemFreeHost)(self.ptr);
        }
        freed_host(self.len);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_accept_exact_bounds_and_reject_out_of_range() {
        assert_eq!(checked_span(0, 0, 0), Some(0));
        assert_eq!(checked_span(10, 0, 10), Some(0));
        assert_eq!(checked_span(10, 4, 6), Some(4));
        assert_eq!(checked_span(10, 4, 7), None);
        assert_eq!(checked_span(10, 11, 0), None);
        assert_eq!(checked_span(usize::MAX, 1, usize::MAX), None);
    }
}
