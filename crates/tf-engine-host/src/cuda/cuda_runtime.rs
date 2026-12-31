//! CUDA context, streams, events, modules and kernel launches over `cuda_driver::Driver`.
//! Mirrors `cuda/{context,stream,module,launch}.zig`.

use std::ffi::{c_int, c_void, CStr, CString};
use std::marker::PhantomData;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::cuda_abi::{self, CaptureMode, CaptureStatus, Device, DevicePtr, Event as EventHandle, ExecUpdateResult, ExecUpdateResultInfo, Function as FunctionHandle, Graph as GraphHandle, GraphExec as GraphExecHandle, GraphNode, KernelNodeParams, LaunchAttribute, LaunchAttributeId, LaunchAttributeValue, Module as ModuleHandle, Stream as StreamHandle};
use crate::cuda_driver::{CudaError, Driver};
use crate::cuda_launch::{Args, Config};

static LAUNCH_COUNT: AtomicU64 = AtomicU64::new(0);

pub fn launch_count() -> u64 {
    LAUNCH_COUNT.load(Ordering::Relaxed)
}

/// `gpu_memory.fits`: whether a kernel's static plus dynamic shared memory fits a block's opt-in limit (Zig's
/// `fitShared` refuses an instance whose static + dynamic exceeds the device's max shared memory per block before
/// opting into dynamic shared memory).
pub fn shared_fits(static_bytes: u32, dynamic: u32, limit: u32) -> bool {
    static_bytes <= limit && dynamic <= limit - static_bytes
}

pub struct Context<'a> {
    d: &'a Driver,
    device: Device,
    handle: *mut c_void,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemInfo {
    pub free: usize,
    pub total: usize,
}

impl<'a> Context<'a> {
    pub fn new(d: &'a Driver, ordinal: c_int) -> Result<Self, CudaError> {
        let mut dev: Device = 0;
        d.check(unsafe { (d.api.cuDeviceGet)(&mut dev, ordinal) }, "cuDeviceGet")?;
        let mut ctx: *mut c_void = null_mut();
        d.check(
            unsafe { (d.api.cuDevicePrimaryCtxRetain)(&mut ctx, dev) },
            "cuDevicePrimaryCtxRetain",
        )?;
        if let Err(e) = d.check(unsafe { (d.api.cuCtxSetCurrent)(ctx) }, "cuCtxSetCurrent") {
            unsafe { (d.api.cuDevicePrimaryCtxRelease_v2)(dev) };
            return Err(e);
        }
        Ok(Self {
            d,
            device: dev,
            handle: ctx,
        })
    }

    pub fn make_current(&self) -> Result<(), CudaError> {
        self.d
            .check(unsafe { (self.d.api.cuCtxSetCurrent)(self.handle) }, "cuCtxSetCurrent")
    }

    pub fn synchronize(&self) -> Result<(), CudaError> {
        self.d
            .check(unsafe { (self.d.api.cuCtxSynchronize)() }, "cuCtxSynchronize")
    }

    pub fn attribute(&self, a: cuda_abi::DeviceAttribute) -> Result<c_int, CudaError> {
        let mut v: c_int = 0;
        self.d.check(
            unsafe { (self.d.api.cuDeviceGetAttribute)(&mut v, a, self.device) },
            "cuDeviceGetAttribute",
        )?;
        Ok(v)
    }

    pub fn capability(&self) -> Result<u32, CudaError> {
        let major = self.attribute(cuda_abi::DeviceAttribute::ComputeCapabilityMajor)?;
        let minor = self.attribute(cuda_abi::DeviceAttribute::ComputeCapabilityMinor)?;
        Ok((10 * major + minor) as u32)
    }

    pub fn name<'b>(&self, buf: &'b mut [u8]) -> Result<&'b [u8], CudaError> {
        if buf.len() < 2 {
            return Err(CudaError::Invalid);
        }
        let len = c_int::try_from(buf.len()).map_err(|_| CudaError::Invalid)?;
        self.d.check(
            unsafe { (self.d.api.cuDeviceGetName)(buf.as_mut_ptr(), len, self.device) },
            "cuDeviceGetName",
        )?;
        let end = buf.iter().position(|b| *b == 0).unwrap_or(buf.len());
        Ok(&buf[..end])
    }

    pub fn mem_info(&self) -> Result<MemInfo, CudaError> {
        let mut free = 0usize;
        let mut total = 0usize;
        self.d.check(
            unsafe { (self.d.api.cuMemGetInfo_v2)(&mut free, &mut total) },
            "cuMemGetInfo",
        )?;
        Ok(MemInfo { free, total })
    }
}

impl Drop for Context<'_> {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.d.api.cuCtxSynchronize)();
            let _ = (self.d.api.cuDevicePrimaryCtxRelease_v2)(self.device);
        }
    }
}

pub struct Stream<'a> {
    d: &'a Driver,
    handle: StreamHandle,
}

impl<'a> Stream<'a> {
    pub fn new(d: &'a Driver, non_blocking: bool) -> Result<Self, CudaError> {
        let mut s: StreamHandle = null_mut();
        let flags = if non_blocking {
            cuda_abi::STREAM_NON_BLOCKING
        } else {
            0
        };
        d.check(
            unsafe { (d.api.cuStreamCreate)(&mut s, flags) },
            "cuStreamCreate",
        )?;
        Ok(Self { d, handle: s })
    }

    pub fn handle(&self) -> StreamHandle {
        self.handle
    }

    pub fn synchronize(&self) -> Result<(), CudaError> {
        self.d
            .check(unsafe { (self.d.api.cuStreamSynchronize)(self.handle) }, "cuStreamSynchronize")
    }

    pub fn done(&self) -> Result<bool, CudaError> {
        match self.d.check(
            unsafe { (self.d.api.cuStreamQuery)(self.handle) },
            "cuStreamQuery",
        ) {
            Ok(()) => Ok(true),
            Err(CudaError::NotReady) => Ok(false),
            Err(e) => Err(e),
        }
    }

    pub fn wait(&self, event: &Event<'_>) -> Result<(), CudaError> {
        self.d.check(
            unsafe { (self.d.api.cuStreamWaitEvent)(self.handle, event.handle, 0) },
            "cuStreamWaitEvent",
        )
    }
}

impl Drop for Stream<'_> {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.d.api.cuStreamDestroy_v2)(self.handle);
        }
    }
}

pub struct Event<'a> {
    d: &'a Driver,
    handle: EventHandle,
}

impl<'a> Event<'a> {
    pub fn new(d: &'a Driver, timing: bool) -> Result<Self, CudaError> {
        let mut e: EventHandle = null_mut();
        let flags = if timing { 0 } else { cuda_abi::EVENT_DISABLE_TIMING };
        d.check(
            unsafe { (d.api.cuEventCreate)(&mut e, flags) },
            "cuEventCreate",
        )?;
        Ok(Self { d, handle: e })
    }

    pub fn record(&self, stream: &Stream<'_>) -> Result<(), CudaError> {
        self.d.check(
            unsafe { (self.d.api.cuEventRecord)(self.handle, stream.handle) },
            "cuEventRecord",
        )
    }

    pub fn synchronize(&self) -> Result<(), CudaError> {
        self.d
            .check(unsafe { (self.d.api.cuEventSynchronize)(self.handle) }, "cuEventSynchronize")
    }

    pub fn done(&self) -> Result<bool, CudaError> {
        match self.d.check(
            unsafe { (self.d.api.cuEventQuery)(self.handle) },
            "cuEventQuery",
        ) {
            Ok(()) => Ok(true),
            Err(CudaError::NotReady) => Ok(false),
            Err(e) => Err(e),
        }
    }

    /// Milliseconds between two recorded timing events (about 0.5 us resolution).
    pub fn elapsed_ms(start: &Event<'_>, end: &Event<'_>) -> Result<f32, CudaError> {
        let mut ms: f32 = 0.0;
        start.d.check(
            unsafe { (start.d.api.cuEventElapsedTime)(&mut ms, start.handle, end.handle) },
            "cuEventElapsedTime",
        )?;
        Ok(ms)
    }
}

impl Drop for Event<'_> {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.d.api.cuEventDestroy_v2)(self.handle);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Global {
    pub ptr: DevicePtr,
    pub len: usize,
}

#[repr(align(16))]
#[derive(Clone, Copy)]
struct Align16(#[allow(dead_code)] [u8; 16]);

/// A 16-byte aligned copy of a cubin or fatbin image: the driver's `cuModuleLoadData` wants the image pointer
/// 8-byte aligned, while `include_bytes!` statics (the embedded fatbins) and some file buffers are only
/// 1-byte aligned.
pub(crate) struct AlignedImage {
    blocks: Vec<Align16>,
    len: usize,
}

impl AlignedImage {
    pub(crate) fn from_bytes(bytes: &[u8]) -> Self {
        let n = (bytes.len() + 15) / 16;
        let mut blocks = vec![Align16([0u8; 16]); n];
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                blocks.as_mut_ptr() as *mut u8,
                bytes.len(),
            );
        }
        Self {
            blocks,
            len: bytes.len(),
        }
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.blocks.as_ptr() as *const u8, self.len) }
    }
}

pub struct Module<'a> {
    d: &'a Driver,
    handle: ModuleHandle,
}

impl<'a> Module<'a> {
    /// A cubin or fatbin image; the driver picks the SASS for this device. An image the caller did not align
    /// 8-byte (an `include_bytes!` fatbin, say) is copied into an aligned buffer first.
    pub fn load(d: &'a Driver, image: &[u8]) -> Result<Self, CudaError> {
        if image.is_empty() {
            return Err(CudaError::Invalid);
        }
        let aligned;
        let image = if (image.as_ptr() as usize) % 8 == 0 {
            image
        } else {
            aligned = AlignedImage::from_bytes(image);
            aligned.bytes()
        };
        let mut m: ModuleHandle = null_mut();
        d.check(
            unsafe { (d.api.cuModuleLoadData)(&mut m, image.as_ptr() as *const c_void) },
            "cuModuleLoadData",
        )?;
        Ok(Self { d, handle: m })
    }

    /// PTX text JIT-compiled by the driver; its error log is written into `log` on failure.
    pub fn load_ptx(d: &'a Driver, ptx: &CStr, log: &mut [u8]) -> Result<Self, CudaError> {
        log.fill(0);
        let mut opts = [
            cuda_abi::JIT_ERROR_LOG_BUFFER,
            cuda_abi::JIT_ERROR_LOG_BUFFER_SIZE,
        ];
        let mut vals: [*mut c_void; 2] = [
            log.as_mut_ptr() as *mut c_void,
            log.len() as *mut c_void,
        ];
        let mut m: ModuleHandle = null_mut();
        d.check(
            unsafe {
                (d.api.cuModuleLoadDataEx)(
                    &mut m,
                    ptx.as_ptr() as *const c_void,
                    2,
                    opts.as_mut_ptr(),
                    vals.as_mut_ptr(),
                )
            },
            "cuModuleLoadDataEx",
        )?;
        Ok(Self { d, handle: m })
    }

    pub fn function<'m>(&'m self, name: &str) -> Result<Function<'m>, CudaError> {
        let cname = CString::new(name).map_err(|_| CudaError::Invalid)?;
        let mut f: FunctionHandle = null_mut();
        self.d.check(
            unsafe { (self.d.api.cuModuleGetFunction)(&mut f, self.handle, cname.as_ptr()) },
            "cuModuleGetFunction",
        )?;
        Ok(Function {
            d: self.d,
            handle: f,
            _borrow: PhantomData,
        })
    }

    pub fn global(&self, name: &str) -> Result<Global, CudaError> {
        let cname = CString::new(name).map_err(|_| CudaError::Invalid)?;
        let mut g = Global { ptr: 0, len: 0 };
        self.d.check(
            unsafe {
                (self.d.api.cuModuleGetGlobal_v2)(
                    &mut g.ptr,
                    &mut g.len,
                    self.handle,
                    cname.as_ptr(),
                )
            },
            "cuModuleGetGlobal",
        )?;
        Ok(g)
    }
}

impl Drop for Module<'_> {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.d.api.cuModuleUnload)(self.handle);
        }
    }
}

pub struct Function<'a> {
    d: &'a Driver,
    handle: FunctionHandle,
    _borrow: PhantomData<&'a ()>,
}

impl<'a> Function<'a> {
    pub fn attribute(&self, a: cuda_abi::FunctionAttribute) -> Result<c_int, CudaError> {
        let mut v: c_int = 0;
        self.d.check(
            unsafe { (self.d.api.cuFuncGetAttribute)(&mut v, a, self.handle) },
            "cuFuncGetAttribute",
        )?;
        Ok(v)
    }

    pub fn set_attribute(
        &self,
        a: cuda_abi::FunctionAttribute,
        value: c_int,
    ) -> Result<(), CudaError> {
        self.d.check(
            unsafe { (self.d.api.cuFuncSetAttribute)(self.handle, a, value) },
            "cuFuncSetAttribute",
        )
    }

    /// Prefers the shared-memory carveout for a kernel whose dynamic shared memory exceeds 48 KiB.
    pub fn cache_config_prefer_shared(&self) -> Result<(), CudaError> {
        self.d.check(
            unsafe {
                (self.d.api.cuFuncSetCacheConfig)(
                    self.handle,
                    cuda_abi::FUNC_CACHE_PREFER_SHARED,
                )
            },
            "cuFuncSetCacheConfig",
        )
    }

    /// Resident blocks an SM holds of this kernel at `threads` a block and `shared` dynamic bytes.
    pub fn occupancy(&self, threads: u32, shared: usize) -> Result<u32, CudaError> {
        let threads = c_int::try_from(threads).map_err(|_| CudaError::Invalid)?;
        let mut n: c_int = 0;
        self.d.check(
            unsafe {
                (self.d.api.cuOccupancyMaxActiveBlocksPerMultiprocessor)(
                    &mut n,
                    self.handle,
                    threads,
                    shared,
                )
            },
            "cuOccupancyMaxActiveBlocksPerMultiprocessor",
        )?;
        Ok(n.max(0) as u32)
    }

    /// Dynamic shared memory above 48 KiB must be opted into per kernel before launch.
    pub fn allow_dynamic_shared(&self, bytes: u32) -> Result<(), CudaError> {
        let bytes = c_int::try_from(bytes).map_err(|_| CudaError::Invalid)?;
        self.set_attribute(
            cuda_abi::FunctionAttribute::MaxDynamicSharedSizeBytes,
            bytes,
        )
    }

    /// cuLaunchKernel for plain launches, cuLaunchKernelEx when a cluster, PDL or cooperative attribute is set.
    pub fn launch(
        &self,
        cfg: Config,
        stream: &Stream<'_>,
        args: &mut Args,
    ) -> Result<(), CudaError> {
        cfg.validate().map_err(|_| CudaError::Invalid)?;
        LAUNCH_COUNT.fetch_add(1, Ordering::Relaxed);
        let g = cfg.grid;
        let b = cfg.block;
        let params = args.pointers().unwrap_or(null_mut());
        if cfg.plain() {
            return self.d.check(
                unsafe {
                    (self.d.api.cuLaunchKernel)(
                        self.handle,
                        g.x,
                        g.y,
                        g.z,
                        b.x,
                        b.y,
                        b.z,
                        cfg.shared,
                        stream.handle,
                        params,
                        null_mut(),
                    )
                },
                "cuLaunchKernel",
            );
        }
        let mut attrs = [LaunchAttribute {
            id: LaunchAttributeId::Cooperative,
            pad: [0; 4],
            value: LaunchAttributeValue { pad: [0; 64] },
        }; 4];
        let n = cfg.fill_attributes(&mut attrs);
        let lc = cfg.launch_config(stream.handle, attrs.as_mut_ptr(), n as u32);
        self.d.check(
            unsafe { (self.d.api.cuLaunchKernelEx)(&lc, self.handle, params, null_mut()) },
            "cuLaunchKernelEx",
        )
    }
}

/// Starts capturing `stream`; every launch on it is recorded until `end_capture`, nothing runs.
pub fn begin_capture(stream: &Stream<'_>, mode: CaptureMode) -> Result<(), CudaError> {
    stream.d.check(
        unsafe { (stream.d.api.cuStreamBeginCapture_v2)(stream.handle, mode) },
        "cuStreamBeginCapture",
    )
}

/// Ends the capture; an invalidated capture returns an error and no graph.
pub fn end_capture<'a>(stream: &Stream<'a>) -> Result<Graph<'a>, CudaError> {
    let mut g: GraphHandle = null_mut();
    stream.d.check(
        unsafe { (stream.d.api.cuStreamEndCapture)(stream.handle, &mut g) },
        "cuStreamEndCapture",
    )?;
    Ok(Graph {
        d: stream.d,
        handle: g,
    })
}

pub fn capture_status(stream: &Stream<'_>) -> Result<CaptureStatus, CudaError> {
    let mut status = CaptureStatus::NONE;
    stream.d.check(
        unsafe { (stream.d.api.cuStreamIsCapturing)(stream.handle, &mut status) },
        "cuStreamIsCapturing",
    )?;
    Ok(status)
}

pub(crate) fn graph_config_ok(cfg: Config) -> Result<(), CudaError> {
    cfg.validate().map_err(|_| CudaError::Invalid)?;
    if cfg.cluster.is_some() || cfg.pdl || cfg.cooperative {
        return Err(CudaError::Invalid);
    }
    Ok(())
}

fn node_params(
    f: &Function<'_>,
    cfg: Config,
    args: &mut Args,
) -> Result<KernelNodeParams, CudaError> {
    graph_config_ok(cfg)?;
    Ok(KernelNodeParams {
        func: f.handle,
        grid_x: cfg.grid.x,
        grid_y: cfg.grid.y,
        grid_z: cfg.grid.z,
        block_x: cfg.block.x,
        block_y: cfg.block.y,
        block_z: cfg.block.z,
        shared_bytes: cfg.shared,
        params: args.pointers().unwrap_or(null_mut()),
        extra: null_mut(),
        kern: null_mut(),
        ctx: null_mut(),
    })
}

/// A CUDA graph: captured from a stream or built node by node, instantiated once, replayed and updated in place.
pub struct Graph<'a> {
    d: &'a Driver,
    handle: GraphHandle,
}

impl<'a> Graph<'a> {
    pub fn new(d: &'a Driver) -> Result<Self, CudaError> {
        let mut g: GraphHandle = null_mut();
        d.check(unsafe { (d.api.cuGraphCreate)(&mut g, 0) }, "cuGraphCreate")?;
        Ok(Self { d, handle: g })
    }

    /// A kernel node after `deps`; the driver copies the argument values, so `args` may change afterwards.
    pub fn add_kernel(
        &self,
        deps: &[GraphNode],
        f: &Function<'_>,
        cfg: Config,
        args: &mut Args,
    ) -> Result<GraphNode, CudaError> {
        let p = node_params(f, cfg, args)?;
        let mut n: GraphNode = null_mut();
        self.d.check(
            unsafe {
                (self.d.api.cuGraphAddKernelNode_v2)(
                    &mut n,
                    self.handle,
                    if deps.is_empty() {
                        std::ptr::null()
                    } else {
                        deps.as_ptr()
                    },
                    deps.len(),
                    &p,
                )
            },
            "cuGraphAddKernelNode",
        )?;
        Ok(n)
    }

    /// New arguments or geometry for a node of this (template) graph.
    pub fn set_kernel(
        &self,
        node: GraphNode,
        f: &Function<'_>,
        cfg: Config,
        args: &mut Args,
    ) -> Result<(), CudaError> {
        let p = node_params(f, cfg, args)?;
        self.d.check(
            unsafe { (self.d.api.cuGraphKernelNodeSetParams_v2)(node, &p) },
            "cuGraphKernelNodeSetParams",
        )
    }

    pub fn depend(&self, from: GraphNode, to: GraphNode) -> Result<(), CudaError> {
        let a = [from];
        let b = [to];
        self.d.check(
            unsafe { (self.d.api.cuGraphAddDependencies)(self.handle, a.as_ptr(), b.as_ptr(), 1) },
            "cuGraphAddDependencies",
        )
    }

    pub fn node_count(&self) -> Result<usize, CudaError> {
        let mut n: usize = 0;
        self.d.check(
            unsafe { (self.d.api.cuGraphGetNodes)(self.handle, null_mut(), &mut n) },
            "cuGraphGetNodes",
        )?;
        Ok(n)
    }

    /// Fills `out` with the graph's nodes (capture order for captured graphs) and returns their count.
    pub fn nodes(&self, out: &mut [GraphNode]) -> Result<usize, CudaError> {
        let mut n = out.len();
        self.d.check(
            unsafe { (self.d.api.cuGraphGetNodes)(self.handle, out.as_mut_ptr(), &mut n) },
            "cuGraphGetNodes",
        )?;
        Ok(n.min(out.len()))
    }

    pub fn instantiate(&self) -> Result<Exec<'a>, CudaError> {
        let mut e: GraphExecHandle = null_mut();
        self.d.check(
            unsafe { (self.d.api.cuGraphInstantiateWithFlags)(&mut e, self.handle, 0) },
            "cuGraphInstantiateWithFlags",
        )?;
        Ok(Exec {
            d: self.d,
            handle: e,
        })
    }
}

impl Drop for Graph<'_> {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.d.api.cuGraphDestroy)(self.handle);
        }
    }
}

pub struct Exec<'a> {
    d: &'a Driver,
    handle: GraphExecHandle,
}

impl<'a> Exec<'a> {
    /// Moves the graph's work to the device ahead of the first launch.
    pub fn upload(&self, stream: &Stream<'_>) -> Result<(), CudaError> {
        self.d.check(
            unsafe { (self.d.api.cuGraphUpload)(self.handle, stream.handle) },
            "cuGraphUpload",
        )
    }

    pub fn launch_on(&self, stream: &Stream<'_>) -> Result<(), CudaError> {
        self.d.check(
            unsafe { (self.d.api.cuGraphLaunch)(self.handle, stream.handle) },
            "cuGraphLaunch",
        )
    }

    /// Changes one kernel node's arguments or geometry in the executable graph without rebuilding it.
    pub fn set_kernel(
        &self,
        node: GraphNode,
        f: &Function<'_>,
        cfg: Config,
        args: &mut Args,
    ) -> Result<(), CudaError> {
        let p = node_params(f, cfg, args)?;
        self.d.check(
            unsafe { (self.d.api.cuGraphExecKernelNodeSetParams_v2)(self.handle, node, &p) },
            "cuGraphExecKernelNodeSetParams",
        )
    }

    /// Takes every node's parameters from `g`, which must have the same topology.
    pub fn update(&self, g: &Graph<'_>) -> Result<ExecUpdateResult, CudaError> {
        let mut info = ExecUpdateResultInfo {
            result: ExecUpdateResult::SUCCESS,
            error_node: null_mut(),
            error_from_node: null_mut(),
        };
        let res = unsafe {
            (self.d.api.cuGraphExecUpdate_v2)(self.handle, g.handle, &mut info)
        };
        if res == cuda_abi::SUCCESS {
            return Ok(info.result);
        }
        if info.result != ExecUpdateResult::SUCCESS {
            return Ok(info.result);
        }
        self.d.check(res, "cuGraphExecUpdate")?;
        Ok(info.result)
    }
}

impl Drop for Exec<'_> {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.d.api.cuGraphExecDestroy)(self.handle);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda_abi::Dim3;

    #[test]
    fn shared_fits_mirrors_gpu_memory_fits() {
        // GB10 (sm_121): 101376 B opt-in, 528 B static + 107520 B dynamic refused, 528 + 100000 fits
        assert!(!shared_fits(528, 107520, 101376));
        assert!(shared_fits(528, 100000, 101376));
        assert!(shared_fits(0, 101376, 101376));
        assert!(!shared_fits(0, 101377, 101376));
        assert!(!shared_fits(101377, 0, 101376));
        assert!(shared_fits(101376, 0, 101376));
    }

    #[test]
    fn graph_nodes_refuse_extended_launch_attributes() {
        let base = Config {
            grid: Dim3 { x: 1, y: 1, z: 1 },
            block: Dim3 { x: 32, y: 1, z: 1 },
            ..Config::default()
        };
        assert!(graph_config_ok(base).is_ok());
        assert!(graph_config_ok(Config { pdl: true, ..base }).is_err());
        assert!(graph_config_ok(Config { cooperative: true, ..base }).is_err());
        assert!(graph_config_ok(Config { cluster: Some(Dim3 { x: 2, y: 1, z: 1 }), ..base }).is_err());
        assert!(graph_config_ok(Config { grid: Dim3 { x: 0, y: 1, z: 1 }, ..base }).is_err());
    }

    #[test]
    fn aligned_image_copies_an_unaligned_slice_16_aligned() {
        let src: Vec<u8> = (0..1000u32).map(|i| (i % 251) as u8).collect();
        let odd = &src[1..];
        assert_ne!(odd.as_ptr() as usize % 8, 0);
        let img = AlignedImage::from_bytes(odd);
        assert_eq!(img.bytes().as_ptr() as usize % 16, 0);
        assert_eq!(img.bytes(), odd);
    }
}
