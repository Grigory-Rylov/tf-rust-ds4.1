//! CUDA driver API types and entry points as NVIDIA documents them (CUDA 12.0+ ABI), declared by hand.
//! Mirrors `cuda/abi.zig`.

use std::ffi::{c_char, c_int, c_uint, c_void};

pub type Result = c_int;
pub type Device = c_int;
pub type DevicePtr = u64;

pub type Context = *mut c_void;
pub type Module = *mut c_void;
pub type Function = *mut c_void;
pub type Stream = *mut c_void;
pub type Event = *mut c_void;
pub type Graph = *mut c_void;
pub type GraphNode = *mut c_void;
pub type GraphExec = *mut c_void;
pub type Kernel = *mut c_void;
pub type Ptr = *mut c_void;
pub type CPtr = *const c_void;
pub type Params = *mut *mut c_void;

pub const SUCCESS: Result = 0;
pub const ERROR_NOT_FOUND: Result = 500;
pub const ERROR_NOT_READY: Result = 600;

pub const STREAM_NON_BLOCKING: c_uint = 1;
pub const EVENT_DISABLE_TIMING: c_uint = 2;
pub const HOST_ALLOC_PORTABLE: c_uint = 1;
pub const HOST_ALLOC_DEVICEMAP: c_uint = 2;
pub const HOST_REGISTER_DEVICEMAP: c_uint = 2;
pub const HOST_REGISTER_IOMEMORY: c_uint = 4;

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureMode {
    Global = 0,
    ThreadLocal = 1,
    Relaxed = 2,
}

/// `cuStreamIsCapturing` status; values outside the known set are kept as-is.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CaptureStatus(pub i32);

impl CaptureStatus {
    pub const NONE: Self = Self(0);
    pub const ACTIVE: Self = Self(1);
    pub const INVALIDATED: Self = Self(2);
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DeviceAttribute {
    MaxThreadsPerBlock = 1,
    WarpSize = 10,
    ClockRate = 13,
    MultiprocessorCount = 16,
    Integrated = 18,
    L2CacheSize = 38,
    ComputeCapabilityMajor = 75,
    ComputeCapabilityMinor = 76,
    MaxSharedMemoryPerMultiprocessor = 81,
    MaxSharedMemoryPerBlockOptin = 97,
}

#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FunctionAttribute {
    MaxThreadsPerBlock = 0,
    SharedSizeBytes = 1,
    ConstSizeBytes = 2,
    LocalSizeBytes = 3,
    NumRegs = 4,
    PtxVersion = 5,
    BinaryVersion = 6,
    MaxDynamicSharedSizeBytes = 8,
    NonPortableClusterSizeAllowed = 14,
}

pub const FUNC_CACHE_PREFER_SHARED: c_int = 1;

#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaunchAttributeId {
    Cooperative = 2,
    ClusterDimension = 4,
    ClusterSchedulingPolicyPreference = 5,
    ProgrammaticStreamSerialization = 6,
    Priority = 8,
}

pub const CLUSTER_SCHEDULING_SPREAD: c_int = 1;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Dim3 {
    pub x: c_uint,
    pub y: c_uint,
    pub z: c_uint,
}

impl Default for Dim3 {
    fn default() -> Self {
        Self { x: 1, y: 1, z: 1 }
    }
}

/// `CUDA_MEMCPY2D` for device addresses (type 2): `height` rows of `width` bytes, each side's rows its pitch apart.
#[repr(C)]
pub struct Memcpy2D {
    pub src_x: usize,
    pub src_y: usize,
    pub src_type: c_int,
    pub src_host: *const c_void,
    pub src: DevicePtr,
    pub src_array: *mut c_void,
    pub src_pitch: usize,
    pub dst_x: usize,
    pub dst_y: usize,
    pub dst_type: c_int,
    pub dst_host: *mut c_void,
    pub dst: DevicePtr,
    pub dst_array: *mut c_void,
    pub dst_pitch: usize,
    pub width: usize,
    pub height: usize,
}

/// `CUlaunchAttributeValue`: a 64-byte union aligned for its pointer members.
#[repr(C)]
#[derive(Clone, Copy)]
pub union LaunchAttributeValue {
    pub pad: [u8; 64],
    pub align8: *mut c_void,
    pub int: c_int,
    pub cluster_dim: Dim3,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct LaunchAttribute {
    pub id: LaunchAttributeId,
    pub pad: [u8; 4],
    pub value: LaunchAttributeValue,
}

#[repr(C)]
pub struct LaunchConfig {
    pub grid_x: c_uint,
    pub grid_y: c_uint,
    pub grid_z: c_uint,
    pub block_x: c_uint,
    pub block_y: c_uint,
    pub block_z: c_uint,
    pub shared_bytes: c_uint,
    pub stream: Stream,
    pub attrs: *mut LaunchAttribute,
    pub num_attrs: c_uint,
}

/// `CUDA_KERNEL_NODE_PARAMS_v2`.
#[repr(C)]
pub struct KernelNodeParams {
    pub func: Function,
    pub grid_x: c_uint,
    pub grid_y: c_uint,
    pub grid_z: c_uint,
    pub block_x: c_uint,
    pub block_y: c_uint,
    pub block_z: c_uint,
    pub shared_bytes: c_uint,
    pub params: *mut *mut c_void,
    pub extra: *mut *mut c_void,
    pub kern: Kernel,
    pub ctx: Context,
}

/// `CUgraphExecUpdateResult`; values outside the known set are kept as-is.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExecUpdateResult(pub u32);

impl ExecUpdateResult {
    pub const SUCCESS: Self = Self(0);
    pub const ERROR: Self = Self(1);
    pub const TOPOLOGY_CHANGED: Self = Self(2);
    pub const NODE_TYPE_CHANGED: Self = Self(3);
    pub const FUNCTION_CHANGED: Self = Self(4);
    pub const PARAMETERS_CHANGED: Self = Self(5);
    pub const NOT_SUPPORTED: Self = Self(6);
    pub const UNSUPPORTED_FUNCTION_CHANGE: Self = Self(7);
    pub const ATTRIBUTES_CHANGED: Self = Self(8);
}

#[repr(C)]
pub struct ExecUpdateResultInfo {
    pub result: ExecUpdateResult,
    pub error_node: GraphNode,
    pub error_from_node: GraphNode,
}

pub const JIT_INFO_LOG_BUFFER: c_int = 3;
pub const JIT_INFO_LOG_BUFFER_SIZE: c_int = 4;
pub const JIT_ERROR_LOG_BUFFER: c_int = 5;
pub const JIT_ERROR_LOG_BUFFER_SIZE: c_int = 6;

/// Each field is the exact exported symbol, so the ABI is the one that symbol version documents.
#[allow(non_snake_case)]
pub struct Api {
    pub cuInit: unsafe extern "C" fn(c_uint) -> Result,
    pub cuDriverGetVersion: unsafe extern "C" fn(*mut c_int) -> Result,
    pub cuDeviceGet: unsafe extern "C" fn(*mut Device, c_int) -> Result,
    pub cuDeviceGetCount: unsafe extern "C" fn(*mut c_int) -> Result,
    pub cuDeviceGetName: unsafe extern "C" fn(*mut u8, c_int, Device) -> Result,
    pub cuDeviceGetAttribute: unsafe extern "C" fn(*mut c_int, DeviceAttribute, Device) -> Result,
    pub cuDeviceTotalMem_v2: unsafe extern "C" fn(*mut usize, Device) -> Result,
    pub cuDevicePrimaryCtxRetain: unsafe extern "C" fn(*mut Context, Device) -> Result,
    pub cuDevicePrimaryCtxRelease_v2: unsafe extern "C" fn(Device) -> Result,
    pub cuCtxSetCurrent: unsafe extern "C" fn(Context) -> Result,
    pub cuCtxGetCurrent: unsafe extern "C" fn(*mut Context) -> Result,
    pub cuCtxSynchronize: unsafe extern "C" fn() -> Result,
    pub cuMemGetInfo_v2: unsafe extern "C" fn(*mut usize, *mut usize) -> Result,
    pub cuMemAlloc_v2: unsafe extern "C" fn(*mut DevicePtr, usize) -> Result,
    pub cuMemFree_v2: unsafe extern "C" fn(DevicePtr) -> Result,
    pub cuMemHostAlloc: unsafe extern "C" fn(*mut Ptr, usize, c_uint) -> Result,
    pub cuMemHostGetDevicePointer_v2: unsafe extern "C" fn(*mut DevicePtr, Ptr, c_uint) -> Result,
    pub cuMemFreeHost: unsafe extern "C" fn(Ptr) -> Result,
    pub cuMemHostRegister_v2: unsafe extern "C" fn(Ptr, usize, c_uint) -> Result,
    pub cuMemHostUnregister: unsafe extern "C" fn(Ptr) -> Result,
    pub cuMemcpyHtoD_v2: unsafe extern "C" fn(DevicePtr, CPtr, usize) -> Result,
    pub cuMemcpyDtoH_v2: unsafe extern "C" fn(Ptr, DevicePtr, usize) -> Result,
    pub cuMemcpyDtoD_v2: unsafe extern "C" fn(DevicePtr, DevicePtr, usize) -> Result,
    pub cuMemcpyHtoDAsync_v2: unsafe extern "C" fn(DevicePtr, CPtr, usize, Stream) -> Result,
    pub cuMemcpyDtoHAsync_v2: unsafe extern "C" fn(Ptr, DevicePtr, usize, Stream) -> Result,
    pub cuMemcpyDtoDAsync_v2: unsafe extern "C" fn(DevicePtr, DevicePtr, usize, Stream) -> Result,
    pub cuMemcpy2DAsync_v2: unsafe extern "C" fn(*const Memcpy2D, Stream) -> Result,
    pub cuMemsetD8_v2: unsafe extern "C" fn(DevicePtr, u8, usize) -> Result,
    pub cuMemsetD32_v2: unsafe extern "C" fn(DevicePtr, c_uint, usize) -> Result,
    pub cuMemsetD8Async: unsafe extern "C" fn(DevicePtr, u8, usize, Stream) -> Result,
    pub cuMemsetD32Async: unsafe extern "C" fn(DevicePtr, c_uint, usize, Stream) -> Result,
    pub cuStreamCreate: unsafe extern "C" fn(*mut Stream, c_uint) -> Result,
    pub cuStreamDestroy_v2: unsafe extern "C" fn(Stream) -> Result,
    pub cuStreamSynchronize: unsafe extern "C" fn(Stream) -> Result,
    pub cuStreamWaitEvent: unsafe extern "C" fn(Stream, Event, c_uint) -> Result,
    pub cuStreamQuery: unsafe extern "C" fn(Stream) -> Result,
    pub cuEventCreate: unsafe extern "C" fn(*mut Event, c_uint) -> Result,
    pub cuEventDestroy_v2: unsafe extern "C" fn(Event) -> Result,
    pub cuEventRecord: unsafe extern "C" fn(Event, Stream) -> Result,
    pub cuEventSynchronize: unsafe extern "C" fn(Event) -> Result,
    pub cuEventQuery: unsafe extern "C" fn(Event) -> Result,
    pub cuEventElapsedTime: unsafe extern "C" fn(*mut f32, Event, Event) -> Result,
    pub cuModuleLoadData: unsafe extern "C" fn(*mut Module, CPtr) -> Result,
    pub cuModuleLoadDataEx: unsafe extern "C" fn(*mut Module, CPtr, c_uint, *mut c_int, *mut Ptr) -> Result,
    pub cuModuleUnload: unsafe extern "C" fn(Module) -> Result,
    pub cuModuleGetFunction: unsafe extern "C" fn(*mut Function, Module, *const c_char) -> Result,
    pub cuModuleGetGlobal_v2: unsafe extern "C" fn(*mut DevicePtr, *mut usize, Module, *const c_char) -> Result,
    pub cuFuncGetAttribute: unsafe extern "C" fn(*mut c_int, FunctionAttribute, Function) -> Result,
    pub cuFuncSetAttribute: unsafe extern "C" fn(Function, FunctionAttribute, c_int) -> Result,
    pub cuFuncSetCacheConfig: unsafe extern "C" fn(Function, c_int) -> Result,
    pub cuOccupancyMaxActiveBlocksPerMultiprocessor: unsafe extern "C" fn(*mut c_int, Function, c_int, usize) -> Result,
    pub cuLaunchKernel: unsafe extern "C" fn(Function, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, Stream, Params, Params) -> Result,
    pub cuLaunchKernelEx: unsafe extern "C" fn(*const LaunchConfig, Function, Params, Params) -> Result,
    pub cuStreamBeginCapture_v2: unsafe extern "C" fn(Stream, CaptureMode) -> Result,
    pub cuStreamEndCapture: unsafe extern "C" fn(Stream, *mut Graph) -> Result,
    pub cuStreamIsCapturing: unsafe extern "C" fn(Stream, *mut CaptureStatus) -> Result,
    pub cuGraphCreate: unsafe extern "C" fn(*mut Graph, c_uint) -> Result,
    pub cuGraphDestroy: unsafe extern "C" fn(Graph) -> Result,
    pub cuGraphAddKernelNode_v2: unsafe extern "C" fn(*mut GraphNode, Graph, *const GraphNode, usize, *const KernelNodeParams) -> Result,
    pub cuGraphKernelNodeGetParams_v2: unsafe extern "C" fn(GraphNode, *mut KernelNodeParams) -> Result,
    pub cuGraphKernelNodeSetParams_v2: unsafe extern "C" fn(GraphNode, *const KernelNodeParams) -> Result,
    pub cuGraphAddDependencies: unsafe extern "C" fn(Graph, *const GraphNode, *const GraphNode, usize) -> Result,
    pub cuGraphGetNodes: unsafe extern "C" fn(Graph, *mut GraphNode, *mut usize) -> Result,
    pub cuGraphInstantiateWithFlags: unsafe extern "C" fn(*mut GraphExec, Graph, u64) -> Result,
    pub cuGraphUpload: unsafe extern "C" fn(GraphExec, Stream) -> Result,
    pub cuGraphLaunch: unsafe extern "C" fn(GraphExec, Stream) -> Result,
    pub cuGraphExecDestroy: unsafe extern "C" fn(GraphExec) -> Result,
    pub cuGraphExecUpdate_v2: unsafe extern "C" fn(GraphExec, Graph, *mut ExecUpdateResultInfo) -> Result,
    pub cuGraphExecKernelNodeSetParams_v2: unsafe extern "C" fn(GraphExec, GraphNode, *const KernelNodeParams) -> Result,
    pub cuGetErrorName: unsafe extern "C" fn(Result, *mut *const c_char) -> Result,
    pub cuGetErrorString: unsafe extern "C" fn(Result, *mut *const c_char) -> Result,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launch_abi_structs_match_cuda_layouts() {
        assert_eq!(std::mem::size_of::<Dim3>(), 12);
        assert_eq!(std::mem::size_of::<LaunchAttribute>(), 72);
        assert_eq!(std::mem::offset_of!(LaunchAttribute, value), 8);
        assert_eq!(std::mem::size_of::<LaunchConfig>(), 56);
        assert_eq!(std::mem::offset_of!(LaunchConfig, stream), 32);
        assert_eq!(std::mem::size_of::<KernelNodeParams>(), 72);
        assert_eq!(std::mem::offset_of!(KernelNodeParams, params), 40);
        assert_eq!(std::mem::size_of::<ExecUpdateResultInfo>(), 24);
        assert_eq!(std::mem::size_of::<LaunchAttributeValue>(), 64);
        assert_eq!(std::mem::align_of::<LaunchAttributeValue>(), 8);
    }

    #[test]
    fn cuda_constants_match_headers() {
        assert_eq!(SUCCESS, 0);
        assert_eq!(ERROR_NOT_FOUND, 500);
        assert_eq!(ERROR_NOT_READY, 600);
        assert_eq!(STREAM_NON_BLOCKING, 1);
        assert_eq!(EVENT_DISABLE_TIMING, 2);
        assert_eq!(HOST_ALLOC_PORTABLE, 1);
        assert_eq!(HOST_ALLOC_DEVICEMAP, 2);
        assert_eq!(HOST_REGISTER_DEVICEMAP, 2);
        assert_eq!(HOST_REGISTER_IOMEMORY, 4);
        assert_eq!(FUNC_CACHE_PREFER_SHARED, 1);
        assert_eq!(CLUSTER_SCHEDULING_SPREAD, 1);
        assert_eq!(CaptureMode::Relaxed as i32, 2);
        assert_eq!(DeviceAttribute::MaxSharedMemoryPerBlockOptin as i32, 97);
        assert_eq!(FunctionAttribute::NonPortableClusterSizeAllowed as i32, 14);
        assert_eq!(LaunchAttributeId::ProgrammaticStreamSerialization as u32, 6);
        assert_eq!(ExecUpdateResult::ATTRIBUTES_CHANGED.0, 8);
    }
}
