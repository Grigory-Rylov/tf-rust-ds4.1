//! Kernel launches: argument values packed where cuLaunchKernel reads them, plus extended launch attributes.
//! Mirrors the pure parts of `cuda/launch.zig`.

use std::ffi::c_void;
use std::ptr::null_mut;

use crate::cuda_abi::{
    self, Dim3, LaunchAttribute, LaunchAttributeId, LaunchAttributeValue, LaunchConfig,
};

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum LaunchError {
    #[error("Invalid")]
    Invalid,
}

/// Rows a row kernel's call takes as decode-sized: one row spread over small blocks, as Triton's tuned glue does.
pub const FEW_ROWS: usize = 16;

/// Threads a block for a row kernel: `few` for decode-sized calls, `many` for prompt rows.
pub fn row_threads(rows: usize, many: u32, few: u32) -> u32 {
    if rows <= FEW_ROWS {
        few
    } else {
        many
    }
}

#[repr(align(16))]
#[derive(Clone)]
struct Storage([u8; Args::MAX_BYTES]);

impl Storage {
    fn new() -> Self {
        Self([0u8; Args::MAX_BYTES])
    }
}

/// Argument values in kernel order; each must have exactly the C type of its kernel parameter.
pub struct Args {
    storage: Storage,
    offsets: [u16; Self::MAX_ARGS],
    sizes: [u16; Self::MAX_ARGS],
    ptrs: [*mut c_void; Self::MAX_ARGS],
    used: usize,
    count: usize,
}

impl Clone for Args {
    fn clone(&self) -> Self {
        Self {
            storage: self.storage.clone(),
            offsets: self.offsets,
            sizes: self.sizes,
            ptrs: [null_mut(); Self::MAX_ARGS],
            used: self.used,
            count: self.count,
        }
    }
}

impl Default for Args {
    fn default() -> Self {
        Self::new()
    }
}

impl Args {
    pub const MAX_ARGS: usize = 48;
    pub const MAX_BYTES: usize = 2048;

    pub fn new() -> Self {
        Self {
            storage: Storage::new(),
            offsets: [0; Self::MAX_ARGS],
            sizes: [0; Self::MAX_ARGS],
            ptrs: [null_mut(); Self::MAX_ARGS],
            used: 0,
            count: 0,
        }
    }

    /// Copies `value` (a pointer-sized address, scalar, or extern struct passed by value) at its C alignment.
    pub fn add<T: Copy>(&mut self, value: T) {
        let size = std::mem::size_of::<T>();
        let align = std::mem::align_of::<T>();
        assert!(size > 0);
        let at = (self.used + align - 1) / align * align;
        assert!(self.count < Self::MAX_ARGS);
        assert!(at.checked_add(size).is_some_and(|end| end <= Self::MAX_BYTES));
        unsafe {
            let src = &value as *const T as *const u8;
            std::ptr::copy_nonoverlapping(src, self.storage.0.as_mut_ptr().add(at), size);
        }
        self.offsets[self.count] = at as u16;
        self.sizes[self.count] = size as u16;
        self.count += 1;
        self.used = at + size;
    }

    /// Argument `i` read back as an unsigned integer (4- and 8-byte values only).
    pub fn integer(&self, i: usize) -> Option<u64> {
        if i >= self.count {
            return None;
        }
        let at = self.offsets[i] as usize;
        match self.sizes[i] {
            4 => Some(u32::from_le_bytes(
                self.storage.0[at..at + 4].try_into().ok()?,
            ) as u64),
            8 => Some(u64::from_le_bytes(
                self.storage.0[at..at + 8].try_into().ok()?,
            )),
            _ => None,
        }
    }

    /// The address array, rebuilt here so a moved Args never hands out stale addresses.
    pub fn pointers(&mut self) -> Option<*mut *mut c_void> {
        if self.count == 0 {
            return None;
        }
        for i in 0..self.count {
            let off = self.offsets[i] as usize;
            self.ptrs[i] = unsafe { self.storage.0.as_mut_ptr().add(off) as *mut c_void };
        }
        Some(self.ptrs.as_mut_ptr())
    }

    pub fn len(&self) -> usize {
        self.count
    }

    pub fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub fn offset(&self, i: usize) -> Option<usize> {
        (i < self.count).then(|| self.offsets[i] as usize)
    }

    pub fn size(&self, i: usize) -> Option<usize> {
        (i < self.count).then(|| self.sizes[i] as usize)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub grid: Dim3,
    pub block: Dim3,
    pub shared: u32,
    pub cluster: Option<Dim3>,
    pub cluster_spread: bool,
    pub pdl: bool,
    pub cooperative: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            grid: Dim3::default(),
            block: Dim3::default(),
            shared: 0,
            cluster: None,
            cluster_spread: false,
            pdl: false,
            cooperative: false,
        }
    }
}

impl Config {
    pub fn plain(self) -> bool {
        self.cluster.is_none() && !self.pdl && !self.cooperative
    }

    pub fn validate(self) -> Result<(), LaunchError> {
        let g = self.grid;
        let b = self.block;
        if g.x == 0 || g.y == 0 || g.z == 0 || b.x == 0 || b.y == 0 || b.z == 0 {
            return Err(LaunchError::Invalid);
        }
        if b.x as u64 * b.y as u64 * b.z as u64 > 1024 {
            return Err(LaunchError::Invalid);
        }
        Ok(())
    }

    /// Fill `out` with the extended launch attributes; returns their count.
    pub fn fill_attributes(self, out: &mut [LaunchAttribute; 4]) -> usize {
        let mut n = 0usize;
        let attr = |id| LaunchAttribute {
            id,
            pad: [0; 4],
            value: LaunchAttributeValue { pad: [0; 64] },
        };
        if self.pdl {
            let mut a = attr(LaunchAttributeId::ProgrammaticStreamSerialization);
            a.value.int = 1;
            out[n] = a;
            n += 1;
        }
        if self.cooperative {
            let mut a = attr(LaunchAttributeId::Cooperative);
            a.value.int = 1;
            out[n] = a;
            n += 1;
        }
        if let Some(c) = self.cluster {
            let mut a = attr(LaunchAttributeId::ClusterDimension);
            a.value.cluster_dim = c;
            out[n] = a;
            n += 1;
            if self.cluster_spread {
                let mut a = attr(LaunchAttributeId::ClusterSchedulingPolicyPreference);
                a.value.int = cuda_abi::CLUSTER_SCHEDULING_SPREAD;
                out[n] = a;
                n += 1;
            }
        }
        n
    }

    /// The `CUlaunchConfig` for an extended launch, borrowing `attrs` until the call.
    pub fn launch_config(
        self,
        stream: *mut c_void,
        attrs: *mut LaunchAttribute,
        num_attrs: u32,
    ) -> LaunchConfig {
        LaunchConfig {
            grid_x: self.grid.x,
            grid_y: self.grid.y,
            grid_z: self.grid.z,
            block_x: self.block.x,
            block_y: self.block.y,
            block_z: self.block.z,
            shared_bytes: self.shared,
            stream,
            attrs,
            num_attrs,
        }
    }
}

/// A kernel launch: its function name, grid/block/shared config and packed arguments.
pub struct LaunchPlan {
    pub function: String,
    pub config: Config,
    pub args: Args,
}

impl LaunchPlan {
    pub fn new(function: impl Into<String>, config: Config, args: Args) -> Self {
        Self {
            function: function.into(),
            config,
            args,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn args_keep_c_alignment_and_sizes() {
        let mut a = Args::new();
        a.add(0x1122_3344_5566_7788u64);
        a.add(-3i32);
        a.add(true);
        a.add(2.5f64);
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct S {
            p: u64,
            n: i32,
            s: f32,
        }
        a.add(S { p: 7, n: 8, s: 9.0 });
        assert_eq!(a.len(), 5);
        let offsets: Vec<usize> = (0..5).map(|i| a.offset(i).unwrap()).collect();
        assert_eq!(offsets, vec![0, 8, 12, 16, 24]);
        let sizes: Vec<usize> = (0..5).map(|i| a.size(i).unwrap()).collect();
        assert_eq!(sizes, vec![8, 4, 1, 8, 16]);
        assert_eq!(a.integer(0), Some(0x1122_3344_5566_7788));
        assert_eq!(a.integer(1), Some((-3i32) as u32 as u64));
        assert_eq!(a.integer(2), None);
        let ptrs = a.pointers().unwrap();
        let arr = unsafe { std::slice::from_raw_parts_mut(ptrs, a.len()) };
        assert_eq!(unsafe { *(arr[1] as *const i32) }, -3);
        assert_eq!(unsafe { *(arr[3] as *const f64) }, 2.5);
        assert_eq!(unsafe { *(arr[4] as *const S) }.p, 7);
        let mut cloned = a.clone();
        let cptrs = cloned.pointers().unwrap();
        let carr = unsafe { std::slice::from_raw_parts_mut(cptrs, cloned.len()) };
        assert_eq!(unsafe { *(carr[4] as *const S) }.p, 7);
        assert_eq!(unsafe { *(carr[4] as *const S) }.s, 9.0);
        assert_eq!(unsafe { *(carr[3] as *const f64) }, 2.5);
        let mut empty = Args::new();
        assert!(empty.pointers().is_none());
    }

    #[test]
    fn config_validation_and_extended_attributes() {
        let plain = Config::default();
        assert!(plain.plain());
        assert_eq!(plain.validate(), Ok(()));
        let mut bad = Config::default();
        bad.grid.x = 0;
        assert_eq!(bad.validate(), Err(LaunchError::Invalid));
        let mut too_many = Config::default();
        too_many.block = Dim3 { x: 32, y: 32, z: 2 };
        assert_eq!(too_many.validate(), Err(LaunchError::Invalid));
        let mut attrs = [LaunchAttribute {
            id: LaunchAttributeId::Cooperative,
            pad: [0; 4],
            value: LaunchAttributeValue { pad: [0; 64] },
        }; 4];
        let cfg = Config {
            grid: Dim3 { x: 2, y: 1, z: 1 },
            block: Dim3 { x: 256, y: 1, z: 1 },
            shared: 1024,
            cluster: Some(Dim3 { x: 1, y: 1, z: 4 }),
            cluster_spread: true,
            pdl: true,
            cooperative: true,
        };
        assert!(!cfg.plain());
        let n = cfg.fill_attributes(&mut attrs);
        assert_eq!(n, 4);
        assert_eq!(attrs[0].id, LaunchAttributeId::ProgrammaticStreamSerialization);
        assert_eq!(unsafe { attrs[0].value.int }, 1);
        assert!(unsafe { attrs[0].value.pad }[4..].iter().all(|b| *b == 0));
        assert_eq!(attrs[1].id, LaunchAttributeId::Cooperative);
        assert_eq!(attrs[2].id, LaunchAttributeId::ClusterDimension);
        assert_eq!(unsafe { attrs[2].value.cluster_dim }, Dim3 { x: 1, y: 1, z: 4 });
        assert!(unsafe { attrs[2].value.pad }[12..].iter().all(|b| *b == 0));
        assert_eq!(attrs[3].id, LaunchAttributeId::ClusterSchedulingPolicyPreference);
        assert_eq!(unsafe { attrs[3].value.int }, 1);
        let lc = cfg.launch_config(null_mut(), attrs.as_mut_ptr(), n as u32);
        assert_eq!(lc.grid_x, 2);
        assert_eq!(lc.block_x, 256);
        assert_eq!(lc.shared_bytes, 1024);
        assert_eq!(lc.num_attrs, 4);
    }

    #[test]
    fn row_threads_switches_at_few_rows() {
        assert_eq!(row_threads(1, 256, 64), 64);
        assert_eq!(row_threads(FEW_ROWS, 256, 64), 64);
        assert_eq!(row_threads(FEW_ROWS + 1, 256, 64), 256);
    }
}
