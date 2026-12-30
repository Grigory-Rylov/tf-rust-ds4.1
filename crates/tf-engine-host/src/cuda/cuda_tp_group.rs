//! A tensor-parallel group over NCCL: NCCL_COMM_ID gives every rank the same id; rows meet in rank order.
//! Mirrors `cuda/tp_group.zig`.

use std::ptr::null_mut;

use crate::cuda_driver::Driver;
use crate::cuda_memory::DeviceBuffer;
use crate::cuda_nccl::{Comm, DataType, Library, NcclError, UniqueId};
use crate::cuda_runtime::Stream;

pub struct Group {
    lib: Library,
    comm: Comm,
    rank: usize,
    world: usize,
}

impl Group {
    /// Rank `rank` of `world` (NCCL opened at run time; NCCL_COMM_ID names rank 0's address, every rank the same).
    pub fn open(rank: usize, world: usize) -> Result<Group, NcclError> {
        if std::env::var_os("NCCL_COMM_ID").is_none() {
            return Err(NcclError::NoCommId);
        }
        if world == 0 || rank >= world {
            return Err(NcclError::BadWorld);
        }
        let lib = Library::open()?;
        let mut id = UniqueId { internal: [0; 128] };
        lib.check(
            unsafe { (lib.api.nccl_get_unique_id)(&mut id) },
            "ncclGetUniqueId",
        )?;
        let mut comm: Comm = null_mut();
        let world_i = i32::try_from(world).map_err(|_| NcclError::BadWorld)?;
        let rank_i = i32::try_from(rank).map_err(|_| NcclError::BadWorld)?;
        lib.check(
            unsafe { (lib.api.nccl_comm_init_rank)(&mut comm, world_i, id, rank_i) },
            "ncclCommInitRank",
        )?;
        Ok(Group {
            lib,
            comm,
            rank,
            world,
        })
    }

    pub fn close(self) {
        drop(self);
    }

    pub fn rank(&self) -> usize {
        self.rank
    }

    pub fn world(&self) -> usize {
        self.world
    }

    /// `bytes` at `mine` from every rank into `all` in rank order (world * bytes there), on `s`.
    pub fn all_gather(
        &self,
        s: &Stream<'_>,
        mine: u64,
        all: u64,
        bytes: usize,
    ) -> Result<(), NcclError> {
        self.lib.check(
            unsafe {
                (self.lib.api.nccl_all_gather)(
                    mine,
                    all,
                    bytes,
                    DataType::U8,
                    self.comm,
                    s.handle(),
                )
            },
            "ncclAllGather",
        )
    }

    /// `bytes` at `ptr` to rank `peer`, on `s` (its matching recv takes the same count).
    pub fn send(
        &self,
        s: &Stream<'_>,
        ptr: u64,
        bytes: usize,
        peer: usize,
    ) -> Result<(), NcclError> {
        let peer = i32::try_from(peer).map_err(|_| NcclError::NcclFailed)?;
        self.lib.check(
            unsafe {
                (self.lib.api.nccl_send)(ptr, bytes, DataType::U8, peer, self.comm, s.handle())
            },
            "ncclSend",
        )
    }

    /// `bytes` from rank `peer` into `ptr`, on `s`.
    pub fn recv(
        &self,
        s: &Stream<'_>,
        ptr: u64,
        bytes: usize,
        peer: usize,
    ) -> Result<(), NcclError> {
        let peer = i32::try_from(peer).map_err(|_| NcclError::NcclFailed)?;
        self.lib.check(
            unsafe {
                (self.lib.api.nccl_recv)(ptr, bytes, DataType::U8, peer, self.comm, s.handle())
            },
            "ncclRecv",
        )
    }

    /// Rank 0 and rank `peer` connect both ways with one small exchange (`ptr`: 128 bytes, 64 out and 64 in).
    pub fn connect(&self, s: &Stream<'_>, ptr: u64, peer: usize) -> Result<(), NcclError> {
        self.lib
            .check(unsafe { (self.lib.api.nccl_group_start)() }, "ncclGroupStart")?;
        let posted = self
            .send(s, ptr, 64, peer)
            .and_then(|_| self.recv(s, ptr + 64, 64, peer));
        self.lib
            .check(unsafe { (self.lib.api.nccl_group_end)() }, "ncclGroupEnd")?;
        posted?;
        s.synchronize().map_err(|_| NcclError::NcclFailed)
    }

    /// Every rank's `mine` in rank order into `out` (world of them), waited for.
    pub fn gather<T: Copy>(
        &self,
        d: &Driver,
        s: &Stream<'_>,
        mine: T,
        out: &mut [T],
    ) -> Result<(), NcclError> {
        if out.len() != self.world {
            return Err(NcclError::BadWorld);
        }
        let size = std::mem::size_of::<T>();
        let dev = DeviceBuffer::alloc(d, size * self.world).map_err(|_| NcclError::NcclFailed)?;
        let mine_bytes =
            unsafe { std::slice::from_raw_parts(&mine as *const T as *const u8, size) };
        dev.upload_async(self.rank * size, mine_bytes, s)
            .map_err(|_| NcclError::NcclFailed)?;
        let mine_ptr = dev.ptr() + (self.rank * size) as u64;
        self.all_gather(s, mine_ptr, dev.ptr(), size)?;
        s.synchronize().map_err(|_| NcclError::NcclFailed)?;
        let out_bytes = unsafe {
            std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, size * self.world)
        };
        dev.download(0, out_bytes)
            .map_err(|_| NcclError::NcclFailed)
    }
}

impl Drop for Group {
    fn drop(&mut self) {
        if !self.comm.is_null() {
            unsafe {
                let _ = (self.lib.api.nccl_comm_destroy)(self.comm);
            }
            self.comm = null_mut();
        }
    }
}
