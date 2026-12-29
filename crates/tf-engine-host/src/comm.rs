//! The TP ranks' collectives: NCCL opened at run time, its unique id passed from rank 0 over the link. Every model
//! reduction is an all-gather of fp32 partials that each rank then adds in rank order (DESIGN.md section 3), so the
//! ranks hold the same bits without a broadcast.
//! Mirrors `families/dsv41/comm.zig`.

use std::fmt;
use std::ptr::null_mut;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::cuda_driver::{CudaError, Driver};
use crate::cuda_nccl::{self, DataType, Library, NcclError, ResultCode, UniqueId};
use crate::cuda_runtime::Stream;
use crate::link::{Link, LinkError};

/// TF_DS_TWO_HOP=1 (model.zig sets it, every rank alike; off by default): four nodes cabled as a ring, where node g
/// reaches only its column partner g ^ 2 and its row partner g ^ 1 (no cross links between the two pairs). A world-4
/// all-gather then goes as two hops of point-to-point exchanges between direct partners, never along NCCL's own ring:
/// the column partner's slice first, then both slices with the row partner. The same bytes in the same places.
pub static TWO_HOP: AtomicBool = AtomicBool::new(false);

/// Whether the two-hop all-gather is enabled (Zig's `two_hop`).
pub fn two_hop() -> bool {
    TWO_HOP.load(Ordering::Relaxed)
}

/// Sets the two-hop all-gather flag (Zig's `two_hop`).
pub fn set_two_hop(on: bool) {
    TWO_HOP.store(on, Ordering::Relaxed);
}

/// One point-to-point step of a two-hop all-gather: the slots (rank indices) this rank sends to `peer`, then the
/// slots it receives from it, in posting order (NCCL matches a pair's sends and receives in order).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Hop {
    pub peer: u32,
    pub send: [u32; 2],
    pub recv: [u32; 2],
    pub n: usize,
}

/// Rank g's two hops on four ranks (g ^ 2, then g ^ 1).
pub fn hops(g: u32) -> [Hop; 2] {
    [
        Hop {
            peer: g ^ 2,
            send: [g, 0],
            recv: [g ^ 2, 0],
            n: 1,
        },
        Hop {
            peer: g ^ 1,
            send: [g, g ^ 2],
            recv: [g ^ 1, g ^ 3],
            n: 2,
        },
    ]
}

/// The byte size of one element of `dtype`.
pub fn size(dtype: DataType) -> usize {
    match dtype {
        DataType::I8 | DataType::U8 => 1,
        DataType::F16 | DataType::Bf16 => 2,
        DataType::I32 | DataType::U32 | DataType::F32 => 4,
        DataType::I64 | DataType::U64 | DataType::F64 => 8,
    }
}

/// A comm error: NCCL, the rank link, the unique id's framing, or a CUDA copy.
#[derive(Debug)]
pub enum CommError {
    Nccl(NcclError),
    Link(LinkError),
    BadUniqueId,
    Cuda(CudaError),
}

impl fmt::Display for CommError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            CommError::Nccl(e) => write!(f, "NCCL error: {e:?}"),
            CommError::Link(e) => write!(f, "link error: {e:?}"),
            CommError::BadUniqueId => write!(f, "NCCL unique id is not 128 bytes"),
            CommError::Cuda(e) => write!(f, "CUDA error: {e:?}"),
        }
    }
}

impl std::error::Error for CommError {}

impl From<NcclError> for CommError {
    fn from(e: NcclError) -> Self {
        CommError::Nccl(e)
    }
}

impl From<LinkError> for CommError {
    fn from(e: LinkError) -> Self {
        CommError::Link(e)
    }
}

impl From<CudaError> for CommError {
    fn from(e: CudaError) -> Self {
        CommError::Cuda(e)
    }
}

pub struct Comm {
    lib: Library,
    comm: cuda_nccl::Comm,
    rank: u32,
    world: u32,
    /// The driver entry points for the two-hop all-gather's own-slice copy (Zig's `stream.d`).
    driver: Driver,
}

impl Comm {
    /// Rank 0 makes the id and sends it; the others take it from the link. Needs the CUDA context current.
    pub fn init(link: &Link, rank: u32, world: u32) -> Result<Comm, CommError> {
        let lib = Library::open()?;
        let id = if rank == 0 {
            let mut id = UniqueId { internal: [0; 128] };
            lib.check(
                unsafe { (lib.api.nccl_get_unique_id)(&mut id) },
                "ncclGetUniqueId",
            )?;
            link.send(&id.internal[..])?;
            id
        } else {
            let mut buf = [0u8; 128];
            let got = link.recv(&mut buf)?;
            if got.len() != 128 {
                return Err(CommError::BadUniqueId);
            }
            let mut internal = [0u8; 128];
            internal.copy_from_slice(got);
            UniqueId { internal }
        };
        Self::init_with_id(lib, id, rank, world)
    }

    /// Opens a communicator from an already exchanged unique id (the Fan settings handshake's path).
    pub fn init_with_id(
        lib: Library,
        id: UniqueId,
        rank: u32,
        world: u32,
    ) -> Result<Comm, CommError> {
        let driver = Driver::open().map_err(CommError::Cuda)?;
        let world_i = i32::try_from(world).map_err(|_| CommError::Nccl(NcclError::BadWorld))?;
        let rank_i = i32::try_from(rank).map_err(|_| CommError::Nccl(NcclError::BadWorld))?;
        let mut comm: cuda_nccl::Comm = null_mut();
        lib.check(
            unsafe { (lib.api.nccl_comm_init_rank)(&mut comm, world_i, id, rank_i) },
            "ncclCommInitRank",
        )?;
        Ok(Comm {
            lib,
            comm,
            rank,
            world,
            driver,
        })
    }

    /// Destroys the communicator and closes the library (Drop does the same, once).
    pub fn deinit(self) {
        drop(self);
    }

    pub fn rank(&self) -> u32 {
        self.rank
    }

    pub fn world(&self) -> u32 {
        self.world
    }

    /// `count` elements of `dtype` from every rank into `recv`, rank after rank.
    pub fn all_gather(
        &self,
        send: u64,
        recv: u64,
        count: usize,
        dtype: DataType,
        stream: &Stream<'_>,
    ) -> Result<(), CommError> {
        if two_hop() && self.world == 4 {
            return self.all_gather2(send, recv, count, dtype, stream);
        }
        self.lib.check(
            unsafe {
                (self.lib.api.nccl_all_gather)(
                    send,
                    recv,
                    count,
                    dtype,
                    self.comm,
                    stream.handle(),
                )
            },
            "ncclAllGather",
        )?;
        Ok(())
    }

    /// all_gather on a ring of four (two_hop): this rank's slice into its place, then the two hops.
    fn all_gather2(
        &self,
        send: u64,
        recv: u64,
        count: usize,
        dtype: DataType,
        stream: &Stream<'_>,
    ) -> Result<(), CommError> {
        let b = count * size(dtype);
        let own = recv + (self.rank as u64) * (b as u64);
        if send != own && b > 0 {
            self.driver
                .check(
                    unsafe {
                        (self.driver.api.cuMemcpyDtoDAsync_v2)(
                            own,
                            send,
                            b,
                            stream.handle(),
                        )
                    },
                    "cuMemcpyDtoDAsync",
                )
                .map_err(CommError::Cuda)?;
        }
        for h in hops(self.rank) {
            self.lib
                .check(unsafe { (self.lib.api.nccl_group_start)() }, "ncclGroupStart")?;
            let mut rs: [ResultCode; 4] = [0; 4];
            let mut k = 0usize;
            for &q in &h.send[..h.n] {
                rs[k] = unsafe {
                    (self.lib.api.nccl_send)(
                        recv + (q as u64) * (b as u64),
                        count,
                        dtype,
                        h.peer as i32,
                        self.comm,
                        stream.handle(),
                    )
                };
                k += 1;
            }
            for &q in &h.recv[..h.n] {
                rs[k] = unsafe {
                    (self.lib.api.nccl_recv)(
                        recv + (q as u64) * (b as u64),
                        count,
                        dtype,
                        h.peer as i32,
                        self.comm,
                        stream.handle(),
                    )
                };
                k += 1;
            }
            self.lib
                .check(unsafe { (self.lib.api.nccl_group_end)() }, "ncclGroupEnd")?;
            for &x in &rs[..k] {
                self.lib.check(x, "ncclSend/ncclRecv")?;
            }
        }
        Ok(())
    }

    /// `count` elements of `dtype` to rank `peer` and `rcount` from it, in one NCCL group (point to point).
    pub fn exchange(
        &self,
        send: u64,
        count: usize,
        recv: u64,
        rcount: usize,
        dtype: DataType,
        peer: u32,
        stream: &Stream<'_>,
    ) -> Result<(), CommError> {
        let peer_i =
            i32::try_from(peer).map_err(|_| CommError::Nccl(NcclError::BadWorld))?;
        self.lib
            .check(unsafe { (self.lib.api.nccl_group_start)() }, "ncclGroupStart")?;
        let s = unsafe {
            (self.lib.api.nccl_send)(
                send,
                count,
                dtype,
                peer_i,
                self.comm,
                stream.handle(),
            )
        };
        let r = unsafe {
            (self.lib.api.nccl_recv)(
                recv,
                rcount,
                dtype,
                peer_i,
                self.comm,
                stream.handle(),
            )
        };
        self.lib
            .check(unsafe { (self.lib.api.nccl_group_end)() }, "ncclGroupEnd")?;
        self.lib.check(s, "ncclSend")?;
        self.lib.check(r, "ncclRecv")?;
        Ok(())
    }
}

impl Drop for Comm {
    fn drop(&mut self) {
        if !self.comm.is_null() {
            let _ = unsafe { (self.lib.api.nccl_comm_destroy)(self.comm) };
            self.comm = null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_hops_on_a_ring_of_four_every_rank_ends_with_every_slice_in_rank_order_partners_only() {
        // four ranks' recv buffers, slot q holding rank q's slice once it arrived (0: not yet)
        let mut have = [[0u8; 4]; 4];
        for g in 0..4usize {
            have[g][g] = (g + 1) as u8;
        }
        for step in 0..2 {
            let mut next = have;
            for g in 0..4usize {
                let h = hops(g as u32)[step];
                assert!(h.peer == ((g as u32) ^ 1) || h.peer == ((g as u32) ^ 2));
                let back = hops(h.peer)[step];
                assert_eq!(back.peer, g as u32);
                assert_eq!(h.n, back.n);
                // what g posts to receive is, in order, what its peer posts to send, and it already holds them
                for i in 0..h.n {
                    assert_eq!(h.recv[i], back.send[i]);
                    assert_ne!(have[h.peer as usize][back.send[i] as usize], 0);
                    next[g][h.recv[i] as usize] =
                        have[h.peer as usize][back.send[i] as usize];
                }
            }
            have = next;
        }
        for g in 0..4usize {
            for q in 0..4usize {
                assert_eq!(have[g][q], (q + 1) as u8);
            }
        }
    }

    #[test]
    fn hops_are_the_two_direct_partners_with_sends_and_receives_in_posting_order() {
        for g in 0..4u32 {
            let h = hops(g);
            assert_eq!(
                h[0],
                Hop {
                    peer: g ^ 2,
                    send: [g, 0],
                    recv: [g ^ 2, 0],
                    n: 1,
                }
            );
            assert_eq!(
                h[1],
                Hop {
                    peer: g ^ 1,
                    send: [g, g ^ 2],
                    recv: [g ^ 1, g ^ 3],
                    n: 2,
                }
            );
            for hop in &h {
                assert!(hop.peer == g ^ 1 || hop.peer == g ^ 2);
                assert_ne!(hop.peer, g ^ 3);
            }
        }
    }

    #[test]
    fn dtype_sizes_match_nccl_s_element_widths() {
        assert_eq!(size(DataType::I8), 1);
        assert_eq!(size(DataType::U8), 1);
        assert_eq!(size(DataType::F16), 2);
        assert_eq!(size(DataType::Bf16), 2);
        assert_eq!(size(DataType::I32), 4);
        assert_eq!(size(DataType::U32), 4);
        assert_eq!(size(DataType::F32), 4);
        assert_eq!(size(DataType::I64), 8);
        assert_eq!(size(DataType::U64), 8);
        assert_eq!(size(DataType::F64), 8);
    }

    #[test]
    fn two_hop_defaults_off_and_can_be_set() {
        set_two_hop(false);
        assert!(!two_hop());
        set_two_hop(true);
        assert!(two_hop());
        set_two_hop(false);
        assert!(!two_hop());
    }
}
