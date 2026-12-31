//! Decode rounds' Engram reads without a thread hand-off (the served lane's `engram_io.cpp` aio_init /
//! aio_start / aio_wait / aio_touch): Linux AIO on the tables' O_DIRECT descriptors. Each read takes its
//! row's 4 KiB-aligned span (one or two blocks) into a bounce slot of a ring; a batch's rows are copied
//! out to their places as its reads complete, reaped by the thread that waits (polling, no sleep): on GB10
//! a woken reader thread costs ~0.6 ms after an idle round, an AIO submit and reap by the round's own
//! thread ~0.4-0.8 ms for a 6-row window. A touch (a round's first rows read only to wake the drive) goes
//! through a thread of its own and copies nothing. The bytes are the preads' (`engram_io::Pool::gather`'s).
//! Mirrors `engram_aio.zig`.

/// A block of the ring.
pub const BLOCK: usize = 4096;
/// A read's slot: a row's span is at most two blocks (rows are far smaller than a block).
pub const SLOT: usize = 2 * BLOCK;

/// `struct iocb` (`linux/aio_abi.h`, little-endian).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Iocb {
    pub data: u64,
    pub key: u32,
    pub rw_flags: u32,
    pub lio_opcode: u16,
    pub reqprio: i16,
    pub fildes: u32,
    pub buf: u64,
    pub nbytes: u64,
    pub offset: i64,
    pub reserved2: u64,
    pub flags: u32,
    pub resfd: u32,
}

/// `struct io_event`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct IoEvent {
    pub data: u64,
    pub obj: u64,
    pub res: i64,
    pub res2: i64,
}

#[cfg(target_os = "linux")]
mod linux {
    use super::{IoEvent, Iocb, BLOCK, SLOT};
    use crate::engram_io::{EngramIoError, Table};
    use std::collections::HashMap;
    use std::sync::Mutex;

    const IOCB_CMD_PREAD: u16 = 0;

    fn io_setup(n: u32, ctx: &mut usize) -> isize {
        unsafe {
            libc::syscall(
                libc::SYS_io_setup,
                n as libc::c_ulong,
                ctx as *mut usize as usize as libc::c_ulong,
            ) as isize
        }
    }

    fn io_destroy(ctx: usize) -> isize {
        unsafe { libc::syscall(libc::SYS_io_destroy, ctx as libc::c_ulong) as isize }
    }

    fn io_submit(ctx: usize, n: usize, cbs: *mut *mut Iocb) -> isize {
        unsafe {
            libc::syscall(
                libc::SYS_io_submit,
                ctx as libc::c_ulong,
                n as libc::c_ulong,
                cbs as usize as libc::c_ulong,
            ) as isize
        }
    }

    fn io_getevents(
        ctx: usize,
        min: usize,
        n: usize,
        ev: *mut IoEvent,
        ts: *mut libc::timespec,
    ) -> isize {
        unsafe {
            libc::syscall(
                libc::SYS_io_getevents,
                ctx as libc::c_ulong,
                min as libc::c_ulong,
                n as libc::c_ulong,
                ev as usize as libc::c_ulong,
                ts as usize as libc::c_ulong,
            ) as isize
        }
    }

    struct Batch {
        /// Reads `[first, first + n)` of the ring.
        first: u64,
        n: usize,
        /// Still in flight.
        left: usize,
        /// Per read: where its row goes (None: nothing copied, a touch).
        dst: Vec<Option<usize>>,
        /// A packed read's scales (its FP8 values at `dst`), `w_bytes` / `s_bytes` long.
        dst_s: Vec<Option<usize>>,
        skew: Vec<usize>,
        bytes: Vec<usize>,
        packed: bool,
        w_bytes: usize,
        s_bytes: usize,
        failed: bool,
        touch: bool,
    }

    struct Inner {
        ctx: usize,
        /// Address of the 4 KiB-aligned `slots * SLOT` ring allocation.
        ring: usize,
        slots: usize,
        /// Reads issued so far (slot = index % slots).
        head: u64,
        next_id: u64,
        batches: HashMap<u64, Batch>,
        /// `(batch id, first read)` in issue order.
        live: Vec<(u64, u64)>,
    }

    impl Inner {
        fn in_flight(&self) -> bool {
            self.batches.values().any(|b| b.left > 0)
        }
    }

    /// Whatever has completed (no wait): rows copied out, batches counted down.
    fn reap(inner: &mut Inner) {
        let ring = inner.ring;
        let slots = inner.slots as u64;
        let ctx = inner.ctx;
        let mut ev = [IoEvent::default(); 256];
        let mut zero = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        loop {
            let r = io_getevents(ctx, 0, ev.len(), ev.as_mut_ptr(), &mut zero);
            if r <= 0 {
                return;
            }
            let n = (r as usize).min(ev.len());
            for e in &ev[..n] {
                let id = e.data >> 20;
                let j = (e.data & 0xFFFFF) as usize;
                let Some(b) = inner.batches.get_mut(&id) else {
                    continue;
                };
                if j >= b.n {
                    continue;
                }
                if e.res < (b.skew[j] + b.bytes[j]) as i64 {
                    b.failed = true;
                } else if let Some(d) = b.dst[j] {
                    if b.packed {
                        let at =
                            (((b.first + j as u64) % slots) as usize) * SLOT + b.skew[j];
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                (ring + at) as *const u8,
                                d as *mut u8,
                                b.w_bytes,
                            );
                            if let Some(ds) = b.dst_s[j] {
                                std::ptr::copy_nonoverlapping(
                                    (ring + at + b.w_bytes) as *const u8,
                                    ds as *mut u8,
                                    b.s_bytes,
                                );
                            }
                        }
                    } else if b.bytes[j] > 0 {
                        let at =
                            (((b.first + j as u64) % slots) as usize) * SLOT + b.skew[j];
                        unsafe {
                            std::ptr::copy_nonoverlapping(
                                (ring + at) as *const u8,
                                d as *mut u8,
                                b.bytes[j],
                            );
                        }
                    }
                }
                b.left = b.left.saturating_sub(1);
            }
        }
    }

    /// The submission: rows `ids` of table `t`, a weight then a scale read each, copied into `out_w` /
    /// `out_s` as they complete when given (None: a touch). Returns the batch id.
    fn submit_locked(
        inner: &mut Inner,
        t: Table,
        ids: &[i64],
        out_w: Option<&mut [u8]>,
        out_s: Option<&mut [u8]>,
    ) -> Result<u64, EngramIoError> {
        let reads = if t.packed {
            ids.len()
        } else {
            ids.len().checked_mul(2).ok_or(EngramIoError::TooManyRows)?
        };
        if reads > inner.slots || reads >= 1 << 20 {
            return Err(EngramIoError::TooManyRows);
        }
        let rb_packed = t.row_w + t.row_s;
        if t.row_w.checked_add(BLOCK).is_none_or(|x| x > SLOT)
            || t.row_s.checked_add(BLOCK).is_none_or(|x| x > SLOT)
            || (t.packed && rb_packed.checked_add(BLOCK).is_none_or(|x| x > SLOT))
        {
            return Err(EngramIoError::RowTooWide);
        }
        for &x in ids {
            if !t.row_valid(x) {
                return Err(EngramIoError::RowOutOfRange); // before the batch allocates
            }
        }
        let fd_w = if t.fd_wd >= 0 { t.fd_wd } else { t.fd_w };
        let fd_s = if t.fd_sd >= 0 { t.fd_sd } else { t.fd_s };
        // the ring's slots [head, head + reads) must be free: reap until no live batch of the last lap
        // holds them
        loop {
            let mut busy = false;
            let lap_lo = inner.head.saturating_sub(inner.slots as u64);
            let lap_hi = (inner.head + reads as u64).saturating_sub(inner.slots as u64);
            for &(bid, first) in &inner.live {
                if let Some(b) = inner.batches.get(&bid) {
                    if b.left > 0 && first < lap_hi && first + b.n as u64 > lap_lo {
                        busy = true;
                        break;
                    }
                }
            }
            if !busy {
                break;
            }
            reap(inner);
        }
        let id = inner.next_id;
        inner.next_id += 1;
        let touch = out_w.is_none();
        let (w_ptr, s_ptr) = match (out_w, out_s) {
            (Some(w), Some(s)) => (w.as_mut_ptr() as usize, s.as_mut_ptr() as usize),
            _ => (0, 0),
        };
        let ring = inner.ring;
        let slots = inner.slots as u64;
        let head = inner.head;
        let mut skew = vec![0usize; reads];
        let mut bytes = vec![0usize; reads];
        let mut dst: Vec<Option<usize>> = vec![None; reads];
        let mut dst_s: Vec<Option<usize>> = vec![None; reads];
        let mut cbs = vec![Iocb::default(); reads];
        for j in 0..reads {
            let (i, sc) = if t.packed {
                (j, false)
            } else {
                (j >> 1, (j & 1) == 1)
            };
            let row = ids[i] as u64; // checked above
            let (rb, off, fd) = if t.packed {
                (
                    rb_packed,
                    t.base_w + (row - t.lo) * rb_packed as u64,
                    fd_w,
                )
            } else if sc {
                (t.row_s, t.base_s + row * t.row_s as u64, fd_s)
            } else {
                (t.row_w, t.base_w + row * t.row_w as u64, fd_w)
            };
            let lo = off & !(BLOCK as u64 - 1);
            skew[j] = (off - lo) as usize;
            bytes[j] = rb;
            dst[j] = if touch {
                None
            } else if t.packed || !sc {
                Some(w_ptr + i * t.row_w)
            } else {
                Some(s_ptr + i * t.row_s)
            };
            if t.packed && !touch {
                dst_s[j] = Some(s_ptr + i * t.row_s);
            }
            let buf = (ring + (((head + j as u64) % slots) as usize) * SLOT) as u64;
            let span = skew[j] as u64 + rb as u64;
            let nbytes = (span + BLOCK as u64 - 1) & !(BLOCK as u64 - 1);
            cbs[j] = Iocb {
                data: (id << 20) | j as u64,
                lio_opcode: IOCB_CMD_PREAD,
                fildes: fd as u32,
                buf,
                nbytes,
                offset: lo as i64,
                ..Default::default()
            };
        }
        let b = Batch {
            first: head,
            n: reads,
            left: reads,
            dst,
            dst_s,
            skew,
            bytes,
            packed: t.packed,
            w_bytes: t.row_w,
            s_bytes: t.row_s,
            failed: false,
            touch,
        };
        inner.head += reads as u64;
        inner.batches.insert(id, b);
        inner.live.push((id, head));
        let mut ptrs: Vec<*mut Iocb> = cbs.iter_mut().map(|c| c as *mut Iocb).collect();
        let mut sent = 0usize;
        while sent < reads {
            let r = io_submit(inner.ctx, reads - sent, ptrs[sent..].as_mut_ptr());
            if r <= 0 {
                if let Some(bp) = inner.batches.get_mut(&id) {
                    bp.left = bp.left.saturating_sub(reads - sent); // never submitted
                    bp.failed = true;
                }
                break;
            }
            sent += r as usize;
        }
        // finished touches leave the bookkeeping (a waited-for batch leaves in wait)
        let mut k = 0usize;
        while k < inner.live.len() {
            let lid = inner.live[k].0;
            let remove = match inner.batches.get(&lid) {
                None => true,
                Some(lb) => lb.touch && lb.left == 0,
            };
            if remove {
                inner.batches.remove(&lid);
                inner.live.remove(k);
            } else {
                k += 1;
            }
        }
        Ok(id)
    }

    fn cleanup(inner: &mut Inner) {
        // every read in flight lands before the ring goes
        while inner.in_flight() {
            reap(inner);
        }
        let _ = io_destroy(inner.ctx);
        inner.batches.clear();
        inner.live.clear();
        if inner.slots > 0 {
            let bytes = inner.slots * SLOT;
            if let Ok(layout) = std::alloc::Layout::from_size_align(bytes, BLOCK) {
                unsafe {
                    std::alloc::dealloc(inner.ring as *mut u8, layout);
                }
            }
            inner.ring = 0;
            inner.slots = 0;
        }
    }

    /// Linux AIO reads of a decode round's Engram rows, through a ring of bounce slots.
    pub struct Aio {
        inner: Mutex<Inner>,
    }

    impl Aio {
        /// The AIO context and a ring of `slots` bounce slots (8 KiB each); `AioUnavailable` when the
        /// kernel refuses.
        pub fn init(slots: usize) -> Result<Aio, EngramIoError> {
            if slots == 0 {
                return Err(EngramIoError::AioUnavailable);
            }
            let bytes = slots.checked_mul(SLOT).ok_or(EngramIoError::AioUnavailable)?;
            let layout = std::alloc::Layout::from_size_align(bytes, BLOCK)
                .map_err(|_| EngramIoError::AioUnavailable)?;
            let ptr = unsafe { std::alloc::alloc(layout) };
            if ptr.is_null() {
                return Err(EngramIoError::AioUnavailable);
            }
            let mut ctx: usize = 0;
            if io_setup(slots.min(65536) as u32, &mut ctx) != 0 {
                unsafe {
                    std::alloc::dealloc(ptr, layout);
                }
                return Err(EngramIoError::AioUnavailable);
            }
            Ok(Aio {
                inner: Mutex::new(Inner {
                    ctx,
                    ring: ptr as usize,
                    slots,
                    head: 0,
                    next_id: 1,
                    batches: HashMap::new(),
                    live: Vec::new(),
                }),
            })
        }

        /// Reap every read in flight, destroy the context, free the batches and the ring.
        pub fn deinit(self) {
            drop(self);
        }

        /// Submit rows `ids` of table `t` (weight and scale rows), landing in `out_w`
        /// (`[ids.len, row_w]`) and `out_s` as they complete (keep both alive until `wait` returns).
        /// Returns the batch id.
        pub fn start(
            &mut self,
            t: Table,
            ids: &[i64],
            out_w: &mut [u8],
            out_s: &mut [u8],
        ) -> Result<u64, EngramIoError> {
            let need_w = ids
                .len()
                .checked_mul(t.row_w)
                .ok_or(EngramIoError::BadSize)?;
            let need_s = ids
                .len()
                .checked_mul(t.row_s)
                .ok_or(EngramIoError::BadSize)?;
            if out_w.len() < need_w || out_s.len() < need_s {
                return Err(EngramIoError::BadSize);
            }
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            submit_locked(&mut inner, t, ids, Some(out_w), Some(out_s))
        }

        /// A touch of rows `ids`: their reads submitted, nothing copied, nobody waits.
        pub fn touch(&mut self, t: Table, ids: &[i64]) -> Result<(), EngramIoError> {
            let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
            submit_locked(&mut inner, t, ids, None, None)?;
            Ok(())
        }

        /// Reap (polling) until batch `id`'s rows are all in; `ReadFailed` when one failed. A batch is
        /// waited for once.
        pub fn wait(&mut self, id: u64) -> Result<(), EngramIoError> {
            loop {
                let mut inner = self.inner.lock().unwrap_or_else(|e| e.into_inner());
                if !inner.batches.contains_key(&id) {
                    return Ok(());
                }
                reap(&mut inner);
                let (done, failed) = match inner.batches.get(&id) {
                    Some(b) => (b.left == 0, b.failed),
                    None => return Ok(()),
                };
                if done {
                    inner.batches.remove(&id);
                    if let Some(pos) = inner.live.iter().position(|l| l.0 == id) {
                        inner.live.remove(pos);
                    }
                    return if failed {
                        Err(EngramIoError::ReadFailed)
                    } else {
                        Ok(())
                    };
                }
            }
        }
    }

    impl Drop for Aio {
        fn drop(&mut self) {
            let inner = match self.inner.get_mut() {
                Ok(i) => i,
                Err(e) => e.into_inner(),
            };
            cleanup(inner);
        }
    }
}

#[cfg(target_os = "linux")]
pub use linux::Aio;

#[cfg(not(target_os = "linux"))]
mod fallback {
    use crate::engram_io::{EngramIoError, Table};

    /// Linux AIO is unavailable on this platform.
    pub struct Aio {
        _private: (),
    }

    impl Aio {
        pub fn init(_slots: usize) -> Result<Aio, EngramIoError> {
            Err(EngramIoError::AioUnavailable)
        }

        pub fn deinit(self) {}

        pub fn start(
            &mut self,
            _t: Table,
            _ids: &[i64],
            _out_w: &mut [u8],
            _out_s: &mut [u8],
        ) -> Result<u64, EngramIoError> {
            Err(EngramIoError::AioUnavailable)
        }

        pub fn touch(&mut self, _t: Table, _ids: &[i64]) -> Result<(), EngramIoError> {
            Err(EngramIoError::AioUnavailable)
        }

        pub fn wait(&mut self, _id: u64) -> Result<(), EngramIoError> {
            Err(EngramIoError::AioUnavailable)
        }
    }
}

#[cfg(not(target_os = "linux"))]
pub use fallback::Aio;

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use crate::engram_io::test_support::{write_packed, write_safetensors, TempDir};
    use crate::engram_io::{EngramIoError, Pool, Tables};

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn open_aio(slots: usize) -> Option<Aio> {
        match Aio::init(slots) {
            Ok(a) => Some(a),
            Err(EngramIoError::AioUnavailable) => None,
            Err(e) => panic!("Aio::init: {e}"),
        }
    }

    #[test]
    fn aio_rows_equal_the_pools_across_a_ring_that_wraps() {
        let rows = 300usize;
        let tmp = TempDir::new("aio-wrap");
        let data: Vec<u8> = (0..rows * 103)
            .map(|i| ((i * 7 + 3) % 251) as u8)
            .collect();
        write_safetensors(&tmp.path, 1, rows, 100, 3, &data);
        let t = Tables::open(&tmp.path, 0, 1).unwrap();
        let tab = *t.layers.get(&1).unwrap();
        let mut pool = Pool::init(2).unwrap();
        let Some(mut aio) = open_aio(16) else {
            return;
        };
        let mut seed = 7u64;
        for round in 0..12 {
            let mut ids = [0i64; 6];
            for x in ids.iter_mut() {
                *x = (splitmix64(&mut seed) % rows as u64) as i64;
            }
            let mut want_w = [0u8; 6 * 100];
            let mut want_s = [0u8; 6 * 3];
            pool.gather(tab, &ids, &mut want_w, &mut want_s).unwrap();
            let mut got_w = [0u8; 6 * 100];
            let mut got_s = [0u8; 6 * 3];
            if round % 3 == 0 {
                aio.touch(tab, &ids[0..2]).unwrap();
            }
            let id = aio.start(tab, &ids, &mut got_w, &mut got_s).unwrap();
            aio.wait(id).unwrap();
            assert_eq!(want_w, got_w, "round {round} weights");
            assert_eq!(want_s, got_s, "round {round} scales");
        }
        let nine = [0i64; 9];
        let mut big_w = [0u8; 9 * 100];
        let mut big_s = [0u8; 9 * 3];
        assert_eq!(
            aio.start(tab, &nine, &mut big_w, &mut big_s),
            Err(EngramIoError::TooManyRows)
        );
        aio.deinit();
        pool.deinit();
        t.close();
    }

    #[test]
    fn a_refused_row_id_leaves_the_ring_and_its_allocations_as_they_were() {
        let rows = 40usize;
        let tmp = TempDir::new("aio-refuse");
        let data: Vec<u8> = (0..rows * 103)
            .map(|i| ((i * 7 + 3) % 251) as u8)
            .collect();
        write_safetensors(&tmp.path, 1, rows, 100, 3, &data);
        let t = Tables::open(&tmp.path, 0, 1).unwrap();
        let tab = *t.layers.get(&1).unwrap();
        let Some(mut aio) = open_aio(16) else {
            return;
        };
        let mut w = [0u8; 2 * 100];
        let mut sc = [0u8; 2 * 3];
        // an id past the table after a good one, and a negative id: refused before anything is allocated
        assert_eq!(
            aio.start(tab, &[3, rows as i64], &mut w, &mut sc),
            Err(EngramIoError::RowOutOfRange)
        );
        assert_eq!(
            aio.start(tab, &[-1], &mut w[0..100], &mut sc[0..3]),
            Err(EngramIoError::RowOutOfRange)
        );
        // the ring still reads: the same bytes as the pool
        let mut pool = Pool::init(2).unwrap();
        let mut want_w = [0u8; 2 * 100];
        let mut want_s = [0u8; 2 * 3];
        pool.gather(tab, &[3, rows as i64 - 1], &mut want_w, &mut want_s)
            .unwrap();
        let id = aio
            .start(tab, &[3, rows as i64 - 1], &mut w, &mut sc)
            .unwrap();
        aio.wait(id).unwrap();
        assert_eq!(want_w, w);
        assert_eq!(want_s, sc);
        aio.deinit();
        pool.deinit();
        t.close();
    }

    #[test]
    fn aio_packed_rows_equal_the_pools() {
        let rows = 40usize;
        let (row_w, row_s) = (256usize, 8usize);
        let tmp = TempDir::new("aio-packed");
        let data: Vec<u8> = (0..rows * (row_w + row_s))
            .map(|i| ((i * 7 + 3) % 251) as u8)
            .collect();
        write_packed(&tmp.path, 1, rows, row_w, row_s, &data);
        let t = Tables::open(&tmp.path, 0, 1).unwrap();
        let tab = *t.layers.get(&1).unwrap();
        assert!(tab.packed);
        let mut pool = Pool::init(2).unwrap();
        let Some(mut aio) = open_aio(16) else {
            return;
        };
        let mut seed = 11u64;
        for round in 0..12 {
            let mut ids = [0i64; 6];
            for x in ids.iter_mut() {
                *x = (splitmix64(&mut seed) % rows as u64) as i64;
            }
            let mut want_w = [0u8; 6 * 256];
            let mut want_s = [0u8; 6 * 8];
            pool.gather(tab, &ids, &mut want_w, &mut want_s).unwrap();
            let mut got_w = [0u8; 6 * 256];
            let mut got_s = [0u8; 6 * 8];
            if round % 3 == 0 {
                aio.touch(tab, &ids[0..2]).unwrap();
            }
            let id = aio.start(tab, &ids, &mut got_w, &mut got_s).unwrap();
            aio.wait(id).unwrap();
            assert_eq!(want_w, got_w, "round {round} weights");
            assert_eq!(want_s, got_s, "round {round} scales");
        }
        // an id past the shard is refused
        let mut w = [0u8; 256];
        let mut s = [0u8; 8];
        assert_eq!(
            aio.start(tab, &[rows as i64], &mut w, &mut s),
            Err(EngramIoError::RowOutOfRange)
        );
        aio.deinit();
        pool.deinit();
        t.close();
    }
}
