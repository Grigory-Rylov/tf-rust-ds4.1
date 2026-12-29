//! A lane host's conversation states on disk: written while it idles, asked about between rounds, finished on a stop.
//! Port of `ref/lane_host_rows.zig`.

use std::ffi::c_void;

use tf_lanes::rows_store;

use crate::engine_api as api;
use crate::lane_host::LaneHost;

/// A planned stop's time to finish writing what waits.
pub const STOP_NS: i64 = 20 * 1_000_000_000;

pub type Disk = api::ImprintDisk;

/// Engine.drain, and stop's first half: no more admissions, what is left cancelled, writes finished, the thread joined.
pub fn drain(ctx: *mut c_void) {
    drain_thread(ctx as *mut LaneHost);
}

pub fn drain_thread(h: *mut LaneHost) {
    {
        // SAFETY: the host lock serializes the closing flag with the engine thread.
        let _g = unsafe { (*h).mutex.lock() };
        unsafe {
            (*h).closing = true;
            (*h).wake.broadcast();
        }
    }
    let thread = unsafe { (*h).thread.take() };
    if let Some(t) = thread {
        let _ = t.join();
    }
}

/// Engine.imprint: an ask queued for the engine thread; false when the host is closing.
pub fn ask(ctx: *mut c_void, a: *mut api::ImprintAsk) -> bool {
    let h = ctx as *mut LaneHost;
    // SAFETY: the host lock serializes the ask queue with the engine thread.
    let _g = unsafe { (*h).mutex.lock() };
    unsafe {
        if (*h).closing || !(*h).disk.push(a) {
            return false;
        }
        (*h).wake.signal();
        true
    }
}

/// Every queued ask answered (between rounds, on the engine thread).
pub fn answer(h: *mut LaneHost) {
    let list = {
        // SAFETY: the host lock serializes the ask queue with `ask` and the engine thread.
        let _g = unsafe { (*h).mutex.lock() };
        unsafe { (*h).disk.take() }
    };
    let cache = unsafe { (*h).cache };
    let spans = unsafe { (*h).decoded_rows };
    for a in list {
        // SAFETY: the caller keeps each queued Ask alive until its `done` runs.
        unsafe {
            (*a).answer(cache, api::rows_ask::AnswerOpts { spans });
        }
    }
}

/// Asks left when the engine stops: answered as having no disk states.
pub fn close(h: *mut LaneHost) {
    // SAFETY: the host owns the disk queue on the engine thread.
    unsafe { (*h).disk.close() };
}

/// Whether to write now: states wait, nothing else does, and no admission came for `quiet_ns` (under the lock).
pub fn ready(h: *mut LaneHost) -> bool {
    let Some(store) = (unsafe { (*h).cache }) else {
        return false;
    };
    let Some(r) = (unsafe { (*store).disk }) else {
        return false;
    };
    // SAFETY: `store.disk` is a live rows store while the cache lives.
    if !rows_store::write::pending(unsafe { &*r }) {
        return false;
    }
    unsafe {
        if !(*h).queued.is_empty()
            || !(*h).admitted.is_empty()
            || !(*h).cancels.is_empty()
            || (*h).closing
        {
            return false;
        }
        (*h).disk.quiet((*h).admissions, (*h).now_ns())
    }
}

/// One block's worth of writing, outside the lock: a request that comes meanwhile waits for this one piece.
pub fn step(h: *mut LaneHost) {
    let store = unsafe { (*h).cache };
    let Some(store) = store else {
        return;
    };
    let r = unsafe { (*store).disk };
    let Some(r) = r else {
        return;
    };
    // SAFETY: the engine thread owns the rows store while the host lives.
    let _ = rows_store::write::step(unsafe { &mut *r });
}


/// The engine thread's last act on a stop: what waits is written under `stop_ns`, and --learn's half-made cut settled.
pub fn flush(h: *mut LaneHost) {
    let Some(store) = (unsafe { (*h).cache }) else {
        return;
    };
    let imprint = unsafe { (*store).imprint };
    if let Some(im) = imprint {
        // SAFETY: the engine thread owns the cache; the imprint pointer is live while the cache lives.
        tf_lanes::prompt_learn::settle(unsafe { &mut *store }, im);
    }
    let r = unsafe { (*store).disk };
    let Some(r) = r else {
        return;
    };
    let deadline = rows_store::write::now_ns() + STOP_NS;
    // SAFETY: the engine thread owns the rows store while the host lives.
    let _ = rows_store::write::drain(unsafe { &mut *r }, deadline);
}

/// A prompt pass's tokens and time, for the store's choice between a disk read and prefilling.
pub fn prefilled(h: *mut LaneHost, tokens: usize, ns: i64) {
    let Some(store) = (unsafe { (*h).cache }) else {
        return;
    };
    let Some(r) = (unsafe { (*store).disk }) else {
        return;
    };
    // SAFETY: the engine thread owns the rows store while the host lives.
    unsafe { (*r).prefilled(tokens, ns) };
}
