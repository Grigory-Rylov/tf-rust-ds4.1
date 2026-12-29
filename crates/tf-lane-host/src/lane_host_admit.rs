//! Which queued request a lane host admits next: the head, or one behind a head that waits for pool room.
//! Port of `ref/lane_host_admit.zig`.

use crate::engine_api as api;
use crate::lane_host::{Job, LaneHost};

/// The queued job to admit (its index), or None to hold; the caller holds the lock and a lane is free.
pub fn pick(h: &LaneHost) -> Option<usize> {
    let a = match h.info_.admit {
        Some(a) => a,
        None => return Some(0),
    };
    // SAFETY: the engine core is live while the host lives and only the engine thread runs it.
    if unsafe { (*h.core).active_count() } == 0 {
        return Some(0); // alone: the whole pool is free (kept prefixes give their blocks back)
    }
    let head = *h.queued.first()?;
    // SAFETY: jobs on the queue are live until their `Finished` event.
    let head_ref = unsafe { &*head };
    if fits(&a, head_ref) {
        return Some(0);
    }
    if head_ref.waits_since.is_none() {
        // SAFETY: the caller holds the host lock; only this thread writes `waits_since`.
        unsafe { (*head).waits_since = Some(h.admissions) };
    }
    let Some(waits_since) = (unsafe { (*head).waits_since }) else {
        return None;
    };
    // it waits on the streams admitted before it waited: while one runs, later requests that fit go first; then none do
    let mut prior_running = false;
    for &jp in &h.admitted {
        let j = unsafe { &*jp };
        if j.seq < waits_since {
            prior_running = true;
            break;
        }
    }
    if prior_running {
        for (i, &j2p) in h.queued.iter().enumerate().skip(1) {
            let j2 = unsafe { &*j2p };
            if fits(&a, j2) {
                return Some(i);
            }
        }
    }
    None
}

fn fits(a: &api::Admit, job: &Job) -> bool {
    // SAFETY: the request stays valid until the job's `Finished` event.
    let r = unsafe { &*job.request };
    (a.fits)(a.ctx, r.prompt.len() as u32, r.max_tokens)
}
