//! Which waiting prompt a lane host fills next: foreground before background, then the fewest prompt tokens to run.
//! Port of `ref/lane_host_fill.zig`.

use crate::lane_host::{Job, LaneHost};

/// The filling job to give the next chunk (the oldest of equals), so a short prompt never waits on a long one.
pub fn next(h: &LaneHost) -> usize {
    let mut at: usize = 0;
    for (i, &jp) in h.filling.iter().enumerate() {
        // SAFETY: every job on `filling` is a live, heap-allocated Job owned by the host; the request stays
        // valid until the job's `Finished` event.
        let j = unsafe { &*jp };
        let best = unsafe { &*h.filling[at] };
        let j_background = unsafe { (*j.request).background };
        let best_background = unsafe { (*best.request).background };
        if j_background != best_background {
            if !j_background {
                at = i;
            }
        } else {
            let j_left = j.stream.prompt_len.saturating_sub(j.stream.cached as usize);
            let best_left = best.stream.prompt_len.saturating_sub(best.stream.cached as usize);
            if j_left < best_left {
                at = i;
            }
        }
    }
    at
}

/// Takes `job` off the filling list, wherever it is.
pub fn unfill(h: *mut LaneHost, job: *mut Job) {
    // SAFETY: the caller holds the host lock (or owns the host on the engine thread).
    let filling = unsafe { &mut (*h).filling };
    if let Some(i) = filling.iter().position(|&j| j == job) {
        filling.remove(i);
    }
}
