//! How a lane host ends jobs it will not run on: cancellations named since the last round, a failed round, a close.
//! Port of `ref/lane_host_end.zig`.

use crate::engine_api as api;
use crate::lane_host::{Job, LaneHost};
use crate::lane_host_fill as fill;

/// Cancels queued and admitted jobs named since the last round.
pub fn take_cancels(h: *mut LaneHost) {
    let ids: Vec<api::Id>;
    let mut dropped: Vec<*mut Job> = Vec::new();
    {
        // SAFETY: the host lock serializes the cancel list, queue and admitted list with the engine thread.
        let _g = unsafe { (*h).mutex.lock() };
        ids = unsafe {
            let cancels = &mut (*h).cancels;
            let ids = cancels.clone();
            cancels.clear();
            ids
        };
        unsafe {
            let queued = &mut (*h).queued;
            for &id in &ids {
                if let Some(i) = queued.iter().position(|&job| (*job).id == id) {
                    dropped.push(queued.remove(i));
                }
            }
        }
    }
    for job in dropped {
        unsafe { (&mut *h).finish(job, api::Reason::Cancelled, "") };
    }
    for &id in &ids {
        let mut found: Option<*mut Job> = None;
        {
            // the status reader walks `admitted` under this lock: the removal joins the walk's critical section
            let _g = unsafe { (*h).mutex.lock() };
            unsafe {
                let admitted = &mut (*h).admitted;
                if let Some(i) = admitted.iter().position(|&job| (*job).id == id) {
                    let job = admitted[i];
                    fill::unfill(h, job);
                    if !(*job).stream.finished {
                        (*(*h).core).discard(&mut (*job).stream);
                    }
                    admitted.remove(i);
                    found = Some(job);
                }
            }
        }
        if let Some(job) = found {
            unsafe { (&mut *h).finish(job, api::Reason::Cancelled, "") };
        }
    }
}

/// A failed round ends every stream it held, with the backend's error.
pub fn fail_all(h: *mut LaneHost, message: &str) {
    let jobs: Vec<*mut Job>;
    {
        // SAFETY: the host lock serializes the admitted and filling lists.
        let _g = unsafe { (*h).mutex.lock() };
        jobs = unsafe {
            let jobs = (*h).admitted.clone();
            (*h).admitted.clear();
            (*h).filling.clear();
            jobs
        };
    }
    for job in jobs {
        unsafe {
            if !(*job).stream.finished {
                (*(*h).core).discard(&mut (*job).stream);
            }
            (&mut *h).finish(job, api::Reason::Failed, message);
        }
    }
}

pub fn close_all(h: *mut LaneHost) {
    {
        // SAFETY: the host lock serializes the cancel list with the queue and admitted list.
        let _g = unsafe { (*h).mutex.lock() };
        unsafe {
            for &job in (*h).queued.iter() {
                (*h).cancels.push((*job).id);
            }
            for &job in (*h).admitted.iter() {
                (*h).cancels.push((*job).id);
            }
        }
    }
    take_cancels(h);
}
