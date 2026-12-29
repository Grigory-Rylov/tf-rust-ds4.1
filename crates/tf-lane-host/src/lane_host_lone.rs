//! A lane host's lone driver: the backend's own loop runs a lone stream until a foreground request or a cancel waits.
//! Port of `ref/lane_host_lone.zig`.

use std::borrow::Cow;
use std::ffi::c_void;

use crate::engine_api as api;
use crate::lane_host::{Job, LaneHost};
use crate::lane_host_status as status;

/// An idle backend driver takes a lone drafted request, sampled, with logprobs, a budget or a grammar when supported.
pub fn fits(h: *mut LaneHost, job: *mut Job) -> bool {
    if !takes(h, job) {
        return false;
    }
    // SAFETY: the host lock serializes the queue, admitted list and cancel list with the engine thread.
    let _g = unsafe { (*h).mutex.lock() };
    unsafe {
        (*h).admitted.len() == 1
            && !(*h).foreground_waiting()
            && (*h).cancels.is_empty()
            && (*(*h).core).active_count() == 0
    }
}

fn takes(h: *mut LaneHost, job: *mut Job) -> bool {
    // SAFETY: the request stays valid until the job's `Finished` event.
    let r = unsafe { &*(*job).request };
    let Some(lone) = (unsafe { (*h).lone }) else {
        return false;
    };
    let think = lone.min_budget > 0 && (r.think_budget == 0 || r.think_budget > lone.min_budget);
    !((r.sampling.is_some() && !lone.sampled)
        || !r.drafts
        || ((r.think_budget > 0 || r.loop_guard) && !think)
        || r.call.is_some()
        || (r.structure.is_some() && !lone.structures)
        || (r.logprobs.is_some() && !lone.logprobs)
        || r.prompt_logprobs.is_some())
}

/// After a round: the lane core's last live stream goes back to the driver when nothing else waits or is due.
pub fn reclaim(h: *mut LaneHost) {
    let Some(lone) = (unsafe { (*h).lone }) else {
        return;
    };
    if !lone.resumes {
        return; // a driver that only opens streams would prefill this one again
    }
    let job = {
        // SAFETY: the host lock serializes the admitted list, queue, filling list and cancel list.
        let _g = unsafe { (*h).mutex.lock() };
        unsafe {
            let idle = (*h).admitted.len() == 1
                && (*h).queued.is_empty()
                && (*h).filling.is_empty()
                && !(*h).foreground_waiting()
                && (*h).cancels.is_empty()
                && !(*h).closing;
            if idle {
                (*h).admitted.first().copied()
            } else {
                None
            }
        }
    };
    let Some(j) = job else {
        return;
    };
    unsafe {
        let s = &mut (*j).stream;
        // a forced close the driver would hand straight back stays in the lane core
        if s.paused
            || !s.force.is_empty()
            || s.budget_within(lone.min_budget as usize)
            || !takes(h, j)
            || (*(*h).core).active_count() != 1
        {
            return;
        }
        if !(*(*h).core).detach(s) {
            return;
        }
        (*j).prefill_sent = true; // the lane core sent it
        let began = (*j).began;
        run(h, j, began, true);
    }
}

fn committed_hook(ctx: *mut c_void) {
    let h = ctx as *mut LaneHost;
    // SAFETY: the lone driver runs on the engine thread and `lone_job` names its live job.
    unsafe {
        let Some(j) = (*h).lone_job else {
            return;
        };
        if !(*j).prefill_sent {
            (*j).prefill_sent = true;
            let began = (*j).began;
            (&mut *h).prefilled(j, began);
        }
        (&mut *h).send(j);
        status::note_live(h);
    }
}

fn yield_hook(ctx: *mut c_void) -> bool {
    let h = ctx as *mut LaneHost;
    // SAFETY: the host lock serializes the queue and cancel list with the engine thread.
    let _g = unsafe { (*h).mutex.lock() };
    unsafe {
        (*h).foreground_waiting() || !(*h).cancels.is_empty() || (*h).closing
    }
}

/// Send lone-driver tokens as they land; arrivals and cancellation return its stream to the lane core.
pub fn run(h: *mut LaneHost, job: *mut Job, began: i64, resumed: bool) -> bool {
    unsafe { (*h).lone_job = Some(job) };
    if !resumed {
        unsafe { (*job).delivered = 0 };
    }
    let Some(lone) = (unsafe { (*h).lone }) else {
        return false;
    };
    let hooks = api::LoneHooks {
        ctx: h as *mut c_void,
        committed: committed_hook,
        r#yield: yield_hook,
        resumed,
    };
    let result = (lone.run)(lone.ctx, unsafe { &mut (*job).stream }, hooks);
    unsafe { (*h).lone_job = None };
    let handed = match result {
        Ok(handed) => handed,
        Err(e) => {
            if !unsafe { (*job).prefill_sent } {
                LaneHost::emit(job, api::Event::Prefilled(0));
            }
            unsafe { (&mut *h).remove(job) };
            let reason = if is_cancelled(e.as_ref()) {
                api::Reason::Cancelled
            } else {
                api::Reason::Failed
            };
            let message: Cow<'static, str> = if reason == api::Reason::Cancelled {
                Cow::Borrowed("")
            } else {
                unsafe { (&*h).words(e.as_ref()) }
            };
            unsafe { (&mut *h).finish(job, reason, &message) };
            return true;
        }
    };
    if !unsafe { (*job).prefill_sent } {
        unsafe { (&mut *h).prefilled(job, began) };
    }
    if handed {
        let adopted = unsafe { (*(*h).core).adopt(&mut (*job).stream) };
        if let Err(e) = adopted {
            let message = e.to_string();
            unsafe { (&mut *h).drop(job, &message) };
            return true;
        }
        unsafe { (&mut *h).send(job) };
        return true;
    }
    unsafe { (&mut *h).deliver(job) }; // a finished job leaves the lists inside deliver, before finish frees it
    true
}

fn is_cancelled(e: &(dyn std::error::Error + 'static)) -> bool {
    tf_lanes::backend::stop_of(e) == Some(tf_lanes::backend::Stop::Cancelled)
}
