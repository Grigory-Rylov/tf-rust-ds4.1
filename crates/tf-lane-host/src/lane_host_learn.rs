//! A lane host's Sliding Weights lessons: queued while streams run, stepped only when the engine is idle.
//! Port of `ref/lane_host_learn.zig`.

use std::ffi::c_void;

use crate::engine_api as api;
use crate::lane_host::{LaneHost, Lesson};

/// Engine.learn: queue a lesson for the engine thread, refused when closing or without a learner.
pub fn submit(
    ctx: *mut c_void,
    request: *const api::LearnRequest,
    sink: api::LearnSink,
) -> Result<(), api::LearnError> {
    let h = ctx as *mut LaneHost;
    // SAFETY: the host lock serializes the lesson queue with the engine thread.
    let _g = unsafe { (*h).mutex.lock() };
    unsafe {
        if (*h).closing {
            return Err(api::LearnError::Closed);
        }
        if (*h).learner.is_none() {
            return Err(api::LearnError::Unsupported);
        }
        (*h).lessons.push(Lesson { request, sink });
        (*h).wake.signal();
    }
    Ok(())
}

/// Queued replies ended with `stale_message` while the device lacks a put-back: none is admitted, none holds a heal.
pub fn refuse(h: *mut LaneHost) {
    loop {
        let job = {
            // SAFETY: the host lock serializes the queue with the engine thread.
            let _g = unsafe { (*h).mutex.lock() };
            unsafe {
                if !(*h).stale || (*h).queued.is_empty() {
                    return;
                }
                (*h).queued.remove(0)
            }
        };
        unsafe { (&mut *h).finish(job, api::Reason::Failed, api::stale_message) };
    }
}

/// Learning runs only when nothing else waits: no stream, queued request or cancel (called under the lock).
pub fn ready(h: *const LaneHost) -> bool {
    // SAFETY: the caller holds the host lock; the lists and flags are stable under it.
    unsafe {
        let work = (*h).lesson_open || !(*h).lessons.is_empty();
        (*h).learner.is_some()
            && work
            && (*h).queued.is_empty()
            && (*h).admitted.is_empty()
            && (*h).cancels.is_empty()
    }
}

/// One unit of learning: open the next lesson if none is open, then step it; moved weights drop every kept prompt.
pub fn step(h: *mut LaneHost) {
    let Some(learner) = (unsafe { (*h).learner }) else {
        return;
    };
    if !unsafe { (*h).lesson_open } {
        let lesson = {
            // SAFETY: the host lock serializes the lesson queue with the engine thread.
            let _g = unsafe { (*h).mutex.lock() };
            unsafe {
                if (*h).lessons.is_empty() {
                    return;
                }
                (*h).lessons.remove(0)
            }
        };
        if let Err(e) = (learner.begin)(learner.ctx, lesson.request, lesson.sink) {
            // SAFETY: `Explain.text` takes the error by shared reference; the message is owned by the event.
            let message = unsafe { (&*h).words(e.as_ref()).into_owned() };
            let failed = api::LearnEvent::Done { message };
            (lesson.sink.event)(lesson.sink.ctx, &failed);
            return;
        }
        unsafe { (*h).lesson_open = true };
    }
    let s = (learner.step)(learner.ctx);
    if s.changed {
        if let Some(store) = unsafe { (*h).cache } {
            unsafe { (*store).clear() };
        }
    }
    unsafe { (*h).lesson_open = !s.done };
    {
        // SAFETY: the host lock serializes the stale flag with submit and the engine thread.
        let _g = unsafe { (*h).mutex.lock() };
        unsafe { (*h).stale = s.stale };
    }
}
