//! A lane host's Recall: each drafted stream's reader of the record, and the prompts and replies its requests add.
//! Port of `ref/lane_host_recall.zig`.

use std::ffi::c_void;

use tf_lanes::{recall, recall_store};

use crate::engine_api as api;
use crate::lane_host::{Job, LaneHost};

/// A job's Recall: its reader of the record while `reading`, and the counters its reply's stats carry.
pub struct Slot {
    pub reader: recall::Reader,
    pub reading: bool,
    pub telemetry: [u8; 256],
}

impl Default for Slot {
    fn default() -> Slot {
        Slot {
            reader: recall::Reader::default(),
            reading: false,
            telemetry: [0u8; 256],
        }
    }
}

/// The record later requests draft from and add to, set once before the server takes requests.
pub fn attach(ctx: *mut c_void, store: *mut recall_store::Store) {
    let h = ctx as *mut LaneHost;
    // SAFETY: the host lock serializes the record pointer with the engine thread.
    let _g = unsafe { (*h).mutex.lock() };
    unsafe { (*h).recall = Some(store) };
}

/// A drafted request's reader of the record (None: no record, or a request that drafts nothing).
pub fn reader(h: *mut LaneHost, job: *mut Job) -> Option<*mut recall::Reader> {
    let store = unsafe { (*h).recall }?;
    // SAFETY: the request stays valid until the job's `Finished` event.
    if !unsafe { (*(*job).request).drafts } {
        return None;
    }
    unsafe {
        let slot = &mut (*job).recall;
        slot.reader = recall::Reader::new(&mut (*store).shared);
        slot.reading = true;
        Some(&mut slot.reader as *mut recall::Reader)
    }
}

/// Its prompt and reply go in unless it is a background pass (a reply prefilled again) or a lesson's untaught request.
fn writes(job: &Job) -> bool {
    // SAFETY: the request stays valid until the job's `Finished` event.
    let r = unsafe { &*job.request };
    !r.background && !r.untaught
}

/// The prompt pass ended: what came before its resume point an earlier request read already.
pub fn prompted(h: *mut LaneHost, job: *mut Job) {
    let Some(store) = (unsafe { (*h).recall }) else {
        return;
    };
    // SAFETY: jobs on the engine thread own live requests and streams.
    if writes(unsafe { &*job }) {
        unsafe {
            let r = &*(*job).request;
            (*store).read_prompt(r.prompt, (*job).stream.cached);
        }
    }
}

/// The stream ended: its reply goes in after its prompt's tail; `stats` with its reader's counters for the reply.
pub fn finished(
    h: *mut LaneHost,
    job: *mut Job,
    reason: api::Reason,
    stats: api::Stats,
) -> api::Stats {
    let mut told = stats;
    let Some(store) = (unsafe { (*h).recall }) else {
        return told;
    };
    if reason != api::Reason::Failed && writes(unsafe { &*job }) {
        unsafe {
            let r = &*(*job).request;
            let reply = (*job).stream.emitted();
            (*store).read_reply(r.prompt, reply);
        }
    }
    unsafe {
        let Slot { reader, reading, telemetry } = &mut (*job).recall;
        if *reading {
            let text = reader.telemetry(telemetry);
            told.telemetry_json = text.to_vec();
        }
    }
    told
}

/// A job whose stream is torn down (finished, or requeued for memory) frees its reader.
pub fn release(job: *mut Job) {
    unsafe {
        let slot = &mut (*job).recall;
        if !slot.reading {
            return;
        }
        slot.reader.deinit();
        slot.reading = false;
    }
}
