//! A lane host's status counts: running and waiting requests, the 2 s decode and prompt rates, each stream's tokens.
//! Port of `ref/lane_host_status.zig`.

use std::ffi::c_void;
use std::sync::atomic::Ordering;

use tf_lanes::wyhash::Wyhash;

use crate::engine_api as api;
use crate::lane_host::LaneHost;

/// Tokens a round landed, and when.
pub struct Mark {
    pub at: i64,
    pub tokens: u64,
}

const WINDOW_NS: i64 = 2 * 1_000_000_000;

/// Engine.status: the counts, read under the host's lock.
pub fn read(ctx: *mut c_void, out: *mut api::Status, stream_tokens: &mut [u32]) {
    let h = ctx as *mut LaneHost;
    // SAFETY: `ctx` is the live LaneHost; the lock serializes shared state with the engine thread.
    let _g = unsafe { (*h).mutex.lock() };
    let now = unsafe { (*h).now_ns() };
    let mut tokens: u64 = 0;
    let n;
    unsafe {
        for m in (*h).decoded.iter() {
            if m.at >= now - WINDOW_NS {
                tokens += m.tokens;
            }
        }
        let live = &(*h).live_tokens;
        n = stream_tokens.len().min(live.len());
        stream_tokens[..n].copy_from_slice(&live[..n]);
        *out = api::Status {
            running: (*h).admitted.len() as u32,
            waiting: (*h).queued.len() as u32,
            decode_tokens_per_second: tokens as f64 / 2.0,
            prefill_tokens_per_second: if now - (*h).prefill_at <= WINDOW_NS {
                (*h).prefill_rate
            } else {
                0.0
            },
            preemptions: Some(0),
            warming: false,
            streams: n,
            generation_tokens: (*h).live_generated,
            fill_prompt_tokens: None,
            fill_tokens_left: None,
            fill_unknown: false,
            fill_run: 0,
        };
        fill_totals(&*h, &mut *out);
    }
}

/// Engine.stats: the backend's lifetime counters and phase timings, read under the host's lock.
pub fn stats(ctx: *mut c_void) -> api::EngineStats {
    let h = ctx as *mut LaneHost;
    // SAFETY: `ctx` is the live LaneHost; the lock serializes shared state with the engine thread.
    let _g = unsafe { (*h).mutex.lock() };
    // SAFETY: `core` is the lane core the host serves and lives as long as the host.
    let s = unsafe { (*h).core.as_ref() }
        .map(|c| c.backend.stats())
        .unwrap_or_default();
    s.into()
}

/// A job whose prompt pass has not reported yet is filling; the engine thread publishes that with `fill_on`.
fn fill_totals(h: &LaneHost, out: &mut api::Status) {
    let mut total: u64 = 0;
    let mut left: u64 = 0;
    let mut filling = false;
    let mut run: u64 = 0;
    // SAFETY: the backend vtable is fixed once the engine has loaded.
    let reported = unsafe { (*h.core).backend.reports_fill() }; // a backend that never stores `fill_at` has no honest totals
    for &jp in &h.admitted {
        // SAFETY: admitted jobs are live until their `Finished` event.
        let job = unsafe { &*jp };
        if !job.fill_on.load(Ordering::Acquire) || unsafe { (*job.request).background } {
            continue; // a warm pass prefills the next turn: no fill
        }
        filling = true;
        let mut fields: [u8; 16] = [0u8; 16]; // id and seq hashed apart: XOR of the raw values collides (2^0 == 3^1)
        fields[..8].copy_from_slice(&job.id.to_le_bytes());
        fields[8..].copy_from_slice(&job.seq.to_le_bytes());
        run = run.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ Wyhash::hash(0, &fields);
        if !reported {
            continue; // no counter for it: its prompt stays out of the totals rather than guessed
        }
        let prompt = unsafe {
            let r = &*job.request;
            r.prompt.len() as u64
        };
        total += prompt;
        let filled = job.stream.fill_at.load(Ordering::Relaxed) as u64;
        left += prompt.saturating_sub(filled);
    }
    if !filling {
        return;
    }
    if reported {
        out.fill_prompt_tokens = Some(total as u32);
        out.fill_tokens_left = Some(left as u32);
    } else {
        out.fill_unknown = true;
    }
    run &= (1u64 << 53) - 1; // JSON numbers stay exact to 2^53: a wider marker loses bits in the page's JavaScript
    out.fill_run = if run == 0 { 1 } else { run };
}

/// `n` tokens delivered now; marks older than the window drop.
pub fn note_decoded(h: *mut LaneHost, n: usize) {
    let now = unsafe { (*h).now_ns() };
    // SAFETY: the host lock serializes the decoded window with status readers.
    let _g = unsafe { (*h).mutex.lock() };
    unsafe {
        let decoded = &mut (*h).decoded;
        decoded.retain(|m| m.at >= now - WINDOW_NS);
        decoded.push(Mark { at: now, tokens: n as u64 });
    }
}

/// Each started stream's context and generated tokens, for the next status read.
pub fn note_live(h: *mut LaneHost) {
    // SAFETY: the host lock serializes the live token list with status readers.
    let _g = unsafe { (*h).mutex.lock() };
    unsafe {
        let live = &mut (*h).live_tokens;
        live.clear();
        (*h).live_generated = 0;
        for &jp in (*h).admitted.iter() {
            let job = &*jp;
            if job.started {
                live.push(job.stream.context.len() as u32);
                (*h).live_generated += job.stream.emitted().len() as u64;
            }
        }
    }
}
