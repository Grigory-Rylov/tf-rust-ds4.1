//! Rank 1 (each of ranks 1-3 on the four-node split): the primitives rank 0 sends, run in order until it says done.
//! Port of `ref/lanes.zig`'s `follow()`.

use std::collections::HashMap;
use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::cuda_memory::DeviceBuffer;
use crate::engine::EngineError;
use crate::lanes::{Built, LanesError, Win, MAX_STREAMS};
use crate::lanes_wire::{Body, Frame};
use crate::link::Link;
use crate::model::Model;
use crate::prompt::Span;

/// A follower's verify times with `Model.prof` (a profile on ranks 1-3: rounds, issue and wall ns summed).
pub static FOLLOW_PROF: FollowProf = FollowProf {
    rounds: AtomicU64::new(0),
    enqueue: AtomicU64::new(0),
    forward: AtomicU64::new(0),
};

pub struct FollowProf {
    pub rounds: AtomicU64,
    pub enqueue: AtomicU64,
    pub forward: AtomicU64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FollowError {
    NoPeer,
    BadFrame,
    BadSlot,
    OutOfStep,
    BadChunk,
    UnknownSnapshot,
    GpuContextFailed,
    Link(String),
    Cuda(String),
    Lanes(LanesError),
}

impl fmt::Display for FollowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FollowError::NoPeer => f.write_str("no peer link"),
            FollowError::BadFrame => f.write_str("bad frame"),
            FollowError::BadSlot => f.write_str("bad slot"),
            FollowError::OutOfStep => f.write_str("out of step"),
            FollowError::BadChunk => f.write_str("bad chunk"),
            FollowError::UnknownSnapshot => f.write_str("unknown snapshot"),
            FollowError::GpuContextFailed => f.write_str("gpu context failed"),
            FollowError::Link(s) => write!(f, "link: {s}"),
            FollowError::Cuda(s) => write!(f, "cuda: {s}"),
            FollowError::Lanes(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for FollowError {}

impl From<LanesError> for FollowError {
    fn from(e: LanesError) -> Self {
        FollowError::Lanes(e)
    }
}

/// A primitive this rank refused: rank 0 runs the same one on the same inputs and refuses it at the same step, so
/// the follower reports it and takes the next frame instead of ending. A GPU fault that left the context failed
/// ends the follower.
fn refused(m: &mut Model<'static>, err: &EngineError) -> Result<(), FollowError> {
    println!("{{\"follow_refused\": \"{}\"}}", err);
    if matches!(err, EngineError::Cuda(_)) && m.context_failed() {
        return Err(FollowError::GpuContextFailed);
    }
    Ok(())
}

/// Rank 1: the primitives rank 0 sends, run in order until it says done.
pub fn follow(m: *mut Model<'static>) -> Result<(), FollowError> {
    // SAFETY: the caller keeps the model alive for the call; the engine thread owns it.
    let mm = unsafe { &mut *m };
    let peer_ptr: *const Link = match mm.peer() {
        Some(l) => l as *const Link,
        None => return Err(FollowError::NoPeer),
    };
    let pool_cap = mm.pool_cap;
    let mut buf = vec![0u8; (pool_cap + 1) * 4 + (1 << 16)];
    let mut seqs: [Vec<i32>; MAX_STREAMS] = std::array::from_fn(|_| Vec::new());
    let mut built = Built::new();
    let mut step: u64 = 0;
    let mut slot: usize = 0;
    let mut img_rows: Vec<u8> = Vec::new();
    let mut kept: HashMap<u64, DeviceBuffer<'static>> = HashMap::new();
    let res = follow_loop(
        m,
        peer_ptr,
        &mut buf,
        &mut seqs,
        &mut built,
        &mut step,
        &mut slot,
        &mut img_rows,
        &mut kept,
    );
    kept.clear();
    res
}

#[allow(clippy::too_many_arguments)]
fn follow_loop(
    m: *mut Model<'static>,
    peer_ptr: *const Link,
    buf: &mut [u8],
    seqs: &mut [Vec<i32>; MAX_STREAMS],
    built: &mut Built,
    step: &mut u64,
    slot: &mut usize,
    img_rows: &mut Vec<u8>,
    kept: &mut HashMap<u64, DeviceBuffer<'static>>,
) -> Result<(), FollowError> {
    loop {
        // SAFETY: the peer link lives in the model's fan while the model lives.
        let peer = unsafe { &*peer_ptr };
        let bytes = peer
            .recv_spin(buf, 20 * 1_000_000)
            .map_err(|e| FollowError::Link(e.to_string()))?;
        let frame = Frame::decode(bytes, MAX_STREAMS).map_err(|_| FollowError::BadFrame)?;
        if frame.step != *step {
            return Err(FollowError::OutOfStep);
        }
        *step += 1;
        // SAFETY: the caller keeps the model alive; this thread is the model's engine thread.
        let mm = unsafe { &mut *m };
        match frame.body {
            Body::FillBegin { slot: s, base, ids } => {
                *slot = s as usize;
                img_rows.clear();
                seqs[*slot] = ids;
                if let Err(e) = mm.fill_begin(*slot, base as usize) {
                    refused(mm, &e)?;
                }
            }
            Body::FillSwitch { slot: s, base } => {
                *slot = s as usize;
                img_rows.clear();
                if let Err(e) = mm.fill_begin(*slot, base as usize) {
                    refused(mm, &e)?;
                }
            }
            Body::FillChunk { start, n, replay } => {
                let start = start as usize;
                let n = n as usize;
                if start + n > seqs[*slot].len() {
                    return Err(FollowError::BadChunk);
                }
                if let Err(e) = mm.fill_chunk(&seqs[*slot][..start + n], start, n, replay as usize) {
                    refused(mm, &e)?;
                }
            }
            Body::Verify { windows } => {
                let nw = windows.len();
                if nw == 0 || nw > MAX_STREAMS {
                    return Err(FollowError::BadFrame);
                }
                let mut wins: Vec<Win> = Vec::with_capacity(nw);
                for w in windows {
                    wins.push(Win {
                        slot: w.slot as usize,
                        base: w.base as usize,
                        end: w.end as usize,
                        start: w.start as usize,
                        absorb: w.absorb,
                        ids: w.ids,
                    });
                }
                let rows = built.build(seqs, &wins)?;
                if let Err(e) = mm.verify(rows, &built.absorb[..nw]) {
                    refused(mm, &e)?;
                }
                if mm.prof {
                    FOLLOW_PROF.rounds.fetch_add(1, Ordering::Relaxed);
                    FOLLOW_PROF
                        .enqueue
                        .fetch_add(mm.t_enqueue, Ordering::Relaxed);
                    FOLLOW_PROF
                        .forward
                        .fetch_add(mm.t_forward, Ordering::Relaxed);
                }
            }
            Body::Pass {
                steps,
                tokens,
                q0,
                slots,
            } => {
                if tokens.is_empty() || tokens.len() > MAX_STREAMS {
                    return Err(FollowError::BadFrame);
                }
                if let Err(e) = mm.pass(&tokens, &q0, &slots, steps as usize) {
                    refused(mm, &e)?;
                }
            }
            Body::FillImages { spans, off, piece } => {
                let mut sp: Vec<Span> = Vec::with_capacity(spans.len());
                let mut row = 0usize;
                for (at, n) in spans {
                    sp.push(Span {
                        at: at as usize,
                        len: n as usize,
                        row,
                    });
                    row += n as usize;
                }
                let off = off as usize;
                let total = row * mm.cfg.hidden as usize * 2;
                if off != img_rows.len() || off + piece.len() > total || piece.is_empty() {
                    return Err(FollowError::BadFrame);
                }
                img_rows.extend_from_slice(&piece);
                if img_rows.len() == total {
                    if let Err(e) = mm.set_images(&sp, img_rows) {
                        refused(mm, &e)?;
                    }
                    img_rows.clear();
                }
            }
            Body::SnapSave { id, slot: s } => {
                let s = s as usize;
                let mut b = DeviceBuffer::alloc(mm.d, mm.snap_bytes())
                    .map_err(|e| FollowError::Cuda(format!("{e:?}")))?;
                if let Err(e) = mm.snap_copy(s, b.ptr(), true) {
                    drop(b);
                    refused(mm, &e)?;
                    continue;
                }
                let _ = &mut b;
                kept.insert(id, b);
            }
            Body::SnapRestore {
                id,
                slot: s,
                from,
                to,
                at,
            } => {
                let s = s as usize;
                let Some(b) = kept.get(&id) else {
                    return Err(FollowError::UnknownSnapshot);
                };
                if from != to {
                    if let Err(e) = mm.copy_extent(from as usize, to as usize, at as usize) {
                        refused(mm, &e)?;
                    }
                }
                if let Err(e) = mm.snap_copy(s, b.ptr(), false) {
                    refused(mm, &e)?;
                }
            }
            Body::SnapDrop { id } => {
                kept.remove(&id);
            }
            Body::Done => {
                mm.unwatch();
                return Ok(());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follow_error_display() {
        assert_eq!(FollowError::BadFrame.to_string(), "bad frame");
        assert_eq!(FollowError::OutOfStep.to_string(), "out of step");
        assert_eq!(
            FollowError::Lanes(LanesError::BadSlot).to_string(),
            "bad slot"
        );
    }
}
