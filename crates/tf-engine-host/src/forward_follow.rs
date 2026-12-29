//! The forward's plan link: the leader's operation messages and pure follower decoding.
//! Mirrors the host-only parts of `forward_follow.zig`.

use std::fmt;

use crate::forward_types::MultiSeg;
use crate::slots::OP_ROWS;

pub const OP_WINDOW: i64 = 1;
pub const OP_GREEDY: i64 = 2;
pub const OP_KEEP: i64 = 3;
pub const OP_STOP: i64 = 4;
pub const OP_DS_INGEST: i64 = 5;
pub const OP_DS_PROPOSE: i64 = 6;
pub const OP_PREFILL: i64 = 7;
pub const OP_SESS_SAVE: i64 = 8;
pub const OP_SESS_RESTORE: i64 = 9;
pub const OP_RELEASE: i64 = 10;
pub const OP_DS_RESET: i64 = 11;
pub const OP_SAMPLE: i64 = 12;
pub const OP_SAMPLE_MANY: i64 = 13;
pub const OP_TREE_DROP: i64 = 20;
pub const OP_GRAMMAR: i64 = 28;
pub const OP_CED_FINISH: i64 = 44;
pub const OP_SESS_PROMPT: i64 = 45;
pub const OP_SESS_ADMIT: i64 = 48;
pub const OP_PF_MULTI: i64 = 52;
pub const OP_CED_MULTI: i64 = 53;
pub const OP_AHEAD: i64 = 60;
pub const OP_CALIB_MARK: i64 = 64;
pub const OP_CALIB_GATHER: i64 = 65;

/// Rows operations from `slots.zig` are also part of the follower's recoverable pool set.
pub const OP_ROWS_KEEP: i64 = crate::slots::OP_ROWS_KEEP;
pub const OP_ROWS_DROP: i64 = crate::slots::OP_ROWS_DROP;
pub const OP_SELECT: i64 = crate::slots::OP_SELECT;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FollowError {
    BadPlan,
    BadWindow,
}

impl fmt::Display for FollowError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            FollowError::BadPlan => "bad follow plan",
            FollowError::BadWindow => "bad window",
        })
    }
}

impl std::error::Error for FollowError {}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessOp {
    Save,
    Prompt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FollowFailure {
    MissingTritonVariant,
    PoolExhausted,
    Other,
}

/// Only agreed pre-launch pool operations continue; device and transport errors remain fatal.
pub fn recoverable(op: i64, err: FollowFailure) -> bool {
    if err == FollowFailure::MissingTritonVariant {
        return true;
    }
    if err != FollowFailure::PoolExhausted {
        return false;
    }
    matches!(op, OP_WINDOW | OP_PREFILL | OP_PF_MULTI | OP_ROWS)
}

/// Rank 0: a sampled choice's message to the followers (before its gathers).
pub fn send_sample_message(ints: &[i64]) -> Vec<i64> {
    ints.to_vec()
}

/// Several slots' CED decoder replays in one run; the leader sends the run first.
pub fn replay_multi_message(slots: &[u32]) -> Result<Vec<i64>, FollowError> {
    if slots.len() > 16 {
        return Err(FollowError::BadWindow);
    }
    let mut msg = Vec::with_capacity(2 + slots.len());
    msg.push(OP_CED_MULTI);
    msg.push(slots.len() as i64);
    msg.extend(slots.iter().map(|&s| s as i64));
    Ok(msg)
}

/// Several slots' prompt segments in one run; the leader sends the run first.
pub fn prefill_multi_message(segs: &[MultiSeg]) -> Vec<i64> {
    if segs.is_empty() {
        return Vec::new();
    }
    let mut msg = Vec::with_capacity(2 + 3 * segs.len() + segs.iter().map(|s| s.ids.len()).sum::<usize>());
    msg.push(OP_PF_MULTI);
    msg.push(segs.len() as i64);
    for sg in segs {
        msg.push(sg.slot as i64);
        msg.push(sg.start as i64);
        msg.push(sg.ids.len() as i64);
    }
    for sg in segs {
        msg.extend(sg.ids.iter().map(|&t| t as i64));
    }
    msg
}

/// Rank 0: a session operation to the followers (before running it).
pub fn send_sess_message(op: SessOp, id: u32) -> [i64; 2] {
    let op = match op {
        SessOp::Save => OP_SESS_SAVE,
        SessOp::Prompt => OP_SESS_PROMPT,
    };
    [op, id as i64]
}

/// Rank 0: a request's admission to the followers: its key words, its pages and the entries to evict first.
pub fn send_sess_admit_message(need: u32, spills: &[u32], key: &[u32]) -> Vec<i64> {
    let mut msg = Vec::with_capacity(4 + key.len() + spills.len());
    msg.extend([
        OP_SESS_ADMIT,
        need as i64,
        spills.len() as i64,
        key.len() as i64,
    ]);
    msg.extend(key.iter().map(|&k| k as i64));
    msg.extend(spills.iter().map(|&id| id as i64));
    msg
}

pub fn ds_reset_op() -> [i64; 1] {
    [OP_DS_RESET]
}

pub fn ds_ingest_op(start: u64, row0: u32, n: u32, avail: u32) -> [i64; 5] {
    [OP_DS_INGEST, start as i64, row0 as i64, n as i64, avail as i64]
}

pub fn ds_propose_op(anchor: u32, start: u64) -> [i64; 3] {
    [OP_DS_PROPOSE, anchor as i64, start as i64]
}

/// A follower's `op_calib_gather`: its marks paired up (end - start) as its samples.
pub fn follow_calib_samples(marks: &[i64], n: usize) -> Vec<i64> {
    if marks.len() == 2 * n {
        (0..n).map(|k| marks[2 * k + 1] - marks[2 * k]).collect()
    } else {
        vec![-1; n]
    }
}

fn to_u32(v: i64) -> Result<u32, FollowError> {
    u32::try_from(v).map_err(|_| FollowError::BadPlan)
}

fn to_u64(v: i64) -> Result<u64, FollowError> {
    u64::try_from(v).map_err(|_| FollowError::BadPlan)
}

fn to_usize(v: i64) -> Result<usize, FollowError> {
    usize::try_from(v).map_err(|_| FollowError::BadPlan)
}

/// `op_window` decoding: `[op, n, ids...]`.
pub fn parse_window(msg: &[i64]) -> Result<Vec<u32>, FollowError> {
    if msg.len() < 2 || msg[0] != OP_WINDOW {
        return Err(FollowError::BadPlan);
    }
    let n = to_usize(msg[1])?;
    if msg.len() < 2 + n {
        return Err(FollowError::BadPlan);
    }
    msg[2..2 + n].iter().map(|&t| to_u32(t)).collect()
}

/// `op_prefill` accumulation: `[op, total, at, ids...]`; returns whether the prompt is complete.
pub fn apply_prefill(msg: &[i64], prompt: &mut Vec<u32>) -> Result<bool, FollowError> {
    if msg.len() < 3 || msg[0] != OP_PREFILL {
        return Err(FollowError::BadPlan);
    }
    let total = to_usize(msg[1])?;
    let at = to_usize(msg[2])?;
    if at == 0 {
        prompt.clear();
    }
    if at != prompt.len() {
        return Err(FollowError::BadPlan);
    }
    for &t in &msg[3..] {
        prompt.push(to_u32(t)?);
    }
    if prompt.len() > total {
        return Err(FollowError::BadPlan);
    }
    Ok(prompt.len() == total)
}

/// `op_pf_multi` decoding: `[op, ns, (slot, start, rows) * ns, ids...]`.
pub fn parse_pf_multi(msg: &[i64]) -> Result<Vec<MultiSeg>, FollowError> {
    if msg.len() < 2 || msg[0] != OP_PF_MULTI {
        return Err(FollowError::BadPlan);
    }
    let ns = to_usize(msg[1])?;
    if ns == 0 || ns > 16 || msg.len() < 2 + 3 * ns {
        return Err(FollowError::BadPlan);
    }
    let ids_start = 2 + 3 * ns;
    let prompt: Vec<u32> = msg[ids_start..]
        .iter()
        .map(|&t| to_u32(t))
        .collect::<Result<_, _>>()?;
    let mut segs = Vec::with_capacity(ns);
    let mut at = 0usize;
    for j in 0..ns {
        let n = to_usize(msg[4 + 3 * j])?;
        if at + n > prompt.len() {
            return Err(FollowError::BadPlan);
        }
        segs.push(MultiSeg {
            slot: to_u32(msg[2 + 3 * j])?,
            start: to_u64(msg[3 + 3 * j])?,
            ids: prompt[at..at + n].to_vec(),
        });
        at += n;
    }
    if at != prompt.len() {
        return Err(FollowError::BadPlan);
    }
    Ok(segs)
}

/// `op_ced_multi` decoding: `[op, ns, slots...]`.
pub fn parse_ced_multi(msg: &[i64]) -> Result<Vec<u32>, FollowError> {
    if msg.len() < 2 || msg[0] != OP_CED_MULTI {
        return Err(FollowError::BadPlan);
    }
    let ns = to_usize(msg[1])?;
    if ns < 2 || ns > 16 || msg.len() != 2 + ns {
        return Err(FollowError::BadPlan);
    }
    msg[2..].iter().map(|&x| to_u32(x)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn seg(slot: u32, start: u64, ids: &[u32]) -> MultiSeg {
        MultiSeg {
            slot,
            start,
            ids: ids.to_vec(),
        }
    }

    #[test]
    fn drafter_and_session_messages_match_the_wire_layout() {
        assert_eq!(ds_reset_op(), [11]);
        assert_eq!(ds_ingest_op(5, 2, 3, 4), [5, 5, 2, 3, 4]);
        assert_eq!(ds_propose_op(9, 100), [6, 9, 100]);
        assert_eq!(send_sess_message(SessOp::Save, 7), [8, 7]);
        assert_eq!(send_sess_message(SessOp::Prompt, 7), [45, 7]);
        assert_eq!(
            send_sess_admit_message(4, &[8, 9], &[1, 2, 3]),
            [48, 4, 2, 3, 1, 2, 3, 8, 9]
        );
        assert_eq!(send_sample_message(&[12, 1, 2]), vec![12, 1, 2]);
    }

    #[test]
    fn multi_segment_messages_round_trip_through_follower_decoding() {
        let segs = vec![seg(2, 10, &[7, 8]), seg(0, 40, &[100])];
        let msg = prefill_multi_message(&segs);
        assert_eq!(msg, vec![52, 2, 2, 10, 2, 0, 40, 1, 7, 8, 100]);
        let got = parse_pf_multi(&msg).unwrap();
        assert_eq!(got.len(), 2);
        assert_eq!((got[0].slot, got[0].start, got[0].ids.clone()), (2, 10, vec![7, 8]));
        assert_eq!((got[1].slot, got[1].start, got[1].ids.clone()), (0, 40, vec![100]));
        assert!(prefill_multi_message(&[]).is_empty());

        let slots = vec![0u32, 3];
        let msg = replay_multi_message(&slots).unwrap();
        assert_eq!(msg, vec![53, 2, 0, 3]);
        assert_eq!(parse_ced_multi(&msg).unwrap(), slots);
        assert_eq!(replay_multi_message(&vec![0u32; 17]), Err(FollowError::BadWindow));
        assert_eq!(parse_ced_multi(&[53, 1, 0]), Err(FollowError::BadPlan));
    }

    #[test]
    fn window_and_prefill_decoding_validate_bounds() {
        assert_eq!(parse_window(&[1, 2, 5, 6]), Ok(vec![5, 6]));
        assert_eq!(parse_window(&[1, 3, 5, 6]), Err(FollowError::BadPlan));
        assert_eq!(parse_window(&[1, 2, -1, 6]), Err(FollowError::BadPlan));
        assert_eq!(parse_window(&[2, 1, 5]), Err(FollowError::BadPlan));

        let mut prompt = Vec::new();
        assert_eq!(apply_prefill(&[7, 3, 0, 4, 5], &mut prompt), Ok(false));
        assert_eq!(prompt, vec![4, 5]);
        assert_eq!(apply_prefill(&[7, 3, 2, 6], &mut prompt), Ok(true));
        assert_eq!(prompt, vec![4, 5, 6]);
        assert_eq!(apply_prefill(&[7, 3, 2, 9], &mut prompt), Err(FollowError::BadPlan));
        assert_eq!(apply_prefill(&[7, 2, 1], &mut prompt), Err(FollowError::BadPlan));
        assert_eq!(apply_prefill(&[7, 3, 0, 1, 2, 3, 4], &mut prompt), Err(FollowError::BadPlan));
    }

    #[test]
    fn calib_samples_and_recoverable_pool_rules() {
        assert_eq!(follow_calib_samples(&[10, 20, 100, 130], 2), vec![10, 30]);
        assert_eq!(follow_calib_samples(&[10, 20, 30], 2), vec![-1, -1]);
        assert_eq!(follow_calib_samples(&[], 0), Vec::<i64>::new());

        for op in [OP_WINDOW, OP_PREFILL, OP_PF_MULTI, OP_ROWS] {
            assert!(recoverable(op, FollowFailure::PoolExhausted));
            assert!(recoverable(op, FollowFailure::MissingTritonVariant));
            assert!(!recoverable(op, FollowFailure::Other));
        }
        assert!(!recoverable(OP_SESS_RESTORE, FollowFailure::PoolExhausted));
        assert!(!recoverable(9999, FollowFailure::PoolExhausted));
        assert!(recoverable(OP_WINDOW, FollowFailure::MissingTritonVariant));
    }
}
