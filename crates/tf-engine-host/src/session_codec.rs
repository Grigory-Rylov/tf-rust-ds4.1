//! Validate a complete bounded-state image before uploading or publishing any metadata.
//! Mirrors `session_codec.zig`.

use crate::ced::{KEEP_ROWS, RING_ROWS};
use crate::forward_types::Stash;

pub const MAX_NGRAM: usize = 8;
pub const MAX_VID_ROWS: u32 = 1 << 20;
pub const VBASE: u32 = 1 << 24;
pub const CED_AT: usize = 16 + 4 * MAX_NGRAM;
pub const DS_AT: usize = CED_AT + 16 + 4 * RING_ROWS as usize;
pub const SLOT_BYTES: usize = DS_AT + 8;

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum SessionCodecError {
    #[error("BadBlob")]
    BadBlob,
}

pub struct PieceSpec<'a> {
    pub role: &'a str,
    pub len: usize,
}

pub struct Blob<'a> {
    pub name: &'a str,
    pub bytes: &'a [u8],
}

pub struct Context<'a> {
    pub pieces: &'a [PieceSpec<'a>],
    pub capacity: u64,
    pub vocab: u32,
    pub replay: bool,
    pub window: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Metadata {
    pub pos: u64,
    pub tail_len: usize,
    pub tail: [u32; MAX_NGRAM],
    pub stash: Stash,
    pub ds: u64,
}

fn valid_model_id(id: u32, vocab: u32) -> bool {
    id < vocab || (id >= VBASE && id - VBASE < MAX_VID_ROWS)
}

fn le_u64(bytes: &[u8], off: usize) -> u64 {
    u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap())
}

fn le_u32(bytes: &[u8], off: usize) -> u32 {
    u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap())
}

pub fn validate(ctx: &Context<'_>, bs: &[Blob<'_>]) -> Result<Metadata, SessionCodecError> {
    if bs.len() != ctx.pieces.len() + 1 {
        return Err(SessionCodecError::BadBlob);
    }
    let mut slot: Option<&[u8]> = None;
    for (i, b) in bs.iter().enumerate() {
        for prior in &bs[..i] {
            if b.name == prior.name {
                return Err(SessionCodecError::BadBlob);
            }
        }
        if b.name == "slot" {
            slot = Some(b.bytes);
            continue;
        }
        let pc = ctx
            .pieces
            .iter()
            .find(|p| p.role == b.name)
            .ok_or(SessionCodecError::BadBlob)?;
        if pc.len != b.bytes.len() {
            return Err(SessionCodecError::BadBlob);
        }
    }
    let bytes = slot.ok_or(SessionCodecError::BadBlob)?;
    if bytes.len() != SLOT_BYTES {
        return Err(SessionCodecError::BadBlob);
    }
    let pos = le_u64(bytes, 0);
    let tail_len = le_u64(bytes, 8);
    if pos > ctx.capacity || tail_len >= MAX_NGRAM as u64 || tail_len > pos {
        return Err(SessionCodecError::BadBlob);
    }
    let mut m = Metadata {
        pos,
        tail_len: tail_len as usize,
        tail: [0u32; MAX_NGRAM],
        stash: Stash::new(),
        ds: le_u64(bytes, DS_AT),
    };
    for i in 0..MAX_NGRAM {
        m.tail[i] = le_u32(bytes, 16 + 4 * i);
        if (i as u64) < tail_len && !valid_model_id(m.tail[i], ctx.vocab) {
            return Err(SessionCodecError::BadBlob);
        }
    }
    let c = &bytes[CED_AT..];
    m.stash.from = le_u64(c, 0);
    m.stash.hi = le_u64(c, 8);
    if m.stash.from > m.stash.hi || m.stash.hi > pos {
        return Err(SessionCodecError::BadBlob);
    }
    if !ctx.replay && (m.stash.from != 0 || m.stash.hi != 0) {
        return Err(SessionCodecError::BadBlob);
    }
    for i in 0..RING_ROWS as usize {
        m.stash.ids[i] = le_u32(c, 16 + 4 * i);
    }
    let mut at = m
        .stash
        .from
        .max(m.stash.hi.saturating_sub(KEEP_ROWS as u64));
    while at < m.stash.hi {
        if !valid_model_id(m.stash.ids[(at % RING_ROWS as u64) as usize], ctx.vocab) {
            return Err(SessionCodecError::BadBlob);
        }
        at += 1;
    }
    if m.ds > pos || m.ds > ctx.window {
        return Err(SessionCodecError::BadBlob);
    }
    Ok(m)
}
