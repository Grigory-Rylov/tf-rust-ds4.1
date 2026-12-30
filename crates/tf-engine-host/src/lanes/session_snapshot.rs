//! Parking a bounded slot snapshot: role views borrow the source bytes, the slot blob borrows Snap storage.
//! Mirrors the pure host parts of `session_snapshot.zig`.

use crate::ced::RING_ROWS;
use crate::forward_types::Stash;
use crate::session_codec::{CED_AT, DS_AT, MAX_NGRAM, SLOT_BYTES};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PieceSpec {
    pub role: String,
    pub len: usize,
}

#[derive(Clone, Debug)]
pub struct BlobView<'a> {
    pub name: &'a str,
    pub bytes: &'a [u8],
    pub owned: bool,
}

#[derive(Clone, Debug)]
pub struct Snap {
    pub pieces: Vec<PieceSpec>,
    pub bytes: Vec<u8>,
    pub pos: u64,
    pub tail: [u32; MAX_NGRAM],
    pub tail_len: usize,
    pub stash: Stash,
    /// serialized on parking; the slot blob borrows this storage alongside the role views
    pub slot: [u8; SLOT_BYTES],
    /// the drafter's rows the snapshot holds (a restore's context start is pos - ds_rows)
    pub ds_rows: u64,
    /// `Bounded.nbytes` of this snapshot: the RAM tier's measure
    pub measure: u64,
}

impl Snap {
    pub fn new(
        pieces: Vec<PieceSpec>,
        bytes: Vec<u8>,
        pos: u64,
        tail: [u32; MAX_NGRAM],
        tail_len: usize,
        stash: Stash,
        ds_rows: u64,
        measure: u64,
    ) -> Self {
        Self {
            pieces,
            bytes,
            pos,
            tail,
            tail_len,
            stash,
            slot: [0u8; SLOT_BYTES],
            ds_rows,
            measure,
        }
    }

    pub fn nbytes(&self) -> u64 {
        std::mem::size_of::<Self>() as u64 + self.bytes.len() as u64
    }

    fn write_slot(&mut self) {
        self.slot.fill(0);
        self.slot[0..8].copy_from_slice(&self.pos.to_le_bytes());
        self.slot[8..16].copy_from_slice(&(self.tail_len as u64).to_le_bytes());
        for i in 0..MAX_NGRAM {
            let v = if i < self.tail_len { self.tail[i] } else { 0 };
            self.slot[16 + 4 * i..16 + 4 * i + 4].copy_from_slice(&v.to_le_bytes());
        }
        let c = &mut self.slot[CED_AT..];
        c[0..8].copy_from_slice(&self.stash.from.to_le_bytes());
        c[8..16].copy_from_slice(&self.stash.hi.to_le_bytes());
        for i in 0..RING_ROWS as usize {
            c[16 + 4 * i..16 + 4 * i + 4]
                .copy_from_slice(&self.stash.ids[i].to_le_bytes());
        }
        self.slot[DS_AT..DS_AT + 8].copy_from_slice(&self.ds_rows.to_le_bytes());
    }

    /// Blobs borrow Snap storage; only descriptors are owned. `owned` is always false here.
    pub fn blobs(&mut self) -> Vec<BlobView<'_>> {
        self.write_slot();
        let mut out = Vec::with_capacity(self.pieces.len() + 1);
        let mut at = 0usize;
        for pc in &self.pieces {
            out.push(BlobView {
                name: pc.role.as_str(),
                bytes: &self.bytes[at..at + pc.len],
                owned: false,
            });
            at += pc.len;
        }
        out.push(BlobView {
            name: "slot",
            bytes: &self.slot,
            owned: false,
        });
        out
    }
}

