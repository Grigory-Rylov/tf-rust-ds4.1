//! Versioned checkpoint, selected-layer and exact bounded-piece identity extends the rank/layout digest.
//! Mirrors the `bind` half of `session_identity.zig`.

use sha2::{Digest, Sha256};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Piece<'a> {
    pub role: &'a [u8],
    pub len: u64,
    pub stride: u64,
}

fn bytes(h: &mut Sha256, value: &[u8]) {
    h.update((value.len() as u64).to_le_bytes());
    h.update(value);
}

pub fn bind(
    h: &mut Sha256,
    checkpoint: [u8; 32],
    layers: &[u32],
    pieces: &[Piece<'_>],
    semantic_bytes: &[u8],
) {
    h.update(b"TF-DSV41-CUDA-SESSION-v2-fp8-584-132");
    h.update(checkpoint);
    let mut layer_bytes = Vec::with_capacity(layers.len() * 4);
    for l in layers {
        layer_bytes.extend_from_slice(&l.to_le_bytes());
    }
    bytes(h, &layer_bytes);
    bytes(h, semantic_bytes);
    for p in pieces {
        bytes(h, p.role);
        let mut shape = [0u8; 16];
        shape[..8].copy_from_slice(&p.len.to_le_bytes());
        shape[8..].copy_from_slice(&p.stride.to_le_bytes());
        h.update(shape);
    }
}

pub fn bind_hash(
    checkpoint: [u8; 32],
    layers: &[u32],
    pieces: &[Piece<'_>],
    semantic_bytes: &[u8],
) -> [u8; 32] {
    let mut h = Sha256::new();
    bind(&mut h, checkpoint, layers, pieces, semantic_bytes);
    let out = h.finalize();
    let mut sha = [0u8; 32];
    sha.copy_from_slice(&out);
    sha
}
