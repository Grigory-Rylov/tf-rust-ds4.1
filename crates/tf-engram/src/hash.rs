//! Exact DeepSeek AI inference/engram.py hashes; metadata from the released Flash configuration.
//! Mirrors `engram_hash.zig`.

use sha2::{Digest, Sha256};

use crate::{EngramError, Result};

pub const ORDER: usize = 4;
pub const HEADS: usize = 8;
pub const COLUMNS: usize = 24;
pub const DEAD: i32 = -1;
pub const RAW_VOCAB: u32 = 129280;
pub const COMPRESSED_VOCAB: u32 = 99092;
pub const PAD_ID: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    pub layer_id: u32,
    pub rows: u32,
    pub multipliers: [u64; ORDER],
    pub primes: [u32; COLUMNS],
    pub offsets: [u32; COLUMNS],
}

const fn layer(
    layer_id: u32,
    rows: u32,
    multipliers: [u64; ORDER],
    primes: [u32; COLUMNS],
) -> Layer {
    let mut offsets = [0u32; COLUMNS];
    let mut offset = 0u32;
    let mut i = 0;
    while i < COLUMNS {
        offsets[i] = offset;
        offset += primes[i];
        i += 1;
    }
    assert!(offset == rows);
    Layer {
        layer_id,
        rows,
        multipliers,
        primes,
        offsets,
    }
}

pub const LAYERS: [Layer; 2] = [
    layer(
        1,
        384006168,
        [76632096046245, 4839876093313, 35959672319349, 73987337458391],
        [
            16000057, 16000079, 16000081, 16000097, 16000121, 16000129, 16000133, 16000183,
            16000189, 16000207, 16000211, 16000253, 16000277, 16000289, 16000307, 16000321,
            16000339, 16000381, 16000393, 16000399, 16000403, 16000409, 16000447, 16000463,
        ],
    ),
    layer(
        14,
        384016682,
        [67716810739261, 51510806800915, 30921347202721, 82619226485591],
        [
            16000477, 16000487, 16000499, 16000507, 16000511, 16000573, 16000609, 16000627,
            16000667, 16000669, 16000693, 16000697, 16000711, 16000729, 16000759, 16000769,
            16000781, 16000799, 16000813, 16000819, 16000841, 16000877, 16000879, 16000889,
        ],
    ),
];

fn word(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap())
}

fn qword(bytes: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(bytes[at..at + 8].try_into().unwrap())
}

/// Borrowed packed metadata; the caller owns the blob.
#[derive(Clone, Copy, Debug)]
pub struct TokenMap<'a> {
    pub bytes: &'a [u8],
}

impl<'a> TokenMap<'a> {
    pub fn parse(blob: &'a [u8]) -> Result<Self> {
        const HEADER: usize = 96;
        const LAYER_SIZE: usize = 232;
        let map_offset = HEADER + LAYERS.len() * LAYER_SIZE;
        if blob.len() != map_offset + RAW_VOCAB as usize * 4 || &blob[0..8] != b"DSENGR01" {
            return Err(EngramError::InvalidEngramMetadata);
        }
        let expected = [
            RAW_VOCAB,
            COMPRESSED_VOCAB,
            PAD_ID,
            ORDER as u32,
            HEADS as u32,
            LAYERS.len() as u32,
        ];
        for (i, value) in expected.into_iter().enumerate() {
            if word(blob, 8 + i * 4) != value {
                return Err(EngramError::InvalidEngramMetadata);
            }
        }
        // Reject a tokenizer which happened to have the right size but normalized differently.
        const TOKENIZER_SHA: [u8; 32] = [
            0xc9, 0x0d, 0xfa, 0x01, 0x24, 0x9d, 0xb1, 0xbe, 0x42, 0x45, 0x78, 0x0a, 0x05, 0x2e,
            0xde, 0x75, 0x2e, 0x13, 0x61, 0xc6, 0x12, 0xac, 0x6d, 0x08, 0xe2, 0xbd, 0xad, 0xa7,
            0xd5, 0x99, 0x47, 0x6b,
        ];
        if blob[32..64] != TOKENIZER_SHA {
            return Err(EngramError::InvalidEngramTokenizer);
        }
        for (i, meta) in LAYERS.iter().enumerate() {
            let at = HEADER + i * LAYER_SIZE;
            if word(blob, at) != meta.layer_id || word(blob, at + 4) != meta.rows {
                return Err(EngramError::InvalidEngramMetadata);
            }
            for (j, v) in meta.multipliers.iter().enumerate() {
                if qword(blob, at + 8 + j * 8) != *v {
                    return Err(EngramError::InvalidEngramMetadata);
                }
            }
            for (j, v) in meta.primes.iter().enumerate() {
                if word(blob, at + 40 + j * 4) != *v {
                    return Err(EngramError::InvalidEngramMetadata);
                }
            }
            for (j, v) in meta.offsets.iter().enumerate() {
                if word(blob, at + 136 + j * 4) != *v {
                    return Err(EngramError::InvalidEngramMetadata);
                }
            }
        }
        let result = TokenMap {
            bytes: &blob[map_offset..],
        };
        for id in 0..RAW_VOCAB as usize {
            if word(result.bytes, id * 4) >= COMPRESSED_VOCAB {
                return Err(EngramError::InvalidEngramTokenMap);
            }
        }
        if result.get(PAD_ID)? != PAD_ID {
            return Err(EngramError::InvalidEngramTokenMap);
        }
        const MAP_SHA: [u8; 32] = [
            0xc6, 0x0a, 0x86, 0x32, 0x2e, 0xc1, 0x7b, 0x41, 0x42, 0xbf, 0xef, 0x3c, 0x57, 0xa8,
            0xd8, 0x1f, 0xb4, 0x28, 0x55, 0x0c, 0xdf, 0x48, 0x7f, 0x88, 0xa4, 0x32, 0x0c, 0xb5,
            0x9f, 0xe4, 0x64, 0x81,
        ];
        let digest = Sha256::digest(result.bytes);
        if digest.as_slice() != MAP_SHA {
            return Err(EngramError::InvalidEngramTokenMap);
        }
        Ok(result)
    }

    pub fn get(&self, token: u32) -> Result<u32> {
        if token as usize >= self.bytes.len() / 4 {
            return Err(EngramError::InvalidEngramToken);
        }
        Ok(word(self.bytes, token as usize * 4))
    }
}

/// Only the previous three positions are retained, including DEAD positions; newest is first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct History {
    pub tail: [i32; ORDER - 1],
    pub position: u64,
}

impl Default for History {
    fn default() -> Self {
        Self {
            tail: [DEAD; ORDER - 1],
            position: 0,
        }
    }
}

impl History {
    pub fn reset(&mut self) {
        *self = Self::default();
    }

    pub fn snapshot(&self) -> Self {
        *self
    }

    /// Restore before replaying the accepted prefix of a speculative chunk.
    pub fn rollback(&mut self, saved: Self) {
        *self = saved;
    }

    pub fn push(&mut self, compressed: i32, meta: &Layer) -> Result<[u32; COLUMNS]> {
        if self.position == u64::MAX {
            return Err(EngramError::InvalidEngramChunk);
        }
        if compressed < DEAD || compressed >= COMPRESSED_VOCAB as i32 {
            return Err(EngramError::InvalidEngramCompressedId);
        }
        let mut tokens = [PAD_ID; ORDER];
        let mut blocked = compressed == DEAD;
        if !blocked {
            tokens[0] = compressed as u32;
        }
        for i in 0..ORDER - 1 {
            blocked = blocked || self.position <= i as u64 || self.tail[i] == DEAD;
            if !blocked {
                tokens[i + 1] = self.tail[i] as u32;
            }
        }
        let mut result = [0u32; COLUMNS];
        hash_values(
            &tokens,
            &meta.multipliers,
            &meta.primes,
            &meta.offsets,
            HEADS,
            &mut result,
        );
        self.tail[2] = self.tail[1];
        self.tail[1] = self.tail[0];
        self.tail[0] = compressed;
        self.position += 1;
        Ok(result)
    }
}

/// Single sequence, token mask bytes (0=DEAD), output [tokens,24], no allocations or lost chunk history.
pub fn hash_chunk(
    history: &mut History,
    map: &TokenMap<'_>,
    meta: &Layer,
    ids: &[u32],
    mask: Option<&[u8]>,
    out: &mut [[u32; COLUMNS]],
) -> Result<()> {
    if out.len() != ids.len() || mask.is_some_and(|m| m.len() != ids.len()) {
        return Err(EngramError::InvalidEngramChunk);
    }
    if ids.len() as u64 > u64::MAX - history.position {
        return Err(EngramError::InvalidEngramChunk);
    }
    // Validate the entire chunk before mutating history.
    for &token in ids {
        map.get(token)?;
    }
    for (i, &token) in ids.iter().enumerate() {
        let compressed = match mask {
            Some(m) if m[i] == 0 => DEAD,
            _ => map.get(token)? as i32,
        };
        out[i] = history.push(compressed, meta)?;
    }
    Ok(())
}

/// One hash equation for canonical history and the chain's window/lookback adapter.
pub fn hash_values(
    tokens: &[u32],
    mult: &[u64],
    primes: &[u32],
    offsets: &[u32],
    head_count: usize,
    out: &mut [u32],
) {
    let mut rolling: u64 = 0;
    for (shift, &token) in tokens.iter().enumerate() {
        rolling ^= (token as u64).wrapping_mul(mult[shift]);
        if shift == 0 {
            continue;
        }
        for head in 0..head_count {
            let col = (shift - 1) * head_count + head;
            out[col] = (rolling % primes[col] as u64 + offsets[col] as u64) as u32;
        }
    }
}
