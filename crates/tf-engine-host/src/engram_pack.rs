//! The release's FP8 Engram tables as the packed row shards `engram_rows` reads, streamed.
//! Mirrors the host packing parts of `engram_pack.zig`.

use std::fs::{self, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;

use tf_engram::rows::{HEADER_BYTES, MAGIC, ROW_BYTES, VALUES};
use tf_engram::EngramError;

use crate::engram_tables::{Plan, Span};
use crate::pack::{Pack, PackError, Span as ByteSpan};

pub const DEFAULT_CHUNK: u64 = 1 << 16;
const WEIGHT_SUFFIX: &str = ".engram.embed.weight";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngramPackError {
    Pack(PackError),
    Engram(EngramError),
    InvalidChunk,
    InvalidEngramSpan,
    NoEngramTableRows,
    Io(String),
}

impl From<PackError> for EngramPackError {
    fn from(e: PackError) -> Self {
        EngramPackError::Pack(e)
    }
}

impl From<EngramError> for EngramPackError {
    fn from(e: EngramError) -> Self {
        EngramPackError::Engram(e)
    }
}

/// The shard's file name for one rank of one world (`engram_rows` opens exactly this name).
pub fn shard_name(layer: u32, span: Span) -> String {
    format!("engram-l{}-r{}of{}.bin", layer, span.rank, span.world)
}

/// The shard's header block: magic, layer, first row, end row, total rows, row bytes, then zeros to 4096.
pub fn header(layer: u32, span: Span) -> [u8; HEADER_BYTES as usize] {
    let mut b = [0u8; HEADER_BYTES as usize];
    for (i, v) in [
        MAGIC,
        layer as u64,
        span.lo,
        span.hi,
        span.total,
        ROW_BYTES,
    ]
    .into_iter()
    .enumerate()
    {
        b[8 * i..8 * i + 8].copy_from_slice(&v.to_le_bytes());
    }
    b
}

/// The release's Engram layers, ascending: every `layers.N.engram.embed.weight` the pack holds.
pub fn layers_of(p: &Pack) -> Vec<u32> {
    let mut out = Vec::new();
    for (name, _) in p.entries() {
        let Some(id) = name
            .strip_prefix("layers.")
            .and_then(|s| s.strip_suffix(WEIGHT_SUFFIX))
        else {
            continue;
        };
        if let Ok(layer) = id.parse::<u32>() {
            out.push(layer);
        }
    }
    out.sort_unstable();
    out
}

/// The table of `layer`: its E4M3 codes [rows][256] and E8M0 scales [rows][8], shapes checked.
pub fn table_of(p: &Pack, layer: u32) -> Result<Plan, EngramPackError> {
    let w = p.need(&format!("layers.{layer}{WEIGHT_SUFFIX}"))?;
    if w.rank != 2 || w.shape[0] == 0 {
        return Err(EngramError::InvalidEngramTable.into());
    }
    Ok(Plan::from_pack(p, layer, w.shape[0] as u64)?)
}

/// The manifest's row indices: up to `n` seeded random rows, plus the first and last, ascending.
pub fn samples(rows: u64, n: u64, seed: u64) -> Result<Vec<u64>, EngramPackError> {
    if rows == 0 {
        return Err(EngramPackError::NoEngramTableRows);
    }
    let want = n.min(rows);
    let mut out: Vec<u64> = Vec::new();
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    };
    let mut drawn = 0u64;
    while drawn < want {
        let x = next() % rows;
        if !out.contains(&x) {
            drawn += 1;
            out.push(x);
        }
    }
    for x in [0u64, rows - 1] {
        if !out.contains(&x) {
            out.push(x);
        }
    }
    out.sort_unstable();
    Ok(out)
}

pub type Progress<'a> = &'a mut dyn FnMut(u32, u64, u64);

/// Writes `span`'s rows of layer's table to its shard through a synced `.part` file, `chunk` rows at a time.
pub fn pack(
    p: &Pack,
    dir: &str,
    layer: u32,
    span: Span,
    chunk: u64,
    progress: Option<Progress<'_>>,
) -> Result<u64, EngramPackError> {
    if chunk == 0 {
        return Err(EngramPackError::InvalidChunk);
    }
    let t = table_of(p, layer)?;
    if span.total != t.rows || span.lo > span.hi || span.hi > t.rows {
        return Err(EngramPackError::InvalidEngramSpan);
    }
    let name = shard_name(layer, span);
    let part_name = format!("{name}.part");
    let part_path = Path::new(dir).join(&part_name);
    let final_path = Path::new(dir).join(&name);
    let mut progress = progress;
    let result = write_shard(p, &t, span, chunk, &part_path, &mut progress);
    match result {
        Ok(()) => {
            fs::rename(&part_path, &final_path).map_err(|e| EngramPackError::Io(e.to_string()))?;
            Ok(span.hi - span.lo)
        }
        Err(e) => {
            let _ = fs::remove_file(&part_path);
            Err(e)
        }
    }
}

fn write_shard(
    p: &Pack,
    t: &Plan,
    span: Span,
    chunk: u64,
    part_path: &Path,
    progress: &mut Option<Progress<'_>>,
) -> Result<(), EngramPackError> {
    let mut file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(part_path)
        .map_err(|e| EngramPackError::Io(e.to_string()))?;
    let head = header(t.layer, span);
    file.seek(SeekFrom::Start(0))
        .map_err(|e| EngramPackError::Io(e.to_string()))?;
    file.write_all(&head)
        .map_err(|e| EngramPackError::Io(e.to_string()))?;
    let n = chunk.min(span.hi - span.lo).max(1) as usize;
    let mut codes = vec![0u8; n * VALUES];
    let mut scales = vec![0u8; n * 8];
    let mut out = vec![0u8; n * ROW_BYTES as usize];
    let mut row = span.lo;
    while row < span.hi {
        let k = n.min((span.hi - row) as usize);
        p.read(
            t.weight,
            ByteSpan {
                offset: row * VALUES as u64,
                len: (k * VALUES) as u64,
                stride: 0,
                count: 1,
            },
            &mut codes[..k * VALUES],
        )?;
        p.read(
            t.scale,
            ByteSpan {
                offset: row * 8,
                len: (k * 8) as u64,
                stride: 0,
                count: 1,
            },
            &mut scales[..k * 8],
        )?;
        for i in 0..k {
            out[i * ROW_BYTES as usize..i * ROW_BYTES as usize + VALUES]
                .copy_from_slice(&codes[i * VALUES..][..VALUES]);
            out[i * ROW_BYTES as usize + VALUES..i * ROW_BYTES as usize + VALUES + 8]
                .copy_from_slice(&scales[i * 8..][..8]);
        }
        let at = HEADER_BYTES + (row - span.lo) * ROW_BYTES;
        file.seek(SeekFrom::Start(at))
            .map_err(|e| EngramPackError::Io(e.to_string()))?;
        file.write_all(&out[..k * ROW_BYTES as usize])
            .map_err(|e| EngramPackError::Io(e.to_string()))?;
        row += k as u64;
        if let Some(f) = progress.as_deref_mut() {
            f(t.layer, row - span.lo, span.hi - span.lo);
        }
    }
    file.sync_all()
        .map_err(|e| EngramPackError::Io(e.to_string()))?;
    Ok(())
}
