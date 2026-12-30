//! Where a prompt pass cuts its chunks, for the prompt cache's resumes and marks.

use crate::cache_modes::Span;

/// The chunk start at or before `at` (0 when none).
pub fn floor_start(starts: &[u32], at: u32) -> u32 {
    let mut best: u32 = 0;
    for &p in starts {
        if p <= at && p > best {
            best = p;
        }
    }
    best
}

/// The last chunk end at or before `at` of a pass from `from`: whole chunks from its last start, span edge or `from`.
pub fn chunk_end(step: u32, from: u32, at: u32, len: usize, starts: &[u32], spans: &[Span]) -> u32 {
    if at <= from || at >= len as u32 {
        return at; // the prompt's end ends a chunk; the caller drops marks at or before `from`
    }
    let mut cut = from;
    for &c in starts {
        if c > cut && c <= at {
            cut = c;
        }
    }
    for span in spans {
        for &c in span {
            if c > cut && c <= at {
                cut = c;
            }
        }
    }
    cut + (at - cut) / step * step
}
