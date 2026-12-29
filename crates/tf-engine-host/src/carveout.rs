//! GB10 display memory carveout planning: whole framebuffer rows and first-fit 256-byte aligned spans.
//! Mirrors the pure parts of `cuda/carveout.zig`.

pub const WIDTH: usize = 4096;
pub const BPP: usize = 32;
pub const ROW_BYTES: usize = WIDTH * BPP / 8;
pub const DEFAULT_BYTES: usize = 1792 << 20;
pub const DEFAULT_CARD: &str = "/dev/dri/card0";
pub const ALIGNMENT: usize = 256;

/// DRM ioctl numbers (`drm_mode.h`) for `DRM_IOCTL_MODE_{CREATE,MAP,DESTROY}_DUMB`.
pub const IOCTL_CREATE_DUMB: u32 = 0xC02064B2;
pub const IOCTL_MAP_DUMB: u32 = 0xC01064B3;
pub const IOCTL_DESTROY_DUMB: u32 = 0xC00464B4;

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CreateDumb {
    pub height: u32,
    pub width: u32,
    pub bpp: u32,
    pub flags: u32,
    pub handle: u32,
    pub pitch: u32,
    pub size: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MapDumb {
    pub handle: u32,
    pub pad: u32,
    pub offset: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DestroyDumb {
    pub handle: u32,
}

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum CarveoutRequestError {
    #[error("InvalidCharacter")]
    InvalidCharacter,
    #[error("Overflow")]
    Overflow,
    #[error("CarveoutTooSmall")]
    CarveoutTooSmall,
}

/// `bytes` in whole framebuffer rows; zero below one row.
pub fn round_bytes(bytes: usize) -> usize {
    bytes / ROW_BYTES * ROW_BYTES
}

/// The size the options ask for: `flag` or `on` = "1" turns it on, `mib` sizes it; None means off.
pub fn requested(
    flag: bool,
    on: Option<&str>,
    mib: Option<&str>,
) -> Result<Option<usize>, CarveoutRequestError> {
    let wanted = flag || on == Some("1");
    if !wanted {
        return Ok(None);
    }
    let Some(m) = mib else {
        return Ok(Some(DEFAULT_BYTES));
    };
    if m.is_empty() {
        return Ok(Some(DEFAULT_BYTES));
    }
    let mib_value = match m.parse::<usize>() {
        Ok(value) => value,
        Err(err) => {
            use std::num::IntErrorKind;
            return Err(match err.kind() {
                IntErrorKind::PosOverflow | IntErrorKind::NegOverflow => {
                    CarveoutRequestError::Overflow
                }
                _ => CarveoutRequestError::InvalidCharacter,
            });
        }
    };
    let bytes = mib_value
        .checked_mul(1 << 20)
        .ok_or(CarveoutRequestError::Overflow)?;
    let rounded = round_bytes(bytes);
    if rounded == 0 {
        return Err(CarveoutRequestError::CarveoutTooSmall);
    }
    Ok(Some(rounded))
}

/// First-fit placement of 256-byte aligned spans in `size` bytes; with nothing given back it is a bump allocator.
#[derive(Clone, Debug)]
pub struct Spans {
    size: usize,
    live: Vec<Range>,
}

pub const SPANS_MAX: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub at: usize,
    pub len: usize,
}

fn align_forward(value: usize, alignment: usize) -> usize {
    (value + alignment - 1) / alignment * alignment
}

impl Spans {
    pub fn new(size: usize) -> Self {
        Self {
            size,
            live: Vec::new(),
        }
    }

    /// The offset of a new span of `len` bytes, or None when no gap (or no slot) holds it.
    pub fn take(&mut self, len: usize) -> Option<usize> {
        if len == 0 || self.live.len() >= SPANS_MAX {
            return None;
        }
        let mut at = 0usize;
        for i in 0..=self.live.len() {
            let end = if i < self.live.len() {
                self.live[i].at
            } else {
                self.size
            };
            if at <= end && end - at >= len {
                self.live.insert(i, Range { at, len });
                return Some(at);
            }
            if i < self.live.len() {
                at = align_forward(self.live[i].at + self.live[i].len, ALIGNMENT);
            }
        }
        None
    }

    /// Gives back the span at `at`; an offset no span starts at is ignored.
    pub fn release(&mut self, at: usize) {
        if let Some(i) = self.live.iter().position(|r| r.at == at) {
            self.live.remove(i);
        }
    }

    /// Bytes no live span holds (alignment gaps count as free).
    pub fn free(&self) -> usize {
        let used: usize = self.live.iter().map(|r| r.len).sum();
        self.size - used
    }

    pub fn live(&self) -> &[Range] {
        &self.live
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drm_structs_have_drm_mode_layouts() {
        assert_eq!(std::mem::size_of::<CreateDumb>(), 32);
        assert_eq!(std::mem::size_of::<MapDumb>(), 16);
        assert_eq!(std::mem::size_of::<DestroyDumb>(), 4);
        assert_eq!(IOCTL_CREATE_DUMB, 0xC02064B2);
        assert_eq!(IOCTL_MAP_DUMB, 0xC01064B3);
        assert_eq!(IOCTL_DESTROY_DUMB, 0xC00464B4);
        assert_eq!(ROW_BYTES, 16384);
    }

    #[test]
    fn spans_are_256_byte_aligned_and_refused_once_full() {
        let mut s = Spans::new(4096);
        assert_eq!(s.take(100), Some(0));
        assert_eq!(s.take(1000), Some(256));
        assert_eq!(s.take(2816), Some(1280));
        assert_eq!(s.free(), 4096 - 3916);
        assert_eq!(s.take(1), None);
        assert_eq!(s.take(0), None);
        let mut big = Spans::new(1 << 20);
        assert_eq!(big.take((1 << 20) + 1), None);
        assert_eq!(big.take(1 << 20), Some(0));
    }

    #[test]
    fn a_given_back_spans_room_is_taken_again_first_fit() {
        let mut s = Spans::new(4096);
        assert_eq!(s.take(512), Some(0));
        let mid = s.take(1024).unwrap();
        assert_eq!(s.take(512), Some(1536));
        s.release(mid);
        s.release(12345);
        assert_eq!(s.take(768), Some(512));
        assert_eq!(s.take(512), Some(2048));
        assert_eq!(s.take(256), Some(1280));
        assert_eq!(s.free(), 1536);
    }

    #[test]
    fn a_span_list_holds_at_most_max_spans() {
        let mut s = Spans::new(1 << 20);
        for _ in 0..SPANS_MAX {
            assert!(s.take(1).is_some());
        }
        assert_eq!(s.take(1), None);
    }

    #[test]
    fn the_carveout_is_opt_in_and_sized_in_whole_rows() {
        assert_eq!(requested(false, None, None), Ok(None));
        assert_eq!(requested(false, Some("0"), Some("64")), Ok(None));
        assert_eq!(requested(true, None, None), Ok(Some(DEFAULT_BYTES)));
        assert_eq!(requested(false, Some("1"), Some("")), Ok(Some(DEFAULT_BYTES)));
        assert_eq!(requested(false, Some("1"), Some("64")), Ok(Some(64 << 20)));
        assert_eq!(
            requested(true, None, Some("lots")),
            Err(CarveoutRequestError::InvalidCharacter)
        );
        assert_eq!(round_bytes(ROW_BYTES - 1), 0);
        assert_eq!(round_bytes(ROW_BYTES + 1), ROW_BYTES);
    }
}
