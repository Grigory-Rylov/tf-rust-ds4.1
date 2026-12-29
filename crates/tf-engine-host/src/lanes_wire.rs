//! Rank 0's primitive frames for the follower rank: kind, step and per-kind fields in little-endian order.
//! Mirrors the Wire/Reader usage in `families/dsv41/lanes.zig`.

use crate::lanes_plan::{Kind, LanesError, Reader, Wire};

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum WireError {
    #[error("ShortFrame")]
    ShortFrame,
    #[error("BadFrame")]
    BadFrame,
    #[error("BadSlot")]
    BadSlot,
}

impl From<LanesError> for WireError {
    fn from(e: LanesError) -> Self {
        match e {
            LanesError::ShortFrame => WireError::ShortFrame,
            _ => WireError::BadFrame,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WindowWire {
    pub slot: u32,
    pub base: u64,
    pub end: u64,
    pub start: u64,
    pub absorb: bool,
    pub ids: Vec<i32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Body {
    FillBegin {
        slot: u32,
        base: u64,
        ids: Vec<i32>,
    },
    FillSwitch {
        slot: u32,
        base: u64,
    },
    FillChunk {
        start: u64,
        n: u32,
        replay: u64,
    },
    Verify {
        windows: Vec<WindowWire>,
    },
    Pass {
        steps: u32,
        tokens: Vec<i64>,
        q0: Vec<i64>,
        slots: Vec<i64>,
    },
    SnapSave {
        id: u64,
        slot: u32,
    },
    SnapRestore {
        id: u64,
        slot: u32,
        from: u64,
        to: u64,
        at: u64,
    },
    SnapDrop {
        id: u64,
    },
    FillImages {
        spans: Vec<(u64, u64)>,
        off: u64,
        piece: Vec<u8>,
    },
    Done,
}

impl Body {
    pub fn kind(&self) -> Kind {
        match self {
            Body::FillBegin { .. } => Kind::FillBegin,
            Body::FillSwitch { .. } => Kind::FillSwitch,
            Body::FillChunk { .. } => Kind::FillChunk,
            Body::Verify { .. } => Kind::Verify,
            Body::Pass { .. } => Kind::Pass,
            Body::SnapSave { .. } => Kind::SnapSave,
            Body::SnapRestore { .. } => Kind::SnapRestore,
            Body::SnapDrop { .. } => Kind::SnapDrop,
            Body::FillImages { .. } => Kind::FillImages,
            Body::Done => Kind::Done,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub step: u64,
    pub body: Body,
}

impl Frame {
    pub fn encode(&self) -> Result<Vec<u8>, WireError> {
        let mut w = Wire::new();
        w.begin(self.body.kind(), self.step);
        match &self.body {
            Body::FillBegin { slot, base, ids } => {
                w.int_u32(*slot);
                w.int_u64(*base);
                w.ids(ids);
            }
            Body::FillSwitch { slot, base } => {
                w.int_u32(*slot);
                w.int_u64(*base);
            }
            Body::FillChunk { start, n, replay } => {
                w.int_u64(*start);
                w.int_u32(*n);
                w.int_u64(*replay);
            }
            Body::Verify { windows } => {
                if windows.is_empty() {
                    return Err(WireError::BadFrame);
                }
                w.int_u32(windows.len() as u32);
                for win in windows {
                    w.int_u32(win.slot);
                    w.int_u64(win.base);
                    w.int_u64(win.end);
                    w.int_u64(win.start);
                    w.int_u8(u8::from(win.absorb));
                    w.ids(&win.ids);
                }
            }
            Body::Pass {
                steps,
                tokens,
                q0,
                slots,
            } => {
                if tokens.len() != q0.len() || tokens.len() != slots.len() || tokens.is_empty() {
                    return Err(WireError::BadFrame);
                }
                w.int_u32(tokens.len() as u32);
                w.int_u32(*steps);
                for i in 0..tokens.len() {
                    w.int_i64(tokens[i]);
                    w.int_i64(q0[i]);
                    w.int_i64(slots[i]);
                }
            }
            Body::SnapSave { id, slot } => {
                w.int_u64(*id);
                w.int_u32(*slot);
            }
            Body::SnapRestore {
                id,
                slot,
                from,
                to,
                at,
            } => {
                w.int_u64(*id);
                w.int_u32(*slot);
                w.int_u64(*from);
                w.int_u64(*to);
                w.int_u64(*at);
            }
            Body::SnapDrop { id } => w.int_u64(*id),
            Body::FillImages { spans, off, piece } => {
                if piece.is_empty() {
                    return Err(WireError::BadFrame);
                }
                w.int_u32(spans.len() as u32);
                for &(at, len) in spans {
                    w.int_u64(at);
                    w.int_u64(len);
                }
                w.int_u64(*off);
                w.buf.extend_from_slice(piece);
            }
            Body::Done => {}
        }
        Ok(w.buf)
    }

    /// Decodes a frame, checking slots and counts against `max_streams` as the follower does.
    pub fn decode(bytes: &[u8], max_streams: usize) -> Result<Self, WireError> {
        let mut r = Reader::new(bytes);
        let kind = r.int_u8()?;
        let step = r.int_u64()?;
        let body = match kind {
            1 => {
                let slot = r.int_u32()?;
                let base = r.int_u64()?;
                if slot as usize >= max_streams {
                    return Err(WireError::BadSlot);
                }
                Body::FillBegin {
                    slot,
                    base,
                    ids: r.ids()?,
                }
            }
            2 => {
                let start = r.int_u64()?;
                let n = r.int_u32()?;
                let replay = r.int_u64()?;
                Body::FillChunk { start, n, replay }
            }
            3 => {
                let nw = r.int_u32()? as usize;
                if nw == 0 || nw > max_streams {
                    return Err(WireError::BadFrame);
                }
                let mut windows = Vec::with_capacity(nw);
                for _ in 0..nw {
                    let slot = r.int_u32()?;
                    if slot as usize >= max_streams {
                        return Err(WireError::BadSlot);
                    }
                    let base = r.int_u64()?;
                    let end = r.int_u64()?;
                    let start = r.int_u64()?;
                    let absorb = r.int_u8()? != 0;
                    let ids = r.ids()?;
                    windows.push(WindowWire {
                        slot,
                        base,
                        end,
                        start,
                        absorb,
                        ids,
                    });
                }
                Body::Verify { windows }
            }
            4 => {
                let n = r.int_u32()? as usize;
                let steps = r.int_u32()?;
                if n == 0 || n > max_streams {
                    return Err(WireError::BadFrame);
                }
                let mut tokens = Vec::with_capacity(n);
                let mut q0 = Vec::with_capacity(n);
                let mut slots = Vec::with_capacity(n);
                for _ in 0..n {
                    tokens.push(r.int_i64()?);
                    q0.push(r.int_i64()?);
                    let slot = r.int_i64()?;
                    if slot < 0 || slot as usize >= max_streams {
                        return Err(WireError::BadSlot);
                    }
                    slots.push(slot);
                }
                Body::Pass {
                    steps,
                    tokens,
                    q0,
                    slots,
                }
            }
            5 => {
                let id = r.int_u64()?;
                let slot = r.int_u32()?;
                if slot as usize >= max_streams {
                    return Err(WireError::BadSlot);
                }
                Body::SnapSave { id, slot }
            }
            6 => {
                let id = r.int_u64()?;
                let slot = r.int_u32()?;
                if slot as usize >= max_streams {
                    return Err(WireError::BadSlot);
                }
                let from = r.int_u64()?;
                let to = r.int_u64()?;
                let at = r.int_u64()?;
                Body::SnapRestore {
                    id,
                    slot,
                    from,
                    to,
                    at,
                }
            }
            7 => Body::SnapDrop { id: r.int_u64()? },
            8 => {
                let count = r.int_u32()? as usize;
                let mut spans = Vec::with_capacity(count.min((bytes.len() - r.at) / 16));
                for _ in 0..count {
                    let at = r.int_u64()?;
                    let len = r.int_u64()?;
                    spans.push((at, len));
                }
                let off = r.int_u64()?;
                let piece = r.rest().to_vec();
                if piece.is_empty() {
                    return Err(WireError::BadFrame);
                }
                Body::FillImages { spans, off, piece }
            }
            9 => Body::Done,
            10 => {
                let slot = r.int_u32()?;
                let base = r.int_u64()?;
                if slot as usize >= max_streams {
                    return Err(WireError::BadSlot);
                }
                Body::FillSwitch { slot, base }
            }
            _ => return Err(WireError::BadFrame),
        };
        if !matches!(body, Body::FillImages { .. }) && !r.rest().is_empty() {
            return Err(WireError::BadFrame);
        }
        Ok(Frame { step, body })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roundtrip(frame: Frame) {
        let bytes = frame.encode().unwrap();
        assert_eq!(Frame::decode(&bytes, 32).unwrap(), frame);
    }

    #[test]
    fn all_frames_round_trip() {
        roundtrip(Frame {
            step: 1,
            body: Body::FillBegin {
                slot: 3,
                base: 1 << 20,
                ids: vec![1, -2, 129279],
            },
        });
        roundtrip(Frame {
            step: 2,
            body: Body::FillChunk {
                start: 4096,
                n: 2048,
                replay: 8192,
            },
        });
        roundtrip(Frame {
            step: 3,
            body: Body::Verify {
                windows: vec![WindowWire {
                    slot: 1,
                    base: 100,
                    end: 200,
                    start: 150,
                    absorb: true,
                    ids: vec![7, 8, 9],
                }],
            },
        });
        roundtrip(Frame {
            step: 4,
            body: Body::Pass {
                steps: 5,
                tokens: vec![1, 2],
                q0: vec![10, 20],
                slots: vec![0, 1],
            },
        });
        roundtrip(Frame {
            step: 5,
            body: Body::SnapSave { id: 0x55, slot: 2 },
        });
        roundtrip(Frame {
            step: 6,
            body: Body::SnapRestore {
                id: 0x55,
                slot: 2,
                from: 0,
                to: 64,
                at: 32,
            },
        });
        roundtrip(Frame {
            step: 7,
            body: Body::SnapDrop { id: 0x55 },
        });
        roundtrip(Frame {
            step: 8,
            body: Body::FillImages {
                spans: vec![(10, 4), (20, 2)],
                off: 0,
                piece: vec![0xde, 0xad, 0xbe, 0xef],
            },
        });
        roundtrip(Frame {
            step: 9,
            body: Body::Done,
        });
        roundtrip(Frame {
            step: 10,
            body: Body::FillSwitch { slot: 4, base: 0 },
        });
    }

    #[test]
    fn encoded_bytes_match_the_little_endian_layout() {
        let done = Frame {
            step: 7,
            body: Body::Done,
        }
        .encode()
        .unwrap();
        assert_eq!(done, vec![9, 7, 0, 0, 0, 0, 0, 0, 0]);

        let chunk = Frame {
            step: 1,
            body: Body::FillChunk {
                start: 0x0102,
                n: 3,
                replay: 4,
            },
        }
        .encode()
        .unwrap();
        let mut want = vec![2u8];
        want.extend_from_slice(&1u64.to_le_bytes());
        want.extend_from_slice(&0x0102u64.to_le_bytes());
        want.extend_from_slice(&3u32.to_le_bytes());
        want.extend_from_slice(&4u64.to_le_bytes());
        assert_eq!(chunk, want);

        let pass = Frame {
            step: 2,
            body: Body::Pass {
                steps: 3,
                tokens: vec![5],
                q0: vec![6],
                slots: vec![1],
            },
        }
        .encode()
        .unwrap();
        let mut want = vec![4u8];
        want.extend_from_slice(&2u64.to_le_bytes());
        want.extend_from_slice(&1u32.to_le_bytes());
        want.extend_from_slice(&3u32.to_le_bytes());
        want.extend_from_slice(&5i64.to_le_bytes());
        want.extend_from_slice(&6i64.to_le_bytes());
        want.extend_from_slice(&1i64.to_le_bytes());
        assert_eq!(pass, want);
    }

    #[test]
    fn malformed_frames_are_refused() {
        assert_eq!(
            Frame::decode(&[1, 0, 0, 0, 0, 0, 0, 0, 0], 32).unwrap_err(),
            WireError::ShortFrame
        );
        let mut w = Wire::new();
        w.begin(Kind::FillBegin, 0);
        w.int_u32(32);
        w.int_u64(0);
        w.ids(&[]);
        assert_eq!(
            Frame::decode(&w.buf, 32).unwrap_err(),
            WireError::BadSlot
        );
        let mut w = Wire::new();
        w.begin(Kind::Verify, 0);
        w.int_u32(0);
        assert_eq!(
            Frame::decode(&w.buf, 32).unwrap_err(),
            WireError::BadFrame
        );
        let mut unknown = vec![99u8];
        unknown.extend_from_slice(&0u64.to_le_bytes());
        assert_eq!(
            Frame::decode(&unknown, 32).unwrap_err(),
            WireError::BadFrame
        );
        let mut pass = Wire::new();
        pass.begin(Kind::Pass, 0);
        pass.int_u32(1);
        pass.int_u32(1);
        pass.int_i64(0);
        pass.int_i64(0);
        pass.int_i64(-1);
        assert_eq!(Frame::decode(&pass.buf, 32).unwrap_err(), WireError::BadSlot);
        let mut pass = Wire::new();
        pass.begin(Kind::Pass, 0);
        pass.int_u32(1);
        pass.int_u32(1);
        pass.int_i64(0);
        pass.int_i64(0);
        pass.int_i64(32);
        assert_eq!(Frame::decode(&pass.buf, 32).unwrap_err(), WireError::BadSlot);
        let mut trailing = Frame { step: 0, body: Body::Done }.encode().unwrap();
        trailing.push(0);
        assert_eq!(Frame::decode(&trailing, 32).unwrap_err(), WireError::BadFrame);
    }
}
