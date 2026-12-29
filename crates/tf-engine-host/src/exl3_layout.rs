//! EXL3 groups as the pack stores them: trellis geometry, codebooks, a rank's TP slice as byte spans, expert layouts.
//! Mirrors `core/exl3_layout.zig`.

/// The codebook a group's trellis decodes with: the `.mul1` / `.mcg` marker's value, else the 3-instruction default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Codebook {
    Inst3,
    Mcg,
    Mul1,
}

pub const MARKER_MUL1: u32 = 0x83DC_D12D;
pub const MARKER_MCG: u32 = 0xCBAC_1FED;

pub fn from_marker(v: u32) -> Result<Codebook, Exl3LayoutError> {
    match v {
        MARKER_MUL1 => Ok(Codebook::Mul1),
        MARKER_MCG => Ok(Codebook::Mcg),
        _ => Err(Exl3LayoutError::UnknownCodebookMarker),
    }
}

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum Exl3LayoutError {
    #[error("BadTrellis")]
    BadTrellis,
    #[error("UnknownCodebookMarker")]
    UnknownCodebookMarker,
    #[error("SplitNotOnBlocks")]
    SplitNotOnBlocks,
    #[error("NoExperts")]
    NoExperts,
    #[error("ExpertShapesDiffer")]
    ExpertShapesDiffer,
}

/// How a rank holds a group under TP (every boundary a multiple of 128, so Hadamard blocks stay whole).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Split {
    /// all of it, on every rank
    Whole,
    /// this rank's output columns: N tiles and `svh`
    Col,
    /// this rank's input rows: K tiles and `suh` (a partial sum the ranks exchange)
    Row,
}

/// One EXL3 matrix y = x @ W, W [K, N]: trellis int16 [K/16, N/16, words], suh fp16 [K], svh fp16 [N].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Group {
    pub k_tiles: u32,
    pub n_tiles: u32,
    /// int16 words a 16x16 tile: 16 x bits (the trellis's last dimension)
    pub words: u32,
}

impl Group {
    /// From the trellis entry's shape; a tile must hold whole K2 bytes and 1 to 8 bits a value.
    pub fn from_shape(shape: &[usize]) -> Result<Group, Exl3LayoutError> {
        if shape.len() != 3 {
            return Err(Exl3LayoutError::BadTrellis);
        }
        if shape[0] > (u32::MAX / 16) as usize || shape[1] > (u32::MAX / 16) as usize {
            return Err(Exl3LayoutError::BadTrellis);
        }
        let w = shape[2];
        if w < 16 || w % 8 != 0 || w > 128 || shape[0] == 0 || shape[1] == 0 {
            return Err(Exl3LayoutError::BadTrellis);
        }
        Ok(Group {
            k_tiles: shape[0] as u32,
            n_tiles: shape[1] as u32,
            words: w as u32,
        })
    }

    pub fn k(&self) -> u32 {
        16 * self.k_tiles
    }

    pub fn n(&self) -> u32 {
        16 * self.n_tiles
    }

    /// Half-bits a value (the kernels' K2): 4 for 2 bits, 16 for 8 bits.
    pub fn k2(&self) -> u32 {
        self.words / 8
    }

    /// Bits a value, in halves exact (k2 / 2).
    pub fn bits(&self) -> f32 {
        self.words as f32 / 16.0
    }

    pub fn tile_bytes(&self) -> u64 {
        self.words as u64 * 2
    }

    pub fn trellis_bytes(&self) -> u64 {
        self.k_tiles as u64 * self.n_tiles as u64 * self.tile_bytes()
    }

    /// The rank's part of the group; a split that does not fall on 128-value blocks is refused.
    pub fn part(
        &self,
        split: Split,
        rank: u32,
        world: u32,
    ) -> Result<Part, Exl3LayoutError> {
        if world == 0 || rank >= world || world > u32::MAX / 128 {
            return Err(Exl3LayoutError::SplitNotOnBlocks);
        }
        let mut p = Part {
            group: *self,
            trellis: Span {
                offset: 0,
                len: self.trellis_bytes(),
                stride: 0,
                count: 1,
            },
            suh: Span {
                offset: 0,
                len: 2 * self.k() as u64,
                stride: 0,
                count: 1,
            },
            svh: Span {
                offset: 0,
                len: 2 * self.n() as u64,
                stride: 0,
                count: 1,
            },
        };
        match split {
            Split::Whole => {}
            Split::Row => {
                if self.k() % (world * 128) != 0 {
                    return Err(Exl3LayoutError::SplitNotOnBlocks);
                }
                let per = self.k_tiles / world;
                p.group.k_tiles = per;
                let row = self.n_tiles as u64 * self.tile_bytes();
                p.trellis = Span {
                    offset: rank as u64 * per as u64 * row,
                    len: per as u64 * row,
                    stride: 0,
                    count: 1,
                };
                p.suh = Span {
                    offset: 2 * 16 * (rank as u64 * per as u64),
                    len: 2 * 16 * per as u64,
                    stride: 0,
                    count: 1,
                };
            }
            Split::Col => {
                if self.n() % (world * 128) != 0 {
                    return Err(Exl3LayoutError::SplitNotOnBlocks);
                }
                let per = self.n_tiles / world;
                p.group.n_tiles = per;
                // one K-tile row at a time: this rank's N tiles are a run inside each row
                p.trellis = Span {
                    offset: rank as u64 * per as u64 * self.tile_bytes(),
                    len: per as u64 * self.tile_bytes(),
                    stride: self.n_tiles as u64 * self.tile_bytes(),
                    count: self.k_tiles as u64,
                };
                p.svh = Span {
                    offset: 2 * 16 * (rank as u64 * per as u64),
                    len: 2 * 16 * per as u64,
                    stride: 0,
                    count: 1,
                };
            }
        }
        Ok(p)
    }
}

/// Bytes of a stored tensor to read: `count` runs of `len` bytes, `stride` apart, from `offset` into the tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub offset: u64,
    pub len: u64,
    pub stride: u64,
    pub count: u64,
}

impl Default for Span {
    fn default() -> Self {
        Self {
            offset: 0,
            len: 0,
            stride: 0,
            count: 1,
        }
    }
}

impl Span {
    pub fn bytes(&self) -> u64 {
        self.len * self.count
    }

    /// The `i`th run's start.
    pub fn at(&self, i: u64) -> u64 {
        self.offset + i * self.stride
    }
}

/// A rank's slice of a group: its geometry and where its trellis, suh and svh bytes sit in the stored tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Part {
    pub group: Group,
    pub trellis: Span,
    pub suh: Span,
    pub svh: Span,
}

impl Part {
    pub fn bytes(&self) -> u64 {
        self.trellis.bytes() + self.suh.bytes() + self.svh.bytes()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayoutKind {
    Stack,
    Ragged,
}

/// Routed experts of one projection on a rank: one width (X3Stack) or a width per expert (X3Ragged, E2).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Layout {
    pub kind: LayoutKind,
    pub k_tiles: u32,
    pub n_tiles: u32,
    /// each expert's int16 words a tile
    pub words: Vec<u16>,
    /// each expert's first int16 element in the projection's trellis buffer (back to back, as `ragged()` packs them)
    pub offsets: Vec<u64>,
    /// int16 elements of every expert's trellis
    pub elements: u64,
}

impl Layout {
    /// The layout of the rank's expert parts; parts must share K and N (the kernels' tables index one shape).
    pub fn of(parts: &[Part]) -> Result<Layout, Exl3LayoutError> {
        if parts.is_empty() {
            return Err(Exl3LayoutError::NoExperts);
        }
        let kt = parts[0].group.k_tiles;
        let nt = parts[0].group.n_tiles;
        let mut words = Vec::with_capacity(parts.len());
        let mut offsets = Vec::with_capacity(parts.len());
        let mut at: u64 = 0;
        let mut same = true;
        for p in parts {
            if p.group.k_tiles != kt || p.group.n_tiles != nt {
                return Err(Exl3LayoutError::ExpertShapesDiffer);
            }
            words.push(p.group.words as u16);
            offsets.push(at);
            let elements_added = (kt as u64)
                .checked_mul(nt as u64)
                .and_then(|v| v.checked_mul(p.group.words as u64))
                .ok_or(Exl3LayoutError::BadTrellis)?;
            at = at
                .checked_add(elements_added)
                .ok_or(Exl3LayoutError::BadTrellis)?;
            if at > u64::MAX / 2 {
                return Err(Exl3LayoutError::BadTrellis);
            }
            same = same && p.group.words == parts[0].group.words;
        }
        Ok(Layout {
            kind: if same {
                LayoutKind::Stack
            } else {
                LayoutKind::Ragged
            },
            k_tiles: kt,
            n_tiles: nt,
            words,
            offsets,
            elements: at,
        })
    }

    pub fn count(&self) -> usize {
        self.words.len()
    }

    pub fn trellis_bytes(&self) -> u64 {
        2 * self.elements
    }

    /// Byte offset of expert `e`'s trellis in the projection buffer: 16-byte aligned (a tile is 16 K2 bytes).
    pub fn byte_offset(&self, e: usize) -> u64 {
        2 * self.offsets[e]
    }

    /// Experts at each K2 (index = K2, 1..16): the widths x3gm launches once each.
    pub fn histogram(&self) -> [u32; 17] {
        let mut h = [0u32; 17];
        for &w in &self.words {
            h[(w / 8) as usize] += 1;
        }
        h
    }

    /// Distinct widths: x3gm's launches for this projection.
    pub fn widths(&self) -> u32 {
        self.histogram().iter().filter(|&&c| c > 0).count() as u32
    }
}
