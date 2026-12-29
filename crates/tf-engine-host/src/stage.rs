//! A rank's EXL3 bytes read into host images the device buffers copy as is: group parts and ragged routed experts.

use crate::pack::{Pack, PackError, Span};
use crate::plan::{ExpertsForm, ExpertsPlan, Form, GroupPlan};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StageError {
    Pack(PackError),
    UnexpectedTensor,
    UnexpectedShape,
}

impl From<PackError> for StageError {
    fn from(e: PackError) -> Self {
        StageError::Pack(e)
    }
}

fn span(s: crate::exl3_layout::Span) -> Span {
    Span {
        offset: s.offset,
        len: s.len,
        stride: s.stride,
        count: s.count,
    }
}

/// One group's part: trellis int16 [kt, nt, words], suh fp16 [K part], svh fp16 [N part].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GroupImage {
    pub trellis: Vec<u8>,
    pub suh: Vec<u8>,
    pub svh: Vec<u8>,
}

pub fn group(pack: &Pack, g: &GroupPlan) -> Result<GroupImage, StageError> {
    let Form::Exl3(f) = &g.form else {
        return Err(StageError::UnexpectedTensor);
    };
    let p = f.part;
    let mut trellis = vec![0u8; p.trellis.bytes() as usize];
    let info = pack.need(&format!("{}.trellis", g.prefix))?;
    pack.read(info, span(p.trellis), &mut trellis)?;
    let mut suh = vec![0u8; p.suh.bytes() as usize];
    let info = pack.need(&format!("{}.suh", g.prefix))?;
    pack.read(info, span(p.suh), &mut suh)?;
    let mut svh = vec![0u8; p.svh.bytes() as usize];
    let info = pack.need(&format!("{}.svh", g.prefix))?;
    pack.read(info, span(p.svh), &mut svh)?;
    Ok(GroupImage { trellis, suh, svh })
}

/// A routed projection: experts' trellises back to back, suh [E, K part] and svh [E, N part] stacked, K2 per expert.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExpertsImage {
    pub trellis: Vec<u8>,
    pub suh: Vec<u8>,
    pub svh: Vec<u8>,
    /// the kernels' int32 K2 table
    pub k2: Vec<i32>,
    /// byte offset of each expert's trellis in `trellis` (the int64 address table is the device base plus these)
    pub offsets: Vec<u64>,
}

pub fn experts(pack: &Pack, x: &ExpertsPlan) -> Result<ExpertsImage, StageError> {
    let ExpertsForm::Exl3(e) = &x.form else {
        return Err(StageError::UnexpectedTensor);
    };
    let layout = &e.layout;
    let n = layout.count();
    let kpart = 2 * layout.k_tiles as usize * 16;
    let npart = 2 * layout.n_tiles as usize * 16;
    let mut trellis = vec![0u8; layout.trellis_bytes() as usize];
    let mut suh = vec![0u8; n * kpart];
    let mut svh = vec![0u8; n * npart];
    let mut k2 = vec![0i32; n];
    let mut offsets = vec![0u64; n];
    for i in 0..n {
        let p = &e.parts[i];
        let pre = &e.prefixes[i];
        let at = layout.byte_offset(i) as usize;
        offsets[i] = at as u64;
        k2[i] = p.group.k2() as i32;
        let len = p.trellis.bytes() as usize;
        let info = pack.need(&format!("{pre}.trellis"))?;
        pack.read(info, span(p.trellis), &mut trellis[at..at + len])?;
        let info = pack.need(&format!("{pre}.suh"))?;
        pack.read(info, span(p.suh), &mut suh[i * kpart..(i + 1) * kpart])?;
        let info = pack.need(&format!("{pre}.svh"))?;
        pack.read(info, span(p.svh), &mut svh[i * npart..(i + 1) * npart])?;
    }
    Ok(ExpertsImage {
        trellis,
        suh,
        svh,
        k2,
        offsets,
    })
}
