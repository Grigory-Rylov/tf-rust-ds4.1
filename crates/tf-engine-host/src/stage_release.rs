//! The rank's release weights as stored bytes: row and column cuts of FP8, BF16 and MXFP4 matrices, never decoded.

use crate::names;
use crate::pack::{Info, Pack, Span};
use crate::partition::Share;
use crate::plan::{ExpertsForm, ExpertsPlan, Form};
pub use crate::stage::StageError;

/// Rows `rows` and bytes `cols` of a row-major tensor whose rows hold `row_bytes` bytes, into `out` (rows x cols.len).
pub fn cut(
    pack: &Pack,
    info: Info,
    row_bytes: u64,
    rows: Share,
    cols: Share,
    out: &mut [u8],
) -> Result<(), StageError> {
    let cols_end = cols.lo as u64 + cols.len as u64;
    if cols_end > row_bytes || out.len() as u64 != rows.len as u64 * cols.len as u64 {
        return Err(StageError::UnexpectedShape);
    }
    if cols.lo == 0 && cols.len as u64 == row_bytes {
        return pack
            .read(
                info,
                Span {
                    offset: rows.lo as u64 * row_bytes,
                    len: out.len() as u64,
                    stride: 0,
                    count: 1,
                },
                out,
            )
            .map_err(StageError::Pack);
    }
    // whole rows a block at a time, then their columns: one read for many short runs
    let per = ((16u64 << 20) / row_bytes.max(1)).max(1);
    let first = per.min(rows.len as u64) as usize;
    let mut tmp = vec![0u8; first * row_bytes as usize];
    let mut r: u64 = 0;
    while r < rows.len as u64 {
        let k = per.min(rows.len as u64 - r);
        let len = k * row_bytes;
        pack.read(
            info,
            Span {
                offset: (rows.lo as u64 + r) * row_bytes,
                len,
                stride: 0,
                count: 1,
            },
            &mut tmp[..len as usize],
        )?;
        for i in 0..k as usize {
            let src = &tmp[i * row_bytes as usize + cols.lo as usize..][..cols.len as usize];
            out[(r as usize + i) * cols.len as usize..][..cols.len as usize].copy_from_slice(src);
        }
        r += k;
    }
    Ok(())
}

fn div(s: Share, d: u32) -> Share {
    Share {
        lo: s.lo / d,
        len: s.len / d,
    }
}

/// A release group's images: `w` its codes or BF16 values [rows][cols], `s` its FP8 block scales (empty for BF16).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct GroupImage {
    pub w: Vec<u8>,
    pub s: Vec<u8>,
}

pub fn group(pack: &Pack, form: &Form) -> Result<GroupImage, StageError> {
    match form {
        Form::Fp8Block(f) => {
            let mut w = vec![0u8; f.rows.len as usize * f.cols.len as usize];
            cut(pack, f.weight, f.k as u64, f.rows, f.cols, &mut w)?;
            let mut s = vec![0u8; (f.rows.len as usize / 32) * (f.cols.len as usize / 32)];
            cut(
                pack,
                f.scale,
                (f.k as u64 + 31) / 32,
                div(f.rows, 32),
                div(f.cols, 32),
                &mut s,
            )?;
            Ok(GroupImage { w, s })
        }
        Form::Bf16(f) => {
            let mut w = vec![0u8; 2 * f.rows.len as usize * f.cols.len as usize];
            cut(
                pack,
                f.weight,
                2 * f.k as u64,
                f.rows,
                Share {
                    lo: 2 * f.cols.lo,
                    len: 2 * f.cols.len,
                },
                &mut w,
            )?;
            Ok(GroupImage { w, s: Vec::new() })
        }
        Form::Exl3(_) => Err(StageError::UnexpectedTensor),
    }
}

/// A routed projection's images: `w` [E][rows][cols/2] E2M1 pairs, `s` [E][rows][cols/32] E8M0, expert by expert.
pub fn experts(pack: &Pack, block: &str, x: &ExpertsPlan) -> Result<GroupImage, StageError> {
    let ExpertsForm::Mxfp4(f) = &x.form else {
        return Err(StageError::UnexpectedTensor);
    };
    let wb = f.rows.len as usize * f.cols.len as usize / 2;
    let sb = f.rows.len as usize * f.cols.len as usize / 32;
    let mut w = vec![0u8; f.ids.len as usize * wb];
    let mut s = vec![0u8; f.ids.len as usize * sb];
    for slot in 0..f.ids.len as usize {
        let e = f.ids.lo + slot as u32;
        let prefix = names::expert_name(block, e, x.proj);
        let wi = pack.need(&format!("{prefix}.weight"))?;
        cut(
            pack,
            wi,
            (f.k / 2) as u64,
            f.rows,
            div(f.cols, 2),
            &mut w[slot * wb..(slot + 1) * wb],
        )?;
        let si = pack.need(&format!("{prefix}.scale"))?;
        cut(
            pack,
            si,
            (f.k / 32) as u64,
            f.rows,
            div(f.cols, 32),
            &mut s[slot * sb..(slot + 1) * sb],
        )?;
    }
    Ok(GroupImage { w, s })
}
