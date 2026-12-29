//! Complete checkpoint storage owners. Dense matrices use [N,K]; trellises use [K/16,N/16,words].
//! Mirrors `projection.zig`.

use tf_safetensors::DType;

use crate::exl3_layout::{Exl3LayoutError, Group};
use crate::pack::{Info, Pack, PackError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScaleFormat {
    F16,
    PackedSigns,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Scale {
    pub format: ScaleFormat,
    pub input: Info,
    pub output: Info,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Projection {
    Dense {
        weight: Info,
        scales: Scale,
        k: usize,
        n: usize,
    },
    Exl3 {
        trellis: Info,
        scales: Scale,
        geometry: Group,
        marker: Option<Info>,
    },
    /// The release's dense FP8: E4M3 [N,K] with one E8M0 scale per 32x32 block.
    Fp8Block {
        weight: Info,
        scale: Info,
        k: usize,
        n: usize,
    },
    /// The release's routed experts: I8 [N,K/2] holding two E2M1 codes a byte, one E8M0 scale per 32 of K.
    Mxfp4 {
        weight: Info,
        scale: Info,
        k: usize,
        n: usize,
    },
    /// The release's Engram table: E4M3 [rows,256] with one E8M0 scale per row and 32 columns.
    Fp8Rows {
        weight: Info,
        scale: Info,
        k: usize,
        n: usize,
    },
}

#[derive(thiserror::Error, Clone, Debug, PartialEq, Eq)]
pub enum ProjectionError {
    #[error("{0}")]
    Pack(PackError),
    #[error("{0}")]
    Layout(#[from] Exl3LayoutError),
    #[error("UnsupportedDenseProjection")]
    UnsupportedDenseProjection,
    #[error("UnsupportedPackedScales")]
    UnsupportedPackedScales,
    #[error("UnsupportedProjection")]
    UnsupportedProjection,
    #[error("AmbiguousScales")]
    AmbiguousScales,
    #[error("BadScales")]
    BadScales,
    #[error("MissingTensor")]
    MissingTensor,
    #[error("BadTrellis")]
    BadTrellis,
    #[error("UnsupportedBias")]
    UnsupportedBias,
    #[error("BadMarker")]
    BadMarker,
}

impl From<PackError> for ProjectionError {
    fn from(e: PackError) -> Self {
        match e {
            PackError::MissingTensor => ProjectionError::MissingTensor,
            PackError::BadMarker => ProjectionError::BadMarker,
            other => ProjectionError::Pack(other),
        }
    }
}
impl Projection {
    /// CUDA's current rank image executes only trellises with F16 scales. Refuse after shared admission.
    pub fn cuda_group(&self) -> Result<Group, ProjectionError> {
        match self {
            Projection::Dense { .. } => Err(ProjectionError::UnsupportedDenseProjection),
            Projection::Exl3 {
                scales, geometry, ..
            } => {
                if scales.format == ScaleFormat::F16 {
                    Ok(*geometry)
                } else {
                    Err(ProjectionError::UnsupportedPackedScales)
                }
            }
            Projection::Fp8Block { .. }
            | Projection::Mxfp4 { .. }
            | Projection::Fp8Rows { .. } => Err(ProjectionError::UnsupportedProjection),
        }
    }
}

fn scales(
    p: &Pack,
    prefix: &str,
    k: usize,
    n: usize,
    allow_signs: bool,
) -> Result<Scale, ProjectionError> {
    let sh = p.get(&format!("{prefix}.suh"));
    let vh = p.get(&format!("{prefix}.svh"));
    let su = p.get(&format!("{prefix}.su"));
    let sv = p.get(&format!("{prefix}.sv"));
    if (sh.is_some() && su.is_some()) || (vh.is_some() && sv.is_some()) {
        return Err(ProjectionError::AmbiguousScales);
    }
    if let (Some(sh), Some(vh)) = (sh, vh) {
        if !sh.is(DType::F16, &[k]) || !vh.is(DType::F16, &[n]) {
            return Err(ProjectionError::BadScales);
        }
        return Ok(Scale {
            format: ScaleFormat::F16,
            input: sh,
            output: vh,
        });
    }
    if allow_signs {
        if let (Some(su), Some(sv)) = (su, sv) {
            if k % 16 != 0
                || n % 16 != 0
                || !su.is(DType::I16, &[k / 16])
                || !sv.is(DType::I16, &[n / 16])
            {
                return Err(ProjectionError::BadScales);
            }
            return Ok(Scale {
                format: ScaleFormat::PackedSigns,
                input: su,
                output: sv,
            });
        }
    }
    Err(ProjectionError::MissingTensor)
}

/// The release's E8M0 scales of `prefix` when they have exactly the wanted shape; null when they do not.
fn release_scale(
    p: &Pack,
    prefix: &str,
    want: &[usize],
) -> Result<Option<Info>, ProjectionError> {
    let Some(s) = p.scale(prefix) else {
        return Err(ProjectionError::MissingTensor);
    };
    if !s.is(DType::F8E8M0, want) {
        return Ok(None);
    }
    Ok(Some(s))
}

/// The release's stored weights: E4M3 with a 32x32 block scale, or I8 holding two E2M1 codes a byte.
fn release(p: &Pack, prefix: &str, w: Info) -> Result<Projection, ProjectionError> {
    if w.rank != 2 || w.shape[0] == 0 || w.shape[1] == 0 {
        return Err(ProjectionError::UnsupportedProjection);
    }
    let n = w.shape[0];
    let k = w.shape[1];
    match w.dtype {
        DType::F8E4M3 => {
            let blocked = [(n + 31) / 32, (k + 31) / 32];
            let rows = [n, (k + 31) / 32];
            if let Some(s) = release_scale(p, prefix, &blocked)? {
                return Ok(Projection::Fp8Block {
                    weight: w,
                    scale: s,
                    k,
                    n,
                });
            }
            if let Some(s) = release_scale(p, prefix, &rows)? {
                return Ok(Projection::Fp8Rows {
                    weight: w,
                    scale: s,
                    k,
                    n,
                });
            }
            Err(ProjectionError::BadScales)
        }
        DType::I8 => {
            // two E2M1 codes a byte: the stored width is half the logical K and the scales run one per 32 of it
            if k % 2 != 0 {
                return Err(ProjectionError::BadScales);
            }
            let s = release_scale(p, prefix, &[n, k / 16])?.ok_or(ProjectionError::BadScales)?;
            Ok(Projection::Mxfp4 {
                weight: w,
                scale: s,
                k: k * 2,
                n,
            })
        }
        _ => Err(ProjectionError::UnsupportedProjection),
    }
}

/// A release projection as stored: FP8 blocks, MXFP4 experts, or a raw BF16 matrix (no rotation scales).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Release {
    Fp8Block {
        weight: Info,
        scale: Info,
        k: usize,
        n: usize,
    },
    Mxfp4 {
        weight: Info,
        scale: Info,
        k: usize,
        n: usize,
    },
    Bf16 {
        weight: Info,
        k: usize,
        n: usize,
    },
}

/// The release's `{prefix}.weight` by its stored class; the EXL3 readers (`read`, `cudaGroup`) are unaffected.
pub fn release_of(p: &Pack, prefix: &str) -> Result<Release, ProjectionError> {
    let w = p.need(&format!("{prefix}.weight"))?;
    if w.dtype == DType::Bf16 {
        if w.rank != 2 || w.shape[0] == 0 || w.shape[1] == 0 {
            return Err(ProjectionError::UnsupportedProjection);
        }
        return Ok(Release::Bf16 {
            weight: w,
            k: w.shape[1],
            n: w.shape[0],
        });
    }
    if w.dtype != DType::F8E4M3 && w.dtype != DType::I8 {
        return Err(ProjectionError::UnsupportedProjection);
    }
    match release(p, prefix, w)? {
        Projection::Fp8Block {
            weight,
            scale,
            k,
            n,
        } => Ok(Release::Fp8Block {
            weight,
            scale,
            k,
            n,
        }),
        Projection::Mxfp4 {
            weight,
            scale,
            k,
            n,
        } => Ok(Release::Mxfp4 {
            weight,
            scale,
            k,
            n,
        }),
        _ => Err(ProjectionError::UnsupportedProjection),
    }
}

/// Kept dense weights take precedence, matching the Metal matrixAny contract. They still require rotation scales.
pub fn read(p: &Pack, prefix: &str) -> Result<Projection, ProjectionError> {
    if let Some(w) = p.get(&format!("{prefix}.weight")) {
        if w.dtype == DType::F8E4M3 || w.dtype == DType::I8 {
            return release(p, prefix, w);
        }
        if w.dtype != DType::Bf16 || w.rank != 2 || w.shape[0] == 0 || w.shape[1] == 0 {
            return Err(ProjectionError::UnsupportedProjection);
        }
        return Ok(Projection::Dense {
            weight: w,
            k: w.shape[1],
            n: w.shape[0],
            scales: scales(p, prefix, w.shape[1], w.shape[0], false)?,
        });
    }
    read_trellis(p, prefix)
}

/// The trellis groups take precedence: a pack that keeps a dense sibling of `prefix` is still read as `.exl3`.
pub fn trellis_group(p: &Pack, prefix: &str) -> Result<Projection, ProjectionError> {
    if p.has(&format!("{prefix}.trellis")) {
        return read_trellis(p, prefix);
    }
    read(p, prefix)
}

/// CUDA selects its executable trellis even when the pack also keeps a dense sibling.
pub fn cuda_group(p: &Pack, prefix: &str) -> Result<Group, ProjectionError> {
    trellis_group(p, prefix)?.cuda_group()
}

fn read_trellis(p: &Pack, prefix: &str) -> Result<Projection, ProjectionError> {
    let trellis = p.need(&format!("{prefix}.trellis"))?;
    if trellis.dtype != DType::I16 {
        return Err(ProjectionError::BadTrellis);
    }
    let g = Group::from_shape(trellis.dims())?;
    let scale = scales(p, prefix, g.k() as usize, g.n() as usize, true)?;
    // The Metal and CUDA trellis kernels take no bias; refuse a group that carries one rather than drop it.
    if p.has(&format!("{prefix}.bias")) {
        return Err(ProjectionError::UnsupportedBias);
    }
    let marker_name = p.marker(prefix)?;
    let marker = marker_name.as_deref().and_then(|name| p.get(name));
    if g.k2() % 2 != 0
        && !matches!(marker_name.as_deref(), Some(name) if name.ends_with(".mul1"))
    {
        return Err(ProjectionError::BadMarker);
    }
    Ok(Projection::Exl3 {
        trellis,
        geometry: g,
        scales: scale,
        marker,
    })
}
