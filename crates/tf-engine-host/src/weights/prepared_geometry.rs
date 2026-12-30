//! Geometry checks for prepared manifests: files, tensors and their non-overlapping byte ranges.
//! Mirrors `prepared_geometry.zig`.

use tf_config::{Config, Format};
use tf_safetensors::DType;

use crate::exl3_layout::Group;
use crate::names::{self, ExpertProj, NativeSpec, Store};
use crate::pack::Info;

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum GeometryError {
    #[error("BadPreparedManifest")]
    BadPreparedManifest,
}

type Result<T> = std::result::Result<T, GeometryError>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct File {
    pub name: String,
    pub size: u64,
    pub data_start: u64,
}

pub fn file(f: &File) -> Result<()> {
    if f.name.is_empty()
        || f.name.len() > 255
        || f.name.contains(['/', '\\', '\0'])
        || f.name == "."
        || f.name == ".."
        || f.data_start < 8
        || f.data_start > f.size
    {
        return Err(GeometryError::BadPreparedManifest);
    }
    Ok(())
}

pub fn tensor(c: &Config, name: &str, i: Info, files: &[File]) -> Result<()> {
    if name.is_empty()
        || name.len() > 255
        || i.file as usize >= files.len()
        || i.rank > 4
    {
        return Err(GeometryError::BadPreparedManifest);
    }
    let mut size: u64 = i.dtype.size() as u64;
    for &d in i.dims() {
        if d == 0 || d > u32::MAX as usize {
            return Err(GeometryError::BadPreparedManifest);
        }
        size = size
            .checked_mul(d as u64)
            .ok_or(GeometryError::BadPreparedManifest)?;
    }
    for &d in &i.shape[i.rank as usize..] {
        if d != 1 {
            return Err(GeometryError::BadPreparedManifest);
        }
    }
    let f = &files[i.file as usize];
    let end = i
        .start
        .checked_add(i.nbytes)
        .ok_or(GeometryError::BadPreparedManifest)?;
    if size != i.nbytes
        || end > f.size
        || i.start < f.data_start
        || size > usize::MAX as u64
        || size > i64::MAX as u64
    {
        return Err(GeometryError::BadPreparedManifest);
    }
    model(c, name, i)
}

fn native(i: Info, s: NativeSpec) -> Result<()> {
    if !s.store.accepts(i.dtype) || i.rank != s.rank {
        return Err(GeometryError::BadPreparedManifest);
    }
    for (want, have) in s.dims().iter().zip(i.dims()) {
        if *want as usize != *have {
            return Err(GeometryError::BadPreparedManifest);
        }
    }
    Ok(())
}

fn projection(c: &Config, i: Info, suffix: &str, k: u32, n: u32) -> Result<()> {
    let k = k as usize;
    let n = n as usize;
    let ok = match suffix {
        "weight" => {
            if c.format == Format::ReleaseFp8 && i.dtype == DType::I8 {
                i.is(DType::I8, &[n, k / 2])
            } else {
                i.rank == 2
                    && i.shape[0] == n
                    && i.shape[1] == k
                    && (i.dtype == DType::Bf16
                        || (c.format == Format::ReleaseFp8 && i.dtype == DType::F8E4M3))
            }
        }
        "trellis" => {
            if i.dtype != DType::I16 {
                false
            } else {
                let g = Group::from_shape(i.dims())
                    .map_err(|_| GeometryError::BadPreparedManifest)?;
                g.k() == k as u32 && g.n() == n as u32
            }
        }
        "suh" => i.is(DType::F16, &[k]),
        "svh" => i.is(DType::F16, &[n]),
        "su" => i.is(DType::I16, &[k / 16]),
        "sv" => i.is(DType::I16, &[n / 16]),
        "scale" => {
            i.is(DType::F8E8M0, &[(n + 31) / 32, (k + 31) / 32])
                || i.is(DType::F8E8M0, &[n, k / 32])
        }
        _ => true,
    };
    if !ok {
        return Err(GeometryError::BadPreparedManifest);
    }
    Ok(())
}

fn projected(
    c: &Config,
    name: &str,
    i: Info,
    prefix: &str,
    k: u32,
    n: u32,
) -> Result<bool> {
    if !name.starts_with(prefix) || name.len() <= prefix.len() {
        return Ok(false);
    }
    if name.as_bytes()[prefix.len()] != b'.' {
        return Ok(false);
    }
    projection(c, i, &name[prefix.len() + 1..], k, n)?;
    Ok(true)
}

fn model(c: &Config, name: &str, i: Info) -> Result<()> {
    if let Some(rest) = name.strip_prefix("layers.") {
        let dot = rest
            .find('.')
            .ok_or(GeometryError::BadPreparedManifest)?;
        let layer = rest[..dot]
            .parse::<u32>()
            .map_err(|_| GeometryError::BadPreparedManifest)?;
        if layer >= c.layers {
            return Err(GeometryError::BadPreparedManifest);
        }
        let suffix = &rest[dot + 1..];
        if suffix == "engram.embed.weight" || suffix == "engram.embed.scale" {
            let idx = c
                .engram_layers
                .iter()
                .position(|&l| l == layer)
                .ok_or(GeometryError::BadPreparedManifest)?;
            let weight = suffix.ends_with("weight");
            let rows = c.engram_rows[idx] as usize;
            let want = if weight {
                (DType::F8E4M3, [rows, 256])
            } else {
                (DType::F8E8M0, [rows, 8])
            };
            if !i.is(want.0, &want.1) {
                return Err(GeometryError::BadPreparedManifest);
            }
            return Ok(());
        }
    }
    let bound = c.vocab.max(c.heads * c.head_dim) as usize;
    if i.dims().iter().any(|&d| d > bound) {
        return Err(GeometryError::BadPreparedManifest);
    }
    for s in names::top_natives(c) {
        if name == s.suffix {
            return native(i, s);
        }
    }
    if projected(c, name, i, "head", c.hidden, c.vocab)? {
        return Ok(());
    }
    let mtp = name.starts_with("mtp.");
    if !mtp && !name.starts_with("layers.") {
        return Ok(());
    }
    let rest = &name[if mtp { 4 } else { 7 }..];
    let dot = rest
        .find('.')
        .ok_or(GeometryError::BadPreparedManifest)?;
    let index = rest[..dot]
        .parse::<u32>()
        .map_err(|_| GeometryError::BadPreparedManifest)?;
    let limit = if mtp { c.mtp_layers } else { c.layers };
    if index >= limit {
        return Err(GeometryError::BadPreparedManifest);
    }
    let layer = if mtp { c.layers + index } else { index };
    let suffix = &rest[dot + 1..];
    for s in names::block_natives(c, layer) {
        if suffix == s.suffix {
            return native(i, s);
        }
    }
    if mtp {
        for s in names::dspark_natives(c) {
            if suffix == s.suffix {
                return native(i, s);
            }
        }
    }
    if mtp && suffix.starts_with("main_proj.") {
        let k = 3u32
            .checked_mul(c.hidden)
            .ok_or(GeometryError::BadPreparedManifest)?;
        if projected(c, suffix, i, "main_proj", k, c.hidden)? {
            return Ok(());
        }
        return Err(GeometryError::BadPreparedManifest);
    }
    if mtp && suffix == "confidence_head.proj.weight" {
        if !Store::Param.accepts(i.dtype)
            || i.nbytes / i.dtype.size() as u64
                != c.hidden as u64 + c.dspark_markov_rank as u64
        {
            return Err(GeometryError::BadPreparedManifest);
        }
        return Ok(());
    }
    if let Some(tail) = suffix.strip_prefix("ffn.experts.") {
        let sep = tail
            .find('.')
            .ok_or(GeometryError::BadPreparedManifest)?;
        let expert = tail[..sep]
            .parse::<u32>()
            .map_err(|_| GeometryError::BadPreparedManifest)?;
        if expert >= c.experts_of(layer).0 {
            return Err(GeometryError::BadPreparedManifest);
        }
        for p in [ExpertProj::W1, ExpertProj::W2, ExpertProj::W3] {
            let kn = p.kn(c);
            if projected(c, &tail[sep + 1..], i, p.as_str(), kn[0], kn[1])? {
                return Ok(());
            }
        }
        return Err(GeometryError::BadPreparedManifest);
    }
    if c.format == Format::Exl3 {
        let groups = names::block_groups(c, layer, 0, 1, true)
            .map_err(|_| GeometryError::BadPreparedManifest)?;
        for s in groups {
            if c.is_backbone(layer) {
                if let Some(plain) = names::plain_of(s) {
                    if suffix == plain.suffix {
                        return native(i, plain);
                    }
                }
            }
            let prefix = if s.proj == names::Proj::WoA {
                format!("{}.{}", s.suffix, s.slice)
            } else {
                s.suffix.to_string()
            };
            if projected(c, suffix, i, &prefix, s.k, s.n)? {
                return Ok(());
            }
        }
    } else {
        for s in names::release_blocks(c, layer, true) {
            let k = if s.proj == names::ReleaseProj::EngramWkv {
                c.hash_cols() * c.engram_head_dim
            } else {
                s.k
            };
            let n = if s.proj == names::ReleaseProj::EngramWkv {
                (c.hc_mult + 1) * c.hidden
            } else if s.proj == names::ReleaseProj::WoA {
                c.o_groups * s.n
            } else {
                s.n
            };
            if projected(c, suffix, i, s.suffix, k, n)? {
                return Ok(());
            }
        }
    }
    Ok(())
}

pub fn ranges(infos: &[Info]) -> Result<()> {
    let mut sorted = infos.to_vec();
    sorted.sort_by(|l, r| {
        if l.file == r.file {
            l.start.cmp(&r.start)
        } else {
            l.file.cmp(&r.file)
        }
    });
    let mut previous: Option<Info> = None;
    for i in sorted {
        if let Some(p) = previous {
            if p.file == i.file && i.start.saturating_sub(p.start) < p.nbytes {
                return Err(GeometryError::BadPreparedManifest);
            }
        }
        previous = Some(i);
    }
    Ok(())
}
