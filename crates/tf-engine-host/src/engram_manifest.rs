//! engram-manifest.json beside the packed Engram tables: the release's tensors, the shard hashes, a seeded row sample.
//! Mirrors `engram_manifest.zig`.

use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use sha2::{Digest, Sha256};
use tf_engram::rows::{Header, HEADER_BYTES, ROW_BYTES, VALUES};
use tf_json::Value;

use crate::engram_pack::{samples, shard_name, EngramPackError};
use crate::engram_tables::{Plan, Span};
use crate::pack::{Pack, PackError, Span as ByteSpan};
use tf_safetensors::DType;

pub const FILENAME: &str = "engram-manifest.json";
pub const TMP_NAME: &str = ".engram-manifest.json.tmp";
const FORMAT_NAME: &str = "dsv41-engram-manifest";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum EngramManifestError {
    EngramManifestBad,
    EngramManifestMissing,
    EngramShardCorrupt,
    EngramSampleMismatch,
    EngramSourceMismatch,
    Pack(PackError),
    EngramPack(EngramPackError),
    Io(String),
}

impl From<PackError> for EngramManifestError {
    fn from(e: PackError) -> Self {
        EngramManifestError::Pack(e)
    }
}

impl From<EngramPackError> for EngramManifestError {
    fn from(e: EngramPackError) -> Self {
        EngramManifestError::EngramPack(e)
    }
}

/// One source tensor of a release's Engram table: where its bytes live, as the packer read them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Source {
    pub name: String,
    pub file: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub offset: u64,
    pub length: u64,
}

/// One packed row shard: its row span, on-disk size and SHA-256.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Table {
    pub layer: u32,
    pub file: String,
    pub lo: u64,
    pub hi: u64,
    pub total: u64,
    pub size: u64,
    pub sha: [u8; 32],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    /// 1: the first layout; a newer packer writes a higher version, and this reader refuses it.
    pub version: u64,
    pub rows: u64,
    pub values: u64,
    pub seed: u64,
    /// The seeded row indices, first and last included, within every table's 0 .. rows.
    pub samples: Vec<u64>,
    pub sources: Vec<Source>,
    pub tables: Vec<Table>,
}

impl Manifest {
    /// The packer's manifest for `plans` and their `spans` (ascending layers); the shards must already be written.
    pub fn build(
        tables_dir: &str,
        p: &Pack,
        plans: &[Plan],
        spans: &[Span],
        seed: u64,
    ) -> Result<Manifest, EngramManifestError> {
        if spans.len() != plans.len() {
            return Err(EngramManifestError::EngramManifestBad);
        }
        let mut span: u64 = 0;
        for t in plans {
            span = if span == 0 || t.rows < span {
                t.rows
            } else {
                span
            };
        }
        let samples = if span > 0 {
            samples(span, 48, seed)?
        } else {
            Vec::new()
        };
        let mut sources = Vec::with_capacity(plans.len() * 2);
        let mut tables = Vec::with_capacity(plans.len());
        for (t, sp) in plans.iter().zip(spans.iter()) {
            for (k, info) in [(0usize, t.weight), (1usize, t.scale)] {
                let name = format!(
                    "layers.{}.engram.embed.{}",
                    t.layer,
                    if k == 0 { "weight" } else { "scale" }
                );
                let file = p
                    .files
                    .get(info.file as usize)
                    .ok_or(EngramManifestError::EngramManifestBad)?
                    .clone();
                sources.push(Source {
                    name,
                    file,
                    dtype: info.dtype.name().to_string(),
                    shape: info.dims().to_vec(),
                    offset: info.start,
                    length: info.nbytes,
                });
            }
            let tname = shard_name(t.layer, *sp);
            let path = Path::new(tables_dir).join(&tname);
            tables.push(Table {
                layer: t.layer,
                file: tname,
                lo: sp.lo,
                hi: sp.hi,
                total: sp.total,
                size: file_length(&path)?,
                sha: file_sha256(&path)?,
            });
        }
        Ok(Manifest {
            version: 1,
            rows: ROW_BYTES,
            values: VALUES as u64,
            seed,
            samples,
            sources,
            tables,
        })
    }

    /// The manifest's own bytes: format marker, sample, sources, tables with hashes.
    pub fn render(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "{{\"format\":\"{}\",\"version\":{},\"row_bytes\":{},\"values\":{},\"seed\":{},\"samples\":[",
            FORMAT_NAME, self.version, self.rows, self.values, self.seed
        ));
        for (i, x) in self.samples.iter().enumerate() {
            if i != 0 {
                out.push(',');
            }
            out.push_str(&x.to_string());
        }
        out.push_str("],\"sources\":[");
        for (i, s) in self.sources.iter().enumerate() {
            if i != 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"tensor\":\"{}\",\"file\":\"{}\",\"dtype\":\"{}\",\"shape\":[",
                s.name, s.file, s.dtype
            ));
            for (j, d) in s.shape.iter().enumerate() {
                if j != 0 {
                    out.push(',');
                }
                out.push_str(&d.to_string());
            }
            out.push_str(&format!(
                "],\"offset\":{},\"length\":{}}}",
                s.offset, s.length
            ));
        }
        out.push_str("],\"tables\":[");
        for (i, t) in self.tables.iter().enumerate() {
            if i != 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"layer\":{},\"file\":\"{}\",\"lo\":{},\"hi\":{},\"total\":{},\"size\":{},\"sha256\":\"{}\"}}",
                t.layer,
                t.file,
                t.lo,
                t.hi,
                t.total,
                t.size,
                hex(&t.sha)
            ));
        }
        out.push_str("]}");
        out
    }

    /// The manifest's bytes beside `dir`'s tables: format marker, sample, sources, tables with hashes.
    pub fn write(&self, dir: &str) -> Result<(), EngramManifestError> {
        let data = self.render();
        fs::write(Path::new(dir).join(FILENAME), data).map_err(|e| EngramManifestError::Io(e.to_string()))
    }

    /// Parses a manifest's bytes.
    pub fn parse(text: &[u8]) -> Result<Manifest, EngramManifestError> {
        let v = tf_json::parse(text).map_err(|_| EngramManifestError::EngramManifestBad)?;
        let Value::Object(o) = v else {
            return Err(EngramManifestError::EngramManifestBad);
        };
        if str_field(&o, "format") != Some(FORMAT_NAME) {
            return Err(EngramManifestError::EngramManifestBad);
        }
        let version = num_field(&o, "version").ok_or(EngramManifestError::EngramManifestBad)?;
        let rows = num_field(&o, "row_bytes").ok_or(EngramManifestError::EngramManifestBad)?;
        let values = num_field(&o, "values").ok_or(EngramManifestError::EngramManifestBad)?;
        let seed = num_field(&o, "seed").ok_or(EngramManifestError::EngramManifestBad)?;
        let Some(Value::Array(samples)) = o.get(b"samples") else {
            return Err(EngramManifestError::EngramManifestBad);
        };
        let mut sam = Vec::with_capacity(samples.len());
        for x in samples {
            sam.push(num(x).ok_or(EngramManifestError::EngramManifestBad)?);
        }
        let Some(Value::Array(srcs)) = o.get(b"sources") else {
            return Err(EngramManifestError::EngramManifestBad);
        };
        let mut sources = Vec::with_capacity(srcs.len());
        for x in srcs {
            sources.push(parse_source(x)?);
        }
        let Some(Value::Array(tabs)) = o.get(b"tables") else {
            return Err(EngramManifestError::EngramManifestBad);
        };
        let mut tables = Vec::with_capacity(tabs.len());
        for x in tabs {
            tables.push(parse_table(x)?);
        }
        Ok(Manifest {
            version,
            rows,
            values,
            seed,
            samples: sam,
            sources,
            tables,
        })
    }
}

fn parse_source(v: &Value) -> Result<Source, EngramManifestError> {
    let Value::Object(o) = v else {
        return Err(EngramManifestError::EngramManifestBad);
    };
    let name = str_field(o, "tensor")
        .ok_or(EngramManifestError::EngramManifestBad)?
        .to_string();
    let file = str_field(o, "file")
        .ok_or(EngramManifestError::EngramManifestBad)?
        .to_string();
    let dtype = str_field(o, "dtype")
        .ok_or(EngramManifestError::EngramManifestBad)?
        .to_string();
    let Some(Value::Array(shape_v)) = o.get(b"shape") else {
        return Err(EngramManifestError::EngramManifestBad);
    };
    let mut shape = Vec::with_capacity(shape_v.len());
    for x in shape_v {
        shape.push(num(x).ok_or(EngramManifestError::EngramManifestBad)? as usize);
    }
    Ok(Source {
        name,
        file,
        dtype,
        shape,
        offset: num_field(o, "offset").ok_or(EngramManifestError::EngramManifestBad)?,
        length: num_field(o, "length").ok_or(EngramManifestError::EngramManifestBad)?,
    })
}

fn parse_table(v: &Value) -> Result<Table, EngramManifestError> {
    let Value::Object(o) = v else {
        return Err(EngramManifestError::EngramManifestBad);
    };
    let layer = num_field(o, "layer").ok_or(EngramManifestError::EngramManifestBad)?;
    if layer > u32::MAX as u64 {
        return Err(EngramManifestError::EngramManifestBad);
    }
    let file = str_field(o, "file")
        .ok_or(EngramManifestError::EngramManifestBad)?
        .to_string();
    let hex_text = str_field(o, "sha256").ok_or(EngramManifestError::EngramManifestBad)?;
    let mut sha = [0u8; 32];
    if hex_text.len() != 64 {
        return Err(EngramManifestError::EngramManifestBad);
    }
    for i in 0..32 {
        sha[i] = u8::from_str_radix(&hex_text[2 * i..2 * i + 2], 16)
            .map_err(|_| EngramManifestError::EngramManifestBad)?;
    }
    Ok(Table {
        layer: layer as u32,
        file,
        lo: num_field(o, "lo").ok_or(EngramManifestError::EngramManifestBad)?,
        hi: num_field(o, "hi").ok_or(EngramManifestError::EngramManifestBad)?,
        total: num_field(o, "total").ok_or(EngramManifestError::EngramManifestBad)?,
        size: num_field(o, "size").ok_or(EngramManifestError::EngramManifestBad)?,
        sha,
    })
}

fn str_field<'a>(o: &'a tf_json::Object, name: &str) -> Option<&'a str> {
    match o.get(name.as_bytes()) {
        Some(Value::String(bytes)) => std::str::from_utf8(bytes).ok(),
        _ => None,
    }
}

fn num_field(o: &tf_json::Object, name: &str) -> Option<u64> {
    o.get(name.as_bytes()).and_then(num)
}

fn num(v: &Value) -> Option<u64> {
    match v {
        Value::Int(bytes) | Value::NumberString(bytes) => {
            std::str::from_utf8(bytes).ok()?.parse::<u64>().ok()
        }
        _ => None,
    }
}

fn hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

pub fn dtype_name(d: DType) -> &'static str {
    d.name()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Checked {
    pub samples: u64,
    pub bytes: u64,
}

/// The boot's check: the release tensors still match, the shards hold, and the sampled rows read byte-identical.
pub fn check(
    release_dir: &str,
    tables_dir: &str,
    full: bool,
) -> Result<Checked, EngramManifestError> {
    let path = Path::new(tables_dir).join(FILENAME);
    let text = match fs::read(&path) {
        Ok(t) => t,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(EngramManifestError::EngramManifestMissing)
        }
        Err(_) => return Err(EngramManifestError::EngramManifestBad),
    };
    check_text(release_dir, tables_dir, &text, full)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ManifestResult {
    pub tables: u64,
    pub samples: u64,
}

/// The manifest for tables that already exist: shard headers, release tensors, a seeded sample; the rows proved first.
pub fn manifest_for(
    release_dir: &str,
    tables_dir: &str,
    seed: u64,
) -> Result<ManifestResult, EngramManifestError> {
    let entries = fs::read_dir(tables_dir).map_err(|_| EngramManifestError::EngramManifestMissing)?;
    let mut names = Vec::new();
    for e in entries {
        let e = e.map_err(|e| EngramManifestError::Io(e.to_string()))?;
        let name = e.file_name().to_string_lossy().into_owned();
        if name.starts_with("engram-l") && name.ends_with(".bin") {
            names.push(name);
        }
    }
    if names.is_empty() {
        return Err(EngramManifestError::EngramManifestBad);
    }
    names.sort();
    let pack = Pack::open(release_dir)?;
    let mut m = Manifest {
        version: 1,
        rows: ROW_BYTES,
        values: VALUES as u64,
        seed,
        samples: Vec::new(),
        sources: Vec::new(),
        tables: Vec::new(),
    };
    let mut span: u64 = 0;
    for n in names {
        let tpath = Path::new(tables_dir).join(&n);
        let mut f = File::open(&tpath).map_err(|_| EngramManifestError::EngramShardCorrupt)?;
        let size = f
            .metadata()
            .map_err(|e| EngramManifestError::Io(e.to_string()))?
            .len();
        let mut hb = [0u8; 48];
        f.seek(SeekFrom::Start(0))
            .map_err(|_| EngramManifestError::EngramShardCorrupt)?;
        f.read_exact(&mut hb)
            .map_err(|_| EngramManifestError::EngramShardCorrupt)?;
        let h = Header::parse(&hb, size).map_err(|_| EngramManifestError::EngramShardCorrupt)?;
        let p = Plan::from_pack(&pack, h.layer as u32, h.total)
            .map_err(|_| EngramManifestError::EngramSourceMismatch)?;
        span = if span == 0 || h.total < span {
            h.total
        } else {
            span
        };
        for (k, i) in [(0usize, p.weight), (1usize, p.scale)] {
            let name = format!(
                "layers.{}.engram.embed.{}",
                h.layer,
                if k == 0 { "weight" } else { "scale" }
            );
            let file = pack
                .files
                .get(i.file as usize)
                .ok_or(EngramManifestError::EngramSourceMismatch)?
                .clone();
            m.sources.push(Source {
                name,
                file,
                dtype: dtype_name(i.dtype).to_string(),
                shape: i.dims().to_vec(),
                offset: i.start,
                length: i.nbytes,
            });
        }
        let named = shard_of(&n).ok_or(EngramManifestError::EngramShardCorrupt)?;
        let tname = shard_name(
            h.layer as u32,
            Span {
                rank: named.rank,
                world: named.world,
                lo: h.lo,
                hi: h.hi,
                total: h.total,
            },
        );
        if named.layer != h.layer as u32 || n != tname {
            return Err(EngramManifestError::EngramShardCorrupt);
        }
        m.tables.push(Table {
            layer: h.layer as u32,
            file: tname,
            lo: h.lo,
            hi: h.hi,
            total: h.total,
            size,
            sha: file_sha256(&tpath)?,
        });
    }
    m.samples = samples(span, 48, seed)?;
    let text = m.render();
    let got = check_text(release_dir, tables_dir, text.as_bytes(), false)?;
    let res = ManifestResult {
        tables: m.tables.len() as u64,
        samples: got.samples,
    };
    let tmp = Path::new(tables_dir).join(TMP_NAME);
    fs::write(&tmp, text.as_bytes()).map_err(|e| EngramManifestError::Io(e.to_string()))?;
    fs::rename(&tmp, Path::new(tables_dir).join(FILENAME))
        .map_err(|e| EngramManifestError::Io(e.to_string()))?;
    Ok(res)
}

/// One manifest's bytes against a release: the tensors still match, the shards hold, the sampled rows byte-identical.
fn check_text(
    release_dir: &str,
    tables_dir: &str,
    text: &[u8],
    full: bool,
) -> Result<Checked, EngramManifestError> {
    let m = Manifest::parse(text)?;
    if m.version != 1 {
        return Err(EngramManifestError::EngramManifestBad);
    }
    if m.rows != ROW_BYTES || m.values != VALUES as u64 {
        return Err(EngramManifestError::EngramManifestBad);
    }
    if m.tables.is_empty() || m.sources.len() != m.tables.len() * 2 || m.samples.is_empty() {
        return Err(EngramManifestError::EngramManifestBad);
    }
    let pack = Pack::open(release_dir)?;
    let mut got = Checked { samples: 0, bytes: 0 };
    for (ti, t) in m.tables.iter().enumerate() {
        let w = &m.sources[ti * 2];
        let s = &m.sources[ti * 2 + 1];
        let w_in = source_matches(&pack, w)?;
        let s_in = source_matches(&pack, s)?;
        let tpath = Path::new(tables_dir).join(&t.file);
        let mut f = File::open(&tpath).map_err(|_| EngramManifestError::EngramShardCorrupt)?;
        let size = f
            .metadata()
            .map_err(|e| EngramManifestError::Io(e.to_string()))?
            .len();
        if size != t.size {
            return Err(EngramManifestError::EngramShardCorrupt);
        }
        let mut hb = [0u8; 48];
        f.seek(SeekFrom::Start(0))
            .map_err(|_| EngramManifestError::EngramShardCorrupt)?;
        f.read_exact(&mut hb)
            .map_err(|_| EngramManifestError::EngramShardCorrupt)?;
        let h = Header::parse(&hb, size).map_err(|_| EngramManifestError::EngramShardCorrupt)?;
        if h.layer != t.layer as u64 || h.lo != t.lo || h.hi != t.hi || h.total != t.total {
            return Err(EngramManifestError::EngramShardCorrupt);
        }
        // The manifest's recorded shape must match the shard's row count, as it does when the pack is consulted.
        if w.shape.first() != Some(&(t.total as usize))
            || s.shape.first() != Some(&(t.total as usize))
        {
            return Err(EngramManifestError::EngramShardCorrupt);
        }
        if w_in != s_in {
            return Err(EngramManifestError::EngramSourceMismatch);
        }
        if !w_in {
            // External tables: size, header, layer and range hold, and full still hashes the shard.
            if full {
                let whole = sha_of(&mut f)?;
                if whole != t.sha {
                    return Err(EngramManifestError::EngramShardCorrupt);
                }
                got.bytes += t.size;
            }
            continue;
        }
        let wi = pack.get(&w.name).unwrap();
        let si = pack.get(&s.name).unwrap();
        let ends = [h.lo, if h.hi > h.lo { h.hi - 1 } else { h.lo }];
        for set in [&m.samples[..], if h.hi > h.lo { &ends[..] } else { &[][..] }] {
            for &x in set {
                if x < h.lo || x >= h.hi {
                    continue;
                }
                if x - h.lo > (u64::MAX - HEADER_BYTES) / ROW_BYTES {
                    return Err(EngramManifestError::EngramShardCorrupt);
                }
                let at = HEADER_BYTES + (x - h.lo) * ROW_BYTES;
                let mut row = [0u8; ROW_BYTES as usize];
                f.seek(SeekFrom::Start(at))
                    .map_err(|_| EngramManifestError::EngramShardCorrupt)?;
                f.read_exact(&mut row)
                    .map_err(|_| EngramManifestError::EngramShardCorrupt)?;
                let mut wrow = [0u8; VALUES];
                let mut srow = [0u8; 8];
                pack.read(
                    wi,
                    ByteSpan {
                        offset: x * VALUES as u64,
                        len: VALUES as u64,
                        stride: 0,
                        count: 1,
                    },
                    &mut wrow,
                )?;
                pack.read(
                    si,
                    ByteSpan {
                        offset: x * 8,
                        len: 8,
                        stride: 0,
                        count: 1,
                    },
                    &mut srow,
                )?;
                if row[..VALUES] != wrow || row[VALUES..] != srow {
                    return Err(EngramManifestError::EngramSampleMismatch);
                }
                got.samples += 1;
                got.bytes += ROW_BYTES;
            }
        }
        if full {
            let whole = sha_of(&mut f)?;
            if whole != t.sha {
                return Err(EngramManifestError::EngramShardCorrupt);
            }
            got.bytes += t.size;
        }
    }
    Ok(got)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ShardName {
    pub layer: u32,
    pub rank: u32,
    pub world: u32,
}

/// A shard file name's layer, rank and world (`engram-l<L>-r<R>of<W>.bin`); None when it is not one.
pub fn shard_of(name: &str) -> Option<ShardName> {
    let mid = name.strip_prefix("engram-l")?.strip_suffix(".bin")?;
    let r = mid.find("-r")?;
    let o = mid.rfind("of")?;
    if o <= r + 2 {
        return None;
    }
    let layer = mid[..r].parse::<u32>().ok()?;
    let rank = mid[r + 2..o].parse::<u32>().ok()?;
    let world = mid[o + 2..].parse::<u32>().ok()?;
    if world == 0 || rank >= world {
        return None;
    }
    Some(ShardName { layer, rank, world })
}

/// One recorded source tensor against its release pack: file, dtype, shape, offset and length still match.
fn source_matches(p: &Pack, s: &Source) -> Result<bool, EngramManifestError> {
    // A quantized checkpoint omits the Engram embed tables, so the release tensor is not in the pack.
    let Some(i) = p.get(&s.name) else {
        return Ok(false);
    };
    let file = p
        .files
        .get(i.file as usize)
        .ok_or(EngramManifestError::EngramSourceMismatch)?;
    if dtype_name(i.dtype) != s.dtype
        || i.dims() != s.shape.as_slice()
        || file != &s.file
        || i.start != s.offset
        || i.nbytes != s.length
    {
        return Err(EngramManifestError::EngramSourceMismatch);
    }
    let spath = Path::new(&p.dir).join(&s.file);
    let f = File::open(&spath).map_err(|_| EngramManifestError::EngramSourceMismatch)?;
    let len = f
        .metadata()
        .map_err(|e| EngramManifestError::Io(e.to_string()))?
        .len();
    if len < i.start + i.nbytes {
        return Err(EngramManifestError::EngramSourceMismatch);
    }
    Ok(true)
}

fn file_length(path: &Path) -> Result<u64, EngramManifestError> {
    let f = File::open(path).map_err(|e| EngramManifestError::Io(e.to_string()))?;
    Ok(f.metadata()
        .map_err(|e| EngramManifestError::Io(e.to_string()))?
        .len())
}

fn file_sha256(path: &Path) -> Result<[u8; 32], EngramManifestError> {
    let mut f = File::open(path).map_err(|e| EngramManifestError::Io(e.to_string()))?;
    sha_of(&mut f)
}

fn sha_of(f: &mut File) -> Result<[u8; 32], EngramManifestError> {
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    f.seek(SeekFrom::Start(0))
        .map_err(|e| EngramManifestError::Io(e.to_string()))?;
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| EngramManifestError::Io(e.to_string()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    let out = h.finalize();
    let mut sha = [0u8; 32];
    sha.copy_from_slice(&out);
    Ok(sha)
}
