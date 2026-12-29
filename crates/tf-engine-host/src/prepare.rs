//! Builds the artifacts a rank loads: the TFDSRK01 rank cache from the checkpoint and the kernel kit
//! (cubins, Triton AOT set, RoPE tables, engram.json, vision files).
//!
//! The rank cache mirrors `families/dsv41/rank_cache_main.zig`: `rank_wants::wants` enumerates the split's keys in
//! load order, `checkpoint::describe` gives each entry's layout and `checkpoint::read_from` slices the shard bytes.

use std::fmt;
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use sha2::{Digest, Sha256};
use tf_config::{Config, ConfigError};

use crate::checkpoint::{self, CheckpointError, Shards};
use crate::rank_cache::{self, DType, RankCacheError};
use crate::rank_wants::{self, Split, Want, WantError};

pub const KIT_CUBINS: [&str; 4] = [
    "linear.cubin",
    "linear_grouped.cubin",
    "experts.cubin",
    "experts_cb.cubin",
];

pub const ROPE_FILES: [&str; 4] = [
    "rope-plain-cos.f32",
    "rope-plain-sin.f32",
    "rope-compressed-cos.f32",
    "rope-compressed-sin.f32",
];

/// The packed RoPE tables the serving stack writes (`dsv41_rope_tables.py`): magic, u32 rows, u32 cols, then the
/// plain table fp32 [rows, cols] and the compressed one, each row cos half then sin half.
pub const ROPE_BIN_MAGIC: &[u8; 8] = b"DSV41RP1";

/// A whole source tensor larger than this is read through the shard directly instead of cached in memory.
const SPAN_CACHE_LIMIT: usize = 512 << 20;
const PROGRESS_STEP: u64 = 8 << 30;

#[derive(Debug)]
pub enum PrepareError {
    Config(ConfigError),
    Checkpoint(CheckpointError),
    RankCache(RankCacheError),
    Want(WantError),
    AlreadyHolds(String),
    MissingFile(String),
    BadRopeBin(String),
    Io(String),
    Mismatch { key: String, what: String },
}

impl fmt::Display for PrepareError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PrepareError::Config(e) => write!(f, "config: {e}"),
            PrepareError::Checkpoint(e) => write!(f, "checkpoint: {e}"),
            PrepareError::RankCache(e) => write!(f, "rank cache: {e}"),
            PrepareError::Want(e) => write!(f, "rank wants: {e:?}"),
            PrepareError::AlreadyHolds(name) => {
                write!(f, "output already holds {name}: remove it or name an empty directory")
            }
            PrepareError::MissingFile(path) => write!(f, "missing file {path}"),
            PrepareError::BadRopeBin(why) => write!(f, "bad rope.bin: {why}"),
            PrepareError::Io(e) => write!(f, "I/O: {e}"),
            PrepareError::Mismatch { key, what } => write!(f, "{key}: {what}"),
        }
    }
}

impl std::error::Error for PrepareError {}

impl From<ConfigError> for PrepareError {
    fn from(e: ConfigError) -> Self {
        PrepareError::Config(e)
    }
}

impl From<CheckpointError> for PrepareError {
    fn from(e: CheckpointError) -> Self {
        PrepareError::Checkpoint(e)
    }
}

impl From<RankCacheError> for PrepareError {
    fn from(e: RankCacheError) -> Self {
        PrepareError::RankCache(e)
    }
}

impl From<WantError> for PrepareError {
    fn from(e: WantError) -> Self {
        PrepareError::Want(e)
    }
}

impl From<std::io::Error> for PrepareError {
    fn from(e: std::io::Error) -> Self {
        PrepareError::Io(e.to_string())
    }
}

fn slice_dim(s: &checkpoint::Slice, i: usize) -> usize {
    if i < s.rank as usize {
        s.shape[i]
    } else {
        1
    }
}

/// The split the rank cache is built for: plain TP over `world`, or the 2D split's pair (`world` 4).
pub fn split_for(rank: u32, world: u32, parity: bool) -> Split {
    if world == 4 {
        Split {
            rank: rank % 2,
            world: 2,
            pair: Some(rank / 2),
            down0: 20,
            parity,
        }
    } else {
        Split::new(rank, world)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RankCacheInfo {
    pub file: String,
    pub entries: usize,
    pub data_bytes: u64,
    pub index_bytes: usize,
    pub rank: u32,
    pub world: u32,
    pub parity: bool,
    pub dspark: bool,
}

/// Builds `out_dir/rank{rank}of{world}-<sha256(index)[..20]>.bin` from the checkpoint in `model_dir`.
pub fn build_rank_cache(
    model_dir: &Path,
    out_dir: &Path,
    rank: u32,
    world: u32,
    parity: bool,
    dspark: bool,
) -> Result<RankCacheInfo, PrepareError> {
    if !(world == 1 || world == 2 || world == 4) || rank >= world || (parity && world != 4) {
        return Err(PrepareError::Mismatch {
            key: "split".to_string(),
            what: format!("world {world} rank {rank} parity {parity} is not a supported split"),
        });
    }
    let cfg = Config::read(model_dir)?;
    cfg.validate()?;
    let shards = Shards::open(model_dir)?;
    fs::create_dir_all(out_dir)?;
    if let Ok(old) = rank_cache::find(out_dir, rank, world) {
        return Err(PrepareError::AlreadyHolds(old));
    }
    let split = split_for(rank, world, parity);
    let want: Vec<Want> = rank_wants::wants(&cfg, split, dspark)?;

    // The layout pass: every entry's slice must fit the split before a byte is written.
    let mut slices = Vec::with_capacity(want.len());
    let mut rows: Vec<(Vec<u8>, DType, Vec<usize>, u64, u64)> = Vec::with_capacity(want.len());
    let mut total: u64 = 0;
    for x in &want {
        let s = checkpoint::describe(&shards, &x.key)?;
        if let Some(d) = x.dtype {
            if d != s.dtype {
                return Err(PrepareError::Mismatch {
                    key: x.key.clone(),
                    what: format!("stored dtype {:?} is not {:?}", s.dtype, d),
                });
            }
        }
        if let Some(k) = x.k16 {
            if slice_dim(&s, 0) != k {
                return Err(PrepareError::Mismatch {
                    key: x.key.clone(),
                    what: format!("stored dim 0 is {} not {k}", slice_dim(&s, 0)),
                });
            }
        }
        if let Some(n) = x.n16 {
            if slice_dim(&s, 1) != n {
                return Err(PrepareError::Mismatch {
                    key: x.key.clone(),
                    what: format!("stored dim 1 is {} not {n}", slice_dim(&s, 1)),
                });
            }
        }
        let shape = s.shape[..s.rank as usize].to_vec();
        rows.push((x.key.as_bytes().to_vec(), s.dtype, shape, total, s.bytes as u64));
        total += s.bytes as u64;
        slices.push(s);
    }
    let body = rank_cache::write_index(&rows)?;

    let partial = out_dir.join(format!(".rank{rank}of{world}.partial"));
    let mut file = File::create(&partial)?;
    let mut whole: Vec<u8> = Vec::new();
    let mut last_span: Option<checkpoint::Span> = None;
    let mut buf: Vec<u8> = Vec::new();
    let mut at: u64 = 0;
    let mut report: u64 = PROGRESS_STEP;
    for (x, s) in want.iter().zip(&slices) {
        let sp = checkpoint::span(&shards, &x.key)?;
        let cached = sp.len <= SPAN_CACHE_LIMIT;
        if cached {
            if last_span != Some(sp) {
                whole.resize(sp.len, 0);
                shards.read_span(sp, &mut whole)?;
                last_span = Some(sp);
            }
        } else {
            last_span = None;
        }
        buf.resize(s.bytes, 0);
        let bytes = if cached { Some(&whole[..]) } else { None };
        checkpoint::read_from(&shards, &x.key, bytes, &mut buf).map_err(|e| PrepareError::Mismatch {
            key: x.key.clone(),
            what: format!("read: {e:?}"),
        })?;
        file.write_all(&buf)?;
        at += s.bytes as u64;
        if at >= report {
            eprintln!("rank {rank} of {world}: {} of {} MiB", at >> 20, total >> 20);
            report += PROGRESS_STEP;
        }
    }
    file.write_all(&body)?;
    file.write_all(&at.to_le_bytes())?;
    file.write_all(rank_cache::MAGIC)?;
    file.sync_all()?;
    drop(file);

    let digest = Sha256::digest(&body);
    let hex = hex(&digest);
    let name = format!("rank{rank}of{world}-{}.bin", &hex[..20]);
    fs::rename(&partial, out_dir.join(&name))?;
    Ok(RankCacheInfo {
        file: name,
        entries: want.len(),
        data_bytes: at,
        index_bytes: body.len(),
        rank,
        world,
        parity,
        dspark,
    })
}

fn hex(bytes: &[u8]) -> String {
    const DIGITS: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(DIGITS[(b >> 4) as usize] as char);
        out.push(DIGITS[(b & 15) as usize] as char);
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KitInfo {
    pub dir: PathBuf,
    pub cubins: Vec<String>,
    pub aot_kernels: usize,
    pub rope_rows: usize,
    pub rope_half: usize,
    pub vision: bool,
    pub grammar: bool,
}

fn copy_file(src: &Path, dst: &Path) -> Result<u64, PrepareError> {
    if !src.is_file() {
        return Err(PrepareError::MissingFile(src.display().to_string()));
    }
    fs::copy(src, dst).map_err(PrepareError::from)
}

fn copy_dir_files(src: &Path, dst: &Path) -> Result<usize, PrepareError> {
    fs::create_dir_all(dst)?;
    let mut n = 0usize;
    for ent in fs::read_dir(src)? {
        let ent = ent?;
        let path = ent.path();
        if path.is_file() {
            copy_file(&path, &dst.join(ent.file_name()))?;
            n += 1;
        }
    }
    Ok(n)
}

/// The Triton AOT set's kernel count from its `aot.json`.
fn aot_kernel_count(aot_json: &Path) -> Result<usize, PrepareError> {
    let bytes = fs::read(aot_json)?;
    let root = tf_json::parse(&bytes).map_err(|e| PrepareError::BadRopeBin(format!("aot.json: {e}")))?;
    let kernels = root
        .get(b"kernels")
        .and_then(tf_json::Value::as_array)
        .ok_or_else(|| PrepareError::MissingFile(format!("{}: no kernels array", aot_json.display())))?;
    Ok(kernels.len())
}

/// Splits a packed `DSV41RP1` rope.bin (plain table then compressed, each row cos half then sin half) into the
/// four kit tables.
fn rope_from_bin(src: &Path, out_dir: &Path) -> Result<(usize, usize), PrepareError> {
    let mut file = File::open(src).map_err(|_| PrepareError::MissingFile(src.display().to_string()))?;
    let mut head = [0u8; 16];
    file.read_exact(&mut head)
        .map_err(|_| PrepareError::BadRopeBin("short header".to_string()))?;
    if &head[..8] != ROPE_BIN_MAGIC {
        return Err(PrepareError::BadRopeBin("bad magic".to_string()));
    }
    let rows = u32::from_le_bytes(head[8..12].try_into().unwrap()) as usize;
    let cols = u32::from_le_bytes(head[12..16].try_into().unwrap()) as usize;
    if cols % 2 != 0 || cols == 0 || rows == 0 {
        return Err(PrepareError::BadRopeBin(format!(
            "rows {rows} cols {cols} are not a cos/sin table"
        )));
    }
    let half = cols / 2;
    let expected = (src.metadata()?.len() as usize).saturating_sub(16);
    let table_bytes = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(4))
        .ok_or_else(|| PrepareError::BadRopeBin("table size overflows".to_string()))?;
    if expected != table_bytes * 2 {
        return Err(PrepareError::BadRopeBin(format!(
            "{} bytes is not two [{rows}, {cols}] fp32 tables",
            expected
        )));
    }
    let chunk_rows = 16384usize;
    for (kind, name_cos, name_sin) in [
        ("plain", ROPE_FILES[0], ROPE_FILES[1]),
        ("compressed", ROPE_FILES[2], ROPE_FILES[3]),
    ] {
        let _ = kind;
        let mut cos_file = File::create(out_dir.join(name_cos))?;
        let mut sin_file = File::create(out_dir.join(name_sin))?;
        let mut cos_out = Vec::with_capacity(chunk_rows * half * 4);
        let mut sin_out = Vec::with_capacity(chunk_rows * half * 4);
        let mut left = rows;
        let mut raw = Vec::new();
        while left > 0 {
            let n = left.min(chunk_rows);
            raw.resize(n * cols * 4, 0);
            file.read_exact(&mut raw)
                .map_err(|_| PrepareError::BadRopeBin("short table".to_string()))?;
            cos_out.clear();
            sin_out.clear();
            for r in 0..n {
                let row = &raw[r * cols * 4..(r + 1) * cols * 4];
                cos_out.extend_from_slice(&row[..half * 4]);
                sin_out.extend_from_slice(&row[half * 4..]);
            }
            cos_file.write_all(&cos_out)?;
            sin_file.write_all(&sin_out)?;
            left -= n;
        }
    }
    Ok((rows, half))
}

fn inv_freq(dim: usize, base: f64, factor: f64, original_max: u64, beta_fast: f64, beta_slow: f64) -> Vec<f32> {
    let half = dim / 2;
    let base32 = base as f32;
    let mut freqs = Vec::with_capacity(half);
    for i in 0..half {
        let x = (2 * i) as f32 / dim as f32;
        let extrapolation = 1.0f32 / base32.powf(x);
        let f = if original_max == 0 || factor <= 1.0 {
            extrapolation
        } else {
            let corr = |rot: f64| {
                dim as f64 * (original_max as f64 / (rot * 2.0 * std::f64::consts::PI)).ln()
                    / (2.0 * base.ln())
            };
            let low = corr(beta_fast).floor().max(0.0);
            let high = corr(beta_slow).ceil().min((dim - 1) as f64);
            let denom = (high - low).max(1.0 / 1000.0);
            let ramp = ((i as f64 - low) / denom).clamp(0.0, 1.0) as f32;
            let interpolation = 1.0f32 / (factor as f32 * base32.powf(x));
            extrapolation * (1.0 - ramp) + interpolation * ramp
        };
        freqs.push(f);
    }
    freqs
}

fn write_rope_table(
    out_dir: &Path,
    name_cos: &str,
    name_sin: &str,
    rows: usize,
    freqs: &[f32],
) -> Result<(), PrepareError> {
    let half = freqs.len();
    let chunk_rows = 16384usize;
    let mut cos_file = File::create(out_dir.join(name_cos))?;
    let mut sin_file = File::create(out_dir.join(name_sin))?;
    let mut cos_buf = vec![0u8; chunk_rows * half * 4];
    let mut sin_buf = vec![0u8; chunk_rows * half * 4];
    let mut start = 0usize;
    while start < rows {
        let n = (rows - start).min(chunk_rows);
        for r in 0..n {
            let t = (start + r) as f32;
            for (i, &f) in freqs.iter().enumerate() {
                let ang = t * f;
                let c = ang.cos();
                let s = ang.sin();
                let off = (r * half + i) * 4;
                cos_buf[off..off + 4].copy_from_slice(&c.to_le_bytes());
                sin_buf[off..off + 4].copy_from_slice(&s.to_le_bytes());
            }
        }
        cos_file.write_all(&cos_buf[..n * half * 4])?;
        sin_file.write_all(&sin_buf[..n * half * 4])?;
        start += n;
    }
    Ok(())
}

/// Generates the four RoPE tables from the model's config.json for `rows` positions.
fn rope_generated(model_dir: &Path, out_dir: &Path, rows: usize) -> Result<(usize, usize), PrepareError> {
    let cfg = Config::read(model_dir)?;
    let half = cfg.rope_dim as usize / 2;
    let plain = inv_freq(
        cfg.rope_dim as usize,
        cfg.rope.theta,
        1.0,
        0,
        cfg.rope.beta_fast,
        cfg.rope.beta_slow,
    );
    let compressed = inv_freq(
        cfg.rope_dim as usize,
        cfg.rope.compress_theta,
        cfg.rope.factor,
        cfg.rope.original_max_positions,
        cfg.rope.beta_fast,
        cfg.rope.beta_slow,
    );
    write_rope_table(out_dir, ROPE_FILES[0], ROPE_FILES[1], rows, &plain)?;
    write_rope_table(out_dir, ROPE_FILES[2], ROPE_FILES[3], rows, &compressed)?;
    Ok((rows, half))
}

fn write_rope_json(out_dir: &Path, rows: usize, half: usize) -> Result<(), PrepareError> {
    let mut out = Vec::new();
    out.extend_from_slice(format!("{{\n \"rows\": {rows},\n \"half\": {half}").as_bytes());
    for name in ROPE_FILES {
        let bytes = fs::read(out_dir.join(name))?;
        let digest = hex(&Sha256::digest(&bytes));
        out.extend_from_slice(format!(",\n \"{name}\": \"{digest}\"").as_bytes());
    }
    out.extend_from_slice(b"\n}\n");
    fs::write(out_dir.join("rope.json"), out)?;
    Ok(())
}

/// Assembles the kernel kit in `out_dir`: cubins, Triton AOT set, engram.json, vision files and RoPE tables.
/// RoPE tables come from `rope_bin` when given, else from the source kit when it carries them, else generated
/// from the model's config for `rope_rows` positions.
pub fn build_kit(
    model_dir: &Path,
    out_dir: &Path,
    src_kit: &Path,
    rope_bin: Option<&Path>,
    rope_rows: usize,
) -> Result<KitInfo, PrepareError> {
    let kit_dir = out_dir.join("kit");
    fs::create_dir_all(&kit_dir)?;
    let cubins_dir = kit_dir.join("cubins");
    fs::create_dir_all(&cubins_dir)?;
    let mut cubins = Vec::new();
    for name in KIT_CUBINS {
        copy_file(&src_kit.join("cubins").join(name), &cubins_dir.join(name))?;
        cubins.push(name.to_string());
    }

    let aot_src = src_kit.join("aot");
    let aot_dst = kit_dir.join("aot");
    fs::create_dir_all(&aot_dst)?;
    copy_file(&aot_src.join("aot.json"), &aot_dst.join("aot.json"))?;
    copy_dir_files(&aot_src.join("cubins"), &aot_dst.join("cubins"))?;
    let aot_kernels = aot_kernel_count(&aot_dst.join("aot.json"))?;

    copy_file(&src_kit.join("engram.json"), &kit_dir.join("engram.json"))?;

    let mut vision = false;
    if src_kit.join("vision").is_dir() {
        copy_dir_files(&src_kit.join("vision"), &kit_dir.join("vision"))?;
        vision = kit_dir.join("vision").join("torch_fmha_sm120.cubin").is_file()
            && kit_dir.join("vision").join("gate_bias_vl.safetensors").is_file();
    }
    let mut grammar = false;
    if src_kit.join("grammar").is_dir() {
        copy_dir_files(&src_kit.join("grammar"), &kit_dir.join("grammar"))?;
        grammar = kit_dir.join("grammar").join("libtfgrammar.so").is_file();
    }

    let (rows, half) = if let Some(bin) = rope_bin {
        rope_from_bin(bin, &kit_dir)?
    } else {
        let have = ROPE_FILES
            .iter()
            .all(|n| src_kit.join(n).is_file());
        if have {
            for name in ROPE_FILES {
                copy_file(&src_kit.join(name), &kit_dir.join(name))?;
            }
            let meta = fs::read(kit_dir.join("rope.json")).ok();
            let parsed = meta
                .as_deref()
                .and_then(|b| tf_json::parse(b).ok())
                .and_then(|v| {
                    let rows = v.get(b"rows").and_then(json_usize)?;
                    let half = v.get(b"half").and_then(json_usize)?;
                    Some((rows, half))
                });
            match parsed {
                Some((rows, half)) => (rows, half),
                None => {
                    let cfg = Config::read(model_dir)?;
                    let half = cfg.rope_dim as usize / 2;
                    let len = fs::metadata(kit_dir.join(ROPE_FILES[0]))?.len() as usize;
                    (len / (half * 4), half)
                }
            }
        } else {
            rope_generated(model_dir, &kit_dir, rope_rows)?
        }
    };
    write_rope_json(&kit_dir, rows, half)?;

    Ok(KitInfo {
        dir: kit_dir,
        cubins,
        aot_kernels,
        rope_rows: rows,
        rope_half: half,
        vision,
        grammar,
    })
}

fn json_usize(v: &tf_json::Value) -> Option<usize> {
    match v {
        tf_json::Value::Int(t) | tf_json::Value::NumberString(t) => {
            std::str::from_utf8(t).ok()?.parse().ok()
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("tf-prepare-{tag}-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_min_config(dir: &Path) {
        let json = include_bytes!("../../tf-config/tests/fixtures/config.json");
        fs::write(dir.join("config.json"), json).unwrap();
    }

    fn write_rope_bin(path: &Path, rows: usize, half: usize) {
        let cols = half * 2;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(ROPE_BIN_MAGIC);
        bytes.extend_from_slice(&(rows as u32).to_le_bytes());
        bytes.extend_from_slice(&(cols as u32).to_le_bytes());
        for table in 0..2 {
            for r in 0..rows {
                for i in 0..half {
                    let c = (table * 1000 + r * half + i) as f32;
                    bytes.extend_from_slice(&c.to_le_bytes());
                }
                for i in 0..half {
                    let s = -((table * 1000 + r * half + i) as f32);
                    bytes.extend_from_slice(&s.to_le_bytes());
                }
            }
        }
        fs::write(path, bytes).unwrap();
    }

    fn write_kit_src(dir: &Path) {
        fs::create_dir_all(dir.join("cubins")).unwrap();
        for name in KIT_CUBINS {
            fs::write(dir.join("cubins").join(name), b"cubin").unwrap();
        }
        fs::create_dir_all(dir.join("aot").join("cubins")).unwrap();
        fs::write(
            dir.join("aot").join("aot.json"),
            br#"{"kernels": [{"fn": "_gemm", "hash": "abc", "name": "_gemm"}]}"#,
        )
        .unwrap();
        fs::write(dir.join("aot").join("cubins").join("abc.cubin"), b"aot").unwrap();
        fs::write(dir.join("engram.json"), br#"{"multipliers": [[1,2,3,4],[5,6,7,8]]}"#).unwrap();
        fs::create_dir_all(dir.join("vision")).unwrap();
        fs::write(dir.join("vision").join("torch_fmha_sm120.cubin"), b"fmha").unwrap();
        fs::write(dir.join("vision").join("gate_bias_vl.safetensors"), b"bias").unwrap();
    }

    #[test]
    fn rope_bin_splits_into_four_tables_and_hashes_them() {
        let dir = temp_dir("rope");
        let bin = dir.join("rope.bin");
        write_rope_bin(&bin, 8, 4);
        let out = dir.join("out");
        fs::create_dir_all(&out).unwrap();
        let (rows, half) = rope_from_bin(&bin, &out).unwrap();
        assert_eq!((rows, half), (8, 4));
        for (idx, name) in ROPE_FILES.iter().enumerate() {
            let data = fs::read(out.join(name)).unwrap();
            assert_eq!(data.len(), 8 * 4 * 4, "{name}");
            let vals: Vec<f32> = data
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect();
            let table = idx / 2;
            let is_sin = idx % 2 == 1;
            for r in 0..8 {
                for i in 0..4 {
                    let want = (table * 1000 + r * 4 + i) as f32;
                    let want = if is_sin { -want } else { want };
                    assert_eq!(vals[r * 4 + i], want, "{name} [{r}, {i}]");
                }
            }
        }
        assert_eq!(
            rope_from_bin(&dir.join("missing.bin"), &out).unwrap_err().to_string(),
            format!("missing file {}", dir.join("missing.bin").display())
        );
        fs::write(dir.join("bad.bin"), b"nope").unwrap();
        assert!(matches!(rope_from_bin(&dir.join("bad.bin"), &out), Err(PrepareError::BadRopeBin(_))));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn generated_rope_tables_have_the_requested_rows_and_cos_sin_relations() {
        let dir = temp_dir("gen");
        write_min_config(&dir);
        let out = dir.join("kit");
        fs::create_dir_all(&out).unwrap();
        let (rows, half) = rope_generated(&dir, &out, 16).unwrap();
        assert_eq!((rows, half), (16, 32));
        let cos: Vec<f32> = fs::read(out.join(ROPE_FILES[0]))
            .unwrap()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        let sin: Vec<f32> = fs::read(out.join(ROPE_FILES[1]))
            .unwrap()
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(cos.len(), 16 * 32);
        assert_eq!(sin.len(), 16 * 32);
        // position 0: cos 1, sin 0
        for i in 0..32 {
            assert_eq!(cos[i], 1.0);
            assert_eq!(sin[i], 0.0);
        }
        // cos^2 + sin^2 = 1 everywhere
        for r in 0..16 {
            for i in 0..32 {
                let c = cos[r * 32 + i];
                let s = sin[r * 32 + i];
                assert!((c * c + s * s - 1.0).abs() < 1e-5, "row {r} col {i}: {c} {s}");
            }
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn kit_copies_cubins_aot_engram_vision_and_writes_rope_json() {
        let dir = temp_dir("kit");
        write_min_config(&dir);
        let src = dir.join("src-kit");
        write_kit_src(&src);
        let rope_bin = dir.join("rope.bin");
        write_rope_bin(&rope_bin, 4, 4);
        let out = dir.join("out");
        let info = build_kit(&dir, &out, &src, Some(&rope_bin), 0).unwrap();
        assert_eq!(info.cubins.len(), 4);
        assert_eq!(info.aot_kernels, 1);
        assert_eq!((info.rope_rows, info.rope_half), (4, 4));
        assert!(info.vision);
        assert!(!info.grammar);
        let kit = out.join("kit");
        for name in KIT_CUBINS {
            assert_eq!(fs::read(kit.join("cubins").join(name)).unwrap(), b"cubin");
        }
        assert_eq!(fs::read(kit.join("aot").join("cubins").join("abc.cubin")).unwrap(), b"aot");
        assert!(kit.join("engram.json").is_file());
        assert!(kit.join("vision").join("torch_fmha_sm120.cubin").is_file());
        let rope_json = tf_json::parse(&fs::read(kit.join("rope.json")).unwrap()).unwrap();
        assert_eq!(json_usize(&rope_json.get(b"rows").unwrap()), Some(4));
        assert_eq!(json_usize(&rope_json.get(b"half").unwrap()), Some(4));
        assert!(rope_json.get(ROPE_FILES[0].as_bytes()).is_some());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn kit_without_rope_bin_generates_tables_when_the_source_has_none() {
        let dir = temp_dir("kitgen");
        write_min_config(&dir);
        let src = dir.join("src-kit");
        write_kit_src(&src);
        let out = dir.join("out");
        let info = build_kit(&dir, &out, &src, None, 8).unwrap();
        assert_eq!((info.rope_rows, info.rope_half), (8, 32));
        assert_eq!(fs::metadata(out.join("kit").join(ROPE_FILES[0])).unwrap().len(), 8 * 32 * 4);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn split_for_world_4_maps_to_the_2d_pairs() {
        let s = split_for(3, 4, true);
        assert_eq!((s.rank, s.world, s.pair, s.parity), (1, 2, Some(1), true));
        let t = split_for(1, 2, false);
        assert_eq!((t.rank, t.world, t.pair, t.parity), (1, 2, None, false));
    }

    #[test]
    fn rank_cache_refuses_bad_split_and_existing_file() {
        let dir = temp_dir("rc");
        write_min_config(&dir);
        let out = dir.join("out");
        fs::create_dir_all(&out).unwrap();
        assert!(matches!(
            build_rank_cache(&dir, &out, 2, 2, false, true),
            Err(PrepareError::Mismatch { .. })
        ));
        fs::write(out.join("rank0of2-0123456789abcdef0123.bin"), b"x").unwrap();
        assert!(matches!(
            build_rank_cache(&dir, &out, 0, 2, false, true),
            Err(PrepareError::AlreadyHolds(_))
        ));
        let _ = fs::remove_dir_all(&dir);
    }
}
