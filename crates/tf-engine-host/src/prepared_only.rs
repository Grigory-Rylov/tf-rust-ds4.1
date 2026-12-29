//! Self-describing prepared folders and checkpoint-free rank boot.
//! Mirrors `prepared_only.zig`.

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::Read;
use std::os::fd::FromRawFd;
use std::os::unix::fs::FileExt;
use std::path::Path;

use tf_config::{Config, ConfigError, Format};
use tf_json::{Object, Options, Value};
use tf_safetensors::{DType, SafetensorsError};

use crate::exl3_layout;
use crate::pack::{Info, Pack, PackError, Span};
use crate::prepared::{self, Cache, Key, PreparedError, VERSION};
use crate::prepared_geometry::{self as geometry, File as GeometryFile, GeometryError};
use crate::prepared_json::{self as json, PreparedJsonError};

#[derive(thiserror::Error, Clone, Debug, PartialEq, Eq)]
pub enum PreparedOnlyError {
    #[error("{0}")]
    Io(String),
    #[error("FileNotFound")]
    FileNotFound,
    #[error("StreamTooLong")]
    StreamTooLong,
    #[error("PreparedJsonTooLarge")]
    PreparedJsonTooLarge,
    #[error("PreparedJsonTooDeep")]
    PreparedJsonTooDeep,
    #[error("BadPreparedManifest")]
    BadPreparedManifest,
    #[error("InvalidPreparedKey")]
    InvalidPreparedKey,
    #[error("NoPreparedKey")]
    NoPreparedKey,
    #[error("AmbiguousPreparedKeys")]
    AmbiguousPreparedKeys,
    #[error("PreparedSettingsMismatch")]
    PreparedSettingsMismatch,
    #[error("PreparedSourcesMismatch")]
    PreparedSourcesMismatch,
    #[error("PreparedKeyMismatch")]
    PreparedKeyMismatch,
    #[error("PreparedEntryVerificationFailed")]
    PreparedEntryVerificationFailed,
    #[error("PreparedStageUnsupported")]
    PreparedStageUnsupported,
    #[error("PreparedDirectoryRequired")]
    PreparedDirectoryRequired,
    #[error("PreparedMarkerSnapshotFailed")]
    PreparedMarkerSnapshotFailed,
    #[error("PreparedPlatformUnsupported")]
    PreparedPlatformUnsupported,
    #[error("CheckpointIndexMismatch")]
    CheckpointIndexMismatch,
    #[error("HeaderOnlyPack")]
    HeaderOnlyPack,
    #[error("BadMarker")]
    BadMarker,
    #[error("InvalidEnvironment")]
    InvalidEnvironment,
    #[error("{0}")]
    Config(#[from] ConfigError),
    #[error("{0}")]
    Pack(#[from] PackError),
    #[error("{0}")]
    Prepared(PreparedError),
}

impl From<PreparedError> for PreparedOnlyError {
    fn from(e: PreparedError) -> Self {
        match e {
            PreparedError::PreparedEntryVerificationFailed => {
                PreparedOnlyError::PreparedEntryVerificationFailed
            }
            other => PreparedOnlyError::Prepared(other),
        }
    }
}

impl From<PreparedJsonError> for PreparedOnlyError {
    fn from(e: PreparedJsonError) -> Self {
        match e {
            PreparedJsonError::PreparedJsonTooLarge => PreparedOnlyError::PreparedJsonTooLarge,
            PreparedJsonError::PreparedJsonTooDeep => PreparedOnlyError::PreparedJsonTooDeep,
            PreparedJsonError::BadPreparedManifest => PreparedOnlyError::BadPreparedManifest,
        }
    }
}

impl From<GeometryError> for PreparedOnlyError {
    fn from(_: GeometryError) -> Self {
        PreparedOnlyError::BadPreparedManifest
    }
}impl From<SafetensorsError> for PreparedOnlyError {
    fn from(e: SafetensorsError) -> Self {
        PreparedOnlyError::Pack(PackError::from(e))
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub name: String,
    pub info: Info,
    pub marker: Option<u32>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Manifest {
    pub version: u32,
    pub image_version: u32,
    pub sources: [u8; 32],
    pub pack_digest: [u8; 32],
    pub key: Key,
    pub config_json: Vec<u8>,
    pub files: Vec<GeometryFile>,
    pub tensors: Vec<Tensor>,
}

pub fn enabled() -> Result<bool, PreparedOnlyError> {
    let cfg = tf_config::EngineConfig::from_process_env()
        .map_err(|_| PreparedOnlyError::InvalidEnvironment)?;
    Ok(cfg.prepared_only)
}

pub fn entry_failure(_tag: &str) -> PreparedError {
    PreparedError::PreparedEntryVerificationFailed
}

fn valid_hex(hex: &[u8]) -> bool {
    hex.len() == 64 && hex.iter().all(|c| c.is_ascii_hexdigit())
}

pub fn select(
    dir: &str,
    rank: u32,
    explicit: Option<&str>,
) -> Result<String, PreparedOnlyError> {
    if let Some(hex) = explicit {
        if !valid_hex(hex.as_bytes()) {
            return Err(PreparedOnlyError::InvalidPreparedKey);
        }
        let lower = hex.to_ascii_lowercase();
        return Ok(format!("{dir}/{lower}/rank{rank}"));
    }
    let parent = fs::read_dir(dir).map_err(|_| PreparedOnlyError::NoPreparedKey)?;
    let mut found: Option<String> = None;
    for entry in parent {
        let entry = entry.map_err(|e| PreparedOnlyError::Io(e.to_string()))?;
        let kind = entry
            .file_type()
            .map_err(|e| PreparedOnlyError::Io(e.to_string()))?;
        if !kind.is_dir() {
            continue;
        }
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if !valid_hex(name.as_bytes()) {
            continue;
        }
        let child = format!("{name}/rank{rank}");
        let child_path = Path::new(dir).join(&child);
        match fs::metadata(&child_path) {
            Ok(meta) if meta.is_dir() => {
                if found.is_some() {
                    return Err(PreparedOnlyError::AmbiguousPreparedKeys);
                }
                found = Some(format!("{dir}/{child}"));
            }
            Ok(_) => return Err(PreparedOnlyError::Io("not a directory".to_string())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
            Err(e) => return Err(PreparedOnlyError::Io(e.to_string())),
        }
    }
    found.ok_or(PreparedOnlyError::NoPreparedKey)
}

#[derive(Debug)]
pub struct Boot {
    pub manifest: Manifest,
    pub cfg: Config,
    pub pack: Pack,
    pub cache: Cache,
    pub owns_pack: bool,
    pub owns_cache: bool,
}

impl Boot {
    pub fn take_pack(&mut self) -> Pack {
        assert!(self.owns_pack);
        self.owns_pack = false;
        std::mem::take(&mut self.pack)
    }

    pub fn take_cache(&mut self) -> Cache {
        assert!(self.owns_cache);
        self.owns_cache = false;
        std::mem::take(&mut self.cache)
    }

    pub fn check(&self, key: &Key) -> Result<(), PreparedOnlyError> {
        let stored = &self.manifest.key;
        if stored.rank != key.rank
            || stored.world != key.world
            || stored.o_groups != key.o_groups
            || stored.dspark != key.dspark
            || stored.format != key.format
            || stored.image_bias != key.image_bias
            || stored.cuts != key.cuts
            || stored.blocks != key.blocks
        {
            return Err(PreparedOnlyError::PreparedSettingsMismatch);
        }
        Ok(())
    }
}

pub fn from_env(
    rank: u32,
    world: u32,
    staged: bool,
) -> Result<Option<Boot>, PreparedOnlyError> {
    if !enabled()? {
        return Ok(None);
    }
    if staged {
        return Err(PreparedOnlyError::PreparedStageUnsupported);
    }
    let cfg = tf_config::EngineConfig::from_process_env()
        .map_err(|_| PreparedOnlyError::InvalidEnvironment)?;
    let dir = cfg
        .prepared_dir
        .ok_or(PreparedOnlyError::PreparedDirectoryRequired)?
        .display()
        .to_string();
    Ok(Some(open(&dir, rank, world, cfg.prepared_key.as_deref())?))
}

fn map_io(e: std::io::Error) -> PreparedOnlyError {
    if e.kind() == std::io::ErrorKind::NotFound {
        PreparedOnlyError::FileNotFound
    } else {
        PreparedOnlyError::Io(e.to_string())
    }
}

fn read_limited(path: &Path, limit: usize) -> Result<Vec<u8>, PreparedOnlyError> {
    let meta = fs::metadata(path).map_err(map_io)?;
    if meta.len() > limit as u64 {
        return Err(PreparedOnlyError::StreamTooLong);
    }
    let file = File::open(path).map_err(map_io)?;
    let mut out = Vec::new();
    file.take(limit as u64 + 1)
        .read_to_end(&mut out)
        .map_err(map_io)?;
    if out.len() > limit {
        return Err(PreparedOnlyError::StreamTooLong);
    }
    Ok(out)
}

pub fn open(
    dir: &str,
    rank: u32,
    world: u32,
    explicit: Option<&str>,
) -> Result<Boot, PreparedOnlyError> {
    let root = select(dir, rank, explicit)?;
    let path = Path::new(&root).join("manifest.json");
    let bytes = read_limited(&path, json::MANIFEST_LIMIT)?;
    json::check(&bytes, json::MANIFEST_LIMIT)?;
    let m = parse_manifest(&bytes)?;
    if m.sources != prepared::sources_digest() {
        return Err(PreparedOnlyError::PreparedSourcesMismatch);
    }
    if m.version != 2
        || m.image_version != VERSION
        || m.files.is_empty()
        || m.files.len() > 4096
        || m.tensors.len() > (1 << 20)
        || m.key.blocks.len() > 128
    {
        return Err(PreparedOnlyError::BadPreparedManifest);
    }
    if m.key.rank != rank || m.key.world != world {
        return Err(PreparedOnlyError::PreparedSettingsMismatch);
    }
    json::check(&m.config_json, json::CONFIG_LIMIT)?;
    let cfg = Config::parse(&m.config_json)?;
    if m.key.o_groups != cfg.o_groups || m.key.format != cfg.format {
        return Err(PreparedOnlyError::BadPreparedManifest);
    }
    if m.key.blocks.len() > cfg.all_layers() as usize {
        return Err(PreparedOnlyError::BadPreparedManifest);
    }
    let mut seen = vec![false; cfg.all_layers() as usize];
    for &block in &m.key.blocks {
        if block >= cfg.all_layers() || seen[block as usize] {
            return Err(PreparedOnlyError::BadPreparedManifest);
        }
        seen[block as usize] = true;
    }
    let wanted = prepared::key_for(
        &cfg,
        rank,
        world,
        &m.key.blocks,
        m.key.dspark,
        m.key.image_bias,
    )?;
    if wanted.cuts != m.key.cuts {
        return Err(PreparedOnlyError::BadPreparedManifest);
    }
    let expected = Cache::open(dir, m.pack_digest, &m.key, false, true)?;
    if root != expected.root {
        return Err(PreparedOnlyError::PreparedKeyMismatch);
    }
    let mut pack = Pack::new();
    let markers = marker_bytes(&m.tensors)?;
    snapshot_markers(&mut pack, &markers)?;
    let mut file_names: HashSet<&str> = HashSet::new();
    for f in &m.files {
        geometry::file(f)?;
        if !file_names.insert(f.name.as_str()) {
            return Err(PreparedOnlyError::BadPreparedManifest);
        }
        pack.push_file_name(f.name.clone());
    }
    let mut infos = Vec::with_capacity(m.tensors.len());
    for t in &m.tensors {
        geometry::tensor(&cfg, &t.name, t.info, &m.files)?;
        if pack.has(&t.name) {
            return Err(PreparedOnlyError::BadPreparedManifest);
        }
        infos.push(t.info);
    }
    geometry::ranges(&infos)?;
    let mut marker_offset: u64 = 0;
    for (t, mut info) in m.tensors.iter().zip(infos) {
        info.file += 1;
        if t.marker.is_some() {
            info.file = 0;
            info.start = marker_offset;
            marker_offset += 4;
        }
        pack.push_named(t.name.clone(), info).map_err(|_| PreparedOnlyError::BadPreparedManifest)?;
    }
    let pack_digest = m.pack_digest;
    Ok(Boot {
        manifest: m,
        cfg,
        pack,
        cache: Cache {
            root,
            write: false,
            verify: true,
            only: true,
            pack_digest,
            stats: Default::default(),
        },
        owns_pack: true,
        owns_cache: true,
    })
}

pub fn write(c: &Cache, p: &Pack, key: &Key) -> Result<(), PreparedOnlyError> {
    if !c.write {
        return Ok(());
    }
    if p.missing != 0 {
        return Err(PreparedOnlyError::CheckpointIndexMismatch);
    }
    let config_path = Path::new(&p.dir).join("config.json");
    let config_json = read_limited(&config_path, json::CONFIG_LIMIT)?;
    json::check(&config_json, json::CONFIG_LIMIT)?;
    let _ = Config::parse(&config_json)?;
    let mut files = Vec::with_capacity(p.files.len());
    for (idx, name) in p.files.iter().enumerate() {
        if idx >= p.handles_len() {
            return Err(PreparedOnlyError::HeaderOnlyPack);
        }
        let handle = p.handle(idx).ok_or(PreparedOnlyError::HeaderOnlyPack)?;
        let mut header = [0u8; 8];
        match handle.read_exact_at(&mut header, 0) {
            Ok(()) => {}
            Err(e) if e.kind() == std::io::ErrorKind::UnexpectedEof => {
                return Err(PreparedOnlyError::BadPreparedManifest)
            }
            Err(e) => return Err(PreparedOnlyError::Io(e.to_string())),
        }
        let size = handle.metadata().map_err(map_io)?.len();
        let len = tf_safetensors::header_size(u64::from_le_bytes(header), size)?;
        files.push(GeometryFile {
            name: name.clone(),
            size,
            data_start: 8 + len as u64,
        });
    }
    let mut tensors = Vec::with_capacity(p.names_len());
    for (name, info) in p.entries() {
        let mut t = Tensor {
            name: name.to_string(),
            info,
            marker: None,
        };
        if name.ends_with(".mul1") || name.ends_with(".mcg") {
            if !info.is(DType::I32, &[]) || info.nbytes != 4 {
                return Err(PreparedOnlyError::BadMarker);
            }
            let mut value = [0u8; 4];
            p.read(
                info,
                Span {
                    offset: 0,
                    len: 4,
                    stride: 0,
                    count: 1,
                },
                &mut value,
            )?;
            t.marker = Some(u32::from_le_bytes(value));
        }
        tensors.push(t);
    }
    let m = Manifest {
        version: 2,
        image_version: VERSION,
        sources: prepared::sources_digest(),
        pack_digest: c.pack_digest,
        key: key.clone(),
        config_json,
        files,
        tensors,
    };
    let bytes = manifest_json(&m);
    json::check(&bytes, json::MANIFEST_LIMIT)?;
    let _markers = marker_bytes(&m.tensors)?;
    publish(c, "manifest.json", &bytes)
}

fn publish(c: &Cache, name: &str, bytes: &[u8]) -> Result<(), PreparedOnlyError> {
    let path = format!("{}/{name}", c.root);
    let tmp = format!("{path}.tmp");
    if let Err(e) = fs::write(&tmp, bytes) {
        let _ = fs::remove_file(&tmp);
        return Err(map_io(e));
    }
    if let Err(e) = fs::rename(&tmp, &path) {
        let _ = fs::remove_file(&tmp);
        return Err(map_io(e));
    }
    Ok(())
}

fn marker_bytes(tensors: &[Tensor]) -> Result<Vec<u8>, PreparedOnlyError> {
    let mut bytes = Vec::new();
    for t in tensors {
        let marker = t.name.ends_with(".mul1") || t.name.ends_with(".mcg");
        if marker != t.marker.is_some() {
            return Err(PreparedOnlyError::BadPreparedManifest);
        }
        if let Some(value) = t.marker {
            if t.info.rank != 0 || t.info.dtype != DType::I32 || t.info.nbytes != 4 {
                return Err(PreparedOnlyError::BadPreparedManifest);
            }
            exl3_layout::from_marker(value).map_err(|_| PreparedOnlyError::BadPreparedManifest)?;
            bytes.extend_from_slice(&value.to_le_bytes());
        }
    }
    Ok(bytes)
}

fn snapshot_markers(pack: &mut Pack, bytes: &[u8]) -> Result<(), PreparedOnlyError> {
    #[cfg(target_os = "linux")]
    {
        let fd = unsafe {
            libc::memfd_create(
                b"dsv41-markers\0".as_ptr() as *const libc::c_char,
                libc::MFD_CLOEXEC | libc::MFD_ALLOW_SEALING,
            )
        };
        if fd < 0 {
            return Err(PreparedOnlyError::PreparedMarkerSnapshotFailed);
        }
        let file = unsafe { File::from_raw_fd(fd) };
        if !bytes.is_empty() {
            file.write_all_at(bytes, 0)
                .map_err(|_| PreparedOnlyError::PreparedMarkerSnapshotFailed)?;
        }
        let seals =
            libc::F_SEAL_SEAL | libc::F_SEAL_SHRINK | libc::F_SEAL_GROW | libc::F_SEAL_WRITE;
        if unsafe { libc::fcntl(fd, libc::F_ADD_SEALS, seals) } != 0 {
            return Err(PreparedOnlyError::PreparedMarkerSnapshotFailed);
        }
        pack.push_handle_file(fd.to_string(), file);
        pack.set_dir("/proc/self/fd".to_string());
        Ok(())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (pack, bytes);
        Err(PreparedOnlyError::PreparedPlatformUnsupported)
    }
}

fn int(v: u64) -> Value {
    Value::Int(v.to_string().into_bytes())
}

fn object(entries: Vec<(&[u8], Value)>) -> Value {
    let mut o = Object::with_capacity(entries.len());
    for (k, v) in entries {
        o.insert(k.to_vec(), v);
    }
    Value::Object(o)
}

fn share_value(s: crate::partition::Share) -> Value {
    object(vec![
        (b"lo", int(s.lo as u64)),
        (b"len", int(s.len as u64)),
    ])
}

fn key_value(k: &Key) -> Value {
    let format: &[u8] = match k.format {
        Format::Exl3 => b"exl3",
        Format::ReleaseFp8 => b"release_fp8",
    };
    let cuts = match k.cuts {
        None => Value::Null,
        Some(c) => object(vec![
            (b"groups", share_value(c.groups)),
            (b"width", share_value(c.width)),
            (b"ids", share_value(c.ids)),
            (b"vocab", share_value(c.vocab)),
        ]),
    };
    object(vec![
        (b"rank", int(k.rank as u64)),
        (b"world", int(k.world as u64)),
        (b"o_groups", int(k.o_groups as u64)),
        (
            b"blocks",
            Value::Array(k.blocks.iter().map(|&b| int(b as u64)).collect()),
        ),
        (b"dspark", Value::Bool(k.dspark)),
        (b"format", Value::String(format.to_vec())),
        (b"cuts", cuts),
        (b"image_bias", Value::Bool(k.image_bias)),
    ])
}

fn info_value(i: &Info) -> Value {
    object(vec![
        (b"file", int(i.file as u64)),
        (b"dtype", Value::String(i.dtype.tag().as_bytes().to_vec())),
        (b"rank", int(i.rank as u64)),
        (
            b"shape",
            Value::Array(i.shape.iter().map(|&d| int(d as u64)).collect()),
        ),
        (b"start", int(i.start)),
        (b"nbytes", int(i.nbytes)),
    ])
}

pub fn manifest_to_value(m: &Manifest) -> Value {
    object(vec![
        (b"version", int(m.version as u64)),
        (b"image_version", int(m.image_version as u64)),
        (
            b"sources",
            Value::Array(m.sources.iter().map(|&b| int(b as u64)).collect()),
        ),
        (
            b"pack_digest",
            Value::Array(m.pack_digest.iter().map(|&b| int(b as u64)).collect()),
        ),
        (b"key", key_value(&m.key)),
        (b"config_json", Value::String(m.config_json.clone())),
        (
            b"files",
            Value::Array(
                m.files
                    .iter()
                    .map(|f| {
                        object(vec![
                            (b"name", Value::String(f.name.as_bytes().to_vec())),
                            (b"size", int(f.size)),
                            (b"data_start", int(f.data_start)),
                        ])
                    })
                    .collect(),
            ),
        ),
        (
            b"tensors",
            Value::Array(
                m.tensors
                    .iter()
                    .map(|t| {
                        object(vec![
                            (b"name", Value::String(t.name.as_bytes().to_vec())),
                            (b"info", info_value(&t.info)),
                            (
                                b"marker",
                                match t.marker {
                                    Some(v) => int(v as u64),
                                    None => Value::Null,
                                },
                            ),
                        ])
                    })
                    .collect(),
            ),
        ),
    ])
}

pub fn manifest_json(m: &Manifest) -> Vec<u8> {
    tf_json::stringify(
        &manifest_to_value(m),
        Options {
            ascii: true,
            compact: true,
        },
    )
}

fn field<'a>(o: &'a Object, key: &[u8]) -> Result<&'a Value, PreparedOnlyError> {
    o.get(key).ok_or(PreparedOnlyError::BadPreparedManifest)
}

fn as_object(v: &Value) -> Result<&Object, PreparedOnlyError> {
    v.as_object().ok_or(PreparedOnlyError::BadPreparedManifest)
}

fn as_array(v: &Value) -> Result<&[Value], PreparedOnlyError> {
    v.as_array().ok_or(PreparedOnlyError::BadPreparedManifest)
}

fn as_u64(v: &Value) -> Result<u64, PreparedOnlyError> {
    match v {
        Value::Int(t) => {
            let s = std::str::from_utf8(t).map_err(|_| PreparedOnlyError::BadPreparedManifest)?;
            if s.is_empty() || !s.bytes().all(|c| c.is_ascii_digit()) {
                return Err(PreparedOnlyError::BadPreparedManifest);
            }
            s.parse::<u64>()
                .map_err(|_| PreparedOnlyError::BadPreparedManifest)
        }
        _ => Err(PreparedOnlyError::BadPreparedManifest),
    }
}

fn as_u32(v: &Value) -> Result<u32, PreparedOnlyError> {
    u32::try_from(as_u64(v)?).map_err(|_| PreparedOnlyError::BadPreparedManifest)
}

fn as_u8(v: &Value) -> Result<u8, PreparedOnlyError> {
    u8::try_from(as_u64(v)?).map_err(|_| PreparedOnlyError::BadPreparedManifest)
}

fn as_usize(v: &Value) -> Result<usize, PreparedOnlyError> {
    usize::try_from(as_u64(v)?).map_err(|_| PreparedOnlyError::BadPreparedManifest)
}

fn as_bool(v: &Value) -> Result<bool, PreparedOnlyError> {
    v.as_bool().ok_or(PreparedOnlyError::BadPreparedManifest)
}

fn as_bytes(v: &Value) -> Result<&[u8], PreparedOnlyError> {
    v.as_str().ok_or(PreparedOnlyError::BadPreparedManifest)
}

fn as_string(v: &Value) -> Result<String, PreparedOnlyError> {
    let bytes = as_bytes(v)?;
    String::from_utf8(bytes.to_vec()).map_err(|_| PreparedOnlyError::BadPreparedManifest)
}

fn digest_array(v: &Value) -> Result<[u8; 32], PreparedOnlyError> {
    let arr = as_array(v)?;
    if arr.len() != 32 {
        return Err(PreparedOnlyError::BadPreparedManifest);
    }
    let mut out = [0u8; 32];
    for (i, item) in arr.iter().enumerate() {
        out[i] = as_u8(item)?;
    }
    Ok(out)
}

fn parse_share(v: &Value) -> Result<crate::partition::Share, PreparedOnlyError> {
    let o = as_object(v)?;
    Ok(crate::partition::Share {
        lo: as_u32(field(o, b"lo")?)?,
        len: as_u32(field(o, b"len")?)?,
    })
}

fn parse_key(v: &Value) -> Result<Key, PreparedOnlyError> {
    let o = as_object(v)?;
    let blocks = as_array(field(o, b"blocks")?)?
        .iter()
        .map(as_u32)
        .collect::<Result<Vec<_>, _>>()?;
    let format = match as_bytes(field(o, b"format")?)? {
        b"exl3" => Format::Exl3,
        b"release_fp8" => Format::ReleaseFp8,
        _ => return Err(PreparedOnlyError::BadPreparedManifest),
    };
    let cuts = match field(o, b"cuts")? {
        Value::Null => None,
        cv => {
            let co = as_object(cv)?;
            Some(crate::release_shard::Cuts {
                groups: parse_share(field(co, b"groups")?)?,
                width: parse_share(field(co, b"width")?)?,
                ids: parse_share(field(co, b"ids")?)?,
                vocab: parse_share(field(co, b"vocab")?)?,
            })
        }
    };
    Ok(Key {
        rank: as_u32(field(o, b"rank")?)?,
        world: as_u32(field(o, b"world")?)?,
        o_groups: as_u32(field(o, b"o_groups")?)?,
        blocks,
        dspark: as_bool(field(o, b"dspark")?)?,
        format,
        cuts,
        image_bias: as_bool(field(o, b"image_bias")?)?,
    })
}

fn parse_info(v: &Value) -> Result<Info, PreparedOnlyError> {
    let o = as_object(v)?;
    let shape_arr = as_array(field(o, b"shape")?)?;
    if shape_arr.len() != tf_safetensors::MAX_RANK {
        return Err(PreparedOnlyError::BadPreparedManifest);
    }
    let mut shape = [1usize; tf_safetensors::MAX_RANK];
    for (i, item) in shape_arr.iter().enumerate() {
        shape[i] = as_usize(item)?;
    }
    let dtype_bytes = as_bytes(field(o, b"dtype")?)?;
    let dtype = DType::from_tag(dtype_bytes).ok_or(PreparedOnlyError::BadPreparedManifest)?;
    Ok(Info {
        file: as_u32(field(o, b"file")?)?,
        dtype,
        rank: as_u8(field(o, b"rank")?)?,
        shape,
        start: as_u64(field(o, b"start")?)?,
        nbytes: as_u64(field(o, b"nbytes")?)?,
    })
}

pub fn parse_manifest(bytes: &[u8]) -> Result<Manifest, PreparedOnlyError> {
    let parsed = tf_json::parse(bytes).map_err(|_| PreparedOnlyError::BadPreparedManifest)?;
    let top = as_object(&parsed)?;
    let version = as_u32(field(top, b"version")?)?;
    let image_version = as_u32(field(top, b"image_version")?)?;
    let sources = digest_array(field(top, b"sources")?)?;
    let pack_digest = digest_array(field(top, b"pack_digest")?)?;
    let key = parse_key(field(top, b"key")?)?;
    let config_json = as_bytes(field(top, b"config_json")?)?.to_vec();
    let mut files = Vec::new();
    for f in as_array(field(top, b"files")?)? {
        let fo = as_object(f)?;
        files.push(GeometryFile {
            name: as_string(field(fo, b"name")?)?,
            size: as_u64(field(fo, b"size")?)?,
            data_start: as_u64(field(fo, b"data_start")?)?,
        });
    }
    let mut tensors = Vec::new();
    for t in as_array(field(top, b"tensors")?)? {
        let to = as_object(t)?;
        let info = parse_info(field(to, b"info")?)?;
        let marker = match field(to, b"marker")? {
            Value::Null => None,
            v => Some(as_u32(v)?),
        };
        tensors.push(Tensor {
            name: as_string(field(to, b"name")?)?,
            info,
            marker,
        });
    }
    Ok(Manifest {
        version,
        image_version,
        sources,
        pack_digest,
        key,
        config_json,
        files,
        tensors,
    })
}
