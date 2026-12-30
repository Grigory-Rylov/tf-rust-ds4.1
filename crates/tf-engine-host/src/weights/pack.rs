//! A DeepSeek-V4.1 pack folder by its safetensors headers alone, read with pread and no mmap.
//! Mirrors the header-only host parts of `pack.zig`.

use std::collections::HashMap;
use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::Arc;

use tf_json::Value;
use tf_safetensors::{header_size, parse_header, DType, Header, SafetensorsError, MAX_RANK};

use crate::exl3_layout::{from_marker, Codebook, Group};

#[derive(thiserror::Error, Clone, Debug, PartialEq, Eq)]
pub enum PackError {
    #[error("BadSafetensors")]
    BadSafetensors,
    #[error("OverlappingTensors")]
    OverlappingTensors,
    #[error("UnsupportedDType")]
    UnsupportedDType,
    #[error("RankTooHigh")]
    RankTooHigh,
    #[error("NoSafetensors")]
    NoSafetensors,
    #[error("BadIndex")]
    BadIndex,
    #[error("DuplicateTensor")]
    DuplicateTensor,
    #[error("MissingTensor")]
    MissingTensor,
    #[error("BadMarker")]
    BadMarker,
    #[error("BadTrellis")]
    BadTrellis,
    #[error("UnknownCodebookMarker")]
    UnknownCodebookMarker,
    #[error("InvalidEngramTable")]
    InvalidEngramTable,
    #[error("BadSpan")]
    BadSpan,
    #[error("HeaderOnlyPack")]
    HeaderOnlyPack,
    #[error("{0}")]
    Json(String),
    #[error("{0}")]
    Io(String),
}

impl From<SafetensorsError> for PackError {
    fn from(e: SafetensorsError) -> Self {
        match e {
            SafetensorsError::BadSafetensors => PackError::BadSafetensors,
            SafetensorsError::UnsupportedDType => PackError::UnsupportedDType,
            SafetensorsError::RankTooHigh => PackError::RankTooHigh,
            SafetensorsError::OverlappingTensors => PackError::OverlappingTensors,
            SafetensorsError::Json(s) => PackError::Json(s),
            SafetensorsError::Io(s) => PackError::Io(s),
        }
    }
}

/// One stored tensor: its shard, dtype, shape and where its bytes start in that file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Info {
    pub file: u32,
    pub dtype: DType,
    pub rank: u8,
    pub shape: [usize; MAX_RANK],
    /// absolute byte offset of the first byte in the shard file
    pub start: u64,
    pub nbytes: u64,
}

/// A run-strided byte span inside a tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub offset: u64,
    pub len: u64,
    pub stride: u64,
    pub count: u64,
}

impl Span {
    pub fn bytes(self) -> u64 {
        self.len * self.count
    }

    /// The `i`th run's start.
    pub fn at(self, i: u64) -> u64 {
        self.offset + i * self.stride
    }
}

impl Info {
    pub fn dims(&self) -> &[usize] {
        &self.shape[..self.rank as usize]
    }

    pub fn is(&self, dtype: DType, shape: &[usize]) -> bool {
        self.dtype == dtype && self.rank as usize == shape.len() && self.dims() == shape
    }
}

#[derive(Clone, Debug, Default)]
pub struct Pack {
    /// the folder, else "" for header-only packs (tests, header dumps)
    pub dir: String,
    /// shards the index lists that the folder does not hold
    pub missing: u32,
    pub files: Vec<String>,
    handles: Vec<Arc<File>>,
    names: Vec<(String, Info)>,
    by_name: HashMap<String, usize>,
    /// the index's weight map (name -> shard); when set, names another shard owns are skipped
    pub owner: HashMap<String, String>,
}

impl Pack {
    pub fn new() -> Self {
        Self::default()
    }

    /// Every shard's header in `dir`: the index's weight map if present, else every *.safetensors file.
    pub fn open(dir: &str) -> Result<Pack, PackError> {
        let mut p = Pack {
            dir: dir.to_string(),
            ..Pack::default()
        };
        let index = Path::new(dir).join("model.safetensors.index.json");
        let mut shards: Vec<String> = Vec::new();
        match fs::read(&index) {
            Ok(text) => {
                p.use_index(&text)?;
                for f in p.owner.values() {
                    if !shards.iter().any(|s| s == f) {
                        shards.push(f.clone());
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                let entries = fs::read_dir(dir).map_err(|e| PackError::Io(e.to_string()))?;
                for entry in entries {
                    let entry = entry.map_err(|e| PackError::Io(e.to_string()))?;
                    let name = entry.file_name().to_string_lossy().into_owned();
                    if name.ends_with(".safetensors") {
                        shards.push(name);
                    }
                }
            }
            Err(e) => return Err(PackError::Io(e.to_string())),
        }
        if shards.is_empty() {
            return Err(PackError::NoSafetensors);
        }
        shards.sort();
        for name in shards {
            let path = Path::new(dir).join(&name);
            let file = match File::open(&path) {
                Ok(f) => f,
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    p.missing += 1;
                    continue;
                }
                Err(e) => return Err(PackError::Io(e.to_string())),
            };
            p.read_file_header(&name, file)?;
        }
        Ok(p)
    }

    fn read_file_header(&mut self, name: &str, file: File) -> Result<(), PackError> {
        let mut head = [0u8; 8];
        file.read_exact_at(&mut head, 0)
            .map_err(|_| PackError::BadSafetensors)?;
        let len = file
            .metadata()
            .map_err(|e| PackError::Io(e.to_string()))?
            .len();
        let n = header_size(u64::from_le_bytes(head), len)?;
        let mut json = vec![0u8; n];
        file.read_exact_at(&mut json, 8)
            .map_err(|_| PackError::BadSafetensors)?;
        self.add_header(name, &json, len - 8 - n as u64)?;
        self.handles.push(Arc::new(file));
        Ok(())
    }

    /// model.safetensors.index.json's weight map, before any header is added.
    pub fn use_index(&mut self, json: &[u8]) -> Result<(), PackError> {
        let parsed = tf_json::parse(json).map_err(PackError::Json)?;
        let Value::Object(root) = parsed else {
            return Err(PackError::BadIndex);
        };
        let Some(Value::Object(map)) = root.get(b"weight_map") else {
            return Err(PackError::BadIndex);
        };
        if !self.files.is_empty() || !self.owner.is_empty() || map.is_empty() {
            return Err(PackError::BadIndex);
        }
        for (_key, value) in map.iter() {
            let Value::String(file) = value else {
                return Err(PackError::BadIndex);
            };
            let file = std::str::from_utf8(file).map_err(|_| PackError::BadIndex)?;
            if file.is_empty()
                || file.contains('/')
                || file.contains('\\')
                || file == "."
                || file == ".."
            {
                return Err(PackError::BadIndex);
            }
        }
        let mut entries = Vec::with_capacity(map.len());
        for (key, value) in map.iter() {
            let Value::String(file) = value else {
                return Err(PackError::BadIndex);
            };
            let key = std::str::from_utf8(key).map_err(|_| PackError::BadIndex)?;
            let file = std::str::from_utf8(file).map_err(|_| PackError::BadIndex)?;
            entries.push((key.to_string(), file.to_string()));
        }
        for (k, v) in entries {
            self.owner.insert(k, v);
        }
        Ok(())
    }

    /// A shard's header JSON (`data_len` bytes follow; `u64::MAX` for dumps); a name already indexed is refused.
    pub fn add_header(
        &mut self,
        file_name: &str,
        json: &[u8],
        data_len: u64,
    ) -> Result<(), PackError> {
        let id = u32::try_from(self.files.len()).map_err(|_| PackError::BadSafetensors)?;
        let data_len = usize::try_from(data_len).map_err(|_| PackError::BadSafetensors)?;
        let header: Header = parse_header(json, data_len)?;
        let header_base = 8u64
            .checked_add(json.len() as u64)
            .ok_or(PackError::BadSafetensors)?;
        for (key, entry) in header.iter() {
            let key = std::str::from_utf8(key).map_err(|_| PackError::BadSafetensors)?;
            if !self.owner.is_empty() {
                let Some(owner) = self.owner.get(key) else {
                    continue;
                };
                if owner != file_name {
                    continue;
                }
            }
            if self.has(key) {
                return Err(PackError::DuplicateTensor);
            }
            header_base
                .checked_add(entry.begin as u64)
                .ok_or(PackError::BadSafetensors)?;
        }
        self.files.push(file_name.to_string());
        for (key, entry) in header.iter() {
            let key = std::str::from_utf8(key).map_err(|_| PackError::BadSafetensors)?;
            if !self.owner.is_empty() {
                let Some(owner) = self.owner.get(key) else {
                    continue;
                };
                if owner != file_name {
                    continue;
                }
            }
            if self.has(key) {
                return Err(PackError::DuplicateTensor);
            }
            let start = header_base + entry.begin as u64;
            let i = self.names.len();
            self.by_name.insert(key.to_string(), i);
            self.names.push((
                key.to_string(),
                Info {
                    file: id,
                    dtype: entry.dtype,
                    rank: entry.rank,
                    shape: entry.shape,
                    start,
                    nbytes: (entry.end - entry.begin) as u64,
                },
            ));
        }
        Ok(())
    }

    /// A header dump (the 8-byte length, then the JSON; nothing after) as shard `file_name`.
    pub fn add_header_dump(&mut self, file_name: &str, bytes: &[u8]) -> Result<(), PackError> {
        if bytes.len() < 8 {
            return Err(PackError::BadSafetensors);
        }
        let n = u64::from_le_bytes(bytes[..8].try_into().unwrap());
        if n > (bytes.len() - 8) as u64 {
            return Err(PackError::BadSafetensors);
        }
        let n = n as usize;
        self.add_header(file_name, &bytes[8..8 + n], u64::MAX)
    }

    pub fn get(&self, name: &str) -> Option<Info> {
        self.by_name.get(name).map(|&i| self.names[i].1)
    }

    pub fn has(&self, name: &str) -> bool {
        self.by_name.contains_key(name)
    }

    /// The stored tensors in header order, with their info.
    pub fn entries(&self) -> impl Iterator<Item = (&str, Info)> + '_ {
        self.names.iter().map(|(n, info)| (n.as_str(), *info))
    }

    pub fn names_len(&self) -> usize {
        self.names.len()
    }

    pub fn set_dir(&mut self, dir: String) {
        self.dir = dir;
    }

    pub fn push_file_name(&mut self, name: String) {
        self.files.push(name);
    }

    pub fn push_handle_file(&mut self, name: String, file: File) {
        self.files.push(name);
        self.handles.push(Arc::new(file));
    }

    pub fn push_named(&mut self, name: String, info: Info) -> Result<(), PackError> {
        if self.by_name.contains_key(&name) {
            return Err(PackError::DuplicateTensor);
        }
        let i = self.names.len();
        self.by_name.insert(name.clone(), i);
        self.names.push((name, info));
        Ok(())
    }

    pub fn handle(&self, i: usize) -> Option<&File> {
        self.handles.get(i).map(|f| f.as_ref())
    }

    pub fn handles_len(&self) -> usize {
        self.handles.len()
    }

    pub fn set_dtype(&mut self, name: &str, dtype: DType) -> bool {
        let Some(&i) = self.by_name.get(name) else {
            return false;
        };
        self.names[i].1.dtype = dtype;
        true
    }

    pub fn remove_name(&mut self, name: &str) -> Option<Info> {
        let i = self.by_name.remove(name)?;
        let (_, info) = self.names.swap_remove(i);
        if i < self.names.len() {
            let moved = self.names[i].0.clone();
            self.by_name.insert(moved, i);
        }
        Some(info)
    }

    /// A required tensor; a missing name is refused.
    pub fn need(&self, name: &str) -> Result<Info, PackError> {
        self.get(name).ok_or(PackError::MissingTensor)
    }

    /// The group's marker tensor name (mul1 or mcg) if it has one; its value picks the codebook at load time.
    pub fn marker(&self, prefix: &str) -> Result<Option<String>, PackError> {
        let mut found: Option<String> = None;
        for m in ["mul1", "mcg"] {
            let name = format!("{prefix}.{m}");
            if let Some(info) = self.get(&name) {
                if found.is_some() {
                    return Err(PackError::BadMarker);
                }
                if !info.is(DType::I32, &[]) || info.nbytes != 4 {
                    return Err(PackError::BadMarker);
                }
                found = Some(name);
            }
        }
        Ok(found)
    }

    /// The release's block-scale tensor of a prefix, when it has one; its shape says how the weights are scaled.
    pub fn scale(&self, prefix: &str) -> Option<Info> {
        self.get(&format!("{prefix}.scale"))
    }

    /// The codebook a group's trellis decodes with: its marker's value at load, else the 3-instruction default.
    pub fn codebook(&self, prefix: &str) -> Result<Codebook, PackError> {
        let marker_name = self.marker(prefix)?;
        if let Some(t) = self.get(&format!("{prefix}.trellis")) {
            let g = Group::from_shape(t.dims()).map_err(|_| PackError::BadTrellis)?;
            if g.k2() % 2 != 0
                && !matches!(&marker_name, Some(n) if n.ends_with(".mul1"))
            {
                return Err(PackError::BadMarker);
            }
        }
        let Some(name) = marker_name else {
            return Ok(Codebook::Inst3);
        };
        let info = self.get(&name).ok_or(PackError::BadMarker)?;
        if info.nbytes < 4 {
            return Err(PackError::BadMarker);
        }
        let mut v = [0u8; 4];
        self.read(
            info,
            Span {
                offset: 0,
                len: 4,
                stride: 0,
                count: 1,
            },
            &mut v,
        )?;
        from_marker(u32::from_le_bytes(v)).map_err(|_| PackError::UnknownCodebookMarker)
    }

    /// `span` of tensor `info`'s bytes into `out` (span.bytes() long), run by run.
    pub fn read(&self, info: Info, span: Span, out: &mut [u8]) -> Result<(), PackError> {
        let bytes = span.len.checked_mul(span.count).ok_or(PackError::BadSpan)?;
        if out.len() as u64 != bytes {
            return Err(PackError::BadSpan);
        }
        let last = span
            .count
            .saturating_sub(1)
            .checked_mul(span.stride)
            .ok_or(PackError::BadSpan)?;
        let tail = span.offset.checked_add(last).ok_or(PackError::BadSpan)?;
        let end = tail.checked_add(span.len).ok_or(PackError::BadSpan)?;
        if span.count > 0 && end > info.nbytes {
            return Err(PackError::BadSpan);
        }
        info.start.checked_add(end).ok_or(PackError::BadSpan)?;
        if bytes == 0 {
            return Ok(());
        }
        if self.dir.is_empty() {
            return Err(PackError::HeaderOnlyPack);
        }
        let handle = match self.handles.get(info.file as usize) {
            Some(h) => h.clone(),
            None => {
                let name = self
                    .files
                    .get(info.file as usize)
                    .ok_or(PackError::HeaderOnlyPack)?;
                let path = Path::new(&self.dir).join(name);
                Arc::new(File::open(&path).map_err(|e| PackError::Io(e.to_string()))?)
            }
        };
        if span.count <= 1 {
            handle
                .read_exact_at(out, info.start + span.offset)
                .map_err(|_| PackError::BadSafetensors)?;
            return Ok(());
        }
        // a strided part (a column split): one read covering every run, then the runs gathered
        let first = span.at(0);
        let cover = (span.at(span.count - 1) + span.len - first) as usize;
        let mut tmp = vec![0u8; cover];
        handle
            .read_exact_at(&mut tmp, info.start + first)
            .map_err(|_| PackError::BadSafetensors)?;
        let len = span.len as usize;
        let stride = span.stride as usize;
        for i in 0..span.count as usize {
            out[i * len..i * len + len].copy_from_slice(&tmp[i * stride..i * stride + len]);
        }
        Ok(())
    }
}
