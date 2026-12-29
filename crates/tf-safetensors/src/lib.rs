//! safetensors: the JSON header's names, dtypes, shapes and byte ranges (every backend's index).
//! Mirrors the host header-index parts of `core/safetensors.zig`.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};

use tf_json::{Object, Value};

pub const MAX_HEADER_BYTES: u64 = 100_000_000;
pub const MAX_RANK: usize = 5;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    Bool,
    U8,
    I8,
    U16,
    I16,
    F16,
    Bf16,
    U32,
    I32,
    F32,
    U64,
    I64,
    F64,
    F8E4M3,
    F8E5M2,
    F8E8M0,
}

impl DType {
    pub fn size(self) -> usize {
        match self {
            DType::Bool | DType::U8 | DType::I8 | DType::F8E4M3 | DType::F8E5M2 | DType::F8E8M0 => 1,
            DType::U16 | DType::I16 | DType::F16 | DType::Bf16 => 2,
            DType::U32 | DType::I32 | DType::F32 => 4,
            DType::U64 | DType::I64 | DType::F64 => 8,
        }
    }

    pub fn parse(text: &[u8]) -> Option<DType> {
        Some(match text {
            b"BOOL" => DType::Bool,
            b"U8" => DType::U8,
            b"I8" => DType::I8,
            b"U16" => DType::U16,
            b"I16" => DType::I16,
            b"F16" => DType::F16,
            b"BF16" => DType::Bf16,
            b"U32" => DType::U32,
            b"I32" => DType::I32,
            b"F32" => DType::F32,
            b"U64" => DType::U64,
            b"I64" => DType::I64,
            b"F64" => DType::F64,
            b"F8_E4M3" => DType::F8E4M3,
            b"F8_E5M2" => DType::F8E5M2,
            b"F8_E8M0" => DType::F8E8M0,
            _ => return None,
        })
    }

    /// Lowercase JSON tag used by prepared manifests (`std.json` enum names).
    pub fn tag(self) -> &'static str {
        match self {
            DType::Bool => "bool",
            DType::U8 => "u8",
            DType::I8 => "i8",
            DType::U16 => "u16",
            DType::I16 => "i16",
            DType::F16 => "f16",
            DType::Bf16 => "bf16",
            DType::U32 => "u32",
            DType::I32 => "i32",
            DType::F32 => "f32",
            DType::U64 => "u64",
            DType::I64 => "i64",
            DType::F64 => "f64",
            DType::F8E4M3 => "f8_e4m3",
            DType::F8E5M2 => "f8_e5m2",
            DType::F8E8M0 => "f8_e8m0",
        }
    }

    pub fn from_tag(text: &[u8]) -> Option<DType> {
        Some(match text {
            b"bool" => DType::Bool,
            b"u8" => DType::U8,
            b"i8" => DType::I8,
            b"u16" => DType::U16,
            b"i16" => DType::I16,
            b"f16" => DType::F16,
            b"bf16" => DType::Bf16,
            b"u32" => DType::U32,
            b"i32" => DType::I32,
            b"f32" => DType::F32,
            b"u64" => DType::U64,
            b"i64" => DType::I64,
            b"f64" => DType::F64,
            b"f8_e4m3" => DType::F8E4M3,
            b"f8_e5m2" => DType::F8E5M2,
            b"f8_e8m0" => DType::F8E8M0,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            DType::Bool => "BOOL",
            DType::U8 => "U8",
            DType::I8 => "I8",
            DType::U16 => "U16",
            DType::I16 => "I16",
            DType::F16 => "F16",
            DType::Bf16 => "BF16",
            DType::U32 => "U32",
            DType::I32 => "I32",
            DType::F32 => "F32",
            DType::U64 => "U64",
            DType::I64 => "I64",
            DType::F64 => "F64",
            DType::F8E4M3 => "F8_E4M3",
            DType::F8E5M2 => "F8_E5M2",
            DType::F8E8M0 => "F8_E8M0",
        }
    }
}

#[derive(thiserror::Error, Clone, Debug, PartialEq, Eq)]
pub enum SafetensorsError {
    #[error("BadSafetensors")]
    BadSafetensors,
    #[error("UnsupportedDType")]
    UnsupportedDType,
    #[error("RankTooHigh")]
    RankTooHigh,
    #[error("OverlappingTensors")]
    OverlappingTensors,
    #[error("{0}")]
    Json(String),
    #[error("{0}")]
    Io(String),
}

pub fn header_size(header_len: u64, file_size: u64) -> Result<usize, SafetensorsError> {
    if file_size < 8 || header_len > MAX_HEADER_BYTES || header_len > file_size - 8 {
        return Err(SafetensorsError::BadSafetensors);
    }
    usize::try_from(header_len).map_err(|_| SafetensorsError::BadSafetensors)
}

/// A tensor's header entry: `begin` and `end` count from the data region's start (8 + the header's length).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub dtype: DType,
    pub rank: u8,
    pub shape: [usize; MAX_RANK],
    pub begin: usize,
    pub end: usize,
}

impl Entry {
    pub fn dim(&self, i: usize) -> usize {
        if i < self.rank as usize {
            self.shape[i]
        } else {
            1
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Header {
    entries: Vec<(Vec<u8>, Entry)>,
    index: HashMap<Vec<u8>, usize>,
}

impl Header {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            index: HashMap::new(),
        }
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn contains(&self, name: &[u8]) -> bool {
        self.index.contains_key(name)
    }

    pub fn get(&self, name: &[u8]) -> Option<&Entry> {
        self.index.get(name).map(|&i| &self.entries[i].1)
    }

    pub fn iter(&self) -> impl Iterator<Item = (&[u8], &Entry)> {
        self.entries.iter().map(|(n, e)| (n.as_slice(), e))
    }

    pub fn values(&self) -> impl Iterator<Item = &Entry> {
        self.entries.iter().map(|(_, e)| e)
    }

    pub fn insert(&mut self, name: Vec<u8>, entry: Entry) {
        if let Some(&i) = self.index.get(&name) {
            self.entries[i].1 = entry;
        } else {
            let i = self.entries.len();
            self.index.insert(name.clone(), i);
            self.entries.push((name, entry));
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Unsupported {
    Refuse,
    Omit,
}

#[derive(Clone, Copy, Debug)]
pub struct ParseOptions<'a> {
    pub prefixes: &'a [&'a str],
    pub unsupported: Unsupported,
}

impl Default for ParseOptions<'_> {
    fn default() -> Self {
        Self {
            prefixes: &[],
            unsupported: Unsupported::Refuse,
        }
    }
}

/// Header entries (names live in `arena`); an entry breaking the format, past `data_len` bytes or mis-sized is refused.
pub fn parse_header(json: &[u8], data_len: usize) -> Result<Header, SafetensorsError> {
    parse_header_options(json, data_len, ParseOptions::default())
}

/// Select one tensor namespace before interpreting shapes, so a text engine need not admit a vision tower's layouts.
pub fn parse_header_prefix(
    json: &[u8],
    data_len: usize,
    prefix: Option<&str>,
) -> Result<Header, SafetensorsError> {
    let prefixes: Vec<&str> = prefix.into_iter().collect();
    parse_header_options(
        json,
        data_len,
        ParseOptions {
            prefixes: &prefixes,
            unsupported: Unsupported::Refuse,
        },
    )
}

/// Select multiple namespaces in one header parse; an empty list admits every name.
pub fn parse_header_prefixes(
    json: &[u8],
    data_len: usize,
    prefixes: &[&str],
) -> Result<Header, SafetensorsError> {
    parse_header_options(
        json,
        data_len,
        ParseOptions {
            prefixes,
            unsupported: Unsupported::Refuse,
        },
    )
}

/// `parse_header_prefixes` with the unsupported layouts' refusal a choice; every entry kept is checked the same way.
pub fn parse_header_options(
    json: &[u8],
    data_len: usize,
    options: ParseOptions<'_>,
) -> Result<Header, SafetensorsError> {
    let object = parse_header_object(json)?;
    parse_entries(&object, data_len, options)
}

fn parse_header_object(json: &[u8]) -> Result<Object, SafetensorsError> {
    if json.len() as u64 > MAX_HEADER_BYTES {
        return Err(SafetensorsError::BadSafetensors);
    }
    let parsed = tf_json::parse(json).map_err(SafetensorsError::Json)?;
    match parsed {
        Value::Object(o) => Ok(o),
        _ => Err(SafetensorsError::BadSafetensors),
    }
}

fn parse_entries(
    object: &Object,
    data_len: usize,
    options: ParseOptions<'_>,
) -> Result<Header, SafetensorsError> {
    let mut out = Header::new();
    for (key, value) in object.iter() {
        if key == b"__metadata__" {
            continue;
        }
        if !options.prefixes.is_empty()
            && !options
                .prefixes
                .iter()
                .any(|p| key.starts_with(p.as_bytes()))
        {
            continue;
        }
        let Value::Object(o) = value else {
            return Err(SafetensorsError::BadSafetensors);
        };
        let dtype_text = field_str(o, "dtype")?;
        let Some(dtype) = DType::parse(dtype_text) else {
            if options.unsupported == Unsupported::Omit {
                continue;
            }
            return Err(SafetensorsError::UnsupportedDType);
        };
        let shape = field_list(o, "shape")?;
        if shape.len() > MAX_RANK {
            if options.unsupported == Unsupported::Omit {
                continue;
            }
            return Err(SafetensorsError::RankTooHigh);
        }
        let mut e = Entry {
            dtype,
            rank: shape.len() as u8,
            shape: [1; MAX_RANK],
            begin: 0,
            end: 0,
        };
        let mut n = dtype.size();
        for (i, d) in shape.iter().enumerate() {
            e.shape[i] = uint(d).ok_or(SafetensorsError::BadSafetensors)?;
            n = n
                .checked_mul(e.shape[i])
                .ok_or(SafetensorsError::BadSafetensors)?;
        }
        let offs = field_list(o, "data_offsets")?;
        if offs.len() != 2 {
            return Err(SafetensorsError::BadSafetensors);
        }
        e.begin = uint(&offs[0]).ok_or(SafetensorsError::BadSafetensors)?;
        e.end = uint(&offs[1]).ok_or(SafetensorsError::BadSafetensors)?;
        if e.end < e.begin || e.end - e.begin != n || e.end > data_len {
            return Err(SafetensorsError::BadSafetensors);
        }
        out.insert(key.to_vec(), e);
    }
    let mut ranges: Vec<Entry> = out.values().copied().collect();
    ranges.sort_by_key(|e| e.begin);
    let mut end = 0usize;
    for e in ranges {
        if e.begin == e.end {
            continue;
        }
        if e.begin < end {
            return Err(SafetensorsError::OverlappingTensors);
        }
        end = e.end;
    }
    Ok(out)
}

fn field_str<'a>(o: &'a Object, name: &str) -> Result<&'a [u8], SafetensorsError> {
    match o.get(name.as_bytes()) {
        Some(Value::String(s)) => Ok(s.as_slice()),
        _ => Err(SafetensorsError::BadSafetensors),
    }
}

fn field_list<'a>(o: &'a Object, name: &str) -> Result<&'a [Value], SafetensorsError> {
    match o.get(name.as_bytes()) {
        Some(Value::Array(a)) => Ok(a.as_slice()),
        _ => Err(SafetensorsError::BadSafetensors),
    }
}

/// A non-negative JSON integer, as `zig/src/cluster/checkpoint.zig` reads one; one past i64 arrives as a number string.
fn uint(v: &Value) -> Option<usize> {
    match v {
        Value::Int(bytes) | Value::NumberString(bytes) => {
            let text = std::str::from_utf8(bytes).ok()?;
            text.parse::<usize>().ok()
        }
        _ => None,
    }
}

/// One file's header read on its own: no mapping, and no tensor byte read or held.
#[derive(Clone, Debug)]
pub struct Metadata {
    pub names: Header,
    pub user_metadata: Option<Value>,
    pub data: usize,
    pub file_size: usize,
}

impl Metadata {
    pub fn read(path: &str) -> Result<Self, SafetensorsError> {
        let mut file = File::open(path).map_err(|e| SafetensorsError::Io(e.to_string()))?;
        let size = file
            .metadata()
            .map_err(|e| SafetensorsError::Io(e.to_string()))?
            .len();
        if size < 8 {
            return Err(SafetensorsError::BadSafetensors);
        }
        let mut prefix = [0u8; 8];
        file.read_exact(&mut prefix)
            .map_err(|_| SafetensorsError::BadSafetensors)?;
        let header_len = header_size(u64::from_le_bytes(prefix), size)?;
        let mut text = vec![0u8; header_len];
        file.read_exact(&mut text)
            .map_err(|_| SafetensorsError::BadSafetensors)?;
        let object = parse_header_object(&text)?;
        let data_len = usize::try_from(size - 8 - header_len as u64)
            .map_err(|_| SafetensorsError::BadSafetensors)?;
        let names = parse_entries(&object, data_len, ParseOptions::default())?;
        let after = file
            .metadata()
            .map_err(|e| SafetensorsError::Io(e.to_string()))?
            .len();
        if after != size {
            return Err(SafetensorsError::BadSafetensors);
        }
        let _ = file.seek(SeekFrom::Start(0));
        Ok(Self {
            names,
            user_metadata: object.get(b"__metadata__").cloned(),
            data: 8 + header_len,
            file_size: size as usize,
        })
    }
}
/// The crate's single error type.
pub type EngineError = SafetensorsError;

