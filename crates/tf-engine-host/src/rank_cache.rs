//! Per-rank weight cache: file name lookup, index footer and JSON rows.
//! Mirrors `rank_cache.zig` (DType, Entry, Index, parseIndex, open, find, writeRow, jsonString).

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use tf_json::Value;

pub const MAGIC: &[u8; 8] = b"TFDSRK01";
pub const MAX_RANK: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DType {
    Bf16,
    F16,
    F32,
    I16,
    I32,
    I64,
    U8,
    F8E4M3,
}

impl DType {
    pub fn size(self) -> usize {
        match self {
            DType::U8 | DType::F8E4M3 => 1,
            DType::Bf16 | DType::F16 | DType::I16 => 2,
            DType::F32 | DType::I32 => 4,
            DType::I64 => 8,
        }
    }

    pub fn parse(text: &str) -> Option<DType> {
        Some(match text {
            "bfloat16" => DType::Bf16,
            "float16" => DType::F16,
            "float32" => DType::F32,
            "int16" => DType::I16,
            "int32" => DType::I32,
            "int64" => DType::I64,
            "uint8" => DType::U8,
            "float8_e4m3fn" => DType::F8E4M3,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            DType::Bf16 => "bfloat16",
            DType::F16 => "float16",
            DType::F32 => "float32",
            DType::I16 => "int16",
            DType::I32 => "int32",
            DType::I64 => "int64",
            DType::U8 => "uint8",
            DType::F8E4M3 => "float8_e4m3fn",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Entry {
    pub dtype: DType,
    pub rank: u8,
    pub shape: [usize; MAX_RANK],
    pub offset: u64,
    pub bytes: u64,
}

impl Entry {
    pub fn dim(&self, i: usize) -> usize {
        if i < self.rank as usize {
            self.shape[i]
        } else {
            1
        }
    }

    pub fn numel(&self) -> usize {
        self.shape[..self.rank as usize].iter().product()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RankCacheError {
    BadRankCache,
    UnsupportedDType,
    NonAsciiKey,
    NoRankCache,
    SeveralRankCaches,
    Io,
}

impl std::fmt::Display for RankCacheError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            RankCacheError::BadRankCache => "bad rank cache file",
            RankCacheError::UnsupportedDType => "unsupported rank cache dtype",
            RankCacheError::NonAsciiKey => "non-ASCII rank cache key",
            RankCacheError::NoRankCache => "no rank cache file for this rank",
            RankCacheError::SeveralRankCaches => "several rank cache files for this rank",
            RankCacheError::Io => "rank cache I/O error",
        })
    }
}

impl std::error::Error for RankCacheError {}

#[derive(Clone, Debug)]
pub struct Index {
    entries: Vec<(String, Entry)>,
    index: HashMap<String, usize>,
    pub data_end: u64,
}

impl Index {
    pub fn get(&self, key: &str) -> Option<&Entry> {
        self.index.get(key).map(|&i| &self.entries[i].1)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|(k, _)| k.as_str())
    }

    pub fn entries(&self) -> &[(String, Entry)] {
        &self.entries
    }
}

fn uint(v: &Value) -> Option<u64> {
    match v {
        Value::Int(text) | Value::NumberString(text) => {
            std::str::from_utf8(text).ok()?.parse::<u64>().ok()
        }
        _ => None,
    }
}

/// The index JSON (a list of [key, dtype, shape, offset, bytes]); every entry must lie inside [0, data_end), in order.
pub fn parse_index(json: &[u8], data_end: u64) -> Result<Index, RankCacheError> {
    let value = tf_json::parse(json).map_err(|_| RankCacheError::BadRankCache)?;
    let rows = value.as_array().ok_or(RankCacheError::BadRankCache)?;
    let mut entries: Vec<(String, Entry)> = Vec::with_capacity(rows.len());
    let mut index: HashMap<String, usize> = HashMap::with_capacity(rows.len());
    let mut at: u64 = 0;
    for row in rows {
        let fields = row.as_array().ok_or(RankCacheError::BadRankCache)?;
        if fields.len() != 5 {
            return Err(RankCacheError::BadRankCache);
        }
        let key = fields[0].as_str().ok_or(RankCacheError::BadRankCache)?;
        let key = std::str::from_utf8(key).map_err(|_| RankCacheError::BadRankCache)?;
        let dtype_text = fields[1].as_str().ok_or(RankCacheError::BadRankCache)?;
        let dtype_text = std::str::from_utf8(dtype_text).map_err(|_| RankCacheError::BadRankCache)?;
        let shape_values = fields[2].as_array().ok_or(RankCacheError::BadRankCache)?;
        let dtype = DType::parse(dtype_text).ok_or(RankCacheError::UnsupportedDType)?;
        if shape_values.len() > MAX_RANK {
            return Err(RankCacheError::BadRankCache);
        }
        let mut entry = Entry {
            dtype,
            rank: shape_values.len() as u8,
            shape: [1; MAX_RANK],
            offset: uint(&fields[3]).ok_or(RankCacheError::BadRankCache)?,
            bytes: uint(&fields[4]).ok_or(RankCacheError::BadRankCache)?,
        };
        let mut n = dtype.size() as u64;
        for (i, dim) in shape_values.iter().enumerate() {
            let d = uint(dim).ok_or(RankCacheError::BadRankCache)?;
            entry.shape[i] = usize::try_from(d).map_err(|_| RankCacheError::BadRankCache)?;
            n = n
                .checked_mul(d)
                .ok_or(RankCacheError::BadRankCache)?;
        }
        if n != entry.bytes || entry.offset != at {
            return Err(RankCacheError::BadRankCache);
        }
        at = entry
            .offset
            .checked_add(entry.bytes)
            .ok_or(RankCacheError::BadRankCache)?;
        if at > data_end {
            return Err(RankCacheError::BadRankCache);
        }
        if index.contains_key(key) {
            return Err(RankCacheError::BadRankCache);
        }
        let position = entries.len();
        index.insert(key.to_string(), position);
        entries.push((key.to_string(), entry));
    }
    Ok(Index {
        entries,
        index,
        data_end,
    })
}

/// Parses a complete cache file (data, index JSON, little-endian offset, magic).
pub fn parse_file(bytes: &[u8]) -> Result<Index, RankCacheError> {
    if bytes.len() < 16 {
        return Err(RankCacheError::BadRankCache);
    }
    let tail = &bytes[bytes.len() - 16..];
    if &tail[8..] != MAGIC {
        return Err(RankCacheError::BadRankCache);
    }
    let at = u64::from_le_bytes(tail[..8].try_into().unwrap());
    let body_len = bytes.len() as u64 - 16;
    if at > body_len || body_len - at > 1 << 30 {
        return Err(RankCacheError::BadRankCache);
    }
    parse_index(&bytes[at as usize..bytes.len() - 16], at)
}

/// Reads a cache file's footer and index without loading the weight bytes.
pub fn open(path: &Path) -> Result<Index, RankCacheError> {
    let mut file = File::open(path).map_err(|_| RankCacheError::BadRankCache)?;
    let len = file
        .metadata()
        .map_err(|_| RankCacheError::BadRankCache)?
        .len();
    if len < 16 {
        return Err(RankCacheError::BadRankCache);
    }
    let mut tail = [0u8; 16];
    file.seek(SeekFrom::End(-16))
        .map_err(|_| RankCacheError::BadRankCache)?;
    file.read_exact(&mut tail)
        .map_err(|_| RankCacheError::BadRankCache)?;
    if &tail[8..] != MAGIC {
        return Err(RankCacheError::BadRankCache);
    }
    let at = u64::from_le_bytes(tail[..8].try_into().unwrap());
    let body_len = len - 16;
    if at > body_len || body_len - at > 1 << 30 {
        return Err(RankCacheError::BadRankCache);
    }
    let mut json = vec![0u8; (body_len - at) as usize];
    file.seek(SeekFrom::Start(at))
        .map_err(|_| RankCacheError::BadRankCache)?;
    file.read_exact(&mut json)
        .map_err(|_| RankCacheError::BadRankCache)?;
    parse_index(&json, at)
}

/// The file in `dir` for rank `rank` of `world` (`rank{r}of{w}-<key>.bin`).
pub fn find(dir: &Path, rank: u32, world: u32) -> Result<String, RankCacheError> {
    let prefix = format!("rank{rank}of{world}-");
    let read_dir = fs::read_dir(dir).map_err(|_| RankCacheError::NoRankCache)?;
    let mut found: Option<String> = None;
    for entry in read_dir {
        let entry = entry.map_err(|_| RankCacheError::Io)?;
        let file_type = entry.file_type().map_err(|_| RankCacheError::Io)?;
        if !file_type.is_file() {
            continue;
        }
        let name = entry.file_name();
        let Some(name) = name.to_str() else {
            continue;
        };
        if !name.starts_with(&prefix) || !name.ends_with(".bin") {
            continue;
        }
        if found.is_some() {
            return Err(RankCacheError::SeveralRankCaches);
        }
        found = Some(name.to_string());
    }
    found.ok_or(RankCacheError::NoRankCache)
}

fn json_string(out: &mut Vec<u8>, s: &[u8]) -> Result<(), RankCacheError> {
    out.push(b'"');
    for &ch in s {
        match ch {
            b'"' | b'\\' => {
                out.push(b'\\');
                out.push(ch);
            }
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\t' => out.extend_from_slice(b"\\t"),
            0x08 => out.extend_from_slice(b"\\b"),
            0x0c => out.extend_from_slice(b"\\f"),
            0x00..=0x07 | 0x0b | 0x0e..=0x1f | 0x7f => {
                out.extend_from_slice(format!("\\u{ch:04x}").as_bytes());
            }
            0x80..=0xff => return Err(RankCacheError::NonAsciiKey),
            _ => out.push(ch),
        }
    }
    out.push(b'"');
    Ok(())
}

/// One index row as `json.dumps([key, dtype, shape, offset, bytes])` writes it.
pub fn write_row(
    out: &mut Vec<u8>,
    key: &[u8],
    dtype: DType,
    shape: &[usize],
    offset: u64,
    bytes: u64,
) -> Result<(), RankCacheError> {
    out.push(b'[');
    json_string(out, key)?;
    out.extend_from_slice(b", \"");
    out.extend_from_slice(dtype.name().as_bytes());
    out.extend_from_slice(b"\", [");
    for (i, d) in shape.iter().enumerate() {
        if i > 0 {
            out.extend_from_slice(b", ");
        }
        out.extend_from_slice(d.to_string().as_bytes());
    }
    out.extend_from_slice(format!("], {offset}, {bytes}]").as_bytes());
    Ok(())
}

/// Builds the index list body (without the file footer) from rows, as `writeRow` joined by `, `.
pub fn write_index(rows: &[(Vec<u8>, DType, Vec<usize>, u64, u64)]) -> Result<Vec<u8>, RankCacheError> {
    let mut out = Vec::new();
    out.push(b'[');
    for (i, (key, dtype, shape, offset, bytes)) in rows.iter().enumerate() {
        if i > 0 {
            out.extend_from_slice(b", ");
        }
        write_row(&mut out, key, *dtype, shape, *offset, *bytes)?;
    }
    out.push(b']');
    Ok(out)
}

/// Formats a JSON string exactly as Python `json.dumps` does for ASCII keys.
pub fn quote_key(key: &[u8]) -> Result<Vec<u8>, RankCacheError> {
    let mut out = Vec::with_capacity(key.len() + 2);
    json_string(&mut out, key)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn dtype_names_round_trip_and_sizes_match() {
        for dtype in [
            DType::Bf16,
            DType::F16,
            DType::F32,
            DType::I16,
            DType::I32,
            DType::I64,
            DType::U8,
            DType::F8E4M3,
        ] {
            assert_eq!(DType::parse(dtype.name()), Some(dtype));
        }
        assert_eq!(DType::Bf16.size(), 2);
        assert_eq!(DType::F8E4M3.size(), 1);
        assert_eq!(DType::parse("complex64"), None);
    }

    #[test]
    fn index_rows_read_back_in_order_and_match_json_dumps() {
        let rows = vec![
            (b"embed.weight|None".to_vec(), DType::Bf16, vec![4, 8], 0, 64),
            (
                b"layers.0.attn.wq_b|(0, 16384)|None|tr".to_vec(),
                DType::I16,
                vec![2, 3, 48],
                64,
                576,
            ),
            (
                b"layers.0.attn.attn_sink|torch.float32".to_vec(),
                DType::F32,
                vec![64],
                640,
                256,
            ),
        ];
        let text = String::from_utf8(write_index(&rows).unwrap()).unwrap();
        assert_eq!(
            text,
            "[[\"embed.weight|None\", \"bfloat16\", [4, 8], 0, 64], [\"layers.0.attn.wq_b|(0, 16384)|None|tr\", \"int16\", [2, 3, 48], 64, 576], [\"layers.0.attn.attn_sink|torch.float32\", \"float32\", [64], 640, 256]]"
        );
        let ix = parse_index(text.as_bytes(), 896).unwrap();
        assert_eq!(ix.len(), 3);
        let tr = ix.get("layers.0.attn.wq_b|(0, 16384)|None|tr").unwrap();
        assert_eq!(tr.dtype, DType::I16);
        assert_eq!(tr.offset, 64);
        assert_eq!(tr.numel(), 288);
        assert_eq!(ix.data_end, 896);
        assert_eq!(ix.keys().next(), Some("embed.weight|None"));
        assert_eq!(quote_key(b"a\"b\\c\x01\x08\x7f").unwrap(), b"\"a\\\"b\\\\c\\u0001\\b\\u007f\"");
        assert_eq!(quote_key("caf\u{e9}".as_bytes()), Err(RankCacheError::NonAsciiKey));
    }

    #[test]
    fn bad_indexes_are_refused() {
        let bad = [
            "[[\"a\", \"float32\", [2], 0, 8], [\"b\", \"float32\", [2], 4, 8]]",
            "[[\"a\", \"float32\", [2], 0, 8], [\"b\", \"float32\", [2], 12, 8]]",
            "[[\"a\", \"float32\", [3], 0, 8]]",
            "[[\"a\", \"float32\", [2], 0, 8], [\"a\", \"float32\", [2], 8, 8]]",
            "[[\"a\", \"float32\", [8], 0, 32]]",
            "{\"a\": 1}",
        ];
        for json in bad {
            assert_eq!(
                parse_index(json.as_bytes(), 16).unwrap_err(),
                RankCacheError::BadRankCache,
                "{json}"
            );
        }
        assert_eq!(
            parse_index(b"[[\"a\", \"complex64\", [1], 0, 8]]", 16).unwrap_err(),
            RankCacheError::UnsupportedDType
        );
        assert_eq!(
            parse_index(b"[[\"a\", \"complex64\", 5, 0, 8]]", 16).unwrap_err(),
            RankCacheError::BadRankCache
        );
    }

    fn temp_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("tf-rank-cache-{tag}-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn rank_cache_files_are_found_and_footer_parsed() {
        let dir = temp_dir("find");
        let index = write_index(&[
            (b"a|None".to_vec(), DType::Bf16, vec![2], 0, 4),
            (b"b|None".to_vec(), DType::F32, vec![1], 4, 4),
        ])
        .unwrap();
        let mut file = vec![0u8; 8];
        file.extend_from_slice(&index);
        file.extend_from_slice(&8u64.to_le_bytes());
        file.extend_from_slice(MAGIC);
        let path = dir.join("rank1of2-0123456789abcdef0123.bin");
        fs::write(&path, &file).unwrap();
        fs::write(dir.join("rank0of2-ffffffffffffffffffff.bin"), {
            let mut empty = Vec::new();
            empty.extend_from_slice(&0u64.to_le_bytes());
            empty.extend_from_slice(MAGIC);
            empty
        })
        .unwrap();
        let name = find(&dir, 1, 2).unwrap();
        assert_eq!(name, "rank1of2-0123456789abcdef0123.bin");
        assert_eq!(find(&dir, 0, 4), Err(RankCacheError::NoRankCache));
        let ix = open(&path).unwrap();
        assert_eq!(ix.len(), 2);
        assert_eq!(ix.get("b|None").unwrap().offset, 4);
        assert_eq!(parse_file(&file).unwrap().data_end, 8);
        let _ = fs::remove_dir_all(&dir);
    }
}
