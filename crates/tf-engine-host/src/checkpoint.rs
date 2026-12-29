//! A DeepSeek-V4.1 checkpoint's safetensors shards read by key: plain tensors and EXL3 parts (trellis, suh, svh)
//! with TP slicing and the f16 -> f32 widening the rank cache stores.
//! Mirrors `checkpoint.zig`.

use std::collections::HashMap;
use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::path::Path;

use tf_safetensors::{header_size, parse_header, DType as TfDType, MAX_RANK};

use crate::rank_cache::DType;

#[derive(thiserror::Error, Clone, Debug, PartialEq, Eq)]
pub enum CheckpointError {
    #[error("BadKey")]
    BadKey,
    #[error("BadSafetensors")]
    BadSafetensors,
    #[error("MissingTensor")]
    MissingTensor,
    #[error("UnsupportedDType")]
    UnsupportedDType,
    #[error("UnsupportedConversion")]
    UnsupportedConversion,
    #[error("BadSize")]
    BadSize,
    #[error("DuplicateTensor")]
    DuplicateTensor,
    #[error("Io")]
    Io,
}


impl From<tf_safetensors::SafetensorsError> for CheckpointError {
    fn from(e: tf_safetensors::SafetensorsError) -> Self {
        match e {
            tf_safetensors::SafetensorsError::UnsupportedDType => {
                CheckpointError::UnsupportedDType
            }
            _ => CheckpointError::BadSafetensors,
        }
    }
}

impl From<std::io::Error> for CheckpointError {
    fn from(_: std::io::Error) -> Self {
        CheckpointError::Io
    }
}

/// An EXL3 part: the trellis itself or its input / output signs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Tr,
    Suh,
    Svh,
}

impl Part {
    fn suffix(self) -> &'static str {
        match self {
            Part::Tr => "trellis",
            Part::Suh => "suh",
            Part::Svh => "svh",
        }
    }

    fn parse(text: &str) -> Option<Part> {
        match text {
            "tr" => Some(Part::Tr),
            "suh" => Some(Part::Suh),
            "svh" => Some(Part::Svh),
            _ => None,
        }
    }
}

/// A parsed loader key: plain `name|dtype` or EXL3 `prefix|cols|rows|part`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Key<'a> {
    pub name: &'a str,
    pub dtype: Option<DType>,
    pub cols: Option<[usize; 2]>,
    pub rows: Option<[usize; 2]>,
    pub part: Option<Part>,
}

fn parse_usize(text: &str) -> Result<usize, CheckpointError> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return Err(CheckpointError::BadKey);
    }
    text.parse::<usize>().map_err(|_| CheckpointError::BadKey)
}

fn parse_range(text: &str) -> Result<Option<[usize; 2]>, CheckpointError> {
    if text == "None" {
        return Ok(None);
    }
    if text.len() < 5 || !text.starts_with('(') || !text.ends_with(')') {
        return Err(CheckpointError::BadKey);
    }
    let inner = &text[1..text.len() - 1];
    let parts: Vec<&str> = inner.split(", ").collect();
    if parts.len() != 2 {
        return Err(CheckpointError::BadKey);
    }
    let a = parse_usize(parts[0])?;
    let b = parse_usize(parts[1])?;
    if b < a {
        return Err(CheckpointError::BadKey);
    }
    Ok(Some([a, b]))
}

impl<'a> Key<'a> {
    pub fn parse(text: &'a str) -> Result<Key<'a>, CheckpointError> {
        let fields: Vec<&str> = text.split('|').collect();
        match fields.len() {
            2 => {
                if fields[0].is_empty() {
                    return Err(CheckpointError::BadKey);
                }
                let dtype = match fields[1] {
                    "None" => None,
                    "torch.float32" => Some(DType::F32),
                    "torch.float16" => Some(DType::F16),
                    _ => return Err(CheckpointError::BadKey),
                };
                Ok(Key {
                    name: fields[0],
                    dtype,
                    cols: None,
                    rows: None,
                    part: None,
                })
            }
            4 => {
                if fields[0].is_empty() {
                    return Err(CheckpointError::BadKey);
                }
                let cols = parse_range(fields[1])?;
                let rows = parse_range(fields[2])?;
                let part = Part::parse(fields[3]).ok_or(CheckpointError::BadKey)?;
                Ok(Key {
                    name: fields[0],
                    dtype: None,
                    cols,
                    rows,
                    part: Some(part),
                })
            }
            _ => Err(CheckpointError::BadKey),
        }
    }
}

/// A tensor's dtype, rank, shape and byte length as the loader sees it (after the key's slice).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Slice {
    pub dtype: DType,
    pub rank: u8,
    pub shape: [usize; MAX_RANK],
    pub bytes: usize,
}

/// One stored tensor: its shard, absolute file offset, length and safetensors header entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TensorRef {
    pub file: usize,
    pub offset: u64,
    pub len: usize,
    pub dtype: TfDType,
    pub rank: u8,
    pub shape: [usize; MAX_RANK],
}

/// The stored bytes of a key's tensor in its shard.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Span {
    pub file: usize,
    pub offset: u64,
    pub len: usize,
}

/// Every shard's tensor headers, with the files kept open for positional reads.
pub struct Shards {
    files: Vec<File>,
    tensors: HashMap<String, TensorRef>,
}

impl Shards {
    /// Opens every `*.safetensors` in `dir` sorted by name and indexes its header entries.
    pub fn open(dir: impl AsRef<Path>) -> Result<Shards, CheckpointError> {
        let mut names: Vec<String> = Vec::new();
        for entry in fs::read_dir(dir.as_ref()).map_err(|_| CheckpointError::Io)? {
            let entry = entry.map_err(|_| CheckpointError::Io)?;
            let name = entry.file_name().to_string_lossy().into_owned();
            if name.ends_with(".safetensors") {
                names.push(name);
            }
        }
        names.sort();
        let mut shards = Shards {
            files: Vec::with_capacity(names.len()),
            tensors: HashMap::new(),
        };
        for name in names {
            let path = dir.as_ref().join(&name);
            let file = File::open(&path).map_err(|_| CheckpointError::Io)?;
            shards.add_file(file)?;
        }
        Ok(shards)
    }

    fn add_file(&mut self, file: File) -> Result<(), CheckpointError> {
        let mut head = [0u8; 8];
        file.read_exact_at(&mut head, 0)
            .map_err(|_| CheckpointError::BadSafetensors)?;
        let file_len = file
            .metadata()
            .map_err(|_| CheckpointError::Io)?
            .len();
        let header_len = header_size(u64::from_le_bytes(head), file_len)?;
        let mut json = vec![0u8; header_len];
        file.read_exact_at(&mut json, 8)
            .map_err(|_| CheckpointError::BadSafetensors)?;
        let data_len = file_len - 8 - header_len as u64;
        let header = parse_header(&json, data_len as usize)?;
        let base = 8u64 + header_len as u64;
        let file_index = self.files.len();
        for (name, entry) in header.iter() {
            let name = std::str::from_utf8(name)
                .map_err(|_| CheckpointError::BadSafetensors)?
                .to_string();
            let tensor = TensorRef {
                file: file_index,
                offset: base + entry.begin as u64,
                len: entry.end - entry.begin,
                dtype: entry.dtype,
                rank: entry.rank,
                shape: entry.shape,
            };
            if self.tensors.insert(name, tensor).is_some() {
                return Err(CheckpointError::DuplicateTensor);
            }
        }
        self.files.push(file);
        Ok(())
    }

    /// Closes every shard and forgets their tensors.
    pub fn close(&mut self) {
        self.files.clear();
        self.tensors.clear();
    }

    /// Reads `sp`'s bytes whole into `out` (its length must equal `sp.len`), for `read_from`'s whole-tensor path.
    pub fn read_span(&self, sp: Span, out: &mut [u8]) -> Result<(), CheckpointError> {
        if out.len() != sp.len {
            return Err(CheckpointError::BadSize);
        }
        self.files[sp.file]
            .read_exact_at(out, sp.offset)
            .map_err(|_| CheckpointError::BadSize)
    }

    pub fn get(&self, name: &str) -> Option<TensorRef> {
        self.tensors.get(name).copied()
    }
}

fn rc_dtype(dtype: TfDType) -> Result<DType, CheckpointError> {
    Ok(match dtype {
        TfDType::U8 => DType::U8,
        TfDType::I16 => DType::I16,
        TfDType::F16 => DType::F16,
        TfDType::Bf16 => DType::Bf16,
        TfDType::I32 => DType::I32,
        TfDType::F32 => DType::F32,
        TfDType::I64 => DType::I64,
        _ => return Err(CheckpointError::UnsupportedDType),
    })
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Spec {
    Plain,
    Tr {
        k0: usize,
        k1: usize,
        n0: usize,
        n1: usize,
    },
    Suh {
        off: usize,
        len: usize,
    },
    Svh {
        off: usize,
        len: usize,
    },
}

fn resolve(sh: &Shards, key: &Key<'_>) -> Result<(TensorRef, Slice, Spec), CheckpointError> {
    let tensor_name = match key.part {
        None => key.name.to_string(),
        Some(part) => format!("{}.{}", key.name, part.suffix()),
    };
    let r = sh
        .get(&tensor_name)
        .ok_or(CheckpointError::MissingTensor)?;
    let stored = rc_dtype(r.dtype)?;
    let mut shape = [1usize; MAX_RANK];
    let rank;
    let dtype;
    let spec;
    match key.part {
        None => {
            rank = r.rank as usize;
            if rank > MAX_RANK {
                return Err(CheckpointError::BadSize);
            }
            for (i, slot) in shape.iter_mut().take(rank).enumerate() {
                *slot = r.shape[i];
            }
            dtype = key.dtype.unwrap_or(stored);
            spec = Spec::Plain;
        }
        Some(Part::Tr) => {
            if r.rank != 3 {
                return Err(CheckpointError::BadKey);
            }
            let (kt, nt, w16) = (r.shape[0], r.shape[1], r.shape[2]);
            let (k0, k1) = match key.rows {
                Some(rows) => {
                    if rows[0] % 16 != 0 || rows[1] % 16 != 0 {
                        return Err(CheckpointError::BadKey);
                    }
                    let (a, b) = (rows[0] / 16, rows[1] / 16);
                    if b > kt {
                        return Err(CheckpointError::BadKey);
                    }
                    (a, b)
                }
                None => (0, kt),
            };
            let (n0, n1) = match key.cols {
                Some(cols) => {
                    if cols[0] % 16 != 0 || cols[1] % 16 != 0 {
                        return Err(CheckpointError::BadKey);
                    }
                    let (a, b) = (cols[0] / 16, cols[1] / 16);
                    if b > nt {
                        return Err(CheckpointError::BadKey);
                    }
                    (a, b)
                }
                None => (0, nt),
            };
            if k1 < k0 || n1 < n0 {
                return Err(CheckpointError::BadKey);
            }
            shape[0] = k1 - k0;
            shape[1] = n1 - n0;
            shape[2] = w16;
            rank = 3;
            dtype = stored;
            spec = Spec::Tr { k0, k1, n0, n1 };
        }
        Some(Part::Suh) => {
            if r.rank != 1 {
                return Err(CheckpointError::BadKey);
            }
            let total = r.shape[0];
            let (off, len) = match key.rows {
                Some(rows) => {
                    if rows[1] > total {
                        return Err(CheckpointError::BadKey);
                    }
                    (rows[0], rows[1] - rows[0])
                }
                None => (0, total),
            };
            shape[0] = len;
            rank = 1;
            dtype = stored;
            spec = Spec::Suh { off, len };
        }
        Some(Part::Svh) => {
            if r.rank != 1 {
                return Err(CheckpointError::BadKey);
            }
            let total = r.shape[0];
            let (off, len) = match key.cols {
                Some(cols) => {
                    if cols[1] > total {
                        return Err(CheckpointError::BadKey);
                    }
                    (cols[0], cols[1] - cols[0])
                }
                None => (0, total),
            };
            shape[0] = len;
            rank = 1;
            dtype = stored;
            spec = Spec::Svh { off, len };
        }
    }
    let numel: usize = shape[..rank].iter().product();
    let bytes = dtype
        .size()
        .checked_mul(numel)
        .ok_or(CheckpointError::BadSize)?;
    Ok((
        r,
        Slice {
            dtype,
            rank: rank as u8,
            shape,
            bytes,
        },
        spec,
    ))
}

/// The key's dtype, shape and byte count (with EXL3 ranges sliced and the key's dtype override applied).
pub fn describe(sh: &Shards, key: &str) -> Result<Slice, CheckpointError> {
    let k = Key::parse(key)?;
    let (_, slice, _) = resolve(sh, &k)?;
    Ok(slice)
}

/// Where the key's stored tensor lies: its shard, absolute file offset and byte length.
pub fn span(sh: &Shards, key: &str) -> Result<Span, CheckpointError> {
    let k = Key::parse(key)?;
    let (r, _, _) = resolve(sh, &k)?;
    Ok(Span {
        file: r.file,
        offset: r.offset,
        len: r.len,
    })
}

/// Exact f16 -> f32 widening (every half value has an exact f32).
pub fn widen_half(src: &[u8], out: &mut [u8]) {
    assert_eq!(out.len(), src.len() * 2);
    for (i, chunk) in src.chunks_exact(2).enumerate() {
        let h = u16::from_le_bytes([chunk[0], chunk[1]]);
        let f = half_to_f32(h);
        out[4 * i..4 * i + 4].copy_from_slice(&f.to_bits().to_le_bytes());
    }
}

fn half_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1f) as i32;
    let man = (h & 0x3ff) as u32;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            let mut m = man;
            let mut e = -14i32;
            while m & 0x400 == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x3ff;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7f80_0000 | (man << 13)
    } else {
        sign | (((exp - 15 + 127) as u32) << 23) | (man << 13)
    };
    f32::from_bits(bits)
}

/// Exact bf16 -> f32 widening (a bf16 is the top 16 bits of its f32).
pub fn widen_bfloat(src: &[u8], out: &mut [u8]) {
    assert_eq!(out.len(), src.len() * 2);
    for (i, chunk) in src.chunks_exact(2).enumerate() {
        let bits = u32::from_le_bytes([0, 0, chunk[0], chunk[1]]);
        out[4 * i..4 * i + 4].copy_from_slice(&bits.to_le_bytes());
    }
}

fn emit(
    src: DType,
    dst: DType,
    input: &[u8],
    out: &mut [u8],
) -> Result<(), CheckpointError> {
    if src == dst {
        if input.len() != out.len() {
            return Err(CheckpointError::BadSize);
        }
        out.copy_from_slice(input);
        Ok(())
    } else if src == DType::F16 && dst == DType::F32 {
        widen_half(input, out);
        Ok(())
    } else if src == DType::Bf16 && dst == DType::F32 {
        widen_bfloat(input, out);
        Ok(())
    } else {
        Err(CheckpointError::UnsupportedConversion)
    }
}

/// Reads the key's slice into `out`; `bytes` may hold the whole stored tensor's bytes instead of reading the shard.
pub fn read_from(
    sh: &Shards,
    key: &str,
    bytes: Option<&[u8]>,
    out: &mut [u8],
) -> Result<(), CheckpointError> {
    let k = Key::parse(key)?;
    let (r, slice, spec) = resolve(sh, &k)?;
    if out.len() != slice.bytes {
        return Err(CheckpointError::BadSize);
    }
    if let Some(b) = bytes {
        if b.len() != r.len {
            return Err(CheckpointError::BadSize);
        }
    }
    let src_dtype = rc_dtype(r.dtype)?;
    let dst_dtype = slice.dtype;
    let esize = src_dtype.size();
    let fetch = |off: u64, len: usize, dst: &mut [u8]| -> Result<(), CheckpointError> {
        if let Some(b) = bytes {
            let start = off as usize;
            let end = start + len;
            if end > b.len() {
                return Err(CheckpointError::BadSize);
            }
            dst[..len].copy_from_slice(&b[start..end]);
            Ok(())
        } else {
            sh.files[r.file]
                .read_exact_at(dst, r.offset + off)
                .map_err(|_| CheckpointError::BadSize)
        }
    };
    match spec {
        Spec::Plain => {
            if src_dtype == dst_dtype {
                fetch(0, r.len, out)?;
            } else {
                let mut tmp = vec![0u8; r.len];
                fetch(0, r.len, &mut tmp)?;
                emit(src_dtype, dst_dtype, &tmp, out)?;
            }
        }
        Spec::Tr { k0, k1, n0, n1 } => {
            let nt = r.shape[1];
            let w16 = r.shape[2];
            let row_src = (n1 - n0) * w16 * esize;
            let row_out = if src_dtype == dst_dtype {
                row_src
            } else {
                (n1 - n0) * w16 * dst_dtype.size()
            };
            if out.len() != (k1 - k0) * row_out {
                return Err(CheckpointError::BadSize);
            }
            for (ri, i) in (k0..k1).enumerate() {
                let off = ((i * nt + n0) * w16 * esize) as u64;
                let dst = &mut out[ri * row_out..(ri + 1) * row_out];
                if src_dtype == dst_dtype {
                    fetch(off, row_src, dst)?;
                } else {
                    let mut tmp = vec![0u8; row_src];
                    fetch(off, row_src, &mut tmp)?;
                    emit(src_dtype, dst_dtype, &tmp, dst)?;
                }
            }
        }
        Spec::Suh { off, len } | Spec::Svh { off, len } => {
            let src_len = len * esize;
            if src_dtype == dst_dtype {
                fetch((off * esize) as u64, src_len, out)?;
            } else {
                let mut tmp = vec![0u8; src_len];
                fetch((off * esize) as u64, src_len, &mut tmp)?;
                emit(src_dtype, dst_dtype, &tmp, out)?;
            }
        }
    }
    Ok(())
}

pub fn read(sh: &Shards, key: &str, out: &mut [u8]) -> Result<(), CheckpointError> {
    read_from(sh, key, None, out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "tf-checkpoint-{tag}-{}-{n}",
                std::process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn safetensors(specs: &[(&str, &str, &[usize], Vec<u8>)]) -> Vec<u8> {
        let mut json = String::from("{");
        let mut at = 0usize;
        for (i, (name, dtype, shape, body)) in specs.iter().enumerate() {
            if i > 0 {
                json.push(',');
            }
            let shape_text: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            json.push_str(&format!(
                "\"{name}\":{{\"dtype\":\"{dtype}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
                shape_text.join(","),
                at,
                at + body.len()
            ));
            at += body.len();
        }
        json.push('}');
        let mut out = Vec::with_capacity(8 + json.len() + at);
        out.extend_from_slice(&(json.len() as u64).to_le_bytes());
        out.extend_from_slice(json.as_bytes());
        for (_, _, _, body) in specs {
            out.extend_from_slice(body);
        }
        out
    }

    fn u16_le(values: &[u16]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn toy_shards(tmp: &TempDir) -> Vec<u8> {
        let tr_body = u16_le(&(0..128u16).collect::<Vec<_>>());
        let suh_body = u16_le(&(1000..1064u16).collect::<Vec<_>>());
        let svh_body = u16_le(&(2000..2064u16).collect::<Vec<_>>());
        let bias_body = u16_le(&[0x3c00, 0xc000, 0x3800, 0x0000]);
        let x_body = 0u32.to_le_bytes().to_vec();
        let fp8_body = vec![0u8; 4];
        let file = safetensors(&[
            ("p.trellis", "I16", &[4, 4, 8], tr_body.clone()),
            ("p.suh", "F16", &[64], suh_body.clone()),
            ("p.svh", "F16", &[64], svh_body.clone()),
            ("bias", "F16", &[4], bias_body.clone()),
            ("x", "F32", &[1], x_body.clone()),
            ("fp8", "F8_E4M3", &[4], fp8_body.clone()),
        ]);
        fs::write(tmp.0.join("model.safetensors"), &file).unwrap();
        tr_body
    }

    #[test]
    fn keys_parse_plain_and_exl3_and_refuse_bad_ones() {
        let k = Key::parse("embed.weight|None").unwrap();
        assert_eq!(k.name, "embed.weight");
        assert_eq!(k.dtype, None);
        assert_eq!((k.cols, k.rows, k.part), (None, None, None));
        let k = Key::parse("layers.0.attn.attn_sink|torch.float32").unwrap();
        assert_eq!(k.dtype, Some(DType::F32));
        let k = Key::parse("layers.0.ffn.gate.weight|torch.float16").unwrap();
        assert_eq!(k.dtype, Some(DType::F16));
        let k = Key::parse("layers.0.attn.wq_b|(16384, 32768)|None|tr").unwrap();
        assert_eq!(k.name, "layers.0.attn.wq_b");
        assert_eq!(k.cols, Some([16384, 32768]));
        assert_eq!(k.rows, None);
        assert_eq!(k.part, Some(Part::Tr));
        let k = Key::parse("p|None|(0, 128)|suh").unwrap();
        assert_eq!(k.rows, Some([0, 128]));
        assert_eq!(k.part, Some(Part::Suh));
        let k = Key::parse("p|(0, 256)|(128, 384)|svh").unwrap();
        assert_eq!(k.cols, Some([0, 256]));
        assert_eq!(k.rows, Some([128, 384]));
        assert_eq!(k.part, Some(Part::Svh));

        for bad in [
            "",
            "a",
            "a|b|c",
            "a|None|None|tr|extra",
            "|None",
            "a|torch.float64",
            "a|torch.int8",
            "p|(-1, 16)|None|tr",
            "p|(32, 16)|None|tr",
            "p|(16,32)|None|tr",
            "p|( 16, 32 )|None|tr",
            "p|(16 ,32)|None|tr",
            "p|(16,  32)|None|tr",
            "p|(16, 32, 48)|None|tr",
            "p|(16, 32)|None|bad",
            "p|(16, 32)|None|None",
            "p|(x, 16)|None|tr",
            "p|(16)|None|tr",
        ] {
            assert_eq!(
                Key::parse(bad).unwrap_err(),
                CheckpointError::BadKey,
                "{bad}"
            );
        }
    }

    #[test]
    fn trellis_and_sign_slices_and_f16_to_f32_bias() {
        let tmp = TempDir::new("toy");
        let tr_body = toy_shards(&tmp);
        let mut sh = Shards::open(&tmp.0).unwrap();
        let tref = sh.get("p.trellis").unwrap();
        assert_eq!(tref.len, 256);
        assert_eq!(tref.rank, 3);
        assert_eq!(&tref.shape[..3], &[4, 4, 8]);
        assert_eq!(sh.get("missing"), None);

        let s = describe(&sh, "p|None|None|tr").unwrap();
        assert_eq!(s.dtype, DType::I16);
        assert_eq!(s.rank, 3);
        assert_eq!(&s.shape[..3], &[4, 4, 8]);
        assert_eq!(s.bytes, 256);
        let mut whole = vec![0u8; 256];
        read(&sh, "p|None|None|tr", &mut whole).unwrap();
        assert_eq!(whole, tr_body);

        // column slice: tiles 1..3 of every k row
        let s = describe(&sh, "p|(16, 48)|None|tr").unwrap();
        assert_eq!(&s.shape[..3], &[4, 2, 8]);
        assert_eq!(s.bytes, 128);
        let mut cols = vec![0u8; 128];
        read(&sh, "p|(16, 48)|None|tr", &mut cols).unwrap();
        let mut want_cols = Vec::new();
        for i in 0..4usize {
            for j in 1..3usize {
                for k in 0..8usize {
                    let v = (i * 4 * 8 + j * 8 + k) as u16;
                    want_cols.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        assert_eq!(cols, want_cols);

        // row slice: tile rows 1..3
        let s = describe(&sh, "p|None|(16, 48)|tr").unwrap();
        assert_eq!(&s.shape[..3], &[2, 4, 8]);
        assert_eq!(s.bytes, 128);
        let mut rows = vec![0u8; 128];
        read(&sh, "p|None|(16, 48)|tr", &mut rows).unwrap();
        assert_eq!(rows, tr_body[32 * 2..96 * 2]);

        // both ranges
        let s = describe(&sh, "p|(16, 48)|(16, 48)|tr").unwrap();
        assert_eq!(&s.shape[..3], &[2, 2, 8]);
        assert_eq!(s.bytes, 64);
        let mut both = vec![0u8; 64];
        read_from(&sh, "p|(16, 48)|(16, 48)|tr", Some(&tr_body), &mut both).unwrap();
        let mut want_both = Vec::new();
        for i in 1..3usize {
            for j in 1..3usize {
                for k in 0..8usize {
                    let v = (i * 4 * 8 + j * 8 + k) as u16;
                    want_both.extend_from_slice(&v.to_le_bytes());
                }
            }
        }
        assert_eq!(both, want_both);

        // suh slices by rows, svh by columns
        let s = describe(&sh, "p|None|(16, 48)|suh").unwrap();
        assert_eq!(s.dtype, DType::F16);
        assert_eq!(s.rank, 1);
        assert_eq!(s.shape[0], 32);
        assert_eq!(s.bytes, 64);
        let mut suh = vec![0u8; 64];
        read(&sh, "p|None|(16, 48)|suh", &mut suh).unwrap();
        let suh_body = u16_le(&(1000..1064u16).collect::<Vec<_>>());
        assert_eq!(suh, suh_body[32..96]);

        let s = describe(&sh, "p|(16, 48)|None|svh").unwrap();
        assert_eq!(s.shape[0], 32);
        let mut svh = vec![0u8; 64];
        read(&sh, "p|(16, 48)|None|svh", &mut svh).unwrap();
        let svh_body = u16_le(&(2000..2064u16).collect::<Vec<_>>());
        assert_eq!(svh, svh_body[32..96]);

        // f16 -> f32 bias widening
        let s = describe(&sh, "bias|torch.float32").unwrap();
        assert_eq!(s.dtype, DType::F32);
        assert_eq!(s.rank, 1);
        assert_eq!(s.shape[0], 4);
        assert_eq!(s.bytes, 16);
        let mut bias = vec![0u8; 16];
        read(&sh, "bias|torch.float32", &mut bias).unwrap();
        let vals: Vec<f32> = bias
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals, vec![1.0, -2.0, 0.5, 0.0]);

        // stored dtype without override
        let s = describe(&sh, "bias|None").unwrap();
        assert_eq!(s.dtype, DType::F16);
        assert_eq!(s.bytes, 8);

        // span of the stored tensor
        let sp = span(&sh, "p|(16, 48)|None|tr").unwrap();
        assert_eq!(sp.file, tref.file);
        assert_eq!(sp.offset, tref.offset);
        assert_eq!(sp.len, 256);

        // bad sizes, missing tensor and unsupported conversion
        let mut small = vec![0u8; 10];
        assert_eq!(
            read(&sh, "p|None|None|tr", &mut small).unwrap_err(),
            CheckpointError::BadSize
        );
        let mut out = vec![0u8; 128];
        assert_eq!(
            read_from(&sh, "p|(16, 48)|None|tr", Some(&tr_body[..10]), &mut out).unwrap_err(),
            CheckpointError::BadSize
        );
        assert_eq!(
            read(&sh, "nope|None", &mut out).unwrap_err(),
            CheckpointError::MissingTensor
        );
        let mut x = vec![0u8; 2];
        assert_eq!(
            read(&sh, "x|torch.float16", &mut x).unwrap_err(),
            CheckpointError::UnsupportedConversion
        );
        assert_eq!(
            describe(&sh, "p|(16, 80)|None|tr").unwrap_err(),
            CheckpointError::BadKey
        );
        assert_eq!(
            describe(&sh, "p|(1, 17)|None|tr").unwrap_err(),
            CheckpointError::BadKey
        );
        assert_eq!(
            describe(&sh, "fp8|None").unwrap_err(),
            CheckpointError::UnsupportedDType
        );

        sh.close();
        assert_eq!(sh.get("p.trellis"), None);
    }

    #[test]
    fn widen_half_matches_exact_f32_values() {
        // 1.0, -2.0, 0.5, 0.0, smallest subnormal (2^-24), -0.0, inf, NaN
        let bits = [0x3c00u16, 0xc000, 0x3800, 0x0000, 0x0001, 0x8000, 0x7c00, 0x7e00];
        let src = u16_le(&bits);
        let mut out = vec![0u8; 32];
        widen_half(&src, &mut out);
        let vals: Vec<f32> = out
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals[0], 1.0);
        assert_eq!(vals[1], -2.0);
        assert_eq!(vals[2], 0.5);
        assert_eq!(vals[3], 0.0);
        assert_eq!(vals[4], 2f32.powi(-24));
        assert_eq!(vals[5].to_bits(), 0x8000_0000);
        assert!(vals[6].is_infinite() && vals[6] > 0.0);
        assert!(vals[7].is_nan());
    }

    #[test]
    fn widen_bfloat_is_the_top_half_of_f32() {
        // 1.0, -2.0, 0.5, 0.0, -0.0, inf, NaN
        let bits = [0x3f80u16, 0xc000, 0x3f00, 0x0000, 0x8000, 0x7f80, 0x7fc0];
        let src = u16_le(&bits);
        let mut out = vec![0u8; 28];
        widen_bfloat(&src, &mut out);
        let vals: Vec<f32> = out
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
            .collect();
        assert_eq!(vals[0], 1.0);
        assert_eq!(vals[1], -2.0);
        assert_eq!(vals[2], 0.5);
        assert_eq!(vals[3], 0.0);
        assert_eq!(vals[4].to_bits(), 0x8000_0000);
        assert!(vals[5].is_infinite() && vals[5] > 0.0);
        assert!(vals[6].is_nan());
    }
}
