//! One rank's weights on the GPU in the served engine's layouts (weights.py, exl3/linear.py, exl3/experts.py): EXL3
//! linears in strips, each layer's experts in one trellis buffer with pointer, width and scale tables, the rest as the
//! loader keeps it. Every device tensor is listed by the Python engine's name for digests against its weights.
//! Mirrors `weights.zig`.

use std::fs::File;
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::time::Instant;

use tf_config::Config;

use crate::cuda_driver::{CudaError, Driver};
use crate::cuda_memory::DeviceBuffer;
use self::rank_cache::{DType, Index};
use self::rank_wants::{part_key, plain_key, rest_pair, Split, WantError};
use crate::strips::strips;

/// The largest stretch of the rank cache read whole for one layer's experts.
pub const MAX_SPAN: u64 = 4 << 30;
/// The size of one direct read within such a stretch.
pub const SPAN_PIECE: usize = 64 << 20;

#[derive(thiserror::Error, Clone, Debug, PartialEq, Eq)]
pub enum WeightsError {
    #[error("MissingEntry")]
    MissingEntry,
    #[error("MissingTensor")]
    MissingTensor,
    #[error("BadSize")]
    BadSize,
    #[error("ShortRead")]
    ShortRead,
    #[error("UnexpectedTensor")]
    UnexpectedTensor,
    #[error("UnexpectedShape")]
    UnexpectedShape,
    #[error("NoRestHere")]
    NoRestHere,
    #[error("UnsupportedDType")]
    UnsupportedDType,
    #[error("UnsupportedConversion")]
    UnsupportedConversion,
    #[error("BadKey")]
    BadKey,
    #[error("BadSafetensors")]
    BadSafetensors,
    #[error("DuplicateTensor")]
    DuplicateTensor,
    #[error("BadDraftLayers")]
    BadDraftLayers,
    #[error("Cuda(#[from] {0:?})")]
    Cuda(CudaError),
    #[error("Io")]
    Io,
}


impl From<checkpoint::CheckpointError> for WeightsError {
    fn from(e: checkpoint::CheckpointError) -> Self {
        match e {
            checkpoint::CheckpointError::BadKey => WeightsError::BadKey,
            checkpoint::CheckpointError::BadSafetensors => WeightsError::BadSafetensors,
            checkpoint::CheckpointError::MissingTensor => WeightsError::MissingTensor,
            checkpoint::CheckpointError::UnsupportedDType => WeightsError::UnsupportedDType,
            checkpoint::CheckpointError::UnsupportedConversion => {
                WeightsError::UnsupportedConversion
            }
            checkpoint::CheckpointError::BadSize => WeightsError::BadSize,
            checkpoint::CheckpointError::DuplicateTensor => WeightsError::DuplicateTensor,
            checkpoint::CheckpointError::Io => WeightsError::Io,
        }
    }
}

impl From<WantError> for WeightsError {
    fn from(e: WantError) -> Self {
        match e {
            WantError::UnsupportedDType => WeightsError::UnsupportedDType,
            WantError::BadDraftLayers => WeightsError::BadDraftLayers,
        }
    }
}
impl From<pack_read::PackReadError> for WeightsError {
    fn from(e: pack_read::PackReadError) -> Self {
        match e {
            pack_read::PackReadError::ShortRead | pack_read::PackReadError::EndOfFile => {
                WeightsError::ShortRead
            }
            _ => WeightsError::Io,
        }
    }
}

/// An EXL3 linear in the strips layout: words int32 [N/128, K/16, 8, 8 * bits], fp16 suh [K] and svh [N].
/// plan_n: the N its decode plan is made for, when not n: a 2D node's column part of a TP2 slice keeps that slice's
/// plan (linear.py pinned plans), so its columns sum in the slice's K order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Linear {
    pub words: u64,
    pub suh: u64,
    pub svh: u64,
    pub k: u32,
    pub n: u32,
    pub k2: u32,
    pub plan_n: u32,
}

/// A layer's routed experts and its shared expert (the last entry), as exl3_experts.prepare lays them out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Experts {
    pub trellis: u64,
    pub gate_ptr: u64,
    pub up_ptr: u64,
    pub down_ptr: u64,
    pub gate_k2: u64,
    pub up_k2: u64,
    pub down_k2: u64,
    pub suh_g: u64,
    pub suh_u: u64,
    pub svh_g: u64,
    pub svh_u: u64,
    pub suh_d: u64,
    pub svh_d: u64,
    pub count: u32,
    pub dims: u32,
    pub width: u32,
    pub k2_gu: [u32; 2],
    pub k2_d: [u32; 2],
    /// x3gm's widths present (bit k2): every expert's gate/up (w1) and down (w2) K2s, the shared expert included.
    pub gm_widths: [u32; 2],
    /// gate and up share every expert's width (the x3gm gate/up kernel dispatches both from one K2 table).
    pub gm_gu_same: bool,
    pub down_k: u32,
    pub down_n: u32,
    pub shared_gate: [u64; 2],
    pub shared_up: [u64; 2],
    pub shared_down: [u64; 2],
    pub rest: Option<Rest>,
}

/// experts2d.Rest2D: a parity split's rest columns of the experts this node computes them for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rest {
    pub gate_ptr: u64,
    pub up_ptr: u64,
    pub gate_k2: u64,
    pub up_k2: u64,
    pub svh_g: u64,
    pub svh_u: u64,
    pub suh_d: u64,
    pub remap: u64,
    pub owner: u64,
    pub width: u32,
    pub k2_gu: [u32; 2],
    pub mine: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layer {
    pub idx: u32,
    pub ratio: u8,
    pub hc_attn: [u64; 3],
    pub hc_ffn: [u64; 3],
    pub attn_norm: u64,
    pub ffn_norm: u64,
    pub wq_a: Linear,
    pub q_norm: u64,
    pub wq_b: Linear,
    pub wkv: Linear,
    pub kv_norm: u64,
    pub sink: u64,
    pub wo_a: [Linear; 4],
    pub groups: u32,
    pub wo_b: Linear,
    pub comp_wkv: Option<Linear>,
    pub comp_wgate: Option<Linear>,
    pub comp_norm: u64,
    pub idx_wq_b: Option<Linear>,
    pub idx_proj: u64,
    pub idx_proj_h: u64,
    pub idx_wk: Option<Linear>,
    pub idx_k_norm: u64,
    pub gate_w: u64,
    /// The router gate in bf16 (`moe.gate` of the Zig named pack): `gate_w` (fp16) rounded fp32 -> bf16, built only
    /// when the native router can run (`TF_DSV41_ROUTER`/`TF_DSV41_EXPERT_TOPP`).
    pub gate_w_bf16: u64,
    pub gate_b: u64,
    pub gate_b_vl: u64,
    pub experts: Experts,
    pub engram_wkv: Option<Linear>,
    pub engram_qk: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DSpark {
    pub blocks: Vec<Layer>,
    pub main_proj: Linear,
    pub main_norm: u64,
    pub norm: u64,
    pub markov_embed: u64,
    pub markov_head: u64,
    pub conf: u64,
}

/// A device tensor by the Python engine's dotted name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Named {
    pub name: String,
    pub ptr: u64,
    pub len: usize,
}

pub struct Weights<B = DeviceBuffer<'static>> {
    pub embed: u64,
    pub norm: u64,
    pub head: Linear,
    pub vocab_lo: usize,
    pub vocab_hi: usize,
    pub layers: Vec<Layer>,
    pub dspark: Option<DSpark>,
    pub buffers: Vec<B>,
    pub named: Vec<Named>,
    pub bytes: u64,
}

impl<B> Default for Weights<B> {
    fn default() -> Self {
        Self {
            embed: 0,
            norm: 0,
            head: Linear::default(),
            vocab_lo: 0,
            vocab_hi: 0,
            layers: Vec::new(),
            dspark: None,
            buffers: Vec::new(),
            named: Vec::new(),
            bytes: 0,
        }
    }
}

/// Where entries come from: the lane's rank cache file, or the checkpoint read by the split.
pub enum Source<'a> {
    Cache { file: &'a File, index: &'a Index },
    Shards(&'a checkpoint::Shards),
}

impl Source<'_> {
    pub fn size(&self, key: &str) -> Result<usize, WeightsError> {
        match self {
            Source::Cache { index, .. } => {
                let e = index.get(key).ok_or(WeightsError::MissingEntry)?;
                usize::try_from(e.bytes).map_err(|_| WeightsError::BadSize)
            }
            Source::Shards(sh) => Ok(checkpoint::describe(sh, key)?.bytes),
        }
    }

    pub fn read(&self, key: &str, out: &mut [u8]) -> Result<(), WeightsError> {
        match self {
            Source::Cache { file, index } => {
                let e = index.get(key).ok_or(WeightsError::MissingEntry)?;
                if e.bytes != out.len() as u64 {
                    return Err(WeightsError::BadSize);
                }
                file.read_exact_at(out, e.offset).map_err(|err| match err.kind() {
                    std::io::ErrorKind::UnexpectedEof => WeightsError::ShortRead,
                    _ => WeightsError::Io,
                })
            }
            Source::Shards(sh) => checkpoint::read(sh, key, out).map_err(Into::into),
        }
    }

    pub fn shape(&self, key: &str) -> Result<[usize; 3], WeightsError> {
        match self {
            Source::Cache { index, .. } => {
                let e = index.get(key).ok_or(WeightsError::MissingEntry)?;
                if e.rank != 3 {
                    return Err(WeightsError::UnexpectedTensor);
                }
                Ok([e.shape[0], e.shape[1], e.shape[2]])
            }
            Source::Shards(sh) => {
                let s = checkpoint::describe(sh, key)?;
                if s.rank != 3 {
                    return Err(WeightsError::UnexpectedTensor);
                }
                Ok([s.shape[0], s.shape[1], s.shape[2]])
            }
        }
    }
}

/// The device operations the weights loader needs; a real CUDA adapter implements this over
/// `DeviceBuffer`, while tests use an in-memory fake.
pub trait Device {
    type Buffer;
    fn alloc(&mut self, bytes: usize) -> Result<Self::Buffer, WeightsError>;
    fn ptr(&self, b: &Self::Buffer) -> u64;
    fn upload(&mut self, b: &mut Self::Buffer, at: usize, bytes: &[u8]) -> Result<(), WeightsError>;
}

/// The real device: `cuda_memory::DeviceBuffer` allocated on the driver.
pub struct CudaDevice<'a> {
    driver: &'a Driver,
}

impl<'a> CudaDevice<'a> {
    pub fn new(driver: &'a Driver) -> Self {
        Self { driver }
    }
}

impl<'a> Device for CudaDevice<'a> {
    type Buffer = DeviceBuffer<'a>;

    fn alloc(&mut self, bytes: usize) -> Result<Self::Buffer, WeightsError> {
        DeviceBuffer::alloc(self.driver, bytes).map_err(WeightsError::Cuda)
    }

    fn ptr(&self, b: &Self::Buffer) -> u64 {
        b.ptr()
    }

    fn upload(&mut self, b: &mut Self::Buffer, at: usize, bytes: &[u8]) -> Result<(), WeightsError> {
        b.upload(at, bytes).map_err(WeightsError::Cuda)
    }
}

/// Fills `buf` from `f` at the aligned offset `base`, in direct reads of at most `piece` (aligned) bytes.
fn read_whole(
    reader: &mut pack_read::Reader,
    buf: &mut [u8],
    base: u64,
    piece: usize,
) -> Result<(), WeightsError> {
    let mut done = 0usize;
    while done < buf.len() {
        let n = (buf.len() - done).min(piece);
        reader.read(&mut buf[done..done + n], base + done as u64)?;
        done += n;
    }
    Ok(())
}

struct SpanBuf {
    buf: Vec<u8>,
    lo: u64,
    off: usize,
    len: usize,
}

impl Default for SpanBuf {
    fn default() -> Self {
        Self {
            buf: Vec::new(),
            lo: 0,
            off: 0,
            len: 0,
        }
    }
}

impl SpanBuf {
    fn spanned<'a>(&'a self, src: &Source<'_>, key: &str) -> Option<&'a [u8]> {
        if self.len == 0 {
            return None;
        }
        let Source::Cache { index, .. } = src else {
            return None;
        };
        let e = index.get(key)?;
        if e.offset < self.lo || e.offset + e.bytes > self.lo + self.len as u64 {
            return None;
        }
        let start = self.off + (e.offset - self.lo) as usize;
        let end = start + e.bytes as usize;
        if end > self.buf.len() {
            return None;
        }
        Some(&self.buf[start..end])
    }
}

/// The entry's bytes, from the span when it lies inside it, else the host buffer (valid until the next call).
fn entry<'a>(
    src: &Source<'_>,
    host: &'a mut Vec<u8>,
    span: &'a SpanBuf,
    key: &str,
) -> Result<&'a [u8], WeightsError> {
    if let Some(bytes) = span.spanned(src, key) {
        return Ok(bytes);
    }
    let n = src.size(key)?;
    host.resize(n, 0);
    src.read(key, host)?;
    Ok(host)
}

fn upload<D: Device>(
    dev: &mut D,
    w: &mut Weights<D::Buffer>,
    name: &str,
    bytes: &[u8],
) -> Result<u64, WeightsError> {
    let mut buf = dev.alloc(bytes.len())?;
    dev.upload(&mut buf, 0, bytes)?;
    let ptr = dev.ptr(&buf);
    w.buffers.push(buf);
    w.named.push(Named {
        name: name.to_string(),
        ptr,
        len: bytes.len(),
    });
    w.bytes += bytes.len() as u64;
    Ok(ptr)
}

fn u64_bytes(values: &[u64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 8);
    for v in values {
        out.extend_from_slice(&v.to_ne_bytes());
    }
    out
}

fn i32_bytes(values: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for v in values {
        out.extend_from_slice(&v.to_ne_bytes());
    }
    out
}

fn has_id(ids: &[u32], i: usize) -> bool {
    ids.contains(&(i as u32))
}

/// IEEE 754 binary16 rounding (round to nearest even), as Zig's `@floatCast(f16, v)`.
pub fn narrow_half(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let man = bits & 0x007f_ffff;
    if exp == 0xff {
        if man == 0 {
            return sign | 0x7c00;
        }
        let nan = (man >> 13) as u16;
        return sign | 0x7c00 | if nan == 0 { 0x200 } else { nan };
    }
    let e = exp - 127;
    if e > 15 {
        return sign | 0x7c00;
    }
    if e >= -14 {
        let mut m = man >> 13;
        let rem = man & 0x1fff;
        if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
            m += 1;
            if m == 0x400 {
                let ne = e + 1;
                if ne > 15 {
                    return sign | 0x7c00;
                }
                return sign | (((ne + 15) as u16) << 10);
            }
        }
        return sign | (((e + 15) as u16) << 10) | (m as u16);
    }
    if e < -25 {
        return sign;
    }
    let full = (1u32 << 23) | man;
    let shift = (-e - 1) as u32;
    let (mut m, rem, half) = if shift >= 32 {
        (0u32, full, 1u32 << 31)
    } else {
        let mask = (1u32 << shift) - 1;
        (full >> shift, full & mask, 1u32 << (shift - 1))
    };
    if rem > half || (rem == half && (m & 1) == 1) {
        m += 1;
    }
    sign | (m as u16)
}

#[derive(Clone, Copy)]
struct Parts {
    gu: [usize; 2],
    half: [usize; 2],
    dcols: Option<[usize; 2]>,
}

impl Parts {
    fn cols(self, j: usize) -> Option<[usize; 2]> {
        if j < 2 {
            Some(self.gu)
        } else {
            self.dcols
        }
    }

    fn rows(self, j: usize) -> Option<[usize; 2]> {
        if j == 2 {
            Some(self.half)
        } else {
            None
        }
    }
}

struct Loader<'d, 's, D: Device> {
    dev: &'d mut D,
    src: Source<'s>,
    w: Weights<D::Buffer>,
    host: Vec<u8>,
    aux: Vec<u8>,
    span: SpanBuf,
    direct: Option<pack_read::Reader>,
    load_direct: bool,
    gate_bf16: bool,
    span_bytes: u64,
    span_ns: u128,
}

impl<'d, 's, D: Device> Loader<'d, 's, D> {
    fn new(dev: &'d mut D, src: Source<'s>, load_direct: bool, gate_bf16: bool) -> Self {
        Self {
            dev,
            src,
            w: Weights::default(),
            host: Vec::new(),
            aux: Vec::new(),
            span: SpanBuf::default(),
            direct: None,
            load_direct,
            gate_bf16,
            span_bytes: 0,
            span_ns: 0,
        }
    }

    #[cfg(test)]
    fn entry(&mut self, key: &str) -> Result<&[u8], WeightsError> {
        entry(&self.src, &mut self.host, &self.span, key)
    }

    #[cfg(test)]
    fn spanned(&self, key: &str) -> Option<&[u8]> {
        self.span.spanned(&self.src, key)
    }

    fn shape(&self, key: &str) -> Result<[usize; 3], WeightsError> {
        self.src.shape(key)
    }

    fn upload(&mut self, name: &str, bytes: &[u8]) -> Result<u64, WeightsError> {
        upload(self.dev, &mut self.w, name, bytes)
    }

    /// The cache bytes [lo, hi) holding every part experts() reads of a layer; None without a cache or an entry.
    fn expert_span(
        &self,
        prefixes: &[[String; 3]],
        pq: &Parts,
    ) -> Result<Option<(u64, u64)>, WeightsError> {
        let Source::Cache { index, .. } = &self.src else {
            return Ok(None);
        };
        let mut lo = u64::MAX;
        let mut hi = 0u64;
        for pp in prefixes {
            for j in 0..3 {
                for part in ["tr", "suh", "svh"] {
                    let key = part_key(&pp[j], pq.cols(j), pq.rows(j), part);
                    let Some(e) = index.get(&key) else {
                        return Ok(None);
                    };
                    lo = lo.min(e.offset);
                    hi = hi.max(e.offset + e.bytes);
                }
            }
        }
        Ok(if hi > lo { Some((lo, hi)) } else { None })
    }

    /// Serves the entries in the cache bytes [lo, hi) from one whole read until end_span; on failure each is read
    /// alone.
    fn begin_span(&mut self, lo: u64, hi: u64) {
        if let Err(err) = self.read_span(lo, hi) {
            eprintln!(
                "rank cache: reading bytes {lo}..{hi} whole failed ({err}); their entries are read one by one"
            );
            self.span.len = 0;
        }
    }

    fn read_span(&mut self, lo: u64, hi: u64) -> Result<(), WeightsError> {
        let Source::Cache { file, .. } = &self.src else {
            return Ok(());
        };
        if hi <= lo || hi - lo > MAX_SPAN {
            return Ok(());
        }
        if self.direct.is_none() {
            let path = format!("/proc/self/fd/{}", file.as_raw_fd());
            let reader = match pack_read::Reader::open(Path::new(&path), pack_read::enabled(self.load_direct)) {
                Ok(r) => r,
                Err(_) => pack_read::Reader::from_file(
                    file.try_clone().map_err(|_| WeightsError::Io)?,
                ),
            };
            self.direct = Some(reader);
        }
        let base = lo & !(pack_read::ALIGNMENT as u64 - 1);
        let need = pack_read::span(lo, (hi - lo) as usize);
        if self.span.buf.len() < need {
            self.span.buf.resize(need, 0);
        }
        let t0 = Instant::now();
        read_whole(
            self.direct.as_mut().unwrap(),
            &mut self.span.buf[..need],
            base,
            SPAN_PIECE,
        )?;
        self.span_ns += t0.elapsed().as_nanos();
        self.span_bytes += need as u64;
        self.span.lo = lo;
        self.span.off = (lo - base) as usize;
        self.span.len = (hi - lo) as usize;
        Ok(())
    }

    fn end_span(&mut self) {
        self.span.len = 0;
    }

    /// plain(name, dtype).cuda(): the entry as it is.
    fn plain(&mut self, tensor: &str, dtype: Option<DType>) -> Result<u64, WeightsError> {
        let key = plain_key(tensor, dtype)?;
        let bytes = entry(&self.src, &mut self.host, &self.span, &key)?;
        upload(self.dev, &mut self.w, tensor, bytes)
    }

    /// The router gate: the fp16 rank-cache tensor as `gate_w`, and (when `bf16`) the same values rounded fp32 -> bf16
    /// as `gate_w_bf16` (the Zig named pack's `moe.gate`, `Out::Bf16`).
    fn gate(&mut self, tensor: &str, bf16: bool) -> Result<(u64, u64), WeightsError> {
        let key = plain_key(tensor, Some(DType::F16))?;
        let bytes = entry(&self.src, &mut self.host, &self.span, &key)?;
        let fp16 = upload(self.dev, &mut self.w, tensor, bytes)?;
        let mut gate_bf16 = 0;
        if bf16 {
            let out = named::f16_to_bf16_bytes(bytes);
            gate_bf16 = upload(self.dev, &mut self.w, &format!("{tensor}.bf16"), &out)?;
        }
        Ok((fp16, gate_bf16))
    }

    /// linear(prefix, cols, rows): Exl3Linear.from_tensors in strips.
    fn linear(
        &mut self,
        prefix: &str,
        cols: Option<[usize; 2]>,
        rows: Option<[usize; 2]>,
    ) -> Result<Linear, WeightsError> {
        let tr_key = part_key(prefix, cols, rows, "tr");
        let t = self.shape(&tr_key)?;
        let (kt, nt, w16) = (t[0], t[1], t[2]);
        if w16 % 8 != 0 || nt % 8 != 0 {
            return Err(WeightsError::UnexpectedTensor);
        }
        let tr = entry(&self.src, &mut self.host, &self.span, &tr_key)?;
        self.aux.resize(tr.len(), 0);
        strips(tr, &mut self.aux, kt, nt, w16 * 2);
        let words = upload(
            self.dev,
            &mut self.w,
            &format!("{prefix}.words"),
            &self.aux,
        )?;
        let suh_key = part_key(prefix, cols, rows, "suh");
        let suh_bytes = entry(&self.src, &mut self.host, &self.span, &suh_key)?;
        let suh = upload(self.dev, &mut self.w, &format!("{prefix}.suh"), suh_bytes)?;
        let svh_key = part_key(prefix, cols, rows, "svh");
        let svh_bytes = entry(&self.src, &mut self.host, &self.span, &svh_key)?;
        let svh = upload(self.dev, &mut self.w, &format!("{prefix}.svh"), svh_bytes)?;
        Ok(Linear {
            words,
            suh,
            svh,
            k: (kt * 16) as u32,
            n: (nt * 16) as u32,
            k2: (w16 / 8) as u32,
            plan_n: 0,
        })
    }

    /// load_block's experts: exl3_parts of w1 / w3 by output columns and w2 by input rows for every expert and the
    /// shared one, packed as pack_trellises packs them, with prepare's tables.
    fn experts(
        &mut self,
        p: &str,
        n: usize,
        half: [usize; 2],
        gu: [usize; 2],
        dcols: Option<[usize; 2]>,
        d: usize,
        rest: Option<[usize; 2]>,
        pair: Option<u32>,
    ) -> Result<Experts, WeightsError> {
        let e_count = n + 1;
        let width = gu[1] - gu[0];
        let down_k = half[1] - half[0];
        let down_n = dcols.map(|dc| dc[1] - dc[0]).unwrap_or(d);
        let mut prefixes: Vec<[String; 3]> = Vec::with_capacity(e_count);
        for e in 0..e_count {
            let ep = if e < n {
                format!("{p}.ffn.experts.{e}")
            } else {
                format!("{p}.ffn.shared_experts")
            };
            prefixes.push([
                format!("{ep}.w1"),
                format!("{ep}.w3"),
                format!("{ep}.w2"),
            ]);
        }
        let pq = Parts { gu, half, dcols };
        if let Some((lo, hi)) = self.expert_span(&prefixes, &pq)? {
            self.begin_span(lo, hi);
        }
        let result = self.experts_impl(
            p, n, &prefixes, pq, width, down_k, down_n, d, rest, pair, half, dcols,
        );
        self.end_span();
        result
    }

    #[allow(clippy::too_many_arguments)]
    fn experts_impl(
        &mut self,
        p: &str,
        n: usize,
        prefixes: &[[String; 3]],
        pq: Parts,
        width: usize,
        down_k: usize,
        down_n: usize,
        d: usize,
        rest: Option<[usize; 2]>,
        pair: Option<u32>,
        half: [usize; 2],
        dcols: Option<[usize; 2]>,
    ) -> Result<Experts, WeightsError> {
        let e_count = n + 1;
        let mut sizes = vec![0usize; 3 * e_count];
        let mut total = 0usize;
        for j in 0..3 {
            for e in 0..e_count {
                let key = part_key(&prefixes[e][j], pq.cols(j), pq.rows(j), "tr");
                let sz = self.src.size(&key)?;
                sizes[j * e_count + e] = sz;
                total = total.checked_add(sz).ok_or(WeightsError::BadSize)?;
            }
        }
        let mut buf = self.dev.alloc(total)?;
        let base = self.dev.ptr(&buf);
        let mut ptrs = vec![0u64; 3 * e_count];
        let mut k2s = vec![0i32; 3 * e_count];
        let mut at = 0usize;
        for j in 0..3 {
            for e in 0..e_count {
                let key = part_key(&prefixes[e][j], pq.cols(j), pq.rows(j), "tr");
                let t = self.shape(&key)?;
                let tr = entry(&self.src, &mut self.host, &self.span, &key)?;
                self.dev.upload(&mut buf, at, tr)?;
                ptrs[j * e_count + e] = base + at as u64;
                k2s[j * e_count + e] = (t[2] / 8) as i32;
                at += sizes[j * e_count + e];
            }
        }
        self.w.buffers.push(buf);
        self.w.named.push(Named {
            name: format!("{p}.ffn.experts.trellis"),
            ptr: base,
            len: total,
        });
        self.w.bytes += total as u64;

        let mut x = Experts {
            trellis: base,
            gate_ptr: 0,
            up_ptr: 0,
            down_ptr: 0,
            gate_k2: 0,
            up_k2: 0,
            down_k2: 0,
            suh_g: 0,
            suh_u: 0,
            svh_g: 0,
            svh_u: 0,
            suh_d: 0,
            svh_d: 0,
            count: e_count as u32,
            dims: d as u32,
            width: width as u32,
            k2_gu: [0, 0],
            k2_d: [0, 0],
            gm_widths: [0, 0],
            gm_gu_same: true,
            down_k: down_k as u32,
            down_n: down_n as u32,
            shared_gate: [ptrs[n], sizes[n] as u64],
            shared_up: [ptrs[e_count + n], sizes[e_count + n] as u64],
            shared_down: [ptrs[2 * e_count + n], sizes[2 * e_count + n] as u64],
            rest: None,
        };
        for j in 0..3 {
            let pb = u64_bytes(&ptrs[j * e_count..(j + 1) * e_count]);
            let ptr = self.upload(&format!("{p}.ffn.experts.ptr{j}"), &pb)?;
            let kb = i32_bytes(&k2s[j * e_count..(j + 1) * e_count]);
            let kp = self.upload(&format!("{p}.ffn.experts.k2{j}"), &kb)?;
            match j {
                0 => {
                    x.gate_ptr = ptr;
                    x.gate_k2 = kp;
                }
                1 => {
                    x.up_ptr = ptr;
                    x.up_k2 = kp;
                }
                _ => {
                    x.down_ptr = ptr;
                    x.down_k2 = kp;
                }
            }
        }
        let mut k2_gu = [u32::MAX, 0u32];
        for &v in &k2s[0..2 * e_count] {
            let v = v as u32;
            k2_gu[0] = k2_gu[0].min(v);
            k2_gu[1] = k2_gu[1].max(v);
        }
        let mut k2_d = [u32::MAX, 0u32];
        for &v in &k2s[2 * e_count..] {
            let v = v as u32;
            k2_d[0] = k2_d[0].min(v);
            k2_d[1] = k2_d[1].max(v);
        }
        x.k2_gu = k2_gu;
        x.k2_d = k2_d;
        // x3gm's widths present (bit k2) over every expert the tables hold (the shared one last); gate == up per expert
        let mut gm_widths = [0u32; 2];
        let mut gm_gu_same = true;
        for e in 0..e_count {
            let kg = k2s[e] as u32;
            let ku = k2s[e_count + e] as u32;
            let kd = k2s[2 * e_count + e] as u32;
            gm_gu_same &= kg == ku;
            if kg < 32 {
                gm_widths[0] |= 1 << kg;
            }
            if kd < 32 {
                gm_widths[1] |= 1 << kd;
            }
        }
        x.gm_widths = gm_widths;
        x.gm_gu_same = gm_gu_same;

        #[derive(Clone, Copy)]
        struct Stack {
            proj: usize,
            part: &'static str,
            len: usize,
            src_len: usize,
            off: usize,
            name: &'static str,
        }
        let off = pq.gu[0] - half[0];
        let stacks = [
            Stack {
                proj: 0,
                part: "suh",
                len: d,
                src_len: d,
                off: 0,
                name: "suh_g",
            },
            Stack {
                proj: 1,
                part: "suh",
                len: d,
                src_len: d,
                off: 0,
                name: "suh_u",
            },
            Stack {
                proj: 0,
                part: "svh",
                len: width,
                src_len: width,
                off: 0,
                name: "svh_g",
            },
            Stack {
                proj: 1,
                part: "svh",
                len: width,
                src_len: width,
                off: 0,
                name: "svh_u",
            },
            Stack {
                proj: 2,
                part: "suh",
                len: width,
                src_len: down_k,
                off,
                name: "suh_d",
            },
            Stack {
                proj: 2,
                part: "svh",
                len: down_n,
                src_len: down_n,
                off: 0,
                name: "svh_d",
            },
        ];
        for s in stacks {
            self.aux.resize(e_count * s.len * 2, 0);
            for e in 0..e_count {
                let key =
                    part_key(&prefixes[e][s.proj], pq.cols(s.proj), pq.rows(s.proj), s.part);
                let row = entry(&self.src, &mut self.host, &self.span, &key)?;
                if row.len() != s.src_len * 2 {
                    return Err(WeightsError::UnexpectedTensor);
                }
                let dst = &mut self.aux[e * s.len * 2..(e + 1) * s.len * 2];
                dst.copy_from_slice(&row[s.off * 2..s.off * 2 + s.len * 2]);
            }
            let name = format!("{p}.ffn.experts.{}", s.name);
            let ptr = upload(self.dev, &mut self.w, &name, &self.aux)?;
            match s.name {
                "suh_g" => x.suh_g = ptr,
                "suh_u" => x.suh_u = ptr,
                "svh_g" => x.svh_g = ptr,
                "svh_u" => x.svh_u = ptr,
                "suh_d" => x.suh_d = ptr,
                _ => x.svh_d = ptr,
            }
        }
        if let Some(rc) = rest {
            let mine = pair.ok_or(WeightsError::UnexpectedTensor)?;
            x.rest = Some(self.experts_rest(p, prefixes, n, half, dcols, rc, d, mine)?);
        }
        Ok(x)
    }

    /// experts2d.prepare_rest: the rest block's gate / up parts of the experts whose rest is this pair's.
    #[allow(clippy::too_many_arguments)]
    fn experts_rest(
        &mut self,
        p: &str,
        prefixes: &[[String; 3]],
        n: usize,
        half: [usize; 2],
        dcols: Option<[usize; 2]>,
        rc: [usize; 2],
        d: usize,
        mine: u32,
    ) -> Result<Rest, WeightsError> {
        let e_count = n + 1;
        let ir = rc[1] - rc[0];
        if rc[0] % 128 != 0 || ir % 128 != 0 || ir == 0 {
            return Err(WeightsError::UnexpectedShape);
        }
        let mut total = 0usize;
        for e in 0..e_count {
            if rest_pair(e, n) != mine {
                continue;
            }
            for j in 0..2 {
                let key = part_key(&prefixes[e][j], Some(rc), None, "tr");
                total = total
                    .checked_add(self.src.size(&key)?)
                    .ok_or(WeightsError::BadSize)?;
            }
        }
        if total == 0 {
            return Err(WeightsError::NoRestHere);
        }
        let mut buf = self.dev.alloc(total)?;
        let base = self.dev.ptr(&buf);
        let mut ptrs = vec![0u64; 2 * e_count];
        let mut k2s = vec![0i32; 2 * e_count];
        let mut svh = vec![0u8; 2 * e_count * ir * 2];
        let mut suh_d = vec![0u8; e_count * ir * 2];
        let mut remap = vec![0i32; e_count + 1];
        let mut owner = vec![0i32; e_count + 1];
        let mut k2_gu = [u32::MAX, 0u32];
        let mut at = 0usize;
        for e in 0..e_count {
            let o = rest_pair(e, n);
            owner[e] = o as i32;
            remap[e] = if o == mine {
                e as i32
            } else {
                e_count as i32
            };
            if o != mine {
                continue;
            }
            for j in 0..2 {
                let key = part_key(&prefixes[e][j], Some(rc), None, "tr");
                let t = self.shape(&key)?;
                if t[0] * 16 != d || t[1] * 16 != ir {
                    return Err(WeightsError::UnexpectedTensor);
                }
                let tr = entry(&self.src, &mut self.host, &self.span, &key)?;
                let tr_len = tr.len();
                self.dev.upload(&mut buf, at, tr)?;
                ptrs[j * e_count + e] = base + at as u64;
                let k2 = (t[2] / 8) as u32;
                k2s[j * e_count + e] = k2 as i32;
                k2_gu[0] = k2_gu[0].min(k2);
                k2_gu[1] = k2_gu[1].max(k2);
                at += tr_len;
                let row_key = part_key(&prefixes[e][j], Some(rc), None, "svh");
                let row = entry(&self.src, &mut self.host, &self.span, &row_key)?;
                if row.len() != ir * 2 {
                    return Err(WeightsError::UnexpectedTensor);
                }
                svh[(j * e_count + e) * ir * 2..(j * e_count + e + 1) * ir * 2]
                    .copy_from_slice(row);
            }
            let drow_key = part_key(&prefixes[e][2], dcols, Some(half), "suh");
            let drow = entry(&self.src, &mut self.host, &self.span, &drow_key)?;
            if drow.len() != (half[1] - half[0]) * 2 {
                return Err(WeightsError::UnexpectedTensor);
            }
            if rc[0] < half[0] || rc[1] > half[1] {
                return Err(WeightsError::UnexpectedShape);
            }
            let start = (rc[0] - half[0]) * 2;
            suh_d[e * ir * 2..(e + 1) * ir * 2]
                .copy_from_slice(&drow[start..start + ir * 2]);
        }
        remap[e_count] = e_count as i32;
        owner[e_count] = 0;
        self.w.buffers.push(buf);
        self.w.named.push(Named {
            name: format!("{p}.ffn.experts.rest_trellis"),
            ptr: base,
            len: total,
        });
        self.w.bytes += total as u64;
        let gate_ptr = self.upload(
            &format!("{p}.ffn.experts.rest_ptr0"),
            &u64_bytes(&ptrs[0..e_count]),
        )?;
        let up_ptr = self.upload(
            &format!("{p}.ffn.experts.rest_ptr1"),
            &u64_bytes(&ptrs[e_count..]),
        )?;
        let gate_k2 = self.upload(
            &format!("{p}.ffn.experts.rest_k20"),
            &i32_bytes(&k2s[0..e_count]),
        )?;
        let up_k2 = self.upload(
            &format!("{p}.ffn.experts.rest_k21"),
            &i32_bytes(&k2s[e_count..]),
        )?;
        let svh_g = self.upload(
            &format!("{p}.ffn.experts.rest_svh_g"),
            &svh[0..e_count * ir * 2],
        )?;
        let svh_u = self.upload(
            &format!("{p}.ffn.experts.rest_svh_u"),
            &svh[e_count * ir * 2..],
        )?;
        let suh_d = self.upload(&format!("{p}.ffn.experts.rest_suh_d"), &suh_d)?;
        let remap_ptr = self.upload(
            &format!("{p}.ffn.experts.rest_remap"),
            &i32_bytes(&remap),
        )?;
        let owner_ptr = self.upload(
            &format!("{p}.ffn.experts.rest_owner"),
            &i32_bytes(&owner),
        )?;
        Ok(Rest {
            gate_ptr,
            up_ptr,
            gate_k2,
            up_k2,
            svh_g,
            svh_u,
            suh_d,
            remap: remap_ptr,
            owner: owner_ptr,
            width: ir as u32,
            k2_gu,
            mine,
        })
    }

    fn block(
        &mut self,
        c: &Config,
        s: Split,
        p: &str,
        i: usize,
        n_experts: usize,
    ) -> Result<Layer, WeightsError> {
        let gl = s.groups(c);
        let ratio = c.compress_ratios.get(i).copied().unwrap_or(0);
        let mut lay = Layer {
            idx: i as u32,
            ratio: ratio as u8,
            hc_attn: [0; 3],
            hc_ffn: [0; 3],
            attn_norm: 0,
            ffn_norm: 0,
            wq_a: Linear::default(),
            q_norm: 0,
            wq_b: Linear::default(),
            wkv: Linear::default(),
            kv_norm: 0,
            sink: 0,
            wo_a: [Linear::default(); 4],
            groups: 4,
            wo_b: Linear::default(),
            comp_wkv: None,
            comp_wgate: None,
            comp_norm: 0,
            idx_wq_b: None,
            idx_proj: 0,
            idx_proj_h: 0,
            idx_wk: None,
            idx_k_norm: 0,
            gate_w: 0,
            gate_w_bf16: 0,
            gate_b: 0,
            gate_b_vl: 0,
            experts: Experts::default(),
            engram_wkv: None,
            engram_qk: 0,
        };
        for (k, part) in ["fn", "scale", "base"].iter().enumerate() {
            lay.hc_attn[k] = self.plain(&format!("{p}.hc_attn_{part}"), Some(DType::F32))?;
            lay.hc_ffn[k] = self.plain(&format!("{p}.hc_ffn_{part}"), Some(DType::F32))?;
        }
        lay.attn_norm = self.plain(&format!("{p}.attn_norm.weight"), None)?;
        lay.ffn_norm = self.plain(&format!("{p}.ffn_norm.weight"), None)?;
        lay.wq_a = self.linear(&format!("{p}.attn.wq_a"), None, None)?;
        lay.q_norm = self.plain(&format!("{p}.attn.q_norm.weight"), None)?;
        lay.wq_b = self.linear(&format!("{p}.attn.wq_b"), Some(s.wq_b(c)), None)?;
        lay.wkv = self.linear(&format!("{p}.attn.wkv"), None, None)?;
        lay.kv_norm = self.plain(&format!("{p}.attn.kv_norm.weight"), None)?;
        {
            let name = format!("{p}.attn.attn_sink");
            let key = plain_key(&name, Some(DType::F32))?;
            let all = entry(&self.src, &mut self.host, &self.span, &key)?;
            let (first, count) = s.head_span(c);
            lay.sink = upload(
                self.dev,
                &mut self.w,
                &name,
                &all[first * 4..first * 4 + count * 4],
            )?;
        }
        let ga = s.wo_a_groups(c);
        for g in 0..ga.1 {
            if g >= lay.wo_a.len() {
                return Err(WeightsError::UnexpectedShape);
            }
            let name = format!("{p}.attn.wo_a.slice.{}", ga.0 + g);
            lay.wo_a[g] = self.linear(&name, None, None)?;
        }
        lay.groups = ga.1 as u32;
        lay.wo_b = self.linear(
            &format!("{p}.attn.wo_b"),
            s.wo_b_cols(c),
            Some(s.range(gl * c.o_lora as usize)),
        )?;
        if s.pair.is_some() {
            lay.wq_b.plan_n = (s.heads(c) * c.head_dim as usize) as u32;
            lay.wo_b.plan_n = c.hidden;
        }
        if has_id(&c.kv_sources, i) {
            lay.comp_wkv = Some(self.linear(&format!("{p}.attn.compressor.wkv"), None, None)?);
            lay.comp_norm = self.plain(&format!("{p}.attn.compressor.norm.weight"), None)?;
            if ratio > 1 {
                lay.comp_wgate =
                    Some(self.linear(&format!("{p}.attn.compressor.wgate"), None, None)?);
            }
        }
        if has_id(&c.index_sources, i) {
            lay.idx_wq_b = Some(self.linear(&format!("{p}.attn.indexer.wq_b"), None, None)?);
            let name = format!("{p}.attn.indexer.weights_proj.weight");
            let key = plain_key(&name, Some(DType::F32))?;
            let f32s = entry(&self.src, &mut self.host, &self.span, &key)?;
            lay.idx_proj = upload(self.dev, &mut self.w, &name, f32s)?;
            self.aux.resize(f32s.len() / 2, 0);
            for k in 0..f32s.len() / 4 {
                let v = f32::from_le_bytes(f32s[4 * k..4 * k + 4].try_into().unwrap());
                let h = narrow_half(v);
                self.aux[2 * k..2 * k + 2].copy_from_slice(&h.to_le_bytes());
            }
            lay.idx_proj_h = upload(
                self.dev,
                &mut self.w,
                &format!("{p}.attn.indexer.weights_proj_h"),
                &self.aux,
            )?;
            if has_id(&c.kv_sources, i) {
                lay.idx_wk = Some(self.linear(&format!("{p}.attn.indexer.wk"), None, None)?);
                lay.idx_k_norm = self.plain(&format!("{p}.attn.indexer.k_norm.weight"), None)?;
            }
        }
        let want_bf16 = self.gate_bf16;
        let (gate_w, gate_w_bf16) = self.gate(&format!("{p}.ffn.gate.weight"), want_bf16)?;
        lay.gate_w = gate_w;
        lay.gate_w_bf16 = gate_w_bf16;
        lay.gate_b = self.plain(&format!("{p}.ffn.gate.bias"), Some(DType::F32))?;
        let xp = s.expert_parts(c);
        lay.experts = self.experts(
            p,
            n_experts,
            xp.half,
            xp.gu,
            xp.dcols,
            c.hidden as usize,
            xp.rest,
            s.pair,
        )?;
        if has_id(&c.engram_layers, i) {
            lay.engram_wkv = Some(self.linear(
                &format!("{p}.engram.wkv"),
                s.engram_cols(c),
                Some(s.range(s.engram_rows(c))),
            )?);
            if s.pair.is_some() {
                if let Some(w) = lay.engram_wkv.as_mut() {
                    w.plan_n = ((c.hc_mult as usize + 1) * c.hidden as usize) as u32;
                }
            }
            let q_name = format!("{p}.engram.q_weight");
            let k_name = format!("{p}.engram.k_weight");
            let q_key = plain_key(&q_name, Some(DType::F32))?;
            let mut q = entry(&self.src, &mut self.host, &self.span, &q_key)?.to_vec();
            let k_key = plain_key(&k_name, Some(DType::F32))?;
            let k = entry(&self.src, &mut self.host, &self.span, &k_key)?;
            if q.len() != k.len() {
                return Err(WeightsError::UnexpectedTensor);
            }
            for j in 0..q.len() / 4 {
                let a = f32::from_le_bytes(q[4 * j..4 * j + 4].try_into().unwrap());
                let b = f32::from_le_bytes(k[4 * j..4 * j + 4].try_into().unwrap());
                q[4 * j..4 * j + 4].copy_from_slice(&(a * b).to_le_bytes());
            }
            lay.engram_qk = upload(self.dev, &mut self.w, &format!("{p}.engram.qk"), &q)?;
        }
        Ok(lay)
    }
}

/// Every tensor of rank `s` on device `dev`, from `src` (weights.py _load, in its order).
pub fn load<D: Device>(
    dev: &mut D,
    src: Source<'_>,
    c: &Config,
    s: Split,
    dspark: bool,
    load_direct: bool,
    gate_bf16: bool,
) -> Result<Weights<D::Buffer>, WeightsError> {
    let mut l = Loader::new(dev, src, load_direct, gate_bf16);
    let embed = l.plain("embed.weight", None)?;
    l.w.embed = embed;
    let norm = l.plain("norm.weight", None)?;
    l.w.norm = norm;
    let vr = s.head_cols(c);
    let head = l.linear("head", Some(vr), None)?;
    l.w.head = head;
    if s.pair.is_some() {
        l.w.head.plan_n = s.vocab(c) as u32;
    }
    l.w.vocab_lo = vr[0];
    l.w.vocab_hi = vr[1];
    let mut layers = Vec::with_capacity(c.layers as usize);
    for i in 0..c.layers as usize {
        let p = format!("layers.{i}");
        layers.push(l.block(c, s, &p, i, c.experts as usize)?);
    }
    l.w.layers = layers;
    if dspark && c.dspark_block > 0 {
        if c.mtp_layers == 0 {
            return Err(WeightsError::BadDraftLayers);
        }
        let tp2 = Split::new(s.rank, s.world);
        let mut blocks = Vec::with_capacity(c.mtp_layers as usize);
        for j in 0..c.mtp_layers as usize {
            let p = format!("mtp.{j}");
            blocks.push(l.block(c, tp2, &p, c.layers as usize + j, c.dspark_experts as usize)?);
        }
        let last = format!("mtp.{}", c.mtp_layers as usize - 1);
        let main_proj = l.linear("mtp.0.main_proj", None, None)?;
        let main_norm = l.plain("mtp.0.main_norm.weight", None)?;
        let norm = l.plain(&format!("{last}.norm.weight"), None)?;
        let markov_embed = l.plain(&format!("{last}.markov_head.embed.weight"), None)?;
        let markov_head = l.plain(&format!("{last}.markov_head.head.weight"), None)?;
        let conf = l.plain(&format!("{last}.confidence_head.proj.weight"), None)?;
        l.w.dspark = Some(DSpark {
            blocks,
            main_proj,
            main_norm,
            norm,
            markov_embed,
            markov_head,
            conf,
        });
    }
    if l.span_bytes > 0 {
        eprintln!(
            "rank cache: {:.1} GiB of expert entries read whole in {:.1} s",
            l.span_bytes as f64 / (1u64 << 30) as f64,
            l.span_ns as f64 / 1e9
        );
    }
    Ok(l.w)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::fs;
    use std::path::{Path as FsPath, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::checkpoint::{Key, Part};
    use crate::rank_cache::{self, DType as RcDType, MAGIC};
    use crate::rank_wants::wants;

    static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "tf-weights-{tag}-{}-{n}",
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

    fn write_cache(
        dir: &FsPath,
        name: &str,
        entries: &[(String, RcDType, Vec<usize>, Vec<u8>)],
    ) -> PathBuf {
        let mut data = Vec::new();
        let mut rows = Vec::new();
        for (key, dtype, shape, bytes) in entries {
            let numel: usize = shape.iter().product();
            assert_eq!(
                bytes.len(),
                numel * dtype.size(),
                "bytes for {key}"
            );
            let offset = data.len() as u64;
            data.extend_from_slice(bytes);
            rows.push((
                key.as_bytes().to_vec(),
                *dtype,
                shape.clone(),
                offset,
                bytes.len() as u64,
            ));
        }
        let index = rank_cache::write_index(&rows).unwrap();
        let data_end = data.len() as u64;
        let mut file = data;
        file.extend_from_slice(&index);
        file.extend_from_slice(&data_end.to_le_bytes());
        file.extend_from_slice(MAGIC);
        let path = dir.join(name);
        fs::write(&path, &file).unwrap();
        path
    }

    fn fnv(key: &str) -> u64 {
        let mut h: u64 = 1469598103934665603;
        for b in key.bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(1099511628211);
        }
        h
    }

    fn pattern(key: &str, len: usize) -> Vec<u8> {
        let h = fnv(key);
        (0..len)
            .map(|i| (h.wrapping_add(i as u64 * 31) % 251) as u8)
            .collect()
    }

    fn u16_le(values: &[u16]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    fn test_config() -> Config {
        Config {
            vocab: 512,
            hidden: 512,
            layers: 1,
            heads: 4,
            head_dim: 128,
            rope_dim: 16,
            q_lora: 128,
            o_lora: 128,
            o_groups: 2,
            experts: 2,
            topk: 1,
            expert_width: 256,
            compress_ratios: vec![2, 1],
            kv_sources: vec![0],
            index_sources: vec![0],
            index_heads: 2,
            index_dim: 128,
            index_topk: 3,
            engram_layers: vec![0],
            engram_rows: vec![0],
            engram_max_ngram: 3,
            engram_heads: 2,
            engram_head_dim: 64,
            mtp_layers: 1,
            dspark_block: 3,
            dspark_targets: vec![5],
            dspark_experts: 1,
            dspark_topk: 1,
            ..Config::default()
        }
    }

    fn build_cache(c: &Config, s: Split) -> (TempDir, PathBuf) {
        let dir = TempDir::new("load");
        let ws = wants(c, s, true).unwrap();
        let mut tr_shapes: HashMap<(String, Option<[usize; 2]>, Option<[usize; 2]>), (usize, usize)> =
            HashMap::new();
        for w in &ws {
            let k = Key::parse(&w.key).unwrap();
            if k.part == Some(Part::Tr) {
                let k16 = w.k16.unwrap();
                let n16 = w
                    .n16
                    .unwrap_or_else(|| if k.name.contains("engram") { 16 } else { 8 });
                tr_shapes.insert((k.name.to_string(), k.cols, k.rows), (k16, n16));
            }
        }
        let mut entries = Vec::new();
        for w in &ws {
            let k = Key::parse(&w.key).unwrap();
            let (dtype, shape, bytes) = match k.part {
                None => {
                    let (dt, n) = match w.dtype {
                        Some(RcDType::F32) => (RcDType::F32, 8usize),
                        Some(RcDType::F16) => (RcDType::F16, 8usize),
                        None => (RcDType::Bf16, 8usize),
                        _ => unreachable!(),
                    };
                    let len = n * dt.size();
                    let bytes = match w.key.as_str() {
                        "layers.0.attn.indexer.weights_proj.weight|torch.float32" => {
                            let vals = [
                                0.0f32,
                                1.0,
                                -2.0,
                                0.5,
                                1.00048828125,
                                1.0009765625,
                                65504.0,
                                65536.0,
                            ];
                            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
                        }
                        "layers.0.engram.q_weight|torch.float32" => {
                            let vals = [2.0f32; 8];
                            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
                        }
                        "layers.0.engram.k_weight|torch.float32" => {
                            let vals = [3.0f32; 8];
                            vals.iter().flat_map(|v| v.to_le_bytes()).collect()
                        }
                        _ => pattern(&w.key, len),
                    };
                    (dt, vec![n], bytes)
                }
                Some(Part::Tr) => {
                    let (k16, n16) = tr_shapes[&(k.name.to_string(), k.cols, k.rows)];
                    let shape = vec![k16, n16, 32];
                    let len = k16 * n16 * 32 * 2;
                    (RcDType::I16, shape, pattern(&w.key, len))
                }
                Some(Part::Suh) => {
                    let (k16, _) = tr_shapes[&(k.name.to_string(), k.cols, k.rows)];
                    let n = k16 * 16;
                    (RcDType::F16, vec![n], pattern(&w.key, n * 2))
                }
                Some(Part::Svh) => {
                    let (_, n16) = tr_shapes[&(k.name.to_string(), k.cols, k.rows)];
                    let n = n16 * 16;
                    (RcDType::F16, vec![n], pattern(&w.key, n * 2))
                }
            };
            entries.push((w.key.clone(), dtype, shape, bytes));
        }
        let path = write_cache(&dir.0, "rank0of1-synthetic.bin", &entries);
        (dir, path)
    }

    struct FakeBuffer {
        ptr: u64,
        data: Vec<u8>,
    }

    struct FakeDevice {
        next_ptr: u64,
    }

    impl FakeDevice {
        fn new() -> Self {
            Self {
                next_ptr: 0x1000_0000,
            }
        }
    }

    impl Device for FakeDevice {
        type Buffer = FakeBuffer;

        fn alloc(&mut self, bytes: usize) -> Result<Self::Buffer, WeightsError> {
            let ptr = self.next_ptr;
            let step = ((bytes as u64 + 4095) & !4095).max(4096);
            self.next_ptr = self.next_ptr.checked_add(step).unwrap();
            Ok(FakeBuffer {
                ptr,
                data: vec![0u8; bytes],
            })
        }

        fn ptr(&self, b: &Self::Buffer) -> u64 {
            b.ptr
        }

        fn upload(
            &mut self,
            b: &mut Self::Buffer,
            at: usize,
            bytes: &[u8],
        ) -> Result<(), WeightsError> {
            if at + bytes.len() > b.data.len() {
                return Err(WeightsError::BadSize);
            }
            b.data[at..at + bytes.len()].copy_from_slice(bytes);
            Ok(())
        }
    }

    fn named<'a>(w: &'a Weights<FakeBuffer>, name: &str) -> &'a Named {
        w.named
            .iter()
            .find(|n| n.name == name)
            .unwrap_or_else(|| panic!("missing named {name}"))
    }

    fn bytes_of<'a>(w: &'a Weights<FakeBuffer>, name: &str) -> &'a [u8] {
        let n = named(w, name);
        let b = w
            .buffers
            .iter()
            .find(|b| b.ptr == n.ptr)
            .unwrap_or_else(|| panic!("missing buffer for {name}"));
        &b.data[..n.len]
    }

    #[test]
    fn strips_each_128_column_blocks_tiles_in_k_order() {
        let src: Vec<u8> = (0..32).collect();
        let mut out = vec![0u8; 32];
        strips(&src, &mut out, 2, 16, 1);
        let want: [u8; 32] = [
            0, 1, 2, 3, 4, 5, 6, 7, 16, 17, 18, 19, 20, 21, 22, 23, 8, 9, 10, 11, 12, 13, 14,
            15, 24, 25, 26, 27, 28, 29, 30, 31,
        ];
        assert_eq!(out, want);
    }

    #[test]
    fn rank_cache_span_reads_entries_whole_and_falls_back() {
        let dir = TempDir::new("span");
        let entries = vec![
            ("before".to_string(), RcDType::U8, vec![5000], vec![1u8; 5000]),
            ("first".to_string(), RcDType::U8, vec![3000], vec![2u8; 3000]),
            (
                "middle".to_string(),
                RcDType::U8,
                vec![70001],
                vec![3u8; 70001],
            ),
            ("last".to_string(), RcDType::U8, vec![4096], vec![4u8; 4096]),
            ("after".to_string(), RcDType::U8, vec![9000], vec![5u8; 9000]),
        ];
        let path = write_cache(&dir.0, "rank0of1-span.bin", &entries);
        let ix = rank_cache::open(&path).unwrap();
        let file = fs::File::open(&path).unwrap();

        struct NoDevice;
        impl Device for NoDevice {
            type Buffer = ();
            fn alloc(&mut self, _bytes: usize) -> Result<(), WeightsError> {
                Ok(())
            }
            fn ptr(&self, _b: &()) -> u64 {
                0
            }
            fn upload(
                &mut self,
                _b: &mut (),
                _at: usize,
                _bytes: &[u8],
            ) -> Result<(), WeightsError> {
                Ok(())
            }
        }
        let mut dev = NoDevice;
        let mut l = Loader::new(&mut dev, Source::Cache { file: &file, index: &ix }, true, false);

        let first = ix.get("first").unwrap();
        let last = ix.get("last").unwrap();
        l.begin_span(first.offset, last.offset + last.bytes);
        assert!(l.span.len > 0);
        for (key, len, fill) in [
            ("first", 3000usize, 2u8),
            ("middle", 70001, 3),
            ("last", 4096, 4),
        ] {
            let got = l.spanned(key).unwrap();
            assert_eq!(got.len(), len);
            assert!(got.iter().all(|&b| b == fill));
        }
        assert!(l.spanned("before").is_none());
        assert!(l.spanned("after").is_none());
        let before = l.entry("before").unwrap();
        assert_eq!(before.len(), 5000);
        assert!(before.iter().all(|&b| b == 1));
        l.end_span();
        assert!(l.spanned("first").is_none());

        // reads in pieces smaller than the span: the file's bytes, as a buffered read sees them
        let mut pieces = vec![0u8; 12 * pack_read::ALIGNMENT];
        read_whole(
            l.direct.as_mut().unwrap(),
            &mut pieces,
            0,
            pack_read::ALIGNMENT,
        )
        .unwrap();
        let mut buffered = vec![0u8; 12 * pack_read::ALIGNMENT];
        file.read_exact_at(&mut buffered, 0).unwrap();
        assert_eq!(pieces, buffered);

        // a span that runs past the end of the file is given up, and its entries are still read one by one
        let after = ix.get("after").unwrap();
        l.begin_span(after.offset, after.offset + after.bytes + (1 << 20));
        assert_eq!(l.span.len, 0);
        let tail = l.entry("after").unwrap();
        assert_eq!(tail.len(), 9000);
        assert!(tail.iter().all(|&b| b == 5));
    }

    #[test]
    fn load_uploads_layers_experts_engram_and_dspark() {
        let c = test_config();
        let s = Split::new(0, 1);
        let (dir, path) = build_cache(&c, s);
        let ix = rank_cache::open(&path).unwrap();
        let file = fs::File::open(&path).unwrap();
        let mut dev = FakeDevice::new();
        let w = load(
            &mut dev,
            Source::Cache {
                file: &file,
                index: &ix,
            },
            &c,
            s,
            true,
            true,
            true,
        )
        .unwrap();
        drop(dir);

        // top level
        assert_eq!(w.embed, named(&w, "embed.weight").ptr);
        assert_eq!(w.norm, named(&w, "norm.weight").ptr);
        assert_eq!(w.head.k, 512);
        assert_eq!(w.head.n, 512);
        assert_eq!(w.head.k2, 4);
        assert_eq!(w.head.plan_n, 0);
        assert_eq!((w.vocab_lo, w.vocab_hi), (0, 512));
        assert_eq!(w.layers.len(), 1);

        // layer 0 linears and plain tensors
        let lay = &w.layers[0];
        assert_eq!(lay.idx, 0);
        assert_eq!(lay.ratio, 2);
        assert_eq!(lay.gate_b_vl, 0);
        assert_eq!(lay.wq_a.k, 512);
        assert_eq!(lay.wq_a.n, 128);
        assert_eq!(lay.wq_a.k2, 4);
        assert_eq!(lay.wq_b.k, 128);
        assert_eq!(lay.wq_b.n, 512);
        assert_eq!(lay.wq_b.plan_n, 0);
        assert_eq!(lay.wkv.k, 512);
        assert_eq!(lay.wkv.n, 128);
        assert_eq!(lay.groups, 2);
        assert_eq!(lay.wo_a[0].k, 256);
        assert_eq!(lay.wo_a[0].n, 128);
        assert_eq!(lay.wo_a[1].k, 256);
        assert_eq!(lay.wo_b.k, 256);
        assert_eq!(lay.wo_b.n, 512);
        assert_eq!(lay.wo_b.plan_n, 0);
        assert!(lay.comp_wkv.is_some());
        assert!(lay.comp_wgate.is_some());
        assert!(lay.idx_wq_b.is_some());
        assert!(lay.idx_wk.is_some());
        assert_eq!(lay.idx_proj, named(&w, "layers.0.attn.indexer.weights_proj.weight").ptr);
        let ew = lay.engram_wkv.unwrap();
        assert_eq!((ew.k, ew.n, ew.plan_n), (256, 256, 0));

        // wq_a's trellis in strips layout
        let key = "layers.0.attn.wq_a|None|None|tr";
        let src = pattern(key, 32 * 8 * 32 * 2);
        let mut want = vec![0u8; src.len()];
        strips(&src, &mut want, 32, 8, 64);
        assert_eq!(bytes_of(&w, "layers.0.attn.wq_a.words"), want.as_slice());

        // attn_sink is sliced to this rank's heads (4 f32 here)
        let sink = bytes_of(&w, "layers.0.attn.attn_sink");
        assert_eq!(sink.len(), 16);
        let sink_src = pattern("layers.0.attn.attn_sink|torch.float32", 32);
        assert_eq!(sink, &sink_src[..16]);

        // idx_proj_h: f32 -> f16 round to nearest even (including ties and overflow to inf)
        let h = bytes_of(&w, "layers.0.attn.indexer.weights_proj_h");
        let want_half = u16_le(&[
            0x0000, 0x3c00, 0xc000, 0x3800, 0x3c00, 0x3c01, 0x7bff, 0x7c00,
        ]);
        assert_eq!(h, want_half.as_slice());

        // engram_qk is q * k in f32
        let qk = bytes_of(&w, "layers.0.engram.qk");
        assert_eq!(qk.len(), 32);
        for c in qk.chunks_exact(4) {
            assert_eq!(f32::from_le_bytes(c.try_into().unwrap()), 6.0);
        }

        // experts: trellis order, tables and sign stacks
        let ex = &lay.experts;
        assert_eq!(ex.count, 3);
        assert_eq!(ex.dims, 512);
        assert_eq!(ex.width, 256);
        assert_eq!(ex.down_k, 256);
        assert_eq!(ex.down_n, 512);
        assert_eq!(ex.k2_gu, [4, 4]);
        assert_eq!(ex.k2_d, [4, 4]);
        let trellis = bytes_of(&w, "layers.0.ffn.experts.trellis");
        assert_eq!(trellis.len(), 9 * 32768);
        assert_eq!(named(&w, "layers.0.ffn.experts.trellis").ptr, ex.trellis);
        let base = ex.trellis;
        let decode_u64 = |name: &str| -> Vec<u64> {
            bytes_of(&w, name)
                .chunks_exact(8)
                .map(|c| u64::from_ne_bytes(c.try_into().unwrap()))
                .collect()
        };
        let ptr0 = decode_u64("layers.0.ffn.experts.ptr0");
        let ptr1 = decode_u64("layers.0.ffn.experts.ptr1");
        let ptr2 = decode_u64("layers.0.ffn.experts.ptr2");
        assert_eq!(
            ptr0,
            vec![base, base + 32768, base + 2 * 32768]
        );
        assert_eq!(
            ptr1,
            vec![base + 3 * 32768, base + 4 * 32768, base + 5 * 32768]
        );
        assert_eq!(
            ptr2,
            vec![base + 6 * 32768, base + 7 * 32768, base + 8 * 32768]
        );
        assert_eq!(ex.shared_gate, [ptr0[2], 32768]);
        assert_eq!(ex.shared_up, [ptr1[2], 32768]);
        assert_eq!(ex.shared_down, [ptr2[2], 32768]);
        for j in 0..3 {
            let k2 = bytes_of(&w, &format!("layers.0.ffn.experts.k2{j}"));
            assert_eq!(k2, i32_bytes(&[4, 4, 4]).as_slice());
        }
        let e_count = 3usize;
        let tr_len = 32768usize;
        for j in 0..3usize {
            for e in 0..e_count {
                let ep = if e < 2 {
                    format!("layers.0.ffn.experts.{e}")
                } else {
                    "layers.0.ffn.shared_experts".to_string()
                };
                let prefix = format!("{ep}.{}", ["w1", "w3", "w2"][j]);
                let (cols, rows) = match j {
                    0 | 1 => (Some([0, 256]), None),
                    _ => (None, Some([0, 256])),
                };
                let key = part_key(&prefix, cols, rows, "tr");
                let seg = &trellis[(j * e_count + e) * tr_len..(j * e_count + e + 1) * tr_len];
                assert_eq!(seg, pattern(&key, tr_len).as_slice());
            }
        }
        let suh_g = bytes_of(&w, "layers.0.ffn.experts.suh_g");
        assert_eq!(suh_g.len(), e_count * 512 * 2);
        for e in 0..e_count {
            let ep = if e < 2 {
                format!("layers.0.ffn.experts.{e}")
            } else {
                "layers.0.ffn.shared_experts".to_string()
            };
            let key = part_key(&format!("{ep}.w1"), Some([0, 256]), None, "suh");
            assert_eq!(
                &suh_g[e * 1024..(e + 1) * 1024],
                pattern(&key, 1024).as_slice()
            );
        }
        let suh_d = bytes_of(&w, "layers.0.ffn.experts.suh_d");
        assert_eq!(suh_d.len(), e_count * 256 * 2);
        for e in 0..e_count {
            let ep = if e < 2 {
                format!("layers.0.ffn.experts.{e}")
            } else {
                "layers.0.ffn.shared_experts".to_string()
            };
            let key = part_key(&format!("{ep}.w2"), None, Some([0, 256]), "suh");
            assert_eq!(
                &suh_d[e * 512..(e + 1) * 512],
                pattern(&key, 512).as_slice()
            );
        }
        let svh_d = bytes_of(&w, "layers.0.ffn.experts.svh_d");
        assert_eq!(svh_d.len(), e_count * 512 * 2);
        for e in 0..e_count {
            let ep = if e < 2 {
                format!("layers.0.ffn.experts.{e}")
            } else {
                "layers.0.ffn.shared_experts".to_string()
            };
            let key = part_key(&format!("{ep}.w2"), None, Some([0, 256]), "svh");
            assert_eq!(
                &svh_d[e * 1024..(e + 1) * 1024],
                pattern(&key, 1024).as_slice()
            );
        }

        // DSpark: one TP2 block and its heads
        let d = w.dspark.as_ref().unwrap();
        assert_eq!(d.blocks.len(), 1);
        assert_eq!(d.blocks[0].idx, 1);
        assert_eq!(d.blocks[0].ratio, 1);
        assert_eq!(d.blocks[0].experts.count, 2);
        assert_eq!(d.main_proj.k, 512);
        assert_eq!(d.main_proj.n, 512);
        assert_eq!(d.main_norm, named(&w, "mtp.0.main_norm.weight").ptr);
        assert_eq!(d.norm, named(&w, "mtp.0.norm.weight").ptr);
        assert_eq!(d.markov_embed, named(&w, "mtp.0.markov_head.embed.weight").ptr);
        assert_eq!(d.markov_head, named(&w, "mtp.0.markov_head.head.weight").ptr);
        assert_eq!(d.conf, named(&w, "mtp.0.confidence_head.proj.weight").ptr);

        let sum: u64 = w.named.iter().map(|n| n.len as u64).sum();
        assert_eq!(w.bytes, sum);
    }

    #[test]
    fn narrow_half_rounds_ties_to_even_and_underflows_exactly() {
        assert_eq!(narrow_half(0.0), 0x0000);
        assert_eq!(narrow_half(-0.0), 0x8000);
        assert_eq!(narrow_half(1.0), 0x3c00);
        assert_eq!(narrow_half(-2.0), 0xc000);
        assert_eq!(narrow_half(0.5), 0x3800);
        assert_eq!(narrow_half(1.00048828125), 0x3c00);
        assert_eq!(narrow_half(1.0009765625), 0x3c01);
        assert_eq!(narrow_half(65504.0), 0x7bff);
        assert_eq!(narrow_half(65536.0), 0x7c00);
        assert_eq!(narrow_half(f32::from_bits(0x3380_0000)), 0x0001);
        assert_eq!(narrow_half(f32::from_bits(0x3380_0001)), 0x0001);
        assert_eq!(narrow_half(f32::INFINITY), 0x7c00);
        assert_eq!(narrow_half(f32::NEG_INFINITY), 0xfc00);
    }
}

// Domain submodules.
pub mod carveout;
pub mod catalog;
pub mod checkpoint;
pub mod checkpoint_drop;
pub mod checkpoint_metadata;
pub mod engram;
pub mod engram_aio;
pub mod engram_io;
pub mod engram_manifest;
pub mod engram_pack;
pub mod engram_tables;
pub mod ex_stacks;
pub mod exl3_layout;
pub mod float_linear;
pub mod load;
pub mod mesh_shard;
pub mod named;
pub mod names;
pub mod pack;
pub mod pack_read;
pub mod partition;
pub mod plan;
pub mod plan_release;
pub mod prepare;
pub mod prepared;
pub mod prepared_geometry;
pub mod prepared_json;
pub mod prepared_only;
pub mod projection;
pub mod rank_cache;
pub mod rank_wants;
pub mod release_shard;
pub mod release_split;
pub mod stage;
pub mod stage_range;
pub mod stage_release;
