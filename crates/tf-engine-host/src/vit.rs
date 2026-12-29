#![allow(non_upper_case_globals)]
//! The vision tower and aligner (DeepSeek's MIT reference vision.py; the served lane's Tower.encode / span_rows) on the
//! GPU, each step the op torch runs in the lane so every intermediate has its bytes: the patch embed and the bias
//! linears by torch's cuBLASLt calls (cublaslt.rs), the bias-free MLP linears by its cublasGemmEx (cublas.rs), RMSNorm
//! by the port's torch-order kernel (exact.rs), the attention by torch's own fp32 memory-efficient kernel (fmha.rs),
//! the rest (2D RoPE tables, rotary, silu * up, unfold, gelu, the span) in dsv41_ops.cu at torch's rounding points.
//! Rank 0 runs it; the span rows go into the prompt in place of the image tokens' embeddings.
//! Mirrors `families/dsv41/vit.zig`.

use std::ffi::{c_int, c_ulonglong, c_void};
use std::fmt;
use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use tf_safetensors::{DType, Header, SafetensorsError};

use crate::cublas::{Blas, CublasError};
use crate::cublaslt::{CublasLtError, Lt};
use crate::cuda_abi::Dim3;
use crate::cuda_driver::{CudaError, Driver};
use crate::cuda_launch::{Args, Config};
use crate::cuda_memory::DeviceBuffer;
use crate::cuda_runtime::{Module, Stream};
use crate::exact::{Exact, ExactError};
use crate::fmha::{Fmha, FmhaError};
use crate::picture::{self, Grid, TokenType};

pub const dim: usize = 1024;
pub const heads: usize = 16;
pub const layers: usize = 32;
pub const inter: usize = 2816;
pub const patch_in: usize = 3 * 14 * 14;
pub const model_dim: usize = 5120;
pub const unfold_dim: usize = dim * 9;
pub const eps: f32 = 1e-6;
pub const theta: f32 = 10000.0;

pub const K_ROPE: &str = "tf_ds_vrope_kernel";
pub const K_ROT: &str = "tf_ds_vrot_kernel";
pub const K_TO_BF16: &str = "tf_ds_f32_to_bf16_kernel";
pub const K_ADD: &str = "tf_ds_add_bf16_kernel";
pub const K_SILU_MUL: &str = "tf_ds_vsilu_mul_kernel";
pub const K_UNFOLD: &str = "tf_ds_vunfold3_kernel";
pub const K_GELU: &str = "tf_ds_vgelu_kernel";
pub const K_SPAN: &str = "tf_ds_vspan_kernel";

/// The kernel symbols resolved from the vision ops image.
pub const KERNELS: [&str; 8] = [
    K_ROPE, K_ROT, K_TO_BF16, K_ADD, K_SILU_MUL, K_UNFOLD, K_GELU, K_SPAN,
];

const NAMES: [&str; 8] = [
    "attn.wqkv.weight",
    "attn.wqkv.bias",
    "attn.wo.weight",
    "attn.wo.bias",
    "norm1.weight",
    "norm2.weight",
    "mlp.w1.weight",
    "mlp.w2.weight",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Block {
    pub norm1: u64,
    pub wqkv: u64,
    pub bqkv: u64,
    pub wo: u64,
    pub bo: u64,
    pub norm2: u64,
    pub w1: u64,
    pub w2: u64,
}

/// One step's output a gate checks (None: no probe): patch embed, each block, the final norm, the aligner rows.
pub struct Probe {
    pub ctx: *mut c_void,
    pub f: fn(*mut c_void, &str, usize, u64, usize) -> Result<(), VitError>,
}

impl Probe {
    pub fn call(
        p: Option<&Probe>,
        what: &str,
        index: usize,
        ptr: u64,
        bytes: usize,
    ) -> Result<(), VitError> {
        match p {
            Some(x) => (x.f)(x.ctx, what, index, ptr, bytes),
            None => Ok(()),
        }
    }
}

#[derive(Debug)]
pub enum VitError {
    NoWeightMap,
    MissingVisionTensor,
    SpanTooLong,
    MissingKernel(String),
    Overflow,
    Io(std::io::Error),
    Json(String),
    Safetensors(SafetensorsError),
    Cuda(CudaError),
    Cublas(CublasError),
    CublasLt(CublasLtError),
    Exact(ExactError),
    Fmha(FmhaError),
}

impl fmt::Display for VitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            VitError::NoWeightMap => f.write_str("vit: model.safetensors.index.json has no weight_map"),
            VitError::MissingVisionTensor => f.write_str("vit: a vision tensor is missing"),
            VitError::SpanTooLong => f.write_str("vit: image span exceeds 4096 tokens"),
            VitError::MissingKernel(n) => write!(f, "vit: kernel symbol {n} missing"),
            VitError::Overflow => f.write_str("vit: shape overflows the kernel's 32-bit fields"),
            VitError::Io(e) => write!(f, "vit: I/O error: {e}"),
            VitError::Json(e) => write!(f, "vit: JSON error: {e}"),
            VitError::Safetensors(e) => write!(f, "vit: safetensors error: {e:?}"),
            VitError::Cuda(e) => write!(f, "vit: CUDA error: {e:?}"),
            VitError::Cublas(e) => write!(f, "vit: cuBLAS error: {e}"),
            VitError::CublasLt(e) => write!(f, "vit: {e}"),
            VitError::Exact(e) => write!(f, "vit: {e}"),
            VitError::Fmha(e) => write!(f, "vit: {e}"),
        }
    }
}

impl std::error::Error for VitError {}

impl From<std::io::Error> for VitError {
    fn from(value: std::io::Error) -> Self {
        VitError::Io(value)
    }
}

impl From<SafetensorsError> for VitError {
    fn from(value: SafetensorsError) -> Self {
        VitError::Safetensors(value)
    }
}

impl From<CudaError> for VitError {
    fn from(value: CudaError) -> Self {
        VitError::Cuda(value)
    }
}

impl From<CublasError> for VitError {
    fn from(value: CublasError) -> Self {
        VitError::Cublas(value)
    }
}

impl From<CublasLtError> for VitError {
    fn from(value: CublasLtError) -> Self {
        VitError::CublasLt(value)
    }
}

impl From<ExactError> for VitError {
    fn from(value: ExactError) -> Self {
        VitError::Exact(value)
    }
}

impl From<FmhaError> for VitError {
    fn from(value: FmhaError) -> Self {
        VitError::Fmha(value)
    }
}

/// Round `x` up to a multiple of `a` (a power of two; 0 stays 0).
pub fn align_up(x: usize, a: usize) -> usize {
    x.div_ceil(a) * a
}

/// A shard's open file, parsed header and data-region start (8 + the header's length).
struct SourceFile {
    file: File,
    header: Header,
    data_start: u64,
}

impl SourceFile {
    fn open(path: &Path) -> Result<SourceFile, VitError> {
        let file = File::open(path)?;
        let size = file.metadata()?.len();
        if size < 8 {
            return Err(SafetensorsError::BadSafetensors.into());
        }
        let mut prefix = [0u8; 8];
        file.read_exact_at(&mut prefix, 0)?;
        let header_len = u64::from_le_bytes(prefix);
        let header_len = tf_safetensors::header_size(header_len, size)?;
        let mut text = vec![0u8; header_len];
        file.read_exact_at(&mut text, 8)?;
        let data_len = usize::try_from(size - 8 - header_len as u64)
            .map_err(|_| SafetensorsError::BadSafetensors)?;
        let header = tf_safetensors::parse_header(&text, data_len)?;
        Ok(SourceFile {
            file,
            header,
            data_start: 8 + header_len as u64,
        })
    }
}

/// A tensor header entry in one of the sources, with the shard index and byte range to read.
pub struct TensorRef<'a> {
    pub dtype: DType,
    pub shape: &'a [usize],
    pub file: usize,
    pub begin: usize,
    pub end: usize,
}

impl TensorRef<'_> {
    pub fn len(&self) -> usize {
        self.end - self.begin
    }

    pub fn is_empty(&self) -> bool {
        self.begin == self.end
    }
}

/// The checkpoint's shards that hold the vision tensors, by model.safetensors.index.json's weight_map.
pub struct Sources {
    files: Vec<SourceFile>,
    paths: Vec<PathBuf>,
}

impl Sources {
    pub fn open(dir: &Path) -> Result<Sources, VitError> {
        let text = std::fs::read(dir.join("model.safetensors.index.json"))?;
        let parsed = tf_json::parse(&text).map_err(VitError::Json)?;
        let map = parsed.as_object().ok_or(VitError::NoWeightMap)?;
        let wm = map
            .get(b"weight_map")
            .and_then(|v| v.as_object())
            .ok_or(VitError::NoWeightMap)?;
        let mut paths: Vec<PathBuf> = Vec::new();
        let mut files: Vec<SourceFile> = Vec::new();
        for (k, v) in wm.iter() {
            if !(k.starts_with(b"vision.")
                || k.starts_with(b"aligner.")
                || k.starts_with(b"image_"))
            {
                continue;
            }
            let fname = v.as_str().ok_or(VitError::NoWeightMap)?;
            let fname = std::str::from_utf8(fname).map_err(|_| SafetensorsError::BadSafetensors)?;
            if paths
                .iter()
                .any(|p| p.to_string_lossy().ends_with(fname))
            {
                continue;
            }
            let path = dir.join(fname);
            let sf = SourceFile::open(&path)?;
            paths.push(path);
            files.push(sf);
        }
        Ok(Sources { files, paths })
    }

    /// The unique shard paths opened, in weight_map order.
    pub fn paths(&self) -> &[PathBuf] {
        &self.paths
    }

    pub fn get(&self, name: &str) -> Option<TensorRef<'_>> {
        for (i, sf) in self.files.iter().enumerate() {
            if let Some(e) = sf.header.get(name.as_bytes()) {
                return Some(TensorRef {
                    dtype: e.dtype,
                    shape: &e.shape[..e.rank as usize],
                    file: i,
                    begin: e.begin,
                    end: e.end,
                });
            }
        }
        None
    }

    /// Reads the tensor's bytes through positional reads, out of the file into plain memory first.
    pub fn read(&self, t: &TensorRef<'_>) -> Result<Vec<u8>, VitError> {
        let sf = &self.files[t.file];
        let mut buf = vec![0u8; t.len()];
        if !buf.is_empty() {
            sf.file.read_exact_at(&mut buf, sf.data_start + t.begin as u64)?;
        }
        Ok(buf)
    }

    /// Closes every shard (Drop does the same).
    pub fn close(self) {
        drop(self);
    }
}

/// The workspace's parts for n patches and l cells (each 256-byte aligned).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Work {
    /// bf16 [n, 1024]: the residual stream
    pub x: u64,
    /// bf16 [n, 1024]: a norm's output, then attention's bf16 output
    pub h: u64,
    /// bf16 [n, 3072]
    pub qkv: u64,
    pub q32: u64,
    pub k32: u64,
    pub v32: u64,
    /// fp32 [n, 1024] each
    pub o32: u64,
    /// bf16 [n, 1024]: wo's and w2's output
    pub a: u64,
    /// bf16 [n, 5632]
    pub gu: u64,
    /// bf16 [n, 2816]
    pub m: u64,
    /// fp32 [n, 32] each
    pub cos: u64,
    pub sin: u64,
    /// bf16 [n, 588]
    pub patches: u64,
    /// bf16 [9216, l]
    pub unfold: u64,
    /// bf16 [l, 5120]
    pub a1: u64,
    /// bf16 [l, 5120]: the aligner's output
    pub rows: u64,
    /// total workspace bytes
    pub bytes: usize,
}

impl Work {
    pub fn plan(base: u64, n: usize, l: usize) -> Work {
        let sizes = [
            n * dim * 2,
            n * dim * 2,
            n * 3 * dim * 2,
            n * dim * 4,
            n * dim * 4,
            n * dim * 4,
            n * dim * 4,
            n * dim * 2,
            n * 2 * inter * 2,
            n * inter * 2,
            n * 32 * 4,
            n * 32 * 4,
            n * patch_in * 2,
            unfold_dim * l * 2,
            l * model_dim * 2,
            l * model_dim * 2,
        ];
        let mut at = 0usize;
        let mut p = [0u64; 16];
        for (i, s) in sizes.iter().enumerate() {
            p[i] = base + at as u64;
            at += align_up(*s, 256);
        }
        Work {
            x: p[0],
            h: p[1],
            qkv: p[2],
            q32: p[3],
            k32: p[4],
            v32: p[5],
            o32: p[6],
            a: p[7],
            gu: p[8],
            m: p[9],
            cos: p[10],
            sin: p[11],
            patches: p[12],
            unfold: p[13],
            a1: p[14],
            rows: p[15],
            bytes: at,
        }
    }
}

/// Blocks of `per` for `count` items: ceil, at least 1, at most 65535.
pub fn blocks_for(count: usize, per: usize) -> u32 {
    assert!(per > 0);
    count.div_ceil(per).clamp(1, 65535) as u32
}

fn bytes_of<T>(v: &[T]) -> &[u8] {
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

/// A planned kernel launch's geometry and packed arguments, before the module function is resolved.
struct Launch {
    config: Config,
    args: Args,
}

fn config_1d(grid_x: u32) -> Config {
    Config {
        grid: Dim3 {
            x: grid_x,
            y: 1,
            z: 1,
        },
        block: Dim3 {
            x: 256,
            y: 1,
            z: 1,
        },
        ..Config::default()
    }
}

fn plan_rope(cos: u64, sin: u64, n: usize, n_vit_w: usize, theta_v: f32) -> Launch {
    let mut args = Args::new();
    args.add(cos);
    args.add(sin);
    args.add(n as c_int);
    args.add(n_vit_w as c_int);
    args.add(theta_v);
    Launch {
        config: config_1d(blocks_for(n * 32, 256)),
        args,
    }
}

fn plan_rot(
    qkv: u64,
    cos: u64,
    sin: u64,
    q32: u64,
    k32: u64,
    v32: u64,
    n: usize,
) -> Launch {
    let mut args = Args::new();
    args.add(qkv);
    args.add(cos);
    args.add(sin);
    args.add(q32);
    args.add(k32);
    args.add(v32);
    args.add(n as c_int);
    Launch {
        config: config_1d(blocks_for(n * heads * 32, 256)),
        args,
    }
}

fn plan_to_bf16(o32: u64, h: u64, count: usize) -> Launch {
    let mut args = Args::new();
    args.add(o32);
    args.add(h);
    args.add(count as c_ulonglong);
    Launch {
        config: config_1d(blocks_for(count, 256)),
        args,
    }
}

fn plan_add(x: u64, y: u64, count: usize) -> Launch {
    let mut args = Args::new();
    args.add(x);
    args.add(y);
    args.add(count as c_ulonglong);
    Launch {
        config: config_1d(blocks_for(count, 256)),
        args,
    }
}

fn plan_silu_mul(gu: u64, m: u64, n: usize, inter_n: usize) -> Launch {
    let mut args = Args::new();
    args.add(gu);
    args.add(m);
    args.add(n as c_int);
    args.add(inter_n as c_int);
    Launch {
        config: config_1d(blocks_for(n * inter_n, 256)),
        args,
    }
}

fn plan_unfold(h: u64, unfold: u64, g: Grid) -> Launch {
    let mut args = Args::new();
    args.add(h);
    args.add(unfold);
    args.add(g.n_vit_h as c_int);
    args.add(g.n_vit_w as c_int);
    args.add(dim as c_int);
    args.add(g.n_llm_h as c_int);
    args.add(g.n_llm_w as c_int);
    let l = g.n_llm_h * g.n_llm_w;
    Launch {
        config: config_1d(blocks_for(unfold_dim * l, 256)),
        args,
    }
}

fn plan_gelu(a1: u64, count: usize) -> Launch {
    let mut args = Args::new();
    args.add(a1);
    args.add(count as c_ulonglong);
    Launch {
        config: config_1d(blocks_for(count, 256)),
        args,
    }
}

#[allow(clippy::too_many_arguments)]
fn plan_span(
    types_at: u64,
    rows: u64,
    image_start: u64,
    image_newline: u64,
    image_end: u64,
    out: u64,
    t: usize,
    mdim: usize,
    rows_at: u64,
) -> Launch {
    let mut args = Args::new();
    args.add(types_at);
    args.add(rows);
    args.add(image_start);
    args.add(image_newline);
    args.add(image_end);
    args.add(out);
    args.add(t as c_int);
    args.add(mdim as c_int);
    args.add(rows_at);
    Launch {
        config: config_1d(blocks_for(t * mdim, 256)),
        args,
    }
}

pub struct Tower<'a> {
    d: &'a Driver,
    stream: &'a Stream<'a>,
    weights: DeviceBuffer<'a>,
    blocks: [Block; layers],
    patch_w: u64,
    patch_b: u64,
    norm: u64,
    al_w1: u64,
    al_b1: u64,
    al_w2: u64,
    al_b2: u64,
    image_start: u64,
    image_newline: u64,
    image_end: u64,
    module: Module<'a>,
    k_rope: String,
    k_rot: String,
    k_to_bf16: String,
    k_add: String,
    k_silu_mul: String,
    k_unfold: String,
    k_gelu: String,
    k_span: String,
    exact: &'a Exact<'a>,
    blas: &'a Blas,
    lt: Lt,
    fmha: Fmha<'a>,
    // the workspace for the largest image so far
    work: Option<DeviceBuffer<'a>>,
    work_rows: usize,
}

impl<'a> Tower<'a> {
    /// The tower's weights (bf16, the checkpoint's own) on the device, its kernels, and torch's attention cubin.
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        d: &'a Driver,
        stream: &'a Stream<'a>,
        model_dir: &Path,
        fmha_cubin: &[u8],
        ops_image: &[u8],
        exact: &'a Exact<'a>,
        blas: &'a Blas,
        blas_workspace: u64,
    ) -> Result<Tower<'a>, VitError> {
        // only the shards the index names for these tensors (the vision tensors sit in one of the 39)
        let sh = Sources::open(model_dir)?;
        // every tensor's bytes, laid end to end at 256-byte alignment (as torch's allocator places its parameters)
        let mut keys: Vec<String> = Vec::with_capacity(layers * NAMES.len() + 10);
        for i in 0..layers {
            for nm in NAMES {
                keys.push(format!("vision.blocks.{i}.{nm}"));
            }
        }
        for k in [
            "vision.patch_embed.proj.weight",
            "vision.patch_embed.proj.bias",
            "vision.norm.weight",
            "aligner.w1.weight",
            "aligner.w1.bias",
            "aligner.w2.weight",
            "aligner.w2.bias",
            "image_start",
            "image_newline",
            "image_end",
        ] {
            keys.push(k.to_string());
        }
        let mut total: usize = 0;
        for k in &keys {
            let t = sh.get(k).ok_or(VitError::MissingVisionTensor)?;
            total = total
                .checked_add(align_up(t.len(), 256))
                .ok_or(VitError::Overflow)?;
        }
        let buf = DeviceBuffer::alloc(d, total)?;
        let mut at: usize = 0;
        let mut ptrs: Vec<u64> = Vec::with_capacity(keys.len());
        // each tensor read out of the mapping into plain memory first: a copy straight from the file mapping into the
        // device crawls on GB10 (minutes for these 970 MB), a copy from anonymous memory takes well under a second
        for k in &keys {
            let t = sh.get(k).ok_or(VitError::MissingVisionTensor)?;
            let tmp = sh.read(&t)?;
            buf.upload_async(at, &tmp, stream)?;
            stream.synchronize()?;
            ptrs.push(buf.ptr() + at as u64);
            at += align_up(t.len(), 256);
        }
        let mut blocks = [Block {
            norm1: 0,
            wqkv: 0,
            bqkv: 0,
            wo: 0,
            bo: 0,
            norm2: 0,
            w1: 0,
            w2: 0,
        }; layers];
        for i in 0..layers {
            let b = &ptrs[i * NAMES.len()..];
            blocks[i] = Block {
                wqkv: b[0],
                bqkv: b[1],
                wo: b[2],
                bo: b[3],
                norm1: b[4],
                norm2: b[5],
                w1: b[6],
                w2: b[7],
            };
        }
        let r = &ptrs[layers * NAMES.len()..];
        let patch_w = r[0];
        let patch_b = r[1];
        let norm = r[2];
        let al_w1 = r[3];
        let al_b1 = r[4];
        let al_w2 = r[5];
        let al_b2 = r[6];
        let image_start = r[7];
        let image_newline = r[8];
        let image_end = r[9];
        let module = Module::load(d, ops_image)?;
        for n in KERNELS {
            module
                .function(n)
                .map_err(|_| VitError::MissingKernel(n.to_string()))?;
        }
        let lt = Lt::open(blas, stream.handle(), blas_workspace)?;
        let fmha = Fmha::load(d, fmha_cubin)?;
        Ok(Tower {
            d,
            stream,
            weights: buf,
            blocks,
            patch_w,
            patch_b,
            norm,
            al_w1,
            al_b1,
            al_w2,
            al_b2,
            image_start,
            image_newline,
            image_end,
            module,
            k_rope: K_ROPE.to_string(),
            k_rot: K_ROT.to_string(),
            k_to_bf16: K_TO_BF16.to_string(),
            k_add: K_ADD.to_string(),
            k_silu_mul: K_SILU_MUL.to_string(),
            k_unfold: K_UNFOLD.to_string(),
            k_gelu: K_GELU.to_string(),
            k_span: K_SPAN.to_string(),
            exact,
            blas,
            lt,
            fmha,
            work: None,
            work_rows: 0,
        })
    }

    /// Frees the workspace, then each field's Drop releases the module, cuBLASLt library and weights.
    pub fn close(self) {
        drop(self);
    }

    fn ensure(&mut self, n: usize, l: usize) -> Result<Work, VitError> {
        let need = Work::plan(0, n, l).bytes;
        if self.work.as_ref().is_none_or(|w| w.len() < need) {
            self.work = None;
            self.work = Some(DeviceBuffer::alloc(self.d, need)?);
        }
        self.work_rows = n;
        Ok(Work::plan(self.work.as_ref().expect("work allocated").ptr(), n, l))
    }

    /// The workspace for the largest picture up front (n patches, l aligner rows), so serving allocates nothing.
    pub fn reserve(&mut self, n: usize, l: usize) -> Result<(), VitError> {
        let _ = self.ensure(n, l)?;
        Ok(())
    }

    /// The patch rows of the current workspace.
    pub fn work_rows(&self) -> usize {
        self.work_rows
    }

    /// The device base address of the weights buffer.
    pub fn weights_ptr(&self) -> u64 {
        self.weights.ptr()
    }

    fn launch_one(&self, name: &str, plan: Launch) -> Result<(), VitError> {
        let mut plan = plan;
        let f = self
            .module
            .function(name)
            .map_err(|_| VitError::MissingKernel(name.to_string()))?;
        f.launch(plan.config, self.stream, &mut plan.args)?;
        Ok(())
    }

    /// Tower.encode of one picture (its patches on the host, bf16): the aligner's rows bf16 [n_llm_h * n_llm_w, 5120],
    /// left in the workspace (the returned address) until the next call.
    pub fn encode(
        &mut self,
        g: Grid,
        patches: &[u16],
        probe: Option<&Probe>,
    ) -> Result<u64, VitError> {
        let n = g.patches();
        let l = g.n_llm_h * g.n_llm_w;
        let w = self.ensure(n, l)?;
        self.upload(w.patches, bytes_of(patches))?;
        // the patch embed, then the 2D RoPE tables of this grid
        self.lt
            .linear_bias(w.patches, false, self.patch_w, self.patch_b, w.x, n, patch_in, dim)?;
        Probe::call(probe, "embed", 0, w.x, n * dim * 2)?;
        self.launch_one(&self.k_rope, plan_rope(w.cos, w.sin, n, g.n_vit_w, theta))?;
        Probe::call(probe, "cos", 0, w.cos, n * 32 * 4)?;
        Probe::call(probe, "sin", 0, w.sin, n * 32 * 4)?;
        for i in 0..layers {
            let b = self.blocks[i];
            self.block(b, w, n)?;
            Probe::call(probe, "block", i, w.x, n * dim * 2)?;
        }
        self.exact
            .rms_norm(self.stream, w.x, dim, self.norm, w.h, dim, n, dim, eps)?;
        Probe::call(probe, "norm", 0, w.h, n * dim * 2)?;
        // the aligner: 3x3 cells unfolded (zeros past the grid), w1 on the transposed unfold, gelu, w2
        self.launch_one(&self.k_unfold, plan_unfold(w.h, w.unfold, g))?;
        self.lt
            .linear_bias(w.unfold, true, self.al_w1, self.al_b1, w.a1, l, unfold_dim, model_dim)?;
        self.launch_one(&self.k_gelu, plan_gelu(w.a1, l * model_dim))?;
        self.lt
            .linear_bias(w.a1, false, self.al_w2, self.al_b2, w.rows, l, model_dim, model_dim)?;
        Probe::call(probe, "rows", 0, w.rows, l * model_dim * 2)?;
        Ok(w.rows)
    }

    fn block(&mut self, b: Block, w: Work, n: usize) -> Result<(), VitError> {
        let s = self.stream;
        let count = n * dim;
        self.exact
            .rms_norm(s, w.x, dim, b.norm1, w.h, dim, n, dim, eps)?;
        self.lt
            .linear_bias(w.h, false, b.wqkv, b.bqkv, w.qkv, n, dim, 3 * dim)?;
        self.launch_one(
            &self.k_rot,
            plan_rot(w.qkv, w.cos, w.sin, w.q32, w.k32, w.v32, n),
        )?;
        self.fmha.run(s, w.q32, w.k32, w.v32, w.o32, n, heads)?;
        self.launch_one(&self.k_to_bf16, plan_to_bf16(w.o32, w.h, count))?;
        self.lt
            .linear_bias(w.h, false, b.wo, b.bo, w.a, n, dim, dim)?;
        self.add(w.x, w.a, count)?;
        self.exact
            .rms_norm(s, w.x, dim, b.norm2, w.h, dim, n, dim, eps)?;
        self.blas.linear_bf16(w.h, b.w1, w.gu, n, dim, 2 * inter)?;
        self.launch_one(&self.k_silu_mul, plan_silu_mul(w.gu, w.m, n, inter))?;
        self.blas.linear_bf16(w.m, b.w2, w.a, n, inter, dim)?;
        self.add(w.x, w.a, count)?;
        Ok(())
    }

    /// cuMemcpyHtoDAsync on the tower's stream (a pageable source: the driver stages it before returning).
    fn upload(&self, dst: u64, bytes: &[u8]) -> Result<(), VitError> {
        let d = self.d;
        d.check(
            unsafe {
                (d.api.cuMemcpyHtoDAsync_v2)(
                    dst,
                    bytes.as_ptr() as *const c_void,
                    bytes.len(),
                    self.stream.handle(),
                )
            },
            "cuMemcpyHtoDAsync",
        )?;
        self.stream.synchronize()?; // (the host copy may go once the call returns)
        Ok(())
    }

    fn add(&self, x: u64, y: u64, count: usize) -> Result<(), VitError> {
        self.launch_one(&self.k_add, plan_add(x, y, count))
    }

    /// Tower.span_rows: the image span's rows bf16 [span tokens, 5120] into `out` (device), the delimiters' learned
    /// embeddings around the aligner's rows (encode's output at `rows`).
    pub fn span_rows(
        &mut self,
        g: Grid,
        rows: u64,
        out: u64,
        scratch: u64,
    ) -> Result<(), VitError> {
        // scratch: the span's types (u8) then each token's aligner row (i32), uploaded together
        let t = g.span_tokens();
        if t > 4096 {
            return Err(VitError::SpanTooLong);
        }
        let mut types_buf = [TokenType::Start; 4096];
        let mut row_of = [0i32; 4096];
        picture::span_types(g, &mut types_buf[..t]);
        let mut types = [0u8; 4096];
        let mut r: i32 = 0;
        for i in 0..t {
            types[i] = types_buf[i] as u8;
            row_of[i] = if types_buf[i] == TokenType::Image {
                let at = r;
                r += 1;
                at
            } else {
                0
            };
        }
        let types_at = scratch;
        let rows_at = scratch + align_up(t, 256) as u64;
        self.upload(types_at, &types[..t])?;
        self.upload(rows_at, bytes_of(&row_of[..t]))?;
        self.launch_one(
            &self.k_span,
            plan_span(
                types_at,
                rows,
                self.image_start,
                self.image_newline,
                self.image_end,
                out,
                t,
                model_dim,
                rows_at,
            ),
        )
    }
}

impl Drop for Tower<'_> {
    fn drop(&mut self) {
        self.work.take();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vision_constants_match_the_reference() {
        assert_eq!(dim, 1024);
        assert_eq!(heads, 16);
        assert_eq!(layers, 32);
        assert_eq!(inter, 2816);
        assert_eq!(patch_in, 3 * 14 * 14);
        assert_eq!(patch_in, 588);
        assert_eq!(model_dim, 5120);
        assert_eq!(unfold_dim, dim * 9);
        assert_eq!(unfold_dim, 9216);
        assert_eq!(eps.to_bits(), 1e-6f32.to_bits());
        assert_eq!(theta, 10000.0);
        assert_eq!(KERNELS.len(), 8);
    }

    #[test]
    fn blocks_for_is_ceil_at_least_one_and_at_most_65535() {
        assert_eq!(blocks_for(0, 256), 1);
        assert_eq!(blocks_for(1, 256), 1);
        assert_eq!(blocks_for(256, 256), 1);
        assert_eq!(blocks_for(257, 256), 2);
        assert_eq!(blocks_for(1 << 40, 256), 65535);
    }

    #[test]
    fn work_plan_lays_out_the_sixteen_regions_at_256_bytes() {
        let w = Work::plan(0, 100, 10);
        assert_eq!(w.x, 0);
        assert_eq!(w.h, 204_800);
        assert_eq!(w.qkv, 409_600);
        assert_eq!(w.q32, 1_024_000);
        assert_eq!(w.k32, 1_433_600);
        assert_eq!(w.v32, 1_843_200);
        assert_eq!(w.o32, 2_252_800);
        assert_eq!(w.a, 2_662_400);
        assert_eq!(w.gu, 2_867_200);
        assert_eq!(w.m, 3_993_600);
        assert_eq!(w.cos, 4_556_800);
        assert_eq!(w.sin, 4_569_600);
        assert_eq!(w.patches, 4_582_400);
        assert_eq!(w.unfold, 4_700_160);
        assert_eq!(w.a1, 4_884_480);
        assert_eq!(w.rows, 4_986_880);
        assert_eq!(w.bytes, 5_089_280);

        // base is added to every region; every offset is 256-aligned
        let base = 0x1000u64;
        let wb = Work::plan(base, 100, 10);
        for (a, b) in [
            (w.x, wb.x),
            (w.h, wb.h),
            (w.qkv, wb.qkv),
            (w.q32, wb.q32),
            (w.k32, wb.k32),
            (w.v32, wb.v32),
            (w.o32, wb.o32),
            (w.a, wb.a),
            (w.gu, wb.gu),
            (w.m, wb.m),
            (w.cos, wb.cos),
            (w.sin, wb.sin),
            (w.patches, wb.patches),
            (w.unfold, wb.unfold),
            (w.a1, wb.a1),
            (w.rows, wb.rows),
        ] {
            assert_eq!(b, a + base);
            assert_eq!(b % 256, 0);
        }
        assert_eq!(wb.bytes, w.bytes);

        // a single patch and one aligner cell: each region is rounded up to 256
        let one = Work::plan(0, 1, 1);
        assert_eq!(one.x, 0);
        assert_eq!(one.h, 2048);
        assert_eq!(one.qkv, 4096);
        assert_eq!(one.patches, 46_080);
        assert_eq!(one.unfold, 47_360);
        assert_eq!(one.a1, 65_792);
        assert_eq!(one.rows, 76_032);
        assert_eq!(one.bytes, 86_272);
        assert_eq!(
            one.bytes,
            align_up(dim * 2, 256) * 2
                + align_up(3 * dim * 2, 256)
                + align_up(dim * 4, 256) * 4
                + align_up(dim * 2, 256)
                + align_up(2 * inter * 2, 256)
                + align_up(inter * 2, 256)
                + align_up(32 * 4, 256) * 2
                + align_up(patch_in * 2, 256)
                + align_up(unfold_dim * 2, 256)
                + align_up(model_dim * 2, 256) * 2
        );
    }

    #[test]
    fn rope_plan_packs_torch_s_arguments() {
        let p = plan_rope(0x10, 0x20, 100, 46, theta);
        assert_eq!((p.config.grid.x, p.config.grid.y, p.config.grid.z), (13, 1, 1));
        assert_eq!((p.config.block.x, p.config.block.y, p.config.block.z), (256, 1, 1));
        assert_eq!(p.args.len(), 5);
        assert_eq!(p.args.integer(0), Some(0x10));
        assert_eq!(p.args.integer(1), Some(0x20));
        assert_eq!(p.args.integer(2), Some(100));
        assert_eq!(p.args.integer(3), Some(46));
        assert_eq!(p.args.size(4), Some(4));
        assert_eq!(p.args.integer(4), Some(theta.to_bits() as u64));
    }

    #[test]
    fn rot_plan_packs_qkv_and_grid() {
        let p = plan_rot(1, 2, 3, 4, 5, 6, 7);
        assert_eq!(p.config.grid.x, blocks_for(7 * heads * 32, 256));
        assert_eq!(p.config.block.x, 256);
        assert_eq!(p.args.len(), 7);
        for (i, v) in [1u64, 2, 3, 4, 5, 6, 7].iter().enumerate() {
            assert_eq!(p.args.integer(i), Some(*v));
        }
    }

    #[test]
    fn to_bf16_silu_mul_gelu_and_add_plans() {
        let p = plan_to_bf16(0x10, 0x20, 513);
        assert_eq!((p.config.grid.x, p.config.block.x), (3, 256));
        assert_eq!(p.args.len(), 3);
        assert_eq!(p.args.integer(0), Some(0x10));
        assert_eq!(p.args.integer(1), Some(0x20));
        assert_eq!(p.args.integer(2), Some(513));
        assert_eq!(p.args.size(2), Some(8));

        let p = plan_silu_mul(0x10, 0x20, 5, inter);
        assert_eq!((p.config.grid.x, p.config.block.x), (blocks_for(5 * inter, 256), 256));
        assert_eq!(p.args.len(), 4);
        assert_eq!(p.args.integer(0), Some(0x10));
        assert_eq!(p.args.integer(1), Some(0x20));
        assert_eq!(p.args.integer(2), Some(5));
        assert_eq!(p.args.integer(3), Some(inter as u64));

        let p = plan_gelu(0x10, 10 * model_dim);
        assert_eq!((p.config.grid.x, p.config.block.x), (blocks_for(10 * model_dim, 256), 256));
        assert_eq!(p.args.len(), 2);
        assert_eq!(p.args.integer(0), Some(0x10));
        assert_eq!(p.args.integer(1), Some((10 * model_dim) as u64));
        assert_eq!(p.args.size(1), Some(8));

        let p = plan_add(0x10, 0x20, 77);
        assert_eq!((p.config.grid.x, p.config.block.x), (1, 256));
        assert_eq!(p.args.len(), 3);
        assert_eq!(p.args.integer(0), Some(0x10));
        assert_eq!(p.args.integer(1), Some(0x20));
        assert_eq!(p.args.integer(2), Some(77));
        assert_eq!(p.args.size(2), Some(8));
    }

    #[test]
    fn unfold_and_span_plans_pack_the_grids_and_scratch() {
        let g = Grid {
            best_h: 42,
            best_w: 56,
            n_vit_h: 3,
            n_vit_w: 4,
            n_llm_h: 1,
            n_llm_w: 2,
        };
        let p = plan_unfold(0x10, 0x20, g);
        assert_eq!(p.config.grid.x, blocks_for(unfold_dim * 2, 256));
        assert_eq!(p.config.block.x, 256);
        assert_eq!(p.args.len(), 7);
        assert_eq!(p.args.integer(0), Some(0x10));
        assert_eq!(p.args.integer(1), Some(0x20));
        assert_eq!(p.args.integer(2), Some(3));
        assert_eq!(p.args.integer(3), Some(4));
        assert_eq!(p.args.integer(4), Some(dim as u64));
        assert_eq!(p.args.integer(5), Some(1));
        assert_eq!(p.args.integer(6), Some(2));

        let t = g.span_tokens();
        assert_eq!(t, 5);
        let rows_at = align_up(t, 256) as u64;
        let p = plan_span(0x10, 0x20, 0x30, 0x40, 0x50, 0x60, t, model_dim, rows_at);
        assert_eq!(p.config.grid.x, blocks_for(t * model_dim, 256));
        assert_eq!(p.config.block.x, 256);
        assert_eq!(p.args.len(), 9);
        for (i, v) in [0x10u64, 0x20, 0x30, 0x40, 0x50, 0x60].iter().enumerate() {
            assert_eq!(p.args.integer(i), Some(*v));
        }
        assert_eq!(p.args.integer(6), Some(t as u64));
        assert_eq!(p.args.integer(7), Some(model_dim as u64));
        assert_eq!(p.args.integer(8), Some(rows_at));
        assert_eq!(rows_at, 256);
    }
}
