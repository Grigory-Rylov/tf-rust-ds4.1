//! The host side of the CUDA model: driver context, stream, kit modules, RoPE tables and typed launches.
//! Mirrors the opening half of `families/dsv41/model.zig` and the per-kernel launch glue.

use std::fmt;
use std::path::{Path, PathBuf};

use crate::aot;
use crate::cuda_abi::DevicePtr;
use crate::cuda_ck;
use crate::cuda_driver::{CudaError, Driver};
use crate::cuda_exlr8;
use crate::cuda_experts;
use crate::cuda_grouped;
use crate::cuda_modelopt;
use crate::cuda_embed_rows;
use crate::cuda_launch::{Args, Config, LaunchPlan};
use crate::cuda_lane;
use crate::cuda_memory::DeviceBuffer;
use crate::cuda_norms::{self, Kind, NormError};
use crate::cuda_qlinear;
use crate::cuda_rank_scatter;
use crate::cuda_runtime::{Context, Function, Module, Stream};
use crate::cuda_sample;
use crate::fmha;
use crate::nvfp4;
use crate::qmmf;
use crate::vit_plan;

/// Module name of the vision tower's FMHA cubin (`<kit_dir>/vision/torch_fmha_sm120.cubin`).
pub const VISION_FMHA_MODULE: &str = "vision_fmha";
/// Module name of the vision tower's ops cubin (`dsv41_ops.cubin`).
pub const VIT_OPS_MODULE: &str = "dsv41_ops";
/// Symbol of the vision tower's bf16 elementwise add kernel in `dsv41_ops`.
pub const VIT_ADD_SYMBOL: &str = "tf_ds_add_bf16_kernel";

pub const REQUIRED_KIT_FILES: &[&str] = &[
    "linear.cubin",
    "linear_grouped.cubin",
    "experts.cubin",
    "experts_cb.cubin",
];

/// Kernel images embedded in the Zig binary in a native build; loaded here when the kit supplies them.
pub const OPTIONAL_KIT_FILES: &[&str] = &[
    "embed_rows.cubin",
    "norms.cubin",
    "sample.cubin",
    "qmmf.cubin",
    "qmm_group.cubin",
    "qmm_prefill.cubin",
    "lane_gemv.cubin",
    "prompt16.cubin",
    "rank_sum.cubin",
    "modelopt_pack.cubin",
    "ck_lane.cubin",
    "ck_experts.cubin",
    "exlr8.cubin",
    "exlr8_dense.cubin",
    "experts_pack.cubin",
    "affine4_pack.cubin",
    "dsv41_ops.cubin",
    "dsv41_rdma.cubin",
    "dsv41_experts_par.cubin",
    "dsv41_torch.cubin",
];

pub const ROPE_FILES: [&str; 4] = [
    "rope-plain-cos.f32",
    "rope-plain-sin.f32",
    "rope-compressed-cos.f32",
    "rope-compressed-sin.f32",
];

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HostError {
    Cuda(CudaError),
    Io(String),
    MissingKitFile(String),
    ShortRopeTable,
    MissingModule(String),
    MissingFunction { module: String, symbol: String },
    Aot(aot::AotError),
    Shape,
    BadConfig,
}

impl fmt::Display for HostError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HostError::Cuda(e) => write!(f, "CUDA error: {e:?}"),
            HostError::Io(e) => write!(f, "I/O error: {e}"),
            HostError::MissingKitFile(name) => write!(f, "missing kit file {name}"),
            HostError::ShortRopeTable => write!(f, "rope table is shorter than a stream's context"),
            HostError::MissingModule(module) => write!(f, "missing module {module}"),
            HostError::MissingFunction { module, symbol } => {
                write!(f, "module {module} has no function {symbol}")
            }
            HostError::Aot(e) => write!(f, "AOT error: {e}"),
            HostError::Shape => write!(f, "row shape or alignment refused"),
            HostError::BadConfig => write!(f, "invalid model host configuration"),
        }
    }
}

impl std::error::Error for HostError {}

impl From<CudaError> for HostError {
    fn from(value: CudaError) -> Self {
        HostError::Cuda(value)
    }
}

impl From<aot::AotError> for HostError {
    fn from(value: aot::AotError) -> Self {
        HostError::Aot(value)
    }
}

impl From<NormError> for HostError {
    fn from(_: NormError) -> Self {
        HostError::Shape
    }
}

impl From<cuda_embed_rows::RowShape> for HostError {
    fn from(_: cuda_embed_rows::RowShape) -> Self {
        HostError::Shape
    }
}

impl From<cuda_modelopt::ModelOptError> for HostError {
    fn from(_: cuda_modelopt::ModelOptError) -> Self {
        HostError::Shape
    }
}

impl From<cuda_lane::LaneError> for HostError {
    fn from(_: cuda_lane::LaneError) -> Self {
        HostError::Shape
    }
}

impl From<cuda_qlinear::QLinearError> for HostError {
    fn from(_: cuda_qlinear::QLinearError) -> Self {
        HostError::Shape
    }
}

impl From<cuda_ck::CkError> for HostError {
    fn from(_: cuda_ck::CkError) -> Self {
        HostError::Shape
    }
}

impl From<fmha::FmhaError> for HostError {
    fn from(_: fmha::FmhaError) -> Self {
        HostError::Shape
    }
}

impl From<vit_plan::VitError> for HostError {
    fn from(_: vit_plan::VitError) -> Self {
        HostError::Shape
    }
}

/// Device pointers and row strides for one linear projection call.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LinearInputs {
    pub x: u64,
    pub ldx: usize,
    pub sums: u64,
    pub part: u64,
    pub ck_rows: u64,
    pub ck_part: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelHostConfig {
    pub ordinal: i32,
    pub kit_dir: PathBuf,
    pub context_cap: usize,
    pub round_rows: usize,
    pub rope_dim: usize,
    pub clusters: bool,
    pub gemv_blocks: usize,
    pub pdl: bool,
    pub aot_weakest: bool,
}

impl ModelHostConfig {
    pub fn new(
        ordinal: i32,
        kit_dir: impl Into<PathBuf>,
        context_cap: usize,
        round_rows: usize,
        rope_dim: usize,
    ) -> Self {
        Self {
            ordinal,
            kit_dir: kit_dir.into(),
            context_cap,
            round_rows,
            rope_dim,
            clusters: true,
            gemv_blocks: 128,
            pdl: false,
            aot_weakest: false,
        }
    }

    pub fn validate(&self) -> Result<(), HostError> {
        if self.rope_dim == 0 || self.rope_dim % 2 != 0 {
            return Err(HostError::BadConfig);
        }
        if self.gemv_blocks == 0 {
            return Err(HostError::BadConfig);
        }
        self.rope_rows().map(|_| ()).ok_or(HostError::BadConfig)
    }

    /// A stream's RoPE rows: its context, a round's rows and one.
    pub fn rope_rows(&self) -> Option<usize> {
        self.context_cap.checked_add(self.round_rows)?.checked_add(1)
    }

    /// Bytes of the four RoPE tables (cos/sin plain and compressed), or None on overflow.
    pub fn rope_table_bytes(&self) -> Option<usize> {
        let rows = self.rope_rows()?;
        let half = self.rope_dim / 2;
        rows.checked_mul(half)?.checked_mul(4)
    }

    pub fn rope_buffer_bytes(&self) -> Option<usize> {
        self.rope_table_bytes()?.checked_mul(4)
    }
}

#[repr(align(16))]
#[derive(Clone, Copy)]
#[allow(dead_code)]
struct Align16([u8; 16]);

/// A 16-byte aligned cubin image: `Module::load` requires an 8-byte aligned image pointer, and the reference kit
/// allocates cubins 16-aligned.
pub(crate) struct AlignedImage {
    blocks: Vec<Align16>,
    len: usize,
}

impl AlignedImage {
    pub(crate) fn from_bytes(bytes: &[u8]) -> Self {
        let n = (bytes.len() + 15) / 16;
        let mut blocks = vec![Align16([0u8; 16]); n];
        unsafe {
            std::ptr::copy_nonoverlapping(
                bytes.as_ptr(),
                blocks.as_mut_ptr() as *mut u8,
                bytes.len(),
            );
        }
        Self {
            blocks,
            len: bytes.len(),
        }
    }

    pub(crate) fn bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.blocks.as_ptr() as *const u8, self.len) }
    }
}

struct NamedModule<'a> {
    name: String,
    module: Module<'a>,
}

/// Loaded cubin modules by kit file stem (e.g. `linear`, `experts`, `norms`).
pub struct Kit<'a> {
    modules: Vec<NamedModule<'a>>,
}

impl<'a> Kit<'a> {
    pub fn open(driver: &'a Driver, dir: &Path) -> Result<Self, HostError> {
        let mut modules = Vec::new();
        for name in REQUIRED_KIT_FILES {
            let module = load_cubin(driver, dir, name)?;
            modules.push(NamedModule {
                name: stem(name).to_string(),
                module,
            });
        }
        for name in OPTIONAL_KIT_FILES {
            if cubin_path(dir, name).exists() {
                let module = load_cubin(driver, dir, name)?;
                modules.push(NamedModule {
                    name: stem(name).to_string(),
                    module,
                });
            }
        }
        let vision_fmha = dir.join("vision").join(fmha::CUBIN_FILE);
        if vision_fmha.exists() {
            let module = load_cubin_path(driver, &vision_fmha, fmha::CUBIN_FILE)?;
            modules.push(NamedModule {
                name: VISION_FMHA_MODULE.to_string(),
                module,
            });
        }
        Ok(Self { modules })
    }

    pub fn module(&self, name: &str) -> Option<&Module<'a>> {
        self.modules
            .iter()
            .find(|m| m.name == name)
            .map(|m| &m.module)
    }

    pub fn function<'k>(&'k self, module: &str, symbol: &str) -> Result<Function<'k>, HostError> {
        let m = self
            .module(module)
            .ok_or_else(|| HostError::MissingModule(module.to_string()))?;
        m.function(symbol).map_err(|e| match e {
            CudaError::NotFound => HostError::MissingFunction {
                module: module.to_string(),
                symbol: symbol.to_string(),
            },
            other => HostError::Cuda(other),
        })
    }

    pub fn module_names(&self) -> Vec<&str> {
        self.modules.iter().map(|m| m.name.as_str()).collect()
    }
}

fn stem(file: &str) -> &str {
    file.strip_suffix(".cubin").unwrap_or(file)
}

/// A kit's cubin lives under `<kit_dir>/cubins/`; the RoPE tables live at the kit root.
pub fn cubin_path(kit_dir: &Path, file: &str) -> PathBuf {
    kit_dir.join("cubins").join(file)
}

fn load_cubin<'a>(driver: &'a Driver, dir: &Path, file: &str) -> Result<Module<'a>, HostError> {
    load_cubin_path(driver, &cubin_path(dir, file), file)
}

fn load_cubin_path<'a>(
    driver: &'a Driver,
    path: &Path,
    display_name: &str,
) -> Result<Module<'a>, HostError> {
    let bytes = std::fs::read(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            HostError::MissingKitFile(display_name.to_string())
        } else {
            HostError::Io(e.to_string())
        }
    })?;
    let aligned = AlignedImage::from_bytes(&bytes);
    Module::load(driver, aligned.bytes()).map_err(HostError::Cuda)
}

/// Selects the cubin module a vision/FMHA kernel symbol lives in, or None for an unknown symbol.
pub fn vision_launch_target(function: &str) -> Option<(&'static str, &'static str)> {
    if function == fmha::KERNEL_NAME {
        return Some((VISION_FMHA_MODULE, fmha::KERNEL_NAME));
    }
    if function == vit_plan::SPAN_SYMBOL {
        return Some((VIT_OPS_MODULE, vit_plan::SPAN_SYMBOL));
    }
    if function == VIT_ADD_SYMBOL {
        return Some((VIT_OPS_MODULE, VIT_ADD_SYMBOL));
    }
    None
}

/// Selects the cubin module a ModelOpt kernel's symbol lives in.
pub fn exlr8_module(function: &str) -> &'static str {
    if function.starts_with("tf_exlr8_dense_") {
        "exlr8_dense"
    } else {
        "exlr8"
    }
}

/// Selects the cubin module a CK kernel's symbol lives in, or None for an unknown symbol.
pub fn ck_module(function: &str) -> Option<&'static str> {
    if function.starts_with("tf_ck8_") || function == cuda_ck::QUANT8_FN {
        return Some("ck_lane");
    }
    if matches!(
        function,
        cuda_ck::QUANT4_FN
            | cuda_ck::PACK4_FN
            | cuda_ck::PACK4_SCALES_FN
            | cuda_ck::UP_RELU2_FN
            | cuda_ck::DOWN_F32_FN
    ) {
        return Some("ck_experts");
    }
    None
}

/// Selects the cubin module an experts kernel's symbol lives in.
pub fn experts_module(function: &str) -> &'static str {
    if function.contains("experts_pack") {
        "experts_pack"
    } else {
        "experts"
    }
}

/// Selects the cubin module a linear projection kernel's symbol lives in, or None for an unknown symbol.
pub fn linear_module(function: &str) -> Option<&'static str> {
    use cuda_qlinear::symbols;
    if function == symbols::GROUP {
        return Some("qmm_group");
    }
    if function == symbols::PREFILL {
        return Some("qmm_prefill");
    }
    if function == symbols::GEMV || function == symbols::GEMV_SPLIT {
        return Some("lane_gemv");
    }
    if function == symbols::PACK_WORDS || function == symbols::PACK_SCALES {
        return Some("affine4_pack");
    }
    if qmmf::REDUCE_SYMBOLS.contains(&function) || function.starts_with("_ZN7tf_qmmf") {
        return Some("qmmf");
    }
    if nvfp4::prompt_symbols().contains(&function) || function.starts_with("_ZN11tf_prompt16") {
        return Some("prompt16");
    }
    None
}

/// A lane weight view's mode must match the format whose kernel would launch it.
fn lane_mode_matches(actual: qmmf::Mode, expected: qmmf::Mode) -> bool {
    actual == expected
}

/// Checkpoint FP8 math runs only when both an input scale and e4m3 rows are supplied.
fn use_checkpoint(q: qmmf::Weight, ck_rows: u64) -> bool {
    q.act != 0.0 && ck_rows != 0
}

/// Clusters are used only when the config allows them and the device is sm_90 or newer.
fn clusters_for(configured: bool, capability: u32) -> bool {
    configured && capability >= 90
}

fn affine4_kernels_from(
    gemv_blocks: usize,
    pdl: bool,
    split: Option<cuda_qlinear::Split>,
) -> cuda_qlinear::Affine4Kernels {
    cuda_qlinear::Affine4Kernels {
        gemv_blocks,
        pdl,
        split,
    }
}

/// The grouped routing kernel symbol for a plan stage.
pub fn grouped_symbol(stage: cuda_grouped::Stage) -> &'static str {
    match stage {
        cuda_grouped::Stage::PlanSmall => cuda_grouped::SYMBOL_PLAN,
        cuda_grouped::Stage::PlanRank => cuda_grouped::SYMBOL_RANK,
        cuda_grouped::Stage::PlanOffsets => cuda_grouped::SYMBOL_OFFSETS,
        cuda_grouped::Stage::PlanScatter => cuda_grouped::SYMBOL_SCATTER,
    }
}

/// Copies a launch's argument list so borrowed plans can be launched without owning their Args.
fn copy_args(src: &Args) -> Args {
    src.clone()
}

/// An open model host: one CUDA context and stream, the kit's modules, and the RoPE tables.
pub struct ModelHost<'a> {
    stream: Stream<'a>,
    kit: Kit<'a>,
    aot: aot::Set<'a>,
    rope: DeviceBuffer<'a>,
    rope_table_bytes: usize,
    rope_dim: usize,
    clusters: bool,
    gemv_blocks: usize,
    pdl: bool,
    // Declared last so streams, modules and buffers are released while the primary context is still current.
    ctx: Context<'a>,
}

impl<'a> ModelHost<'a> {
    /// Opens the context on `config.ordinal`, loads the kit's cubins and uploads the four RoPE tables.
    pub fn open(driver: &'a Driver, config: &ModelHostConfig) -> Result<Self, HostError> {
        config.validate()?;
        let table_bytes = config.rope_table_bytes().ok_or(HostError::BadConfig)?;
        let buffer_bytes = config.rope_buffer_bytes().ok_or(HostError::BadConfig)?;
        let ctx = Context::new(driver, config.ordinal)?;
        let clusters = clusters_for(config.clusters, driver.capability(config.ordinal)?);
        let stream = Stream::new(driver, true)?;
        let kit = Kit::open(driver, &config.kit_dir)?;
        let aot = aot::Set::load(driver, &ctx, &config.kit_dir.join("aot"), config.aot_weakest)?;
        let rope = DeviceBuffer::alloc(driver, buffer_bytes)?;
        for (j, name) in ROPE_FILES.iter().enumerate() {
            let path = config.kit_dir.join(name);
            let mut part = vec![0u8; table_bytes];
            let mut file = std::fs::File::open(&path).map_err(|e| HostError::Io(e.to_string()))?;
            use std::io::Read;
            file.read_exact(&mut part)
                .map_err(|_| HostError::ShortRopeTable)?;
            rope.upload(j * table_bytes, &part)?;
        }
        Ok(Self {
            stream,
            kit,
            aot,
            rope,
            rope_table_bytes: table_bytes,
            rope_dim: config.rope_dim,
            clusters,
            gemv_blocks: config.gemv_blocks,
            pdl: config.pdl,
            ctx,
        })
    }

    pub fn context(&self) -> &Context<'a> {
        &self.ctx
    }

    pub fn stream(&self) -> &Stream<'a> {
        &self.stream
    }

    pub fn kit(&self) -> &Kit<'a> {
        &self.kit
    }

    pub fn aot(&self) -> &aot::Set<'a> {
        &self.aot
    }

    /// Launches a planned Triton kernel on `stream` through the captured AOT set.
    pub fn run_triton_on(
        &self,
        stream: &Stream<'_>,
        launch: &crate::tri::TritonLaunch,
    ) -> Result<(), HostError> {
        self.aot
            .run(
                stream,
                &launch.name,
                launch.grid,
                &launch.args,
                &launch.consts,
            )
            .map_err(HostError::Aot)
    }

    /// Launches a planned Triton kernel on the host's stream.
    pub fn run_triton(&self, launch: &crate::tri::TritonLaunch) -> Result<(), HostError> {
        self.run_triton_on(&self.stream, launch)
    }

    /// Launches planned Triton kernels in order.
    pub fn run_triton_plans(
        &self,
        launches: &[crate::tri::TritonLaunch],
    ) -> Result<(), HostError> {
        for launch in launches {
            self.run_triton(launch)?;
        }
        Ok(())
    }

    pub fn rope_buffer(&self) -> &DeviceBuffer<'a> {
        &self.rope
    }

    pub fn rope_table_bytes(&self) -> usize {
        self.rope_table_bytes
    }

    pub fn rope_dim(&self) -> usize {
        self.rope_dim
    }

    /// Plain RoPE cos/sin device pointers (tables 0 and 1).
    pub fn rope_plain(&self) -> (DevicePtr, DevicePtr) {
        (
            self.rope.ptr(),
            self.rope.ptr() + self.rope_table_bytes as DevicePtr,
        )
    }

    /// Compressed RoPE cos/sin device pointers (tables 2 and 3).
    pub fn rope_compressed(&self) -> (DevicePtr, DevicePtr) {
        let b = self.rope_table_bytes as DevicePtr;
        (self.rope.ptr() + 2 * b, self.rope.ptr() + 3 * b)
    }

    pub fn launch_kernel(
        &self,
        module: &str,
        symbol: &str,
        cfg: Config,
        args: &mut Args,
    ) -> Result<(), HostError> {
        let f = self.kit.function(module, symbol)?;
        f.launch(cfg, &self.stream, args)?;
        Ok(())
    }

    pub fn affine4_kernels(
        &self,
        split: Option<cuda_qlinear::Split>,
    ) -> cuda_qlinear::Affine4Kernels {
        affine4_kernels_from(self.gemv_blocks, self.pdl, split)
    }

    fn launch_linear_plan(&self, plan: &LaunchPlan) -> Result<(), HostError> {
        let module = linear_module(&plan.function).ok_or_else(|| {
            HostError::MissingModule(format!("linear module for {}", plan.function))
        })?;
        let mut args = copy_args(&plan.args);
        self.launch_kernel(module, &plan.function, plan.config, &mut args)
    }

    fn launch_linear_plans(&self, plans: &[LaunchPlan]) -> Result<(), HostError> {
        for plan in plans {
            self.launch_linear_plan(plan)?;
        }
        Ok(())
    }

    pub fn affine4_pack(
        &self,
        words: u64,
        scales: u64,
        biases: u64,
        q: cuda_qlinear::Affine4,
    ) -> Result<(), HostError> {
        let plans = cuda_qlinear::pack_plans(words, scales, biases, q);
        self.launch_linear_plans(&plans)
    }

    fn require_lane_mode(&self, q: qmmf::Weight, mode: qmmf::Mode) -> Result<(), HostError> {
        if !lane_mode_matches(q.mode, mode) {
            return Err(HostError::Shape);
        }
        Ok(())
    }

    fn checkpoint_lane(
        &self,
        q: qmmf::Weight,
        inp: &LinearInputs,
        rows: usize,
        out: u64,
    ) -> Result<(), HostError> {
        if inp.ck_rows == 0 {
            return Err(HostError::Shape);
        }
        let ldx = if inp.ldx == 0 { q.k as usize } else { inp.ldx };
        let quant = cuda_ck::quant8(inp.x, ldx, rows, q.k as usize, q.act, inp.ck_rows);
        self.ck_launch(&quant)?;
        let part = if inp.ck_part != 0 { inp.ck_part } else { inp.part };
        let plan = cuda_ck::lane8(self.clusters, inp.ck_rows, rows, q, q.act, out, part)?;
        self.ck_lane(&plan)
    }

    fn lane_decode(
        &self,
        q: qmmf::Weight,
        inp: &LinearInputs,
        rows: usize,
        out: u64,
        out_kind: qmmf::Out,
    ) -> Result<(), HostError> {
        let lane = cuda_lane::Lane {
            clusters: self.clusters,
        };
        let ldx = if inp.ldx == 0 { q.k as usize } else { inp.ldx };
        let plan = cuda_lane::lane_plan(&lane, inp.x, ldx, rows, &q, out, out_kind, inp.part)?;
        self.launch_linear_plans(&plan.launches)
    }

    fn prompt_lane(
        &self,
        q: qmmf::Weight,
        inp: &LinearInputs,
        rows: usize,
        out: u64,
        out_kind: qmmf::Out,
    ) -> Result<(), HostError> {
        let ldx = if inp.ldx == 0 { q.k as usize } else { inp.ldx };
        let plan = cuda_lane::prompt_plan(inp.x, ldx, rows, &q, out, out_kind)?;
        self.launch_linear_plan(&plan)
    }

    pub fn linear_decode(
        &self,
        w: &cuda_qlinear::Weight,
        rows: usize,
        out: u64,
        inp: &LinearInputs,
        split: Option<cuda_qlinear::Split>,
    ) -> Result<(), HostError> {
        match w {
            cuda_qlinear::Weight::Affine4(q) => {
                if inp.ldx != 0 && inp.ldx != q.k {
                    return Err(HostError::Shape);
                }
                let kernels = self.affine4_kernels(split);
                let plan = cuda_qlinear::decode_plan(inp.x, inp.sums, *q, out, rows, &kernels)?;
                self.launch_linear_plan(&plan)
            }
            cuda_qlinear::Weight::Fp8g(q) => {
                self.require_lane_mode(*q, qmmf::Mode::Fp8g)?;
                self.lane_decode(*q, inp, rows, out, qmmf::Out::Bf16)
            }
            cuda_qlinear::Weight::Nvfp4(q) => {
                self.require_lane_mode(*q, qmmf::Mode::Fp4)?;
                self.lane_decode(*q, inp, rows, out, qmmf::Out::Bf16)
            }
            cuda_qlinear::Weight::Fp8(q) => {
                self.require_lane_mode(*q, qmmf::Mode::Fp8)?;
                if use_checkpoint(*q, inp.ck_rows) {
                    self.checkpoint_lane(*q, inp, rows, out)
                } else {
                    self.lane_decode(*q, inp, rows, out, qmmf::Out::Bf16)
                }
            }
            cuda_qlinear::Weight::Bf16(q) => {
                self.require_lane_mode(*q, qmmf::Mode::Bf16)?;
                self.lane_decode(*q, inp, rows, out, qmmf::Out::Bf16)
            }
        }
    }

    pub fn linear_prompt(
        &self,
        w: &cuda_qlinear::Weight,
        rows: usize,
        out: u64,
        inp: &LinearInputs,
    ) -> Result<(), HostError> {
        match w {
            cuda_qlinear::Weight::Affine4(q) => {
                if inp.ldx != 0 && inp.ldx != q.k {
                    return Err(HostError::Shape);
                }
                let plan = cuda_qlinear::prompt_plan(inp.x, *q, out, rows);
                self.launch_linear_plan(&plan)
            }
            cuda_qlinear::Weight::Fp8g(q) => {
                self.require_lane_mode(*q, qmmf::Mode::Fp8g)?;
                self.lane_decode(*q, inp, rows, out, qmmf::Out::Bf16)
            }
            cuda_qlinear::Weight::Nvfp4(q) => {
                self.require_lane_mode(*q, qmmf::Mode::Fp4)?;
                self.prompt_lane(*q, inp, rows, out, qmmf::Out::Bf16)
            }
            cuda_qlinear::Weight::Fp8(q) => {
                self.require_lane_mode(*q, qmmf::Mode::Fp8)?;
                if use_checkpoint(*q, inp.ck_rows) {
                    self.checkpoint_lane(*q, inp, rows, out)
                } else {
                    self.prompt_lane(*q, inp, rows, out, qmmf::Out::Bf16)
                }
            }
            cuda_qlinear::Weight::Bf16(q) => {
                self.require_lane_mode(*q, qmmf::Mode::Bf16)?;
                self.lane_decode(*q, inp, rows, out, qmmf::Out::Bf16)
            }
        }
    }

    pub fn linear_decode_f32(
        &self,
        w: &cuda_qlinear::Weight,
        rows: usize,
        out: u64,
        inp: &LinearInputs,
    ) -> Result<(), HostError> {
        match w {
            cuda_qlinear::Weight::Nvfp4(q) => {
                self.lane_decode(*q, inp, rows, out, qmmf::Out::F32)
            }
            _ => Err(HostError::Shape),
        }
    }

    pub fn linear_prompt_f32(
        &self,
        w: &cuda_qlinear::Weight,
        rows: usize,
        out: u64,
        inp: &LinearInputs,
    ) -> Result<(), HostError> {
        match w {
            cuda_qlinear::Weight::Nvfp4(q) => {
                self.prompt_lane(*q, inp, rows, out, qmmf::Out::F32)
            }
            _ => Err(HostError::Shape),
        }
    }

    pub fn embed_rows_affine4(
        &self,
        ids: u64,
        w: u64,
        scales: u64,
        biases: u64,
        out: u64,
        rows: usize,
        d: usize,
    ) -> Result<(), HostError> {
        let Some(mut plan) = cuda_embed_rows::affine4(ids, w, scales, biases, out, rows, d)? else {
            return Ok(());
        };
        self.launch_kernel(
            "embed_rows",
            cuda_embed_rows::AFFINE4_FN,
            plan.config,
            &mut plan.args,
        )
    }

    pub fn embed_rows_bf16(
        &self,
        ids: u64,
        w: u64,
        out: u64,
        rows: usize,
        d: usize,
    ) -> Result<(), HostError> {
        let Some(mut plan) = cuda_embed_rows::bf16(ids, w, out, rows, d)? else {
            return Ok(());
        };
        self.launch_kernel(
            "embed_rows",
            cuda_embed_rows::BF16_FN,
            plan.config,
            &mut plan.args,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn rms(
        &self,
        x: u64,
        x_kind: Kind,
        w: Option<u64>,
        y: u64,
        y_kind: Kind,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<(), HostError> {
        let Some(mut plan) = cuda_norms::rms(x, x_kind, w, y, y_kind, rows, width, eps)? else {
            return Ok(());
        };
        self.launch_kernel("norms", plan.function, plan.config, &mut plan.args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_rms(
        &self,
        x: u64,
        x_kind: Kind,
        res: u64,
        w1: Option<u64>,
        w2: u64,
        y: u64,
        y_kind: Kind,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<(), HostError> {
        let Some(mut plan) =
            cuda_norms::add_rms(x, x_kind, res, w1, w2, y, y_kind, rows, width, eps)?
        else {
            return Ok(());
        };
        self.launch_kernel("norms", plan.function, plan.config, &mut plan.args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_rms_h(
        &self,
        x: u64,
        r: Option<u64>,
        w: u64,
        w_kind: Kind,
        h: u64,
        y: u64,
        xs: Option<u64>,
        rows: usize,
        width: usize,
        eps: f32,
    ) -> Result<(), HostError> {
        let Some(mut plan) =
            cuda_norms::add_rms_h(x, r, w, w_kind, h, y, xs, rows, width, eps)?
        else {
            return Ok(());
        };
        self.launch_kernel("norms", plan.function, plan.config, &mut plan.args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gated_rms(
        &self,
        y: u64,
        y_ld: usize,
        z: u64,
        z_ld: usize,
        w: u64,
        out: u64,
        xs: Option<u64>,
        rows: usize,
        heads: usize,
        dv: usize,
        eps: f32,
    ) -> Result<(), HostError> {
        let Some(mut plan) =
            cuda_norms::gated_rms(y, y_ld, z, z_ld, w, out, xs, rows, heads, dv, eps)?
        else {
            return Ok(());
        };
        self.launch_kernel("norms", plan.function, plan.config, &mut plan.args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn draw(
        &self,
        logits: u64,
        vocab: usize,
        rule_ptr: u64,
        meta: u64,
        offset: usize,
        out: u64,
        rows: usize,
        ids: Option<u64>,
        prob: Option<u64>,
    ) -> Result<(), HostError> {
        let mut plan = cuda_sample::draw(
            logits, vocab, rule_ptr, meta, offset, out, rows, ids, prob,
        );
        self.launch_kernel("sample", plan.function, plan.config, &mut plan.args)
    }

    pub fn logprob_rows(
        &self,
        logits: u64,
        vocab: usize,
        picks: u64,
        k: u8,
        rank: bool,
        out: u64,
        rows: usize,
    ) -> Result<(), HostError> {
        let mut plan = cuda_sample::logprob_rows(logits, vocab, picks, k, rank, out, rows);
        self.launch_kernel("sample", plan.function, plan.config, &mut plan.args)
    }

    pub fn rank_sum(
        &self,
        peers: u64,
        own: u64,
        world: usize,
        rank: usize,
        n: usize,
        out: u64,
    ) -> Result<(), HostError> {
        let mut plan = cuda_rank_scatter::rank_sum(peers, own, world, rank, n, out);
        self.launch_kernel(
            "rank_sum",
            cuda_rank_scatter::SYMBOL_RANK_SUM,
            plan.config,
            &mut plan.args,
        )
    }

    pub fn modelopt_fp8_lane(
        &self,
        src: u64,
        out: u64,
        n: usize,
        k: usize,
    ) -> Result<(), HostError> {
        let mut plan = cuda_modelopt::fp8_lane(src, out, n, k);
        self.launch_kernel("modelopt_pack", plan.function, plan.config, &mut plan.args)
    }

    pub fn modelopt_bf16_lane(
        &self,
        src: u64,
        out: u64,
        n: usize,
        k: usize,
    ) -> Result<(), HostError> {
        let mut plan = cuda_modelopt::bf16_lane(src, out, n, k);
        self.launch_kernel("modelopt_pack", plan.function, plan.config, &mut plan.args)
    }

    pub fn modelopt_fp4_lane(
        &self,
        codes: u64,
        scales: u64,
        words: u64,
        tiles: u64,
        n: usize,
        k: usize,
    ) -> Result<(), HostError> {
        let mut plan = cuda_modelopt::fp4_lane(codes, scales, words, tiles, n, k);
        self.launch_kernel("modelopt_pack", plan.words.function, plan.words.config, &mut plan.words.args)?;
        self.launch_kernel("modelopt_pack", plan.scales.function, plan.scales.config, &mut plan.scales.args)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn modelopt_fp4_experts(
        &self,
        codes: u64,
        scales: u64,
        out: u64,
        count: usize,
        n: usize,
        ks: usize,
        k0: usize,
        k: usize,
        parts: usize,
        m: usize,
    ) -> Result<(), HostError> {
        let mut plan = cuda_modelopt::fp4_experts(
            codes, scales, out, count, n, ks, k0, k, parts, m,
        )?;
        self.launch_kernel("modelopt_pack", plan.function, plan.config, &mut plan.args)
    }

    pub fn grouped_route(&self, plans: &[cuda_grouped::Launch]) -> Result<(), HostError> {
        for plan in plans {
            let Some(stage) = plan.stage else {
                continue;
            };
            let mut args = copy_args(&plan.args);
            self.launch_kernel("experts", grouped_symbol(stage), plan.config, &mut args)?;
        }
        Ok(())
    }

    pub fn exlr8_launch(&self, plan: &cuda_exlr8::Launch) -> Result<(), HostError> {
        let module = exlr8_module(&plan.function);
        let mut args = copy_args(&plan.args);
        self.launch_kernel(module, &plan.function, plan.config, &mut args)
    }

    pub fn ck_launch(&self, plan: &cuda_ck::Launch) -> Result<(), HostError> {
        let module = ck_module(plan.function).ok_or_else(|| {
            HostError::MissingModule(format!("ck module for {}", plan.function))
        })?;
        let mut args = copy_args(&plan.args);
        self.launch_kernel(module, plan.function, plan.config, &mut args)
    }

    pub fn ck_lane(&self, plan: &cuda_ck::LanePlan) -> Result<(), HostError> {
        for (module, launch) in ck_lane_launches(plan)? {
            let mut args = copy_args(&launch.args);
            self.launch_kernel(module, launch.function, launch.config, &mut args)?;
        }
        Ok(())
    }

    pub fn experts_launch(&self, plan: &cuda_experts::Launch) -> Result<(), HostError> {
        let module = experts_module(plan.function);
        let mut args = copy_args(&plan.args);
        self.launch_kernel(module, plan.function, plan.config, &mut args)
    }

    /// Launches the vision tower's FMHA kernel (torch's memory-efficient attention cubin).
    pub fn vision_fmha(
        &self,
        q: u64,
        k: u64,
        v: u64,
        out: u64,
        n: usize,
        heads: usize,
    ) -> Result<(), HostError> {
        let plan = fmha::plan(q, k, v, out, n, heads)?;
        let mut args = copy_args(&plan.args);
        self.launch_kernel(VISION_FMHA_MODULE, fmha::KERNEL_NAME, plan.config, &mut args)
    }

    /// Launches the vision tower's span_rows kernel: the image span's rows into `out`.
    pub fn vit_span_rows(
        &self,
        types_at: u64,
        rows: u64,
        image_start: u64,
        image_newline: u64,
        image_end: u64,
        out: u64,
        t: usize,
        rows_at: u64,
    ) -> Result<(), HostError> {
        let plan = vit_plan::span_rows_plan(
            types_at,
            rows,
            image_start,
            image_newline,
            image_end,
            out,
            t,
            vit_plan::MODEL_DIM,
            rows_at,
        )?;
        let mut args = copy_args(&plan.args);
        self.launch_kernel(VIT_OPS_MODULE, vit_plan::SPAN_SYMBOL, plan.config, &mut args)
    }

    /// Launches the vision tower's bf16 elementwise add kernel over `count` elements.
    pub fn vit_add(&self, x: u64, y: u64, count: usize) -> Result<(), HostError> {
        let mut args = Args::new();
        args.add(x);
        args.add(y);
        args.add(count as u64);
        let cfg = Config {
            grid: crate::cuda_abi::Dim3 {
                x: vit_plan::blocks_for(count, 256),
                y: 1,
                z: 1,
            },
            block: crate::cuda_abi::Dim3 {
                x: 256,
                y: 1,
                z: 1,
            },
            ..Config::default()
        };
        self.launch_kernel(VIT_OPS_MODULE, VIT_ADD_SYMBOL, cfg, &mut args)
    }
}

/// The module and launch pairs ck_lane dispatches, in order: the lane kernel then its optional reduce.
fn ck_lane_launches(
    plan: &cuda_ck::LanePlan,
) -> Result<Vec<(&'static str, &cuda_ck::Launch)>, HostError> {
    let mut out = Vec::with_capacity(1 + usize::from(plan.reduce.is_some()));
    for launch in std::iter::once(&plan.lane).chain(plan.reduce.as_ref()) {
        let module = ck_module(launch.function).ok_or_else(|| {
            HostError::MissingModule(format!("ck module for {}", launch.function))
        })?;
        out.push((module, launch));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn host_error_displays_aot_errors() {
        let e = HostError::Aot(aot::AotError::MissingTritonVariant {
            function: "k".to_string(),
        });
        assert_eq!(
            e.to_string(),
            "AOT error: no captured Triton variant of k for this launch"
        );
        let converted: HostError = aot::AotError::Invalid.into();
        assert_eq!(converted, HostError::Aot(aot::AotError::Invalid));
        assert_eq!(converted.to_string(), "AOT error: invalid Triton launch");
    }

    #[test]
    fn rope_rows_and_table_bytes_follow_the_model_layout() {
        let c = ModelHostConfig::new(0, "/tmp/kit", 262144, 16, 128);
        assert_eq!(c.validate(), Ok(()));
        let rows = 262144 + 16 + 1;
        let table = rows * 64 * 4;
        assert_eq!(c.rope_rows(), Some(rows));
        assert_eq!(c.rope_table_bytes(), Some(table));
        assert_eq!(c.rope_buffer_bytes(), Some(4 * table));

        assert_eq!(
            ModelHostConfig::new(0, "/tmp", 1, 1, 0).validate(),
            Err(HostError::BadConfig)
        );
        assert_eq!(
            ModelHostConfig::new(0, "/tmp", 1, 1, 3).validate(),
            Err(HostError::BadConfig)
        );
        assert_eq!(
            ModelHostConfig::new(0, "/tmp", usize::MAX, 1, 2).rope_rows(),
            None
        );
    }

    #[test]
    fn vision_and_fmha_module_constants_and_launch_targets() {
        assert_eq!(VISION_FMHA_MODULE, "vision_fmha");
        assert_eq!(VIT_OPS_MODULE, "dsv41_ops");
        assert!(!VISION_FMHA_MODULE.is_empty());
        assert!(!VIT_OPS_MODULE.is_empty());
        assert_eq!(fmha::CUBIN_FILE, "torch_fmha_sm120.cubin");

        let fmha_plan = fmha::plan(0x11, 0x22, 0x33, 0x44, 130, 16).unwrap();
        assert_eq!(fmha_plan.function, fmha::KERNEL_NAME);
        assert_eq!(
            vision_launch_target(&fmha_plan.function),
            Some((VISION_FMHA_MODULE, fmha::KERNEL_NAME))
        );
        assert_eq!(vision_launch_target(fmha::KERNEL_NAME), Some(("vision_fmha", fmha::KERNEL_NAME)));

        let span = vit_plan::span_rows_plan(0x10, 0x20, 0x30, 0x40, 0x50, 0x60, 3, vit_plan::MODEL_DIM, 0x70)
            .unwrap();
        assert_eq!(span.function, vit_plan::SPAN_SYMBOL);
        assert_eq!(
            span.config.grid,
            crate::cuda_abi::Dim3 {
                x: vit_plan::blocks_for(3 * vit_plan::MODEL_DIM, 256),
                y: 1,
                z: 1,
            }
        );
        assert_eq!(span.config.block, crate::cuda_abi::Dim3 { x: 256, y: 1, z: 1 });
        assert_eq!(span.args.len(), 9);
        for (i, expect) in [0x10u64, 0x20, 0x30, 0x40, 0x50, 0x60].into_iter().enumerate() {
            assert_eq!(span.args.integer(i), Some(expect));
        }
        assert_eq!(span.args.integer(6), Some(3));
        assert_eq!(span.args.integer(7), Some(vit_plan::MODEL_DIM as u64));
        assert_eq!(span.args.integer(8), Some(0x70));
        assert_eq!(
            vision_launch_target(&span.function),
            Some((VIT_OPS_MODULE, vit_plan::SPAN_SYMBOL))
        );
        assert_eq!(
            vision_launch_target(VIT_ADD_SYMBOL),
            Some((VIT_OPS_MODULE, "tf_ds_add_bf16_kernel"))
        );
        assert_eq!(vision_launch_target("tf_ds_bogus_kernel"), None);
    }

    #[test]
    fn kit_names_and_rope_files_match_the_reference() {
        assert_eq!(REQUIRED_KIT_FILES.len(), 4);
        assert!(!REQUIRED_KIT_FILES.contains(&fmha::CUBIN_FILE));
        assert!(!OPTIONAL_KIT_FILES.contains(&fmha::CUBIN_FILE));
        assert_eq!(stem("linear.cubin"), "linear");
        assert_eq!(stem("experts_cb.cubin"), "experts_cb");
        assert_eq!(stem("norms"), "norms");
        assert_eq!(ROPE_FILES[0], "rope-plain-cos.f32");
        assert_eq!(ROPE_FILES[3], "rope-compressed-sin.f32");
    }

    #[test]
    fn aligned_image_keeps_bytes_and_alignment() {
        let src: Vec<u8> = (0..37).map(|i| (i * 3 + 1) as u8).collect();
        let img = AlignedImage::from_bytes(&src);
        assert_eq!(img.bytes(), src.as_slice());
        assert_eq!(img.blocks.as_ptr() as usize % 16, 0);
        assert_eq!(AlignedImage::from_bytes(&[]).bytes(), b"");
        assert_eq!(
            cubin_path(Path::new("/k"), "norms.cubin"),
            PathBuf::from("/k/cubins/norms.cubin")
        );
    }

    #[test]
    fn optional_kit_files_include_the_extra_modules() {
        for name in [
            "modelopt_pack.cubin",
            "ck_lane.cubin",
            "ck_experts.cubin",
            "exlr8.cubin",
            "exlr8_dense.cubin",
            "experts_pack.cubin",
            "affine4_pack.cubin",
            "dsv41_ops.cubin",
            "dsv41_rdma.cubin",
            "dsv41_experts_par.cubin",
            "dsv41_torch.cubin",
        ] {
            assert!(OPTIONAL_KIT_FILES.contains(&name), "missing {name}");
        }
        for name in ["embed_rows.cubin", "norms.cubin", "sample.cubin", "qmmf.cubin", "rank_sum.cubin"] {
            assert!(OPTIONAL_KIT_FILES.contains(&name), "missing {name}");
        }
        for name in ["qmm_group.cubin", "qmm_prefill.cubin", "lane_gemv.cubin", "prompt16.cubin"] {
            assert!(OPTIONAL_KIT_FILES.contains(&name), "missing {name}");
        }
    }

    #[test]
    fn module_selection_maps_kernel_symbols_to_cubins() {
        assert_eq!(exlr8_module("tf_exlr8_dense_4"), "exlr8_dense");
        assert_eq!(exlr8_module("tf_exlr8_dense_decode"), "exlr8_dense");
        assert_eq!(exlr8_module("tf_exlr8_rotate"), "exlr8");
        assert_eq!(exlr8_module("tf_exlr8_combine"), "exlr8");

        assert_eq!(ck_module("tf_ck8_16"), Some("ck_lane"));
        assert_eq!(ck_module("tf_ck8_64sc"), Some("ck_lane"));
        assert_eq!(ck_module("tf_ck_quant8"), Some("ck_lane"));
        assert_eq!(ck_module("tf_ck_quant4"), Some("ck_experts"));
        assert_eq!(ck_module("tf_ck_pack4"), Some("ck_experts"));
        assert_eq!(ck_module("tf_ck_pack4_scales"), Some("ck_experts"));
        assert_eq!(ck_module("tf_ck4_up_relu2"), Some("ck_experts"));
        assert_eq!(ck_module("tf_ck4_down_f32"), Some("ck_experts"));
        assert_eq!(ck_module("tf_ck_unknown"), None);

        assert_eq!(experts_module("experts_pack"), "experts_pack");
        assert_eq!(experts_module("_ZN15tf_experts_pack11pack_kernel"), "experts_pack");
        assert_eq!(experts_module("_ZN10tf_experts13expert_kernel"), "experts");
    }

    #[test]
    fn grouped_symbols_match_the_stage_constants() {
        assert_eq!(grouped_symbol(cuda_grouped::Stage::PlanSmall), cuda_grouped::SYMBOL_PLAN);
        assert_eq!(grouped_symbol(cuda_grouped::Stage::PlanRank), cuda_grouped::SYMBOL_RANK);
        assert_eq!(grouped_symbol(cuda_grouped::Stage::PlanOffsets), cuda_grouped::SYMBOL_OFFSETS);
        assert_eq!(grouped_symbol(cuda_grouped::Stage::PlanScatter), cuda_grouped::SYMBOL_SCATTER);
    }

    #[test]
    fn model_host_config_defaults_and_validation() {
        let c = ModelHostConfig::new(0, "/tmp/kit", 1024, 16, 128);
        assert_eq!(c.validate(), Ok(()));
        assert!(c.clusters);
        assert_eq!(c.gemv_blocks, 128);
        assert!(!c.pdl);

        let mut bad = c.clone();
        bad.gemv_blocks = 0;
        assert_eq!(bad.validate(), Err(HostError::BadConfig));

        let mut no_clusters = c.clone();
        no_clusters.clusters = false;
        assert_eq!(no_clusters.validate(), Ok(()));
    }

    #[test]
    fn linear_inputs_default_to_zero() {
        let inp = LinearInputs::default();
        assert_eq!(
            inp,
            LinearInputs {
                x: 0,
                ldx: 0,
                sums: 0,
                part: 0,
                ck_rows: 0,
                ck_part: 0,
            }
        );
        assert_eq!(inp.x, 0);
        assert_eq!(inp.ldx, 0);
        assert_eq!(inp.sums, 0);
        assert_eq!(inp.part, 0);
        assert_eq!(inp.ck_rows, 0);
        assert_eq!(inp.ck_part, 0);
    }

    #[test]
    fn affine4_kernels_carry_host_knobs_and_split() {
        let sp = cuda_qlinear::Split {
            work: 0x10,
            tickets: 0x20,
            work_len: 4096,
        };
        let k = affine4_kernels_from(64, true, Some(sp));
        assert_eq!(k.gemv_blocks, 64);
        assert!(k.pdl);
        assert_eq!(k.split, Some(sp));

        let none = affine4_kernels_from(128, false, None);
        assert_eq!(none.gemv_blocks, 128);
        assert!(!none.pdl);
        assert_eq!(none.split, None);
    }

    #[test]
    fn linear_module_maps_every_known_symbol_family() {
        assert_eq!(linear_module(cuda_qlinear::symbols::GROUP), Some("qmm_group"));
        assert_eq!(linear_module(cuda_qlinear::symbols::PREFILL), Some("qmm_prefill"));
        assert_eq!(linear_module(cuda_qlinear::symbols::GEMV), Some("lane_gemv"));
        assert_eq!(
            linear_module(cuda_qlinear::symbols::GEMV_SPLIT),
            Some("lane_gemv")
        );
        assert_eq!(
            linear_module(cuda_qlinear::symbols::PACK_WORDS),
            Some("affine4_pack")
        );
        assert_eq!(
            linear_module(cuda_qlinear::symbols::PACK_SCALES),
            Some("affine4_pack")
        );

        let qmm = qmmf::symbol(qmmf::Mode::Fp4, 16, false, false, false);
        assert_eq!(linear_module(&qmm), Some("qmmf"));
        assert_eq!(linear_module(qmmf::REDUCE_SYMBOLS[0]), Some("qmmf"));
        assert_eq!(linear_module(qmmf::REDUCE_SYMBOLS[1]), Some("qmmf"));
        assert_eq!(linear_module("tf_qmmf_kernel"), None);
        assert_eq!(linear_module("reduce_rows"), None);

        for symbol in nvfp4::prompt_symbols() {
            assert_eq!(linear_module(symbol), Some("prompt16"));
        }
        assert_eq!(linear_module("tf_prompt16_kernel"), None);
        assert_eq!(linear_module("tf_unknown"), None);
    }

    #[test]
    fn affine4_pack_plans_launch_words_then_scales_then_biases() {
        let q = cuda_qlinear::Affine4 {
            w: 0x10,
            s: 0x20,
            b: 0x30,
            n: 2560,
            k: 512,
            npad: 2560,
        };
        let plans = cuda_qlinear::pack_plans(0x40, 0x50, 0x60, q);
        let functions: Vec<&str> = plans.iter().map(|p| p.function.as_str()).collect();
        assert_eq!(
            functions,
            vec![
                cuda_qlinear::symbols::PACK_WORDS,
                cuda_qlinear::symbols::PACK_SCALES,
                cuda_qlinear::symbols::PACK_SCALES,
            ]
        );
        let modules: Vec<Option<&'static str>> = plans
            .iter()
            .map(|p| linear_module(&p.function))
            .collect();
        assert_eq!(
            modules,
            vec![
                Some("affine4_pack"),
                Some("affine4_pack"),
                Some("affine4_pack")
            ]
        );
    }

    #[test]
    fn affine4_decode_and_prompt_plans_select_expected_modules() {
        let kernels = affine4_kernels_from(128, false, None);
        let group_q = cuda_qlinear::Affine4 {
            w: 0,
            s: 0,
            b: 0,
            n: 2560,
            k: 512,
            npad: 2560,
        };
        let group = cuda_qlinear::decode_plan(0, 0, group_q, 0, 1, &kernels).unwrap();
        assert_eq!(group.function, cuda_qlinear::symbols::GROUP);
        assert_eq!(linear_module(&group.function), Some("qmm_group"));

        let gemv_q = cuda_qlinear::Affine4 {
            w: 0,
            s: 0,
            b: 0,
            n: 2688,
            k: 4096,
            npad: 2688,
        };
        let gemv = cuda_qlinear::decode_plan(0, 0, gemv_q, 0, 1, &kernels).unwrap();
        assert_eq!(gemv.function, cuda_qlinear::symbols::GEMV);
        assert_eq!(linear_module(&gemv.function), Some("lane_gemv"));

        let split = cuda_qlinear::Split {
            work: 0,
            tickets: 0,
            work_len: 64 * 1024 * 1024,
        };
        let split_kernels = affine4_kernels_from(128, false, Some(split));
        let gemv_split =
            cuda_qlinear::decode_plan(0, 0, gemv_q, 0, 1, &split_kernels).unwrap();
        assert_eq!(gemv_split.function, cuda_qlinear::symbols::GEMV_SPLIT);
        assert_eq!(linear_module(&gemv_split.function), Some("lane_gemv"));

        let prompt = cuda_qlinear::prompt_plan(0, group_q, 0, 1);
        assert_eq!(prompt.function, cuda_qlinear::symbols::PREFILL);
        assert_eq!(linear_module(&prompt.function), Some("qmm_prefill"));
    }

    #[test]
    fn lane_mode_and_checkpoint_dispatch_follow_the_weight_view() {
        assert!(lane_mode_matches(qmmf::Mode::Fp4, qmmf::Mode::Fp4));
        assert!(!lane_mode_matches(qmmf::Mode::Fp4, qmmf::Mode::Fp8g));
        let mut scaled = qmmf::Weight::new(qmmf::Mode::Fp8, 0, 0, 0.5, 64, 64, 128);
        scaled.act = 0.5;
        let unscaled = qmmf::Weight::new(qmmf::Mode::Fp8, 0, 0, 0.5, 64, 64, 128);
        assert!(use_checkpoint(scaled, 4096));
        assert!(!use_checkpoint(scaled, 0));
        assert!(!use_checkpoint(unscaled, 4096));
    }

    #[test]
    fn linear_module_rejects_unknown_and_clusters_require_sm90() {
        assert_eq!(linear_module("tf_qmm_bogus"), None);
        assert_eq!(linear_module("tf_prompt16_bogus"), None);
        assert!(clusters_for(true, 90));
        assert!(!clusters_for(true, 89));
        assert!(!clusters_for(false, 121));
    }

    #[test]
    fn lane_and_prompt16_plans_select_expected_modules() {
        let lane = cuda_lane::Lane { clusters: true };
        let w = qmmf::Weight::new(qmmf::Mode::Fp4, 0x11, 0x22, 0.5, 2560, 6144, 2560);
        let plan = cuda_lane::lane_plan(&lane, 0x10, 6144, 3, &w, 0x20, qmmf::Out::Bf16, 0).unwrap();
        for launch in &plan.launches {
            assert_eq!(linear_module(&launch.function), Some("qmmf"));
        }
        let prompt = cuda_lane::prompt_plan(0x10, 6144, 300, &w, 0x20, qmmf::Out::Bf16).unwrap();
        assert_eq!(linear_module(&prompt.function), Some("prompt16"));
    }

    #[test]
    fn ck_lane_dispatches_lane_and_optional_reduce() {
        let plan = cuda_ck::LanePlan {
            lane: cuda_ck::Launch {
                function: "tf_ck8_16c",
                ..Default::default()
            },
            reduce: Some(cuda_ck::Launch {
                function: cuda_ck::REDUCE_FN,
                ..Default::default()
            }),
        };
        let launches = ck_lane_launches(&plan).unwrap();
        assert_eq!(launches.len(), 2);
        assert_eq!((launches[0].0, launches[0].1.function), ("ck_lane", "tf_ck8_16c"));
        assert_eq!((launches[1].0, launches[1].1.function), ("ck_lane", cuda_ck::REDUCE_FN));

        let single = cuda_ck::LanePlan {
            lane: cuda_ck::Launch {
                function: "tf_ck8_16",
                ..Default::default()
            },
            reduce: None,
        };
        let launches = ck_lane_launches(&single).unwrap();
        assert_eq!(launches.len(), 1);
        assert_eq!(launches[0].1.function, "tf_ck8_16");

        let unknown = cuda_ck::LanePlan {
            lane: cuda_ck::Launch {
                function: "tf_ck_unknown",
                ..Default::default()
            },
            reduce: None,
        };
        assert!(ck_lane_launches(&unknown).is_err());
    }
}
