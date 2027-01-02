//! Native DeepSeek-V4.1 engine host settings, refusal messages and rank-cache sizing.
//! Mirrors the pure parts of `native.zig`, plus the constants/flags `model.zig` and `lanes.zig` expose.

use std::fs;
use std::path::PathBuf;

use tf_config::engine_config::{EngineConfig, EngineConfigError};
pub use tf_config::engine_config::{
    CHUNK_ROWS, DEFAULT_CONTEXT, MAX_STREAMS, MAX_STREAMS_DEFAULT, PASS_FROM_DEFAULT, RESUME_ROWS,
    ROUND_DEFAULT_ROWS, ROUND_MAX_ROWS, ServedK,
};
use tf_lanes::backend::Backend;
use tf_lanes::config::Model as Facts;
use tf_lanes::prompt_cache;
use tf_lanes::stream::LaneVision;

use crate::cublas::Blas;
use crate::cuda_driver::Driver;
use crate::engine::EngineError;
use crate::lanes::Lanes;
use crate::model::{self, Model};
use crate::rank_cache;
use crate::vision::{Vision, VisionCpu, VisionDeps};

pub const MODEL_TYPE: &str = "deepseek_v41";
pub const FORMATS: &[&str] = &["exl3-mul1"];
pub const MAX_SEGMENTS: u32 = 1;
pub const PROMPT_ROWS: u32 = 4096;
pub const WAVE_ROWS: usize = 2048;
pub const RING_BYTES: usize = 4456448;

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeError {
    #[error("UnsupportedWorld")]
    UnsupportedWorld,
    #[error("NoMaster")]
    NoMaster,
    #[error("BadMaster")]
    BadMaster,
    #[error("BadWorld")]
    BadWorld,
    #[error("BadRank")]
    BadRank,
    #[error("BadPort")]
    BadPort,
    #[error("BadArena")]
    BadArena,
    #[error("BadWindow")]
    BadWindow,
    #[error("NoRankCache")]
    NoRankCache,
    #[error("SeveralRankCaches")]
    SeveralRankCaches,
    #[error("NoKit")]
    NoKit,
    #[error("BadRoundRows")]
    BadRoundRows,
    #[error("BadRoundMs")]
    BadRoundMs,
    #[error("BadStreams")]
    BadStreams,
    #[error("BadFixK")]
    BadFixK,
    #[error("BadDraftFloor")]
    BadDraftFloor,
    #[error("BadFill")]
    BadFill,
    #[error("BadPassRows")]
    BadPassRows,
    #[error("BadNeighborMode")]
    BadNeighborMode,
    #[error("BadIdxSplit")]
    BadIdxSplit,
    #[error("BadAddress")]
    BadAddress,
    #[error("NoRdmaKernels")]
    NoRdmaKernels,
    #[error("NoFreeSlot")]
    NoFreeSlot,
    #[error("SettingsDiffer")]
    SettingsDiffer,
    #[error("ContextFull")]
    ContextFull,
    #[error("PromptTooLong")]
    PromptTooLong,
    #[error("NoVisionKit")]
    NoVisionKit,
}

/// A request or a start the native engine refuses, in words; None when it is not one of its own.
pub fn explain(err: NativeError) -> Option<&'static str> {
    Some(match err {
        NativeError::UnsupportedWorld => "the native DeepSeek-V4.1 engine runs tensor parallel over two GPUs: set TF_TP_WORLD=2",
        NativeError::NoMaster | NativeError::BadMaster => "set TF_TP_MASTER to rank 0's fabric address (rank 1: tf-dsv41-lanes MODEL CACHE 1 2 MASTER PORT KIT; ranks 1-3 of four: ... G 4 ...)",
        NativeError::NoRdmaKernels => "TF_RDMA_DEVICES at world 4 needs TF_DS_RDMA_KERNELS (rdma_gather.cu's fatbin) in a build without the kernel images",
        NativeError::NoRankCache => "set TF_DS_RANK_CACHE to the lane's per-rank weight files",
        NativeError::NoKit => "set TF_DS_KIT to the kernel kit (cubins/, the RoPE tables, engram.json)",
        NativeError::NoFreeSlot => "this engine serves TF_DS_STREAMS streams at once (default 4): --parallel at most that",
        NativeError::BadRank => "TF_TP_RANK: this node's rank, below TF_TP_WORLD (0 for the server, 1 for the follower)",
        NativeError::BadRoundRows => "TF_DS_ROUND_ROWS: a round's rows at most, 16 .. 64",
        NativeError::BadStreams => "TF_DS_STREAMS: the pool's streams, 1 .. 32",
        NativeError::BadPassRows => "TF_DS_PASS_ROWS: a multiple of 2,048 from 2,048 to the build's pass rows; TF_DS_PASS_FROM: a position",
        NativeError::BadFill => "TF_FILL_CHUNKS, TF_FILL_FIRST and TF_FILL_ROUNDS: whole numbers (a prompt piece's chunks of 2,048 tokens, the first piece's, the other streams' rounds between two pieces)",
        NativeError::BadWindow => "TF_DS_WINDOW: the streams' shared positions, at least --context",
        NativeError::BadNeighborMode => "TF_DS_NEIGHBOR_RDMA: 0 or 1",
        NativeError::BadIdxSplit => "TF_DS_IDX_SPLIT: a whole number of columns",
        NativeError::SettingsDiffer => "a follower rank runs other settings than this server (the line above says which): give every rank the same TF_DS_STREAMS (the followers: --streams), TF_DS_ROUND_ROWS (--round-rows), RDMA devices, drafter, TF_DS_REPLAY_FLOOR and TF_DS_IDX_SPLIT, and every follower a --pool of at least the window (--context, or TF_DS_WINDOW)",
        NativeError::ContextFull => "the streams' prompts and budgets fill the context's pool: lower max_tokens, or retry when a stream ends",
        NativeError::PromptTooLong => "the prompt and its max_tokens do not fit the context window",
        NativeError::NoVisionKit => "this checkpoint reads images: its kit (TF_DS_KIT) needs vision/torch_fmha_sm120.cubin and vision/gate_bias_vl.safetensors",
        _ => return None,
    })
}

/// Four decimal bytes separated by dots, as `link.parseIp`.
pub fn parse_ip(text: &str) -> Result<[u8; 4], NativeError> {
    let mut out = [0u8; 4];
    let mut parts = text.split('.');
    for slot in &mut out {
        *slot = parts
            .next()
            .ok_or(NativeError::BadAddress)?
            .parse::<u8>()
            .map_err(|_| NativeError::BadAddress)?;
    }
    if parts.next().is_some() {
        return Err(NativeError::BadAddress);
    }
    Ok(out)
}

/// Maps the config's parse error onto the native open error.
fn native_error(e: EngineConfigError) -> NativeError {
    match e {
        EngineConfigError::BadWorld => NativeError::BadWorld,
        EngineConfigError::UnsupportedWorld => NativeError::UnsupportedWorld,
        EngineConfigError::BadRank => NativeError::BadRank,
        EngineConfigError::BadPort => NativeError::BadPort,
        EngineConfigError::BadArena => NativeError::BadArena,
        EngineConfigError::BadWindow => NativeError::BadWindow,
        EngineConfigError::BadRoundRows => NativeError::BadRoundRows,
        EngineConfigError::BadRoundMs => NativeError::BadRoundMs,
        EngineConfigError::BadStreams => NativeError::BadStreams,
        EngineConfigError::BadNeighborMode => NativeError::BadNeighborMode,
        EngineConfigError::BadFixK => NativeError::BadFixK,
        EngineConfigError::BadDraftFloor => NativeError::BadDraftFloor,
        EngineConfigError::BadFill => NativeError::BadFill,
        EngineConfigError::BadPassRows => NativeError::BadPassRows,
        EngineConfigError::BadIdxSplit => NativeError::BadIdxSplit,
        EngineConfigError::NoMaster => NativeError::NoMaster,
        EngineConfigError::NoRankCache => NativeError::NoRankCache,
        EngineConfigError::NoKit => NativeError::NoKit,
    }
}

/// The served options `native.open` receives from the server (`--context`, drafter, segments, slide).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    pub context: usize,
    pub drafts: bool,
    pub segments: usize,
    pub slide: bool,
}

impl Options {
    pub fn new(context: usize, drafts: bool) -> Self {
        Self {
            context,
            drafts,
            segments: 1,
            slide: false,
        }
    }
}

/// `model.Options`: every host-visible setting the CUDA model opens with.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelOptions {
    pub model_dir: String,
    pub cache_dir: String,
    pub kit_dir: String,
    pub aot_dir: Option<String>,
    pub rank: u32,
    pub world: u32,
    pub master: [u8; 4],
    pub port: u16,
    pub engram_dir: Option<String>,
    pub token_map: Option<String>,
    pub pool: usize,
    pub context: usize,
    pub drafts: bool,
    pub rdma_devices: Option<String>,
    pub rdma_kernels: Option<String>,
    pub graphs: bool,
    pub side: bool,
    pub prefetch: bool,
    pub engram_aio: bool,
    pub arena_bytes: usize,
    pub round_rows: usize,
    pub round_ms: Option<Vec<f64>>,
    pub streams: usize,
    pub vision_bias: Option<String>,
    /// The parsed engine settings this open used (also read by the model's runtime paths).
    pub config: EngineConfig,
}

impl ModelOptions {
    pub fn new(
        model_dir: impl Into<String>,
        cache_dir: impl Into<String>,
        kit_dir: impl Into<String>,
        rank: u32,
        world: u32,
        master: [u8; 4],
        port: u16,
    ) -> Self {
        Self {
            model_dir: model_dir.into(),
            cache_dir: cache_dir.into(),
            kit_dir: kit_dir.into(),
            aot_dir: None,
            rank,
            world,
            master,
            port,
            engram_dir: None,
            token_map: None,
            pool: 1 << 18,
            context: 0,
            drafts: true,
            rdma_devices: None,
            rdma_kernels: None,
            graphs: false,
            side: false,
            prefetch: false,
            engram_aio: false,
            arena_bytes: 0,
            round_rows: ROUND_DEFAULT_ROWS,
            round_ms: None,
            streams: MAX_STREAMS_DEFAULT,
            vision_bias: None,
            config: EngineConfig::default(),
        }
    }
}

/// The lane settings `native.open` reads from TF_* variables after the model opens.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LaneSettings {
    pub fix_k: Option<usize>,
    pub served_k: ServedK,
    pub draft_floor: u32,
    pub fill_chunks: usize,
    pub fill_first: usize,
    pub fill_many: bool,
    pub fill_rounds: u32,
    pub wave_admit: bool,
    pub solo_overhead: bool,
    pub no_copies: bool,
    pub pass_rows: usize,
    pub pass_from: usize,
}

impl Default for LaneSettings {
    fn default() -> Self {
        Self::from_config(&EngineConfig::default())
    }
}

impl LaneSettings {
    pub fn from_config(c: &EngineConfig) -> Self {
        Self {
            fix_k: c.fix_k,
            served_k: c.served_k,
            draft_floor: c.draft_floor,
            fill_chunks: c.fill_chunks,
            fill_first: c.fill_first,
            fill_many: c.fill_many,
            fill_rounds: c.fill_rounds,
            wave_admit: c.wave_admit,
            solo_overhead: c.solo_overhead,
            no_copies: c.no_copies,
            pass_rows: c.pass_rows,
            pass_from: c.pass_from,
        }
    }
}

/// Parses the host-side settings `native.open` reads before it calls the CUDA model.
/// `dir`, `kernels` and `o` mirror `native.open`'s arguments.
pub fn parse_open_env(
    dir: &str,
    kernels: Option<&str>,
    o: Options,
    get: impl Fn(&str) -> Option<String>,
) -> Result<(ModelOptions, LaneSettings), NativeError> {
    let cfg = EngineConfig::from_env(&get).map_err(native_error)?;
    parse_open_config(dir, kernels, o, cfg)
}

/// `parse_open_env` with the config already parsed (the CLI overrides applied on top of the environment).
pub fn parse_open_config(
    dir: &str,
    kernels: Option<&str>,
    o: Options,
    mut cfg: EngineConfig,
) -> Result<(ModelOptions, LaneSettings), NativeError> {
    cfg.context = o.context;
    cfg.drafts = o.drafts;
    cfg.validate().map_err(native_error)?;
    let master = parse_ip(cfg.master.as_deref().ok_or(NativeError::NoMaster)?)
        .map_err(|_| NativeError::BadMaster)?;
    let rank_cache = cfg
        .rank_cache
        .as_ref()
        .ok_or(NativeError::NoRankCache)?
        .display()
        .to_string();
    let kit = cfg.kit.as_ref().ok_or(NativeError::NoKit)?.display().to_string();
    let model = ModelOptions {
        model_dir: dir.to_string(),
        cache_dir: rank_cache,
        kit_dir: kit,
        aot_dir: kernels.map(str::to_string),
        rank: cfg.rank,
        world: cfg.world,
        master,
        port: cfg.port,
        engram_dir: cfg.engram_dir.as_ref().map(|p| p.display().to_string()),
        token_map: cfg.token_map.as_ref().map(|p| p.display().to_string()),
        rdma_devices: cfg.rdma_devices.clone(),
        rdma_kernels: cfg.rdma_kernels.as_ref().map(|p| p.display().to_string()),
        graphs: cfg.graphs,
        side: cfg.side,
        prefetch: cfg.prefetch,
        engram_aio: cfg.engram_aio,
        pool: cfg.window_or_context(),
        context: cfg.context,
        drafts: cfg.drafts,
        arena_bytes: cfg.arena_gib.wrapping_shl(30),
        round_rows: cfg.round_rows,
        round_ms: cfg.round_ms.clone(),
        streams: cfg.streams,
        vision_bias: None,
        config: cfg.clone(),
    };
    Ok((model, LaneSettings::from_config(&cfg)))
}

/// Device bytes this rank's weights take: the size of its file under TF_DS_RANK_CACHE.
pub fn weight_bytes(get: impl Fn(&str) -> Option<String>) -> u64 {
    let Ok(cfg) = EngineConfig::from_env(&get) else {
        return 0;
    };
    let Some(dir) = cfg.rank_cache else {
        return 0;
    };
    let Ok(name) = rank_cache::find(&dir, cfg.rank, cfg.world) else {
        return 0;
    };
    fs::metadata(dir.join(name)).map(|m| m.len()).unwrap_or(0)
}

/// Why the native engine refused to open.
#[derive(thiserror::Error, Debug)]
pub enum OpenError {
    #[error("{0:?}")]
    Native(#[from] NativeError),
    #[error("{0}")]
    Cuda(String),
    #[error("{0}")]
    Model(#[from] EngineError),
    #[error("follow: {0}")]
    Follow(#[from] crate::lanes_follow::FollowError)}/// The rank's model and the backend over it (what `open` hands the server, freed by `deinit`).
///
/// Field order matters: `m` drops before `_driver`, so the model's `&'static Driver` never outlives its owner.
pub struct State {
    /// The vision tower's CPU half (behind the `LaneVision` hook): dropped before the model it borrows.
    _vision_cpu: Option<Box<VisionCpu>>,
    /// The vision tower on the model's stream (rank 0, engine thread only): dropped before the model.
    _vision: Option<Box<Vision<'static>>>,
    _m: Box<Model<'static>>,
    _driver: Box<Driver>,
}

/// The `LaneVision` hook's prepare: the image's bytes into its span (CPU only, safe on request threads; the
/// engine thread's `Vision::rows` runs on the tower's GPU half).
fn vision_prepare(
    ctx: *mut std::ffi::c_void,
    bytes: &[u8],
    problem: &mut &'static str,
) -> Result<tf_lanes::stream::Prepared, tf_lanes::stream::PrepareError> {
    // SAFETY: ctx is the `VisionCpu` owned by `State` beside the model; it lives as long as the backend.
    let cpu = unsafe { &*(ctx as *const VisionCpu) };
    match cpu.prepare(bytes) {
        Ok(p) => Ok(tf_lanes::stream::Prepared {
            tokens: p.tokens as u32,
            payload: p.payload,
        }),
        Err(e) => {
            // The hook's problem is `&'static str`: the refusal's words are kept for the error's lifetime.
            *problem = Box::leak(e.to_string().into_boxed_str());
            Err(tf_lanes::stream::PrepareError::BadImage)
        }
    }
}

/// What the native server drives: the lane backend, the facts its round loop reads, and how to free it.
pub struct Loaded {
    pub backend: Option<Box<dyn Backend>>,
    pub facts: Facts,
    pub rows: u32,
    pub stream_bytes: usize,
    pub free_streams: u32,
    pub learn_bytes: usize,
    pub ctx: *mut State,
    /// Kept prompt states for the host's prompt cache.
    pub snaps: Option<prompt_cache::Snapshots>,
    /// Images in requests (the tower runs on this rank): not wired in the Rust port.
    pub lane_vision: Option<LaneVision>,
    /// The other streams' rounds between two pieces of a prompt pass (`TF_FILL_ROUNDS`).
    pub fill_rounds: u32,
    /// Wave admission (`TF_DS_WAVE_ADMIT`): a batch is admitted only while the engine is idle.
    pub wave_admit: bool,
    /// The engine settings this open parsed (strict input limits, the prepared layout, ...).
    pub config: tf_config::EngineConfig,
}

impl Loaded {
    /// Drops the backend (rank 1 hears `done`), then frees the model.
    pub fn deinit(mut self) {
        drop(self.backend.take());
        if !self.ctx.is_null() {
            // SAFETY: ctx came from Box::into_raw in `open` and is freed once here.
            drop(unsafe { Box::from_raw(self.ctx) });
            self.ctx = std::ptr::null_mut();
        }
    }
}

fn to_model_options(o: ModelOptions) -> model::Options {
    model::Options {
        model_dir: PathBuf::from(o.model_dir),
        cache_dir: PathBuf::from(o.cache_dir),
        kit_dir: PathBuf::from(o.kit_dir),
        aot_dir: o.aot_dir.map(PathBuf::from),
        rank: o.rank,
        world: o.world,
        master: o.master,
        port: o.port,
        engram_dir: o.engram_dir.map(PathBuf::from),
        token_map: o.token_map.map(PathBuf::from),
        pool: o.pool,
        context: o.context,
        drafts: o.drafts,
        graphs: o.graphs,
        side: o.side,
        prefetch: o.prefetch,
        engram_aio: o.engram_aio,
        arena_bytes: o.arena_bytes,
        round_rows: o.round_rows,
        streams: o.streams,
        round_ms: o.round_ms,
        vision_bias: o.vision_bias.map(PathBuf::from),
        rdma_devices: o.rdma_devices,
        rdma_kernels: o.rdma_kernels,
        device: 0,
        config: o.config,
    }
}

/// Loads rank 0 and links rank 1 (which must start against `TF_TP_MASTER:TF_TP_PORT`); the pool holds
/// `TF_DS_WINDOW` positions (else `o.context`), a stream at most `o.context`.
pub fn open(dir: &str, kernels: Option<&str>, o: Options) -> Result<Loaded, OpenError> {
    open_with(dir, kernels, o, tf_config::engine_config::process_env())
}

/// `open` with the environment supplied (tests).
pub fn open_with(
    dir: &str,
    kernels: Option<&str>,
    o: Options,
    get: impl Fn(&str) -> Option<String>,
) -> Result<Loaded, OpenError> {
    let cfg = EngineConfig::from_env(&get).map_err(native_error)?;
    open_config(dir, kernels, o, cfg)
}

/// `open_with` with the config already parsed.
pub fn open_config(
    dir: &str,
    kernels: Option<&str>,
    o: Options,
    cfg: EngineConfig,
) -> Result<Loaded, OpenError> {
    let (model_opts, lane) = parse_open_config(dir, kernels, o, cfg)?;
    if model_opts.rank != 0 {
        return Err(OpenError::Native(NativeError::BadRank));
    }
    let config = model_opts.config.clone();
    let model_dir = model_opts.model_dir.clone();
    let kit_dir = model_opts.kit_dir.clone();
    let driver_box = Box::new(Driver::open().map_err(|e| OpenError::Cuda(format!("{e:?}")))?);
    // SAFETY: `driver_box` is moved into `State` beside `m` and is dropped after `m` (field order), so the
    // model's `&'static Driver` never dangles while the model lives.
    let driver: &'static Driver = unsafe { &*(&*driver_box as *const Driver) };
    let model = Model::open(driver, to_model_options(model_opts))?;
    let m_ptr: *mut Model<'static> = Box::into_raw(Box::new(model));
    let mut lanes = Box::new(Lanes::init(m_ptr));
    lanes.fix_k = lane.fix_k;
    lanes.draft_floor = lane.draft_floor;
    lanes.served_k = match lane.served_k {
        ServedK::Off => crate::lanes::ServedK::Off,
        ServedK::All => crate::lanes::ServedK::All,
        ServedK::Solo => crate::lanes::ServedK::Solo,
    };
    lanes.fill_chunks = lane.fill_chunks;
    lanes.fill_first = lane.fill_first;
    lanes.fill_many = lane.fill_many;
    lanes.solo_overhead = lane.solo_overhead;
    lanes.no_copies = lane.no_copies;
    lanes.pass_rows = lane.pass_rows;
    lanes.pass_from = lane.pass_from;
    let fill_rounds = if lanes.fill_chunks > 0 {
        lane.fill_rounds
    } else {
        0
    };
    let rows = unsafe { (&*m_ptr).round_rows as u32 };
    let snaps = Some(Lanes::snapshots(&mut *lanes as *mut Lanes));
    let facts = lanes.facts();
    if let Some(m) = unsafe { m_ptr.as_mut() } {
        if let Err(e) = m.watch_peers() {
            eprintln!("dsv41: rank 0 cannot watch its followers: {e}");
        }
    }
    // A vision checkpoint's tower on rank 0 (the ViT encode runs on the engine thread; prepare on request threads).
    // SAFETY: m_ptr came from Box::into_raw just above and is owned by State from here on; the borrows outlive the
    // tower, which sits in State beside the model and is dropped first.
    let (vision, vision_cpu, lane_vision) = {
        let m = unsafe { &*m_ptr };
        match (m.vision_bias, m.image_token) {
            (true, Some(token)) => {
                let stream: &'static crate::cuda_runtime::Stream<'static> =
                    unsafe { &*(std::ptr::addr_of!((*m_ptr).stream)) };
                let exact: &'static crate::exact::Exact<'static> =
                    unsafe { &*(std::ptr::addr_of!((*m_ptr).ex)) };
                let blas: &'static Blas = unsafe { &*(std::ptr::addr_of!((*m_ptr).blas)) };
                let deps = VisionDeps {
                    driver: m.d,
                    stream,
                    exact,
                    blas,
                    blas_workspace: m.ch.blas_ws,
                    model_dir: std::path::Path::new(Box::leak(model_dir.into_boxed_str())),
                    kit_dir: std::path::Path::new(Box::leak(kit_dir.into_boxed_str())),
                    has_vision_bias: true,
                    image_token: token,
                };
                match Vision::open(deps) {
                    Ok(v) => {
                        let cpu = Box::new(v.cpu());
                        let ctx = &*cpu as *const VisionCpu as *mut std::ffi::c_void;
                        let tower = Box::new(v);
                        let tower_ptr = &*tower as *const Vision<'static> as *mut Vision<'static>;
                        lanes.vision = Some(tower_ptr);
                        (
                            Some(tower),
                            Some(cpu),
                            Some(LaneVision {
                                ctx,
                                placeholder: crate::vision::PLACEHOLDER,
                                token,
                                prepare: vision_prepare,
                            }),
                        )
                    }
                    Err(e) => {
                        eprintln!("dsv41: vision tower not opened: {e}");
                        (None, None, None)
                    }
                }
            }
            _ => (None, None, None),
        }
    };
    let state = State {
        _vision_cpu: vision_cpu,
        _vision: vision,
        // SAFETY: m_ptr came from Box::into_raw just above and is owned here from now on.
        _m: unsafe { Box::from_raw(m_ptr) },
        _driver: driver_box,
    };
    Ok(Loaded {
        backend: Some(lanes),
        facts,
        rows,
        stream_bytes: 0,
        free_streams: 0,
        learn_bytes: 0,
        ctx: Box::into_raw(Box::new(state)),
        snaps,
        lane_vision,
        fill_rounds,
        wave_admit: lane.wave_admit,
        config,
    })
}

/// Rank 1: run the primitives rank 0 sends until it says done.
pub fn follow(m: *mut Model<'static>) -> Result<(), crate::lanes_follow::FollowError> {
    crate::lanes_follow::follow(m)
}

/// Opens rank `TF_TP_RANK` (1 on the two-node split) and follows rank 0 until it sends done.
pub fn follow_with(
    dir: &str,
    kernels: Option<&str>,
    o: Options,
    get: impl Fn(&str) -> Option<String>,
) -> Result<(), OpenError> {
    let cfg = EngineConfig::from_env(&get).map_err(native_error)?;
    follow_config(dir, kernels, o, cfg)
}

/// `follow_with` with the config already parsed.
pub fn follow_config(
    dir: &str,
    kernels: Option<&str>,
    o: Options,
    cfg: EngineConfig,
) -> Result<(), OpenError> {
    let (model_opts, _lane) = parse_open_config(dir, kernels, o, cfg)?;
    if model_opts.rank == 0 {
        return Err(OpenError::Native(NativeError::BadRank));
    }
    let driver_box = Box::new(Driver::open().map_err(|e| OpenError::Cuda(format!("{e:?}")))?);
    // SAFETY: `driver_box` lives until after the model is dropped (it is dropped at the end of this function),
    // so the model's `&'static Driver` never dangles.
    let driver: &'static Driver = unsafe { &*(&*driver_box as *const Driver) };
    let model = Model::open(driver, to_model_options(model_opts))?;
    let m_ptr: *mut Model<'static> = Box::into_raw(Box::new(model));
    let result = crate::lanes_follow::follow(m_ptr);
    // SAFETY: m_ptr came from Box::into_raw above; the follower is done with it after `follow` returns.
    unsafe { drop(Box::from_raw(m_ptr)) };
    drop(driver_box);
    result.map_err(OpenError::from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn env(pairs: &[(&str, &str)]) -> impl Fn(&str) -> Option<String> {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        move |name: &str| map.get(name).cloned()
    }

    #[test]
    fn constants_and_flags_match_the_reference() {
        assert_eq!(MODEL_TYPE, "deepseek_v41");
        assert_eq!(FORMATS, &["exl3-mul1"]);
        assert_eq!(DEFAULT_CONTEXT, 262144);
        assert_eq!(MAX_SEGMENTS, 1);
        assert_eq!(PROMPT_ROWS, 4096);
        assert_eq!(CHUNK_ROWS, 4096);
        assert_eq!(WAVE_ROWS, 2048);
        assert_eq!(RESUME_ROWS, 2048);
        assert_eq!(MAX_STREAMS, 32);
        assert_eq!(MAX_STREAMS_DEFAULT, 4);
        assert_eq!(RING_BYTES, 4456448);
    }

    #[test]
    fn ip_parser_matches_the_reference() {
        assert_eq!(parse_ip("192.0.2.7"), Ok([192, 0, 2, 7]));
        assert_eq!(parse_ip("10.200.30"), Err(NativeError::BadAddress));
        assert_eq!(parse_ip("10.0.0.1.2"), Err(NativeError::BadAddress));
        assert_eq!(parse_ip("256.0.0.1"), Err(NativeError::BadAddress));
    }

    #[test]
    fn refusals_name_what_to_set() {
        assert!(explain(NativeError::NoMaster)
            .unwrap()
            .contains("TF_TP_MASTER"));
        assert!(explain(NativeError::NoFreeSlot)
            .unwrap()
            .contains("TF_DS_STREAMS"));
        assert!(explain(NativeError::SettingsDiffer)
            .unwrap()
            .contains("--streams"));
        assert_eq!(explain(NativeError::BadAddress), None);
        assert_eq!(explain(NativeError::BadWorld), None);
        for err in [
            NativeError::UnsupportedWorld,
            NativeError::NoRdmaKernels,
            NativeError::NoRankCache,
            NativeError::NoKit,
            NativeError::BadRoundRows,
            NativeError::BadStreams,
            NativeError::BadPassRows,
            NativeError::BadFill,
            NativeError::BadWindow,
            NativeError::ContextFull,
            NativeError::PromptTooLong,
            NativeError::NoVisionKit,
        ] {
            assert!(explain(err).is_some(), "{err:?}");
        }
    }

    #[test]
    fn open_env_defaults_and_overrides_match_the_reference() {
        let minimal = env(&[
            ("TF_TP_MASTER", "192.0.2.7"),
            ("TF_DS_RANK_CACHE", "/cache"),
            ("TF_DS_KIT", "/kit"),
        ]);
        let (model, lane) = parse_open_env("/model", None, Options::new(8192, true), &minimal).unwrap();
        assert_eq!(model.model_dir, "/model");
        assert_eq!(model.cache_dir, "/cache");
        assert_eq!(model.kit_dir, "/kit");
        assert_eq!(model.aot_dir, None);
        assert_eq!(model.world, 2);
        assert_eq!(model.rank, 0);
        assert_eq!(model.master, [192, 0, 2, 7]);
        assert_eq!(model.port, 29620);
        assert_eq!(model.pool, 8192);
        assert_eq!(model.context, 8192);
        assert_eq!(model.drafts, true);
        assert_eq!(model.streams, 4);
        assert_eq!(model.round_rows, 16);
        assert_eq!(model.arena_bytes, 0);
        assert_eq!(model.round_ms, None);
        assert_eq!(lane, LaneSettings::default());

        let overrides = env(&[
            ("TF_TP_MASTER", "10.1.2.3"),
            ("TF_TP_PORT", "1234"),
            ("TF_TP_WORLD", "2"),
            ("TF_TP_RANK", "1"),
            ("TF_DS_RANK_CACHE", "/cache"),
            ("TF_DS_KIT", "/kit"),
            ("TF_DS_ARENA_GIB", "2"),
            ("TF_DS_WINDOW", "16384"),
            ("TF_DS_ENGRAM", "/engram"),
            ("TF_DS_TOKEN_MAP", "/map"),
            ("TF_RDMA_DEVICES", ""),
            ("TF_DS_RDMA_KERNELS", "/rdma"),
            ("TF_DS_GRAPHS", "1"),
            ("TF_DS_HC_SIDE", "0"),
            ("TF_DS_L2_PREFETCH", "yes"),
            ("TF_DS_ENGRAM_AIO", "1"),
            ("TF_DS_ROUND_ROWS", "48"),
            ("TF_DS_ROUND_MS", "1.5, 2"),
            ("TF_DS_STREAMS", "16"),
            ("TF_DS_FIX_K", "3"),
            ("TF_DS_SERVED_K", "solo"),
            ("TF_FILL_CHUNKS", "2"),
            ("TF_FILL_FIRST", "5"),
            ("TF_FILL_MANY", "1"),
            ("TF_FILL_ROUNDS", "7"),
            ("TF_DS_SOLO_OVERHEAD", "1"),
            ("TF_DS_NO_COPIES", "1"),
            ("TF_DS_PASS_ROWS", "2048"),
            ("TF_DS_PASS_FROM", "16384"),
        ]);
        let (model, lane) = parse_open_env(
            "/model",
            Some("/kernels"),
            Options {
                context: 4096,
                drafts: false,
                segments: 2,
                slide: true,
            },
            &overrides,
        )
        .unwrap();
        assert_eq!(model.world, 2);
        assert_eq!(model.rank, 1);
        assert_eq!(model.port, 1234);
        assert_eq!(model.aot_dir.as_deref(), Some("/kernels"));
        assert_eq!(model.engram_dir.as_deref(), Some("/engram"));
        assert_eq!(model.token_map.as_deref(), Some("/map"));
        assert_eq!(model.rdma_devices, None);
        assert_eq!(model.rdma_kernels.as_deref(), Some("/rdma"));
        assert!(model.graphs);
        assert!(!model.side);
        assert!(model.prefetch);
        assert!(model.engram_aio);
        assert_eq!(model.arena_bytes, 2 << 30);
        assert_eq!(model.pool, 16384);
        assert_eq!(model.context, 4096);
        assert!(!model.drafts);
        assert_eq!(model.round_rows, 48);
        assert_eq!(model.round_ms, Some(vec![1.5, 2.0]));
        assert_eq!(model.streams, 16);
        assert_eq!(lane.fix_k, Some(3));
        assert_eq!(lane.served_k, ServedK::Solo);
        assert_eq!(lane.fill_chunks, 2);
        assert_eq!(lane.fill_first, 5);
        assert!(lane.fill_many);
        assert_eq!(lane.fill_rounds, 7);
        assert!(lane.solo_overhead);
        assert!(lane.no_copies);
        assert_eq!(lane.pass_rows, 2048);
        assert_eq!(lane.pass_from, 16384);
    }

    #[test]
    fn open_env_refuses_bad_values() {
        let base = |extra: &[(&str, &str)]| {
            let mut pairs = vec![
                ("TF_TP_MASTER", "192.0.2.7"),
                ("TF_DS_RANK_CACHE", "/cache"),
                ("TF_DS_KIT", "/kit"),
            ];
            pairs.extend_from_slice(extra);
            let map: HashMap<String, String> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            move |name: &str| map.get(name).cloned()
        };
        let opts = Options::new(8192, true);
        assert_eq!(
            parse_open_env("/m", None, opts, base(&[("TF_TP_WORLD", "3")])).unwrap_err(),
            NativeError::UnsupportedWorld
        );
        assert_eq!(
            parse_open_env("/m", None, opts, base(&[("TF_DS_WINDOW", "4096")])).unwrap_err(),
            NativeError::BadWindow
        );
        assert_eq!(
            parse_open_env("/m", None, opts, base(&[("TF_DS_STREAMS", "33")])).unwrap_err(),
            NativeError::BadStreams
        );
        assert_eq!(
            parse_open_env("/m", None, opts, base(&[("TF_DS_PASS_ROWS", "3000")])).unwrap_err(),
            NativeError::BadPassRows
        );
        assert_eq!(
            parse_open_env("/m", None, opts, base(&[("TF_DS_ROUND_MS", "x")])).unwrap_err(),
            NativeError::BadRoundMs
        );
        assert_eq!(
            parse_open_env("/m", None, opts, base(&[("TF_TP_PORT", "70000")])).unwrap_err(),
            NativeError::BadPort
        );
        assert_eq!(
            parse_open_env("/m", None, opts, base(&[("TF_FILL_CHUNKS", "x")])).unwrap_err(),
            NativeError::BadFill
        );
        assert_eq!(
            parse_open_env("/m", None, opts, base(&[("TF_DS_ROUND_ROWS", "5")])).unwrap_err(),
            NativeError::BadRoundRows
        );
        assert_eq!(
            parse_open_env("/m", None, opts, base(&[("TF_DS_ROUND_ROWS", "100")])).unwrap_err(),
            NativeError::BadRoundRows
        );
        assert_eq!(
            parse_open_env(
                "/m",
                None,
                opts,
                base(&[("TF_DS_ROUND_ROWS", "100"), ("TF_DS_STREAMS", "0")])
            )
            .unwrap_err(),
            NativeError::BadStreams
        );
        let no_master = env(&[("TF_DS_RANK_CACHE", "/c"), ("TF_DS_KIT", "/k")]);
        assert_eq!(
            parse_open_env("/m", None, opts, no_master).unwrap_err(),
            NativeError::NoMaster
        );
        let bad_master = env(&[
            ("TF_TP_MASTER", "10.1.2"),
            ("TF_DS_RANK_CACHE", "/c"),
            ("TF_DS_KIT", "/k"),
        ]);
        assert_eq!(
            parse_open_env("/m", None, opts, bad_master).unwrap_err(),
            NativeError::BadMaster
        );
    }

    #[test]
    fn rank_comes_from_tf_tp_rank_and_must_be_below_world() {
        let base = |rank: Option<&str>, world: Option<&str>| {
            let mut pairs = vec![
                ("TF_TP_MASTER", "192.0.2.7"),
                ("TF_DS_RANK_CACHE", "/cache"),
                ("TF_DS_KIT", "/kit"),
            ];
            if let Some(r) = rank {
                pairs.push(("TF_TP_RANK", r));
            }
            if let Some(w) = world {
                pairs.push(("TF_TP_WORLD", w));
            }
            let map: HashMap<String, String> = pairs
                .iter()
                .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
                .collect();
            move |name: &str| map.get(name).cloned()
        };
        let opts = Options::new(8192, true);
        let rank1 = parse_open_env("/m", None, opts, base(Some("1"), None)).unwrap();
        assert_eq!((rank1.0.rank, rank1.0.world), (1, 2));
        assert_eq!(
            parse_open_env("/m", None, opts, base(Some("2"), None)).unwrap_err(),
            NativeError::BadRank
        );
        assert_eq!(
            parse_open_env("/m", None, opts, base(Some("4"), Some("4"))).unwrap_err(),
            NativeError::UnsupportedWorld
        );
        assert_eq!(
            parse_open_env("/m", None, opts, base(Some("x"), None)).unwrap_err(),
            NativeError::BadRank
        );
        assert_eq!(
            parse_open_env("/m", None, opts, base(Some("1"), Some("4"))).unwrap_err(),
            NativeError::UnsupportedWorld
        );
        assert!(explain(NativeError::BadRank).unwrap().contains("TF_TP_RANK"));
    }

    #[test]
    fn serve_refuses_rank_1_and_follow_refuses_rank_0() {
        let opts = Options::new(8192, true);
        let serve_rank1 = env(&[
            ("TF_TP_MASTER", "192.0.2.7"),
            ("TF_DS_RANK_CACHE", "/cache"),
            ("TF_DS_KIT", "/kit"),
            ("TF_TP_RANK", "1"),
        ]);
        assert!(matches!(
            open_with("/m", None, opts, &serve_rank1),
            Err(OpenError::Native(NativeError::BadRank))
        ));
        let follow_rank0 = env(&[
            ("TF_TP_MASTER", "192.0.2.7"),
            ("TF_DS_RANK_CACHE", "/cache"),
            ("TF_DS_KIT", "/kit"),
        ]);
        assert!(matches!(
            follow_with("/m", None, opts, &follow_rank0),
            Err(OpenError::Native(NativeError::BadRank))
        ));
    }

    #[test]
    fn weight_bytes_reads_the_rank_file_size() {
        let nanos = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos();
        let dir = std::env::temp_dir().join(format!("tf-native-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join("rank0of2-abcdef0123456789abcdef.bin");
        fs::write(&file, vec![0u8; 1234]).unwrap();
        let rank1 = dir.join("rank1of2-1111111111111111111111.bin");
        fs::write(&rank1, vec![0u8; 567]).unwrap();
        let dir_text = dir.to_str().unwrap().to_string();
        assert_eq!(
            weight_bytes(env(&[
                ("TF_DS_RANK_CACHE", &dir_text),
                ("TF_TP_WORLD", "2")
            ])),
            1234
        );
        assert_eq!(
            weight_bytes(env(&[
                ("TF_DS_RANK_CACHE", &dir_text),
                ("TF_TP_WORLD", "2"),
                ("TF_TP_RANK", "1")
            ])),
            567
        );
        assert_eq!(
            weight_bytes(env(&[
                ("TF_DS_RANK_CACHE", &dir_text),
                ("TF_TP_WORLD", "2"),
                ("TF_TP_RANK", "2")
            ])),
            0
        );
        assert_eq!(weight_bytes(env(&[("TF_TP_WORLD", "2")])), 0);
        assert_eq!(
            weight_bytes(env(&[
                ("TF_DS_RANK_CACHE", &dir_text),
                ("TF_TP_WORLD", "4")
            ])),
            0
        );
        assert_eq!(
            weight_bytes(env(&[
                ("TF_DS_RANK_CACHE", &dir_text),
                ("TF_TP_WORLD", "abc")
            ])),
            0
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
