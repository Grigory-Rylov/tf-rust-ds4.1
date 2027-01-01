//! The loaded model: weights, links, NCCL, kernels, buffers, prompt and round state.
//! Mirrors `families/dsv41/model.zig` (TP2, `world = 2`).
//!
//! TP2 only: the four-node 2D split (`world = 4`, `prompt2d.zig`), the RDMA ring (`rdma.zig`),
//! `TF_DS_WAVES` and `watchPeers` (no `link::Watch` in the port) are not in this build and are
//! refused with `EngineError::UnsupportedTopology`, `UnsupportedRdma` and `UnsupportedWaves`.

use std::ffi::c_void;
use std::fs::File;
use std::io::Read;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;

use tf_config::Config;

use crate::aot;
use crate::comm::{self, Comm};
use crate::cublas::Blas;
use crate::cuda_abi::DeviceAttribute;
use crate::cuda_driver::Driver;
use crate::cuda_memory::DeviceBuffer;
use crate::cuda_nccl::{Library, UniqueId};
use crate::cuda_runtime::{Context, Stream};
use crate::draft::{self, Drafter};
use crate::engram::{self, Hasher};
use crate::environment;
use crate::engram_aio::Aio;
use crate::engram_io::{Pool, Tables};
use crate::engine::EngineError;
use crate::exact::Exact;
use crate::exl3_experts;
use crate::exl3_linear;
use crate::exl3_prefill;
use crate::knob_types::PfDense;
use crate::l2pf;
use crate::link::Link;
use crate::model_host::AlignedImage;
use crate::model_plan::{self, ModelPlanError};
use crate::ops::{self, Ops};
use crate::pfdense;
use crate::prompt::{self, Arena, Caches, Chunk, EngramHost, Engine, Rope, Shared, Span};
use crate::router_gemv;
use crate::dsv41_sampling;
use crate::x3gm;
use crate::x3ld;
use crate::rank_cache;
use crate::rank_wants::Split;
use crate::round::{self, Phase, PhaseTimer, Round};
use crate::serve_knobs;
use crate::tri::Tri;
use crate::tri_markov;
use crate::weights::{self, CudaDevice};

/// `prompt2d.zig`'s settings exchange and its differ wording live in `two_d.rs`; re-exported here.
pub use crate::two_d::Settings;

/// The served prompt chunk (TF_DS_PREFILL_CHUNK): a prompt runs in chunks that start at its multiples.
pub const CHUNK_ROWS: usize = model_plan::CHUNK_ROWS;
/// TF_DS_WAVES=1: a prompt pass of more than wave_rows rows runs as two waves (not ported).
pub const WAVE_ROWS: usize = model_plan::WAVE_ROWS;
/// Rows between resume points: the served build's 2048-row grid.
pub const RESUME_ROWS: usize = model_plan::RESUME_ROWS;
/// The pool's streams (--parallel 4).
pub const MAX_STREAMS: usize = draft::MAX_STREAMS;
/// The pool's streams when unset (--parallel 4).
pub const MAX_STREAMS_DEFAULT: usize = draft::DEFAULT_STREAMS;
/// The RDMA ring's slot (the served 4.25 MiB: a 16-row round's logits half fits).
pub const RING_BYTES: usize = model_plan::RING_BYTES;

/// The model's options: every host-visible setting `Model::open` reads.
#[derive(Clone, Debug, PartialEq)]
pub struct Options {
    pub model_dir: PathBuf, // config.json
    pub cache_dir: PathBuf, // the lane's per-rank weight file (TF_DS_RANK_CACHE)
    pub kit_dir: PathBuf,   // a gate dir's layout: aot/, cubins/, rope-*.f32, engram.json
    pub aot_dir: Option<PathBuf>, // the recorded Triton set (null: kit_dir/aot)
    pub rank: u32,
    pub world: u32,
    pub master: [u8; 4],
    pub port: u16,
    pub engram_dir: Option<PathBuf>, // the Engram tables (none: a checkpoint without Engram layers)
    pub token_map: Option<PathBuf>,  // the compressed token map (the lane's JSON cache)
    pub pool: usize,                 // positions of the streams' shared plane
    pub context: usize,              // a stream's extent at most (0: the pool)
    pub drafts: bool,                // load the DSpark drafter
    pub graphs: bool,                // the rounds' stretches as CUDA graphs
    pub side: bool,                  // the mixes' side work on a stream of its own
    pub prefetch: bool,              // the paced L2 prefetch
    pub engram_aio: bool,            // a round's Engram reads by Linux AIO on O_DIRECT
    pub arena_bytes: usize,          // the device arena's first block
    pub round_rows: usize,           // a round's rows at most
    pub streams: usize,              // the pool's streams
    pub round_ms: Option<Vec<f64>>,  // the lane core's round costs by rows
    pub vision_bias: Option<PathBuf>, // gate_bias_vl.safetensors (null: the kit's vision/)
    pub rdma_devices: Option<String>, // the decode gathers over RDMA (not ported)
    pub rdma_kernels: Option<String>, // world 4: the rings' kernels' image (not ported)
    pub device: i32,                 // the CUDA ordinal
    pub config: tf_config::EngineConfig, // the parsed engine settings (TF_* overrides of the defaults)
}

impl Default for Options {
    fn default() -> Self {
        Self {
            model_dir: PathBuf::new(),
            cache_dir: PathBuf::new(),
            kit_dir: PathBuf::new(),
            aot_dir: None,
            rank: 0,
            world: 2,
            master: [127, 0, 0, 1],
            port: 29500,
            engram_dir: None,
            token_map: None,
            pool: 1 << 18,
            context: 0,
            drafts: true,
            graphs: false,
            side: false,
            prefetch: false,
            engram_aio: false,
            arena_bytes: 0,
            round_rows: round::DEFAULT_ROWS,
            streams: draft::DEFAULT_STREAMS,
            round_ms: None,
            vision_bias: None,
            rdma_devices: None,
            rdma_kernels: None,
            device: 0,
            config: tf_config::EngineConfig::default(),
        }
    }
}

/// The rank link fan-out: rank 0 listens and takes its follower's connection, a follower connects.
/// TP2 only: one follower.
pub struct Fan {
    links: Vec<Option<Link>>,
}

/// Seconds a follower retries connecting while rank 0 loads.
const CONNECT_SECONDS: u32 = 3600;

/// The Settings frame on the link: the 128-byte NCCL unique id, then the 48-byte `Settings`.
pub const FAN_FRAME_BYTES: usize = 128 + 48;

fn settings_to_bytes(s: &Settings) -> [u8; 48] {
    let mut out = [0u8; 48];
    let mut at = 0usize;
    for v in [
        s.magic,
        s.world,
        s.streams,
        s.round_rows,
        s.rails,
        s.drafts,
        s.replay_floor,
        s.idx_split,
        s.neighbor_rdma,
        s.reserved,
    ] {
        out[at..at + 4].copy_from_slice(&v.to_le_bytes());
        at += 4;
    }
    out[at..at + 8].copy_from_slice(&s.pool.to_le_bytes());
    out
}

fn settings_from_bytes(bytes: &[u8]) -> Option<Settings> {
    if bytes.len() < 48 {
        return None;
    }
    let u32_at = |i: usize| -> u32 {
        u32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap())
    };
    let mut s = Settings::default();
    s.magic = u32_at(0);
    s.world = u32_at(1);
    s.streams = u32_at(2);
    s.round_rows = u32_at(3);
    s.rails = u32_at(4);
    s.drafts = u32_at(5);
    s.replay_floor = u32_at(6);
    s.idx_split = u32_at(7);
    s.neighbor_rdma = u32_at(8);
    s.reserved = u32_at(9);
    s.pool = u64::from_le_bytes(bytes[40..48].try_into().unwrap());
    Some(s)
}

/// Rank 0's frame: the unique id and its settings.
pub fn encode_fan_frame(id: &UniqueId, s: &Settings) -> [u8; FAN_FRAME_BYTES] {
    let mut out = [0u8; FAN_FRAME_BYTES];
    out[..128].copy_from_slice(&id.internal);
    out[128..].copy_from_slice(&settings_to_bytes(s));
    out
}

/// A follower's parse of rank 0's frame.
pub fn decode_fan_frame(frame: &[u8]) -> Option<(UniqueId, Settings)> {
    if frame.len() != FAN_FRAME_BYTES {
        return None;
    }
    let mut id = UniqueId { internal: [0; 128] };
    id.internal.copy_from_slice(&frame[..128]);
    let settings = settings_from_bytes(&frame[128..FAN_FRAME_BYTES])?;
    Some((id, settings))
}

impl Fan {
    /// Rank 0 listens on `master`:`port`; rank 1 connects, retrying while rank 0 loads.
    pub fn open(master: [u8; 4], port: u16, rank: u32, world: u32) -> Result<Fan, EngineError> {
        if world != 2 || rank > 1 {
            return Err(EngineError::UnsupportedTopology);
        }
        let link = if rank == 0 {
            Link::listen(master, port)?
        } else {
            Link::connect(master, port, CONNECT_SECONDS)?
        };
        Ok(Fan {
            links: vec![Some(link)],
        })
    }

    pub fn close(&mut self) {
        self.links.clear();
    }

    /// Exchanges rank 0's NCCL id and Settings over the links, checks the follower's Settings via `differ`,
    /// and opens NCCL with the exchanged id.
    pub fn comm_checked(
        &self,
        rank: u32,
        world: u32,
        settings: Settings,
    ) -> Result<Comm, EngineError> {
        if world != 2 {
            return Err(EngineError::UnsupportedTopology);
        }
        let lib = Library::open()?;
        if rank == 0 {
            let mut id = UniqueId { internal: [0; 128] };
            lib.check(
                unsafe { (lib.api.nccl_get_unique_id)(&mut id) },
                "ncclGetUniqueId",
            )?;
            let frame = encode_fan_frame(&id, &settings);
            for link in self.links.iter().flatten() {
                link.send(&frame)?;
                let mut buf = [0u8; 1024];
                let answer = link.recv(&mut buf)?;
                if !answer.is_empty() {
                    return Err(EngineError::SettingsDiffer(
                        String::from_utf8_lossy(answer).into_owned(),
                    ));
                }
            }
            Ok(Comm::init_with_id(lib, id, rank, world)?)
        } else {
            let link = self
                .links
                .first()
                .and_then(|l| l.as_ref())
                .ok_or(EngineError::UnsupportedRdma)?;
            let mut buf = [0u8; 1024];
            let frame = link.recv(&mut buf)?;
            let (id, lead) = decode_fan_frame(frame)
                .ok_or_else(|| EngineError::SettingsDiffer("bad settings frame".to_string()))?;
            if lead.magic != Settings::TAG {
                return Err(EngineError::SettingsDiffer(format!(
                    "rank {rank}: settings magic {:#x} is not {:#x}",
                    lead.magic,
                    Settings::TAG
                )));
            }
            let diff = settings.differ(&lead, rank);
            link.send(diff.as_bytes())?;
            if !diff.is_empty() {
                return Err(EngineError::SettingsDiffer(diff));
            }
            Ok(Comm::init_with_id(lib, id, rank, world)?)
        }
    }

    /// Rank 1's link on rank 0 (or rank 0's on a follower): the first link of the fan.
    pub fn peer(&self) -> Option<&Link> {
        self.links.first().and_then(|l| l.as_ref())
    }

    /// Rank 0's links to its followers: rank 1's, or ranks 1-3's on the four-node split.
    pub fn followers(&self) -> &[Option<Link>] {
        &self.links
    }
}

fn plan_err(e: ModelPlanError) -> EngineError {
    match e {
        ModelPlanError::BadRound => EngineError::BadRound,
        ModelPlanError::BadSlot => EngineError::BadSlot,
        ModelPlanError::BadChunk => EngineError::BadChunk,
        ModelPlanError::BadView => EngineError::BadView,
    }
}

fn bad_data(msg: impl Into<String>) -> EngineError {
    EngineError::Io(std::io::Error::new(
        std::io::ErrorKind::InvalidData,
        msg.into(),
    ))
}

fn json_i64(v: &tf_json::Value) -> Option<i64> {
    match v {
        tf_json::Value::Int(t) | tf_json::Value::NumberString(t) => {
            std::str::from_utf8(t).ok()?.parse().ok()
        }
        _ => None,
    }
}

/// The DSpark block width served when `TF_DSV41_DSPARK_WIDTH` is unset: 3 beat the checkpoint's 5 on both
/// C=1 (37.8 vs 35.4 system tok/s, 58.9 vs 53.5 decode, MTP 71 vs 65%) and C=4 (75.2 vs 74.3 decode, MTP 80 vs
/// 79%); 2 and 4 lost. Capped at the checkpoint's `dspark_block_size`.
const DEFAULT_DSPARK_WIDTH: u32 = 3;

/// Applies `TF_DSV41_DSPARK_WIDTH`: 0 or unset serves `DEFAULT_DSPARK_WIDTH` (capped at the checkpoint's
/// `dspark_block_size`), 1..=dspark_block overrides the DSpark block width (the draft tokens a pass proposes).
fn apply_dspark_width(cfg: &mut Config, raw: Option<&str>) -> Result<(), EngineError> {
    let explicit = match raw {
        None => None,
        Some(raw) => match environment::parse("TF_DSV41_DSPARK_WIDTH", Some(raw))
            .map_err(|_| EngineError::BadDsparkWidth)?
        {
            Some(w) if w > 0 => Some(u32::try_from(w).map_err(|_| EngineError::BadDsparkWidth)?),
            _ => None,
        },
    };
    let width = match explicit {
        Some(w) => {
            if w > cfg.dspark_block {
                return Err(EngineError::BadDsparkWidth);
            }
            w
        }
        None => DEFAULT_DSPARK_WIDTH.min(cfg.dspark_block),
    };
    if width != cfg.dspark_block {
        cfg.dspark_block = width;
        eprintln!("dspark: block width {width} (TF_DSV41_DSPARK_WIDTH={raw:?})");
    }
    Ok(())
}

/// `config.json`'s top-level `image_token_id` and `vision_config` presence (not exposed by `tf_config::Config`).
fn vision_info(model_dir: &Path) -> (Option<u32>, bool) {
    let Ok(bytes) = std::fs::read(model_dir.join("config.json")) else {
        return (None, false);
    };
    let Ok(parsed) = tf_json::parse(&bytes) else {
        return (None, false);
    };
    let Some(top) = parsed.as_object() else {
        return (None, false);
    };
    let image_token = top
        .get(b"image_token_id")
        .and_then(json_i64)
        .and_then(|v| u32::try_from(v).ok());
    let vision = top.get(b"vision_config").is_some();
    (image_token, vision)
}

/// A prompt chunk's Engram read-ahead thread (the current chunk's next layer, or the next chunk's rows): joined on
/// drop, so an early return never leaves a thread touching the host while `eh` is used or dropped.
#[derive(Default)]
struct AheadThread(Option<std::thread::JoinHandle<()>>);

impl AheadThread {
    fn join(&mut self) {
        if let Some(t) = self.0.take() {
            let _ = t.join();
        }
    }
}

impl Drop for AheadThread {
    fn drop(&mut self) {
        self.join();
    }
}

fn read_kit(kit_dir: &Path, name: &str) -> Result<Vec<u8>, EngineError> {
    let path = kit_dir.join("cubins").join(name);
    let bytes = std::fs::read(&path)?;
    if bytes.len() > (1 << 28) {
        return Err(bad_data(format!("kit file {name} is too large")));
    }
    Ok(bytes)
}

const ROPE_FILES: [&str; 4] = [
    "rope-plain-cos.f32",
    "rope-plain-sin.f32",
    "rope-compressed-cos.f32",
    "rope-compressed-sin.f32",
];

/// One TP rank of DeepSeek-V4.1-Flash loaded for serving.
pub struct Model<'a> {
    pub d: &'a Driver,
    pub stream: Stream<'a>,
    pub cfg: Config,
    pub rank: u32,
    pub world: u32,
    pub config: tf_config::EngineConfig,
    /// TF_DSV41_PF_DENSE=fused's choices; None: the unpack + Triton `_gemm` path.
    pub pfd: Option<PfDense>,
    /// TF_DSV41_PF_DENSE_FP8: the fused dense GEMM's FP8 QMMA fast path.
    pub pfd_fp8: bool,
    /// TF_DSV41_GM_V2 / _V3 / _GU2: the x3gm prompt MoE (served: v2 one-plan, v3, GU2 off).
    pub gm: x3gm::Kernels<'a>,
    pub gm_v2: x3gm::GmMode,
    pub gm_v3: bool,
    pub gm_gu2: bool,
    /// TF_DSV41_X3LD_EPI / _PD: the decode MoE's x3ld expert streamer with fused epilogues (served: on, pd 2).
    pub x3ld: x3ld::Kernels<'a>,
    pub x3ld_epi: bool,
    pub x3ld_epi_pd: u32,
    /// sampling.cu's native kernels (`dsv41_sampling`): the DSpark chain and the full-vocab Markov-Gumbel chain.
    pub sampling: dsv41_sampling::SamplingKernels<'a>,
    /// glue.cu's DSpark candidates and full-vocab Markov scoring (`dsv41_glue`).
    pub glue: dsv41_sampling::GlueKernels<'a>,
    /// l2pf.cu / l2pace.cu: the table-based L2 prefetch kernels and their settings (`TF_DSV41_L2PF`).
    pub l2pf: l2pf::Kernels<'a>,
    pub l2pf_settings: l2pf::Settings,
    /// router_gemv.cu's native MoE router (`TF_DSV41_ROUTER`; None: the Triton route) and the expert top-p prune
    /// (`TF_DSV41_EXPERT_TOPP`; None: off).
    pub router_gemv: Option<router_gemv::Kernels<'a>>,
    pub router_mode: router_gemv::RouterMode,
    pub expert_topp: Option<f64>,
    /// TF_DSV41_ENGRAM_DEDUP (default on): the prompt Engram path reads/decodes unique n-gram rows and expands them.
    pub engram_dedup: bool,
    /// TF_DSV41_GATHER_BF16: the TP partial-sum exchange rounds each partial to bf16 before the all-gather and widens
    /// the gathered buffer back to fp32 (opt-in lossy; off: the bit-exact fp32 exchange).
    pub gather_bf16: bool,
    /// The device's SM count (`tfl2pf`'s grid cap).
    pub sms: u32,
    pub streams: usize,
    pub round_ms: Vec<f64>,
    pub round_rows: usize,
    pub pool_cap: usize,
    pub ctx_cap: usize,
    pub cache_dir: PathBuf,
    pub cache_file: File,
    pub ix: rank_cache::Index,
    pub w: weights::Weights<DeviceBuffer<'a>>,
    pub comm: Comm,
    pub fan: Fan,
    pub set: aot::Set<'a>,
    pub pf: exl3_prefill::Kernels<'a>,
    pub pfdense: pfdense::Kernels<'a>,
    pub lin: exl3_linear::Kernels<'a>,
    pub exk: exl3_experts::Kernels<'a>,
    pub ops: Ops<'a>,
    pub ex: Exact<'a>,
    pub t: Tri,
    pub rope_buf: DeviceBuffer<'a>,
    pub plain: Rope,
    pub compressed: Rope,
    pub arena: Arena<'a>,
    pub ch: Chunk,
    pub caches: Caches,
    pub blas: Blas,
    pub rings: Vec<u64>,
    pub ring_view: Vec<u64>,
    pub rd: Round<'a>,
    pub graphs: Option<round::Graphs<'a>>,
    pub pgraphs: Option<Box<draft::PassGraphs>>,
    pub dpool: Option<draft::Pool>,
    pub dr: Option<Drafter<'a>>,
    pub eh: Option<EngramHost>,
    pub host_pos: Vec<i64>,
    pub ids64: Vec<i64>,
    pub vocab: usize,
    pub logits: Vec<f32>,
    pub amax: u64,
    pub amax_host: [u32; round::MAX_ROWS],
    pub fill_slot: usize,
    pub view: Caches,
    pub spans: Vec<Span>,
    pub img_buf: Option<DeviceBuffer<'a>>,
    pub image_token: Option<u32>,
    /// `layers.<i>.ffn.gate.bias_vl` loaded (the kit's `vision/gate_bias_vl.safetensors`): the model reads images.
    pub vision_bias: bool,
    pub prof: bool,
    pub timer: Option<Box<PhaseTimer<'a>>>,
    pub ptimer: Option<Box<PhaseTimer<'a>>>,
    pub t_enqueue: u64,
    pub clk_ph: [u64; 256],
    pub clk_cnt: [u64; 256],
    pub clk_rounds: u64,
    pub t_forward: u64,
    pub t_absorb: u64,
    /// Declared last so streams, modules and buffers are released while the primary context is still current.
    pub ctx: Context<'a>,
}

impl<'a> Model<'a> {
    /// Loads rank `o.rank`'s weights from the lane's rank cache, links the ranks (rank 0 listens on `o.port`),
    /// opens NCCL and sets up every buffer. Creates and makes current the CUDA context on `o.device`.
    pub fn open(driver: &'a Driver, o: Options) -> Result<Model<'a>, EngineError> {
        if o.world != 2 {
            return Err(EngineError::UnsupportedTopology);
        }
        if model_plan::waves_on(&o.config) {
            return Err(EngineError::UnsupportedWaves);
        }
        if o.rdma_devices.is_some() {
            return Err(EngineError::UnsupportedRdma);
        }
        if o.config.neighbor_rdma {
            return Err(EngineError::NotFourNodes);
        }
        prompt::REPLAY_FLOOR.store(o.config.replay_floor, Ordering::Relaxed);
        prompt::split_env(&o.config);
        comm::set_two_hop(o.config.two_hop);
        prompt::WAVES.store(false, Ordering::Relaxed);
        if o.streams == 0 || o.streams > draft::MAX_STREAMS {
            return Err(EngineError::BadStreams);
        }
        round::L2_SKIP.store(o.config.l2_skip, Ordering::Relaxed);
        for (i, mb) in o.config.l2_mb().into_iter().enumerate() {
            round::L2_MB[i].store(mb, Ordering::Relaxed);
        }
        ops::set_l2(o.config.l2_delay_ns, o.config.l2_rate_gbps);

        let round_ms: Vec<f64> = match &o.round_ms {
            Some(v) => v.clone(),
            None => draft::ROUND_MS.to_vec(),
        };
        if round_ms.is_empty() {
            return Err(EngineError::BadRoundMs);
        }
        let pool_cap = o.pool;
        let ctx_cap = if o.context != 0 {
            o.context.min(o.pool)
        } else {
            o.pool
        };

        let ctx = Context::new(driver, o.device)?;
        let mut cfg = Config::read(&o.model_dir)?;
        cfg.validate()?;
        apply_dspark_width(&mut cfg, std::env::var("TF_DSV41_DSPARK_WIDTH").ok().as_deref())?;
        let (image_token, has_vision) = vision_info(&o.model_dir);
        let stream = Stream::new(driver, true)?;

        let cache_name = rank_cache::find(&o.cache_dir, o.rank, o.world)?;
        let cache_path = o.cache_dir.join(&cache_name);
        let ix = rank_cache::open(&cache_path)?;
        let cache_file = File::open(&cache_path)?;
        let sp = Split::new(o.rank, o.world);
        // TF_DSV41_ROUTER / TF_DSV41_EXPERT_TOPP decide whether the native router (and its bf16 gate) is built.
        let router_mode = serve_knobs::router(&environment::ProcessEnv)?;
        let expert_topp = serve_knobs::expert_topp(&environment::ProcessEnv)?;
        let engram_dedup = serve_knobs::engram_dedup(&environment::ProcessEnv)?;
        let gather_bf16 = serve_knobs::gather_bf16(&environment::ProcessEnv)?;
        if gather_bf16 {
            eprintln!("gather: TF_DSV41_GATHER_BF16=1 (partial exchange rounds to bf16; lossy)");
        }
        let want_gemv =
            router_gemv::use_gemv(router_mode, router_gemv::DEFAULT_GEMV, expert_topp.is_some());
        let mut dev = CudaDevice::new(driver);
        let w = weights::load(
            &mut dev,
            weights::Source::Cache {
                file: &cache_file,
                index: &ix,
            },
            &cfg,
            sp,
            o.drafts,
            o.config.load_direct,
            want_gemv,
        )?;
        if o.drafts && w.dspark.is_none() {
            return Err(EngineError::NoDrafter);
        }

        let fan = Fan::open(o.master, o.port, o.rank, o.world)?;
        let replay_floor = prompt::REPLAY_FLOOR.load(Ordering::Relaxed);
        let idx_split = prompt::split_from(&o.config).unwrap_or(0) as u32;
        let settings = Settings {
            magic: Settings::TAG,
            world: o.world,
            streams: u32::try_from(o.streams).map_err(|_| EngineError::BadStreams)?,
            round_rows: u32::try_from(o.round_rows).map_err(|_| EngineError::BadRoundRows)?,
            rails: 0,
            drafts: o.drafts as u32,
            replay_floor: replay_floor as u32,
            idx_split,
            neighbor_rdma: u32::from(o.config.neighbor_rdma),
            reserved: 0,
            pool: o.pool as u64,
        };
        let comm = fan.comm_checked(o.rank, o.world, settings)?;

        let aot_dir = match &o.aot_dir {
            Some(p) => p.clone(),
            None => o.kit_dir.join("aot"),
        };
        let set = aot::Set::load(driver, &ctx, &aot_dir, o.config.aot_weakest)?;
        let linear = read_kit(&o.kit_dir, "linear.cubin")?;
        let linear_img = AlignedImage::from_bytes(&linear);
        let pf = exl3_prefill::Kernels::load(driver, linear_img.bytes())?;
        let pfd_kernels = pfdense::Kernels::load(
            driver,
            tf_kernels::PFDENSE_K8,
            tf_kernels::PFDENSE_K10,
            tf_kernels::PFDENSE_K12,
            tf_kernels::PFDENSE_K16,
        )?;
        let pfd = serve_knobs::pf_dense(&environment::ProcessEnv)?;
        let pfd_fp8 = serve_knobs::pf_dense_fp8(&environment::ProcessEnv)?;
        let grouped = read_kit(&o.kit_dir, "linear_grouped.cubin")?;
        let grouped_img = AlignedImage::from_bytes(&grouped);
        let lin = exl3_linear::Kernels::load(driver, grouped_img.bytes())?;
        let experts = read_kit(&o.kit_dir, "experts.cubin")?;
        let experts_img = AlignedImage::from_bytes(&experts);
        let cb_cubin = std::env::var("TF_EXL3_CB_CUBIN").unwrap_or_else(|_| "experts_cb.cubin".to_string());
        let experts_cb = read_kit(&o.kit_dir, &cb_cubin)?;
        let experts_cb_img = AlignedImage::from_bytes(&experts_cb);
        let exk = exl3_experts::Kernels::load(
            driver,
            experts_img.bytes(),
            experts_cb_img.bytes(),
            exl3_linear::CODEBOOK_MUL1,
        )?;
        let ops = Ops::load(
            driver,
            tf_kernels::TORCH_POINTWISE,
            tf_kernels::TORCH_MOVEMENT,
            tf_kernels::DSV41_OPS,
        )?;
        let ex = Exact::load(driver, tf_kernels::DSV41_TORCH)?;
        // x3gm's prompt MoE images (the served exl3_block sources) and the GM_* knobs (defaults: the served env)
        let sms = ctx.attribute(DeviceAttribute::MultiprocessorCount)? as u32;
        // context.querySharedOptin: the device's opt-in shared memory per block, at least the 48 KiB floor
        let optin = (ctx.attribute(DeviceAttribute::MaxSharedMemoryPerBlockOptin)? as u32).max(48 * 1024);
        let gm = x3gm::Kernels::load(
            driver,
            sms,
            optin,
            tf_kernels::X3GM,
            tf_kernels::X3GM3,
            tf_kernels::X3GM_PLAN,
            tf_kernels::PREFILL_GLUE,
        )?;
        let gm_v2 = serve_knobs::gm_v2(&environment::ProcessEnv)?;
        let gm_v3 = serve_knobs::gm_v3(&environment::ProcessEnv)?;
        let gm_gu2 = serve_knobs::gm_gu2(&environment::ProcessEnv)?;
        // x3ld / x3ld_epi's decode MoE images (the served exl3_block sources) and the X3LD_* knobs (served: on, pd 2)
        let x3ld = x3ld::Kernels::load(driver, optin, tf_kernels::X3LD, tf_kernels::X3LD_EPI)?;
        let x3ld_epi = serve_knobs::x3ld_epi(&environment::ProcessEnv)?;
        let x3ld_epi_pd = serve_knobs::x3ld_epi_pd(&environment::ProcessEnv)?;
        // l2pf.cu / l2pace.cu: the table-based L2 prefetch (`TF_DSV41_L2PF`) and its per-site budgets/pace
        let l2pf_kernels = l2pf::Kernels::load(driver, tf_kernels::L2PF, tf_kernels::L2PACE)?;
        let l2pf_settings = serve_knobs::l2pf(&environment::ProcessEnv)?;
        // router_gemv.cu: the native MoE router (optional: a missing image or symbol falls back to the Triton route)
        let router_gemv = if want_gemv {
            match router_gemv::Kernels::load(driver, tf_kernels::ROUTER_GEMV) {
                Ok(k) => Some(k),
                Err(e) => {
                    eprintln!("router: native gemv router unavailable ({e}); falling back to the Triton route");
                    None
                }
            }
        } else {
            None
        };
        let router_on = router_gemv.is_some();
        if router_on {
            eprintln!(
                "router: native gemv route (mode {router_mode:?}, expert_topp {expert_topp:?})"
            );
        } else if expert_topp.is_some() {
            eprintln!(
                "router: TF_DSV41_EXPERT_TOPP={} requested but the native router is off or unavailable; the prune is not applied",
                expert_topp.unwrap()
            );
        }
        // sampling.cu / glue.cu: the DSpark device chain, candidates and full-vocab Markov chain (symbols optional)
        let sampling = dsv41_sampling::SamplingKernels::load(driver, tf_kernels::SAMPLING);
        let glue = dsv41_sampling::GlueKernels::load(driver, tf_kernels::GLUE);
        eprintln!(
            "draft device kernels: chain={} search={} full_chain={} full_nuc={} stats={} | cands={} markov_full={} markov_fp8={} cands_markov={}",
            sampling.has_draft_chain(),
            sampling.has_draft_chain_search(),
            sampling.has_full_chain(),
            sampling.has_full_nuc(),
            sampling.has_stats_pack(),
            glue.has_cands(),
            glue.has_markov_full(),
            glue.has_markov_fp8(),
            glue.has_cands_markov(),
        );
        // TF_DSV41_NUCLEUS (default 512, 0 disables): the host sampler's nucleus candidate count.
        crate::sampling::set_nucleus_count(serve_knobs::nucleus(&environment::ProcessEnv)?);
        if serve_knobs::samp_batch(&environment::ProcessEnv)? {
            eprintln!("sampling: TF_DSV41_SAMP_BATCH=1 is not in this build (the host sampler draws each row)");
        }
        if serve_knobs::sampled_cal(&environment::ProcessEnv)? {
            eprintln!("sampling: TF_DSV41_SAMPLED_CAL is not in this build (the cost table is fixed)");
        }
        if serve_knobs::stream_lazy(&environment::ProcessEnv)? {
            eprintln!("long-context: TF_DSV41_STREAM_LAZY is not in this build");
        }
        eprintln!(
            "x3ld: epi={} pd={} (gu pd 1) optin={} B; instances: ld {}/15, epi {}/18; decode paths: x3ld_epi -> plain \
             x3ld -> grouped_cp_kernel fallback",
            if x3ld_epi { "on" } else { "off" },
            x3ld_epi_pd,
            optin,
            x3ld.ld_instances(),
            x3ld.epi_instances(),
        );

        // the RoPE tables (the served build's bits: torch CPU pow and polar), every position a stream reaches
        let half = cfg.rope_dim as usize / 2;
        let rope_rows = ctx_cap + round::MAX_ROWS + 1;
        let part_len = rope_rows * half * 4;
        let rope_buf = DeviceBuffer::alloc(driver, 4 * part_len)?;
        for (j, name) in ROPE_FILES.iter().enumerate() {
            let mut part = vec![0u8; part_len];
            let mut f = File::open(o.kit_dir.join(name))?;
            f.read_exact(&mut part).map_err(|e| {
                if e.kind() == std::io::ErrorKind::UnexpectedEof {
                    EngineError::ShortRopeTable
                } else {
                    EngineError::Io(e)
                }
            })?;
            rope_buf.upload(j * part_len, &part)?;
        }
        let tbl = part_len as u64;
        let plain = Rope {
            cos: rope_buf.ptr(),
            sin: rope_buf.ptr() + tbl,
        };
        let compressed = Rope {
            cos: rope_buf.ptr() + 2 * tbl,
            sin: rope_buf.ptr() + 3 * tbl,
        };

        let mut arena = Arena::init(driver, o.arena_bytes)?;
        let t = Tri::default();

        // Chunk::init does not touch e.blas; open a throwaway handle for the workspace-sized arena piece, then
        // reopen cuBLAS on the chunk's real workspace (the Zig engine points at a placeholder here).
        let tmp_ws = DeviceBuffer::alloc(driver, Blas::workspace_bytes)?;
        let blas0 = Blas::open(stream.handle(), tmp_ws.ptr())?;
        let eng0 = Engine {
            d: driver,
            s: &stream,
            t: &t,
            aot: &set,
            blas: &blas0,
            comm: &comm,
            pf: &pf,
            lin: &lin,
            ex: &exk,
            pfdense: &pfd_kernels,
            gm: &gm,
            gm_v2,
            gm_v3,
            gm_gu2,
            x3ld: &x3ld,
            x3ld_epi,
            x3ld_epi_pd,
            sampling: &sampling,
            glue: &glue,
            l2pf: &l2pf_kernels,
            l2pf_settings: l2pf_settings.clone(),
            router_gemv: router_gemv.as_ref(),
            router_mode,
            expert_topp,
            engram_dedup,
            gather_bf16,
            sms,
            ops: &ops,
            exact: &ex,
            pfd: pfd.as_ref(),
            pfd_fp8,
            c: &cfg,
            w: &w,
            world: sp.world as usize,
            plain,
            compressed,
            round_rows: o.round_rows,
            config: &o.config,
        };
        let ch = Chunk::init(&eng0, &mut arena, CHUNK_ROWS, ctx_cap)?;
        let caches = Caches::init(&eng0, &mut arena, o.pool, o.streams)?;
        drop(blas0);
        drop(tmp_ws);
        let blas = Blas::open(stream.handle(), ch.blas_ws)?;
        let eng = Engine {
            d: driver,
            s: &stream,
            t: &t,
            aot: &set,
            blas: &blas,
            comm: &comm,
            pf: &pf,
            lin: &lin,
            ex: &exk,
            pfdense: &pfd_kernels,
            gm: &gm,
            gm_v2,
            gm_v3,
            gm_gu2,
            x3ld: &x3ld,
            x3ld_epi,
            x3ld_epi_pd,
            sampling: &sampling,
            glue: &glue,
            l2pf: &l2pf_kernels,
            l2pf_settings: l2pf_settings.clone(),
            router_gemv: router_gemv.as_ref(),
            router_mode,
            expert_topp,
            engram_dedup,
            gather_bf16,
            sms,
            ops: &ops,
            exact: &ex,
            pfd: pfd.as_ref(),
            pfd_fp8,
            c: &cfg,
            w: &w,
            world: sp.world as usize,
            plain,
            compressed,
            round_rows: o.round_rows,
            config: &o.config,
        };

        let ring_bytes = eng.ring_bytes();
        let layers = cfg.layers as usize;
        let mut rings = Vec::with_capacity(layers);
        for _ in 0..layers {
            let bytes = o.streams * ring_bytes;
            let r = arena.take(bytes)?;
            driver.check(
                unsafe { (driver.api.cuMemsetD8Async)(r, 0, bytes, stream.handle()) },
                "cuMemsetD8Async",
            )?;
            rings.push(r);
        }
        let ring_view = vec![0u64; layers];
        let mut rd = Round::init(&eng, &mut arena, ctx_cap)?;
        let amax = arena.take(round::MAX_ROWS * 4)?;
        let graphs = if o.graphs {
            Some(round::Graphs::new())
        } else {
            None
        };
        if o.side {
            rd.use_side(&eng)?;
        }
        // the prefetch side stream serves the old TF_DS_L2_PREFETCH path and the new TF_DSV41_L2PF tables
        if o.prefetch || l2pf_settings.mode == l2pf::Mode::Bulk {
            rd.use_prefetch(&eng)?;
        }
        let mut dpool = None;
        let mut dr = None;
        let mut pgraphs = None;
        if o.drafts {
            dpool = Some(draft::Pool::init(&eng, &mut arena, o.streams)?);
            let mut drafter = Drafter::init(
                &eng,
                &mut arena,
                tri_markov::Split {
                    rank: sp.rank as usize,
                    world: sp.world as usize,
                },
            )?;
            if o.graphs {
                let mut pg = Box::new(draft::PassGraphs::new());
                drafter.graphs = Some(&mut *pg as *mut draft::PassGraphs);
                pgraphs = Some(pg);
            }
            dr = Some(drafter);
        }

        // Engram on the host: the compressed token map, the multipliers, the tables and 64 readers
        let mut eh = None;
        if let Some(edir) = &o.engram_dir {
            let token_map = o.token_map.as_ref().ok_or(EngineError::NoTokenMap)?;
            let map_text = std::fs::read(token_map)?;
            let parsed = tf_json::parse(&map_text).map_err(bad_data)?;
            let arr = parsed
                .as_array()
                .ok_or_else(|| bad_data("token map is not an array"))?;
            let mut map = Vec::with_capacity(arr.len());
            for v in arr {
                let x = json_i64(v).ok_or_else(|| bad_data("token map entry is not an integer"))?;
                map.push(i32::try_from(x).map_err(|_| bad_data("token map entry out of range"))?);
            }
            let ej_text = std::fs::read(o.kit_dir.join("engram.json"))?;
            let ej = tf_json::parse(&ej_text).map_err(bad_data)?;
            let rows = ej
                .get(b"multipliers")
                .and_then(tf_json::Value::as_array)
                .ok_or_else(|| bad_data("engram.json has no multipliers"))?;
            let mut mult = [[0i64; engram::MAX_NGRAM]; engram::MAX_LAYERS];
            for (l, row) in rows.iter().enumerate() {
                if l >= engram::MAX_LAYERS {
                    return Err(bad_data("engram multipliers have too many layers"));
                }
                let r = row
                    .as_array()
                    .ok_or_else(|| bad_data("engram multipliers row is not an array"))?;
                for (k, v) in r.iter().enumerate() {
                    if k >= engram::MAX_NGRAM {
                        return Err(bad_data("engram multipliers row is too long"));
                    }
                    mult[l][k] = json_i64(v)
                        .ok_or_else(|| bad_data("engram multiplier is not an integer"))?;
                }
            }
            let hasher = Hasher::init(&cfg, &map, mult);
            let tables = Tables::open(edir, sp.rank as usize, sp.world as usize)?;
            let pool = Pool::init(64)?;
            let mut host = EngramHost::init(
                &cfg,
                hasher,
                tables,
                pool,
                sp.rank as usize,
                sp.world as usize,
                CHUNK_ROWS,
                engram_dedup,
            )?;
            if o.engram_aio {
                host.aio = Some(Box::new(Aio::init(1024 * ((o.round_rows + 15) / 16))?));
                host.paio = Some(Box::new(Aio::init(4096)?));
            }
            eh = Some(host);
        } else if !cfg.engram_layers.is_empty() {
            return Err(EngineError::NoEngramTables);
        }

        let vocab = sp.world as usize * w.head.n as usize;
        let host_pos = vec![0i64; CHUNK_ROWS];
        let ids64 = vec![0i64; CHUNK_ROWS];
        let logits = vec![0f32; round::MAX_ROWS * vocab];
        // SAFETY: Round::init and Drafter::init only store references derived from `e.d` (the Driver outlives
        // Model<'a>); extending the lifetime from the local borrow to 'a keeps those driver references valid.
        let rd: Round<'a> = unsafe { std::mem::transmute(rd) };
        let dr: Option<Drafter<'a>> = unsafe { std::mem::transmute(dr) };
        let mut m = Model {
            d: driver,
            stream,
            cfg,
            rank: o.rank,
            world: o.world,
            config: o.config.clone(),
            pfd,
            pfd_fp8,
            streams: o.streams,
            round_ms,
            round_rows: o.round_rows,
            pool_cap,
            ctx_cap,
            cache_dir: o.cache_dir.clone(),
            cache_file,
            ix,
            w,
            comm,
            fan,
            set,
            pf,
            pfdense: pfd_kernels,
            lin,
            exk,
            gm,
            gm_v2,
            gm_v3,
            gm_gu2,
            x3ld,
            x3ld_epi,
            x3ld_epi_pd,
            sampling,
            glue,
            l2pf: l2pf_kernels,
            l2pf_settings,
            router_gemv,
            router_mode,
            expert_topp,
            engram_dedup,
            gather_bf16,
            sms,
            ops,
            ex,
            t,
            rope_buf,
            plain,
            compressed,
            arena,
            ch,
            caches,
            blas,
            rings,
            ring_view,
            rd,
            graphs,
            pgraphs,
            dpool,
            dr,
            eh,
            host_pos,
            ids64,
            vocab,
            logits,
            amax,
            amax_host: [0u32; round::MAX_ROWS],
            fill_slot: 0,
            view: Caches::default(),
            spans: Vec::new(),
            img_buf: None,
            image_token,
            vision_bias: false,
            prof: false,
            timer: None,
            ptimer: None,
            t_enqueue: 0,
            clk_ph: [0u64; 256],
            clk_cnt: [0u64; 256],
            clk_rounds: 0,
            t_forward: 0,
            t_absorb: 0,
            ctx,
        };
        m.synchronize()?;
        driver.check(unsafe { (driver.api.cuCtxSynchronize)() }, "cuCtxSynchronize")?;

        // a vision checkpoint's image routing bias (without it a prompt with images is refused; text runs as ever)
        if has_vision {
            let path = match &o.vision_bias {
                Some(p) => p.clone(),
                None => o
                    .kit_dir
                    .join("vision")
                    .join("gate_bias_vl.safetensors"),
            };
            match m.load_vision_bias(&path) {
                Ok(()) => m.vision_bias = true,
                Err(EngineError::Io(e))
                    if o.vision_bias.is_none() && e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => return Err(e),
            }
        }
        Ok(m)
    }

    /// The engine view over this model's fields (rebuilt per call; the Zig Model holds it by reference).
    fn engine(&self) -> Engine<'a> {
        let e = Engine {
            d: self.d,
            s: &self.stream,
            t: &self.t,
            aot: &self.set,
            blas: &self.blas,
            comm: &self.comm,
            pf: &self.pf,
            lin: &self.lin,
            ex: &self.exk,
            pfdense: &self.pfdense,
            gm: &self.gm,
            gm_v2: self.gm_v2,
            gm_v3: self.gm_v3,
            gm_gu2: self.gm_gu2,
            x3ld: &self.x3ld,
            x3ld_epi: self.x3ld_epi,
            x3ld_epi_pd: self.x3ld_epi_pd,
            sampling: &self.sampling,
            glue: &self.glue,
            l2pf: &self.l2pf,
            l2pf_settings: self.l2pf_settings.clone(),
            router_gemv: self.router_gemv.as_ref(),
            router_mode: self.router_mode,
            expert_topp: self.expert_topp,
            engram_dedup: self.engram_dedup,
            gather_bf16: self.gather_bf16,
            sms: self.sms,
            ops: &self.ops,
            exact: &self.ex,
            pfd: self.pfd.as_ref(),
            pfd_fp8: self.pfd_fp8,
            c: &self.cfg,
            w: &self.w,
            world: self.world as usize,
            plain: self.plain,
            compressed: self.compressed,
            round_rows: self.round_rows,
            config: &self.config,
        };
        // SAFETY: Engine only borrows fields of `self` (valid for the borrow of self at every call site) and the
        // Driver (which outlives Model<'a>). The returned Engine<'a> never escapes the calling method, and no field
        // it references is mutated while it is alive.
        unsafe { std::mem::transmute::<Engine<'_>, Engine<'a>>(e) }
    }

    pub fn close(self) {
        drop(self);
    }

    fn synchronize(&self) -> Result<(), EngineError> {
        self.stream.synchronize()?;
        Ok(())
    }

    /// Rank 1's link on rank 0 (or rank 0's on a follower).
    pub fn peer(&self) -> Option<&Link> {
        self.fan.peer()
    }

    /// Rank 0's links to its followers.
    pub fn followers(&self) -> &[Option<Link>] {
        self.fan.followers()
    }

    /// From here on a peer rank that stops stops this one too (`link.Watch` is not ported: a no-op).
    pub fn watch_peers(&mut self) -> Result<(), EngineError> {
        Ok(())
    }

    /// Ends `watch_peers`' watch (no-op: the watch is not ported).
    pub fn unwatch(&mut self) {}

    /// Whether this rank's GPU context has failed for good: after a fault in a kernel every later call returns
    /// that fault, the stream's query too; a context that survived a failed call answers done or busy.
    pub fn context_failed(&mut self) -> bool {
        self.stream.done().is_err()
    }

    pub fn drafting(&self) -> bool {
        self.dr.is_some()
    }

    // -- the primitives (both ranks, in the same order) ----------------------------------------------------------

    /// A stream's prompt is about to fill pool slot `slot`, its compressed rows in its extent from position `base`.
    /// Wait for the next chunk's Engram read-ahead, if one runs (the rows it read stay ready for the chunk).
    pub fn join_ahead(&mut self) {
        if let Some(eh) = self.eh.as_mut() {
            if let Some(t) = eh.ahead_thread.take() {
                let _ = t.join();
            }
        }
    }

    /// A kept prompt state's own bytes: one slot's window ring of every layer and positional stores of every
    /// ratio-2 layer.
    pub fn snap_bytes(&self) -> usize {
        let layers = self.cfg.layers as usize;
        model_plan::snap_bytes(
            self.rings.len(),
            self.engine().ring_bytes(),
            prompt::RAW_ROWS,
            self.cfg.head_dim as usize,
            &self.caches.raw_kv[..layers],
            &self.caches.raw_score[..layers],
        )
    }

    /// Slot `slot`'s own state into `buf` (`save`: true) or back from it, in the stream's order (no wait).
    pub fn snap_copy(&mut self, slot: usize, buf: u64, save: bool) -> Result<(), EngineError> {
        let layers = self.cfg.layers as usize;
        let ops = model_plan::snap_copy_ops(
            &self.rings,
            self.engine().ring_bytes(),
            &self.caches.raw_kv[..layers],
            &self.caches.raw_score[..layers],
            prompt::RAW_ROWS,
            self.cfg.head_dim as usize,
            slot,
            buf,
            save,
        );
        for op in ops {
            self.copy_bytes(op.dst, op.src, op.bytes)?;
        }
        Ok(())
    }

    /// The compressed rows of positions [0, at) of the extent at `from` copied into the extent at `to`.
    pub fn copy_extent(&mut self, from: usize, to: usize, at: usize) -> Result<(), EngineError> {
        let mut layers = Vec::new();
        for (i, lay) in self.w.layers.iter().enumerate() {
            if lay.comp_wkv.is_none() {
                continue;
            }
            layers.push(model_plan::ExtentLayer {
                has_comp_wkv: true,
                ratio: lay.ratio as usize,
                has_idx_wk: lay.idx_wk.is_some(),
                comp_codes: self.caches.comp_codes[i],
                comp_scales: self.caches.comp_scales[i],
                idx_codes: self.caches.idx_codes[i],
                idx_scales: self.caches.idx_scales[i],
            });
        }
        let ops = model_plan::copy_extent_ops(
            &layers,
            from,
            to,
            at,
            self.cfg.head_dim as usize,
            self.cfg.index_dim as usize,
        )
        .map_err(plan_err)?;
        for op in ops {
            self.copy_bytes(op.dst, op.src, op.bytes)?;
        }
        Ok(())
    }

    fn copy_bytes(&self, dst: u64, src: u64, bytes: usize) -> Result<(), EngineError> {
        self.d.check(
            unsafe {
                (self.d.api.cuMemcpyDtoDAsync_v2)(dst, src, bytes, self.stream.handle())
            },
            "cuMemcpyDtoDAsync",
        )?;
        Ok(())
    }

    /// Each layer's gate_bias_vl (f32 [experts], the checkpoint's extra file) on the device.
    pub fn load_vision_bias(&mut self, path: &Path) -> Result<(), EngineError> {
        let file = File::open(path)?;
        let size = file.metadata()?.len();
        let mut prefix = [0u8; 8];
        file.read_exact_at(&mut prefix, 0)?;
        let header_len = tf_safetensors::header_size(u64::from_le_bytes(prefix), size)
            .map_err(|_| EngineError::BadVisionBias)?;
        let mut text = vec![0u8; header_len];
        file.read_exact_at(&mut text, 8)?;
        let data_len = usize::try_from(size - 8 - header_len as u64)
            .map_err(|_| EngineError::BadVisionBias)?;
        let header = tf_safetensors::parse_header(&text, data_len)
            .map_err(|_| EngineError::BadVisionBias)?;
        let experts = self.cfg.experts as usize;
        let base = 8 + header_len as u64;
        for i in 0..self.w.layers.len() {
            let name = format!("layers.{i}.ffn.gate.bias_vl");
            let e = header
                .get(name.as_bytes())
                .ok_or(EngineError::MissingVisionBias)?;
            if e.dtype != tf_safetensors::DType::F32 || e.rank != 1 || e.dim(0) != experts {
                return Err(EngineError::BadVisionBias);
            }
            let len = e.end - e.begin;
            let mut tmp = vec![0u8; len];
            file.read_exact_at(&mut tmp, base + e.begin as u64)?;
            let dst = self.arena.take(len)?;
            self.d.check(
                unsafe {
                    (self.d.api.cuMemcpyHtoD_v2)(
                        dst,
                        tmp.as_ptr() as *const c_void,
                        tmp.len(),
                    )
                },
                "cuMemcpyHtoD",
            )?;
            self.w.layers[i].gate_b_vl = dst;
        }
        Ok(())
    }

    /// The filling prompt's image spans and their rows bf16 [tokens, hidden] from the host.
    pub fn set_images(&mut self, spans: &[Span], rows: &[u8]) -> Result<(), EngineError> {
        if !rows.is_empty() {
            if self.img_buf.as_ref().map_or(true, |b| b.len() < rows.len()) {
                self.img_buf = None;
                self.img_buf = Some(DeviceBuffer::alloc(self.d, rows.len())?);
            }
            let ptr = self.img_buf.as_ref().unwrap().ptr();
            self.d.check(
                unsafe {
                    (self.d.api.cuMemcpyHtoDAsync_v2)(
                        ptr,
                        rows.as_ptr() as *const c_void,
                        rows.len(),
                        self.stream.handle(),
                    )
                },
                "cuMemcpyHtoDAsync",
            )?;
            self.synchronize()?;
        }
        self.spans.clear();
        self.spans.extend_from_slice(spans);
        self.ch.spans.clear();
        self.ch.spans.extend_from_slice(&self.spans);
        self.ch.img_rows = self.img_buf.as_ref().map(|b| b.ptr()).unwrap_or(0);
        Ok(())
    }

    pub fn fill_begin(&mut self, slot: usize, base: usize) -> Result<(), EngineError> {
        if slot >= self.streams {
            return Err(EngineError::BadSlot);
        }
        if let Some(eh) = self.eh.as_mut() {
            eh.ahead_start = usize::MAX;
            eh.ahead_ready = [false, false];
        }
        self.spans.clear();
        self.ch.spans.clear();
        let eng = self.engine();
        self.view = self.caches.view(&eng, slot, base)?;
        let rb = eng.ring_bytes();
        for (r, v) in self.rings.iter().zip(self.ring_view.iter_mut()) {
            *v = *r + (slot * rb) as u64;
        }
        self.fill_slot = slot;
        Ok(())
    }

    fn mark_phase(&mut self, p: Phase) -> Result<(), EngineError> {
        if let Some(t) = self.ptimer.as_mut() {
            t.mark(&self.stream, p)?;
        }
        Ok(())
    }

    /// The prompt's chunk of n rows from position `start` (seq: the stream's ids; at least through the chunk's end and,
    /// when another chunk follows, through the next chunk's end: the Engram read-ahead hashes its n-grams) through
    /// every layer with the served bounded replay. True when it reached the head.
    pub fn fill_chunk(
        &mut self,
        seq: &[i32],
        total: usize,
        start: usize,
        n: usize,
        replay: usize,
    ) -> Result<bool, EngineError> {
        let next_end = start + n + total.saturating_sub(start + n).min(CHUNK_ROWS);
        if total < start + n || seq.len() < next_end {
            return Err(EngineError::BadChunk);
        }
        match model_plan::fill_chunk_kind(start + n, start, n, false) {
            Ok(model_plan::FillKind::Single) => {}
            Ok(model_plan::FillKind::Pair) => return Err(EngineError::UnsupportedFillPair),
            Err(e) => return Err(plan_err(e)),
        }
        let eng = self.engine();
        let image_id: i64 = self.image_token.map(|t| t as i64).unwrap_or(0);
        for j in 0..n {
            self.ids64[j] = if seq[start + j] < 0 {
                image_id
            } else {
                seq[start + j] as i64
            };
        }
        let mut shared = Shared::default();
        self.mark_phase(Phase::Start)?;
        prompt::begin(
            &eng,
            &mut self.ch,
            &self.ids64[..n],
            start,
            &mut self.host_pos,
        )?;
        if !self.ch.spans.is_empty() {
            prompt::embed_spans(&eng, &self.ch)?;
        }
        self.mark_phase(Phase::Embed)?;
        let taps = self.dr.is_some();
        let mut floor: usize = 0;
        let mut kv_done: Option<usize> = None;
        let layers = self.cfg.layers as usize;
        // The Engram read-ahead (the served build's): the chunk's first layer's rows (and the whole chunk's hashes)
        // on a thread while this chunk's GPU layers run, the next Engram layer's once the first is applied, and the
        // next chunk's rows (both layers) once the last Engram layer is applied. Joined before `eh` is touched again.
        let mut ahead = AheadThread::default();
        let ne = self.cfg.engram_layers.len().min(2);
        let seq_key = seq.as_ptr() as usize;
        let c_ptr: *const Config = &self.cfg as *const Config;
        if let Some(eh) = self.eh.as_mut() {
            let mut pending = eh.ahead_thread.take();
            if eh.ahead_seq != seq_key {
                if let Some(th) = pending.take() {
                    let _ = th.join();
                }
                eh.ahead_ready = [false, false];
                eh.ahead_start = usize::MAX;
                eh.ahead_n = 0;
                eh.ahead_seq = seq_key;
            }
            if let Some(th) = pending {
                if eh.ahead_start == start && eh.ahead_n >= n {
                    ahead.0 = Some(th);
                } else {
                    let _ = th.join();
                    eh.ahead_ready = [false, false];
                }
            }
            let whole = ahead.0.is_none()
                && eh.ahead_start == start
                && eh.ahead_n >= n
                && eh.ahead_err.is_none()
                && eh.ahead_ready[0]
                && (ne < 2 || eh.ahead_ready[1]);
            if ahead.0.is_none() && !whole {
                eh.ahead_start = start;
                eh.ahead_n = n;
                eh.ahead_ready = [false, false];
                eh.ahead_err = None;
                eh.ahead_seq = seq_key;
                let ids = seq[..start + n].to_vec();
                ahead.0 = prompt::spawn_ahead(eh as *mut EngramHost, c_ptr, ids, start, n, Some(0));
            }
        }
        for li in 0..layers {
            if li == layers / 2 {
                if !prompt::replay_cut(
                    &eng,
                    &mut self.ch,
                    &self.view,
                    &mut shared,
                    li,
                    replay,
                    &self.host_pos,
                )? {
                    if self.ptimer.is_some() {
                        self.synchronize()?;
                        if let Some(t) = self.ptimer.as_mut() {
                            t.finish()?;
                        }
                    }
                    return Ok(false);
                }
                floor = replay;
                kv_done = Some(li);
            }
            if eng.w.layers[li].engram_wkv.is_some() {
                ahead.join();
                let eh = self.eh.as_mut().ok_or(EngineError::NoEngramTables)?;
                if let Some(err) = eh.ahead_err.take() {
                    return Err(err);
                }
                prompt::engram_apply(&eng, &mut self.ch, eh, li, seq)?;
                let j = self.cfg.engram_layers[..ne]
                    .iter()
                    .position(|&x| x == li as u32);
                if let Some(j) = j {
                    if j + 1 < ne {
                        if !eh.ahead_ready[j + 1] {
                            let ids = seq[..start + n].to_vec();
                            ahead.0 = prompt::spawn_ahead(
                                eh as *mut EngramHost,
                                c_ptr,
                                ids,
                                start,
                                n,
                                Some(j + 1),
                            );
                        }
                    } else if total > start + n {
                        let nn = (total - (start + n)).min(CHUNK_ROWS);
                        eh.ahead_start = start + n;
                        eh.ahead_n = nn;
                        eh.ahead_ready = [false, false];
                        eh.ahead_err = None;
                        eh.ahead_seq = seq_key;
                        let ids = seq[..start + n + nn].to_vec();
                        eh.ahead_thread = prompt::spawn_ahead(
                            eh as *mut EngramHost,
                            c_ptr,
                            ids,
                            start + n,
                            nn,
                            None,
                        );
                    }
                }
                self.mark_phase(Phase::Engram)?;
            }
            if taps {
                if let Some(j) = self
                    .cfg
                    .dspark_targets
                    .iter()
                    .position(|&x| x == li as u32)
                {
                    prompt::tap(&eng, &mut self.ch, j)?;
                }
            }
            prompt::attn_mixes(&eng, &mut self.ch, li)?;
            self.mark_phase(Phase::MixAttn)?;
            let ring = self.ring_view[li];
            prompt::attention(
                &eng,
                &mut self.ch,
                &self.view,
                &mut shared,
                li,
                ring,
                floor,
                kv_done == Some(li),
            )?;
            self.mark_phase(Phase::Attn)?;
            let rs = prompt::gather(&eng, &self.ch, self.ch.pa, self.ch.ga)?;
            self.ch.ga_rs = rs;
            self.mark_phase(Phase::GatherA)?;
            prompt::ffn_mixes(&eng, &mut self.ch, li)?;
            self.mark_phase(Phase::MixFfn)?;
            prompt::moe(&eng, &mut self.ch, li)?;
            self.mark_phase(Phase::Moe)?;
            let rs = prompt::gather(&eng, &self.ch, self.ch.pm, self.ch.gm)?;
            self.ch.gm_rs = rs;
            self.mark_phase(Phase::GatherM)?;
            prompt::end_layer(&mut self.ch);
        }
        prompt::head(&eng, &mut self.ch)?;
        self.mark_phase(Phase::Head)?;
        if let Some(dr) = self.dr.as_ref() {
            let dw = self.cfg.hidden as usize;
            let ntaps = self.cfg.dspark_targets.len();
            for j in 0..ntaps {
                let src = prompt::tap_rows(&eng, &self.ch, j);
                let dst = dr.at + (j * dw * 2) as u64;
                eng.ops.copy_rows(
                    eng.s,
                    src,
                    dw * 2,
                    dst,
                    dr.taps_w * 2,
                    dw * 2,
                    self.ch.n,
                )?;
            }
            let pool = self.dpool.as_mut().ok_or(EngineError::NoDrafter)?;
            dr.absorb(
                &eng,
                &self.ch,
                pool,
                self.fill_slot,
                dr.at,
                self.ch.n,
                self.ch.start,
            )?;
        }
        if self.ptimer.is_some() {
            self.synchronize()?;
            if let Some(t) = self.ptimer.as_mut() {
                t.finish()?;
            }
        }
        Ok(true)
    }

    /// The prompt's logits (its last row's, the ranks' columns in rank order) after a fill's last chunk.
    pub fn prompt_logits(&self) -> u64 {
        self.ch.head_g
    }

    /// One round over every stream's window (rows.windows), then each window whose stream drafts has its rows'
    /// taps absorbed into its slot's drafter rings at its positions.
    pub fn verify(
        &mut self,
        rows: model_plan::Rows,
        absorb: &[bool],
    ) -> Result<(), EngineError> {
        let eng = self.engine();
        if self.prof {
            self.synchronize()?;
        }
        let t0 = self.now();
        let items = if let Some(dr) = self.dr.as_ref() {
            Some(
                model_plan::absorb_items(&rows, absorb, self.rd.taps, dr.taps_w)
                    .map_err(plan_err)?
                    .into_iter()
                    .map(|it| draft::Item {
                        slot: it.slot,
                        taps: it.taps,
                        n: it.n,
                        start: it.start,
                    })
                    .collect::<Vec<_>>(),
            )
        } else {
            None
        };
        round::forward(
            &eng,
            &mut self.rd,
            &self.ch,
            &self.caches,
            &self.rings,
            self.eh.as_mut(),
            &[],
            rows,
            self.pool_cap,
            None,
            self.graphs.as_mut(),
        )?;
        if self.prof {
            self.t_enqueue = self.now().wrapping_sub(t0);
            self.synchronize()?;
            self.t_forward = self.now().wrapping_sub(t0);
            if self.rd.clk != 0 {
                let mut h = [0u64; 1 + 2 * round::MAX_CLOCKS];
                self.d.check(
                    unsafe {
                        (self.d.api.cuMemcpyDtoH_v2)(
                            h.as_mut_ptr() as *mut c_void,
                            self.rd.clk,
                            h.len() * 8,
                        )
                    },
                    "cuMemcpyDtoH",
                )?;
                let n = (h[0] as usize).min(round::MAX_CLOCKS);
                for i in 1..n {
                    let tag = (h[2 + 2 * i] & 0xff) as usize;
                    self.clk_ph[tag] = self.clk_ph[tag]
                        .wrapping_add(h[1 + 2 * i].wrapping_sub(h[1 + 2 * (i - 1)]));
                    self.clk_cnt[tag] = self.clk_cnt[tag].wrapping_add(1);
                }
                self.clk_rounds = self.clk_rounds.wrapping_add(1);
            }
        }
        if let Some(t) = self.timer.as_mut() {
            // the timer's last event synchronizes the stream: its elapsed times are readable after it
            t.finish()?;
        }
        let t1 = self.now();
        if let Some(items) = items {
            if !items.is_empty() {
                let dr = self.dr.as_ref().ok_or(EngineError::NoDrafter)?;
                let pool = self.dpool.as_ref().ok_or(EngineError::NoDrafter)?;
                dr.absorb_many(&eng, &self.ch, pool, &items)?;
            }
        }
        self.synchronize()?;
        if self.prof {
            self.t_absorb = self.now().wrapping_sub(t1);
        }
        Ok(())
    }

    /// The rounds' GPU clocks (a profile): the forward's start and each stretch's ends, for its gaps.
    pub fn use_clock(&mut self, marks: u8) -> Result<(), EngineError> {
        self.rd.clk_marks = marks == 1 || marks == 3;
        let r = model_plan::clock_ratio(&self.config);
        self.rd.clk_ratio = if marks == 3 { Some(r) } else { None };
        self.rd.clk_layers = marks == 2 || marks == 3;
        if self.rd.clk == 0 {
            self.rd.clk = self.arena.take((1 + 2 * round::MAX_CLOCKS) * 8)?;
        }
        Ok(())
    }

    /// The rounds' GPU time by phase (eager rounds; --profile 2): a timer on the round.
    pub fn use_phase_timer(&mut self) -> Result<(), EngineError> {
        if self.timer.is_some() {
            return Ok(());
        }
        let t = Box::new(PhaseTimer::init(self.d)?);
        let ptr = &*t as *const PhaseTimer<'a> as *mut PhaseTimer<'a>;
        let pt = Box::new(PhaseTimer::init(self.d)?);
        self.timer = Some(t);
        self.ptimer = Some(pt);
        self.rd.timer = Some(ptr);
        Ok(())
    }

    /// The monotonic clock (ns).
    pub fn now(&self) -> u64 {
        let mut ts = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        unsafe {
            libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts);
        }
        (ts.tv_sec as u64) * 1_000_000_000 + ts.tv_nsec as u64
    }

    /// The round's greedy tokens, R rows (the device's argmax of the round's logits), on the host.
    pub fn round_argmax(&mut self, r: usize) -> Result<&[u32], EngineError> {
        self.ops.argmax_rows(
            &self.stream,
            self.rd.logits,
            self.vocab,
            self.vocab,
            r,
            self.amax,
        )?;
        self.synchronize()?;
        self.d.check(
            unsafe {
                (self.d.api.cuMemcpyDtoH_v2)(
                    self.amax_host.as_mut_ptr() as *mut c_void,
                    self.amax,
                    r * 4,
                )
            },
            "cuMemcpyDtoH",
        )?;
        Ok(&self.amax_host[..r])
    }

    /// The round's logits, R rows of the vocabulary, on the host (after verify).
    pub fn round_logits(&mut self, r: usize) -> Result<&[f32], EngineError> {
        self.synchronize()?;
        self.d.check(
            unsafe {
                (self.d.api.cuMemcpyDtoH_v2)(
                    self.logits.as_mut_ptr() as *mut c_void,
                    self.rd.logits,
                    r * self.vocab * 4,
                )
            },
            "cuMemcpyDtoH",
        )?;
        Ok(&self.logits[..r * self.vocab])
    }

    /// The prompt's logits on the host (after a fill's last chunk).
    pub fn prompt_logits_host(&mut self) -> Result<&[f32], EngineError> {
        self.synchronize()?;
        self.d.check(
            unsafe {
                (self.d.api.cuMemcpyDtoH_v2)(
                    self.logits.as_mut_ptr() as *mut c_void,
                    self.ch.head_g,
                    self.vocab * 4,
                )
            },
            "cuMemcpyDtoH",
        )?;
        Ok(&self.logits[..self.vocab])
    }

    /// The drafter's batched pass for N streams: each one's pending token at position q0 in its slot.
    pub fn pass(
        &mut self,
        tokens: &[i64],
        q0: &[i64],
        slots: &[i64],
        steps: usize,
    ) -> Result<(), EngineError> {
        if self.dr.is_none() {
            return Err(EngineError::NoDrafter);
        }
        let eng = self.engine();
        let dr = self.dr.as_mut().ok_or(EngineError::NoDrafter)?;
        let pool = self.dpool.as_mut().ok_or(EngineError::NoDrafter)?;
        for (&q, &s) in q0.iter().zip(slots) {
            if s < 0 || s >= pool.slots as i64 || q < 0 {
                return Err(EngineError::BadSlot);
            }
            pool.absorbed[s as usize] = q as usize;
        }
        dr.pass(&eng, &self.ch, pool, tokens, q0, slots, steps, None)?;
        Ok(())
    }

    /// TP2's RDMA ring for the decode gathers is not in this build.
    pub fn open_ring(&self) -> Result<(), EngineError> {
        Err(EngineError::UnsupportedRdma)
    }
}

impl Drop for Model<'_> {
    fn drop(&mut self) {
        self.join_ahead();
        let _ = self.stream.synchronize();
        let eng = self.engine();
        self.rd.drop_side(&eng);
        self.rd.drop_prefetch();
        if let Some(mut pg) = self.pgraphs.take() {
            pg.deinit();
        }
        if let Some(mut eh) = self.eh.take() {
            // join the read-ahead thread, then release the readers before the pool they read into
            if let Some(t) = eh.ahead_thread.take() {
                let _ = t.join();
            }
            eh.aio = None;
            eh.paio = None;
            // eh drops here: its tables, then the pool's workers (Pool::drop stops and joins them)
            drop(eh);
        }
        self.arena.deinit();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn served() -> Settings {
        Settings {
            world: 2,
            streams: 8,
            round_rows: 16,
            rails: 0,
            drafts: 1,
            replay_floor: 0,
            idx_split: 0,
            neighbor_rdma: 0,
            pool: 1 << 18,
            ..Settings::default()
        }
    }

    #[test]
    fn options_defaults_match_the_tp2_served_lane() {
        let o = Options::default();
        assert_eq!(o.rank, 0);
        assert_eq!(o.world, 2);
        assert_eq!(o.master, [127, 0, 0, 1]);
        assert_eq!(o.port, 29500);
        assert_eq!(o.pool, 1 << 18);
        assert_eq!(o.context, 0);
        assert!(o.drafts);
        assert!(!o.graphs && !o.side && !o.prefetch && !o.engram_aio);
        assert_eq!(o.arena_bytes, 0);
        assert_eq!(o.round_rows, round::DEFAULT_ROWS);
        assert_eq!(o.streams, draft::DEFAULT_STREAMS);
        assert_eq!(o.device, 0);
        assert!(o.round_ms.is_none() && o.vision_bias.is_none());
    }

    #[test]
    fn settings_differ_wording_matches_prompt2d() {
        let lead = served();
        assert_eq!(lead.differ(&lead, 1), "");
        let mut other = lead;
        other.world = 4;
        other.streams = 4;
        other.pool = 1024;
        other.round_rows = 48;
        other.drafts = 0;
        other.replay_floor = 1;
        other.idx_split = 32768;
        other.neighbor_rdma = 1;
        let words = other.differ(&lead, 1);
        for clause in [
            "rank 1 runs WORLD 4 and rank 0 2",
            "rank 1 holds 4 streams and rank 0 serves 8",
            "rank 1's pool holds 1024 positions and rank 0's 262144",
            "rank 1 runs rounds of 48 rows and rank 0 16",
            "rank 1 does not load the drafter and rank 0 does",
            "rank 1 has TF_DS_REPLAY_FLOOR=1 and rank 0 0",
            "rank 1 splits the keyed indexer rows from 32768 columns and rank 0 from 0",
            "rank 1 has TF_DS_NEIGHBOR_RDMA=1 and rank 0 0",
        ] {
            assert!(words.contains(clause), "missing {clause}: {words}");
        }
        assert_eq!(words.matches("; ").count(), 7);
    }

    #[test]
    fn fan_frame_roundtrip_and_rejection() {
        let mut id = UniqueId { internal: [0; 128] };
        for (i, b) in id.internal.iter_mut().enumerate() {
            *b = i as u8;
        }
        let s = served();
        let frame = encode_fan_frame(&id, &s);
        assert_eq!(frame.len(), FAN_FRAME_BYTES);
        let (got_id, got_s) = decode_fan_frame(&frame).unwrap();
        assert_eq!(got_id, id);
        assert_eq!(got_s, s);
        assert_eq!(got_s.magic, Settings::TAG);
        assert!(decode_fan_frame(&frame[..FAN_FRAME_BYTES - 1]).is_none());
        assert_eq!(std::mem::size_of::<Settings>(), 48);
        assert_eq!(settings_to_bytes(&s).len(), 48);
    }

    #[test]
    fn model_plan_errors_map_to_engine_errors() {
        assert!(matches!(plan_err(ModelPlanError::BadRound), EngineError::BadRound));
        assert!(matches!(plan_err(ModelPlanError::BadSlot), EngineError::BadSlot));
        assert!(matches!(plan_err(ModelPlanError::BadChunk), EngineError::BadChunk));
        assert!(matches!(plan_err(ModelPlanError::BadView), EngineError::BadView));
    }

    #[test]
    fn chunk_planning_matches_model_plan() {
        assert_eq!(
            model_plan::fill_chunk_kind(10, 0, 10, false),
            Ok(model_plan::FillKind::Single)
        );
        assert_eq!(
            model_plan::fill_chunk_kind(4097, 0, 4097, false),
            Err(ModelPlanError::BadChunk)
        );
    }

    #[test]
    fn dspark_width_overrides_the_checkpoint_default() {
        let mut cfg = Config::default();
        assert_eq!(cfg.dspark_block, 5);
        apply_dspark_width(&mut cfg, None).unwrap();
        assert_eq!(cfg.dspark_block, DEFAULT_DSPARK_WIDTH);

        let mut cfg = Config::default();
        apply_dspark_width(&mut cfg, Some("0")).unwrap();
        assert_eq!(cfg.dspark_block, DEFAULT_DSPARK_WIDTH);

        let mut cfg = Config::default();
        assert!(matches!(
            apply_dspark_width(&mut cfg, Some("6")),
            Err(EngineError::BadDsparkWidth)
        ));
        assert!(matches!(
            apply_dspark_width(&mut cfg, Some("x")),
            Err(EngineError::BadDsparkWidth)
        ));
        assert_eq!(cfg.dspark_block, 5);

        let mut cfg = Config::default();
        apply_dspark_width(&mut cfg, Some("5")).unwrap();
        assert_eq!(cfg.dspark_block, 5);
        apply_dspark_width(&mut cfg, Some("2")).unwrap();
        assert_eq!(cfg.dspark_block, 2);

        let mut small = Config::default();
        small.dspark_block = 2;
        apply_dspark_width(&mut small, None).unwrap();
        assert_eq!(small.dspark_block, 2);
    }
}
