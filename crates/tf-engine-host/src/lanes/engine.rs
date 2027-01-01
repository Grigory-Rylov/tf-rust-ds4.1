//! The error type of the prompt engine (`prompt.rs`): every failure a prompt chunk's forward can produce, wrapped by
//! its source, plus the engine's own conditions. Mirrors the error set of `families/dsv41/prompt.zig`.


use crate::aot::AotError;
use crate::comm::CommError;
use crate::cublas::CublasError;
use crate::cuda_driver::CudaError;
use crate::engram_io::EngramIoError;
use crate::exact::ExactError;
use crate::exl3_experts::ExpertsError;
use crate::exl3_linear::Exl3LinearError;
use crate::exl3_prefill::PrefillError;
use crate::idx_split::SplitError;
use crate::ops::OpsError;
use crate::pfdense::PfdenseError;
use crate::checkpoint::CheckpointError;
use crate::cuda_nccl;
use crate::link::LinkError;
use crate::rank_cache::RankCacheError;
use crate::tri_attn::TriAttnError;
use crate::tri_hc::TriHcError;
use crate::tri_index::TopKError;
use crate::tri_markov::MarkovError;
use crate::tri_norm::TriNormError;
use crate::vision::VisionError;
use crate::vit::VitError;
use crate::weights::WeightsError;
use crate::x3gm::X3gmError;
use crate::x3ld::X3ldError;

/// Every failure of the prompt path. The wrapped variants carry their source's error; the rest are the conditions
/// prompt.zig names directly (`error.ChunkTooLong`, `error.ArenaFull`, ...).
#[derive(thiserror::Error, Debug)]
pub enum EngineError {
    #[error("CUDA error: {0:?}")]
    Cuda(#[from] CudaError),
    #[error("{0}")]
    Ops(#[from] OpsError),
    #[error("{0}")]
    Exact(#[from] ExactError),
    #[error("{0}")]
    Markov(#[from] MarkovError),
    #[error("sampling kernel: {0}")]
    SamplingKernel(#[from] crate::dsv41_sampling::KernelError),
    #[error("{0}")]
    Prefill(#[from] PrefillError),
    #[error("{0}")]
    Exl3Linear(#[from] Exl3LinearError),
    #[error("{0}")]
    Exl3Experts(#[from] ExpertsError),
    #[error("{0}")]
    X3gm(#[from] X3gmError),
    #[error("{0}")]
    X3ld(#[from] X3ldError),
    #[error("l2pf: {0}")]
    L2pf(#[from] crate::l2pf::L2pfError),
    #[error("router: {0}")]
    Router(#[from] crate::router_gemv::RouterError),
    /// The indexer's top-k callback (tri_index's functions return `TopKError`; there is no separate TriIndexError).
        #[error("top-k: {0}")]
    TopK(#[from] TopKError),
    /// The sparse attention planner's error (tri_attn::sparse_attn).
        #[error("attention: {0}")]
    Attn(#[from] TriAttnError),
    /// The mHC prompt planner's error (tri_hc::hc_pre_pf).
        #[error("mHC: {0}")]
    Hc(#[from] TriHcError),
    #[error("indexer split: {0}")]
    Split(#[from] SplitError),
    #[error("{0}")]
    Cublas(#[from] CublasError),
    #[error("{0}")]
    Comm(#[from] CommError),
    #[error("{0}")]
    EngramIo(#[from] EngramIoError),
    #[error("{0}")]
    Aot(#[from] AotError),
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
    #[error("chunk exceeds its capacity or a host table")]
    ChunkTooLong,
    #[error("missing Engram table")]
    MissingEngramTable,
    #[error("not a decode window")]
    NotADecodeWindow,
    #[error("no kv source layer")]
    NoKvSource,
    #[error("bad cache view")]
    BadView,
    #[error("window too long")]
    WindowTooLong,
    #[error("too many drafter stages")]
    TooManyStages,
    #[error("too many rows in one AIO gather")]
    TooManyRows,
    #[error("too many grouped linears")]
    TooManyLinears,
    #[error("not an Engram layer")]
    NotAnEngramLayer,
    #[error("no indexer selection")]
    NoIndexerSelection,
    #[error("no image routing bias")]
    NoImageRoutingBias,
    #[error("no split-K counters for the linear")]
    NoCounters,
    #[error("no candidate pool")]
    NoCandidatePool,
    #[error("Engram rows do not match the projection")]
    EngramShape,
    #[error("bad TF_DS_IDX_SPLIT")]
    BadIdxSplit,
    #[error("arena block limit reached")]
    ArenaFull,
    /// TF_TP_WORLD other than 2: this build runs tensor parallel over two GPUs.
    #[error("TF_TP_WORLD: this build runs tensor parallel over two GPUs (world 2, ranks 0-1)")]
    UnsupportedTopology,
    /// TF_DS_WAVES: the wave-pipelined path is not in this build.
    #[error("TF_DS_WAVES is not supported by this build")]
    UnsupportedWaves,
    /// TF_RDMA_DEVICES: the RDMA ring is not in this build.
    #[error("TF_RDMA_DEVICES: the RDMA ring is not supported by this build; use the TP2 TCP link")]
    UnsupportedRdma,
    /// A fill chunk that pairs two chunks.
    #[error("paired fill chunks are not supported by this build")]
    UnsupportedFillPair,
    /// A layer compression ratio other than 1 or 2.
    #[error("layer compression ratio other than 1 or 2 is not supported by this build")]
    UnsupportedCompressionRatio,
    /// A window that does not start on the layer's compression-ratio grid.
    #[error("window start is not a multiple of the layer's compression ratio")]
    UnalignedWindow,
    /// Indexed attention over more than 512 key blocks.
    #[error("indexed attention over more than 512 key blocks is not supported by this build")]
    UnsupportedIndexBlocks,
    /// Candidate buckets that are not whole blocks.
    #[error("candidate buckets that are not whole blocks are not supported by this build")]
    UnsupportedPaddedCandidates,
    /// Top-k of a non-power-of-two width.
    #[error("top-k of a non-power-of-two width is not supported by this build")]
    UnsupportedTopK,
    /// Absorbing more than 128 rows.
    #[error("absorbing more than 128 rows is not supported by this build")]
    UnsupportedAbsorbRows,
    /// tri_norm's planner refused a shape (draft/round).
        #[error("norm: {0}")]
    TriNorm(#[from] TriNormError),
    /// The drafter is not loaded (a checkpoint without DSpark blocks, or `drafts = false`).
        #[error("no drafter")]
    NoDrafter,
    #[error("drafter geometry exceeds its fixed tables")]
    DrafterTooLarge,
    #[error("bad drafter absorb")]
    BadAbsorb,
    #[error("bad drafter pass")]
    BadDraftPass,
    #[error("bad stream slot")]
    BadSlot,
    #[error("draft mismatch")]
    DraftMismatch,
    /// A round's rows or row tables are malformed.
        #[error("bad round")]
    BadRound,
    #[error("bad round rows")]
    BadRoundRows,
    #[error("round mismatch")]
    RoundMismatch,
    #[error("sequence shorter than the chunk")]
    ShortSequence,
    /// A RoPE table in the kit has fewer rows than the stream's context.
        #[error("short rope table")]
    ShortRopeTable,
    /// TF_DS_NEIGHBOR_RDMA set to something other than 0 or 1.
        #[error("bad TF_DS_NEIGHBOR_RDMA mode")]
    BadNeighborMode,
    /// TF_DS_NEIGHBOR_RDMA is for the four-node split only.
        #[error("TF_DS_NEIGHBOR_RDMA needs four nodes")]
    NotFourNodes,
    /// TF_DS_NEIGHBOR_RDMA does not combine with the stock RDMA devices.
        #[error("TF_DS_NEIGHBOR_RDMA disallows stock RDMA devices")]
    NeighborDisallowsStockRdma,
    /// A layer needs Engram but no Engram tables are loaded.
        #[error("no Engram tables")]
    NoEngramTables,
    /// A captured graph was replayed with a different carry state.
        #[error("graph state mismatch")]
    GraphStateMismatch,
    #[error("bad prompt chunk")]
    BadChunk,
    #[error("bad round costs")]
    BadRoundMs,
    #[error("bad TF_DSV41_DSPARK_WIDTH: expected 0 (checkpoint default) or 1..=dspark_block")]
    BadDsparkWidth,
    #[error("no compressed token map")]
    NoTokenMap,
    #[error("bad stream count")]
    BadStreams,
    #[error("the ranks' settings differ: {0}")]
    SettingsDiffer(String),
    #[error("no CUDA kernel images")]
    NoKernelImages,
    #[error("missing vision routing bias")]
    MissingVisionBias,
    #[error("bad vision routing bias")]
    BadVisionBias,
    #[error("config: {0}")]
    Config(#[from] tf_config::ConfigError),
    #[error("weights: {0}")]
    Weights(#[from] WeightsError),
    #[error("checkpoint: {0}")]
    Checkpoint(#[from] CheckpointError),
    #[error("rank cache: {0}")]
    RankCache(#[from] RankCacheError),
    #[error("link: {0}")]
    Link(#[from] LinkError),
    #[error("vision tower: {0}")]
    Vit(#[from] VitError),
    #[error("vision: {0}")]
    Vision(#[from] VisionError),
    #[error("NCCL: {0:?}")]
    Nccl(#[from] cuda_nccl::NcclError),
    #[error("{0}")]
    Pfdense(#[from] PfdenseError),
    #[error("knob: {0}")]
    Knob(#[from] crate::knob_types::KnobError),
}