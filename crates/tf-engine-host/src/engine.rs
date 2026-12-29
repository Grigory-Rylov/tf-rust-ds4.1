//! The error type of the prompt engine (`prompt.rs`): every failure a prompt chunk's forward can produce, wrapped by
//! its source, plus the engine's own conditions. Mirrors the error set of `families/dsv41/prompt.zig`.

use std::fmt;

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

/// Every failure of the prompt path. The wrapped variants carry their source's error; the rest are the conditions
/// prompt.zig names directly (`error.ChunkTooLong`, `error.ArenaFull`, ...).
#[derive(Debug)]
pub enum EngineError {
    Cuda(CudaError),
    Ops(OpsError),
    Exact(ExactError),
    Markov(MarkovError),
    Prefill(PrefillError),
    Exl3Linear(Exl3LinearError),
    Exl3Experts(ExpertsError),
    /// The indexer's top-k callback (tri_index's functions return `TopKError`; there is no separate TriIndexError).
    TopK(TopKError),
    /// The sparse attention planner's error (tri_attn::sparse_attn).
    Attn(TriAttnError),
    /// The mHC prompt planner's error (tri_hc::hc_pre_pf).
    Hc(TriHcError),
    Split(SplitError),
    Cublas(CublasError),
    Comm(CommError),
    EngramIo(EngramIoError),
    Aot(AotError),
    Io(std::io::Error),
    ChunkTooLong,
    MissingEngramTable,
    NotPortedYet,
    NotADecodeWindow,
    NoKvSource,
    BadView,
    WindowTooLong,
    TooManyStages,
    TooManyRows,
    TooManyLinears,
    NotAnEngramLayer,
    NoIndexerSelection,
    NoImageRoutingBias,
    NoCounters,
    NoCandidatePool,
    EngramShape,
    BadIdxSplit,
    ArenaFull,
    /// tri_norm's planner refused a shape (draft/round).
    TriNorm(TriNormError),
    /// The drafter is not loaded (a checkpoint without DSpark blocks, or `drafts = false`).
    NoDrafter,
    DrafterTooLarge,
    BadAbsorb,
    BadDraftPass,
    BadSlot,
    DraftMismatch,
    /// A round's rows or row tables are malformed.
    BadRound,
    BadRoundRows,
    RoundMismatch,
    ShortSequence,
    /// A RoPE table in the kit has fewer rows than the stream's context.
    ShortRopeTable,
    /// TF_DS_NEIGHBOR_RDMA set to something other than 0 or 1.
    BadNeighborMode,
    /// TF_DS_NEIGHBOR_RDMA is for the four-node split only.
    NotFourNodes,
    /// TF_DS_NEIGHBOR_RDMA does not combine with the stock RDMA devices.
    NeighborDisallowsStockRdma,
    /// A layer needs Engram but no Engram tables are loaded.
    NoEngramTables,
    /// A captured graph was replayed with a different carry state.
    GraphStateMismatch,
    BadChunk,
    BadRoundMs,
    NoTokenMap,
    BadStreams,
    SettingsDiffer(String),
    NoKernelImages,
    MissingVisionBias,
    BadVisionBias,
    Config(tf_config::ConfigError),
    Weights(WeightsError),
    Checkpoint(CheckpointError),
    RankCache(RankCacheError),
    Link(LinkError),
    Vit(VitError),
    Vision(VisionError),
    Nccl(cuda_nccl::NcclError),
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EngineError::Cuda(e) => write!(f, "CUDA error: {e:?}"),
            EngineError::Ops(e) => write!(f, "{e}"),
            EngineError::Exact(e) => write!(f, "{e}"),
            EngineError::Markov(e) => write!(f, "{e}"),
            EngineError::Prefill(e) => write!(f, "{e}"),
            EngineError::Exl3Linear(e) => write!(f, "{e}"),
            EngineError::Exl3Experts(e) => write!(f, "{e}"),
            EngineError::TopK(e) => write!(f, "top-k: {e}"),
            EngineError::Attn(e) => write!(f, "attention: {e}"),
            EngineError::Hc(e) => write!(f, "mHC: {e}"),
            EngineError::Split(e) => write!(f, "indexer split: {e}"),
            EngineError::Cublas(e) => write!(f, "{e}"),
            EngineError::Comm(e) => write!(f, "{e}"),
            EngineError::EngramIo(e) => write!(f, "{e}"),
            EngineError::Aot(e) => write!(f, "{e}"),
            EngineError::Io(e) => write!(f, "I/O error: {e}"),
            EngineError::ChunkTooLong => write!(f, "chunk exceeds its capacity or a host table"),
            EngineError::MissingEngramTable => write!(f, "missing Engram table"),
            EngineError::NotPortedYet => write!(f, "not ported yet"),
            EngineError::NotADecodeWindow => write!(f, "not a decode window"),
            EngineError::NoKvSource => write!(f, "no kv source layer"),
            EngineError::BadView => write!(f, "bad cache view"),
            EngineError::WindowTooLong => write!(f, "window too long"),
            EngineError::TooManyStages => write!(f, "too many drafter stages"),
            EngineError::TooManyRows => write!(f, "too many rows in one AIO gather"),
            EngineError::TooManyLinears => write!(f, "too many grouped linears"),
            EngineError::NotAnEngramLayer => write!(f, "not an Engram layer"),
            EngineError::NoIndexerSelection => write!(f, "no indexer selection"),
            EngineError::NoImageRoutingBias => write!(f, "no image routing bias"),
            EngineError::NoCounters => write!(f, "no split-K counters for the linear"),
            EngineError::NoCandidatePool => write!(f, "no candidate pool"),
            EngineError::EngramShape => write!(f, "Engram rows do not match the projection"),
            EngineError::BadIdxSplit => write!(f, "bad TF_DS_IDX_SPLIT"),
            EngineError::ArenaFull => write!(f, "arena block limit reached"),
            EngineError::TriNorm(e) => write!(f, "norm: {e}"),
            EngineError::NoDrafter => write!(f, "no drafter"),
            EngineError::DrafterTooLarge => write!(f, "drafter geometry exceeds its fixed tables"),
            EngineError::BadAbsorb => write!(f, "bad drafter absorb"),
            EngineError::BadDraftPass => write!(f, "bad drafter pass"),
            EngineError::BadSlot => write!(f, "bad stream slot"),
            EngineError::DraftMismatch => write!(f, "draft mismatch"),
            EngineError::BadRound => write!(f, "bad round"),
            EngineError::BadRoundRows => write!(f, "bad round rows"),
            EngineError::RoundMismatch => write!(f, "round mismatch"),
            EngineError::ShortSequence => write!(f, "sequence shorter than the chunk"),
            EngineError::ShortRopeTable => write!(f, "short rope table"),
            EngineError::BadNeighborMode => write!(f, "bad TF_DS_NEIGHBOR_RDMA mode"),
            EngineError::NotFourNodes => write!(f, "TF_DS_NEIGHBOR_RDMA needs four nodes"),
            EngineError::NeighborDisallowsStockRdma => {
                write!(f, "TF_DS_NEIGHBOR_RDMA disallows stock RDMA devices")
            }
            EngineError::NoEngramTables => write!(f, "no Engram tables"),
            EngineError::GraphStateMismatch => write!(f, "graph state mismatch"),
            EngineError::BadChunk => write!(f, "bad prompt chunk"),
            EngineError::BadRoundMs => write!(f, "bad round costs"),
            EngineError::NoTokenMap => write!(f, "no compressed token map"),
            EngineError::BadStreams => write!(f, "bad stream count"),
            EngineError::SettingsDiffer(m) => write!(f, "the ranks' settings differ: {m}"),
            EngineError::NoKernelImages => write!(f, "no CUDA kernel images"),
            EngineError::MissingVisionBias => write!(f, "missing vision routing bias"),
            EngineError::BadVisionBias => write!(f, "bad vision routing bias"),
            EngineError::Config(e) => write!(f, "config: {e}"),
            EngineError::Weights(e) => write!(f, "weights: {e}"),
            EngineError::Checkpoint(e) => write!(f, "checkpoint: {e}"),
            EngineError::RankCache(e) => write!(f, "rank cache: {e}"),
            EngineError::Link(e) => write!(f, "link: {e}"),
            EngineError::Vit(e) => write!(f, "vision tower: {e}"),
            EngineError::Vision(e) => write!(f, "vision: {e}"),
            EngineError::Nccl(e) => write!(f, "NCCL: {e:?}"),
        }
    }
}

impl std::error::Error for EngineError {}

impl From<CudaError> for EngineError {
    fn from(e: CudaError) -> Self {
        EngineError::Cuda(e)
    }
}

impl From<OpsError> for EngineError {
    fn from(e: OpsError) -> Self {
        EngineError::Ops(e)
    }
}

impl From<ExactError> for EngineError {
    fn from(e: ExactError) -> Self {
        EngineError::Exact(e)
    }
}

impl From<MarkovError> for EngineError {
    fn from(e: MarkovError) -> Self {
        EngineError::Markov(e)
    }
}

impl From<PrefillError> for EngineError {
    fn from(e: PrefillError) -> Self {
        EngineError::Prefill(e)
    }
}

impl From<Exl3LinearError> for EngineError {
    fn from(e: Exl3LinearError) -> Self {
        EngineError::Exl3Linear(e)
    }
}

impl From<ExpertsError> for EngineError {
    fn from(e: ExpertsError) -> Self {
        EngineError::Exl3Experts(e)
    }
}

impl From<TopKError> for EngineError {
    fn from(e: TopKError) -> Self {
        EngineError::TopK(e)
    }
}

impl From<TriAttnError> for EngineError {
    fn from(e: TriAttnError) -> Self {
        EngineError::Attn(e)
    }
}

impl From<TriHcError> for EngineError {
    fn from(e: TriHcError) -> Self {
        EngineError::Hc(e)
    }
}

impl From<SplitError> for EngineError {
    fn from(e: SplitError) -> Self {
        EngineError::Split(e)
    }
}

impl From<CublasError> for EngineError {
    fn from(e: CublasError) -> Self {
        EngineError::Cublas(e)
    }
}

impl From<CommError> for EngineError {
    fn from(e: CommError) -> Self {
        EngineError::Comm(e)
    }
}

impl From<EngramIoError> for EngineError {
    fn from(e: EngramIoError) -> Self {
        EngineError::EngramIo(e)
    }
}

impl From<AotError> for EngineError {
    fn from(e: AotError) -> Self {
        EngineError::Aot(e)
    }
}

impl From<std::io::Error> for EngineError {
    fn from(e: std::io::Error) -> Self {
        EngineError::Io(e)
    }
}

impl From<TriNormError> for EngineError {
    fn from(e: TriNormError) -> Self {
        EngineError::TriNorm(e)
    }
}

impl From<tf_config::ConfigError> for EngineError {
    fn from(e: tf_config::ConfigError) -> Self {
        EngineError::Config(e)
    }
}

impl From<WeightsError> for EngineError {
    fn from(e: WeightsError) -> Self {
        EngineError::Weights(e)
    }
}

impl From<CheckpointError> for EngineError {
    fn from(e: CheckpointError) -> Self {
        EngineError::Checkpoint(e)
    }
}

impl From<RankCacheError> for EngineError {
    fn from(e: RankCacheError) -> Self {
        EngineError::RankCache(e)
    }
}

impl From<LinkError> for EngineError {
    fn from(e: LinkError) -> Self {
        EngineError::Link(e)
    }
}

impl From<VitError> for EngineError {
    fn from(e: VitError) -> Self {
        EngineError::Vit(e)
    }
}

impl From<VisionError> for EngineError {
    fn from(e: VisionError) -> Self {
        EngineError::Vision(e)
    }
}

impl From<cuda_nccl::NcclError> for EngineError {
    fn from(e: cuda_nccl::NcclError) -> Self {
        EngineError::Nccl(e)
    }
}
