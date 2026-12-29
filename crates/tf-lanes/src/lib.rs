//! The lane engine's host core: the round loop, streams, drafting, grammar and recall.
//! Mirrors `zig/src/core/lanes/` (the model-agnostic lane engine behind `backend.Backend`).

pub mod accept;
pub mod allocate;
pub mod backend;
pub mod config;
pub mod cost_cache;
pub mod cost_rule;
pub mod depth;
pub mod drafted;
pub mod drafter;
pub mod engine;
pub mod events;
pub mod fake;
pub mod fill;
pub mod gpu_full;
pub mod gpu_rule;
pub mod grammar;
pub mod keepalive;
pub mod learned_disk;
pub mod learned_dirs;
pub mod logprob;
pub mod novelty;
pub mod open;
pub mod plan_lanes;
pub mod proposer;
pub mod recall;
pub mod recall_record;
pub mod recall_store;
pub mod recorder;
pub mod shape;
pub mod stream;
pub mod table;
pub mod trail;
pub mod windows;
pub mod wyhash;
pub mod cache_modes;
pub mod learned_plan;
pub mod prompt_cache;
pub mod prompt_cache_lifetime;
pub mod prompt_cache_policy;
pub mod prompt_cuts;
pub mod prompt_imprint;
pub mod prompt_learn;
pub mod rows_chain;
pub mod rows_file;
pub mod rows_image;
pub mod rows_read;
pub mod rows_store;
pub mod rows_verify;
pub mod rows_write;

/// The keyed host sampler (Zig's `core/lanes/sampling.zig`, ported in `tf-sampling`).
pub mod sampling {
    pub use tf_sampling::lanes::*;
}

/// The crate's single error type: every module error converts into it.
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error(transparent)]
    Accept(#[from] accept::AcceptError),
    #[error(transparent)]
    Backend(#[from] backend::BackendError),
    #[error(transparent)]
    Config(#[from] config::ConfigError),
    #[error(transparent)]
    Drafted(#[from] drafted::DraftedError),
    #[error(transparent)]
    Event(#[from] events::EventError),
    #[error(transparent)]
    Fake(#[from] fake::FakeError),
    #[error(transparent)]
    Grammar(#[from] grammar::GrammarError),
    #[error(transparent)]
    LearnedDirs(#[from] learned_dirs::Error),
    #[error(transparent)]
    PromptImprint(#[from] prompt_imprint::Error),
    #[error(transparent)]
    Proposer(#[from] proposer::ProposerError),
    #[error(transparent)]
    Store(#[from] recall_store::StoreError),
    #[error(transparent)]
    Recorder(#[from] recorder::RecorderError),
    #[error(transparent)]
    Rows(#[from] rows_store::RowsError),
    #[error(transparent)]
    Prepare(#[from] stream::PrepareError),
    #[error(transparent)]
    Stream(#[from] stream::StreamError),
}

