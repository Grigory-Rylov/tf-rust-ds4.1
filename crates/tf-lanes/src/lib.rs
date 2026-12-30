//! The lane engine's host core: the round loop, streams, drafting, grammar and recall.
//! Mirrors `zig/src/core/lanes/` (the model-agnostic lane engine behind `backend.Backend`).

// Domains.
pub mod draft;
pub mod engine;
pub mod prompt;
pub mod recall;
pub mod rows;

// The crate-root paths the rest of the workspace imports.
pub use engine::allocate;
pub use engine::backend;
pub use engine::cache_modes;
pub use engine::config;
pub use engine::cost_cache;
pub use engine::cost_rule;
pub use engine::depth;
pub use engine::gpu_full;
pub use engine::gpu_rule;
pub use engine::open;
pub use engine::shape;
pub use engine::stream;
pub use engine::table;
pub use engine::windows;
pub use engine::wyhash;
pub use draft::accept;
pub use draft::drafted;
pub use draft::drafter;
pub use draft::events;
pub use draft::fake;
pub use draft::fill;
pub use draft::grammar;
pub use draft::logprob;
pub use draft::novelty;
pub use draft::plan_lanes;
pub use draft::prompt_imprint;
pub use draft::prompt_learn;
pub use draft::proposer;
pub use prompt::prompt_cache;
pub use prompt::prompt_cache_lifetime;
pub use prompt::prompt_cache_policy;
pub use prompt::prompt_cuts;
pub use rows::rows_chain;
pub use rows::rows_file;
pub use rows::rows_image;
pub use rows::rows_read;
pub use rows::rows_store;
pub use rows::rows_verify;
pub use rows::rows_write;
pub use recall::keepalive;
pub use recall::learned_dirs;
pub use recall::learned_disk;
pub use recall::learned_plan;
pub use recall::recall_record;
pub use recall::recall_store;
pub use recall::recorder;
pub use recall::trail;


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

