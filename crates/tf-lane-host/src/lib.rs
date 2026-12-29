//! The lane host: the lane core served to HTTP threads (`core/lane_host.zig`) and the engine API it implements
//! (`engine_api.zig`). The prompt cache (`core/prompt_cache.zig`) lives in `tf-lanes::prompt_cache`.

pub mod engine_api;
pub mod lane_host;
pub mod lane_host_admit;
pub mod lane_host_end;
pub mod lane_host_fill;
pub mod lane_host_learn;
pub mod lane_host_lone;
pub mod lane_host_recall;
pub mod lane_host_rows;
pub mod lane_host_status;

/// The crate's single error type: every module error converts into it.
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error(transparent)]
    Submit(#[from] engine_api::SubmitError),
    #[error(transparent)]
    Learn(#[from] engine_api::LearnError),
    #[error(transparent)]
    Score(#[from] engine_api::ScoreError),
    #[error(transparent)]
    Decide(#[from] engine_api::DecideError),
}

