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
