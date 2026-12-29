//! Rust port of TensorFold's keyed host sampler.
//!
//! Mirrors:
//! - `zig/src/core/lanes/sampling.zig` (+ `sampling_selection.zig`)
//! - `zig/src/families/deepseek_v41/serve/sampling.zig`
//!
//! `exp`/`log` go through libm so the float64 rounding matches the Zig and Python engines bit for bit.

pub mod lanes;
pub mod serve;

pub use lanes::{
    by_value_then_id, choose, choose_ordered, greedy, kept, key_base, key_bits, mix, pairwise_sum,
    Penalties, Sampling, SamplingError, Candidate, seed_for, skip_bounds, top_k, uniform,
};
pub use serve::{
    accept, candidate_count, id_of, is_nucleus, key, value_of, Candidates, Pick, Picker, Row,
    MARGIN, NUCLEUS_COUNT,
};
/// The crate's single error type.
pub type EngineError = lanes::SamplingError;

