//! The engine a server drives (`Engine`), and what it serves.
//!
//! Port of `ref/engine_api.zig`. The lane host itself lives in `lane_host.rs`.
//!
//! Deviations from the Zig source:
//! - The Zig `Allocator` parameters are dropped. Values that Zig allocates into a caller-supplied allocator
//!   (`PreparedImage`, `PreparedVideo`, `LearnRequest`, `Decision`, `LearnEvent`, ...) own their storage here.
//! - `Stats.telemetry_json`, `Stats.prefill_widths` and `Stats.prefill_raised` own their data (`Vec<u8>`,
//!   `Vec<u32>`, `Vec<bool>`) instead of borrowing, so `Stats` (and `Event`) carry no lifetime.
//! - `Info` owns its strings and slices (`String`, `Vec<Effort>`), so it needs no lifetime and no leaks.
//! - `Decision` owns its buffers (`Vec`), as Zig's `arena` is dropped.
//! - `LearnRequest`, `Example`, `LearnEvent` and `LearnProgress` own their `Vec`/`String` data, so `VTable`
//!   stays plain function pointers (no higher-ranked lifetime over the request).
//! - Zig's `anyerror` is `BoxError` (`tf_lanes::backend::BoxError`); `Explain` returns `Option<&'static str>`.
//! - `VTable` stores `&'static VTable` in `Engine`; nullable callbacks are `Option<fn(...)>`.
//! - Missing Zig modules are minimal documented stubs below: `keepalive`, `rows_ask` (`ImprintAsk`/`ImprintOp`/
//!   `ImprintDisk`), `tfvideo`, `cache_salt`, `originals`, `prompt_radix`.

use std::ffi::c_void;

use tf_lanes::backend::BoxError;

pub use tf_lanes::sampling::seed_for;
pub use tf_lanes::{cache_modes, grammar, prompt_cache, prompt_imprint, prompt_learn, recall_store};

pub type Id = u64;

/// One request's sampling (Python's exact_sampling.Sampling); a request without one decodes greedily.
pub type Sampling = tf_lanes::sampling::Sampling;

/// One image of a request (`Request.images`): the tower's input and the placeholder rows its output replaces.
pub type Image = tf_lanes::stream::Image;

/// A committed token's log probability under the target's raw distribution, with the best tokens at its position.
pub type LogprobRow = tf_lanes::logprob::Row;

/// A prompt's image for a lane-vision family (`Info.lane_vision`): its span and the family's payload.
pub type LaneImage = tf_lanes::stream::LaneImage;

/// A lane-vision family's image input: the server renders each image part as the placeholder and the family's
/// prepare sizes its span.
pub type LaneVision = tf_lanes::stream::LaneVision;

/// The request's stop strings, checked on the engine's thread after each committed token (the server decodes the tail).
#[derive(Clone, Copy, Debug)]
pub struct Stop {
    pub ctx: *mut c_void,
    pub check: fn(*mut c_void, emitted: &[u32]) -> bool,
}

/// tool_choice "required" or a named function: outside a think block the answer opens a call to an offered tool.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CallGate<'a> {
    /// The token that opens a call, the template text before the name, and the mark that ends the name.
    pub opener: u32,
    pub lead: &'a str,
    pub tail: &'a str,
    /// Offered names (empty: any); the gate completes a name its prefix starts.
    pub names: &'a [&'a str],
    pub think_open: Option<u32>,
    pub think_end: Option<u32>,
}

/// The grammar kind of a `Structure` (Zig's anonymous enum; discriminants match its declaration order).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum StructureKind {
    #[default]
    Json = 0,
    JsonSchema = 1,
    Regex = 2,
    Choice = 3,
    Grammar = 4,
    StructuralTag = 5,
}

/// response_format and the guided_* fields: every token keeps the reply inside this grammar.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Structure<'a> {
    pub kind: StructureKind,
    /// The schema (JSON text), regex, choices (a JSON array), EBNF or structural tag; empty for any JSON object.
    pub text: &'a str,
    /// With thinking on, the grammar starts after this token.
    pub after: Option<u32>,
    /// The server's compiler, which has compiled `text` once already (the engine's compile is then a cache hit).
    pub compiler: Option<*mut grammar::Compiler>,
    /// Tokens the reply never draws while the grammar holds it, unless a row allows nothing else.
    pub ban: &'a [u32],
}

/// A reply to decode. The request and every slice in it stay valid until its `finished` event.
#[derive(Clone, Copy, Debug)]
pub struct Request<'a> {
    pub prompt: &'a [u32],
    /// A lane-vision family's images in order, each span inside the prompt (its positions hold the image token).
    pub lane_images: &'a [LaneImage],
    pub max_tokens: u32,
    pub sampling: Option<Sampling>,
    /// Tokens that end the reply as `stop` (the token is delivered); empty when the request ignores EOS.
    pub eos: &'a [u32],
    pub stop: Option<Stop>,
    /// false: one token a round and no drafts, the serial reference drafted replies must equal.
    pub drafts: bool,
    /// Background work yields to foreground arrivals.
    pub background: bool,
    /// The prompt length its kept states count as (0: its own); a pass prefilling a reply carries that request's.
    pub born: u32,
    /// Prompt prefix lengths worth keeping for a later turn: the rendered history, then shared system blocks.
    pub history_len: u32,
    pub shared_prefixes: &'a [u32],
    /// Where the latest user message's text starts: a state kept before it lets an edit of that turn resume (0: none).
    pub rewind_len: u32,
    /// Where the prompt's prefill chunks start after 0 (Python's PrefillPlan at `Info.prefill_step`); empty: the
    /// engine's own.
    pub chunks: &'a [u32],
    /// Decoded intervals `[start, end)`, sorted, nonempty and strictly separated; an empty list uses prompt arithmetic.
    pub decode_spans: &'a [[u32; 2]],
    /// Most reply tokens inside a think block before the engine writes `think_close` (0: no limit).
    pub think_budget: u32,
    pub think_close: &'a [u32],
    pub think_end: Option<u32>,
    /// The offered tools as JSON text, for drafters that propose a call's structure; empty: no tools.
    pub tools_json: &'a str,
    /// Set only when `Info` says the engine enforces it.
    pub call: Option<CallGate<'a>>,
    pub structure: Option<Structure<'a>>,
    /// Stop a short exact cycle while the think block is open.
    pub loop_guard: bool,
    /// With `loop_guard`, also close the think block after this many 1024-token windows in a row with under 2% new
    /// token 8-grams; 0: exact cycles only.
    pub loop_windows: u32,
    /// The prompt row (the assistant header's last) where routed lessons decide whether they act (None: none acts).
    pub decide: Option<u32>,
    /// The model as shipped: no learned neuron acts on its rows, no prompt state is kept or reused.
    pub untaught: bool,
    /// Logprob rows for each reply token with this many best tokens (0..20), when `Info.logprobs`; None: none.
    pub logprobs: Option<u8>,
    /// Rows for each prompt token after the first, with ranks and this many best tokens, when `Info.prompt_logprobs`.
    pub prompt_logprobs: Option<u8>,
    /// Images whose rows replace placeholder tokens of `prompt`, in order; only when `Info.vision` is set.
    pub images: &'a [Image],
    /// The prompt as the prompt cache matches it (each image's placeholders by its content); empty: `prompt`.
    pub cache_key: &'a [u32],
}

impl Default for Request<'_> {
    fn default() -> Self {
        Self {
            prompt: &[],
            lane_images: &[],
            max_tokens: 0,
            sampling: None,
            eos: &[],
            stop: None,
            drafts: true,
            background: false,
            born: 0,
            history_len: 0,
            shared_prefixes: &[],
            rewind_len: 0,
            chunks: &[],
            decode_spans: &[],
            think_budget: 0,
            think_close: &[],
            think_end: None,
            tools_json: "",
            call: None,
            structure: None,
            loop_guard: false,
            loop_windows: 0,
            decide: None,
            untaught: false,
            logprobs: None,
            prompt_logprobs: None,
            images: &[],
            cache_key: &[],
        }
    }
}

impl<'a> Request<'a> {
    /// The prompt as the prompt cache matches it: an image request's placeholders stand for their images.
    pub fn cache_key(&self) -> &[u32] {
        if !self.cache_key.is_empty() {
            self.cache_key
        } else {
            self.prompt
        }
    }

    /// The prompt length its kept states count as: its own, or for a warm pass the request whose reply it prefills.
    pub fn born_len(&self) -> u32 {
        if self.born > 0 {
            self.born
        } else {
            u32::try_from(self.prompt.len()).expect("prompt length fits in u32")
        }
    }
}

/// An image prepared for the engine's tower (`Vision.prepare`): patches, patch grid, tokens and a content hash.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PreparedImage {
    pub pixels: Vec<f32>,
    pub gh: u32,
    pub gw: u32,
    pub tokens: u32,
    pub hash: u64,
}

/// Image input an engine serves (`Info.vision`): image bytes to tower input, and what a request may hold.
#[derive(Clone, Debug)]
pub struct Vision {
    pub ctx: *mut c_void,
    /// The image's bytes (any format the platform decodes) at most `max_tokens` tokens.
    pub prepare: fn(*mut c_void, bytes: &[u8], max_tokens: u32) -> Result<PreparedImage, BoxError>,
    /// The token the chat template writes once per image, expanded to the image's tokens.
    pub image_token: u32,
    /// The tokens the template wraps an image in (the image token among them): text that spells one stays text.
    pub markers: Vec<u32>,
    /// Tokens the server writes around each image's rows; None: the template's own.
    pub wrap: Option<[u32; 2]>,
    /// Image tokens one request may hold in all, and images.
    pub image_tokens: u32,
    pub max_images: u32,
    /// Video input, when the engine's family reads it.
    pub video: Option<VideoOffer>,
    /// The engine's words for a prepare error the server cannot word (a decoder library it lacks); None: the server's.
    pub explain: Option<fn(&dyn std::error::Error) -> Option<&'static str>>,
}

/// A video's facts as the server's decoder reads them, and its frames on request.
#[derive(Clone, Copy, Debug)]
pub struct VideoSource {
    pub frames: u64,   // the stream's frame count
    pub rate_num: u64, // its average frame rate, num / den
    pub rate_den: u64,
    pub width: u32,
    pub height: u32,
    pub ctx: *mut c_void,
    /// The frames at `indices` (ascending, distinct), each to `sink` in order.
    pub decode: fn(*mut c_void, indices: &[u32], sink: FrameSink) -> Result<(), BoxError>,
}

/// Where a decoded frame goes: RGB rows of `width` * 3 bytes, `stride` bytes apart.
#[derive(Clone, Copy, Debug)]
pub struct FrameSink {
    pub ctx: *mut c_void,
    pub take: fn(
        *mut c_void,
        k: usize,
        rgb: &[u8],
        width: u32,
        height: u32,
        stride: usize,
    ) -> Result<(), BoxError>,
}

/// A video prepared for the tower: each group of frames an image, and each group's time in seconds.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PreparedVideo {
    pub groups: Vec<PreparedImage>,
    pub times: Vec<f64>,
}

/// Video input an engine serves (`Vision.video`): how a decoded video becomes images and how the prompt holds them.
#[derive(Clone, Debug)]
pub struct VideoOffer {
    /// `src` at most `max_tokens` tokens and `max_frames` sampled frames.
    pub prepare: fn(
        *mut c_void,
        src: VideoSource,
        max_tokens: u32,
        max_frames: u32,
    ) -> Result<PreparedVideo, BoxError>,
    /// The token the chat template writes once per video, expanded to its groups.
    pub video_token: u32,
    /// The tokens around each group's image tokens; the group's time follows as text.
    pub group_open: u32,
    pub group_close: u32,
    /// The tokens the template wraps a video in (the video token among them): text that spells one stays text.
    pub markers: Vec<u32>,
    /// Video tokens one request may hold in all, videos, and frames sampled a video.
    pub video_tokens: u32,
    pub max_videos: u32,
    pub max_frames: u32,
}

/// --vision: image and video input's limits (`Open.vision`); `image_tokens_set`: the flag given, over a family default.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VisionOpen {
    pub image_tokens: u32,
    pub image_tokens_set: bool,
    pub max_images: u32,
    pub video_tokens: u32,
    pub max_videos: u32,
    pub max_frames: u32,
}

impl Default for VisionOpen {
    fn default() -> Self {
        Self {
            image_tokens: 4096,
            image_tokens_set: false,
            max_images: 4,
            video_tokens: 16384,
            max_videos: 2,
            max_frames: 256,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Reason {
    #[default]
    Stop,
    Length,
    Cancelled,
    Failed,
}

/// Depths the per-depth draft counts keep (the lane engine's deepest head chain); a deeper draft counts at the last.
#[allow(non_upper_case_globals)]
pub const draft_depths: usize = 16;

/// One depth of a draft head's chains: the rounds whose chain drafted that deep, those that reached the depth (kept
/// every draft above it), and those that kept its draft too.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DraftDepth {
    pub drafted: u32,
    pub reached: u32,
    pub kept: u32,
}

/// What a finished reply's rounds did, for its runtime fields and /metrics.
///
/// `prefill_widths`, `prefill_raised` and `telemetry_json` own their data (Zig borrows slices into the job).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Stats {
    pub rounds: u64,
    pub drafted: u64,
    pub accepted: u64,
    /// The draft head's chains by depth (index 0: the first draft); all zero where the engine does not count them.
    pub depths: [DraftDepth; draft_depths],
    /// The narrowest verify window of the reply's rounds (drafted replies: 2 or more).
    pub min_rows: u32,
    pub prefill_widths: Vec<u32>,
    pub prefill_raised: Vec<bool>,
    /// The loop period that ended or interrupted the think block, if any.
    pub loop_period: Option<u32>,
    /// The dry window's share of new token 8-grams, when the loop guard's novelty signal closed the think block.
    pub loop_novelty: Option<f64>,
    /// Prompt prefill duration measured by the engine host, in seconds.
    pub prefill_seconds: Option<f64>,
    /// The drafter's own counters as a JSON object, or empty.
    pub telemetry_json: Vec<u8>,
}

/// Events a request's sink receives on the engine's thread; borrowed slices live only during the call.
#[derive(Clone, Debug, PartialEq)]
pub enum Event<'a> {
    /// The prompt is in the cache: `cached` of its tokens came from a kept prefix.
    Prefilled(u32),
    /// The next `Tokens` event's logprob rows, one a token (`logprobs` requests); valid only during the call.
    Logprobs(&'a [LogprobRow]),
    /// The prompt's rows, one a prompt token after the first, right after `Prefilled` (`prompt_logprobs` requests).
    PromptLogprobs(&'a [LogprobRow]),
    /// Tokens committed for this request, in order; valid only during the call.
    Tokens(&'a [u32]),
    /// The reply ended; nothing follows. `message` says why a failed reply failed.
    Finished {
        reason: Reason,
        stats: Stats,
        message: &'a str,
    },
}

/// Where a request's events go. Called on the engine's thread: it must return at once and not re-enter the engine.
#[derive(Clone, Copy)]
pub struct Sink {
    pub ctx: *mut c_void,
    pub event: for<'a> fn(*mut c_void, Id, *const Event<'a>),
}

/// A reasoning effort name and the number a family's chat template takes for it (DeepSeek-V4.1's: "medium" -> 62).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Effort {
    pub name: String,
    pub value: i64,
}

/// What the engine serves, fixed once it has loaded.
///
/// Owns its strings and slices (no lifetime); `LaneVision` does not implement `Debug`, so `Info` does not derive it.
#[derive(Clone)]
pub struct Info {
    pub name: String,
    pub lanes: u32,
    /// Prompt plus reply tokens one request may use (0: no limit).
    pub context_window: u32,
    pub context_fitted: bool,
    /// What the engine enforces; the server refuses requests that need more.
    pub call_gates: bool,
    /// The engine observes loop_guard requests in its lane stream.
    pub loop_guard: bool,
    /// The engine enforces a token budget while the think block is open.
    pub thinking_budget: bool,
    pub structures: bool,
    /// Requests may ask for `logprobs` (the engine's lanes give the target's rows).
    pub logprobs: bool,
    /// Requests may ask for `prompt_logprobs` (a prompt pass from 0 that reads every row).
    pub prompt_logprobs: bool,
    /// Prompt rows a prefill chunk at most, for the server's chunk starts (0: the engine cuts prompts itself).
    pub prefill_step: u32,
    /// The live streams' rounds the lane host runs between two steps of a prompt pass (0: a step every turn of its loop,
    /// a round between); none waits while no stream decodes.
    pub fill_rounds: u32,
    /// Admit a batch only while the engine is idle and deliver its first tokens after its prefills: decode rounds
    /// never stall behind another request's prompt pass.
    pub wave_admit: bool,
    /// The engine keeps prompt states between requests, so `prefilled` counts the tokens it restored.
    pub prompt_cache: bool,
    /// The policy the engine runs under, one line (`/health` shows it); empty: none.
    pub policy: String,
    /// A line the server prints once at startup (the engine's memory plan); empty: none.
    pub startup: String,
    /// The reasoning efforts the family's template takes as numbers; empty: the names the template quotes as text.
    pub efforts: Vec<Effort>,
    /// A lane-vision family's image input; None: none (upstream's image input is `vision`).
    pub lane_vision: Option<LaneVision>,
    /// A prompt-only request (max_tokens 0) keeps its end state: the server prefills each reply for the next turn.
    pub warm_turns: bool,
    /// The engine decodes plain whatever a request asks: no drafter loaded, or this chip is faster plain.
    pub plain_only: bool,
    /// The immutable retained-prefix plan applied at startup, not a process memory limit or current cache occupancy.
    pub prompt_cache_plan: Option<PromptCachePlan>,
    /// The engine scores decisions (`score`) and writes no text: the server refuses text requests.
    pub decides: bool,
    /// Decisions may carry pictures (`Decision.pictures`).
    pub pictures: bool,
    /// Image input (--vision); None: text only.
    pub vision: Option<Vision>,
    /// The engine decodes greedily only: the server refuses a request with a temperature before admitting it.
    pub greedy_only: bool,
    /// Whether a request's caches fit beside the running streams' now (None: a free lane does); else it waits in order.
    pub admit: Option<Admit>,
}

impl Default for Info {
    fn default() -> Self {
        Self {
            name: "lanes".to_string(),
            lanes: 1,
            context_window: 0,
            context_fitted: false,
            call_gates: false,
            loop_guard: false,
            thinking_budget: true,
            structures: false,
            logprobs: false,
            prompt_logprobs: false,
            prefill_step: 0,
            fill_rounds: 0,
            wave_admit: false,
            prompt_cache: false,
            policy: String::new(),
            startup: String::new(),
            efforts: Vec::new(),
            lane_vision: None,
            warm_turns: false,
            plain_only: false,
            prompt_cache_plan: None,
            decides: false,
            pictures: false,
            vision: None,
            greedy_only: false,
            admit: None,
        }
    }
}

/// Admission check: whether a request's caches fit beside the running streams now.
#[derive(Clone, Copy)]
pub struct Admit {
    pub ctx: *mut c_void,
    pub fits: fn(*mut c_void, prompt: u32, max_tokens: u32) -> bool,
}

/// Where the prompt cache's retained-prefix budget came from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PromptCacheSource {
    #[default]
    PhysicalFootprint,
    Explicit,
    MetalWorkingSet,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct PromptCachePlan {
    pub source: PromptCacheSource,
    pub budget_bytes: u64,
    pub explicit_budget: bool,
    pub over_cap: Option<bool>,
    pub ram_bytes: Option<u64>,
    pub ready_footprint_bytes: Option<u64>,
    pub cap_bytes: Option<u64>,
    pub room_bytes: Option<u64>,
    pub margin_bytes: Option<u64>,
}

/// A checkpoint family an engine reads: its config `model_type` and weight formats, as gate entries name them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Family {
    pub model_type: String,
    pub formats: Vec<String>,
}

/// The math an NVFP4 checkpoint runs: its own (FP4 rows into NVFP4 layers, FP8 into FP8 ones), or bf16 rows throughout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Precision {
    Checkpoint,
    Full,
}

/// What a server asks of the engine it opens: the checkpoint, and the serve flags an engine reads.
#[derive(Clone, Debug, PartialEq)]
pub struct Open {
    pub dir: String,
    pub model_type: String,
    pub context: Option<i64>,
    pub lanes: u32,
    /// --parallel named a number: an engine whose memory fits fewer streams refuses instead of serving fewer.
    pub lanes_fixed: bool,
    pub drafts: bool,
    /// --drafter: a draft model's directory for families that load one; None: none.
    pub drafter: Option<String>,
    /// --drafter-bits: 4 prepares the drafter's weights in 4 bits; 0 keeps them bf16.
    pub drafter_bits: u8,
    /// --record: each stream's committed rows and tapped features written under this folder, for drafter training.
    pub record: Option<String>,
    pub speed_up: Option<String>,
    pub prompt_cache_gib: Option<f64>,
    pub prompt_cache_over_cap: bool,
    /// --learn: where shared prompt states are kept on disk for later sessions and servers (None: off).
    pub learn: Option<String>,
    /// --learn-min-free-gib: filesystem space kept free before any learned-state write.
    pub learn_min_free_gib: f64,
    /// --learn-gib: what learned states may take on disk, every model and build together.
    pub learn_gib: f64,
    /// --learn-conversations: every kept state written behind to disk too, not only shared cuts (under `learn`).
    pub learn_conversations: bool,
    /// --learn-daily-gib: what learned states may write a day under the root, every model together.
    pub learn_daily_gib: f64,
    /// --slide: Sliding Weights learns into the served weights, live (off: learn requests are refused).
    pub slide: bool,
    /// --recall: the server attaches Recall's record once the engine loads; an engine that reads none refuses first.
    pub recall: bool,
    /// --device and --segments (CUDA); None: the backend's environment fallback, then its default.
    pub device: Option<u32>,
    pub segments: Option<u32>,
    /// --precision (CUDA): an NVFP4 checkpoint's math; None: the family's default.
    pub precision: Option<Precision>,
    /// --mtp-drafts and --mtp-confidence; None: the engine's defaults.
    pub mtp_drafts: Option<u32>,
    pub mtp_confidence: Option<f64>,
    /// Kept prompt entries (--checkpoint-slots); None: the engine's plan.
    pub keep: Option<i64>,
    /// Tensor parallelism: this process is `rank` of `tp`; rank 0 listens on `master`:`master_port` for the others.
    pub tp: u32,
    pub rank: u32,
    pub master: String,
    pub master_port: u16,
    /// --policy: the engine's policy as `key=value,...`; empty: its defaults.
    pub policy: String,
    /// --vision: load the checkpoint's image tower (None: text only; an engine without one refuses).
    pub vision: Option<VisionOpen>,
}

impl Default for Open {
    fn default() -> Self {
        Self {
            dir: String::new(),
            model_type: String::new(),
            context: None,
            lanes: 8,
            lanes_fixed: false,
            drafts: true,
            drafter: None,
            drafter_bits: 4,
            record: None,
            speed_up: None,
            prompt_cache_gib: None,
            prompt_cache_over_cap: false,
            learn: None,
            learn_min_free_gib: 4.0,
            learn_gib: 32.0,
            learn_conversations: false,
            learn_daily_gib: 32.0,
            slide: false,
            recall: false,
            device: None,
            segments: None,
            precision: None,
            mtp_drafts: None,
            mtp_confidence: None,
            keep: None,
            tp: 1,
            rank: 0,
            master: String::new(),
            master_port: 29551,
            policy: String::new(),
            vision: None,
        }
    }
}

/// A packed decision: a trunk (pictures expand at `at`), a branch a question, and each branch's labels (`counts`).
///
/// Owns its buffers (Zig borrows them from the request's arena).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Decision {
    pub trunk: Vec<u32>,
    pub at: usize,
    /// Data URLs, in prompt order.
    pub pictures: Vec<String>,
    pub branches: Vec<Vec<u32>>,
    pub counts: Vec<usize>,
    pub labels: Vec<u32>,
    pub logits: Vec<f64>,
    /// out: the trunk's tokens with its pictures expanded, plus every branch's.
    pub read: usize,
    /// out: why the engine refused (`DecideError::Refused`).
    pub problem: String,
}

/// An opened engine; `close` stops its thread and frees its backend.
#[derive(Clone, Copy)]
pub struct Opened {
    pub engine: Engine,
    pub close: fn(*mut c_void),
    pub ctx: *mut c_void,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Memory {
    pub active: u64,
    pub cache: u64,
    pub peak: u64,
    pub pinned: u64,
    pub limit: Option<u64>,
}

/// A backend's words for its own refusals (a request it cannot serve); None: the error's name.
#[derive(Clone, Copy)]
pub struct Explain {
    pub ctx: Option<*mut c_void>,
    pub text: fn(Option<*mut c_void>, &dyn std::error::Error) -> Option<&'static str>,
}

/// A backend's own memory counts for LaneHost; read from HTTP threads, so it must not touch the GPU.
#[derive(Clone, Copy)]
pub struct MemorySource {
    pub ctx: Option<*mut c_void>,
    pub read: fn(Option<*mut c_void>, reset_peak: bool) -> Option<Memory>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Status {
    /// Requests in prefill or decode, and those waiting for a lane.
    pub running: u32,
    pub waiting: u32,
    pub decode_tokens_per_second: f64,
    pub prefill_tokens_per_second: f64,
    /// Requests that gave a lane up to a later one; None when the engine does not count them.
    pub preemptions: Option<u64>,
    pub warming: bool,
    /// Live streams written to the caller's buffer: tokens each holds.
    pub streams: usize,
    /// Generated tokens held by live streams, excluding their prompts.
    pub generation_tokens: u64,
    /// Filling prompts' total tokens and those still to prefill (None: no prompt is going in).
    pub fill_prompt_tokens: Option<u32>,
    pub fill_tokens_left: Option<u32>,
    /// A prompt pass is running whose backend reports no `fill_at`: the totals stay None rather than guessed.
    pub fill_unknown: bool,
    /// Changes whenever the filling set does: a reader pairs its drain samples with one fill.
    pub fill_run: u64,
}

/// The backend's lifetime counters and phase timings (`/stats` and `/metrics`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EngineStats {
    pub rounds: u64,
    pub rows: u64,
    pub forward_ns: u64,
    pub send_ns: u64,
    pub logits_ns: u64,
    pub sample_ns: u64,
    pub draft_passes: u64,
    pub draft_streams: u64,
    pub draft_pass_ns: u64,
    pub prefills: u64,
    pub prefill_ns: u64,
    pub phase_rounds: u64,
    pub prefill_phase_rounds: u64,
    pub round_phases: [f64; tf_lanes::backend::PHASE_COUNT],
    pub prefill_phases: [f64; tf_lanes::backend::PHASE_COUNT],
}

impl From<tf_lanes::backend::EngineStats> for EngineStats {
    fn from(s: tf_lanes::backend::EngineStats) -> EngineStats {
        let mut out = EngineStats {
            rounds: s.rounds,
            rows: s.rows,
            forward_ns: s.forward_ns,
            send_ns: s.send_ns,
            logits_ns: s.logits_ns,
            sample_ns: s.sample_ns,
            draft_passes: s.draft_passes,
            draft_streams: s.draft_streams,
            draft_pass_ns: s.draft_pass_ns,
            prefills: s.prefills,
            prefill_ns: s.prefill_ns,
            phase_rounds: s.phase_rounds,
            prefill_phase_rounds: s.prefill_phase_rounds,
            ..Default::default()
        };
        for (dst, src) in out.round_phases.iter_mut().zip(s.round_phases.iter()) {
            *dst = *src;
        }
        for (dst, src) in out.prefill_phases.iter_mut().zip(s.prefill_phases.iter()) {
            *dst = *src;
        }
        out
    }
}

/// What a reply refused or ended for `Stale` says, a submit's error and a queued job's failure alike.
#[allow(non_upper_case_globals)]
pub const stale_message: &str = "a Living Weights delete could not be put back on the device: send the delete again to retry it, or restart the server";

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum SubmitError {
    #[error("engine closed")]
    Closed,
    #[error("engine busy")]
    Busy,
    #[error("invalid decoded spans")]
    InvalidSpans,
    /// A learner's put-back has not reached the device.
    #[error("{stale_message}")]
    Stale,
}

/// A worked example for the learner: token ids, the answer from `start`; `decide`: its assistant header's last row.
///
/// `subject`: the row of its last token; `value`: the row before its answer's value (0: none).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Example {
    pub ids: Vec<u32>,
    pub start: u32,
    pub decide: u32,
    pub subject: u32,
    pub value: u32,
}

/// One fact's lesson (Sliding Weights): answers, held-out answers, near misses, and prompts that must not move.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LearnRequest {
    pub train: Vec<Example>,
    /// The facts' answers with thinking on, learned beside `train` (one of each a step).
    pub think: Vec<Example>,
    pub held: Vec<Example>,
    pub near: Vec<Example>,
    /// Answers of every kind this lesson's change must leave as they are.
    pub keep: Vec<Example>,
    /// More wordings of the fact's questions, for its router (prompts only).
    pub asked: Vec<Example>,
    /// Questions it must not answer, for its router (prompts only).
    pub unasked: Vec<Example>,
    /// Questions the last lesson took, with the answers they had (a reroute's).
    pub kept: Vec<Example>,
    /// Instead take the last lesson's change back, as if it never ran.
    pub undo: bool,
    /// Bounded steps this time at most.
    pub steps: u32,
    /// More steps on the last lesson's rows, which are not captured again.
    pub more: bool,
    /// The last lesson's router fitted again with `unasked` among what it must not take.
    pub reroute: bool,
    /// The last lesson taken out whole.
    pub drop: bool,
    /// Every kept lesson written beside the model's shards, each with its router.
    pub save: bool,
    /// Instead zero these neurons of facts a newer fact replaces.
    pub retire: Vec<Neuron>,
    /// Instead put back the neurons the last retire zeroed (the newer fact was not learned).
    pub unretire: bool,
    /// Instead zero these neurons' input weights (a fact deleted on request), kept to put back.
    pub forget: Vec<Neuron>,
    /// Instead put back, bit for bit, what the last forget changed (a kept fact did not come back).
    pub unforget: bool,
}

impl Default for LearnRequest {
    fn default() -> Self {
        Self {
            train: Vec::new(),
            think: Vec::new(),
            held: Vec::new(),
            near: Vec::new(),
            keep: Vec::new(),
            asked: Vec::new(),
            unasked: Vec::new(),
            kept: Vec::new(),
            undo: false,
            steps: 60,
            more: false,
            reroute: false,
            drop: false,
            save: false,
            retire: Vec::new(),
            unretire: false,
            forget: Vec::new(),
            unforget: false,
        }
    }
}

/// A neuron a pocket lesson placed (Sliding Weights): its layer, its index in that layer's pocket, the row it keys on.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Neuron {
    pub layer: u16,
    pub neuron: u16,
    pub key: NeuronKey,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NeuronKey {
    #[default]
    Reply,
    Subject,
    Value,
}

/// A pocket lesson's stage, as it runs: its rows read, its neurons fitted, their outputs, its held-out answers judged.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LearnPhase {
    #[default]
    Reading,
    Fitting,
    Values,
    Checking,
}

/// Where a pocket lesson stands: its unit `at` of `of` (0: unknown), its outputs' loss, its neurons once placed.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct LearnProgress {
    pub phase: LearnPhase,
    pub at: u32,
    pub of: u32,
    pub loss: f32,
    pub neurons: Vec<Neuron>,
}

/// A lesson's outcome in order, ending with `Done` (a message says why it failed).
#[derive(Clone, Debug, PartialEq)]
pub enum LearnEvent {
    /// `neurons`: a pocket's.
    Learned {
        recalled: bool,
        steps: u32,
        loss: f32,
        neurons: Vec<Neuron>,
    },
    Progress(LearnProgress),
    Done { message: String },
}

/// Where a learn request's events go; called on the engine's thread, so it must return at once.
#[derive(Clone, Copy)]
pub struct LearnSink {
    pub ctx: *mut c_void,
    pub event: fn(*mut c_void, *const LearnEvent),
}

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum LearnError {
    #[error("engine closed")]
    Closed,
    #[error("engine busy")]
    Busy,
    #[error("learning unsupported")]
    Unsupported,
}


/// One learner step's outcome.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Step {
    pub done: bool,
    /// Weights moved (kept prompt states are then dropped).
    pub changed: bool,
    /// The device lacks a put-back the learner holds, so replies are refused until a later step clears it.
    pub stale: bool,
}

/// A family's learner, which LaneHost steps one bounded unit at a time while no stream decodes.
#[derive(Clone, Copy)]
pub struct Learner {
    pub ctx: *mut c_void,
    /// Start a job; its events, `Done` last, go to `sink` from later steps.
    pub begin: fn(*mut c_void, request: *const LearnRequest, sink: LearnSink) -> Result<(), BoxError>,
    /// One unit of the job: `changed` when weights moved, `done` when it ended.
    pub step: fn(*mut c_void) -> Step,
    /// End the open job now; it still sends `Done`, with the reason.
    pub abort: fn(*mut c_void),
}

/// The engine's queue as a keepalive target, or None when the backend is not Metal.
#[derive(Clone, Copy)]
pub struct Engine {
    pub ctx: *mut c_void,
    pub vtable: &'static VTable,
}

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoreError {
    #[error("score failed")]
    Failed,
    #[error("scoring unsupported")]
    Unsupported,
}


#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum DecideError {
    #[error("decision failed")]
    Failed,
    #[error("decision refused")]
    Refused,
    #[error("decisions unsupported")]
    Unsupported,
}


impl Engine {
    pub fn info(self) -> Info {
        (self.vtable.info)(self.ctx)
    }

    pub fn submit(
        self,
        id: Id,
        request: *const Request<'_>,
        sink: Sink,
    ) -> Result<(), SubmitError> {
        // SAFETY: the caller keeps `request` valid for the call (as in Zig); only `decode_spans` is read here.
        let spans = unsafe { (*request).decode_spans };
        cache_modes::validate(spans).map_err(|_| SubmitError::InvalidSpans)?;
        (self.vtable.submit)(self.ctx, id, request, sink)
    }

    /// Ends a request between rounds; its `Finished` (Cancelled) still arrives. Unknown ids are ignored.
    pub fn cancel(self, id: Id) {
        (self.vtable.cancel)(self.ctx, id);
    }

    pub fn status(self, out: *mut Status, stream_tokens: &mut [u32]) {
        (self.vtable.status)(self.ctx, out, stream_tokens);
    }

    /// Lifetime counters and phase timings for the status routes.
    pub fn stats(self) -> EngineStats {
        (self.vtable.stats)(self.ctx)
    }

    /// Device memory in bytes, the peak since the last reset; None when the backend keeps no count.
    pub fn memory(self, reset_peak: bool) -> Option<Memory> {
        (self.vtable.memory)(self.ctx, reset_peak)
    }

    /// The engine's queue as a keepalive target, or None when the backend is not Metal.
    pub fn keepalive_target(self) -> Option<keepalive::Target> {
        let f = self.vtable.keepalive?;
        f(self.ctx)
    }

    /// Hands the engine Recall's record; false when it drafts from none (its own copies only).
    pub fn attach_recall(self, store: *mut recall_store::Store) -> bool {
        let Some(f) = self.vtable.recall else {
            return false;
        };
        f(self.ctx, store);
        true
    }

    /// Queues `ask` for the engine thread; false when the engine answers none (its `done` never comes).
    pub fn imprint_ask(self, ask: *mut ImprintAsk) -> bool {
        match self.vtable.imprint {
            Some(f) => f(self.ctx, ask),
            None => false,
        }
    }

    /// Finishes the engine's disk writes before the process ends; a no-op where it keeps none.
    pub fn drain(self) {
        if let Some(f) = self.vtable.drain {
            f(self.ctx);
        }
    }

    /// The decision hook, or `Unsupported` when this engine does not score.
    pub fn score(
        self,
        prompt: &[u32],
        labels: &[u32],
        logits: &mut [f64],
        mass: bool,
    ) -> Result<f64, ScoreError> {
        let f = self.vtable.score.ok_or(ScoreError::Unsupported)?;
        f(self.ctx, prompt, labels, logits, mass)
    }

    pub fn decide(self, d: *mut Decision) -> Result<(), DecideError> {
        let f = self.vtable.decide.ok_or(DecideError::Unsupported)?;
        f(self.ctx, d)
    }

    /// The Sliding Weights hook, or `Unsupported` when this engine does not learn.
    pub fn learn(self, request: *const LearnRequest, sink: LearnSink) -> Result<(), LearnError> {
        let f = self.vtable.learn.ok_or(LearnError::Unsupported)?;
        f(self.ctx, request, sink)
    }
}

/// The vtable of an engine: plain function pointers, `Option<fn>` for nullable callbacks.
pub struct VTable {
    pub info: fn(*mut c_void) -> Info,
    pub submit: for<'a> fn(*mut c_void, Id, *const Request<'a>, Sink) -> Result<(), SubmitError>,
    /// Ends a request between rounds; its `Finished` (Cancelled) still arrives. Unknown ids are ignored.
    pub cancel: fn(*mut c_void, Id),
    pub status: fn(*mut c_void, *mut Status, &mut [u32]),
    /// Lifetime counters and phase timings for the status routes.
    pub stats: fn(*mut c_void) -> EngineStats,
    /// Device memory in bytes, the peak since the last reset; None when the backend keeps no count.
    pub memory: fn(*mut c_void, bool) -> Option<Memory>,
    /// The engine's queue as a keepalive target, or None when the backend is not Metal.
    pub keepalive: Option<fn(*mut c_void) -> Option<keepalive::Target>>,
    /// One logit per label at the row after `prompt`, and the vocabulary logsumexp when `mass` (else 0).
    pub score: Option<fn(*mut c_void, &[u32], &[u32], &mut [f64], bool) -> Result<f64, ScoreError>>,
    /// Each branch's label logits at its last row after the decision's shared trunk.
    pub decide: Option<fn(*mut c_void, *mut Decision) -> Result<(), DecideError>>,
    /// Queue `request` for the family's learner; it stays valid until `done`. None: this engine does not learn.
    pub learn: Option<fn(*mut c_void, *const LearnRequest, LearnSink) -> Result<(), LearnError>>,
    /// Recall's record for every later request's drafts and writes, before any request (None: no record read).
    pub recall: Option<fn(*mut c_void, *mut recall_store::Store)>,
    /// Queue a question about kept states for the engine thread (it stays valid until `done`); false: refused.
    pub imprint: Option<fn(*mut c_void, *mut ImprintAsk) -> bool>,
    /// A planned stop's first half: no more work, disk writes finished under a deadline, the engine thread joined.
    pub drain: Option<fn(*mut c_void)>,
}

/// A backend's own driver for a lone greedy stream (the GPU round), which LaneHost runs while the stream is alone.
#[derive(Clone, Copy)]
pub struct Lone {
    pub ctx: *mut c_void,
    pub sampled: bool,    // it drives sampled streams too
    pub logprobs: bool,   // it gives each token its logprob row too
    pub structures: bool, // it masks each window's rows by the stream's grammar too
    /// Thinking budgets above this and loop guards: it hands the stream over before a forced close (0: never).
    pub min_budget: u32,
    /// It takes the lane core's stream back between rounds (`LoneHooks.resumed`); else only opens.
    pub resumes: bool,
    /// Prefills (or resumes) `s` and decodes it until it finishes (false) or `hooks.yield` hands it to the lane core.
    pub run: fn(
        *mut c_void,
        s: *mut tf_lanes::stream::Stream,
        hooks: LoneHooks,
    ) -> Result<bool, BoxError>,
}

/// What a lone driver tells the host between rounds: tokens landed; and asks: hand the stream over now?
#[derive(Clone, Copy)]
pub struct LoneHooks {
    pub ctx: *mut c_void,
    pub committed: fn(*mut c_void),
    pub r#yield: fn(*mut c_void) -> bool,
    /// The stream comes from the lane core between rounds: no prompt pass, its drafts the core's.
    pub resumed: bool,
}

/// A question about a conversation's kept states, in RAM and on disk (`rows_ask.Ask`).
pub type ImprintAsk = rows_ask::Ask;
pub type ImprintOp = rows_ask::Op;
pub type ImprintDisk = rows_ask::Disk;

/// The idle keepalive's ticker and target contract (`ref/keepalive.zig`).
pub mod keepalive {
    pub use tf_lanes::keepalive::{Keepalive, Target};
}

/// The Mac app's questions about a conversation's kept states (/v1/imprint), answered on the engine thread.
///
/// Port of `ref/rows_ask.zig`.
pub mod rows_ask {
    use std::sync::atomic::{AtomicBool, Ordering};

    use super::prompt_cache;
    use tf_lanes::rows_store;

    /// The operation an ask performs.
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub enum Op {
        #[default]
        Where,
        Load,
        Forget,
    }

    /// Which of a request's keys the host's cache lookups pass: its chunk starts, its decoded spans.
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Keys {
        pub starts: bool,
        pub spans: bool,
    }

    impl Default for Keys {
        fn default() -> Self {
            Self {
                starts: true,
                spans: true,
            }
        }
    }

    impl From<bool> for Keys {
        fn from(spans: bool) -> Self {
            Self { starts: true, spans }
        }
    }

    /// Compatibility shape for the lane host's call site (`AnswerOpts { spans }`).
    #[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
    pub struct AnswerOpts {
        pub spans: bool,
    }

    impl From<AnswerOpts> for Keys {
        fn from(opts: AnswerOpts) -> Self {
            Self {
                starts: true,
                spans: opts.spans,
            }
        }
    }

    /// One question: a rendered conversation (its tokens, chunk starts and decoded spans), and the answer once `done`.
    #[derive(Default)]
    pub struct Ask {
        pub op: Op,
        pub prompt: Vec<u32>,
        pub starts: Vec<u32>,
        pub spans: Vec<[u32; 2]>,
        pub out: rows_store::read::Resume,
        /// load: the tokens a disk read brought into RAM (0: none was needed, or it did not pay).
        pub loaded: u32,
        pub load_seconds: f64,
        /// forget: bytes removed from disk.
        pub freed: u64,
        /// The engine keeps conversation states on disk.
        pub disk: bool,
        pub done: AtomicBool,
    }

    impl Ask {
        /// The engine thread's answer from its kept states (`store` None: it keeps none), keyed as its lookups are.
        pub fn answer<K: Into<Keys>>(&mut self, store: Option<*mut prompt_cache::Store>, keys: K) {
            let keys = keys.into();
            self.done.store(true, Ordering::Release);
            let Some(s_ptr) = store else {
                return;
            };
            // SAFETY: the engine thread owns the cache while the ask is answered.
            let s = unsafe { &mut *s_ptr };
            self.disk = s.disk.is_some();
            let prompt: &[u32] = &self.prompt;
            let starts: &[u32] = if keys.starts { &self.starts } else { &[] };
            let spans: &[[u32; 2]] = if keys.spans { &self.spans } else { &[] };
            match self.op {
                Op::Where => {}
                Op::Load => {
                    let have = s.find(prompt, starts, spans);
                    let t0 = rows_store::write::now_ns();
                    let got = rows_store::read::recall(
                        s,
                        prompt,
                        prompt.len() as u32,
                        starts,
                        spans,
                        have,
                    );
                    if let Some(g) = got {
                        if got != have {
                            // SAFETY: `g` is the live entry pointer returned by recall.
                            self.loaded = unsafe { (*g).at };
                            self.load_seconds =
                                (rows_store::write::now_ns() - t0) as f64 / 1e9;
                        }
                    }
                }
                Op::Forget => {
                    if let Some(r) = s.disk {
                        // SAFETY: `s.disk` is a live rows store owned by the cache.
                        self.freed = unsafe { (*r).forget_all() };
                    }
                }
            }
            self.out = rows_store::read::resumable(s, prompt, starts, spans);
        }

        /// The answer within `ms` milliseconds (false: none came).
        pub fn wait(&self, ms: u32) -> bool {
            let mut waited: u32 = 0;
            while !self.done.load(Ordering::Acquire) {
                if waited >= ms {
                    return false;
                }
                std::thread::sleep(std::time::Duration::from_millis(2));
                waited = waited.saturating_add(2);
            }
            true
        }
    }

    /// A host's side of disk states: the asks waiting for its engine thread, and when the engine last went quiet.
    #[derive(Default)]
    pub struct Disk {
        pub asks: Vec<*mut Ask>,
        /// The host's admissions when the writer last looked: a new one restarts the quiet.
        pub seen: u64,
        pub since: Option<i64>,
    }

    impl Disk {
        /// The quiet after the last admission before the first write: a client's next turn often comes sooner.
        pub const QUIET_NS: i64 = 150 * 1_000_000;

        /// Queue `a` (the host's lock held).
        pub fn push(&mut self, a: *mut Ask) -> bool {
            self.asks.push(a);
            true
        }

        /// The queued asks, taken (the host's lock held); the caller owns the returned list.
        pub fn take(&mut self) -> Vec<*mut Ask> {
            if self.asks.is_empty() {
                return Vec::new();
            }
            let list = self.asks.clone();
            self.asks.clear();
            list
        }

        /// Whether the writer may run now: no admission since `QUIET_NS` ago (`admissions`: the host's count so far).
        pub fn quiet(&mut self, admissions: u64, now_ns: i64) -> bool {
            if self.seen != admissions || self.since.is_none() {
                self.seen = admissions;
                self.since = Some(now_ns);
                return false;
            }
            match self.since {
                Some(since) => now_ns.saturating_sub(since) >= Self::QUIET_NS,
                None => false,
            }
        }

        /// Asks left when the engine stops, answered as having no states; the list freed.
        pub fn close(&mut self) {
            let asks = std::mem::take(&mut self.asks);
            for a in asks {
                // SAFETY: the caller keeps each queued Ask alive until its `done` runs (as in Zig).
                unsafe { (*a).answer(None, Keys::default()) };
            }
        }
    }
}

/// A model folder's original files kept before --slide first teaches it, its hold and its rollback.
///
/// Stub: `ref/originals.zig` is missing from the reference tree; not ported.
pub mod originals {}

/// A video's input for `tfvideo` requests.
///
/// Stub: `ref/tfvideo.zig` is missing from the reference tree; not ported.
pub mod tfvideo {}

/// A salted request's cache key.
///
/// Stub: `ref/cache_salt.zig` is missing from the reference tree; not ported.
pub mod cache_salt {}

/// Exact prompt reuse between requests over a paged cache of the backend's own KV pages.
///
/// Stub: `ref/prompt_radix.zig` is missing from the reference tree; the paged store is not ported.
pub mod prompt_radix {}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::RefCell;
    use std::ptr;
    use std::rc::Rc;

    #[derive(Default)]
    struct Fake {
        submitted: Vec<Id>,
        cancelled: Vec<Id>,
        recalled: bool,
        imprinted: bool,
        drained: bool,
        learned: bool,
        event_seen: bool,
    }

    fn fake_info(_ctx: *mut c_void) -> Info {
        Info {
            name: "fake".to_string(),
            lanes: 2,
            ..Info::default()
        }
    }

    fn fake_submit(
        ctx: *mut c_void,
        id: Id,
        _request: *const Request<'_>,
        _sink: Sink,
    ) -> Result<(), SubmitError> {
        // SAFETY: tests pass a `*mut Fake` as ctx.
        unsafe { (*(ctx as *mut Fake)).submitted.push(id) };
        Ok(())
    }

    fn fake_cancel(ctx: *mut c_void, id: Id) {
        // SAFETY: tests pass a `*mut Fake` as ctx.
        unsafe { (*(ctx as *mut Fake)).cancelled.push(id) };
    }

    fn fake_status(_ctx: *mut c_void, out: *mut Status, stream_tokens: &mut [u32]) {
        // SAFETY: tests pass a valid `*mut Status`.
        unsafe { (*out).running = 3 };
        if let Some(first) = stream_tokens.first_mut() {
            *first = 7;
        }
    }

    fn fake_stats(_ctx: *mut c_void) -> EngineStats {
        EngineStats {
            rounds: 5,
            rows: 12,
            ..EngineStats::default()
        }
    }

    fn fake_memory(_ctx: *mut c_void, _reset_peak: bool) -> Option<Memory> {
        Some(Memory {
            active: 10,
            ..Memory::default()
        })
    }

    fn fake_keepalive(ctx: *mut c_void) -> Option<keepalive::Target> {
        Some(keepalive::Target {
            ctx,
            tick: |_| {},
        })
    }

    fn fake_score(
        _ctx: *mut c_void,
        _prompt: &[u32],
        labels: &[u32],
        logits: &mut [f64],
        mass: bool,
    ) -> Result<f64, ScoreError> {
        for (i, logit) in logits.iter_mut().enumerate() {
            *logit = i as f64;
        }
        Ok(if mass { labels.len() as f64 } else { 0.0 })
    }

    fn fake_decide(_ctx: *mut c_void, d: *mut Decision) -> Result<(), DecideError> {
        // SAFETY: tests pass a valid `*mut Decision`.
        unsafe {
            (*d).read = 5;
            (*d).problem = "ok".to_string();
        }
        Ok(())
    }

    fn fake_learn(
        ctx: *mut c_void,
        _request: *const LearnRequest,
        sink: LearnSink,
    ) -> Result<(), LearnError> {
        // SAFETY: tests pass a `*mut Fake` as ctx.
        unsafe { (*(ctx as *mut Fake)).learned = true };
        let event = LearnEvent::Done {
            message: "done".to_string(),
        };
        (sink.event)(sink.ctx, &event);
        Ok(())
    }

    fn fake_recall(ctx: *mut c_void, _store: *mut recall_store::Store) {
        // SAFETY: tests pass a `*mut Fake` as ctx.
        unsafe { (*(ctx as *mut Fake)).recalled = true };
    }

    fn fake_imprint(ctx: *mut c_void, _ask: *mut ImprintAsk) -> bool {
        // SAFETY: tests pass a `*mut Fake` as ctx.
        unsafe { (*(ctx as *mut Fake)).imprinted = true };
        true
    }

    fn fake_drain(ctx: *mut c_void) {
        // SAFETY: tests pass a `*mut Fake` as ctx.
        unsafe { (*(ctx as *mut Fake)).drained = true };
    }

    fn fake_event(ctx: *mut c_void, _id: Id, event: *const Event<'_>) {
        let is_done = matches!(
            // SAFETY: tests pass a `*mut Fake` as ctx and a valid event.
            unsafe { &*event },
            Event::Finished { .. }
        );
        if is_done {
            // SAFETY: tests pass a `*mut Fake` as ctx.
            unsafe { (*(ctx as *mut Fake)).event_seen = true };
        }
    }

    static FULL_VTABLE: VTable = VTable {
        info: fake_info,
        submit: fake_submit,
        cancel: fake_cancel,
        status: fake_status,
        stats: fake_stats,
        memory: fake_memory,
        keepalive: Some(fake_keepalive),
        score: Some(fake_score),
        decide: Some(fake_decide),
        learn: Some(fake_learn),
        recall: Some(fake_recall),
        imprint: Some(fake_imprint),
        drain: Some(fake_drain),
    };

    static BARE_VTABLE: VTable = VTable {
        info: fake_info,
        submit: fake_submit,
        cancel: fake_cancel,
        status: fake_status,
        stats: fake_stats,
        memory: fake_memory,
        keepalive: None,
        score: None,
        decide: None,
        learn: None,
        recall: None,
        imprint: None,
        drain: None,
    };

    fn sink() -> Sink {
        Sink {
            ctx: ptr::null_mut(),
            event: fake_event,
        }
    }

    #[test]
    fn request_cache_key_and_born_len_fall_back_to_prompt() {
        let prompt = [1u32, 2, 3];
        let r = Request {
            prompt: &prompt,
            ..Request::default()
        };
        assert!(r.drafts);
        assert_eq!(r.cache_key(), &prompt);
        assert_eq!(r.born_len(), 3);

        let key = [9u32, 8];
        let r = Request {
            prompt: &prompt,
            cache_key: &key,
            born: 7,
            ..Request::default()
        };
        assert_eq!(r.cache_key(), &key);
        assert_eq!(r.born_len(), 7);
    }

    #[test]
    fn structure_kind_discriminants_and_defaults() {
        let s = Structure::default();
        assert_eq!(s.kind, StructureKind::Json);
        assert_eq!(s.text, "");
        assert_eq!(s.after, None);
        assert!(s.compiler.is_none());
        assert!(s.ban.is_empty());

        assert_eq!(StructureKind::Json as u8, 0);
        assert_eq!(StructureKind::JsonSchema as u8, 1);
        assert_eq!(StructureKind::Regex as u8, 2);
        assert_eq!(StructureKind::Choice as u8, 3);
        assert_eq!(StructureKind::Grammar as u8, 4);
        assert_eq!(StructureKind::StructuralTag as u8, 5);
    }

    #[test]
    fn engine_wrappers_forward_to_vtable() {
        let mut fake = Fake::default();
        let ctx = &mut fake as *mut Fake as *mut c_void;
        let engine = Engine {
            ctx,
            vtable: &FULL_VTABLE,
        };

        let info = engine.info();
        assert_eq!(info.name, "fake");
        assert_eq!(info.lanes, 2);
        assert!(info.thinking_budget);

        let request = Request::default();
        engine
            .submit(4, &request, sink())
            .expect("valid empty spans submit");
        assert_eq!(fake.submitted, vec![4]);

        engine.cancel(5);
        assert_eq!(fake.cancelled, vec![5]);

        let mut status = Status::default();
        let mut tokens = [0u32; 2];
        engine.status(&mut status, &mut tokens);
        assert_eq!(status.running, 3);
        assert_eq!(tokens, [7, 0]);

        assert_eq!(
            engine.memory(true),
            Some(Memory {
                active: 10,
                ..Memory::default()
            })
        );

        assert_eq!(
            engine.keepalive_target().map(|t| t.ctx),
            Some(ctx)
        );

        assert!(engine.attach_recall(ptr::null_mut()));
        assert!(fake.recalled);

        assert!(engine.imprint_ask(ptr::null_mut()));
        assert!(fake.imprinted);

        let mut logits = [0.0f64; 2];
        let mass = engine.score(&[1], &[2, 3], &mut logits, true).unwrap();
        assert_eq!(mass, 2.0);
        assert_eq!(logits, [0.0, 1.0]);

        let mut decision = Decision::default();
        engine.decide(&mut decision).expect("decide");
        assert_eq!(decision.read, 5);
        assert_eq!(decision.problem, "ok");

        let event_seen = Rc::new(RefCell::new(false));
        let event_seen_sink = Rc::clone(&event_seen);
        struct SinkCtx(Rc<RefCell<bool>>);
        fn record(ctx: *mut c_void, event: *const LearnEvent) {
            // SAFETY: `SinkCtx` lives for the duration of the learn call.
            let holder = unsafe { &*(ctx as *const SinkCtx) };
            if matches!(unsafe { &*event }, LearnEvent::Done { .. }) {
                *holder.0.borrow_mut() = true;
            }
        }
        let holder = SinkCtx(event_seen_sink);
        let learn_sink = LearnSink {
            ctx: &holder as *const SinkCtx as *mut c_void,
            event: record,
        };
        engine
            .learn(&LearnRequest::default(), learn_sink)
            .expect("learn");
        assert!(fake.learned);
        assert!(*event_seen.borrow());

        engine.drain();
        assert!(fake.drained);
    }

    #[test]
    fn engine_rejects_invalid_decode_spans_before_submit() {
        let mut fake = Fake::default();
        let ctx = &mut fake as *mut Fake as *mut c_void;
        let engine = Engine {
            ctx,
            vtable: &FULL_VTABLE,
        };

        let invalid = [[2u32, 2]];
        let request = Request {
            decode_spans: &invalid,
            ..Request::default()
        };
        assert_eq!(
            engine.submit(1, &request, sink()),
            Err(SubmitError::InvalidSpans)
        );
        assert!(fake.submitted.is_empty());

        let valid = [[0u32, 2], [3, 5]];
        let request = Request {
            decode_spans: &valid,
            ..Request::default()
        };
        assert!(engine.submit(2, &request, sink()).is_ok());
        assert_eq!(fake.submitted, vec![2]);
    }

    #[test]
    fn engine_without_optional_hooks_reports_unsupported() {
        let mut fake = Fake::default();
        let ctx = &mut fake as *mut Fake as *mut c_void;
        let engine = Engine {
            ctx,
            vtable: &BARE_VTABLE,
        };

        assert!(engine.keepalive_target().is_none());
        assert!(!engine.attach_recall(ptr::null_mut()));
        assert!(!engine.imprint_ask(ptr::null_mut()));
        engine.drain();

        let mut logits = [0.0f64; 1];
        assert_eq!(
            engine.score(&[], &[], &mut logits, false),
            Err(ScoreError::Unsupported)
        );
        assert_eq!(
            engine.decide(&mut Decision::default()),
            Err(DecideError::Unsupported)
        );
        let learn_sink = LearnSink {
            ctx: ptr::null_mut(),
            event: record_noop,
        };
        assert_eq!(
            engine.learn(&LearnRequest::default(), learn_sink),
            Err(LearnError::Unsupported)
        );
        assert!(!fake.recalled);
        assert!(!fake.imprinted);
        assert!(!fake.drained);
    }

    fn record_noop(_ctx: *mut c_void, _event: *const LearnEvent) {}

    #[test]
    fn rows_ask_disk_push_take_and_close() {
        let mut ask = rows_ask::Ask {
            op: rows_ask::Op::Where,
            ..Default::default()
        };
        let ptr = &mut ask as *mut rows_ask::Ask;

        let mut disk = rows_ask::Disk::default();
        assert!(!disk.quiet(0, 0));
        assert!(!disk.quiet(0, 50));
        assert!(disk.quiet(0, rows_ask::Disk::QUIET_NS));
        assert!(disk.push(ptr));
        assert_eq!(disk.take().len(), 1);
        assert!(disk.take().is_empty());

        ask.answer(None, rows_ask::AnswerOpts { spans: true });
        assert!(ask.done.load(std::sync::atomic::Ordering::Acquire));
        assert!(ask.wait(0));
        assert!(!ask.disk);

        assert!(disk.push(ptr));
        ask.done
            .store(false, std::sync::atomic::Ordering::Release);
        disk.close();
        assert!(ask.done.load(std::sync::atomic::Ordering::Acquire));
        assert!(disk.asks.is_empty());

        let mut noop = rows_ask::Ask::default();
        noop.answer(None, rows_ask::AnswerOpts::default());
        assert!(noop.done.load(std::sync::atomic::Ordering::Acquire));
    }

    #[test]
    fn missing_module_stubs_are_constructible() {
        let target = keepalive::Target {
            ctx: ptr::null_mut(),
            tick: |_| {},
        };
        assert_eq!(target.ctx, ptr::null_mut());
        let opts = rows_ask::AnswerOpts { spans: true };
        assert!(opts.spans);
        let disk = rows_ask::Disk::default();
        assert!(disk.asks.is_empty());
        assert_eq!(disk.seen, 0);
        assert!(disk.since.is_none());
    }
}
