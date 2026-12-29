//! DeepSeek-V4.1-Flash text config (`config.json` -> `text_config`) and the per-layer CSA2 topology.
//!
//! Mirrors `zig/src/families/deepseek_v41/config.zig`, `config_number.zig`, `checkpoint_metadata.zig`.

use std::path::Path;

use tf_json::{Object, Value};

pub mod engine_config;
pub mod number;

pub use engine_config::{EngineConfig, EngineConfigError, ServedK};

pub use number::{number_text, unsigned_u32, unsigned_u64, NumError};

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConfigError {
    #[error("BadConfig")]
    BadConfig,
    #[error("UnsupportedScoring")]
    UnsupportedScoring,
    #[error("UnsupportedArchitecture")]
    UnsupportedArchitecture,
    #[error("UnsupportedCacheLayout")]
    UnsupportedCacheLayout,
    #[error("UnsupportedCheckpoint")]
    UnsupportedCheckpoint,
    #[error("MissingField")]
    MissingField,
    #[error("ConfigListTooLong")]
    ConfigListTooLong,
    #[error("InvalidCharacter")]
    InvalidCharacter,
    #[error("InvalidNumber")]
    InvalidNumber,
    #[error("Overflow")]
    Overflow,
    #[error("Io")]
    Io,
}


pub type Result<T, E = ConfigError> = std::result::Result<T, E>;

#[derive(Clone, Debug, PartialEq)]
pub struct Rope {
    pub theta: f64,
    pub compress_theta: f64,
    pub factor: f64,
    pub original_max_positions: u64,
    pub beta_fast: f64,
    pub beta_slow: f64,
    pub max_positions: u64,
    pub yarn: bool,
}

impl Default for Rope {
    fn default() -> Self {
        Self {
            theta: 10000.0,
            compress_theta: 160000.0,
            factor: 16.0,
            original_max_positions: 65536,
            beta_fast: 32.0,
            beta_slow: 1.0,
            max_positions: 1048576,
            yarn: true,
        }
    }
}

/// The attention a layer runs: sliding window only, KV source + indexer, own indexer on a source's keys, or reuse.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Swa,
    Full,
    Reindex,
    Reuse,
}

/// How the checkpoint stores its weights: the EXL3 trellises or the release's own FP8 blocks and MXFP4 experts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Exl3,
    ReleaseFp8,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    /// how the checkpoint stores its weights; the release's own format is admitted beside the EXL3 trellises
    pub format: Format,
    pub vocab: u32,
    pub hidden: u32,
    pub layers: u32,
    pub heads: u32,
    pub head_dim: u32,
    pub rope_dim: u32,
    pub q_lora: u32,
    pub o_lora: u32,
    pub o_groups: u32,
    pub eps: f32,
    pub window: u32,
    pub experts: u32,
    pub shared_experts: u32,
    pub topk: u32,
    pub expert_width: u32,
    pub routed_scale: f32,
    pub norm_topk: bool,
    pub swiglu_limit: f32,
    pub compress_ratios: Vec<u32>,
    pub kv_sources: Vec<u32>,
    pub index_sources: Vec<u32>,
    pub index_heads: u32,
    pub index_dim: u32,
    pub index_topk: u32,
    pub candidate_source: i64,
    pub candidate_blocks: u32,
    pub candidate_block_size: u32,
    pub hc_mult: u32,
    pub hc_sinkhorn_iters: u32,
    pub hc_eps: f32,
    pub hc_post_alpha: f32,
    pub engram_layers: Vec<u32>,
    pub engram_rows: Vec<u64>,
    pub engram_max_ngram: u32,
    pub engram_vocab: u64,
    pub engram_heads: u32,
    pub engram_head_dim: u32,
    pub engram_pad: u32,
    pub engram_compressed_vocab: u32,
    pub engram_gate_clamp: f32,
    pub mtp_layers: u32,
    pub dspark_block: u32,
    pub dspark_noise_token: u32,
    pub dspark_targets: Vec<u32>,
    pub dspark_markov_rank: u32,
    pub dspark_experts: u32,
    pub dspark_topk: u32,
    pub rope: Rope,
    pub engram_table_dir: Vec<u8>,
    pub bos: u32,
    pub eos: u32,
    /// the release vocabulary's <｜User｜>, <｜Assistant｜> and <think> (serve/template.zig)
    pub user: u32,
    pub assistant: u32,
    pub think_open: u32,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            format: Format::Exl3,
            vocab: 129280,
            hidden: 5120,
            layers: 40,
            heads: 64,
            head_dim: 512,
            rope_dim: 64,
            q_lora: 1280,
            o_lora: 1024,
            o_groups: 8,
            eps: 1e-20,
            window: 128,
            experts: 384,
            shared_experts: 1,
            topk: 6,
            expert_width: 2304,
            routed_scale: 1.5,
            norm_topk: true,
            swiglu_limit: 10.0,
            compress_ratios: vec![
                0, 0, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1,
                1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0,
            ],
            kv_sources: vec![2, 8, 14, 20],
            index_sources: vec![2, 8, 14, 20, 24, 28, 32, 36],
            index_heads: 32,
            index_dim: 128,
            index_topk: 512,
            candidate_source: 20,
            candidate_blocks: 2048,
            candidate_block_size: 8,
            hc_mult: 4,
            hc_sinkhorn_iters: 20,
            hc_eps: 1e-6,
            hc_post_alpha: 2.0,
            engram_layers: vec![1, 14],
            engram_rows: vec![384006168, 384016682],
            engram_max_ngram: 4,
            engram_vocab: 16000000,
            engram_heads: 8,
            engram_head_dim: 256,
            engram_pad: 2,
            engram_compressed_vocab: 99092,
            engram_gate_clamp: 1e-6,
            mtp_layers: 3,
            dspark_block: 5,
            dspark_noise_token: 128799,
            dspark_targets: vec![37, 38, 39],
            dspark_markov_rank: 256,
            dspark_experts: 128,
            dspark_topk: 3,
            rope: Rope::default(),
            engram_table_dir: Vec::new(),
            bos: 0,
            eos: 1,
            user: 128803,
            assistant: 128804,
            think_open: 128821,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Check {
    Checkpoint,
    Metadata,
    Shapes,
}

fn int_as_u32(v: &Value) -> Result<u32> {
    let n = unsigned_u64(v).map_err(|_| ConfigError::BadConfig)?;
    u32::try_from(n).map_err(|_| ConfigError::BadConfig)
}

fn int_as_u64(v: &Value) -> Result<u64> {
    unsigned_u64(v).map_err(|_| ConfigError::BadConfig)
}

fn int_as_i64(v: &Value) -> Result<i64> {
    let n = unsigned_u64(v).map_err(|_| ConfigError::BadConfig)?;
    i64::try_from(n).map_err(|_| ConfigError::BadConfig)
}

fn float_value(v: &Value) -> Result<f64> {
    let text = number_text(v).map_err(|_| ConfigError::BadConfig)?;
    let s = std::str::from_utf8(text).map_err(|_| ConfigError::BadConfig)?;
    let n: f64 = s.parse().map_err(|_| ConfigError::BadConfig)?;
    if !n.is_finite() {
        return Err(ConfigError::BadConfig);
    }
    Ok(n)
}

fn list_u32(v: &Value, cap: usize) -> Result<Vec<u32>> {
    let arr = match v {
        Value::Array(a) => a,
        _ => return Err(ConfigError::BadConfig),
    };
    let mut out = Vec::new();
    for x in arr {
        if out.len() == cap {
            return Err(ConfigError::ConfigListTooLong);
        }
        out.push(int_as_u32(x)?);
    }
    Ok(out)
}

fn list_u64(v: &Value, cap: usize) -> Result<Vec<u64>> {
    let arr = match v {
        Value::Array(a) => a,
        _ => return Err(ConfigError::BadConfig),
    };
    let mut out = Vec::new();
    for x in arr {
        if out.len() == cap {
            return Err(ConfigError::ConfigListTooLong);
        }
        out.push(int_as_u64(x)?);
    }
    Ok(out)
}

/// `rope_theta`, `compress_rope_theta` and `rope_scaling` (or `rope_parameters`), as `RopeConfig.from_dict`.
fn rope_value(text: &Object) -> Result<Rope> {
    let mut r = Rope::default();
    if let Some(v) = text.get(b"rope_theta") {
        r.theta = float_value(v)?;
    }
    if let Some(v) = text.get(b"compress_rope_theta") {
        r.compress_theta = float_value(v)?;
    }
    if let Some(v) = text.get(b"max_position_embeddings") {
        r.max_positions = int_as_u64(v)?;
    }
    let scaling = text
        .get(b"rope_scaling")
        .or_else(|| text.get(b"rope_parameters"));
    r.factor = 1.0;
    r.original_max_positions = r.max_positions;
    r.yarn = false;
    if let Some(s) = scaling {
        if let Some(o) = s.as_object() {
            if let Some(v) = o.get(b"factor") {
                r.factor = float_value(v)?;
            }
            if let Some(v) = o.get(b"original_max_position_embeddings") {
                r.original_max_positions = int_as_u64(v)?;
            }
            if let Some(v) = o.get(b"beta_fast") {
                r.beta_fast = float_value(v)?;
            }
            if let Some(v) = o.get(b"beta_slow") {
                r.beta_slow = float_value(v)?;
            }
            let kind = o.get(b"rope_type").or_else(|| o.get(b"type"));
            r.yarn = match kind {
                Some(k) => matches!(k, Value::String(s) if s.as_slice() != b"default"),
                None => false,
            };
        }
    }
    Ok(r)
}

impl Config {
    /// `config.json` in `dir`.
    pub fn read(dir: impl AsRef<Path>) -> Result<Config> {
        let path = dir.as_ref().join("config.json");
        let bytes = std::fs::read(path).map_err(|_| ConfigError::Io)?;
        Config::parse(&bytes)
    }

    /// Checkpoint JSON (`text_config`, else top level); absent keys keep release values, unknown routing is refused.
    pub fn parse(json: &[u8]) -> Result<Config> {
        Config::parse_with(json, Check::Checkpoint)
    }

    /// CPU asset generation checks release geometry without admitting the checkpoint's matrix representation.
    pub fn parse_metadata(json: &[u8]) -> Result<Config> {
        Config::parse_with(json, Check::Metadata)
    }

    /// As `parse`, the release's shapes not required: a small checkpoint of the same format (a backend's smoke test).
    pub fn parse_shapes(json: &[u8]) -> Result<Config> {
        Config::parse_with(json, Check::Shapes)
    }

    fn parse_with(json: &[u8], check: Check) -> Result<Config> {
        let parsed = tf_json::parse_raw_numbers(json).map_err(|_| ConfigError::BadConfig)?;
        let top = match parsed.as_object() {
            Some(o) => o,
            None => return Err(ConfigError::BadConfig),
        };
        let text: &Object = match top.get(b"text_config") {
            Some(t) => match t.as_object() {
                Some(o) => o,
                None => return Err(ConfigError::BadConfig),
            },
            None => top,
        };
        // The exporter uses only the canonical checked pad field. Legacy aliases are refused at either level.
        if top.get(b"engram_pad_id").is_some() || text.get(b"engram_pad_id").is_some() {
            return Err(ConfigError::BadConfig);
        }
        let mut c = Config::default();

        macro_rules! set_u32 {
            ($field:ident, $key:literal) => {
                if let Some(v) = text.get($key.as_bytes()) {
                    c.$field = int_as_u32(v)?;
                }
            };
        }
        macro_rules! set_u64 {
            ($field:ident, $key:literal) => {
                if let Some(v) = text.get($key.as_bytes()) {
                    c.$field = int_as_u64(v)?;
                }
            };
        }
        macro_rules! set_i64 {
            ($field:ident, $key:literal) => {
                if let Some(v) = text.get($key.as_bytes()) {
                    c.$field = int_as_i64(v)?;
                }
            };
        }
        macro_rules! set_f32 {
            ($field:ident, $key:literal) => {
                if let Some(v) = text.get($key.as_bytes()) {
                    c.$field = float_value(v)? as f32;
                }
            };
        }
        set_u32!(vocab, "vocab_size");
        set_u32!(hidden, "hidden_size");
        set_u32!(layers, "num_hidden_layers");
        set_u32!(heads, "num_attention_heads");
        set_u32!(head_dim, "head_dim");
        set_u32!(rope_dim, "qk_rope_head_dim");
        set_u32!(q_lora, "q_lora_rank");
        set_u32!(o_lora, "o_lora_rank");
        set_u32!(o_groups, "o_groups");
        set_u32!(window, "sliding_window");
        set_u32!(experts, "n_routed_experts");
        set_u32!(shared_experts, "n_shared_experts");
        set_u32!(topk, "num_experts_per_tok");
        set_u32!(expert_width, "moe_intermediate_size");
        set_u32!(index_heads, "index_n_heads");
        set_u32!(index_dim, "index_head_dim");
        set_u32!(index_topk, "index_topk");
        set_i64!(candidate_source, "candidate_source_layer_id");
        set_u32!(candidate_blocks, "candidate_topk_blocks");
        set_u32!(candidate_block_size, "candidate_block_size");
        set_u32!(hc_mult, "hc_mult");
        set_u32!(hc_sinkhorn_iters, "hc_sinkhorn_iters");
        set_u32!(engram_max_ngram, "engram_max_ngram_size");
        set_u64!(engram_vocab, "engram_vocab_size");
        set_u32!(engram_heads, "engram_n_heads");
        set_u32!(engram_head_dim, "engram_head_dim");
        set_u32!(engram_pad, "engram_pad_token_id");
        set_u32!(engram_compressed_vocab, "engram_compressed_vocab_size");
        set_u32!(mtp_layers, "num_nextn_predict_layers");
        set_u32!(dspark_block, "dspark_block_size");
        set_u32!(dspark_noise_token, "dspark_noise_token_id");
        set_u32!(dspark_markov_rank, "dspark_markov_rank");
        set_u32!(dspark_experts, "dspark_n_routed_experts");
        set_u32!(dspark_topk, "dspark_num_experts_per_tok");

        set_f32!(eps, "rms_norm_eps");
        set_f32!(routed_scale, "routed_scaling_factor");
        set_f32!(swiglu_limit, "swiglu_limit");
        set_f32!(hc_eps, "hc_eps");
        set_f32!(hc_post_alpha, "hc_post_alpha");
        set_f32!(engram_gate_clamp, "engram_gate_clamp");

        if let Some(v) = text.get(b"norm_topk_prob") {
            c.norm_topk = match v {
                Value::Bool(b) => *b,
                _ => return Err(ConfigError::BadConfig),
            };
        }

        macro_rules! set_list {
            ($field:ident, $key:literal, $cap:expr) => {
                if let Some(v) = text.get($key.as_bytes()) {
                    c.$field = list_u32(v, $cap)?;
                }
            };
        }
        set_list!(compress_ratios, "compress_ratios", 64);
        set_list!(kv_sources, "kv_source_layer_ids", 64);
        set_list!(index_sources, "index_source_layer_ids", 64);
        set_list!(engram_layers, "engram_layer_ids", 64);
        set_list!(dspark_targets, "dspark_target_layer_ids", 64);
        if let Some(v) = text.get(b"engram_num_embeddings") {
            c.engram_rows = list_u64(v, 8)?;
        }

        // routing the kernels implement: sqrt(softplus) scores, bias-corrected top-k (vLLM noaux_tc)
        if let Some(v) = text.get(b"scoring_func") {
            if !matches!(v, Value::String(s) if s.as_slice() == b"sqrtsoftplus") {
                return Err(ConfigError::UnsupportedScoring);
            }
        }
        if let Some(v) = text.get(b"topk_method") {
            if !matches!(v, Value::String(s) if s.as_slice() == b"noaux_tc") {
                return Err(ConfigError::UnsupportedScoring);
            }
        }
        c.rope = rope_value(text)?;
        if let Some(v) = top.get(b"bos_token_id") {
            c.bos = int_as_u32(v)?;
        }
        if let Some(v) = top.get(b"eos_token_id") {
            c.eos = int_as_u32(v)?;
        }
        if let Some(v) = top.get(b"engram_table_dir") {
            if !v.is_null() {
                let s = match v {
                    Value::String(s) => s,
                    _ => return Err(ConfigError::BadConfig),
                };
                if s.len() > 4096 {
                    return Err(ConfigError::ConfigListTooLong);
                }
                c.engram_table_dir = s.clone();
            }
        }
        c.validate()?;
        match check {
            Check::Checkpoint => c.format = require_checkpoint(top, text)?,
            Check::Metadata => require_metadata(top, text)?,
            Check::Shapes => c.format = require_format(top)?,
        }
        if check != Check::Shapes {
            c.validate_release()?;
        }
        Ok(c)
    }

    /// Shapes the kernels and the loader assume; a release that breaks one is refused before any allocation.
    pub fn validate(&self) -> Result<()> {
        if self.o_groups == 0
            || self.heads == 0
            || self.hidden == 0
            || self.vocab == 0
            || self.expert_width == 0
            || self.layers == 0
            || self.layers > 64
            || self.mtp_layers > 64 - self.layers
            || self.engram_max_ngram < 2
            || self.engram_max_ngram > 8
            || self.engram_heads == 0
            || self.engram_heads > 64 / (self.engram_max_ngram - 1)
            || self.engram_layers.len() > 4
            || self.engram_pad >= self.vocab
            || self.bos >= self.vocab
            || self.eos >= self.vocab
            || self.topk == 0
            || self.experts == 0
            || self.head_dim == 0
            || self.window == 0
        {
            return Err(ConfigError::BadConfig);
        }
        for v in [
            self.eps,
            self.hc_eps,
            self.engram_gate_clamp,
            self.routed_scale,
            self.swiglu_limit,
        ] {
            if !v.is_finite() || v <= 0.0 {
                return Err(ConfigError::BadConfig);
            }
        }
        for v in [
            self.rope.theta,
            self.rope.compress_theta,
            self.rope.factor,
            self.rope.beta_fast,
            self.rope.beta_slow,
        ] {
            if !v.is_finite() || v <= 0.0 {
                return Err(ConfigError::BadConfig);
            }
        }
        if self.hidden % 128 != 0 || self.expert_width % 128 != 0 || self.vocab % 128 != 0 {
            return Err(ConfigError::BadConfig);
        }
        if self.heads % self.o_groups != 0
            || self.rope_dim > self.head_dim
            || self.topk > self.experts
        {
            return Err(ConfigError::BadConfig);
        }
        if self.dspark_topk > self.dspark_experts && self.dspark_experts != 0 {
            return Err(ConfigError::BadConfig);
        }
        if self.compress_ratios.len() != self.layers as usize + self.mtp_layers as usize {
            return Err(ConfigError::BadConfig);
        }
        for &r in &self.compress_ratios {
            if r > 2 {
                return Err(ConfigError::BadConfig);
            }
        }
        for &s in &self.kv_sources {
            if s >= self.layers || self.compress_ratio(s) == 0 {
                return Err(ConfigError::BadConfig);
            }
        }
        for &s in &self.index_sources {
            if s >= self.layers || self.compress_ratio(s) == 0 {
                return Err(ConfigError::BadConfig);
            }
        }
        if self.engram_layers.len() != self.engram_rows.len() {
            return Err(ConfigError::BadConfig);
        }
        // every compressed layer needs a KV source and an index source at or before it
        for l in 0..self.layers {
            if self.compress_ratio(l) > 0
                && (self.kv_source(l).is_none() || self.index_source(l).is_none())
            {
                return Err(ConfigError::BadConfig);
            }
        }
        Ok(())
    }

    /// Shared release capability; small logical fixtures are constructed explicitly with `tiny()`.
    pub fn validate_release(&self) -> Result<()> {
        self.validate()?;
        let r = Config::default();
        if self.vocab != r.vocab
            || self.hidden != r.hidden
            || self.layers != r.layers
            || self.heads != r.heads
            || self.head_dim != r.head_dim
            || self.rope_dim != r.rope_dim
            || self.q_lora != r.q_lora
            || self.o_lora != r.o_lora
            || self.o_groups != r.o_groups
            || self.window != r.window
            || self.experts != r.experts
            || self.shared_experts != r.shared_experts
            || self.topk != r.topk
            || self.expert_width != r.expert_width
            || self.routed_scale != r.routed_scale
            || self.norm_topk != r.norm_topk
            || self.swiglu_limit != r.swiglu_limit
            || self.index_heads != r.index_heads
            || self.index_dim != r.index_dim
            || self.index_topk != r.index_topk
            || self.candidate_source != r.candidate_source
            || self.candidate_blocks != r.candidate_blocks
            || self.candidate_block_size != r.candidate_block_size
            || self.hc_mult != r.hc_mult
            || self.hc_sinkhorn_iters != r.hc_sinkhorn_iters
            || self.hc_post_alpha != r.hc_post_alpha
            || self.engram_max_ngram != r.engram_max_ngram
            || self.engram_vocab != r.engram_vocab
            || self.engram_heads != r.engram_heads
            || self.engram_head_dim != r.engram_head_dim
            || self.engram_pad != r.engram_pad
            || self.engram_compressed_vocab != r.engram_compressed_vocab
            || self.mtp_layers != r.mtp_layers
            || self.dspark_block != r.dspark_block
            || self.dspark_noise_token != r.dspark_noise_token
            || self.dspark_markov_rank != r.dspark_markov_rank
            || self.dspark_experts != r.dspark_experts
            || self.dspark_topk != r.dspark_topk
            || self.bos != r.bos
            || self.eos != r.eos
        {
            return Err(ConfigError::UnsupportedArchitecture);
        }
        if self.compress_ratios != r.compress_ratios
            || self.kv_sources != r.kv_sources
            || self.index_sources != r.index_sources
            || self.engram_layers != r.engram_layers
            || self.dspark_targets != r.dspark_targets
            || self.engram_rows != r.engram_rows
        {
            return Err(ConfigError::UnsupportedCacheLayout);
        }
        if !self.rope.yarn
            || self.rope.factor != 16.0
            || self.rope.original_max_positions != 65536
            || self.rope.max_positions != 1048576
            || self.rope.theta <= 1.0
            || self.rope.compress_theta <= 1.0
        {
            return Err(ConfigError::UnsupportedArchitecture);
        }
        Ok(())
    }

    /// Layers the forward runs: the backbone, then the DSpark blocks (checkpoint `mtp.*`).
    pub fn all_layers(&self) -> u32 {
        self.layers + self.mtp_layers
    }

    pub fn compress_ratio(&self, layer: u32) -> u32 {
        if (layer as usize) < self.compress_ratios.len() {
            self.compress_ratios[layer as usize]
        } else {
            0
        }
    }

    pub fn is_backbone(&self, layer: u32) -> bool {
        layer < self.layers
    }

    /// The latest source at or before `layer` (None for sliding-window layers).
    fn latest(&self, sources: &[u32], layer: u32) -> Option<u32> {
        if self.compress_ratio(layer) == 0 {
            return None;
        }
        let mut best: Option<u32> = None;
        for &s in sources {
            if s <= layer && best.map_or(true, |b| s > b) {
                best = Some(s);
            }
        }
        best
    }

    pub fn kv_source(&self, layer: u32) -> Option<u32> {
        self.latest(&self.kv_sources, layer)
    }

    pub fn index_source(&self, layer: u32) -> Option<u32> {
        self.latest(&self.index_sources, layer)
    }

    pub fn is_kv_source(&self, layer: u32) -> bool {
        self.is_backbone(layer) && self.kv_sources.contains(&layer)
    }

    pub fn is_index_source(&self, layer: u32) -> bool {
        self.is_backbone(layer) && self.index_sources.contains(&layer)
    }

    pub fn is_candidate_source(&self, layer: u32) -> bool {
        self.candidate_source == layer as i64 && self.candidate_blocks > 0
    }

    pub fn uses_candidates(&self, layer: u32) -> bool {
        self.is_index_source(layer)
            && self.candidate_blocks > 0
            && self.candidate_source >= 0
            && self.candidate_source < layer as i64
    }

    pub fn mode(&self, layer: u32) -> Mode {
        if self.compress_ratio(layer) == 0 {
            return Mode::Swa;
        }
        if self.is_kv_source(layer) {
            return Mode::Full;
        }
        if self.is_index_source(layer) {
            return Mode::Reindex;
        }
        Mode::Reuse
    }

    pub fn is_engram(&self, layer: u32) -> bool {
        self.engram_layers.contains(&layer)
    }

    /// (routed experts, experts a token) of a backbone layer or a DSpark block.
    pub fn experts_of(&self, layer: u32) -> (u32, u32) {
        if self.is_backbone(layer) {
            return (self.experts, self.topk);
        }
        (
            if self.dspark_experts != 0 {
                self.dspark_experts
            } else {
                self.experts
            },
            if self.dspark_topk != 0 {
                self.dspark_topk
            } else {
                self.topk
            },
        )
    }

    /// Engram's hash columns: (max n-gram - 1) x heads.
    pub fn hash_cols(&self) -> u32 {
        (self.engram_max_ngram - 1) * self.engram_heads
    }
}

/// A small config with every V4.1 mechanism; split widths are 256 so TP=2 keeps 128-value blocks.
pub fn tiny() -> Config {
    Config {
        vocab: 256,
        hidden: 256,
        layers: 8,
        heads: 4,
        head_dim: 64,
        rope_dim: 8,
        q_lora: 32,
        o_lora: 128,
        o_groups: 2,
        eps: 1e-6,
        window: 4,
        experts: 8,
        topk: 2,
        expert_width: 256,
        compress_ratios: vec![0, 0, 2, 2, 1, 1, 1, 1, 0, 0],
        kv_sources: vec![2, 4],
        index_sources: vec![2, 4, 6],
        index_heads: 2,
        index_dim: 16,
        index_topk: 3,
        candidate_source: 4,
        candidate_blocks: 2,
        candidate_block_size: 2,
        engram_layers: vec![1],
        engram_rows: vec![0],
        engram_max_ngram: 3,
        engram_vocab: 31,
        engram_heads: 2,
        engram_head_dim: 8,
        engram_compressed_vocab: 50,
        mtp_layers: 2,
        dspark_block: 3,
        dspark_noise_token: 96,
        user: 199,
        assistant: 200,
        think_open: 201,
        dspark_targets: vec![5, 6, 7],
        dspark_markov_rank: 8,
        dspark_experts: 4,
        dspark_topk: 2,
        rope: Rope {
            factor: 4.0,
            original_max_positions: 64,
            max_positions: 256,
            ..Rope::default()
        },
        ..Config::default()
    }
}

/// The checkpoint's storage format, its shapes not required: a backend's small checkpoint admits it this way.
fn require_format(top: &Object) -> Result<Format> {
    let model = top.get(b"model_type").ok_or(ConfigError::MissingField)?;
    if !matches!(model, Value::String(s) if s.as_slice() == b"deepseek_v41") {
        return Err(ConfigError::UnsupportedCheckpoint);
    }
    let quant = top
        .get(b"quantization_config")
        .ok_or(ConfigError::MissingField)?;
    let qobj = match quant.as_object() {
        Some(o) => o,
        None => return Err(ConfigError::BadConfig),
    };
    let method = qobj
        .get(b"quant_method")
        .ok_or(ConfigError::MissingField)?;
    let method = match method {
        Value::String(s) => s.as_slice(),
        _ => return Err(ConfigError::UnsupportedCheckpoint),
    };
    if method == b"exl3" {
        require_exl3_metadata(qobj)?;
        return Ok(Format::Exl3);
    }
    if method == b"fp8" {
        return require_release_fp8(qobj);
    }
    Err(ConfigError::UnsupportedCheckpoint)
}

/// A full checkpoint: the storage format, then the release's metadata.
fn require_checkpoint(top: &Object, text: &Object) -> Result<Format> {
    let format = require_format(top)?;
    require_metadata(top, text)?;
    Ok(format)
}

const METADATA_KEYS: &[&[u8]] = &[
    b"candidate_block_size",
    b"candidate_source_layer_id",
    b"candidate_topk_blocks",
    b"compress_ratios",
    b"compress_rope_theta",
    b"engram_compressed_vocab_size",
    b"engram_head_dim",
    b"engram_layer_ids",
    b"engram_max_ngram_size",
    b"engram_n_heads",
    b"engram_num_embeddings",
    b"engram_pad_token_id",
    b"engram_vocab_size",
    b"hc_eps",
    b"hc_mult",
    b"hc_sinkhorn_iters",
    b"head_dim",
    b"hidden_size",
    b"index_head_dim",
    b"index_n_heads",
    b"index_source_layer_ids",
    b"index_topk",
    b"kv_source_layer_ids",
    b"max_position_embeddings",
    b"moe_intermediate_size",
    b"n_routed_experts",
    b"n_shared_experts",
    b"norm_topk_prob",
    b"num_attention_heads",
    b"num_experts_per_tok",
    b"num_hidden_layers",
    b"num_key_value_heads",
    b"num_nextn_predict_layers",
    b"o_groups",
    b"o_lora_rank",
    b"q_lora_rank",
    b"qk_rope_head_dim",
    b"rms_norm_eps",
    b"rope_theta",
    b"routed_scaling_factor",
    b"scoring_func",
    b"sliding_window",
    b"swiglu_limit",
    b"topk_method",
    b"vocab_size",
];

fn require_metadata(top: &Object, text: &Object) -> Result<()> {
    let model = top.get(b"model_type").ok_or(ConfigError::MissingField)?;
    if !matches!(model, Value::String(s) if s.as_slice() == b"deepseek_v41") {
        return Err(ConfigError::UnsupportedCheckpoint);
    }
    for key in METADATA_KEYS {
        if text.get(key).is_none() {
            return Err(ConfigError::MissingField);
        }
    }
    let nkv = text.get(b"num_key_value_heads").unwrap();
    if int_as_u32(nkv)? != 1 {
        return Err(ConfigError::UnsupportedArchitecture);
    }
    let r = text.get(b"rope_scaling").ok_or(ConfigError::MissingField)?;
    let robj = match r.as_object() {
        Some(o) => o,
        None => return Err(ConfigError::BadConfig),
    };
    for key in [
        b"rope_type".as_slice(),
        b"factor",
        b"beta_fast",
        b"beta_slow",
        b"original_max_position_embeddings",
    ] {
        if robj.get(key).is_none() {
            return Err(ConfigError::MissingField);
        }
    }
    let kind = robj.get(b"rope_type").unwrap();
    if !matches!(kind, Value::String(s) if s.as_slice() == b"yarn") {
        return Err(ConfigError::UnsupportedArchitecture);
    }
    Ok(())
}

/// EXL3 metadata dialect admission; tensor shapes, scale storage and marker bytes remain loader responsibilities.
fn require_exl3_metadata(quant: &Object) -> Result<()> {
    let method = quant
        .get(b"quant_method")
        .ok_or(ConfigError::MissingField)?;
    let version = quant.get(b"version").ok_or(ConfigError::MissingField)?;
    let method = match method {
        Value::String(s) => s.as_slice(),
        _ => return Err(ConfigError::UnsupportedCheckpoint),
    };
    let version = match version {
        Value::String(s) => s.as_slice(),
        _ => return Err(ConfigError::UnsupportedCheckpoint),
    };
    if method != b"exl3" {
        return Err(ConfigError::UnsupportedCheckpoint);
    }
    if version == b"1" || version.starts_with(b"1.") {
        return Ok(());
    }
    if !dsq1(version) {
        return Err(ConfigError::UnsupportedCheckpoint);
    }
    let codebook = quant
        .get(b"codebook")
        .ok_or(ConfigError::MissingField)?;
    let scales = quant
        .get(b"out_scales")
        .ok_or(ConfigError::MissingField)?;
    let codebook = match codebook {
        Value::String(s) => s.as_slice(),
        _ => return Err(ConfigError::UnsupportedCheckpoint),
    };
    let scales = match scales {
        Value::String(s) => s.as_slice(),
        _ => return Err(ConfigError::UnsupportedCheckpoint),
    };
    let supported = codebook == b"inst3" || codebook == b"mcg" || codebook == b"mul1";
    if !supported || scales != b"always" {
        return Err(ConfigError::UnsupportedCheckpoint);
    }
    Ok(())
}

/// A format identifier, optionally followed by a parenthesized producer annotation; never a producer allowlist.
fn dsq1(version: &[u8]) -> bool {
    if version == b"dsq-1" {
        return true;
    }
    let prefix = b"dsq-1 (";
    if !version.starts_with(prefix) || !version.ends_with(b")") {
        return false;
    }
    let annotation = &version[prefix.len()..version.len() - 1];
    if annotation.iter().all(|&b| b == b' ') {
        return false;
    }
    for &ch in annotation {
        if !(32..=126).contains(&ch) || ch == b'(' || ch == b')' {
            return false;
        }
    }
    true
}

/// The release's own format: FP8 weights in 32x32 blocks with E8M0 scales, the routed experts in MXFP4.
fn require_release_fp8(quant: &Object) -> Result<Format> {
    let block = quant
        .get(b"weight_block_size")
        .ok_or(ConfigError::UnsupportedCheckpoint)?;
    let arr = match block {
        Value::Array(a) if a.len() == 2 => a,
        _ => return Err(ConfigError::UnsupportedCheckpoint),
    };
    for v in arr {
        let n = unsigned_u64(v).map_err(|_| ConfigError::UnsupportedCheckpoint)?;
        if n != 32 {
            return Err(ConfigError::UnsupportedCheckpoint);
        }
    }
    let scale_fmt = quant
        .get(b"scale_fmt")
        .ok_or(ConfigError::UnsupportedCheckpoint)?;
    if !matches!(scale_fmt, Value::String(s) if s.as_slice() == b"ue8m0") {
        return Err(ConfigError::UnsupportedCheckpoint);
    }
    let expert_dtype = quant
        .get(b"expert_dtype")
        .ok_or(ConfigError::UnsupportedCheckpoint)?;
    if !matches!(expert_dtype, Value::String(s) if s.as_slice() == b"fp4") {
        return Err(ConfigError::UnsupportedCheckpoint);
    }
    Ok(Format::ReleaseFp8)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tf_json::parse_raw_numbers;

    #[test]
    fn config_integers_retain_exact_unsigned_boundaries_and_integral_notation() {
        let num = |s: &str| {
            let v = parse_raw_numbers(format!("{{\"n\": {}}}", s).as_bytes()).unwrap();
            v.get(b"n").unwrap().clone()
        };
        assert_eq!(
            unsigned_u32(&num("4294967295")),
            Ok(4294967295)
        );
        assert_eq!(
            unsigned_u64(&num("18446744073709551615.0")),
            Ok(18446744073709551615)
        );
        assert_eq!(unsigned_u32(&num("5.120e3")), Ok(5120));
        assert_eq!(
            unsigned_u32(&Value::String(b"5120".to_vec())),
            Ok(5120)
        );
        assert_eq!(unsigned_u32(&num("-0.0")), Ok(0));
        assert_eq!(
            unsigned_u32(&num("4294967296")),
            Err(NumError::Overflow)
        );
        assert_eq!(
            unsigned_u64(&num("18446744073709551616")),
            Err(NumError::Overflow)
        );
        assert_eq!(
            unsigned_u64(&num("18446744073709551616.0")),
            Err(NumError::Overflow)
        );
        assert_eq!(
            unsigned_u64(&num("18446744073709551615.1")),
            Err(NumError::InvalidNumber)
        );
        assert_eq!(
            unsigned_u32(&num("5120.0000000000000000001")),
            Err(NumError::InvalidNumber)
        );
        assert_eq!(
            unsigned_u32(&num("1e-100")),
            Err(NumError::InvalidNumber)
        );
        assert_eq!(unsigned_u32(&num("-1.0")), Err(NumError::Overflow));
        assert_eq!(unsigned_u32(&num("1e100")), Err(NumError::Overflow));
    }

    const CONFIG_JSON: &[u8] = include_bytes!("../tests/fixtures/config.json");
    const FLASH_CONFIG_JSON: &[u8] = include_bytes!("../tests/fixtures/flash1017-config.json");

    #[test]
    fn engram_pad_alias_cannot_override_the_admitted_token_id() {
        let good = std::str::from_utf8(CONFIG_JSON).unwrap();
        let bad = format!("{{\"engram_pad_id\":129280,{}", &good[1..]);
        assert_eq!(
            Config::parse(bad.as_bytes()).unwrap_err(),
            ConfigError::BadConfig
        );
        let nested = good.replace(
            "\"engram_pad_token_id\": 2",
            "\"engram_pad_token_id\": 2, \"engram_pad_id\": 129280",
        );
        assert_eq!(
            Config::parse(nested.as_bytes()).unwrap_err(),
            ConfigError::BadConfig
        );
        let conflict = format!("{{\"engram_pad_id\":3,{}", &good[1..]);
        assert_eq!(
            Config::parse(conflict.as_bytes()).unwrap_err(),
            ConfigError::BadConfig
        );
    }

    #[test]
    fn asset_metadata_preserves_release_checks_and_release_config_parses_as_fp8() {
        let bytes = FLASH_CONFIG_JSON;
        let c = Config::parse_metadata(bytes).unwrap();
        assert_eq!(c.engram_compressed_vocab, 99092);
        assert_eq!(c.hidden, 5120);
        let full = Config::parse(bytes).unwrap();
        assert_eq!(full.format, Format::ReleaseFp8);
        let s = std::str::from_utf8(bytes).unwrap();
        let missing = s.replace("engram_n_heads", "unused_engram_heads");
        assert_eq!(
            Config::parse_metadata(missing.as_bytes()).unwrap_err(),
            ConfigError::MissingField
        );
        let changed = s.replace("5120", "5248");
        assert_eq!(
            Config::parse_metadata(changed.as_bytes()).unwrap_err(),
            ConfigError::UnsupportedArchitecture
        );
    }

    #[test]
    fn tiny_has_the_expected_topology() {
        let c = tiny();
        c.validate().unwrap();
        assert_eq!(c.mode(0), Mode::Swa);
        assert_eq!(c.mode(2), Mode::Full);
        assert_eq!(c.mode(3), Mode::Reuse);
        assert_eq!(c.mode(6), Mode::Reindex);
        assert_eq!(c.kv_source(3), Some(2));
        assert_eq!(c.index_source(5), Some(4));
        assert!(c.is_engram(1));
        assert!(c.uses_candidates(6));
        assert_eq!(c.experts_of(8), (4, 2));
        assert_eq!(c.hash_cols(), 4);
        assert_eq!(c.all_layers(), 10);
    }
}

/// The crate's single error type: every module error converts into it.
#[derive(Debug, thiserror::Error)]
pub enum EngineError {
    #[error(transparent)]
    Config(#[from] ConfigError),
    #[error(transparent)]
    EngineConfig(#[from] EngineConfigError),
    #[error(transparent)]
    Number(#[from] NumError),
}

