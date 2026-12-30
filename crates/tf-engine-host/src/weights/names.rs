//! The pack's tensor names, each one's TP split and expected shape, plus the names the text engine leaves unread.
//! Mirrors `names.zig`.

use tf_config::Config;
use tf_safetensors::DType;

use crate::partition::{self, PartitionError};

pub use crate::exl3_layout::Split;

/// "layers.L" for the backbone, "mtp.i" for DSpark block i (layer = layers + i).
pub fn block_prefix(c: &Config, layer: u32) -> String {
    if c.is_backbone(layer) {
        format!("layers.{layer}")
    } else {
        format!("mtp.{}", layer - c.layers)
    }
}

/// An EXL3 projection of a block, by the forward's name for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Proj {
    WqA,
    Wkv,
    WqB,
    WoA,
    WoB,
    CompWkv,
    CompWgate,
    IxWqB,
    IxWk,
    SharedW1,
    SharedW2,
    SharedW3,
    EngramWkv,
}

/// A projection of a block in the release's own format, by the forward's name for it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReleaseProj {
    WqA,
    Wkv,
    WqB,
    WoA,
    WoB,
    CompWkv,
    CompWgate,
    IxWqB,
    IxWk,
    SharedW1,
    SharedW2,
    SharedW3,
    EngramWkv,
    EngramEmbed,
}

/// The release's own name for a projection: the block prefix, then the forward's suffix, then ".weight".
pub fn release_name(block: &str, suffix: &str) -> String {
    format!("{block}.{suffix}.weight")
}

/// Routed experts' projections: gate (w1) and up (w3) split by columns, down (w2) by rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExpertProj {
    W1,
    W2,
    W3,
}

impl ExpertProj {
    pub fn split(self) -> Split {
        if matches!(self, ExpertProj::W2) {
            Split::Row
        } else {
            Split::Col
        }
    }

    /// (K, N) of one expert's full matrix.
    pub fn kn(self, c: &Config) -> [u32; 2] {
        if matches!(self, ExpertProj::W2) {
            [c.expert_width, c.hidden]
        } else {
            [c.hidden, c.expert_width]
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ExpertProj::W1 => "w1",
            ExpertProj::W2 => "w2",
            ExpertProj::W3 => "w3",
        }
    }
}

/// The release's routed experts' names: `layers.L.ffn.experts.E.wN.weight` and its `.scale`.
pub fn release_expert_name(block: &str, e: u32, p: ExpertProj) -> String {
    format!("{block}.ffn.experts.{e}.{}.weight", p.as_str())
}

/// A block's EXL3 group: its name under the block prefix, how ranks split it, and its K x N (0: not checked).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GroupSpec {
    pub proj: Proj,
    pub suffix: &'static str,
    /// wo_a: the global group index this slice is
    pub slice: u32,
    pub split: Split,
    pub k: u32,
    pub n: u32,
}

impl GroupSpec {
    fn new(proj: Proj, suffix: &'static str, split: Split, k: u32, n: u32) -> Self {
        Self {
            proj,
            suffix,
            slice: 0,
            split,
            k,
            n,
        }
    }
}

/// The block's EXL3 groups this rank loads, in the loader's order (wo_a: only this rank's groups).
pub fn block_groups(
    c: &Config,
    layer: u32,
    rank: u32,
    world: u32,
    has_shared: bool,
) -> Result<Vec<GroupSpec>, PartitionError> {
    let mut g = Vec::new();
    let per_group_k = c.heads / c.o_groups * c.head_dim;
    g.push(GroupSpec::new(
        Proj::WqA,
        "attn.wq_a",
        Split::Whole,
        c.hidden,
        c.q_lora,
    ));
    g.push(GroupSpec::new(
        Proj::Wkv,
        "attn.wkv",
        Split::Whole,
        c.hidden,
        c.head_dim,
    ));
    g.push(GroupSpec::new(
        Proj::WqB,
        "attn.wq_b",
        Split::Col,
        c.q_lora,
        c.heads * c.head_dim,
    ));
    let own = partition::output_groups(c.o_groups, rank as usize, world as usize)?;
    let mut s = own.lo;
    while s < own.lo + own.len {
        g.push(GroupSpec {
            proj: Proj::WoA,
            suffix: "attn.wo_a.slice",
            slice: s,
            split: Split::Whole,
            k: per_group_k,
            n: c.o_lora,
        });
        s += 1;
    }
    g.push(GroupSpec::new(
        Proj::WoB,
        "attn.wo_b",
        Split::Row,
        c.o_groups * c.o_lora,
        c.hidden,
    ));
    if c.is_backbone(layer) && c.is_kv_source(layer) {
        g.push(GroupSpec::new(
            Proj::CompWkv,
            "attn.compressor.wkv",
            Split::Whole,
            c.hidden,
            c.head_dim,
        ));
        if c.compress_ratio(layer) > 1 {
            g.push(GroupSpec::new(
                Proj::CompWgate,
                "attn.compressor.wgate",
                Split::Whole,
                c.hidden,
                c.head_dim,
            ));
        }
        g.push(GroupSpec::new(
            Proj::IxWk,
            "attn.indexer.wk",
            Split::Whole,
            c.head_dim,
            c.index_dim,
        ));
    }
    if c.is_backbone(layer) && c.is_index_source(layer) {
        g.push(GroupSpec::new(
            Proj::IxWqB,
            "attn.indexer.wq_b",
            Split::Whole,
            c.q_lora,
            c.index_heads * c.index_dim,
        ));
    }
    if has_shared {
        g.push(GroupSpec::new(
            Proj::SharedW1,
            "ffn.shared_experts.w1",
            Split::Col,
            c.hidden,
            c.expert_width,
        ));
        g.push(GroupSpec::new(
            Proj::SharedW2,
            "ffn.shared_experts.w2",
            Split::Row,
            c.expert_width,
            c.hidden,
        ));
        g.push(GroupSpec::new(
            Proj::SharedW3,
            "ffn.shared_experts.w3",
            Split::Col,
            c.hidden,
            c.expert_width,
        ));
    }
    if c.is_engram(layer) {
        g.push(GroupSpec::new(
            Proj::EngramWkv,
            "engram.wkv",
            Split::Whole,
            c.hash_cols() * c.engram_head_dim,
            (c.engram_max_ngram + 1) * c.hidden,
        ));
    }
    Ok(g)
}

/// The group's full name under `block`.
pub fn group_name(spec: GroupSpec, block: &str) -> String {
    if spec.proj == Proj::WoA {
        format!("{block}.{}.{}", spec.suffix, spec.slice)
    } else {
        format!("{block}.{}", spec.suffix)
    }
}

/// TF_DSV41_FLOAT_LINEAR: the float matrix a pack may keep for a whole projection in place of its EXL3 group.
pub fn plain_of(spec: GroupSpec) -> Option<NativeSpec> {
    if spec.split != Split::Whole {
        return None;
    }
    let suffix = match spec.proj {
        Proj::WqA => "attn.wq_a.weight",
        Proj::CompWkv => "attn.compressor.wkv.weight",
        Proj::CompWgate => "attn.compressor.wgate.weight",
        Proj::IxWk => "attn.indexer.wk.weight",
        Proj::IxWqB => "attn.indexer.wq_b.weight",
        Proj::EngramWkv => "engram.wkv.weight",
        _ => return None,
    };
    // `.half` is the indexer weights_proj's own storage rule: bf16 or fp16 in the pack, bf16 values in the forward
    Some(NativeSpec::m(suffix, Store::Half, spec.n, spec.k))
}

/// The release's own projections of a block: whole matrices, each with a `.scale` beside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ReleaseSpec {
    pub proj: ReleaseProj,
    pub suffix: &'static str,
    pub k: u32,
    pub n: u32,
}

/// The release's projections of a block, in the forward's order; wo_a is whole and the Engram table is a row.
pub fn release_blocks(c: &Config, layer: u32, has_shared: bool) -> Vec<ReleaseSpec> {
    let mut r = Vec::new();
    let per_group_k = c.heads / c.o_groups * c.head_dim;
    r.push(ReleaseSpec { proj: ReleaseProj::WqA, suffix: "attn.wq_a", k: c.hidden, n: c.q_lora });
    r.push(ReleaseSpec { proj: ReleaseProj::Wkv, suffix: "attn.wkv", k: c.hidden, n: c.head_dim });
    r.push(ReleaseSpec {
        proj: ReleaseProj::WqB,
        suffix: "attn.wq_b",
        k: c.q_lora,
        n: c.heads * c.head_dim,
    });
    r.push(ReleaseSpec { proj: ReleaseProj::WoA, suffix: "attn.wo_a", k: per_group_k, n: c.o_lora });
    r.push(ReleaseSpec {
        proj: ReleaseProj::WoB,
        suffix: "attn.wo_b",
        k: c.o_groups * c.o_lora,
        n: c.hidden,
    });
    if c.is_backbone(layer) && c.is_kv_source(layer) {
        r.push(ReleaseSpec {
            proj: ReleaseProj::CompWkv,
            suffix: "attn.compressor.wkv",
            k: c.hidden,
            n: c.head_dim,
        });
        if c.compress_ratio(layer) > 1 {
            r.push(ReleaseSpec {
                proj: ReleaseProj::CompWgate,
                suffix: "attn.compressor.wgate",
                k: c.hidden,
                n: c.head_dim,
            });
        }
        r.push(ReleaseSpec {
            proj: ReleaseProj::IxWk,
            suffix: "attn.indexer.wk",
            k: c.head_dim,
            n: c.index_dim,
        });
    }
    if c.is_backbone(layer) && c.is_index_source(layer) {
        r.push(ReleaseSpec {
            proj: ReleaseProj::IxWqB,
            suffix: "attn.indexer.wq_b",
            k: c.q_lora,
            n: c.index_heads * c.index_dim,
        });
    }
    if has_shared {
        r.push(ReleaseSpec {
            proj: ReleaseProj::SharedW1,
            suffix: "ffn.shared_experts.w1",
            k: c.hidden,
            n: c.expert_width,
        });
        r.push(ReleaseSpec {
            proj: ReleaseProj::SharedW2,
            suffix: "ffn.shared_experts.w2",
            k: c.expert_width,
            n: c.hidden,
        });
        r.push(ReleaseSpec {
            proj: ReleaseProj::SharedW3,
            suffix: "ffn.shared_experts.w3",
            k: c.hidden,
            n: c.expert_width,
        });
    }
    if c.is_engram(layer) {
        r.push(ReleaseSpec { proj: ReleaseProj::EngramWkv, suffix: "engram.wkv", k: 0, n: 0 });
        r.push(ReleaseSpec { proj: ReleaseProj::EngramEmbed, suffix: "engram.embed", k: 0, n: 0 });
    }
    r
}

pub fn expert_name(block: &str, e: u32, p: ExpertProj) -> String {
    format!("{block}.ffn.experts.{e}.{}", p.as_str())
}

/// Which dtypes a native tensor may be stored in; the loader converts to what the forward holds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Store {
    Param,
    /// norms: bf16 in the pack (fp32 in the forward), fp32 accepted
    Norm,
    /// fp32 only (sinks, hc_*)
    F32,
    /// router bias: fp32, or fp16 / bf16 widened exactly to fp32 (some packs store the MTP biases in fp16)
    Bias,
    /// fp16 or bf16, rounded to bf16 once (router gate, indexer weights_proj, Markov heads)
    Half,
}

impl Store {
    pub fn accepts(self, d: DType) -> bool {
        match self {
            Store::Param => matches!(d, DType::Bf16 | DType::F32 | DType::F16),
            Store::Norm => matches!(d, DType::Bf16 | DType::F32),
            Store::F32 => matches!(d, DType::F32),
            Store::Bias => matches!(d, DType::F32 | DType::F16 | DType::Bf16),
            Store::Half => matches!(d, DType::Bf16 | DType::F16),
        }
    }
}

/// How a rank holds a native tensor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slice {
    Whole,
    Heads,
    VocabRows,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NativeSpec {
    pub suffix: &'static str,
    pub store: Store,
    pub shape: [u32; 2],
    pub rank: u8,
    pub slice: Slice,
}

impl NativeSpec {
    pub fn v(suffix: &'static str, store: Store, n: u32) -> Self {
        Self {
            suffix,
            store,
            shape: [n, 0],
            rank: 1,
            slice: Slice::Whole,
        }
    }

    pub fn m(suffix: &'static str, store: Store, r: u32, cols: u32) -> Self {
        Self {
            suffix,
            store,
            shape: [r, cols],
            rank: 2,
            slice: Slice::Whole,
        }
    }

    pub fn dims(&self) -> &[u32] {
        &self.shape[..self.rank as usize]
    }
}

/// A block's native tensors: norms, mHC mixers, the sink, compressor / indexer pieces, the router, Engram's q.k.
pub fn block_natives(c: &Config, layer: u32) -> Vec<NativeSpec> {
    block_natives_with_bias(c, layer, false)
}

pub fn block_natives_with_bias(c: &Config, layer: u32, image_bias: bool) -> Vec<NativeSpec> {
    let mut n = Vec::new();
    let hc = c.hc_mult;
    let mix = (2 + hc) * hc; // pre (hc), post (hc) and the hc x hc residual mix
    n.push(NativeSpec::v("attn_norm.weight", Store::Norm, c.hidden));
    n.push(NativeSpec::v("ffn_norm.weight", Store::Norm, c.hidden));
    for w in ["attn", "ffn"] {
        let fn_name: &'static str = if w == "attn" { "hc_attn_fn" } else { "hc_ffn_fn" };
        let base_name: &'static str = if w == "attn" { "hc_attn_base" } else { "hc_ffn_base" };
        let scale_name: &'static str = if w == "attn" { "hc_attn_scale" } else { "hc_ffn_scale" };
        n.push(NativeSpec::m(fn_name, Store::F32, mix, hc * c.hidden));
        n.push(NativeSpec::v(base_name, Store::F32, mix));
        n.push(NativeSpec::v(scale_name, Store::F32, 3));
    }
    n.push(NativeSpec::v("attn.q_norm.weight", Store::Norm, c.q_lora));
    n.push(NativeSpec::v("attn.kv_norm.weight", Store::Norm, c.head_dim));
    let mut sink = NativeSpec::v("attn.attn_sink", Store::F32, c.heads);
    sink.slice = Slice::Heads;
    n.push(sink);
    if c.is_backbone(layer) && c.is_kv_source(layer) {
        n.push(NativeSpec::v(
            "attn.compressor.norm.weight",
            Store::Norm,
            c.head_dim,
        ));
        n.push(NativeSpec::v(
            "attn.indexer.k_norm.weight",
            Store::Norm,
            c.index_dim,
        ));
    }
    if c.is_backbone(layer) && c.is_index_source(layer) {
        n.push(NativeSpec::m(
            "attn.indexer.weights_proj.weight",
            Store::Half,
            c.index_heads,
            c.hidden,
        ));
    }
    let ex = c.experts_of(layer);
    n.push(NativeSpec::m("ffn.gate.weight", Store::Half, ex.0, c.hidden));
    n.push(NativeSpec::v("ffn.gate.bias", Store::Bias, ex.0));
    if image_bias && c.is_backbone(layer) {
        n.push(NativeSpec::v("ffn.gate.bias_vl", Store::Bias, ex.0));
    }
    if c.is_engram(layer) {
        n.push(NativeSpec::m("engram.q_weight", Store::Param, hc, c.hidden));
        n.push(NativeSpec::m("engram.k_weight", Store::Param, hc, c.hidden));
    }
    n
}

pub fn embedding(c: &Config) -> NativeSpec {
    let mut embed = NativeSpec::m("embed.weight", Store::Half, c.vocab, c.hidden);
    embed.slice = Slice::VocabRows;
    embed
}

/// Model-level tensors outside the blocks: this rank's vocabulary rows, the final norm (the head is an EXL3 group).
pub fn top_natives(c: &Config) -> Vec<NativeSpec> {
    vec![
        embedding(c),
        NativeSpec::v("norm.weight", Store::Norm, c.hidden),
    ]
}

pub const HEAD: GroupSpec = GroupSpec {
    proj: Proj::WqA,
    suffix: "head",
    slice: 0,
    split: Split::Col,
    k: 0,
    n: 0,
};

/// DSpark's heads beside its blocks (the latest mtp.i that has each).
pub fn dspark_natives(c: &Config) -> Vec<NativeSpec> {
    vec![
        NativeSpec::v("main_norm.weight", Store::Norm, c.hidden),
        NativeSpec::v("norm.weight", Store::Norm, c.hidden),
        NativeSpec::m(
            "markov_head.embed.weight",
            Store::Half,
            c.vocab,
            c.dspark_markov_rank,
        ),
        NativeSpec::m(
            "markov_head.head.weight",
            Store::Half,
            c.vocab,
            c.dspark_markov_rank,
        ),
    ]
}

/// The optional confidence head: [D + r] values in any shape, fp32 or fp16 / bf16 widened exactly to fp32.
pub const DSPARK_CONFIDENCE: &str = "confidence_head.proj.weight";
pub const DSPARK_MAIN_PROJ: &str = "main_proj";

/// Names the text engine never reads: vision tower, image markers, image routing bias, bf16 copies of EXL3 groups.
pub fn ignored(name: &str, has: impl Fn(&str) -> bool) -> bool {
    for p in ["vision.", "aligner.", "image_"] {
        if name.starts_with(p) {
            return true;
        }
    }
    if name.ends_with(".ffn.gate.bias_vl") || name.ends_with(".attn.compressor.ape") {
        return true;
    }
    if name.ends_with(".weight") {
        let base = &name[..name.len() - ".weight".len()];
        let sib = format!("{base}.trellis");
        return has(&sib);
    }
    false
}
