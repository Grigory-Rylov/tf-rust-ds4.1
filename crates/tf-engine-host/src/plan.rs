//! A rank's weights planned from the pack's headers alone: group TP parts, routed layouts, byte totals, coverage.
//! Mirrors `plan.zig` + `plan_release.zig`.

use std::collections::HashSet;

use tf_config::{Config, Format, Mode};
use tf_safetensors::DType;

use crate::exl3_layout::{Exl3LayoutError, Group, Layout, Part, Split};
use crate::mesh_shard::Error as ShardError;
use crate::names;
use crate::pack::{Info, Pack, PackError};
use crate::partition::{self, PartitionError, Share};
use crate::projection::{self, Projection, ProjectionError};
use crate::stage_range::{self, Rank as StageRank, StageError};

#[derive(thiserror::Error, Clone, Debug, PartialEq, Eq)]
pub enum PlanError {
    #[error("BadWorld")]
    BadWorld,
    #[error("BadStagePlan")]
    BadStagePlan,
    #[error("LayerOutOfBounds")]
    LayerOutOfBounds,
    #[error("UnexpectedShape")]
    UnexpectedShape,
    #[error("UnexpectedTensor")]
    UnexpectedTensor,
    #[error("SplitNotOnBlocks")]
    SplitNotOnBlocks,
    #[error("SplitNotEven")]
    SplitNotEven,
    #[error("CodebooksDiffer")]
    CodebooksDiffer,
    #[error("MissingTensor")]
    MissingTensor,
    #[error("UnsupportedCudaStage")]
    UnsupportedCudaStage,
    #[error("NotEngram")]
    NotEngram,
    #[error("UnsupportedDenseProjection")]
    UnsupportedDenseProjection,
    #[error("UnsupportedPackedScales")]
    UnsupportedPackedScales,
    #[error("UnsupportedProjection")]
    UnsupportedProjection,
    #[error("BadTrellis")]
    BadTrellis,
    #[error("BadMarker")]
    BadMarker,
    #[error("UnsupportedBias")]
    UnsupportedBias,
    #[error("AmbiguousScales")]
    AmbiguousScales,
    #[error("BadScales")]
    BadScales,
    #[error("{0}")]
    Pack(PackError),
    #[error("{0}")]
    Projection(ProjectionError),
    #[error("{0}")]
    Layout(Exl3LayoutError),
    #[error("{0}")]
    Partition(PartitionError),
    #[error("{0}")]
    Shard(ShardError),
    #[error("{0}")]
    Stage(#[from] StageError),
}

impl From<PackError> for PlanError {
    fn from(e: PackError) -> Self {
        match e {
            PackError::MissingTensor => PlanError::MissingTensor,
            PackError::BadMarker => PlanError::BadMarker,
            other => PlanError::Pack(other),
        }
    }
}

impl From<ProjectionError> for PlanError {
    fn from(e: ProjectionError) -> Self {
        match e {
            ProjectionError::Pack(p) => PlanError::from(p),
            ProjectionError::Layout(l) => PlanError::Layout(l),
            ProjectionError::UnsupportedDenseProjection => PlanError::UnsupportedDenseProjection,
            ProjectionError::UnsupportedPackedScales => PlanError::UnsupportedPackedScales,
            ProjectionError::UnsupportedProjection => PlanError::UnsupportedProjection,
            ProjectionError::AmbiguousScales => PlanError::AmbiguousScales,
            ProjectionError::BadScales => PlanError::BadScales,
            ProjectionError::MissingTensor => PlanError::MissingTensor,
            ProjectionError::BadTrellis => PlanError::BadTrellis,
            ProjectionError::UnsupportedBias => PlanError::UnsupportedBias,
            ProjectionError::BadMarker => PlanError::BadMarker,
        }
    }
}

impl From<Exl3LayoutError> for PlanError {
    fn from(e: Exl3LayoutError) -> Self {
        match e {
            Exl3LayoutError::BadTrellis => PlanError::BadTrellis,
            Exl3LayoutError::SplitNotOnBlocks => PlanError::SplitNotOnBlocks,
            other => PlanError::Layout(other),
        }
    }
}

impl From<PartitionError> for PlanError {
    fn from(e: PartitionError) -> Self {
        match e {
            PartitionError::SplitNotOnBlocks => PlanError::SplitNotOnBlocks,
            other => PlanError::Partition(other),
        }
    }
}

impl From<ShardError> for PlanError {
    fn from(e: ShardError) -> Self {
        match e {
            ShardError::NotOnUnits => PlanError::SplitNotOnBlocks,
            other => PlanError::Shard(other),
        }
    }
}
/// An EXL3 group as stored and the rank's part of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exl3Form {
    pub full: Group,
    pub part: Part,
    /// marker tensor (mul1 / mcg) whose value picks the codebook at load; null: the 3-instruction default
    pub marker: Option<String>,
}

/// The release's FP8 matrix [N][K] (E4M3, one E8M0 scale a 32x32 block) and the rank's rows and columns of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Fp8Form {
    pub weight: Info,
    pub scale: Info,
    pub n: u32,
    pub k: u32,
    pub rows: Share,
    pub cols: Share,
}

/// The release's BF16 matrix [N][K] as stored and the rank's rows and columns of it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bf16Form {
    pub weight: Info,
    pub n: u32,
    pub k: u32,
    pub rows: Share,
    pub cols: Share,
}

/// How a planned projection stores its weights.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Form {
    Exl3(Exl3Form),
    Fp8Block(Fp8Form),
    Bf16(Bf16Form),
}

/// One projection of the rank: its stored name, split and form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GroupPlan {
    pub proj: names::Proj,
    pub prefix: String,
    pub split: Split,
    pub form: Form,
    /// wo_a: the global group index this slice is
    pub slice: u32,
}

impl GroupPlan {
    /// The rank's bytes of this projection as stored.
    pub fn bytes(&self) -> u64 {
        match &self.form {
            Form::Exl3(f) => f.part.bytes(),
            Form::Fp8Block(f) => {
                f.rows.len as u64 * f.cols.len as u64
                    + (f.rows.len / 32) as u64 * (f.cols.len / 32) as u64
            }
            Form::Bf16(f) => 2 * f.rows.len as u64 * f.cols.len as u64,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NativePlan {
    pub name: String,
    pub info: Info,
    pub slice: names::Slice,
    /// bytes of the rank's slice as stored
    pub bytes: u64,
}

/// Routed EXL3 experts: each expert's group part, their layout on the device, and the stored prefixes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Exl3Experts {
    pub parts: Vec<Part>,
    pub prefixes: Vec<String>,
    pub layout: Layout,
}

/// The release's routed experts [E][N][K/2] (E2M1 pairs, one E8M0 scale per 32 of K) and the rank's rows and columns.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mx4Experts {
    /// the layer's experts in all
    pub count: u32,
    /// the expert ids this rank holds, in local slot order (all of them at expert degree 1)
    pub ids: Share,
    pub n: u32,
    pub k: u32,
    pub rows: Share,
    pub cols: Share,
}

impl Mx4Experts {
    /// The rank's bytes of every expert: codes, then one scale per 32 of its columns.
    pub fn bytes(&self) -> u64 {
        let one = self.rows.len as u64 * self.cols.len as u64;
        self.ids.len as u64 * (one / 2 + one / 32)
    }
}

/// How a routed projection's experts are stored.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExpertsForm {
    Exl3(Exl3Experts),
    Mxfp4(Mx4Experts),
}

/// One routed projection of the rank.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertsPlan {
    pub proj: names::ExpertProj,
    pub form: ExpertsForm,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LayerPlan {
    pub index: u32,
    pub prefix: String,
    pub mode: Mode,
    pub groups: Vec<GroupPlan>,
    pub natives: Vec<NativePlan>,
    pub experts: [ExpertsPlan; 3],
    /// experts whose gate (w1) and up (w3) widths differ: x3gm cannot fuse them, the block goes to x3pf / grouped
    pub gate_up_mismatch: u32,
}

impl LayerPlan {
    /// Routed trellis bytes plus the shared expert's: the quant repo's `rank_bytes`.
    pub fn expert_bytes(&self) -> u64 {
        let mut n: u64 = 0;
        for e in &self.experts {
            n += match &e.form {
                ExpertsForm::Exl3(x) => x.layout.trellis_bytes(),
                ExpertsForm::Mxfp4(x) => x.bytes(),
            };
        }
        for g in &self.groups {
            if matches!(
                g.proj,
                names::Proj::SharedW1 | names::Proj::SharedW2 | names::Proj::SharedW3
            ) {
                n += match &g.form {
                    Form::Exl3(f) => f.part.trellis.bytes(),
                    _ => g.bytes(),
                };
            }
        }
        n
    }

    /// Everything the rank holds for the block as stored: trellises, suh/svh, natives.
    pub fn bytes(&self) -> u64 {
        let mut n: u64 = 0;
        for g in &self.groups {
            n += g.bytes();
        }
        for v in &self.natives {
            n += v.bytes;
        }
        for e in &self.experts {
            match &e.form {
                ExpertsForm::Exl3(x) => {
                    n += x.layout.trellis_bytes();
                    for p in &x.parts {
                        n += p.suh.bytes() + p.svh.bytes();
                    }
                }
                ExpertsForm::Mxfp4(x) => n += x.bytes(),
            }
        }
        n
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Dspark {
    pub main_proj: GroupPlan,
    pub natives: Vec<NativePlan>,
    pub confidence: Option<NativePlan>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub rank: u32,
    pub world: u32,
    pub layers: Vec<LayerPlan>,
    pub top: Vec<NativePlan>,
    /// null when only some blocks were planned
    pub head: Option<GroupPlan>,
    pub dspark: Option<Dspark>,
    /// stored names neither planned nor on the ignore list (the loader refuses a pack with any)
    pub leftovers: Vec<String>,
}

impl Plan {
    pub fn bytes(&self) -> u64 {
        let mut n: u64 = self.head.as_ref().map_or(0, |h| h.bytes());
        for v in &self.top {
            n += v.bytes;
        }
        for l in &self.layers {
            n += l.bytes();
        }
        if let Some(d) = &self.dspark {
            n += d.main_proj.bytes();
            for v in &d.natives {
                n += v.bytes;
            }
            if let Some(c) = &d.confidence {
                n += c.bytes;
            }
        }
        n
    }
}

#[derive(Clone, Debug, Default)]
pub struct Options {
    pub rank: u32,
    pub world: u32,
    /// plan only these blocks (single-layer runs, header dumps): no top tensors, head, DSpark or coverage; null: all
    pub blocks: Option<Vec<u32>>,
    /// with `blocks`: also the vocabulary rows, the final norm and the head (a window's finish)
    pub top: bool,
    /// with `blocks`: only the vocabulary embedding rows (no final norm, head, or DSpark; used by front stages)
    pub embed_only: bool,
    /// with `blocks` and `top`: also DSpark's heads (main_proj, its norms, the Markov and confidence heads)
    pub dspark: bool,
    /// TF_DSV41_FLOAT_LINEAR: a backbone projection the pack keeps as a float matrix alone is a native, not a group
    pub float_linear: bool,
    /// Native image prefill routes backbone rows with a separate, replicated router bias.
    pub image_bias: bool,
}

pub struct Builder<'a> {
    pub c: &'a Config,
    pub pack: &'a Pack,
    pub o: Options,
    pub used: HashSet<String>,
}

impl<'a> Builder<'a> {
    pub fn new(c: &'a Config, pack: &'a Pack, o: Options) -> Self {
        Self {
            c,
            pack,
            o,
            used: HashSet::new(),
        }
    }

    pub fn mark(&mut self, name: &str) -> Result<(), PlanError> {
        if !self.pack.has(name) {
            return Err(PlanError::MissingTensor);
        }
        self.used.insert(name.to_string());
        Ok(())
    }

    pub fn group(
        &mut self,
        proj: names::Proj,
        prefix: &str,
        split: Split,
        k: u32,
        n: u32,
    ) -> Result<GroupPlan, PlanError> {
        let g = projection::cuda_group(self.pack, prefix)?;
        if (k != 0 && g.k() != k) || (n != 0 && g.n() != n) {
            return Err(PlanError::UnexpectedShape);
        }
        for part in ["trellis", "suh", "svh"] {
            self.mark(&format!("{prefix}.{part}"))?;
        }
        let marker = self.pack.marker(prefix)?;
        if let Some(m) = &marker {
            self.mark(m)?;
        }
        let form = Exl3Form {
            full: g,
            part: self.part_of(proj, g, split)?,
            marker,
        };
        Ok(GroupPlan {
            proj,
            prefix: prefix.to_string(),
            split,
            form: Form::Exl3(form),
            slice: 0,
        })
    }

    /// The rank's part of a group: `wq_b` and `wo_b` follow the output groups, everything else whole blocks.
    fn part_of(
        &self,
        proj: names::Proj,
        g: Group,
        split: Split,
    ) -> Result<Part, PlanError> {
        if proj == names::Proj::WqB || proj == names::Proj::WoB {
            return Ok(partition::output_group(
                g,
                split,
                self.c.o_groups,
                self.o.rank,
                self.o.world,
            )?);
        }
        Ok(partition::group(g, split, self.o.rank, self.o.world)?)
    }

    pub fn native(
        &mut self,
        name: &str,
        spec: names::NativeSpec,
    ) -> Result<NativePlan, PlanError> {
        let info = self.pack.need(name)?;
        let want = spec.dims();
        let mut ok = spec.store.accepts(info.dtype) && info.rank as usize == want.len();
        if ok {
            for (&w, &d) in want.iter().zip(info.dims()) {
                ok = ok && w as usize == d;
            }
        }
        if !ok {
            return Err(PlanError::UnexpectedTensor);
        }
        self.mark(name)?;
        let bytes = match spec.slice {
            names::Slice::Whole => info.nbytes,
            names::Slice::VocabRows => {
                let s = partition::share(
                    info.shape[0] as u32,
                    self.o.rank as usize,
                    self.o.world as usize,
                )?;
                info.nbytes / info.shape[0] as u64 * s.len as u64
            }
            names::Slice::Heads => {
                let s = partition::output_share(
                    info.shape[0] as u32,
                    self.c.o_groups,
                    self.o.rank as usize,
                    self.o.world as usize,
                )
                .map_err(|_| PlanError::SplitNotEven)?;
                info.nbytes / info.shape[0] as u64 * s.len as u64
            }
        };
        Ok(NativePlan {
            name: name.to_string(),
            info,
            slice: spec.slice,
            bytes,
        })
    }

    fn experts(
        &mut self,
        block: &str,
        index: u32,
        proj: names::ExpertProj,
    ) -> Result<ExpertsPlan, PlanError> {
        let count = self.c.experts_of(index).0;
        let kn = proj.kn(self.c);
        let mut parts = Vec::with_capacity(count as usize);
        let mut prefixes = Vec::with_capacity(count as usize);
        let mut codebook_marker: Option<bool> = None;
        for e in 0..count {
            let name = names::expert_name(block, e, proj);
            let g = self.group(names::Proj::WqA, &name, proj.split(), kn[0], kn[1])?;
            let has = matches!(&g.form, Form::Exl3(f) if f.marker.is_some());
            if let Some(m) = codebook_marker {
                if m != has {
                    return Err(PlanError::CodebooksDiffer);
                }
            }
            codebook_marker = Some(has);
            match g.form {
                Form::Exl3(f) => {
                    parts.push(f.part);
                    prefixes.push(g.prefix);
                }
                _ => unreachable!(),
            }
        }
        let layout = Layout::of(&parts)?;
        Ok(ExpertsPlan {
            proj,
            form: ExpertsForm::Exl3(Exl3Experts {
                parts,
                prefixes,
                layout,
            }),
        })
    }

    /// Whether the pack stores `prefix` as a float `.weight` alone: no trellis, and no rotation scales to apply.
    fn plain_only(&self, prefix: &str) -> bool {
        for part in ["trellis", "suh", "svh", "su", "sv"] {
            if self.pack.has(&format!("{prefix}.{part}")) {
                return false;
            }
        }
        self.pack.has(&format!("{prefix}.weight"))
    }

    /// The float matrix `s` is kept as instead of its EXL3 group; null when the setting is off or the group stands.
    pub fn plain_spec(
        &self,
        s: names::GroupSpec,
        index: u32,
        name: &str,
    ) -> Option<names::NativeSpec> {
        if !self.o.float_linear || !self.c.is_backbone(index) {
            return None;
        }
        let spec = names::plain_of(s)?;
        if self.plain_only(name) {
            Some(spec)
        } else {
            None
        }
    }

    fn layer(&mut self, index: u32) -> Result<LayerPlan, PlanError> {
        if self.c.format == Format::ReleaseFp8 {
            return crate::plan_release::layer(self, index);
        }
        let block = names::block_prefix(self.c, index);
        let has_shared = self
            .pack
            .has(&format!("{block}.ffn.shared_experts.w1.trellis"));
        let specs = names::block_groups(
            self.c,
            index,
            self.o.rank,
            self.o.world,
            has_shared,
        )?;
        let mut nspecs = names::block_natives_with_bias(self.c, index, self.o.image_bias);
        let mut kept: Vec<GroupPlan> = Vec::with_capacity(specs.len());
        for s in specs {
            let name = names::group_name(s, &block);
            if let Some(spec) = self.plain_spec(s, index, &name) {
                nspecs.push(spec);
                continue;
            }
            let mut g = self.group(s.proj, &name, s.split, s.k, s.n)?;
            g.slice = s.slice;
            kept.push(g);
        }
        let mut natives = Vec::with_capacity(nspecs.len());
        for s in nspecs {
            let name = format!("{block}.{}", s.suffix);
            natives.push(self.native(&name, s)?);
        }
        // the other ranks' wo_a groups are theirs to read: mark them so coverage holds on every rank
        for g in 0..self.c.o_groups {
            let pre = format!("{block}.attn.wo_a.slice.{g}");
            for part in ["trellis", "suh", "svh"] {
                self.mark(&format!("{pre}.{part}"))?;
            }
            if let Some(m) = self.pack.marker(&pre)? {
                self.mark(&m)?;
            }
        }
        let w1 = self.experts(&block, index, names::ExpertProj::W1)?;
        let w2 = self.experts(&block, index, names::ExpertProj::W2)?;
        let w3 = self.experts(&block, index, names::ExpertProj::W3)?;
        let mut gate_up_mismatch = 0u32;
        if let (ExpertsForm::Exl3(a), ExpertsForm::Exl3(b)) = (&w1.form, &w3.form) {
            for (&x, &y) in a.layout.words.iter().zip(&b.layout.words) {
                if x != y {
                    gate_up_mismatch += 1;
                }
            }
        }
        Ok(LayerPlan {
            index,
            prefix: block,
            mode: self.c.mode(index),
            groups: kept,
            natives,
            experts: [w1, w2, w3],
            gate_up_mismatch,
        })
    }

    /// The latest mtp.i holding `suffix` (as a tensor, a group or a .weight).
    fn find_dspark(&self, suffix: &str) -> Option<String> {
        let mut i = self.c.mtp_layers;
        while i > 0 {
            i -= 1;
            let base = format!("mtp.{i}.{suffix}");
            for ext in ["", ".trellis", ".weight"] {
                if self.pack.has(&format!("{base}{ext}")) {
                    return Some(base);
                }
            }
        }
        None
    }

    fn dspark(&mut self) -> Result<Option<Dspark>, PlanError> {
        if self.c.mtp_layers == 0 {
            return Ok(None);
        }
        let Some(mp) = self.find_dspark(names::DSPARK_MAIN_PROJ) else {
            return Ok(None);
        };
        let main_proj = if self.c.format == Format::ReleaseFp8 {
            crate::plan_release::group(
                self,
                names::Proj::WqA,
                &mp,
                Split::Whole,
                None,
                None,
                [self.c.hidden, 3 * self.c.hidden],
            )?
        } else {
            self.group(
                names::Proj::WqA,
                &mp,
                Split::Whole,
                3 * self.c.hidden,
                self.c.hidden,
            )?
        };
        let specs = names::dspark_natives(self.c);
        let mut natives = Vec::with_capacity(specs.len());
        for s in specs {
            let stem = &s.suffix[..s.suffix.len() - ".weight".len()];
            let alt: Option<&str> = if stem == "markov_head.embed" {
                Some("markov_head.markov_w1")
            } else if stem == "markov_head.head" {
                Some("markov_head.markov_w2")
            } else {
                None
            };
            let base = self
                .find_dspark(stem)
                .or_else(|| alt.and_then(|a| self.find_dspark(a)))
                .ok_or(PlanError::MissingTensor)?;
            let name = format!("{base}.weight");
            natives.push(self.native(&name, s)?);
        }
        let mut confidence: Option<NativePlan> = None;
        if let Some(base) = self.find_dspark("confidence_head.proj") {
            let name = format!("{base}.weight");
            let info = self.pack.need(&name)?;
            let mut n: u64 = 1;
            for &d in info.dims() {
                n *= d as u64;
            }
            if (info.dtype != DType::F32 && info.dtype != DType::Bf16 && info.dtype != DType::F16)
                || n != self.c.hidden as u64 + self.c.dspark_markov_rank as u64
            {
                return Err(PlanError::UnexpectedTensor);
            }
            self.mark(&name)?;
            confidence = Some(NativePlan {
                name,
                info,
                slice: names::Slice::Whole,
                bytes: info.nbytes,
            });
        }
        Ok(Some(Dspark {
            main_proj,
            natives,
            confidence,
        }))
    }
}

/// Heads split by whole output groups; expert and vocabulary slices keep whole 128-column blocks.
pub fn build(c: &Config, pack: &Pack, o: Options) -> Result<Plan, PlanError> {
    if o.world == 0 || o.rank >= o.world {
        return Err(PlanError::BadWorld);
    }
    if o.world != 3
        && (c.heads % o.world != 0 || c.o_groups % o.world != 0)
    {
        return Err(PlanError::BadWorld);
    }
    partition::output_groups(c.o_groups, o.rank as usize, o.world as usize)
        .map_err(|_| PlanError::BadWorld)?;
    partition::share(c.vocab, o.rank as usize, o.world as usize)
        .map_err(|_| PlanError::BadWorld)?;
    partition::expert_share(c, o.rank as usize, o.world as usize)
        .map_err(|_| PlanError::BadWorld)?;
    let full = o.blocks.is_none();
    if o.embed_only && (full || o.top || o.dspark) {
        return Err(PlanError::BadStagePlan);
    }
    let mut b = Builder::new(c, pack, o.clone());
    let indices: Vec<u32> = match &o.blocks {
        Some(bl) => bl.clone(),
        None => (0..c.all_layers()).collect(),
    };
    let mut layers = Vec::with_capacity(indices.len());
    for index in indices {
        if index >= c.all_layers() {
            return Err(PlanError::LayerOutOfBounds);
        }
        layers.push(b.layer(index)?);
    }
    let mut top: Vec<NativePlan> = Vec::new();
    let mut head: Option<GroupPlan> = None;
    let mut ds: Option<Dspark> = None;
    if full || o.top {
        for s in names::top_natives(c) {
            let v = b.native(s.suffix, s)?;
            top.push(v);
        }
        head = Some(if c.format == Format::ReleaseFp8 {
            crate::plan_release::head(&mut b)?
        } else {
            b.group(
                names::Proj::WqA,
                names::HEAD.suffix,
                Split::Col,
                c.hidden,
                c.vocab,
            )?
        });
        if full || o.dspark {
            ds = b.dspark()?;
        }
    } else if o.embed_only {
        let embed = names::embedding(c);
        top.push(b.native(embed.suffix, embed)?);
    }
    let mut leftovers: Vec<String> = Vec::new();
    if full {
        for (k, _) in pack.entries() {
            if b.used.contains(k) || names::ignored(k, |s| pack.has(s)) {
                continue;
            }
            leftovers.push(k.to_string());
        }
    }
    Ok(Plan {
        rank: o.rank,
        world: o.world,
        layers,
        top,
        head,
        dspark: ds,
        leftovers,
    })
}

/// A CUDA stage holds its complete layer range. The first owns the embedding and neither owns the output head.
pub fn build_stage(
    c: &Config,
    local: &Pack,
    rank: StageRank,
) -> Result<Plan, PlanError> {
    if rank == StageRank::Studio {
        return Err(PlanError::UnsupportedCudaStage);
    }
    stage_range::validate(c)?;
    let range = stage_range::RANGES[rank.index()];
    let layers: Vec<u32> = (range.first..range.end).collect();
    build(
        c,
        local,
        Options {
            rank: 0,
            world: 1,
            blocks: Some(layers),
            embed_only: rank == StageRank::SparkA,
            ..Options::default()
        },
    )
}

/// TP=2 (or TP=1) front stage: layers 0..31 with embedding, no final norm, head, or DSpark.
pub fn build_front_tp(
    c: &Config,
    local: &Pack,
    rank: u32,
    world: u32,
    float_linear: bool,
) -> Result<Plan, PlanError> {
    stage_range::validate(c)?;
    let layers: Vec<u32> = (0..stage_range::FRONT_END).collect();
    build(
        c,
        local,
        Options {
            rank,
            world,
            blocks: Some(layers),
            embed_only: true,
            float_linear,
            ..Options::default()
        },
    )
}

/// Shared storage owners borrow the Pack; the plan owns its list and prefixes. Backends check capabilities explicitly.
#[derive(Clone, Debug)]
pub struct CheckpointPlan {
    pub projections: Vec<(String, Projection)>,
}

impl CheckpointPlan {
    pub fn init(pack: &Pack, prefixes: &[&str]) -> Result<CheckpointPlan, PlanError> {
        let mut projections = Vec::with_capacity(prefixes.len());
        for &prefix in prefixes {
            projections.push((prefix.to_string(), projection::read(pack, prefix)?));
        }
        Ok(CheckpointPlan { projections })
    }
}

