//! The release format's rank plan: FP8 and BF16 projections, MXFP4 experts, and the Engram tables left on disk.
//! Mirrors `plan_release.zig`.

use crate::engram_tables;
use crate::exl3_layout::Split;
use crate::mesh_shard::tensor_group;
use crate::names;
use crate::partition::Share;
use crate::plan::{
    Bf16Form, Builder, ExpertsForm, ExpertsPlan, Form, Fp8Form, GroupPlan, LayerPlan, Mx4Experts,
    PlanError,
};
use crate::projection::{self, Release};
use crate::release_shard::Cuts;

fn whole(n: u32) -> Share {
    Share { lo: 0, len: n }
}

fn mark_as(b: &mut Builder<'_>, prefix: &str, suffix: &str) -> Result<(), PlanError> {
    b.mark(&format!("{prefix}{suffix}"))
}

/// A release projection `prefix` of stored N x K `want` (0: unchecked), the rank's `rows` and `cols` (null: all).
pub fn group(
    b: &mut Builder<'_>,
    proj: names::Proj,
    prefix: &str,
    split: Split,
    rows: Option<Share>,
    cols: Option<Share>,
    want: [u32; 2],
) -> Result<GroupPlan, PlanError> {
    let r = projection::release_of(b.pack, prefix)?;
    let nk: [u32; 2] = match r {
        Release::Fp8Block { n, k, .. } => [
            u32::try_from(n).map_err(|_| PlanError::UnexpectedShape)?,
            u32::try_from(k).map_err(|_| PlanError::UnexpectedShape)?,
        ],
        Release::Bf16 { n, k, .. } => [
            u32::try_from(n).map_err(|_| PlanError::UnexpectedShape)?,
            u32::try_from(k).map_err(|_| PlanError::UnexpectedShape)?,
        ],
        Release::Mxfp4 { .. } => return Err(PlanError::UnexpectedTensor),
    };
    if (want[0] != 0 && nk[0] != want[0]) || (want[1] != 0 && nk[1] != want[1]) {
        return Err(PlanError::UnexpectedShape);
    }
    let rs = rows.unwrap_or_else(|| whole(nk[0]));
    let cs = cols.unwrap_or_else(|| whole(nk[1]));
    let rs_end = rs.lo.checked_add(rs.len).ok_or(PlanError::UnexpectedShape)?;
    let cs_end = cs.lo.checked_add(cs.len).ok_or(PlanError::UnexpectedShape)?;
    if rs_end > nk[0] || cs_end > nk[1] || rs.len == 0 || cs.len == 0 {
        return Err(PlanError::UnexpectedShape);
    }
    mark_as(b, prefix, ".weight")?;
    let form = match r {
        Release::Fp8Block {
            weight, scale, ..
        } => {
            for x in [rs.lo, rs.len, cs.lo, cs.len] {
                if x % 32 != 0 {
                    return Err(PlanError::SplitNotOnBlocks);
                }
            }
            mark_as(b, prefix, ".scale")?;
            Form::Fp8Block(Fp8Form {
                weight,
                scale,
                n: nk[0],
                k: nk[1],
                rows: rs,
                cols: cs,
            })
        }
        Release::Bf16 { weight, .. } => Form::Bf16(Bf16Form {
            weight,
            n: nk[0],
            k: nk[1],
            rows: rs,
            cols: cs,
        }),
        Release::Mxfp4 { .. } => unreachable!(),
    };
    Ok(GroupPlan {
        proj,
        prefix: prefix.to_string(),
        split,
        form,
        slice: 0,
    })
}

/// The head: BF16 [vocab][hidden], the rank's vocabulary rows (whole 128-row blocks, as the logits gather expects).
pub fn head(b: &mut Builder<'_>) -> Result<GroupPlan, PlanError> {
    let v = Cuts::of(b.c, b.o.rank, b.o.world)?.vocab;
    let g = group(
        b,
        names::Proj::WqA,
        names::HEAD.suffix,
        Split::Col,
        Some(v),
        None,
        [b.c.vocab, b.c.hidden],
    )?;
    if !matches!(g.form, Form::Bf16(_)) {
        return Err(PlanError::UnexpectedTensor);
    }
    Ok(g)
}

/// One routed projection's experts: every expert MXFP4 at the same shape, the rank's rows (w1, w3) or columns (w2).
fn experts(
    b: &mut Builder<'_>,
    block: &str,
    index: u32,
    proj: names::ExpertProj,
    share: Share,
) -> Result<ExpertsPlan, PlanError> {
    let count = b.c.experts_of(index).0;
    let kn = proj.kn(b.c);
    // expert degree 1: every rank holds every expert (an expert group would give each rank its own ids here)
    let ids = Cuts::at(
        b.c,
        tensor_group(b.o.rank, b.o.world),
        tensor_group(0, 1),
        count,
    )?
    .ids;
    for e in 0..count {
        let prefix = names::expert_name(block, e, proj);
        match projection::release_of(b.pack, &prefix)? {
            Release::Mxfp4 { k, n, .. } => {
                if k != kn[0] as usize || n != kn[1] as usize {
                    return Err(PlanError::UnexpectedShape);
                }
            }
            _ => return Err(PlanError::UnexpectedTensor),
        }
        mark_as(b, &prefix, ".weight")?;
        mark_as(b, &prefix, ".scale")?;
    }
    Ok(ExpertsPlan {
        proj,
        form: ExpertsForm::Mxfp4(Mx4Experts {
            count,
            ids,
            n: kn[1],
            k: kn[0],
            rows: if proj == names::ExpertProj::W2 {
                whole(kn[1])
            } else {
                share
            },
            cols: if proj == names::ExpertProj::W2 {
                share
            } else {
                whole(kn[0])
            },
        }),
    })
}

/// The Engram table of block `index`: its E4M3 rows and E8M0 scales checked, read from SSD by row, never uploaded.
fn engram_table(b: &mut Builder<'_>, index: u32) -> Result<(), PlanError> {
    let li = b
        .c
        .engram_layers
        .iter()
        .position(|&l| l == index)
        .ok_or(PlanError::NotEngram)?;
    let _ = engram_tables::Plan::from_pack(b.pack, index, b.c.engram_rows[li])?;
    let prefix = format!("layers.{index}.engram.embed");
    mark_as(b, &prefix, ".weight")?;
    mark_as(b, &prefix, ".scale")?;
    Ok(())
}

/// A release projection's stored N x K: the name list's, and Engram's wkv from its geometry (the list leaves it 0).
fn want_of(b: &Builder<'_>, s: names::ReleaseSpec) -> [u32; 2] {
    if s.proj != names::ReleaseProj::EngramWkv {
        return [s.n, s.k];
    }
    [
        (b.c.hc_mult + 1) * b.c.hidden,
        (b.c.engram_max_ngram - 1) * b.c.engram_heads * b.c.engram_head_dim,
    ]
}

#[derive(Clone, Copy)]
struct Cut {
    split: Split,
    rows: Option<Share>,
    cols: Option<Share>,
}

/// How a rank holds a release projection: main's TP layout on the stored [N][K] (wo_a is planned a group at a time).
fn cut_of(b: &Builder<'_>, s: names::ReleaseSpec, cut: &Cuts) -> Cut {
    match s.proj {
        names::ReleaseProj::WqB => Cut {
            split: Split::Col,
            rows: Some(cut.by_groups(s.n, b.c.o_groups)),
            cols: None,
        },
        names::ReleaseProj::WoB => Cut {
            split: Split::Row,
            rows: None,
            cols: Some(cut.by_groups(s.k, b.c.o_groups)),
        },
        names::ReleaseProj::SharedW1 | names::ReleaseProj::SharedW3 => Cut {
            split: Split::Col,
            rows: Some(cut.width),
            cols: None,
        },
        names::ReleaseProj::SharedW2 => Cut {
            split: Split::Row,
            rows: None,
            cols: Some(cut.width),
        },
        _ => Cut {
            split: Split::Whole,
            rows: None,
            cols: None,
        },
    }
}

fn release_proj_to_proj(p: names::ReleaseProj) -> names::Proj {
    match p {
        names::ReleaseProj::WqA => names::Proj::WqA,
        names::ReleaseProj::Wkv => names::Proj::Wkv,
        names::ReleaseProj::WqB => names::Proj::WqB,
        names::ReleaseProj::WoA => names::Proj::WoA,
        names::ReleaseProj::WoB => names::Proj::WoB,
        names::ReleaseProj::CompWkv => names::Proj::CompWkv,
        names::ReleaseProj::CompWgate => names::Proj::CompWgate,
        names::ReleaseProj::IxWqB => names::Proj::IxWqB,
        names::ReleaseProj::IxWk => names::Proj::IxWk,
        names::ReleaseProj::SharedW1 => names::Proj::SharedW1,
        names::ReleaseProj::SharedW2 => names::Proj::SharedW2,
        names::ReleaseProj::SharedW3 => names::Proj::SharedW3,
        names::ReleaseProj::EngramWkv => names::Proj::EngramWkv,
        names::ReleaseProj::EngramEmbed => unreachable!("engram_embed is planned by engram_table"),
    }
}

/// The release block `index`: its projections, natives, experts, and its Engram table checked and left on disk.
pub fn layer(b: &mut Builder<'_>, index: u32) -> Result<LayerPlan, PlanError> {
    let block = names::block_prefix(b.c, index);
    let has_shared = b
        .pack
        .has(&format!("{block}.ffn.shared_experts.w1.weight"));
    let specs = names::release_blocks(b.c, index, has_shared);
    let cut = Cuts::of(b.c, b.o.rank, b.o.world)?;
    let own = cut.groups;
    let share = cut.width;
    let mut groups = Vec::new();
    for s in specs {
        let prefix = format!("{block}.{}", s.suffix);
        match s.proj {
            names::ReleaseProj::EngramEmbed => engram_table(b, index)?,
            // one plan a local output group: its o_lora rows of the stored [o_groups x o_lora][K]
            names::ReleaseProj::WoA => {
                for g in own.lo..own.lo + own.len {
                    let rows = Share {
                        lo: g * b.c.o_lora,
                        len: b.c.o_lora,
                    };
                    let mut x = group(
                        b,
                        names::Proj::WoA,
                        &prefix,
                        Split::Col,
                        Some(rows),
                        None,
                        [b.c.o_groups * b.c.o_lora, s.k],
                    )?;
                    x.slice = g;
                    groups.push(x);
                }
            }
            other => {
                let proj = release_proj_to_proj(other);
                let how = cut_of(b, s, &cut);
                let want = want_of(b, s);
                groups.push(group(
                    b,
                    proj,
                    &prefix,
                    how.split,
                    how.rows,
                    how.cols,
                    want,
                )?);
            }
        }
    }
    let mut natives = Vec::new();
    for s in names::block_natives_with_bias(b.c, index, b.o.image_bias) {
        let name = format!("{block}.{}", s.suffix);
        natives.push(b.native(&name, s)?);
    }
    let w1 = experts(b, &block, index, names::ExpertProj::W1, share)?;
    let w2 = experts(b, &block, index, names::ExpertProj::W2, share)?;
    let w3 = experts(b, &block, index, names::ExpertProj::W3, share)?;
    Ok(LayerPlan {
        index,
        prefix: block,
        mode: b.c.mode(index),
        groups,
        natives,
        experts: [w1, w2, w3],
        gate_up_mismatch: 0,
    })
}
