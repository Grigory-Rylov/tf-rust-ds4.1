//! The width tables the forward needs, built from the loaded weights and the plan's expert layouts.
//! Mirrors the pure `widths` builder in `gate_forward.zig`.

use std::collections::HashMap;

use crate::block_widths::{ReleaseForm, Widths};
use crate::cuda_weights::{Device, Tensor, Weights};
use crate::named::Kind;
use crate::plan::{ExpertsForm, Plan};

#[derive(thiserror::Error, Clone, Debug, PartialEq, Eq)]
pub enum GateWidthError {
    #[error("UnexpectedTensor")]
    UnexpectedTensor,
    #[error("NoSharedExpert")]
    NoSharedExpert,
}

pub type Result<T> = std::result::Result<T, GateWidthError>;

/// The widths block.zig needs, from the loaded weights (each trellis's words) and the plan's expert layouts.
pub fn widths_from_map(map: &HashMap<String, Tensor>, p: &Plan) -> Result<Widths> {
    let mut out = Widths::default();
    for (name, t) in map {
        // a float projection (`<name>.plain`) has no K2: width 0 is what Widths::plain reads
        if let Some(base) = name.strip_suffix(".plain") {
            out.dense.insert(base.to_string(), 0);
        }
        // a release group's `<base>.w`: FP8 codes (u8) or BF16 values, both [rows][cols]; experts' are rank 3
        if name.ends_with(".w") && t.rank == 2 {
            let form = match t.kind {
                Kind::U8 => ReleaseForm::Fp8,
                Kind::Bf16 => ReleaseForm::Bf16,
                _ => return Err(GateWidthError::UnexpectedTensor),
            };
            out.release
                .insert(name[..name.len() - ".w".len()].to_string(), form);
            continue;
        }
        if !name.ends_with(".trellis") || t.rank != 3 {
            continue;
        }
        let k2 = u32::try_from(t.shape[2] / 8).map_err(|_| GateWidthError::UnexpectedTensor)?;
        out.dense
            .insert(name[..name.len() - ".trellis".len()].to_string(), k2);
    }

    for l in &p.layers {
        let ExpertsForm::Exl3(_) = &l.experts[0].form else {
            continue; // MXFP4 experts: no EXL3 widths
        };
        let mut r = [[99u32, 0u32]; 2];
        for (proj, slot) in [(0usize, 0usize), (2, 0), (1, 1)] {
            let ExpertsForm::Exl3(x) = &l.experts[proj].form else {
                continue;
            };
            for &words in &x.layout.words {
                let k2 = words as u32 / 8;
                r[slot][0] = r[slot][0].min(k2);
                r[slot][1] = r[slot][1].max(k2);
            }
            let w = ["w1", "w2", "w3"][proj];
            let shared_name = format!("L{}.moe.shared.0.{w}", l.index);
            let sh = out
                .dense
                .get(&shared_name)
                .copied()
                .ok_or(GateWidthError::NoSharedExpert)?;
            r[slot][0] = r[slot][0].min(sh);
            r[slot][1] = r[slot][1].max(sh);
        }
        out.experts.insert(l.index, r);

        // x3gm's widths present: the routed experts' gate (w1) and down (w2) K2s, the shared expert not among them
        let mut gm = [0u32; 2];
        for (proj, slot) in [(0usize, 0usize), (1, 1)] {
            if let ExpertsForm::Exl3(x) = &l.experts[proj].form {
                for &words in &x.layout.words {
                    gm[slot] |= 1u32 << (words as u32 / 8);
                }
            }
        }
        out.gm.insert(l.index, gm);
    }
    Ok(out)
}

/// The reference entry point over the uploaded `Weights` map.
pub fn widths<D: Device>(w: &Weights<D>, p: &Plan) -> Result<Widths> {
    widths_from_map(&w.map, p)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::exl3_layout::{Group, Layout, Part, Span, Split};
    use crate::names::{self, ExpertProj};
    use crate::partition::Share;
    use crate::plan::{
        Exl3Experts, Exl3Form, ExpertsPlan, Form, GroupPlan, LayerPlan, Mx4Experts,
    };
    use tf_config::Mode;

    fn tensor(kind: Kind, shape: &[usize], rank: u8) -> Tensor {
        let mut s = [1usize; 4];
        s[..shape.len()].copy_from_slice(shape);
        Tensor {
            ptr: 0,
            len: 0,
            kind,
            sha256: [0u8; 32],
            shape: s,
            rank,
        }
    }

    fn exl3(words: &[u32]) -> ExpertsForm {
        let parts: Vec<Part> = words
            .iter()
            .map(|&w| Part {
                group: Group::from_shape(&[8, 8, w as usize]).unwrap(),
                trellis: Span::default(),
                suh: Span::default(),
                svh: Span::default(),
            })
            .collect();
        ExpertsForm::Exl3(Exl3Experts {
            layout: Layout::of(&parts).unwrap(),
            parts,
            prefixes: Vec::new(),
        })
    }

    fn mxfp4() -> ExpertsForm {
        ExpertsForm::Mxfp4(Mx4Experts {
            count: 0,
            ids: Share { lo: 0, len: 0 },
            n: 0,
            k: 0,
            rows: Share { lo: 0, len: 0 },
            cols: Share { lo: 0, len: 0 },
        })
    }

    #[test]
    fn widths_read_dense_plain_release_and_expert_tables() {
        let mut map = HashMap::new();
        map.insert(
            "L0.attn.wq_a.plain".into(),
            tensor(Kind::F32, &[16, 16], 2),
        );
        map.insert(
            "L0.attn.wq_a.w".into(),
            tensor(Kind::U8, &[16, 16], 2),
        );
        map.insert(
            "L0.attn.wo_b.w".into(),
            tensor(Kind::Bf16, &[16, 16], 2),
        );
        map.insert(
            "L0.attn.wkv.trellis".into(),
            tensor(Kind::I16, &[8, 8, 64], 3),
        );
        for (name, words) in [
            ("L2.moe.shared.0.w1.trellis", 64usize),
            ("L2.moe.shared.0.w2.trellis", 96),
            ("L2.moe.shared.0.w3.trellis", 80),
        ] {
            map.insert(name.into(), tensor(Kind::I16, &[8, 8, words], 3));
        }

        let plan = Plan {
            rank: 0,
            world: 2,
            layers: vec![LayerPlan {
                index: 2,
                prefix: "layers.2".into(),
                mode: Mode::Full,
                groups: vec![GroupPlan {
                    proj: names::Proj::WqA,
                    prefix: "p".into(),
                    split: Split::Whole,
                    form: Form::Exl3(Exl3Form {
                        full: Group::from_shape(&[8, 8, 64]).unwrap(),
                        part: Part {
                            group: Group::from_shape(&[8, 8, 64]).unwrap(),
                            trellis: Span::default(),
                            suh: Span::default(),
                            svh: Span::default(),
                        },
                        marker: None,
                    }),
                    slice: 0,
                }],
                natives: Vec::new(),
                experts: [
                    ExpertsPlan {
                        proj: ExpertProj::W1,
                        form: exl3(&[64, 80]),
                    },
                    ExpertsPlan {
                        proj: ExpertProj::W2,
                        form: exl3(&[96]),
                    },
                    ExpertsPlan {
                        proj: ExpertProj::W3,
                        form: exl3(&[80]),
                    },
                ],
                gate_up_mismatch: 0,
            }],
            top: Vec::new(),
            head: None,
            dspark: None,
            leftovers: Vec::new(),
        };
        let w = widths_from_map(&map, &plan).unwrap();
        assert_eq!(w.dense.get("L0.attn.wq_a"), Some(&0));
        assert_eq!(w.dense.get("L0.attn.wkv"), Some(&8));
        assert_eq!(w.release.get("L0.attn.wq_a"), Some(&ReleaseForm::Fp8));
        assert_eq!(w.release.get("L0.attn.wo_b"), Some(&ReleaseForm::Bf16));
        assert_eq!(w.experts[&2], [[8, 10], [12, 12]]);
        assert_eq!(w.gm[&2], [(1 << 8) | (1 << 10), 1 << 12]);
    }

    #[test]
    fn unexpected_release_kinds_and_missing_shared_experts_are_refused() {
        let mut map = HashMap::new();
        map.insert("x.w".into(), tensor(Kind::I16, &[4, 4], 2));
        let plan = Plan {
            rank: 0,
            world: 2,
            layers: Vec::new(),
            top: Vec::new(),
            head: None,
            dspark: None,
            leftovers: Vec::new(),
        };
        assert_eq!(
            widths_from_map(&map, &plan),
            Err(GateWidthError::UnexpectedTensor)
        );

        let mut map = HashMap::new();
        map.insert("L2.moe.shared.0.w1.trellis".into(), tensor(Kind::I16, &[8, 8, 64], 3));
        map.insert("L2.moe.shared.0.w2.trellis".into(), tensor(Kind::I16, &[8, 8, 96], 3));
        let plan = Plan {
            rank: 0,
            world: 2,
            layers: vec![LayerPlan {
                index: 2,
                prefix: "layers.2".into(),
                mode: Mode::Full,
                groups: Vec::new(),
                natives: Vec::new(),
                experts: [
                    ExpertsPlan {
                        proj: ExpertProj::W1,
                        form: exl3(&[64]),
                    },
                    ExpertsPlan {
                        proj: ExpertProj::W2,
                        form: exl3(&[96]),
                    },
                    ExpertsPlan {
                        proj: ExpertProj::W3,
                        form: exl3(&[80]),
                    },
                ],
                gate_up_mismatch: 0,
            }],
            top: Vec::new(),
            head: None,
            dspark: None,
            leftovers: Vec::new(),
        };
        assert_eq!(
            widths_from_map(&map, &plan),
            Err(GateWidthError::NoSharedExpert)
        );
    }

    #[test]
    fn mxfp4_layers_skip_expert_width_tables() {
        let plan = Plan {
            rank: 0,
            world: 2,
            layers: vec![LayerPlan {
                index: 0,
                prefix: "layers.0".into(),
                mode: Mode::Full,
                groups: Vec::new(),
                natives: Vec::new(),
                experts: [
                    ExpertsPlan {
                        proj: ExpertProj::W1,
                        form: mxfp4(),
                    },
                    ExpertsPlan {
                        proj: ExpertProj::W2,
                        form: mxfp4(),
                    },
                    ExpertsPlan {
                        proj: ExpertProj::W3,
                        form: mxfp4(),
                    },
                ],
                gate_up_mismatch: 0,
            }],
            top: Vec::new(),
            head: None,
            dspark: None,
            leftovers: Vec::new(),
        };
        let w = widths_from_map(&HashMap::new(), &plan).unwrap();
        assert!(w.experts.is_empty() && w.gm.is_empty());
    }
}
