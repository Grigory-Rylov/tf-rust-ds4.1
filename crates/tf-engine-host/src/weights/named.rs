//! A rank's weights as named host tensors in the reference loader's forms, named as the reference capture names them.

use tf_safetensors::DType;

use crate::exl3_layout::LayoutKind;
use crate::names::{Proj, Slice};
use crate::pack::{Pack, PackError, Span};
use crate::partition::{self, PartitionError, Share};
use crate::plan::{self, ExpertsForm, Form, LayerPlan, NativePlan, Plan};
use crate::stage::{self, StageError};
use crate::stage_release;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    F32,
    Bf16,
    F16,
    I16,
    /// the release's stored bytes: FP8 codes, E2M1 pairs, E8M0 scales
    U8,
}

impl Kind {
    pub fn size(self) -> usize {
        match self {
            Kind::F32 => 4,
            Kind::Bf16 | Kind::F16 | Kind::I16 => 2,
            Kind::U8 => 1,
        }
    }
}

/// One tensor the forward holds: its name (`L2.attn.wq_a.trellis`, `embed`), element kind, shape and bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Named {
    pub name: String,
    pub kind: Kind,
    pub shape: [usize; 4],
    pub rank: u8,
    pub bytes: Vec<u8>,
}

/// What a native tensor becomes (Loader.native and its callers).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Out {
    /// fp32 values (`native(name)`: bf16 or fp32 storage widened)
    F32,
    /// bf16 values (`native(name, bf16, bf16_param=True)`: the router gate)
    Bf16,
    /// fp32 holding bf16-rounded values (`native(name, bf16_param=True)`: the indexer's weights_proj)
    F32ViaBf16,
    /// Engram q/k: decode the stored F32/BF16/F16 values, then multiply in FP32.
    Qk,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rule {
    pub name: &'static str,
    pub out: Out,
}

/// Native suffixes (names.zig blockNatives) -> the capture's field names and forms.
pub fn rule(suffix: &str) -> Option<Rule> {
    Some(match suffix {
        "attn_norm.weight" => Rule {
            name: "attn_norm",
            out: Out::F32,
        },
        "ffn_norm.weight" => Rule {
            name: "ffn_norm",
            out: Out::F32,
        },
        "hc_attn_fn" => Rule {
            name: "hc_attn.fn",
            out: Out::F32,
        },
        "hc_attn_base" => Rule {
            name: "hc_attn.base",
            out: Out::F32,
        },
        "hc_attn_scale" => Rule {
            name: "hc_attn.scale",
            out: Out::F32,
        },
        "hc_ffn_fn" => Rule {
            name: "hc_ffn.fn",
            out: Out::F32,
        },
        "hc_ffn_base" => Rule {
            name: "hc_ffn.base",
            out: Out::F32,
        },
        "hc_ffn_scale" => Rule {
            name: "hc_ffn.scale",
            out: Out::F32,
        },
        "attn.q_norm.weight" => Rule {
            name: "attn.q_norm",
            out: Out::F32,
        },
        "attn.kv_norm.weight" => Rule {
            name: "attn.kv_norm",
            out: Out::F32,
        },
        "attn.attn_sink" => Rule {
            name: "attn.sink",
            out: Out::F32,
        },
        "attn.compressor.norm.weight" => Rule {
            name: "attn.comp_norm",
            out: Out::F32,
        },
        "attn.indexer.k_norm.weight" => Rule {
            name: "attn.ix_knorm",
            out: Out::F32,
        },
        "attn.indexer.weights_proj.weight" => Rule {
            name: "attn.ix_wp",
            out: Out::F32ViaBf16,
        },
        "attn.wq_a.weight" => Rule {
            name: "attn.wq_a.plain",
            out: Out::F32ViaBf16,
        },
        "attn.compressor.wkv.weight" => Rule {
            name: "attn.comp_wkv.plain",
            out: Out::F32ViaBf16,
        },
        "attn.compressor.wgate.weight" => Rule {
            name: "attn.comp_wgate.plain",
            out: Out::F32ViaBf16,
        },
        "attn.indexer.wk.weight" => Rule {
            name: "attn.ix_wk.plain",
            out: Out::F32ViaBf16,
        },
        "attn.indexer.wq_b.weight" => Rule {
            name: "attn.ix_wq_b.plain",
            out: Out::F32ViaBf16,
        },
        "engram.wkv.weight" => Rule {
            name: "engram.wkv.plain",
            out: Out::F32ViaBf16,
        },
        "ffn.gate.weight" => Rule {
            name: "moe.gate",
            out: Out::Bf16,
        },
        "ffn.gate.bias" => Rule {
            name: "moe.bias",
            out: Out::F32,
        },
        "ffn.gate.bias_vl" => Rule {
            name: "moe.bias_vl",
            out: Out::F32,
        },
        "engram.q_weight" => Rule {
            name: "engram.qk",
            out: Out::Qk,
        },
        "engram.k_weight" => Rule {
            name: "engram.qk",
            out: Out::Qk,
        },
        _ => return None,
    })
}

#[derive(thiserror::Error, Clone, Debug, PartialEq, Eq)]
pub enum NamedError {
    #[error("{0}")]
    Pack(#[from] PackError),
    #[error("{0}")]
    Stage(#[from] StageError),
    #[error("{0}")]
    Partition(#[from] PartitionError),
    #[error("UnexpectedTensor")]
    UnexpectedTensor,
    #[error("UnnamedNative")]
    UnnamedNative,
    #[error("EngramHalf")]
    EngramHalf,
}/// The capture's name of a block group (AttnW / MoEW / EngramW fields).
fn group_field(g: &plan::GroupPlan, first_group: u32) -> Result<String, NamedError> {
    Ok(match g.proj {
        Proj::WqA => "attn.wq_a".to_string(),
        Proj::Wkv => "attn.wkv".to_string(),
        Proj::WqB => "attn.wq_b".to_string(),
        Proj::WoA => format!(
            "attn.wo_a.{}",
            g.slice
                .checked_sub(first_group)
                .ok_or(NamedError::UnexpectedTensor)?
        ),
        Proj::WoB => "attn.wo_b".to_string(),
        Proj::CompWkv => "attn.comp_wkv".to_string(),
        Proj::CompWgate => "attn.comp_wgate".to_string(),
        Proj::IxWqB => "attn.ix_wq_b".to_string(),
        Proj::IxWk => "attn.ix_wk".to_string(),
        Proj::SharedW1 => "moe.shared.0.w1".to_string(),
        Proj::SharedW2 => "moe.shared.0.w2".to_string(),
        Proj::SharedW3 => "moe.shared.0.w3".to_string(),
        Proj::EngramWkv => "engram.wkv".to_string(),
    })
}

/// fp32 -> bf16, round to nearest even (torch's .to(bfloat16)); NaN stays a quiet NaN.
pub fn bf16_round(x: f32) -> u16 {
    if x.is_nan() {
        let u = x.to_bits();
        return ((u >> 16) | 0x0040) as u16;
    }
    let u = x.to_bits();
    ((u.wrapping_add(0x7fff).wrapping_add((u >> 16) & 1)) >> 16) as u16
}

pub fn bf16_widen(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

pub(crate) fn f16_widen(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = (h >> 10) & 0x1f;
    let frac = (h & 0x03ff) as u32;
    if exp == 0 {
        if frac == 0 {
            return f32::from_bits(sign);
        }
        let mut m = frac;
        let mut e: i32 = -14;
        while m & 0x0400 == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13))
    } else if exp == 31 {
        f32::from_bits(sign | 0x7f80_0000 | (frac << 13))
    } else {
        f32::from_bits(sign | (((exp as u32) + 112) << 23) | (frac << 13))
    }
}

/// A tensor of fp16 values rounded fp32 -> bf16 (the Zig named pack's `Out::Bf16`), little-endian, same length.
pub fn f16_to_bf16_bytes(src: &[u8]) -> Vec<u8> {
    assert!(src.len() % 2 == 0);
    let mut out = vec![0u8; src.len()];
    for (i, c) in src.chunks_exact(2).enumerate() {
        let h = u16::from_le_bytes([c[0], c[1]]);
        let b = bf16_round(f16_widen(h));
        out[2 * i..2 * i + 2].copy_from_slice(&b.to_le_bytes());
    }
    out
}

/// One stored element as fp32 (bf16, fp16 and fp32 storage).
pub fn load(dtype: DType, src: &[u8], i: usize) -> Result<f32, NamedError> {
    Ok(match dtype {
        DType::F32 => f32::from_le_bytes(src[4 * i..4 * i + 4].try_into().unwrap()),
        DType::Bf16 => bf16_widen(u16::from_le_bytes(
            src[2 * i..2 * i + 2].try_into().unwrap(),
        )),
        DType::F16 => f16_widen(u16::from_le_bytes(
            src[2 * i..2 * i + 2].try_into().unwrap(),
        )),
        _ => return Err(NamedError::UnexpectedTensor),
    })
}

pub struct Builder<'a> {
    pub pack: &'a Pack,
    pub out: Vec<Named>,
    pub metadata_only: bool,
}

impl<'a> Builder<'a> {
    pub fn new(pack: &'a Pack, metadata_only: bool) -> Self {
        Self {
            pack,
            out: Vec::new(),
            metadata_only,
        }
    }

    pub fn find(&self, name: &str) -> Option<&Named> {
        self.out.iter().find(|n| n.name == name)
    }

    pub fn put(
        &mut self,
        name: String,
        kind: Kind,
        shape: &[usize],
        bytes: Vec<u8>,
    ) -> Result<(), NamedError> {
        if shape.len() > 4 {
            return Err(NamedError::UnexpectedTensor);
        }
        let mut s = [1usize; 4];
        s[..shape.len()].copy_from_slice(shape);
        self.out.push(Named {
            name,
            kind,
            shape: s,
            rank: shape.len() as u8,
            bytes,
        });
        Ok(())
    }

    /// A group's part as `<base>.trellis`, `.suh`, `.svh`; a release group's as `<base>.w` and (FP8) `<base>.s`.
    fn group(&mut self, base: &str, g: &plan::GroupPlan) -> Result<(), NamedError> {
        let Form::Exl3(f) = &g.form else {
            return self.release_group(base, &g.form);
        };
        let (trellis, suh, svh) = if self.metadata_only {
            (Vec::new(), Vec::new(), Vec::new())
        } else {
            let img = stage::group(self.pack, g)?;
            (img.trellis, img.suh, img.svh)
        };
        let p = f.part.group;
        self.put(
            format!("{base}.trellis"),
            Kind::I16,
            &[p.k_tiles as usize, p.n_tiles as usize, p.words as usize],
            trellis,
        )?;
        self.put(format!("{base}.suh"), Kind::F16, &[p.k() as usize], suh)?;
        self.put(format!("{base}.svh"), Kind::F16, &[p.n() as usize], svh)?;
        Ok(())
    }

    /// A release group: FP8 codes [rows][cols] u8 and block scales [rows/32][cols/32] u8, or BF16 [rows][cols].
    fn release_group(&mut self, base: &str, form: &Form) -> Result<(), NamedError> {
        let (w, s) = if self.metadata_only {
            (Vec::new(), Vec::new())
        } else {
            let img = stage_release::group(self.pack, form)?;
            (img.w, img.s)
        };
        match form {
            Form::Fp8Block(f) => {
                self.put(
                    format!("{base}.w"),
                    Kind::U8,
                    &[f.rows.len as usize, f.cols.len as usize],
                    w,
                )?;
                self.put(
                    format!("{base}.s"),
                    Kind::U8,
                    &[(f.rows.len / 32) as usize, (f.cols.len / 32) as usize],
                    s,
                )?;
            }
            Form::Bf16(f) => {
                self.put(
                    format!("{base}.w"),
                    Kind::Bf16,
                    &[f.rows.len as usize, f.cols.len as usize],
                    w,
                )?;
            }
            Form::Exl3(_) => return Err(NamedError::UnexpectedTensor),
        }
        Ok(())
    }

    /// Release experts, the rank's ids in slot order: `<base>.w` [E][rows][cols/2] E2M1, `<base>.s` [E][rows][cols/32].
    fn release_experts(
        &mut self,
        base: &str,
        block: &str,
        x: &plan::ExpertsPlan,
    ) -> Result<(), NamedError> {
        let ExpertsForm::Mxfp4(f) = &x.form else {
            return Err(NamedError::UnexpectedTensor);
        };
        let (w, s) = if self.metadata_only {
            (Vec::new(), Vec::new())
        } else {
            let img = stage_release::experts(self.pack, block, x)?;
            (img.w, img.s)
        };
        self.put(
            format!("{base}.w"),
            Kind::U8,
            &[
                f.ids.len as usize,
                f.rows.len as usize,
                (f.cols.len / 2) as usize,
            ],
            w,
        )?;
        self.put(
            format!("{base}.s"),
            Kind::U8,
            &[
                f.ids.len as usize,
                f.rows.len as usize,
                (f.cols.len / 32) as usize,
            ],
            s,
        )?;
        Ok(())
    }

    /// A routed projection: `.trellis` [E, kt, nt, words] (stack) or `.data` (ragged), `.suh` [E, K], `.svh` [E, N].
    fn experts(&mut self, base: &str, x: &plan::ExpertsPlan) -> Result<(), NamedError> {
        let ExpertsForm::Exl3(f) = &x.form else {
            return Err(NamedError::UnexpectedTensor);
        };
        let l = &f.layout;
        let e = l.count();
        let (trellis, suh, svh) = if self.metadata_only {
            (Vec::new(), Vec::new(), Vec::new())
        } else {
            let img = stage::experts(self.pack, x)?;
            (img.trellis, img.suh, img.svh)
        };
        if l.kind == LayoutKind::Stack {
            let words = *l.words.first().ok_or(NamedError::UnexpectedTensor)?;
            self.put(
                format!("{base}.trellis"),
                Kind::I16,
                &[e, l.k_tiles as usize, l.n_tiles as usize, words as usize],
                trellis,
            )?;
        } else {
            self.put(
                format!("{base}.data"),
                Kind::I16,
                &[l.elements as usize],
                trellis,
            )?;
        }
        self.put(
            format!("{base}.suh"),
            Kind::F16,
            &[e, 16 * l.k_tiles as usize],
            suh,
        )?;
        self.put(
            format!("{base}.svh"),
            Kind::F16,
            &[e, 16 * l.n_tiles as usize],
            svh,
        )?;
        Ok(())
    }

    /// The rank's slice of a native tensor, as stored.
    fn raw(
        &self,
        v: &NativePlan,
        rank: u32,
        world: u32,
        heads: Option<Share>,
    ) -> Result<Vec<u8>, NamedError> {
        let s = if v.slice == Slice::VocabRows {
            Some(partition::share(
                u32::try_from(v.info.shape[0]).map_err(|_| NamedError::UnexpectedTensor)?,
                rank as usize,
                world as usize,
            )?)
        } else {
            heads
        };
        let row_bytes = v.info.nbytes / v.info.shape[0] as u64;
        let (len, offset) = match s {
            Some(part) => (row_bytes * part.len as u64, row_bytes * part.lo as u64),
            None => (v.info.nbytes, 0),
        };
        let mut bytes = vec![0u8; len as usize];
        self.pack.read(
            v.info,
            Span {
                offset,
                len,
                stride: 0,
                count: 1,
            },
            &mut bytes,
        )?;
        Ok(bytes)
    }

    /// A native tensor in its forward form; Engram's q waits for its k (`pending`).
    pub fn native(
        &mut self,
        name: &str,
        rule: Rule,
        v: &NativePlan,
        rank: u32,
        world: u32,
        heads: Option<Share>,
        pending: &mut Option<Vec<f32>>,
    ) -> Result<(), NamedError> {
        if (v.slice == Slice::Heads) != heads.is_some() {
            return Err(NamedError::UnexpectedTensor);
        }
        let dims = v.info.dims();
        if dims.len() > 4 {
            return Err(NamedError::UnexpectedTensor);
        }
        let mut shape = [1usize; 4];
        shape[..dims.len()].copy_from_slice(dims);
        if v.slice == Slice::VocabRows {
            shape[0] = partition::share(
                u32::try_from(shape[0]).map_err(|_| NamedError::UnexpectedTensor)?,
                rank as usize,
                world as usize,
            )?
            .len as usize;
        } else if let Some(s) = heads {
            shape[0] = s.len as usize;
        }
        if !matches!(v.info.dtype, DType::F32 | DType::Bf16 | DType::F16) {
            return Err(NamedError::UnexpectedTensor);
        }
        if self.metadata_only {
            if rule.out == Out::Qk && v.name.ends_with("q_weight") {
                return Ok(());
            }
            let kind = if rule.out == Out::Bf16 {
                Kind::Bf16
            } else {
                Kind::F32
            };
            return self.put(name.to_string(), kind, &shape[..dims.len()], Vec::new());
        }
        let bytes = self.raw(v, rank, world, heads)?;
        let count = bytes.len() / v.info.dtype.size();
        match rule.out {
            Out::Bf16 => {
                let mut out = vec![0u8; 2 * count];
                for i in 0..count {
                    let h = bf16_round(load(v.info.dtype, &bytes, i)?);
                    out[2 * i..2 * i + 2].copy_from_slice(&h.to_le_bytes());
                }
                self.put(name.to_string(), Kind::Bf16, &shape[..dims.len()], out)
            }
            Out::F32 | Out::F32ViaBf16 => {
                let mut out = vec![0u8; 4 * count];
                for i in 0..count {
                    let x = load(v.info.dtype, &bytes, i)?;
                    let y = if rule.out == Out::F32 {
                        x
                    } else {
                        bf16_widen(bf16_round(x))
                    };
                    out[4 * i..4 * i + 4].copy_from_slice(&y.to_bits().to_le_bytes());
                }
                self.put(name.to_string(), Kind::F32, &shape[..dims.len()], out)
            }
            Out::Qk => {
                let mut vals = Vec::with_capacity(count);
                for i in 0..count {
                    vals.push(load(v.info.dtype, &bytes, i)?);
                }
                if let Some(q) = pending.take() {
                    if q.len() != vals.len() {
                        return Err(NamedError::UnexpectedTensor);
                    }
                    let mut out = vec![0u8; 4 * count];
                    for ((x, y), i) in q.iter().zip(&vals).zip(0..count) {
                        let z = x * y;
                        out[4 * i..4 * i + 4].copy_from_slice(&z.to_bits().to_le_bytes());
                    }
                    self.put(name.to_string(), Kind::F32, &shape[..dims.len()], out)
                } else {
                    *pending = Some(vals);
                    Ok(())
                }
            }
        }
    }

    pub fn layer(
        &mut self,
        l: &LayerPlan,
        o_groups: u32,
        rank: u32,
        world: u32,
    ) -> Result<(), NamedError> {
        let first_group = partition::output_groups(o_groups, rank as usize, world as usize)?.lo;
        for g in &l.groups {
            let field = group_field(g, first_group)?;
            let base = format!("L{}.{}", l.index, field);
            self.group(&base, g)?;
        }
        let mut pending: Option<Vec<f32>> = None;
        for v in &l.natives {
            let suffix = v
                .name
                .strip_prefix(&l.prefix)
                .and_then(|s| s.strip_prefix('.'))
                .ok_or(NamedError::UnnamedNative)?;
            let r = rule(suffix).ok_or(NamedError::UnnamedNative)?;
            let heads = if v.slice == Slice::Heads {
                Some(partition::output_share(
                    u32::try_from(v.info.shape[0]).map_err(|_| NamedError::UnexpectedTensor)?,
                    o_groups,
                    rank as usize,
                    world as usize,
                )?)
            } else {
                None
            };
            let name = format!("L{}.{}", l.index, r.name);
            self.native(&name, r, v, rank, world, heads, &mut pending)?;
        }
        if pending.is_some() {
            return Err(NamedError::EngramHalf);
        }
        for (x, w) in l.experts.iter().zip(["w1", "w2", "w3"]) {
            let base = format!("L{}.moe.{}", l.index, w);
            match &x.form {
                ExpertsForm::Mxfp4(_) => self.release_experts(&base, &l.prefix, x)?,
                ExpertsForm::Exl3(_) => self.experts(&base, x)?,
            }
        }
        Ok(())
    }

    /// The vocabulary rows (bf16), the final norm (fp32) and the head's part.
    pub fn top(&mut self, p: &Plan) -> Result<(), NamedError> {
        let mut none: Option<Vec<f32>> = None;
        for v in &p.top {
            let is_embed = v.name == "embed.weight";
            let r = if is_embed {
                Rule {
                    name: "embed",
                    out: Out::Bf16,
                }
            } else {
                Rule {
                    name: "norm",
                    out: Out::F32,
                }
            };
            self.native(r.name, r, v, p.rank, p.world, None, &mut none)?;
        }
        if let Some(h) = &p.head {
            self.group("head", h)?;
        }
        Ok(())
    }

    /// DSpark's heads: main_proj (whole), main_norm and norm fp32, Markov embed / head bf16, confidence head fp32.
    pub fn dspark(&mut self, p: &Plan) -> Result<(), NamedError> {
        let Some(d) = &p.dspark else {
            return Ok(());
        };
        let mut none: Option<Vec<f32>> = None;
        self.group("dspark.main_proj", &d.main_proj)?;
        let out_names: [&'static str; 4] = [
            "dspark.main_norm",
            "dspark.norm",
            "dspark.markov.w1",
            "dspark.markov.w2",
        ];
        let outs = [Out::F32, Out::F32, Out::Bf16, Out::Bf16];
        for ((v, &nm), o) in d.natives.iter().zip(out_names.iter()).zip(outs) {
            let r = Rule { name: nm, out: o };
            self.native(nm, r, v, p.rank, p.world, None, &mut none)?;
        }
        if let Some(c) = &d.confidence {
            let r = Rule {
                name: "dspark.conf",
                out: Out::F32,
            };
            self.native("dspark.conf", r, c, p.rank, p.world, None, &mut none)?;
        }
        Ok(())
    }

    /// Every planned block, then the model-level tensors (a whole-model plan only).
    pub fn all(&mut self, p: &Plan, o_groups: u32) -> Result<(), NamedError> {
        for l in &p.layers {
            self.layer(l, o_groups, p.rank, p.world)?;
        }
        self.top(p)?;
        self.dspark(p)?;
        Ok(())
    }
}
