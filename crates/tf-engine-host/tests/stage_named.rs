//! Tests ported from `stage.zig`, `stage_release.zig` and `named.zig`.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use tf_config::Mode;
use tf_engine_host::exl3_layout::{Group, Layout, Split};
use tf_engine_host::named::{self, Builder, Kind, NamedError, Out, Rule};
use tf_engine_host::names::{ExpertProj, Proj, Slice};
use tf_engine_host::pack::Pack;
use tf_engine_host::partition::Share;
use tf_engine_host::plan::{
    Bf16Form, Exl3Experts, Exl3Form, ExpertsForm, ExpertsPlan, Form, GroupPlan, LayerPlan,
    Mx4Experts, NativePlan, Plan,
};
use tf_engine_host::stage;
use tf_engine_host::stage_release::{self, StageError};
use tf_safetensors::DType;

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("tf-stage-named-{tag}-{}-{n}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> String {
        self.0.to_string_lossy().into_owned()
    }

    fn write(&self, name: &str, bytes: &[u8]) {
        fs::write(self.0.join(name), bytes).unwrap();
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct Spec {
    name: String,
    dtype: &'static str,
    shape: Vec<usize>,
    fill: u8,
}

fn image(specs: &[Spec]) -> Vec<u8> {
    let mut json = String::from("{\"__metadata__\":{\"format\":\"pt\"}");
    let mut at = 0usize;
    for spec in specs {
        let dt = DType::parse(spec.dtype.as_bytes()).unwrap();
        let mut n = dt.size();
        for &d in &spec.shape {
            n *= d;
        }
        let shape_text: Vec<String> = spec.shape.iter().map(|d| d.to_string()).collect();
        json.push_str(&format!(
            ",\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            spec.name,
            spec.dtype,
            shape_text.join(","),
            at,
            at + n
        ));
        at += n;
    }
    json.push('}');
    let mut out = Vec::with_capacity(8 + json.len() + at);
    out.extend_from_slice(&(json.len() as u64).to_le_bytes());
    out.extend_from_slice(json.as_bytes());
    for spec in specs {
        let dt = DType::parse(spec.dtype.as_bytes()).unwrap();
        let mut n = dt.size();
        for &d in &spec.shape {
            n *= d;
        }
        out.resize(out.len() + n, spec.fill);
    }
    out
}

#[test]
fn staged_images_a_column_parts_runs_ragged_experts_back_to_back_and_stacked_scales() {
    let words = [32usize, 48, 32];
    let mut specs = Vec::new();
    for e in 0..3 {
        specs.push(Spec {
            name: format!("layers.0.ffn.experts.{e}.w1.trellis"),
            dtype: "I16",
            shape: vec![2, 16, words[e]],
            fill: 0,
        });
        specs.push(Spec {
            name: format!("layers.0.ffn.experts.{e}.w1.suh"),
            dtype: "F16",
            shape: vec![32],
            fill: 0,
        });
        specs.push(Spec {
            name: format!("layers.0.ffn.experts.{e}.w1.svh"),
            dtype: "F16",
            shape: vec![256],
            fill: 0,
        });
        specs.push(Spec {
            name: format!("layers.0.ffn.experts.{e}.w1.mul1"),
            dtype: "I32",
            shape: vec![],
            fill: 0,
        });
    }
    let mut file = image(&specs);
    let hl = u64::from_le_bytes(file[0..8].try_into().unwrap()) as usize;
    let mut pos = 8 + hl;
    for e in 0..3 {
        let tile = 2 * words[e];
        for kt in 0..2 {
            for nt in 0..16 {
                let v = (64 * e + 16 * kt + nt) as u8;
                for b in &mut file[pos + (kt * 16 + nt) * tile..][..tile] {
                    *b = v;
                }
            }
        }
        pos += 2 * 16 * tile;
        for b in &mut file[pos..pos + 64] {
            *b = (200 + e) as u8;
        }
        pos += 64;
        for j in 0..256 {
            file[pos + 2 * j] = j as u8;
        }
        pos += 512 + 4;
    }
    let tmp = TempDir::new("stage");
    tmp.write("x.safetensors", &file);
    let pack = Pack::open(&tmp.path()).unwrap();

    let mut parts = Vec::new();
    let mut prefixes = Vec::new();
    for e in 0..3 {
        let prefix = format!("layers.0.ffn.experts.{e}.w1");
        let g = Group::from_shape(&[2, 16, words[e]]).unwrap();
        parts.push(g.part(Split::Col, 1, 2).unwrap());
        prefixes.push(prefix);
    }
    let layout = Layout::of(&parts).unwrap();
    let x = ExpertsPlan {
        proj: ExpertProj::W1,
        form: ExpertsForm::Exl3(Exl3Experts {
            parts,
            prefixes: prefixes.clone(),
            layout,
        }),
    };
    let img = stage::experts(&pack, &x).unwrap();
    assert_eq!(img.k2, vec![4, 6, 4]);
    assert_eq!(img.offsets, vec![0, 2 * 8 * 64, 2 * 8 * 64 + 2 * 8 * 96]);
    for e in 0..3 {
        for kt in 0..2 {
            for j in 0..8 {
                let tile = 2 * words[e];
                assert_eq!(
                    img.trellis[img.offsets[e] as usize + (kt * 8 + j) * tile],
                    (64 * e + 16 * kt + 8 + j) as u8
                );
            }
        }
    }
    assert_eq!(img.suh[64], 201);
    assert_eq!(img.svh[0], 128);
    assert_eq!(img.svh[256], 128);
    assert_eq!(img.svh.len(), 3 * 256);

    let full = Group::from_shape(&[2, 16, words[1]]).unwrap();
    let gp = GroupPlan {
        proj: Proj::WqA,
        prefix: prefixes[1].clone(),
        split: Split::Row,
        form: Form::Exl3(Exl3Form {
            full,
            part: full.part(Split::Whole, 0, 2).unwrap(),
            marker: None,
        }),
        slice: 0,
    };
    let gi = stage::group(&pack, &gp).unwrap();
    assert_eq!(gi.trellis[(16 + 15) * 96], 64 + 16 + 15);
}

#[test]
fn a_cut_of_a_row_major_tensor_takes_the_asked_rows_and_byte_columns_whole_rows_in_one_read() {
    let mut data = image(&[Spec {
        name: "t.weight".into(),
        dtype: "U8",
        shape: vec![6, 8],
        fill: 0,
    }]);
    let at = data.len() - 48;
    for (i, b) in data[at..].iter_mut().enumerate() {
        *b = i as u8;
    }
    let tmp = TempDir::new("cut");
    tmp.write("model.safetensors", &data);
    let p = Pack::open(&tmp.path()).unwrap();
    let info = p.need("t.weight").unwrap();
    let mut out = [0u8; 6];
    stage_release::cut(
        &p,
        info,
        8,
        Share { lo: 3, len: 2 },
        Share { lo: 4, len: 3 },
        &mut out,
    )
    .unwrap();
    assert_eq!(out, [28, 29, 30, 36, 37, 38]);
    let mut rows = [0u8; 16];
    stage_release::cut(
        &p,
        info,
        8,
        Share { lo: 1, len: 2 },
        Share { lo: 0, len: 8 },
        &mut rows,
    )
    .unwrap();
    assert_eq!(rows, data[at + 8..at + 24]);
    let mut small = [0u8; 3];
    assert_eq!(
        stage_release::cut(
            &p,
            info,
            8,
            Share { lo: 0, len: 1 },
            Share { lo: 6, len: 3 },
            &mut small,
        ),
        Err(StageError::UnexpectedShape)
    );
}

fn pattern(t: usize, i: usize) -> u8 {
    ((t * 37 + i * 7 + i / 251) & 0xff) as u8
}

#[test]
fn release_images_fp8_rows_columns_and_block_scales_bf16_columns_and_mxfp4_experts_cut_from_their_stored_bytes(
) {
    let specs = [
        Spec {
            name: "f.weight".into(),
            dtype: "F8_E4M3",
            shape: vec![64, 64],
            fill: 0,
        },
        Spec {
            name: "f.scale".into(),
            dtype: "F8_E8M0",
            shape: vec![2, 2],
            fill: 0,
        },
        Spec {
            name: "b.weight".into(),
            dtype: "BF16",
            shape: vec![4, 8],
            fill: 0,
        },
        Spec {
            name: "blk.ffn.experts.0.w2.weight".into(),
            dtype: "I8",
            shape: vec![64, 32],
            fill: 0,
        },
        Spec {
            name: "blk.ffn.experts.0.w2.scale".into(),
            dtype: "F8_E8M0",
            shape: vec![64, 2],
            fill: 0,
        },
        Spec {
            name: "blk.ffn.experts.1.w2.weight".into(),
            dtype: "I8",
            shape: vec![64, 32],
            fill: 0,
        },
        Spec {
            name: "blk.ffn.experts.1.w2.scale".into(),
            dtype: "F8_E8M0",
            shape: vec![64, 2],
            fill: 0,
        },
    ];
    let sizes = [64 * 64, 4, 2 * 32, 64 * 32, 64 * 2, 64 * 32, 64 * 2];
    let mut img = image(&specs);
    let total: usize = sizes.iter().sum();
    let mut at = img.len() - total;
    for (t, &n) in sizes.iter().enumerate() {
        for i in 0..n {
            img[at + i] = pattern(t, i);
        }
        at += n;
    }
    let tmp = TempDir::new("release");
    tmp.write("model.safetensors", &img);
    let p = Pack::open(&tmp.path()).unwrap();

    let g = stage_release::group(
        &p,
        &Form::Fp8Block(tf_engine_host::plan::Fp8Form {
            weight: p.need("f.weight").unwrap(),
            scale: p.need("f.scale").unwrap(),
            n: 64,
            k: 64,
            rows: Share { lo: 32, len: 32 },
            cols: Share { lo: 32, len: 32 },
        }),
    )
    .unwrap();
    for r in 0..32 {
        for c in 0..32 {
            assert_eq!(g.w[r * 32 + c], pattern(0, (32 + r) * 64 + 32 + c));
        }
    }
    assert_eq!(g.s, vec![pattern(1, 3)]);

    let h = stage_release::group(
        &p,
        &Form::Bf16(Bf16Form {
            weight: p.need("b.weight").unwrap(),
            n: 4,
            k: 8,
            rows: Share { lo: 1, len: 2 },
            cols: Share { lo: 2, len: 4 },
        }),
    )
    .unwrap();
    for r in 0..2 {
        for c in 0..8 {
            assert_eq!(h.w[r * 8 + c], pattern(2, (1 + r) * 16 + 4 + c));
        }
    }
    assert_eq!(h.s.len(), 0);

    let x = ExpertsPlan {
        proj: ExpertProj::W2,
        form: ExpertsForm::Mxfp4(Mx4Experts {
            count: 2,
            ids: Share { lo: 0, len: 2 },
            n: 64,
            k: 64,
            rows: Share { lo: 0, len: 64 },
            cols: Share { lo: 32, len: 32 },
        }),
    };
    let e = stage_release::experts(&p, "blk", &x).unwrap();
    assert_eq!(e.w.len(), 2 * 64 * 16);
    for ex in 0..2 {
        for r in 0..64 {
            for c in 0..16 {
                assert_eq!(
                    e.w[(ex * 64 + r) * 16 + c],
                    pattern(3 + 2 * ex, r * 32 + 16 + c)
                );
            }
            assert_eq!(e.s[ex * 64 + r], pattern(4 + 2 * ex, r * 2 + 1));
        }
    }
}

#[test]
fn the_loaders_conversions_bf16_round_to_nearest_even_widening_fp16_storage() {
    assert_eq!(named::bf16_round(1.0), 0x3f80);
    // 1 + 2^-8 is a tie between 1.0 and 1 + 2^-7: even keeps 1.0; 1 + 3 * 2^-8 rounds up
    assert_eq!(named::bf16_round(1.00390625), 0x3f80);
    assert_eq!(named::bf16_round(1.01171875), 0x3f82);
    assert_eq!(named::bf16_widen(named::bf16_round(-2.5)), -2.5);
    let h = 0x3555u16.to_le_bytes();
    assert_eq!(named::load(DType::F16, &h, 0).unwrap(), 0.333251953125);
}

#[test]
fn engram_qk_decodes_stored_f32_bf16_f16_before_an_independently_widened_product() {
    let cases: [(&str, usize, f64); 3] = [
        ("F32", 4, 1.001f32 as f64),
        (
            "BF16",
            2,
            named::bf16_widen(named::bf16_round(1.001)) as f64,
        ),
        ("F16", 2, 1.0009765625),
    ];
    for (dtype, size, expected) in cases {
        let tmp = TempDir::new("qk");
        let mut data = image(&[Spec {
            name: "q".into(),
            dtype,
            shape: vec![1],
            fill: 0,
        }]);
        let value: f32 = 1.001;
        let len = data.len();
        if size == 4 {
            data[len - 4..].copy_from_slice(&value.to_bits().to_le_bytes());
        } else if dtype == "BF16" {
            let h = named::bf16_round(value);
            data[len - 2..].copy_from_slice(&h.to_le_bytes());
        } else {
            let h = 0x3c01u16;
            data[len - 2..].copy_from_slice(&h.to_le_bytes());
        }
        tmp.write("model.safetensors", &data);
        let p = Pack::open(&tmp.path()).unwrap();
        let mut b = Builder::new(&p, false);
        let mut pending: Option<Vec<f32>> = None;
        let tensor = NativePlan {
            name: "q".into(),
            info: p.get("q").unwrap(),
            slice: Slice::Whole,
            bytes: size as u64,
        };
        let qk = Rule {
            name: "qk",
            out: Out::Qk,
        };
        b.native("qk", qk, &tensor, 0, 1, None, &mut pending)
            .unwrap();
        b.native("qk", qk, &tensor, 0, 1, None, &mut pending)
            .unwrap();
        let got = f32::from_le_bytes(b.out[0].bytes[0..4].try_into().unwrap());
        // Independent scalar FP64 gate reference: RMS-normalized h=2, k=3, D=1, value=5, residual=2.
        let norm: f64 = 1.0 / (4.0f64 + 1e-6).sqrt() / (9.0f64 + 1e-6).sqrt();
        let ideal_gate = 1.0 / (1.0 + (-(6.0 * expected * expected * norm).sqrt()).exp());
        let image_gate = 1.0 / (1.0 + (-(6.0 * got as f64 * norm).sqrt()).exp());
        assert!(((2.0 + 5.0 * ideal_gate) - (2.0 + 5.0 * image_gate)).abs() < 1e-6);
        if size == 4 {
            let old_weight = named::bf16_widen(named::bf16_round(value))
                * named::bf16_widen(named::bf16_round(value));
            let old_gate = 1.0 / (1.0 + (-(6.0 * old_weight as f64 * norm).sqrt()).exp());
            assert!((ideal_gate - old_gate).abs() > 1e-5);
        }
        assert_eq!(got, (expected * expected) as f32);
        if size == 4 {
            assert_ne!(
                got,
                named::bf16_widen(named::bf16_round(value))
                    * named::bf16_widen(named::bf16_round(value))
            );
        }
        pending = Some(vec![0.0f32; 2]);
        assert_eq!(
            b.native("qk", qk, &tensor, 0, 1, None, &mut pending),
            Err(NamedError::UnexpectedTensor)
        );
        assert!(pending.is_none());
    }
}

#[test]
fn an_f16_router_bias_and_confidence_head_reach_the_forward_as_exactly_widened_fp32() {
    let bits = [0x3555u16, 0xc100, 0x7bff, 0x0001, 0x8000];
    let expected_bits = [
        0x3eaaa000u32,
        0xc0200000,
        0x477fe000,
        0x33800000,
        0x80000000,
    ];
    let tmp = TempDir::new("bias");
    let mut data = image(&[Spec {
        name: "b".into(),
        dtype: "F16",
        shape: vec![bits.len()],
        fill: 0,
    }]);
    let len = data.len();
    for (i, h) in bits.iter().enumerate() {
        data[len - 2 * bits.len() + 2 * i..][..2].copy_from_slice(&h.to_le_bytes());
    }
    tmp.write("model.safetensors", &data);
    let p = Pack::open(&tmp.path()).unwrap();
    let mut b = Builder::new(&p, false);
    let mut none: Option<Vec<f32>> = None;
    let tensor = NativePlan {
        name: "b".into(),
        info: p.get("b").unwrap(),
        slice: Slice::Whole,
        bytes: 2 * bits.len() as u64,
    };
    let bias_rule = named::rule("ffn.gate.bias").unwrap();
    b.native("L0.moe.bias", bias_rule, &tensor, 0, 1, None, &mut none)
        .unwrap();
    let conf_rule = Rule {
        name: "dspark.conf",
        out: Out::F32,
    };
    b.native("dspark.conf", conf_rule, &tensor, 0, 1, None, &mut none)
        .unwrap();
    assert_eq!(b.out.len(), 2);
    for n in &b.out {
        assert_eq!(n.kind, Kind::F32);
        for (i, &want) in expected_bits.iter().enumerate() {
            let got = u32::from_le_bytes(n.bytes[4 * i..4 * i + 4].try_into().unwrap());
            assert_eq!(got, want);
        }
    }
}

#[test]
fn a_float_projection_loads_as_fp32_holding_bf16_values_twice_its_stored_bytes() {
    let tmp = TempDir::new("plain");
    let data = image(&[
        Spec {
            name: "b".into(),
            dtype: "BF16",
            shape: vec![2, 8],
            fill: 0x3f,
        },
        Spec {
            name: "h".into(),
            dtype: "F16",
            shape: vec![2, 8],
            fill: 0x3c,
        },
    ]);
    tmp.write("model.safetensors", &data);
    let p = Pack::open(&tmp.path()).unwrap();
    // bf16 0x3f3f widens exactly; fp16 0x3c3c (1 + 60/1024) is a bf16 tie and rounds to even, 1.0625
    for (stored, bits) in [("b", 0x3f3f0000u32), ("h", 0x3f880000u32)] {
        let tensor = NativePlan {
            name: stored.into(),
            info: p.get(stored).unwrap(),
            slice: Slice::Whole,
            bytes: 32,
        };
        for suffix in [
            "attn.wq_a.weight",
            "attn.compressor.wkv.weight",
            "attn.compressor.wgate.weight",
            "attn.indexer.wk.weight",
            "attn.indexer.wq_b.weight",
        ] {
            let rule = named::rule(suffix).unwrap();
            let mut b = Builder::new(&p, false);
            let mut none: Option<Vec<f32>> = None;
            b.native(rule.name, rule, &tensor, 0, 1, None, &mut none)
                .unwrap();
            let n = b.find(rule.name).unwrap();
            assert!(n.name.ends_with(".plain") && n.kind == Kind::F32);
            assert_eq!(2 * tensor.info.nbytes, n.bytes.len() as u64);
            for i in 0..16 {
                let got = u32::from_le_bytes(n.bytes[4 * i..4 * i + 4].try_into().unwrap());
                assert_eq!(got, bits);
            }
        }
    }
}

fn native_plan(p: &Pack, name: &str, slice: Slice) -> NativePlan {
    let info = p.need(name).unwrap();
    NativePlan {
        name: name.to_string(),
        info,
        slice,
        bytes: info.nbytes,
    }
}

fn exl3_group(prefix: &str, shape: &[usize]) -> GroupPlan {
    let full = Group::from_shape(shape).unwrap();
    GroupPlan {
        proj: Proj::WqA,
        prefix: prefix.to_string(),
        split: Split::Whole,
        form: Form::Exl3(Exl3Form {
            full,
            part: full.part(Split::Whole, 0, 1).unwrap(),
            marker: None,
        }),
        slice: 0,
    }
}

fn exl3_experts(pack: &Pack, prefix: &str, proj: ExpertProj) -> ExpertsPlan {
    let info = pack.need(&format!("{prefix}.trellis")).unwrap();
    let g = Group::from_shape(info.dims()).unwrap();
    let part = g.part(Split::Whole, 0, 1).unwrap();
    let layout = Layout::of(&[part]).unwrap();
    ExpertsPlan {
        proj,
        form: ExpertsForm::Exl3(Exl3Experts {
            parts: vec![part],
            prefixes: vec![prefix.to_string()],
            layout,
        }),
    }
}

#[test]
fn metadata_only_all_has_the_same_names_shapes_and_empty_bytes_as_the_full_images() {
    let mut specs = vec![
        Spec {
            name: "layers.0.attn_norm.weight".into(),
            dtype: "BF16",
            shape: vec![4],
            fill: 0x3f,
        },
        Spec {
            name: "layers.0.ffn.gate.weight".into(),
            dtype: "BF16",
            shape: vec![2, 4],
            fill: 0x3f,
        },
        Spec {
            name: "layers.0.ffn.gate.bias".into(),
            dtype: "F32",
            shape: vec![2],
            fill: 0,
        },
        Spec {
            name: "layers.0.attn.attn_sink".into(),
            dtype: "F32",
            shape: vec![4],
            fill: 0,
        },
        Spec {
            name: "layers.0.attn.wq_a.trellis".into(),
            dtype: "I16",
            shape: vec![1, 1, 32],
            fill: 0,
        },
        Spec {
            name: "layers.0.attn.wq_a.suh".into(),
            dtype: "F16",
            shape: vec![16],
            fill: 0,
        },
        Spec {
            name: "layers.0.attn.wq_a.svh".into(),
            dtype: "F16",
            shape: vec![16],
            fill: 0,
        },
        Spec {
            name: "embed.weight".into(),
            dtype: "BF16",
            shape: vec![128, 4],
            fill: 0x3f,
        },
        Spec {
            name: "norm.weight".into(),
            dtype: "BF16",
            shape: vec![4],
            fill: 0x3f,
        },
        Spec {
            name: "head.weight".into(),
            dtype: "BF16",
            shape: vec![16, 4],
            fill: 0x3f,
        },
    ];
    for e in 0..1 {
        for w in ["w1", "w2", "w3"] {
            specs.push(Spec {
                name: format!("layers.0.ffn.experts.{e}.{w}.trellis"),
                dtype: "I16",
                shape: vec![1, 1, 32],
                fill: 0,
            });
            specs.push(Spec {
                name: format!("layers.0.ffn.experts.{e}.{w}.suh"),
                dtype: "F16",
                shape: vec![16],
                fill: 0,
            });
            specs.push(Spec {
                name: format!("layers.0.ffn.experts.{e}.{w}.svh"),
                dtype: "F16",
                shape: vec![16],
                fill: 0,
            });
        }
    }
    let tmp = TempDir::new("meta");
    tmp.write("model.safetensors", &image(&specs));
    let p = Pack::open(&tmp.path()).unwrap();

    let experts = [
        exl3_experts(&p, "layers.0.ffn.experts.0.w1", ExpertProj::W1),
        exl3_experts(&p, "layers.0.ffn.experts.0.w2", ExpertProj::W2),
        exl3_experts(&p, "layers.0.ffn.experts.0.w3", ExpertProj::W3),
    ];
    let layer = LayerPlan {
        index: 0,
        prefix: "layers.0".into(),
        mode: Mode::Full,
        groups: vec![exl3_group("layers.0.attn.wq_a", &[1, 1, 32])],
        natives: vec![
            native_plan(&p, "layers.0.attn_norm.weight", Slice::Whole),
            native_plan(&p, "layers.0.ffn.gate.weight", Slice::Whole),
            native_plan(&p, "layers.0.ffn.gate.bias", Slice::Whole),
            native_plan(&p, "layers.0.attn.attn_sink", Slice::Heads),
        ],
        experts,
        gate_up_mismatch: 0,
    };
    let head = GroupPlan {
        proj: Proj::WqA,
        prefix: "head".into(),
        split: Split::Col,
        form: Form::Bf16(Bf16Form {
            weight: p.need("head.weight").unwrap(),
            n: 16,
            k: 4,
            rows: Share { lo: 0, len: 16 },
            cols: Share { lo: 0, len: 4 },
        }),
        slice: 0,
    };
    let plan = Plan {
        rank: 0,
        world: 1,
        layers: vec![layer],
        top: vec![
            native_plan(&p, "embed.weight", Slice::VocabRows),
            native_plan(&p, "norm.weight", Slice::Whole),
        ],
        head: Some(head),
        dspark: None,
        leftovers: Vec::new(),
    };

    let mut meta = Builder::new(&p, true);
    meta.all(&plan, 1).unwrap();
    let mut full = Builder::new(&p, false);
    full.all(&plan, 1).unwrap();
    assert_eq!(meta.out.len(), full.out.len());
    for (m, f) in meta.out.iter().zip(&full.out) {
        assert_eq!(m.name, f.name);
        assert_eq!(m.kind, f.kind);
        assert_eq!(m.shape, f.shape);
        assert_eq!(m.rank, f.rank);
        assert!(m.bytes.is_empty());
        let elements: usize = f.shape[..f.rank as usize].iter().product();
        assert_eq!(f.bytes.len(), elements * f.kind.size());
    }
    assert_eq!(meta.find("L0.attn.sink").unwrap().shape, [4, 1, 1, 1]);
    assert_eq!(meta.find("embed").unwrap().shape, [128, 4, 1, 1]);
    assert_eq!(meta.find("L0.moe.w1.trellis").unwrap().shape, [1, 1, 1, 32]);
    assert_eq!(meta.find("head.w").unwrap().kind, Kind::Bf16);
}

#[test]
fn a_dangling_engram_q_is_engram_half_and_metadata_only_skips_q_weight() {
    let tmp = TempDir::new("half");
    let data = image(&[Spec {
        name: "layers.0.engram.q_weight".into(),
        dtype: "BF16",
        shape: vec![1, 4],
        fill: 0x3f,
    }]);
    tmp.write("model.safetensors", &data);
    let p = Pack::open(&tmp.path()).unwrap();
    let q = native_plan(&p, "layers.0.engram.q_weight", Slice::Whole);
    let dummy = ExpertsPlan {
        proj: ExpertProj::W1,
        form: ExpertsForm::Mxfp4(Mx4Experts {
            count: 0,
            ids: Share { lo: 0, len: 0 },
            n: 0,
            k: 0,
            rows: Share { lo: 0, len: 0 },
            cols: Share { lo: 0, len: 0 },
        }),
    };
    let layer = LayerPlan {
        index: 0,
        prefix: "layers.0".into(),
        mode: Mode::Full,
        groups: Vec::new(),
        natives: vec![q.clone()],
        experts: [dummy.clone(), dummy.clone(), dummy],
        gate_up_mismatch: 0,
    };

    let mut b = Builder::new(&p, false);
    assert_eq!(b.layer(&layer, 1, 0, 1), Err(NamedError::EngramHalf));

    let mut meta = Builder::new(&p, true);
    let qk = Rule {
        name: "engram.qk",
        out: Out::Qk,
    };
    let mut pending = None;
    meta.native("L0.engram.qk", qk, &q, 0, 1, None, &mut pending)
        .unwrap();
    assert!(meta.out.is_empty());
    assert!(pending.is_none());
}
