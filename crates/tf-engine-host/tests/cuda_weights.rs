//! CUDA weight admission over synthetic packs, ported from `cuda_weights.zig`.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use tf_config::{Config, Mode};
use tf_engine_host::cuda_weights::{admit_group, admit_plan, CudaWeightError};
use tf_engine_host::exl3_layout::{Codebook, Group, Part, Span, Split, MARKER_MUL1};
use tf_engine_host::names::{self, ExpertProj};
use tf_engine_host::pack::Pack;
use tf_engine_host::partition::Share;
use tf_engine_host::plan::{
    Dspark, Exl3Experts, Exl3Form, ExpertsForm, ExpertsPlan, Form, GroupPlan, LayerPlan, Mx4Experts,
    Plan,
};
use tf_safetensors::DType;

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "tf-cw-{tag}-{}-{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> String {
        self.0.to_string_lossy().into_owned()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn image(specs: &[(&str, &str, &[usize], Option<u32>)]) -> Vec<u8> {
    let mut json = String::from("{\"__metadata__\":{\"format\":\"pt\"}");
    let mut at = 0usize;
    for (name, dtype, shape, _) in specs {
        let dt = DType::parse(dtype.as_bytes()).unwrap();
        let mut n = dt.size();
        for &d in *shape {
            n *= d;
        }
        let shape_text: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        json.push_str(&format!(
            ",\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            name,
            dtype,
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
    for (_, dtype, shape, marker) in specs {
        let mut n = DType::parse(dtype.as_bytes()).unwrap().size();
        for &d in *shape {
            n *= d;
        }
        let start = out.len();
        out.resize(start + n, 0);
        if let Some(v) = marker {
            out[start..start + 4].copy_from_slice(&v.to_le_bytes());
        }
    }
    out
}

fn group_plan(prefix: &str, shape: &[usize], marker: Option<&str>) -> GroupPlan {
    let g = Group::from_shape(shape).unwrap();
    GroupPlan {
        proj: names::Proj::WqA,
        prefix: prefix.to_string(),
        split: Split::Whole,
        form: Form::Exl3(Exl3Form {
            full: g,
            part: Part {
                group: g,
                trellis: Span::default(),
                suh: Span::default(),
                svh: Span::default(),
            },
            marker: marker.map(str::to_string),
        }),
        slice: 0,
    }
}

fn dummy_experts() -> [ExpertsPlan; 3] {
    let form = ExpertsForm::Mxfp4(Mx4Experts {
        count: 0,
        ids: Share { lo: 0, len: 0 },
        n: 0,
        k: 0,
        rows: Share { lo: 0, len: 0 },
        cols: Share { lo: 0, len: 0 },
    });
    [
        ExpertsPlan {
            proj: ExpertProj::W1,
            form: form.clone(),
        },
        ExpertsPlan {
            proj: ExpertProj::W2,
            form: form.clone(),
        },
        ExpertsPlan {
            proj: ExpertProj::W3,
            form,
        },
    ]
}

fn plan_with_group(group: GroupPlan) -> Plan {
    Plan {
        rank: 0,
        world: 2,
        layers: vec![LayerPlan {
            index: 0,
            prefix: "layers.0".into(),
            mode: Mode::Full,
            groups: vec![group],
            natives: Vec::new(),
            experts: dummy_experts(),
            gate_up_mismatch: 0,
        }],
        top: Vec::new(),
        head: None,
        dspark: None,
        leftovers: Vec::new(),
    }
}

#[test]
fn admit_group_checks_codebook_and_linear_width_tables() {
    let tmp = TempDir::new("group");
    let img = image(&[
        ("p.trellis", "I16", &[8, 8, 32], None),
        ("p.suh", "F16", &[128], None),
        ("p.svh", "F16", &[128], None),
        ("p.mul1", "I32", &[], Some(MARKER_MUL1)),
    ]);
    fs::write(tmp.0.join("model.safetensors"), img).unwrap();
    let pack = Pack::open(&tmp.path()).unwrap();
    admit_group(&pack, &group_plan("p", &[8, 8, 32], Some("p.mul1"))).unwrap();

    let inst3 = image(&[
        ("q.trellis", "I16", &[8, 8, 32], None),
        ("q.suh", "F16", &[128], None),
        ("q.svh", "F16", &[128], None),
    ]);
    let tmp2 = TempDir::new("inst3");
    fs::write(tmp2.0.join("model.safetensors"), inst3).unwrap();
    let pack2 = Pack::open(&tmp2.path()).unwrap();
    assert_eq!(
        admit_group(&pack2, &group_plan("q", &[8, 8, 32], None)),
        Err(CudaWeightError::UnsupportedCudaCodebook)
    );

    let odd = image(&[
        ("r.trellis", "I16", &[8, 8, 72], None),
        ("r.suh", "F16", &[128], None),
        ("r.svh", "F16", &[128], None),
        ("r.mul1", "I32", &[], Some(MARKER_MUL1)),
    ]);
    let tmp3 = TempDir::new("odd");
    fs::write(tmp3.0.join("model.safetensors"), odd).unwrap();
    let pack3 = Pack::open(&tmp3.path()).unwrap();
    assert_eq!(
        admit_group(&pack3, &group_plan("r", &[8, 8, 72], Some("r.mul1"))),
        Err(CudaWeightError::UnsupportedCudaWidth)
    );
    assert_eq!(
        pack3.codebook("r").unwrap(),
        Codebook::Mul1
    );
}

#[test]
fn admit_plan_checks_layers_head_dspark_and_unclaimed_tensors() {
    let cfg = Config::default();
    let tmp = TempDir::new("plan");
    let img = image(&[
        ("p.trellis", "I16", &[8, 8, 32], None),
        ("p.suh", "F16", &[128], None),
        ("p.svh", "F16", &[128], None),
        ("p.mul1", "I32", &[], Some(MARKER_MUL1)),
    ]);
    fs::write(tmp.0.join("model.safetensors"), img).unwrap();
    let pack = Pack::open(&tmp.path()).unwrap();
    let group = group_plan("p", &[8, 8, 32], Some("p.mul1"));

    let mut plan = plan_with_group(group.clone());
    admit_plan(&cfg, &pack, &plan).unwrap();

    plan.head = Some(group.clone());
    admit_plan(&cfg, &pack, &plan).unwrap();
    plan.dspark = Some(Dspark {
        main_proj: group.clone(),
        natives: Vec::new(),
        confidence: None,
    });
    admit_plan(&cfg, &pack, &plan).unwrap();

    plan.leftovers = vec!["extra".into()];
    assert_eq!(
        admit_plan(&cfg, &pack, &plan),
        Err(CudaWeightError::UnclaimedTensor)
    );
    plan.leftovers.clear();
    let mut missing = Pack::open(&tmp.path()).unwrap();
    missing.missing = 1;
    assert_eq!(
        admit_plan(&cfg, &missing, &plan),
        Err(CudaWeightError::UnclaimedTensor)
    );

    let mut bad_cfg = cfg.clone();
    bad_cfg.vocab += 128;
    assert!(matches!(
        admit_plan(&bad_cfg, &pack, &plan),
        Err(CudaWeightError::Config(_))
    ));

    let mut exl3_layer = plan.clone();
    let parts = vec![Part {
        group: Group::from_shape(&[8, 8, 32]).unwrap(),
        trellis: Span::default(),
        suh: Span::default(),
        svh: Span::default(),
    }];
    exl3_layer.layers[0].experts[0] = ExpertsPlan {
        proj: ExpertProj::W1,
        form: ExpertsForm::Exl3(Exl3Experts {
            layout: tf_engine_host::exl3_layout::Layout::of(&parts).unwrap(),
            parts,
            prefixes: vec!["p".into()],
        }),
    };
    admit_plan(&cfg, &pack, &exl3_layer).unwrap();
    let parts = vec![Part {
        group: Group::from_shape(&[8, 8, 128]).unwrap(),
        trellis: Span::default(),
        suh: Span::default(),
        svh: Span::default(),
    }];
    exl3_layer.layers[0].experts[0] = ExpertsPlan {
        proj: ExpertProj::W1,
        form: ExpertsForm::Exl3(Exl3Experts {
            layout: tf_engine_host::exl3_layout::Layout::of(&parts).unwrap(),
            parts: parts.clone(),
            prefixes: vec!["p".into()],
        }),
    };
    assert_eq!(
        admit_plan(&cfg, &pack, &exl3_layer),
        Err(CudaWeightError::UnsupportedCudaExpertWidth)
    );

    let layout = tf_engine_host::exl3_layout::Layout::of(&parts).unwrap();
    exl3_layer.layers[0].experts[0] = ExpertsPlan {
        proj: ExpertProj::W1,
        form: ExpertsForm::Exl3(Exl3Experts {
            layout,
            parts,
            prefixes: Vec::new(),
        }),
    };
    assert_eq!(
        admit_plan(&cfg, &pack, &exl3_layer),
        Err(CudaWeightError::InvalidExperts)
    );
}
