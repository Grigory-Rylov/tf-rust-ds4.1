//! Served knob host tests, ported from `serve_knobs_test.zig`.

use tf_config::Config;
use tf_engine_host::knob_types::{KnobError, PfDense};
use tf_engine_host::router_gemv::RouterMode;
use tf_engine_host::serve_knobs::{
    expert_topp, float_linear, gather_bf16, gm_v2, gm_v3, kv_norm_store, pf_dense, pf_dense_fp8,
    prefill_mode, prefill_rows, prefetch_ahead, prompt_split, prompt_tail, router,
    router_group_rot, stream_scratch, x3ld_epi, x3ld_epi_pd, PrefillMode, PromptTail,
};
use tf_engine_host::x3gm::GmMode;

fn get_from<'a>(pairs: &'a [(&'a str, &'a str)]) -> impl Fn(&str) -> Option<String> + 'a {
    move |name| {
        pairs
            .iter()
            .find(|(k, _)| *k == name)
            .map(|(_, v)| (*v).to_string())
    }
}

#[test]
fn gm_v2_v3_default_to_the_served_env_and_parse() {
    let empty: &[(&str, &str)] = &[];
    // the served environment runs TF_DSV41_GM_V2=1, TF_DSV41_GM_V3=1; the Rust defaults match
    assert_eq!(gm_v2(&get_from(empty)).unwrap(), GmMode::One);
    assert!(gm_v3(&get_from(empty)).unwrap());
    for (value, mode) in [("0", GmMode::Off), ("1", GmMode::One), ("split", GmMode::Split)] {
        let p = [("TF_DSV41_GM_V2", value)];
        assert_eq!(gm_v2(&get_from(&p)).unwrap(), mode, "GM_V2={value}");
    }
    let p = [("TF_DSV41_GM_V2", "2")];
    assert_eq!(gm_v2(&get_from(&p)), Err(KnobError::InvalidEnvironment));
    let p = [("TF_DSV41_GM_V3", "0")];
    assert!(!gm_v3(&get_from(&p)).unwrap());
    let p = [("TF_DSV41_GM_V3", "1")];
    assert!(gm_v3(&get_from(&p)).unwrap());
}

#[test]
fn x3ld_epi_defaults_to_the_served_env_and_pd_is_1_or_2() {
    let empty: &[(&str, &str)] = &[];
    // the served environment runs TF_DSV41_X3LD_EPI=1 and TF_DSV41_X3LD_EPI_PD=2; the Rust defaults match
    assert!(x3ld_epi(&get_from(empty)).unwrap());
    assert_eq!(x3ld_epi_pd(&get_from(empty)).unwrap(), 2);
    assert_eq!(x3ld_epi(&get_from(&[("TF_DSV41_X3LD_EPI", "0")])).unwrap(), false);
    assert!(x3ld_epi(&get_from(&[("TF_DSV41_X3LD_EPI", "1")])).unwrap());
    assert_eq!(
        x3ld_epi(&get_from(&[("TF_DSV41_X3LD_EPI", "2")])),
        Err(KnobError::InvalidEnvironment)
    );
    for pd in [1u32, 2] {
        let v = pd.to_string();
        assert_eq!(
            x3ld_epi_pd(&get_from(&[("TF_DSV41_X3LD_EPI_PD", &v)])).unwrap(),
            pd
        );
    }
    for bad in ["0", "3", "x"] {
        assert_eq!(
            x3ld_epi_pd(&get_from(&[("TF_DSV41_X3LD_EPI_PD", bad)])),
            Err(KnobError::InvalidEnvironment)
        );
    }
}

#[test]
fn gather_bf16_is_opt_in_and_accepts_only_zero_or_one() {
    let empty: &[(&str, &str)] = &[];
    assert!(!gather_bf16(&get_from(empty)).unwrap());
    assert!(!gather_bf16(&get_from(&[("TF_DSV41_GATHER_BF16", "0")])).unwrap());
    assert!(gather_bf16(&get_from(&[("TF_DSV41_GATHER_BF16", "1")])).unwrap());
    assert!(!gather_bf16(&get_from(&[("TF_DSV41_GATHER_BF16", "")])).unwrap());
    for bad in ["2", "x", "true"] {
        assert_eq!(
            gather_bf16(&get_from(&[("TF_DSV41_GATHER_BF16", bad)])),
            Err(KnobError::InvalidEnvironment),
            "GATHER_BF16={bad}"
        );
    }
}

#[test]
fn router_mode_defaults_to_auto_and_expert_topp_accepts_only_zero_or_the_unit_interval() {
    let empty: &[(&str, &str)] = &[];
    assert_eq!(router(&get_from(empty)).unwrap(), RouterMode::Auto);
    assert_eq!(router(&get_from(&[("TF_DSV41_ROUTER", "gemv")])).unwrap(), RouterMode::Gemv);
    assert_eq!(router(&get_from(&[("TF_DSV41_ROUTER", " triton ")])).unwrap(), RouterMode::Triton);
    assert_eq!(router(&get_from(&[("TF_DSV41_ROUTER", "auto")])).unwrap(), RouterMode::Auto);
    assert_eq!(
        router(&get_from(&[("TF_DSV41_ROUTER", "other")])),
        Err(KnobError::InvalidEnvironment)
    );
    assert_eq!(expert_topp(&get_from(empty)).unwrap(), None);
    assert_eq!(expert_topp(&get_from(&[("TF_DSV41_EXPERT_TOPP", "0")])).unwrap(), None);
    assert_eq!(
        expert_topp(&get_from(&[("TF_DSV41_EXPERT_TOPP", "0.85")])).unwrap(),
        Some(0.85)
    );
    assert_eq!(
        expert_topp(&get_from(&[("TF_DSV41_EXPERT_TOPP", "1")])).unwrap(),
        Some(1.0)
    );
    for bad in ["-0.5", "1.5", "nan", "text"] {
        assert_eq!(
            expert_topp(&get_from(&[("TF_DSV41_EXPERT_TOPP", bad)])),
            Err(KnobError::InvalidEnvironment),
            "TF_DSV41_EXPERT_TOPP={bad}"
        );
    }
}

#[test]
fn router_grouping_rotation_fusion_is_explicitly_opt_in() {
    let empty: &[(&str, &str)] = &[];
    assert!(!router_group_rot(&get_from(empty)).unwrap());
    for value in ["0", "", " "] {
        let pairs = [("TF_DSV41_ROUTER_GROUP_ROT", value)];
        assert!(!router_group_rot(&get_from(&pairs)).unwrap());
    }
    for value in ["false", "yes", "2"] {
        let pairs = [("TF_DSV41_ROUTER_GROUP_ROT", value)];
        assert_eq!(
            router_group_rot(&get_from(&pairs)),
            Err(KnobError::InvalidEnvironment)
        );
    }
    let pairs = [("TF_DSV41_ROUTER_GROUP_ROT", " 1 ")];
    assert!(router_group_rot(&get_from(&pairs)).unwrap());
}

#[test]
fn pfdense_pick_uses_override_table_small_config_and_heuristic() {
    let entries = PfDense::parse_table(
        br#"{"4096,1024": {"cfg": 1, "group": 4, "small": 3, "small_rows": 512}, "1024, 7168": {"cfg": 7}}"#,
    )
    .unwrap();
    let p = PfDense {
        entries,
        override_cfg: None,
    };
    assert_eq!(p.pick(4096, 1024, 10, 2048), [1, 4]);
    assert_eq!(p.pick(4096, 1024, 10, 512), [3, 4]);
    assert_eq!(p.pick(1024, 7168, 8, 2048), [7, 8]);
    // not in the table: pfdense.heuristic on 48 SMs
    assert_eq!(p.pick(4096, 4096, 10, 2048), [5, 8]);
    assert_eq!(PfDense::default().pick(4096, 1024, 10, 2048), [5, 8]);
    assert_eq!(PfDense::default().pick(4096, 1024, 10, 512), [4, 8]);
    assert_eq!(PfDense::default().pick(4096, 512, 10, 256), [6, 8]);
    let o = PfDense {
        entries: p.entries.clone(),
        override_cfg: Some([5, 2]),
    };
    assert_eq!(o.pick(4096, 1024, 10, 2048), [5, 2]);
    assert_eq!(
        PfDense::parse_table(br#"{"4096": {"cfg": 1}}"#).unwrap_err(),
        KnobError::BadTable
    );
    assert_eq!(
        PfDense::parse_table(br#"{"4096,128": {"group": 1}}"#).unwrap_err(),
        KnobError::BadTable
    );
    assert!(PfDense::eligible(4096, 1024, 16, false));
    assert!(!PfDense::eligible(4096, 1024, 16, true));
    assert!(!PfDense::eligible(4096, 1024, 6, false));
    assert!(!PfDense::eligible(4160, 1024, 8, false));
}

#[test]
fn serve_knob_readers_pf_dense_modes_prefill_rows_prefetch_ahead_and_prefill_mode() {
    let empty: &[(&str, &str)] = &[];
    assert!(pf_dense(&get_from(empty)).unwrap().is_none());
    assert_eq!(prefill_rows(&get_from(empty)).unwrap(), None);
    assert!(!prefetch_ahead(&get_from(empty)).unwrap());
    assert_eq!(prefill_mode(&get_from(empty)).unwrap(), PrefillMode::Full);

    let pairs = [
        ("TF_DSV41_PF_DENSE", "off"),
        ("TF_DSV41_PREFILL_CHUNK", "2048"),
        ("TF_DSV41_PREFILL_ROWS", "1024"),
        ("TF_DSV41_PREFETCH_AHEAD", "1"),
        ("TF_DSV41_PREFILL", "replay"),
    ];
    let get = get_from(&pairs);
    assert!(pf_dense(&get).unwrap().is_none());
    assert_eq!(prefill_rows(&get).unwrap(), Some(1024));
    assert!(prefetch_ahead(&get).unwrap());
    assert_eq!(prefill_mode(&get).unwrap(), PrefillMode::Replay);

    let pairs = [
        ("TF_DSV41_PF_DENSE", "fused"),
        ("TF_DSV41_PF_DENSE_CFG", "3,16"),
    ];
    let p = pf_dense(&get_from(&pairs)).unwrap().unwrap();
    assert_eq!(p.override_cfg, Some([3, 16]));

    let pairs = [("TF_DSV41_PF_DENSE", "tiles")];
    assert_eq!(
        pf_dense(&get_from(&pairs)),
        Err(KnobError::InvalidEnvironment)
    );
    let pairs = [("TF_DSV41_PREFILL_ROWS", "1000")];
    assert_eq!(
        prefill_rows(&get_from(&pairs)),
        Err(KnobError::InvalidEnvironment)
    );

    // the served table file through the reader
    let dir = std::env::temp_dir().join(format!("tf-knobs-test-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("pfdense-table.json");
    std::fs::write(&path, br#"{"4096,1024": {"cfg": 2, "group": 8}}"#).unwrap();
    let path_s = path.to_str().unwrap().to_string();
    let get = move |name: &str| -> Option<String> {
        match name {
            "TF_DSV41_PF_DENSE" => Some("fused".to_string()),
            "TF_DSV41_PF_DENSE_TABLE" => Some(path_s.clone()),
            _ => None,
        }
    };
    let t = pf_dense(&get).unwrap().unwrap();
    assert_eq!(t.pick(4096, 1024, 10, 2048), [2, 8]);
    std::fs::remove_dir_all(&dir).ok();
}

#[test]
fn pf_dense_fp8_is_on_unless_explicitly_zero() {
    let empty: &[(&str, &str)] = &[];
    assert!(pf_dense_fp8(&get_from(empty)).unwrap());
    assert!(pf_dense_fp8(&get_from(&[("TF_DSV41_PF_DENSE_FP8", "1")])).unwrap());
    assert!(!pf_dense_fp8(&get_from(&[("TF_DSV41_PF_DENSE_FP8", "0")])).unwrap());
    assert!(pf_dense_fp8(&get_from(&[("TF_DSV41_PF_DENSE_FP8", " ")])).unwrap());
    assert_eq!(
        pf_dense_fp8(&get_from(&[("TF_DSV41_PF_DENSE_FP8", "false")])),
        Err(KnobError::InvalidEnvironment)
    );
}

#[test]
fn prompt_tail_verify_prefill_and_split() {
    let empty: &[(&str, &str)] = &[];
    assert_eq!(prompt_tail(&get_from(empty)).unwrap(), PromptTail::Verify);
    let pairs = [("TF_DSV41_PROMPT_TAIL", "prefill")];
    assert_eq!(prompt_tail(&get_from(&pairs)).unwrap(), PromptTail::Prefill);
    let pairs = [("TF_DSV41_PROMPT_TAIL", "decode")];
    assert_eq!(
        prompt_tail(&get_from(&pairs)),
        Err(KnobError::InvalidEnvironment)
    );
    for n in [1usize, 2, 45, 2048, 2049, 4097] {
        let v = prompt_split(n, PromptTail::Verify);
        assert_eq!(v.prefill, n - 1);
        assert_eq!(v.window, 1);
        let p = prompt_split(n, PromptTail::Prefill);
        assert_eq!(p.prefill, n);
        assert_eq!(p.window, 0);
    }
}

#[test]
fn stream_topk_resident_scratch_matches_budget_at_1m() {
    let cfg = Config::default();
    assert_eq!(stream_scratch(&cfg, 4096, 2048), 0);
    assert_eq!(stream_scratch(&cfg, 1 << 20, 2048), 256 << 20);
    assert_eq!(stream_scratch(&cfg, 1 << 20, 512), 128 << 20);
}

#[test]
fn kv_norm_store_and_router_group_rot_are_separately_opt_in() {
    let empty: &[(&str, &str)] = &[];
    assert!(!kv_norm_store(&get_from(empty)).unwrap());
    for value in ["0", "", " "] {
        let pairs = [("TF_DSV41_KV_NORM_STORE", value)];
        assert!(!kv_norm_store(&get_from(&pairs)).unwrap());
    }
    for value in ["false", "yes", "2"] {
        let pairs = [("TF_DSV41_KV_NORM_STORE", value)];
        assert_eq!(
            kv_norm_store(&get_from(&pairs)),
            Err(KnobError::InvalidEnvironment)
        );
    }
    let pairs = [("TF_DSV41_ROUTER_GROUP_ROT", "1")];
    assert!(!kv_norm_store(&get_from(&pairs)).unwrap());
    assert!(router_group_rot(&get_from(&pairs)).unwrap());
    let pairs = [("TF_DSV41_KV_NORM_STORE", " 1 ")];
    assert!(kv_norm_store(&get_from(&pairs)).unwrap());
}

#[test]
fn float_linear_projections_are_opt_in() {
    let empty: &[(&str, &str)] = &[];
    assert!(!float_linear(&get_from(empty)).unwrap());
    for value in ["0", "", " "] {
        let pairs = [("TF_DSV41_FLOAT_LINEAR", value)];
        assert!(!float_linear(&get_from(&pairs)).unwrap());
    }
    for value in ["false", "yes", "2"] {
        let pairs = [("TF_DSV41_FLOAT_LINEAR", value)];
        assert_eq!(
            float_linear(&get_from(&pairs)),
            Err(KnobError::InvalidEnvironment)
        );
    }
    let pairs = [("TF_DSV41_FLOAT_LINEAR", " 1 ")];
    assert!(float_linear(&get_from(&pairs)).unwrap());
}
