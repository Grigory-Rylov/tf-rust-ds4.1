//! Rank planning from pack headers alone, ported from `plan.zig` tests and `host_test.zig`.

use tf_config::{Config, Mode};
use tf_engine_host::exl3_layout::Split;
use tf_engine_host::names;
use tf_engine_host::pack::Pack;
use tf_engine_host::plan::{self, Form, Options, PlanError};
use tf_engine_host::plan_release;
use tf_engine_host::projection;
use tf_engine_host::stage_range::Rank as StageRank;

fn put(json: &mut String, at: &mut u64, first: &mut bool, skip: &str, name: &str, dtype: &str, shape: &[u64]) {
    if !skip.is_empty() && name == skip {
        return;
    }
    let mut n: u64 = match dtype {
        "F32" | "I32" => 4,
        "F8_E4M3" | "F8_E8M0" | "I8" => 1,
        _ => 2,
    };
    for &d in shape {
        n *= d;
    }
    let shape: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
    json.push_str(&format!(
        "{}\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
        if *first { "" } else { "," },
        name,
        dtype,
        shape.join(","),
        *at,
        *at + n
    ));
    *at += n;
    *first = false;
}

fn put_group(
    json: &mut String,
    at: &mut u64,
    first: &mut bool,
    skip: &str,
    p: &str,
    k: u64,
    n: u64,
    words: u64,
) {
    put(json, at, first, skip, &format!("{p}.trellis"), "I16", &[k / 16, n / 16, words]);
    put(json, at, first, skip, &format!("{p}.suh"), "F16", &[k]);
    put(json, at, first, skip, &format!("{p}.svh"), "F16", &[n]);
    put(json, at, first, skip, &format!("{p}.mul1"), "I32", &[]);
}

/// Header JSON of a pack for `c`, named as the release packs are (their index, pattern by pattern), header only.
fn tiny_pack_json(c: &Config, extra: &str, skip: &str) -> (String, u64) {
    let mut json = String::from("{");
    let mut at: u64 = 0;
    let mut first = true;
    let d = c.hidden as u64;
    for l in 0..c.all_layers() {
        let p = if l < c.layers {
            format!("layers.{l}")
        } else {
            format!("mtp.{}", l - c.layers)
        };
        let e_count: u64 = if l < c.layers {
            c.experts as u64
        } else {
            c.dspark_experts as u64
        };
        for s in ["attn_norm.weight", "ffn_norm.weight"] {
            put(&mut json, &mut at, &mut first, skip, &format!("{p}.{s}"), "BF16", &[d]);
        }
        for s in ["attn", "ffn"] {
            put(&mut json, &mut at, &mut first, skip, &format!("{p}.hc_{s}_fn"), "F32", &[24, 4 * d]);
            put(&mut json, &mut at, &mut first, skip, &format!("{p}.hc_{s}_base"), "F32", &[24]);
            put(&mut json, &mut at, &mut first, skip, &format!("{p}.hc_{s}_scale"), "F32", &[3]);
        }
        put(&mut json, &mut at, &mut first, skip, &format!("{p}.attn.q_norm.weight"), "BF16", &[c.q_lora as u64]);
        put(&mut json, &mut at, &mut first, skip, &format!("{p}.attn.kv_norm.weight"), "BF16", &[c.head_dim as u64]);
        put(&mut json, &mut at, &mut first, skip, &format!("{p}.attn.attn_sink"), "F32", &[c.heads as u64]);
        put_group(&mut json, &mut at, &mut first, skip, &format!("{p}.attn.wq_a"), d, c.q_lora as u64, 64);
        put_group(&mut json, &mut at, &mut first, skip, &format!("{p}.attn.wkv"), d, c.head_dim as u64, 80);
        put_group(&mut json, &mut at, &mut first, skip, &format!("{p}.attn.wq_b"), c.q_lora as u64, c.heads as u64 * c.head_dim as u64, 64);
        for g in 0..c.o_groups {
            put_group(
                &mut json,
                &mut at,
                &mut first,
                skip,
                &format!("{p}.attn.wo_a.slice.{g}"),
                (c.heads / c.o_groups) as u64 * c.head_dim as u64,
                c.o_lora as u64,
                64,
            );
        }
        put_group(
            &mut json,
            &mut at,
            &mut first,
            skip,
            &format!("{p}.attn.wo_b"),
            c.o_groups as u64 * c.o_lora as u64,
            d,
            64,
        );
        if l < c.layers && c.is_kv_source(l) {
            put_group(&mut json, &mut at, &mut first, skip, &format!("{p}.attn.compressor.wkv"), d, c.head_dim as u64, 80);
            if c.compress_ratio(l) == 2 {
                put_group(&mut json, &mut at, &mut first, skip, &format!("{p}.attn.compressor.wgate"), d, c.head_dim as u64, 80);
            }
            put(&mut json, &mut at, &mut first, skip, &format!("{p}.attn.compressor.norm.weight"), "BF16", &[c.head_dim as u64]);
            put_group(&mut json, &mut at, &mut first, skip, &format!("{p}.attn.indexer.wk"), c.head_dim as u64, c.index_dim as u64, 128);
            put(&mut json, &mut at, &mut first, skip, &format!("{p}.attn.indexer.k_norm.weight"), "BF16", &[c.index_dim as u64]);
        }
        if l < c.layers && c.is_index_source(l) {
            put_group(
                &mut json,
                &mut at,
                &mut first,
                skip,
                &format!("{p}.attn.indexer.wq_b"),
                c.q_lora as u64,
                c.index_heads as u64 * c.index_dim as u64,
                80,
            );
            put(&mut json, &mut at, &mut first, skip, &format!("{p}.attn.indexer.weights_proj.weight"), "BF16", &[c.index_heads as u64, d]);
        }
        if c.is_engram(l) {
            put_group(
                &mut json,
                &mut at,
                &mut first,
                skip,
                &format!("{p}.engram.wkv"),
                c.hash_cols() as u64 * c.engram_head_dim as u64,
                (c.engram_max_ngram + 1) as u64 * d,
                64,
            );
            put(&mut json, &mut at, &mut first, skip, &format!("{p}.engram.q_weight"), "BF16", &[c.hc_mult as u64, d]);
            put(&mut json, &mut at, &mut first, skip, &format!("{p}.engram.k_weight"), "BF16", &[c.hc_mult as u64, d]);
        }
        put(&mut json, &mut at, &mut first, skip, &format!("{p}.ffn.gate.weight"), "BF16", &[e_count, d]);
        put(&mut json, &mut at, &mut first, skip, &format!("{p}.ffn.gate.bias"), "F32", &[e_count]);
        put(&mut json, &mut at, &mut first, skip, &format!("{p}.ffn.gate.bias_vl"), "F32", &[e_count]);
        for m in ["w1", "w2", "w3"] {
            let kn: [u64; 2] = if m == "w2" {
                [c.expert_width as u64, d]
            } else {
                [d, c.expert_width as u64]
            };
            put_group(&mut json, &mut at, &mut first, skip, &format!("{p}.ffn.shared_experts.{m}"), kn[0], kn[1], 80);
            for e in 0..e_count {
                let words: u64 = if l == 2 && ((e == 1 && m == "w2") || (e == 3 && m == "w1")) {
                    48
                } else {
                    32
                };
                put_group(
                    &mut json,
                    &mut at,
                    &mut first,
                    skip,
                    &format!("{p}.ffn.experts.{e}.{m}"),
                    kn[0],
                    kn[1],
                    words,
                );
            }
        }
    }
    put(&mut json, &mut at, &mut first, skip, "embed.weight", "BF16", &[c.vocab as u64, d]);
    put(&mut json, &mut at, &mut first, skip, "norm.weight", "BF16", &[d]);
    put_group(&mut json, &mut at, &mut first, skip, "head", d, c.vocab as u64, 96);
    let last = c.mtp_layers - 1;
    put_group(&mut json, &mut at, &mut first, skip, &format!("mtp.{last}.main_proj"), 3 * d, d, 64);
    for s in ["main_norm", "norm"] {
        put(&mut json, &mut at, &mut first, skip, &format!("mtp.{last}.{s}.weight"), "BF16", &[d]);
    }
    for s in ["embed", "head"] {
        put(
            &mut json,
            &mut at,
            &mut first,
            skip,
            &format!("mtp.{last}.markov_head.{s}.weight"),
            "BF16",
            &[c.vocab as u64, c.dspark_markov_rank as u64],
        );
    }
    put(
        &mut json,
        &mut at,
        &mut first,
        skip,
        &format!("mtp.{last}.confidence_head.proj.weight"),
        "F32",
        &[1, d + c.dspark_markov_rank as u64],
    );
    put(&mut json, &mut at, &mut first, skip, "vision.norm.weight", "BF16", &[d]);
    put(&mut json, &mut at, &mut first, skip, "image_start", "BF16", &[d]);
    if !extra.is_empty() {
        put(&mut json, &mut at, &mut first, skip, extra, "BF16", &[4]);
    }
    json.push('}');
    (json, at)
}

fn put_fp8(json: &mut String, at: &mut u64, first: &mut bool, prefix: &str, n: u64, k: u64) {
    put(json, at, first, "", &format!("{prefix}.weight"), "F8_E4M3", &[n, k]);
    put(
        json,
        at,
        first,
        "",
        &format!("{prefix}.scale"),
        "F8_E8M0",
        &[(n + 31) / 32, (k + 31) / 32],
    );
}

fn put_mxfp4(json: &mut String, at: &mut u64, first: &mut bool, prefix: &str, n: u64, k: u64) {
    put(json, at, first, "", &format!("{prefix}.weight"), "I8", &[n, k / 2]);
    put(json, at, first, "", &format!("{prefix}.scale"), "F8_E8M0", &[n, k / 32]);
}

/// Header JSON of a release-format pack (FP8 blocks, MXFP4 experts, BF16 head and matrices) for `c`.
fn release_pack_json(c: &Config) -> (String, u64) {
    let mut json = String::from("{");
    let mut at: u64 = 0;
    let mut first = true;
    let d = c.hidden as u64;
    for l in 0..c.all_layers() {
        let p = if l < c.layers {
            format!("layers.{l}")
        } else {
            format!("mtp.{}", l - c.layers)
        };
        let e_count: u64 = if l < c.layers {
            c.experts as u64
        } else {
            c.dspark_experts as u64
        };
        for s in ["attn_norm.weight", "ffn_norm.weight"] {
            put(&mut json, &mut at, &mut first, "", &format!("{p}.{s}"), "BF16", &[d]);
        }
        for s in ["attn", "ffn"] {
            put(&mut json, &mut at, &mut first, "", &format!("{p}.hc_{s}_fn"), "F32", &[24, 4 * d]);
            put(&mut json, &mut at, &mut first, "", &format!("{p}.hc_{s}_base"), "F32", &[24]);
            put(&mut json, &mut at, &mut first, "", &format!("{p}.hc_{s}_scale"), "F32", &[3]);
        }
        put(&mut json, &mut at, &mut first, "", &format!("{p}.attn.q_norm.weight"), "BF16", &[c.q_lora as u64]);
        put(&mut json, &mut at, &mut first, "", &format!("{p}.attn.kv_norm.weight"), "BF16", &[c.head_dim as u64]);
        put(&mut json, &mut at, &mut first, "", &format!("{p}.attn.attn_sink"), "F32", &[c.heads as u64]);
        put_fp8(&mut json, &mut at, &mut first, &format!("{p}.attn.wq_a"), c.q_lora as u64, d);
        put_fp8(&mut json, &mut at, &mut first, &format!("{p}.attn.wkv"), c.head_dim as u64, d);
        put_fp8(
            &mut json,
            &mut at,
            &mut first,
            &format!("{p}.attn.wq_b"),
            c.heads as u64 * c.head_dim as u64,
            c.q_lora as u64,
        );
        put_fp8(
            &mut json,
            &mut at,
            &mut first,
            &format!("{p}.attn.wo_a"),
            c.o_groups as u64 * c.o_lora as u64,
            (c.heads / c.o_groups) as u64 * c.head_dim as u64,
        );
        put_fp8(
            &mut json,
            &mut at,
            &mut first,
            &format!("{p}.attn.wo_b"),
            d,
            c.o_groups as u64 * c.o_lora as u64,
        );
        put_fp8(
            &mut json,
            &mut at,
            &mut first,
            &format!("{p}.ffn.shared_experts.w1"),
            c.expert_width as u64,
            d,
        );
        put_fp8(
            &mut json,
            &mut at,
            &mut first,
            &format!("{p}.ffn.shared_experts.w2"),
            d,
            c.expert_width as u64,
        );
        put_fp8(
            &mut json,
            &mut at,
            &mut first,
            &format!("{p}.ffn.shared_experts.w3"),
            c.expert_width as u64,
            d,
        );
        if l < c.layers && c.is_kv_source(l) {
            put_fp8(&mut json, &mut at, &mut first, &format!("{p}.attn.compressor.wkv"), c.head_dim as u64, d);
            if c.compress_ratio(l) > 1 {
                put_fp8(&mut json, &mut at, &mut first, &format!("{p}.attn.compressor.wgate"), c.head_dim as u64, d);
            }
            put(&mut json, &mut at, &mut first, "", &format!("{p}.attn.compressor.norm.weight"), "BF16", &[c.head_dim as u64]);
            put_fp8(&mut json, &mut at, &mut first, &format!("{p}.attn.indexer.wk"), c.index_dim as u64, c.head_dim as u64);
            put(&mut json, &mut at, &mut first, "", &format!("{p}.attn.indexer.k_norm.weight"), "BF16", &[c.index_dim as u64]);
        }
        if l < c.layers && c.is_index_source(l) {
            put_fp8(
                &mut json,
                &mut at,
                &mut first,
                &format!("{p}.attn.indexer.wq_b"),
                c.index_heads as u64 * c.index_dim as u64,
                c.q_lora as u64,
            );
            put(&mut json, &mut at, &mut first, "", &format!("{p}.attn.indexer.weights_proj.weight"), "BF16", &[c.index_heads as u64, d]);
        }
        if c.is_engram(l) {
            let li = c.engram_layers.iter().position(|&x| x == l).unwrap();
            let rows = c.engram_rows[li];
            put_fp8(
                &mut json,
                &mut at,
                &mut first,
                &format!("{p}.engram.wkv"),
                (c.hc_mult + 1) as u64 * d,
                (c.engram_max_ngram - 1) as u64 * c.engram_heads as u64 * c.engram_head_dim as u64,
            );
            put(&mut json, &mut at, &mut first, "", &format!("{p}.engram.embed.weight"), "F8_E4M3", &[rows, 256]);
            put(&mut json, &mut at, &mut first, "", &format!("{p}.engram.embed.scale"), "F8_E8M0", &[rows, 8]);
            put(&mut json, &mut at, &mut first, "", &format!("{p}.engram.q_weight"), "BF16", &[c.hc_mult as u64, d]);
            put(&mut json, &mut at, &mut first, "", &format!("{p}.engram.k_weight"), "BF16", &[c.hc_mult as u64, d]);
        }
        put(&mut json, &mut at, &mut first, "", &format!("{p}.ffn.gate.weight"), "BF16", &[e_count, d]);
        put(&mut json, &mut at, &mut first, "", &format!("{p}.ffn.gate.bias"), "F32", &[e_count]);
        put(&mut json, &mut at, &mut first, "", &format!("{p}.ffn.gate.bias_vl"), "F32", &[e_count]);
        for e in 0..e_count {
            for m in ["w1", "w2", "w3"] {
                let (k, n) = if m == "w2" {
                    (c.expert_width as u64, d)
                } else {
                    (d, c.expert_width as u64)
                };
                put_mxfp4(&mut json, &mut at, &mut first, &format!("{p}.ffn.experts.{e}.{m}"), n, k);
            }
        }
    }
    put(&mut json, &mut at, &mut first, "", "embed.weight", "BF16", &[c.vocab as u64, d]);
    put(&mut json, &mut at, &mut first, "", "norm.weight", "BF16", &[d]);
    put(&mut json, &mut at, &mut first, "", "head.weight", "BF16", &[c.vocab as u64, d]);
    let last = c.mtp_layers - 1;
    put(&mut json, &mut at, &mut first, "", &format!("mtp.{last}.main_proj.weight"), "BF16", &[d, 3 * d]);
    for s in ["main_norm", "norm"] {
        put(&mut json, &mut at, &mut first, "", &format!("mtp.{last}.{s}.weight"), "BF16", &[d]);
    }
    for s in ["embed", "head"] {
        put(
            &mut json,
            &mut at,
            &mut first,
            "",
            &format!("mtp.{last}.markov_head.{s}.weight"),
            "BF16",
            &[c.vocab as u64, c.dspark_markov_rank as u64],
        );
    }
    put(
        &mut json,
        &mut at,
        &mut first,
        "",
        &format!("mtp.{last}.confidence_head.proj.weight"),
        "F32",
        &[1, d + c.dspark_markov_rank as u64],
    );
    put(&mut json, &mut at, &mut first, "", "vision.norm.weight", "BF16", &[d]);
    put(&mut json, &mut at, &mut first, "", "image_start", "BF16", &[d]);
    json.push('}');
    (json, at)
}

fn pack_of(json: &str, data_len: u64) -> Pack {
    let mut p = Pack::new();
    p.add_header("model.safetensors", json.as_bytes(), data_len)
        .unwrap();
    p
}

fn tiny_plan(c: &Config, extra: &str, skip: &str, rank: u32) -> Result<plan::Plan, PlanError> {
    let (json, at) = tiny_pack_json(c, extra, skip);
    let p = pack_of(&json, at);
    plan::build(
        c,
        &p,
        Options {
            rank,
            world: 2,
            ..Options::default()
        },
    )
}

fn plan_of(c: &Config, stored: &Config, rank: u32) -> Result<plan::Plan, PlanError> {
    let (json, at) = tiny_pack_json(stored, "", "");
    let p = pack_of(&json, at);
    plan::build(
        c,
        &p,
        Options {
            rank,
            world: 2,
            ..Options::default()
        },
    )
}

#[test]
fn a_synthetic_pack_both_ranks_plan_every_block_and_the_parts_tile_the_full_tensors() {
    let c = tf_config::tiny();
    let r0 = tiny_plan(&c, "", "", 0).unwrap();
    let r1 = tiny_plan(&c, "", "", 1).unwrap();
    assert_eq!(r0.leftovers.len(), 0);
    assert_eq!(r0.layers.len(), 10);
    let l2 = &r0.layers[2];
    assert_eq!(l2.mode, Mode::Full);
    fn experts(l: &plan::LayerPlan, i: usize) -> &plan::Exl3Experts {
        match &l.experts[i].form {
            plan::ExpertsForm::Exl3(x) => x,
            _ => panic!("exl3 expected"),
        }
    }
    assert!(matches!(
        experts(l2, 1).layout.kind,
        tf_engine_host::exl3_layout::LayoutKind::Ragged
    ));
    assert!(matches!(
        experts(l2, 0).layout.kind,
        tf_engine_host::exl3_layout::LayoutKind::Ragged
    ));
    assert!(matches!(
        experts(l2, 2).layout.kind,
        tf_engine_host::exl3_layout::LayoutKind::Stack
    ));
    assert_eq!(l2.gate_up_mismatch, 1);
    assert_eq!(experts(l2, 1).layout.widths(), 2);
    assert!(matches!(
        experts(&r0.layers[3], 1).layout.kind,
        tf_engine_host::exl3_layout::LayoutKind::Stack
    ));
    assert_eq!(experts(&r0.layers[8], 0).layout.count(), 4);
    for (x, y) in r0.layers.iter().zip(&r1.layers) {
        for (g0, g1) in x.groups.iter().zip(&y.groups) {
            let (Form::Exl3(f0), Form::Exl3(f1)) = (&g0.form, &g1.form) else {
                panic!("exl3 expected")
            };
            if g0.split == Split::Whole {
                assert_eq!(f0.full.trellis_bytes(), f0.part.trellis.bytes());
            } else {
                assert_eq!(
                    f0.full.trellis_bytes(),
                    f0.part.trellis.bytes() + f1.part.trellis.bytes()
                );
            }
        }
    }
    let (Form::Exl3(h0), Form::Exl3(h1)) = (
        &r0.head.as_ref().unwrap().form,
        &r1.head.as_ref().unwrap().form,
    ) else {
        panic!("head exl3 expected")
    };
    assert_eq!(
        h0.full.trellis_bytes(),
        h0.part.trellis.bytes() + h1.part.trellis.bytes()
    );
    assert_eq!(r0.dspark.as_ref().unwrap().main_proj.prefix, "mtp.1.main_proj");
    assert!(r0.dspark.as_ref().unwrap().confidence.is_some());
    assert_eq!(r0.bytes(), r1.bytes());
    assert_eq!(r0.top[0].bytes, 128 * 256 * 2);
}

#[test]
fn a_synthetic_pack_unknown_names_are_leftovers_missing_ones_and_wrong_shapes_are_refused() {
    let c = tf_config::tiny();
    let p = tiny_plan(&c, "layers.3.attn.mystery", "", 0).unwrap();
    assert_eq!(p.leftovers, vec!["layers.3.attn.mystery"]);
    assert_eq!(
        tiny_plan(&c, "", "layers.5.ffn.experts.6.w3.svh", 0).unwrap_err(),
        PlanError::MissingTensor
    );
    assert_eq!(
        tiny_plan(&c, "", "layers.4.attn.indexer.k_norm.weight", 1).unwrap_err(),
        PlanError::MissingTensor
    );
    let mut wide = c.clone();
    wide.q_lora = 48;
    assert_eq!(
        plan_of(&wide, &c, 0).unwrap_err(),
        PlanError::UnexpectedShape
    );
}

#[test]
fn an_f16_router_bias_plans_as_its_stored_slice_an_f16_sink_is_refused() {
    let c = tf_config::tiny();
    let count = c.experts_of(9).0;
    let data = format!(
        "{{\"mtp.1.ffn.gate.bias\":{{\"dtype\":\"F16\",\"shape\":[{}],\"data_offsets\":[0,{}]}},\
         \"mtp.1.attn.attn_sink\":{{\"dtype\":\"F16\",\"shape\":[{}],\"data_offsets\":[{},{}]}}}}",
        count,
        2 * count,
        c.heads,
        2 * count,
        2 * count + 2 * c.heads
    );
    let p = pack_of(&data, 2 * count as u64 + 2 * c.heads as u64);
    let mut b = plan::Builder::new(&c, &p, Options { rank: 0, world: 1, ..Options::default() });
    let specs = names::block_natives_with_bias(&c, 9, false);
    let bias = specs.iter().find(|s| s.suffix == "ffn.gate.bias").copied().unwrap();
    let sink = specs.iter().find(|s| s.suffix == "attn.attn_sink").copied().unwrap();
    let v = b.native("mtp.1.ffn.gate.bias", bias).unwrap();
    assert_eq!(v.bytes, 2 * count as u64);
    assert_eq!(
        b.native("mtp.1.attn.attn_sink", sink).unwrap_err(),
        PlanError::UnexpectedTensor
    );
}

#[test]
fn cuda_rank_planning_selects_exl3_over_a_kept_dense_sibling_from_headers_alone() {
    let prefix = "layers.2.attn.compressor.wkv";
    let dense = "{\"layers.2.attn.compressor.wkv.weight\":{\"dtype\":\"BF16\",\"shape\":[512,5120],\"data_offsets\":[0,5242880]}}";
    let quant = "{\"layers.2.attn.compressor.wkv.trellis\":{\"dtype\":\"I16\",\"shape\":[320,32,80],\"data_offsets\":[0,1638400]},\
        \"layers.2.attn.compressor.wkv.suh\":{\"dtype\":\"F16\",\"shape\":[5120],\"data_offsets\":[1638400,1648640]},\
        \"layers.2.attn.compressor.wkv.svh\":{\"dtype\":\"F16\",\"shape\":[512],\"data_offsets\":[1648640,1649664]}}";
    let mut p = Pack::new();
    p.add_header("native.safetensors", dense.as_bytes(), 5242880).unwrap();
    p.add_header("layer-02.safetensors", quant.as_bytes(), 1649664).unwrap();
    let c = Config::default();
    for rank in 0..2 {
        let mut b = plan::Builder::new(&c, &p, Options { rank, world: 2, ..Options::default() });
        let g = b.group(names::Proj::WqA, prefix, Split::Whole, 5120, 512).unwrap();
        let Form::Exl3(f) = g.form else { panic!("exl3") };
        assert_eq!(f.full.k2(), 10);
        assert_eq!(f.part.trellis.bytes(), 1638400);
        assert!(!b.used.contains("layers.2.attn.compressor.wkv.weight"));
        assert!(names::ignored("layers.2.attn.compressor.wkv.weight", |s| p.has(s)));
    }
    assert!(matches!(
        projection::read(&p, prefix).unwrap(),
        projection::Projection::Dense { .. }
    ));
    let mut reversed = Pack::new();
    reversed.add_header("layer-02.safetensors", quant.as_bytes(), 1649664).unwrap();
    reversed.add_header("native.safetensors", dense.as_bytes(), 5242880).unwrap();
    assert_eq!(projection::cuda_group(&reversed, prefix).unwrap().k2(), 10);
    assert!(reversed.set_dtype(
        "layers.2.attn.compressor.wkv.trellis",
        tf_safetensors::DType::F16
    ));
    assert_eq!(
        projection::cuda_group(&reversed, prefix).unwrap_err(),
        projection::ProjectionError::BadTrellis
    );
    p.remove_name("layers.2.attn.compressor.wkv.weight");
    assert_eq!(projection::cuda_group(&p, prefix).unwrap().k2(), 10);
    p.remove_name("layers.2.attn.compressor.wkv.trellis");
    assert_eq!(
        projection::cuda_group(&p, prefix).unwrap_err(),
        projection::ProjectionError::MissingTensor
    );
    p.add_header("dense-only.safetensors", dense.as_bytes(), 5242880).unwrap();
    assert_eq!(
        projection::cuda_group(&p, prefix).unwrap_err(),
        projection::ProjectionError::UnsupportedDenseProjection
    );
}

#[test]
fn float_linear_off_refuses_a_float_only_projection_and_on_plans_it_as_a_native_matrix() {
    let prefix = "layers.2.attn.compressor.wkv";
    let c = Config::default();
    let mut p = Pack::new();
    p.add_header(
        "float.safetensors",
        "{\"layers.2.attn.compressor.wkv.weight\":{\"dtype\":\"BF16\",\"shape\":[512,5120],\"data_offsets\":[0,5242880]}}".as_bytes(),
        5242880,
    )
    .unwrap();
    let spec = names::GroupSpec {
        proj: names::Proj::CompWkv,
        suffix: "attn.compressor.wkv",
        slice: 0,
        split: Split::Whole,
        k: c.hidden,
        n: c.head_dim,
    };
    let mut off = plan::Builder::new(&c, &p, Options { rank: 1, world: 2, ..Options::default() });
    assert!(off.plain_spec(spec, 2, prefix).is_none());
    assert_eq!(
        off.group(spec.proj, prefix, spec.split, spec.k, spec.n).unwrap_err(),
        PlanError::MissingTensor
    );
    let mut on = plan::Builder::new(
        &c,
        &p,
        Options {
            rank: 1,
            world: 2,
            float_linear: true,
            ..Options::default()
        },
    );
    let plain = on.plain_spec(spec, 2, prefix).unwrap();
    let v = on.native("layers.2.attn.compressor.wkv.weight", plain).unwrap();
    assert_eq!(v.bytes, 5242880);
    assert!(on.used.contains("layers.2.attn.compressor.wkv.weight"));
    assert!(on.plain_spec(spec, c.layers, prefix).is_none());
    let mut col = spec;
    col.split = Split::Col;
    assert!(names::plain_of(col).is_none());
    let mut wkv = spec;
    wkv.proj = names::Proj::Wkv;
    assert!(names::plain_of(wkv).is_none());
    drop(on);
    p.add_header(
        "layer-02.safetensors",
        "{\"layers.2.attn.compressor.wkv.trellis\":{\"dtype\":\"I16\",\"shape\":[320,32,80],\"data_offsets\":[0,1638400]}}".as_bytes(),
        1638400,
    )
    .unwrap();
    let on2 = plan::Builder::new(
        &c,
        &p,
        Options {
            rank: 1,
            world: 2,
            float_linear: true,
            ..Options::default()
        },
    );
    assert!(on2.plain_spec(spec, 2, prefix).is_none());
}

#[test]
fn float_linear_leaves_a_dense_projection_with_rotation_scales_refused_on_or_off() {
    let prefix = "layers.2.attn.compressor.wkv";
    let c = Config::default();
    let mut p = Pack::new();
    p.add_header(
        "dense.safetensors",
        "{\"layers.2.attn.compressor.wkv.weight\":{\"dtype\":\"BF16\",\"shape\":[512,5120],\"data_offsets\":[0,5242880]},\
        \"layers.2.attn.compressor.wkv.suh\":{\"dtype\":\"F16\",\"shape\":[5120],\"data_offsets\":[5242880,5253120]},\
        \"layers.2.attn.compressor.wkv.svh\":{\"dtype\":\"F16\",\"shape\":[512],\"data_offsets\":[5253120,5254144]}}".as_bytes(),
        5254144,
    )
    .unwrap();
    let spec = names::GroupSpec {
        proj: names::Proj::CompWkv,
        suffix: "attn.compressor.wkv",
        slice: 0,
        split: Split::Whole,
        k: c.hidden,
        n: c.head_dim,
    };
    for on in [false, true] {
        let mut b = plan::Builder::new(
            &c,
            &p,
            Options {
                rank: 1,
                world: 2,
                float_linear: on,
                ..Options::default()
            },
        );
        assert!(b.plain_spec(spec, 2, prefix).is_none());
        assert_eq!(
            b.group(spec.proj, prefix, spec.split, spec.k, spec.n).unwrap_err(),
            PlanError::UnsupportedDenseProjection
        );
    }
}

#[test]
fn a_release_pack_plans_fp8_blocks_mxfp4_experts_bf16_head_and_engram_table() {
    let mut c = tf_config::tiny();
    c.format = tf_config::Format::ReleaseFp8;
    c.index_dim = 128;
    c.engram_rows = vec![8];
    let (json, at) = release_pack_json(&c);
    let p = pack_of(&json, at);
    let r0 = plan::build(
        &c,
        &p,
        Options {
            rank: 0,
            world: 2,
            ..Options::default()
        },
    )
    .unwrap();
    let r1 = plan::build(
        &c,
        &p,
        Options {
            rank: 1,
            world: 2,
            ..Options::default()
        },
    )
    .unwrap();
    assert_eq!(r0.leftovers, Vec::<String>::new());
    assert_eq!(r1.leftovers, Vec::<String>::new());
    assert_eq!(r0.layers.len(), 10);
    assert_eq!(r0.bytes(), r1.bytes());
    assert!(r0.bytes() > 0);
    let l2 = &r0.layers[2];
    let wq_a = l2.groups.iter().find(|g| g.prefix == "layers.2.attn.wq_a").unwrap();
    assert!(matches!(wq_a.form, Form::Fp8Block(_)));
    let wq_b = l2.groups.iter().find(|g| g.prefix == "layers.2.attn.wq_b").unwrap();
    let Form::Fp8Block(f) = &wq_b.form else {
        panic!("fp8 wq_b")
    };
    assert_eq!(f.rows, tf_engine_host::partition::Share { lo: 0, len: 128 });
    assert_eq!(f.cols, tf_engine_host::partition::Share { lo: 0, len: 32 });
    let wo_a = l2.groups.iter().find(|g| g.prefix == "layers.2.attn.wo_a").unwrap();
    assert_eq!(wo_a.slice, 0);
    assert_eq!(r1.layers[2].groups.iter().find(|g| g.prefix == "layers.2.attn.wo_a").unwrap().slice, 1);
    let w1 = &l2.experts[0];
    let plan::ExpertsForm::Mxfp4(m) = &w1.form else {
        panic!("mxfp4 w1")
    };
    assert_eq!(m.count, c.experts);
    assert_eq!(m.ids, tf_engine_host::partition::Share { lo: 0, len: c.experts });
    assert_eq!(m.rows, tf_engine_host::partition::Share { lo: 0, len: 128 });
    assert_eq!(m.cols, tf_engine_host::partition::Share { lo: 0, len: 256 });
    let engram = r0.layers[1].groups.iter().find(|g| g.prefix == "layers.1.engram.wkv").unwrap();
    assert!(matches!(engram.form, Form::Fp8Block(_)));
    let head = r0.head.as_ref().unwrap();
    let Form::Bf16(h) = &head.form else { panic!("bf16 head") };
    assert_eq!(h.rows, tf_engine_host::partition::Share { lo: 0, len: 128 });
    assert_eq!(r1.head.as_ref().unwrap().prefix, "head");
    let dspark = r0.dspark.as_ref().unwrap();
    assert!(matches!(dspark.main_proj.form, Form::Bf16(_)));
    assert!(dspark.confidence.is_some());
}

#[test]
fn world_four_default_configuration_plans_every_rank_without_payload_reads() {
    let cfg = Config::default();
    let (json, at) = tiny_pack_json(&cfg, "", "");
    let p = pack_of(&json, at);
    for rank in 0..4 {
        let plan = plan::build(
            &cfg,
            &p,
            Options {
                rank,
                world: 4,
                ..Options::default()
            },
        )
        .unwrap();
        assert_eq!(plan.layers.len(), cfg.all_layers() as usize);
        assert_eq!(plan.leftovers.len(), 0);
    }
    let stage_a = plan::build_stage(&cfg, &p, StageRank::SparkA).unwrap();
    assert_eq!(stage_a.layers.len(), 14);
    assert_eq!(stage_a.top.len(), 1);
    assert!(stage_a.head.is_none());
    let stage_b = plan::build_stage(&cfg, &p, StageRank::SparkB).unwrap();
    assert_eq!(stage_b.layers.len(), 18);
    assert!(stage_b.top.is_empty());
    assert_eq!(
        plan::build_stage(&cfg, &p, StageRank::Studio).unwrap_err(),
        PlanError::UnsupportedCudaStage
    );
    for rank in 0..2 {
        let front = plan::build_front_tp(&cfg, &p, rank, 2, false).unwrap();
        assert_eq!(front.layers.len(), 32);
        assert_eq!(front.top.len(), 1);
        assert!(front.head.is_none());
    }
    let checkpoint = plan::CheckpointPlan::init(
        &p,
        &["layers.2.attn.compressor.wkv", "head"],
    )
    .unwrap();
    assert_eq!(checkpoint.projections.len(), 2);
    assert!(matches!(
        checkpoint.projections[0].1,
        projection::Projection::Exl3 { .. }
    ));
}

#[test]
fn native_and_release_dimensions_above_u32_are_refused_not_truncated() {
    let c = Config::default();
    let huge = (1u64 << 32) + 128;
    let mut p = Pack::new();
    p.add_header(
        "huge.safetensors",
        format!(
            "{{\"big.weight\":{{\"dtype\":\"BF16\",\"shape\":[{huge}],\"data_offsets\":[0,{}]}}}}",
            huge * 2
        )
        .as_bytes(),
        huge * 2,
    )
    .unwrap();
    let mut b = plan::Builder::new(&c, &p, Options::default());
    let spec = names::NativeSpec::v("big.weight", names::Store::Norm, 128);
    assert_eq!(
        b.native("big.weight", spec).unwrap_err(),
        PlanError::UnexpectedTensor
    );

    let huge_release = (1u64 << 32) + 32;
    let mut p = Pack::new();
    p.add_header(
        "huge-release.safetensors",
        format!(
            "{{\"big.weight\":{{\"dtype\":\"BF16\",\"shape\":[{huge_release},1],\"data_offsets\":[0,{}]}}}}",
            huge_release * 2
        )
        .as_bytes(),
        huge_release * 2,
    )
    .unwrap();
    let mut b = plan::Builder::new(&c, &p, Options::default());
    assert_eq!(
        plan_release::group(
            &mut b,
            names::Proj::WqA,
            "big",
            Split::Whole,
            None,
            None,
            [32, 1],
        )
        .unwrap_err(),
        PlanError::UnexpectedShape
    );
}
