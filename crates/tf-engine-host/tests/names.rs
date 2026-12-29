//! Pack tensor names, TP splits, native shapes and the ignore list, ported from `names.zig`.

use tf_config::Config;
use tf_engine_host::names::{
    block_groups, block_natives, block_prefix, expert_name, group_name, ignored, release_blocks,
    release_expert_name, release_name, ExpertProj, Proj, Store,
};
use tf_safetensors::DType;

#[test]
fn the_releases_block_2_is_a_ratio_2_kv_and_index_source_with_its_compressor_gate() {
    let c = Config::default();
    assert_eq!(block_prefix(&c, 41), "mtp.1");
    let g = block_groups(&c, 2, 1, 2, true).unwrap();
    let names: Vec<String> = g
        .iter()
        .map(|s| group_name(*s, "layers.2"))
        .collect();
    assert_eq!(names[3], "layers.2.attn.wo_a.slice.4");
    assert_eq!(g.len(), 3 + 4 + 1 + 3 + 1 + 3);
    assert_eq!(g[3].k, 4096);
    assert_eq!(g[7].k, 8192);

    let g20 = block_groups(&c, 20, 0, 2, true).unwrap();
    for s in &g20 {
        assert_ne!(s.proj, Proj::CompWgate);
    }
    assert_eq!(block_groups(&c, 24, 0, 2, false).unwrap().len(), 3 + 4 + 1 + 1);
    assert_eq!(block_groups(&c, 30, 0, 2, false).unwrap().len(), 3 + 4 + 1);
    assert_eq!(block_groups(&c, 41, 0, 2, true).unwrap().len(), 3 + 4 + 1 + 3);
    let g14 = block_groups(&c, 14, 0, 2, true).unwrap();
    assert_eq!(g14[15].proj, Proj::EngramWkv);
    assert_eq!(expert_name("layers.3", 17, ExpertProj::W2), "layers.3.ffn.experts.17.w2");
}

#[test]
fn natives_and_the_ignore_list() {
    let c = Config::default();
    let n = block_natives(&c, 41);
    for s in &n {
        if s.suffix == "ffn.gate.weight" {
            assert_eq!(s.shape[0], 128);
        }
    }
    assert_eq!(block_natives(&c, 0)[2].shape[0], 24);
    let has = |name: &str| name == "layers.2.attn.indexer.wk.trellis";
    assert!(ignored("layers.2.attn.indexer.wk.weight", has));
    assert!(!ignored("layers.2.attn.kv_norm.weight", has));
    assert!(ignored("vision.blocks.3.mlp.w1.weight", has));
    assert!(ignored("layers.9.ffn.gate.bias_vl", has));
    assert!(Store::Half.accepts(DType::F16) && !Store::F32.accepts(DType::Bf16));
    assert!(
        Store::Bias.accepts(DType::F16)
            && Store::Bias.accepts(DType::Bf16)
            && !Store::F32.accepts(DType::F16)
    );
}

#[test]
fn release_names_and_blocks_follow_the_forward_order() {
    let c = Config::default();
    assert_eq!(release_name("layers.2", "attn.wq_a"), "layers.2.attn.wq_a.weight");
    assert_eq!(
        release_expert_name("layers.3", 17, ExpertProj::W1),
        "layers.3.ffn.experts.17.w1.weight"
    );
    assert_eq!(ExpertProj::W2.split(), tf_engine_host::names::Split::Row);
    assert_eq!(ExpertProj::W1.kn(&c), [c.hidden, c.expert_width]);
    assert_eq!(ExpertProj::W2.kn(&c), [c.expert_width, c.hidden]);
    let r = release_blocks(&c, 14, true);
    assert!(r.iter().any(|s| s.proj == tf_engine_host::names::ReleaseProj::EngramEmbed));
    assert!(r.iter().any(|s| s.proj == tf_engine_host::names::ReleaseProj::EngramWkv));
    let plain = tf_engine_host::names::plain_of(
        *block_groups(&c, 0, 0, 1, false)
            .unwrap()
            .iter()
            .find(|s| s.proj == Proj::WqA)
            .unwrap(),
    )
    .unwrap();
    assert_eq!(plain.suffix, "attn.wq_a.weight");
    assert_eq!(plain.dims(), &[c.q_lora, c.hidden]);
}
