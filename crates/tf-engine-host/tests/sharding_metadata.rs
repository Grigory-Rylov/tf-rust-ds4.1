//! Mesh shard cuts, release cuts and EXL3 metadata admission tests ported from the DeepSeek-V4.1 family.

use tf_config::{Config, Format};
use tf_engine_host::checkpoint_metadata::{require, CheckpointMetadataError};
use tf_engine_host::mesh_shard::{
    canon_cover, cover_weighted, range, range_weighted, ranges, tensor_group, Axis, Decl, Empty,
    Error as ShardError, Group, Kind, Rule, WeightsError,
};
use tf_engine_host::partition::{self, PartitionError, Share};
use tf_engine_host::release_shard::Cuts;

#[test]
fn canon_cuts_whole_units_the_first_ranks_one_more_and_refuses_only_the_empty_rank() {
    let d = Decl::new(Kind::Column, 64);
    assert_eq!(range(&d, 320, tensor_group(0, 2)).unwrap(), tf_engine_host::mesh_shard::Range { lo: 0, hi: 192 });
    assert_eq!(range(&d, 320, tensor_group(1, 2)).unwrap(), tf_engine_host::mesh_shard::Range { lo: 192, hi: 320 });
    assert_eq!(range(&d, 256, tensor_group(0, 5)).unwrap(), tf_engine_host::mesh_shard::Range { lo: 0, hi: 64 });
    assert_eq!(range(&d, 256, tensor_group(4, 5)), Err(ShardError::EmptyShare));
    let mut any = d.clone();
    any.empty = Empty::Any;
    assert_eq!(range(&any, 256, tensor_group(0, 5)), Err(ShardError::EmptyShare));
}

#[test]
fn even_refuses_uneven_splits_and_replication_keeps_a_unit_on_world_over_units_ranks() {
    let mut even = Decl::new(Kind::Column, 1);
    even.rule = Rule::Even;
    assert_eq!(range(&even, 3, tensor_group(0, 4)), Err(ShardError::Uneven));
    assert_eq!(range(&even, 8, tensor_group(1, 4)).unwrap(), tf_engine_host::mesh_shard::Range { lo: 2, hi: 4 });
    let mut kv = Decl::new(Kind::Column, 128);
    kv.rule = Rule::Even;
    kv.replicate = true;
    assert_eq!(range(&kv, 6 * 128, tensor_group(0, 4)), Err(ShardError::Uneven));
    assert_eq!(range(&kv, 2 * 128, tensor_group(2, 4)).unwrap(), tf_engine_host::mesh_shard::Range { lo: 128, hi: 256 });
    assert_eq!(range(&kv, 3 * 128, tensor_group(0, 4)), Err(ShardError::ReplicaMismatch));
}

#[test]
fn a_replicated_tensor_is_whole_on_every_rank() {
    let d = Decl::new(Kind::Replicated, 1);
    assert_eq!(range(&d, 8, tensor_group(0, 2)).unwrap(), tf_engine_host::mesh_shard::Range { lo: 0, hi: 8 });
    assert_eq!(range(&d, 8, tensor_group(1, 2)).unwrap(), tf_engine_host::mesh_shard::Range { lo: 0, hi: 8 });
}

#[test]
fn check_order_group_first_then_units() {
    let mut d = Decl::new(Kind::Column, 64);
    d.rule = Rule::Even;
    assert_eq!(range(&d, 100, tensor_group(0, 0)), Err(ShardError::BadGroup));
    assert_eq!(range(&d, 100, tensor_group(2, 2)), Err(ShardError::BadGroup));
    assert_eq!(range(&d, 64 * 257, tensor_group(0, 257)), Err(ShardError::BadGroup));
    assert_eq!(range(&d, 100, tensor_group(0, 3)), Err(ShardError::NotOnUnits));
}

#[test]
fn segments_cut_each_part_and_keep_their_offsets() {
    let mut d = Decl::new(Kind::Column, 1);
    d.rule = Rule::Even;
    d.segments = vec![8, 4, 4];
    let got = ranges(&d, 16, tensor_group(1, 2)).unwrap();
    assert_eq!(
        got,
        vec![
            tf_engine_host::mesh_shard::Range { lo: 4, hi: 8 },
            tf_engine_host::mesh_shard::Range { lo: 10, hi: 12 },
            tf_engine_host::mesh_shard::Range { lo: 14, hi: 16 },
        ]
    );
    assert_eq!(ranges(&d, 15, tensor_group(1, 2)), Err(ShardError::NotOnUnits));
    let mut big = Decl::new(Kind::Column, 1 << 31);
    big.segments = vec![1 << 63, 1 << 63];
    assert_eq!(ranges(&big, 0, tensor_group(0, 1)), Err(ShardError::NotOnUnits));
}

#[test]
fn weighted_uneven_cuts_and_canonical_dyadic_cover_preserve_exact_tiling_across_ranks() {
    let d = Decl::new(Kind::Row, 64);
    assert_eq!(
        range_weighted(&d, 2048, tensor_group(0, 2), &[9, 7]).unwrap(),
        tf_engine_host::mesh_shard::Range { lo: 0, hi: 1152 }
    );
    assert_eq!(
        range_weighted(&d, 2048, tensor_group(1, 2), &[9, 7]).unwrap(),
        tf_engine_host::mesh_shard::Range { lo: 1152, hi: 2048 }
    );
    let mut even = Decl::new(Kind::Column, 1);
    even.rule = Rule::Even;
    assert_eq!(
        range_weighted(&even, 64, tensor_group(0, 2), &[9, 7]),
        Err(WeightsError::Shard(ShardError::Uneven))
    );
    assert_eq!(
        range_weighted(&d, 2048, tensor_group(0, 2), &[0, 0]),
        Err(WeightsError::BadWeights)
    );
    assert_eq!(
        range_weighted(&d, 2048, tensor_group(0, 2), &[1]),
        Err(WeightsError::BadWeights)
    );
    let c0 = cover_weighted(&d, 2048, tensor_group(0, 2), &[9, 7]).unwrap();
    let c1 = cover_weighted(&d, 2048, tensor_group(1, 2), &[9, 7]).unwrap();
    assert_eq!(c0.len(), 2);
    assert_eq!(c1.len(), 3);
    let mut all: Vec<_> = c0.into_iter().chain(c1).collect();
    all.sort_by_key(|r| r.begin);
    let mut at = 0u32;
    for r in all {
        assert_eq!(r.begin, at);
        let size = r.end - r.begin;
        assert!(size.is_power_of_two());
        assert_eq!(r.begin % size, 0);
        at = r.end;
    }
    assert_eq!(at, 32);
    assert_eq!(
        canon_cover(tf_engine_host::mesh_shard::CanonRange { begin: 0, end: 32 }).len(),
        1
    );
}

#[test]
fn the_releases_cuts_on_the_mesh_equal_the_familys_own_shares_at_worlds_1_to_4() {
    let mut c = Config::default();
    c.format = Format::ReleaseFp8;
    for world in [1u32, 2, 4] {
        for r in 0..world {
            let rank = r;
            let cut = Cuts::of(&c, rank, world).unwrap();
            assert_eq!(
                cut.width,
                partition::expert_share(&c, rank as usize, world as usize).unwrap()
            );
            assert_eq!(
                cut.vocab,
                partition::share(c.vocab, rank as usize, world as usize).unwrap()
            );
            assert_eq!(
                cut.groups,
                partition::output_groups(c.o_groups, rank as usize, world as usize).unwrap()
            );
            assert_eq!(
                cut.by_groups(c.heads * c.head_dim, c.o_groups),
                partition::output_share(
                    c.heads * c.head_dim,
                    c.o_groups,
                    rank as usize,
                    world as usize
                )
                .unwrap()
            );
            assert_eq!(
                cut.ids,
                Share {
                    lo: 0,
                    len: c.experts
                }
            );
        }
    }
    for r in 0..3usize {
        let cut = Cuts::at(
            &c,
            tensor_group(r as u32, 3),
            tensor_group(0, 1),
            c.experts,
        )
        .unwrap();
        assert_eq!(cut.width.len, 768);
        assert_eq!(
            cut.vocab,
            partition::share(c.vocab, r, 3).unwrap()
        );
    }
    let ep = Cuts::at(
        &c,
        tensor_group(2, 4),
        Group {
            axis: Axis::Expert,
            rank: 2,
            world: 4,
            first: 0,
            stride: 1,
        },
        c.experts,
    )
    .unwrap();
    assert_eq!(ep.ids, Share { lo: 192, len: 96 });
    assert_eq!(
        partition::output_groups(3, 0, 4),
        Err(PartitionError::SplitNotOnGroups)
    );
}

fn quant(json: &str) -> tf_json::Value {
    tf_json::parse(json.as_bytes()).unwrap()
}

#[test]
fn dsq_metadata_identity_is_independent_of_producer_version_and_pack_annotations() {
    for version in [
        "dsq-1",
        "dsq-1 (other-exporter 9.0)",
        "1",
        "1.4.2",
        "1.future",
    ] {
        let q = quant(&format!(
            "{{\"quant_method\":\"exl3\",\"version\":\"{version}\",\"codebook\":\"mul1\",\"out_scales\":\"always\"}}"
        ));
        require(&q).unwrap();
    }
    for codebook in ["inst3", "mcg", "mul1"] {
        let q = quant(&format!(
            "{{\"quant_method\":\"exl3\",\"version\":\"dsq-1 (exllamav3 1.5.4 quantize_exl3)\",\"codebook\":\"{codebook}\",\"out_scales\":\"always\"}}"
        ));
        require(&q).unwrap();
    }
    // legacy 1.x optional metadata remains backward compatible
    let legacy = quant(r#"{"quant_method":"exl3","version":"1.4.2"}"#);
    require(&legacy).unwrap();
}

#[test]
fn unknown_or_malformed_metadata_is_refused() {
    for version in [
        "dsq-2",
        "dsq-10",
        "dsq-1broken",
        "dsq-1 ()",
        "dsq-1 (producer",
        "2.0",
        "dsq-1 (a(b))",
    ] {
        let q = quant(&format!(
            "{{\"quant_method\":\"exl3\",\"version\":\"{version}\",\"codebook\":\"mul1\",\"out_scales\":\"always\"}}"
        ));
        assert_eq!(
            require(&q),
            Err(CheckpointMetadataError::UnsupportedCheckpoint),
            "{version}"
        );
    }
    let cases: [(&str, CheckpointMetadataError); 11] = [
        (
            r#"{"quant_method":"fp8","version":"1","codebook":"mul1","out_scales":"always"}"#,
            CheckpointMetadataError::UnsupportedCheckpoint,
        ),
        (
            r#"{"quant_method":false,"version":"1"}"#,
            CheckpointMetadataError::UnsupportedCheckpoint,
        ),
        (
            r#"{"version":"1"}"#,
            CheckpointMetadataError::MissingField,
        ),
        (
            r#"{"quant_method":"exl3","version":1}"#,
            CheckpointMetadataError::UnsupportedCheckpoint,
        ),
        (
            r#"{"quant_method":"exl3","codebook":"mul1","out_scales":"always"}"#,
            CheckpointMetadataError::MissingField,
        ),
        (
            r#"{"quant_method":"exl3","version":"dsq-1"}"#,
            CheckpointMetadataError::MissingField,
        ),
        (
            r#"{"quant_method":"exl3","version":"dsq-1","out_scales":"always"}"#,
            CheckpointMetadataError::MissingField,
        ),
        (
            r#"{"quant_method":"exl3","version":"dsq-1","codebook":"mul1"}"#,
            CheckpointMetadataError::MissingField,
        ),
        (
            r#"{"quant_method":"exl3","version":"dsq-1","codebook":"unknown","out_scales":"always"}"#,
            CheckpointMetadataError::UnsupportedCheckpoint,
        ),
        (
            r#"{"quant_method":"exl3","version":"dsq-1","codebook":"mul1","out_scales":"unknown"}"#,
            CheckpointMetadataError::UnsupportedCheckpoint,
        ),
        (r#"null"#, CheckpointMetadataError::BadConfig),
    ];
    for (json, expected) in cases {
        assert_eq!(require(&quant(json)), Err(expected), "{json}");
    }
}
