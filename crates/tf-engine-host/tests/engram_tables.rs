//! Engram table span tests, ported from `engram_tables.zig`.

use tf_config::Config;
use tf_engine_host::engram_tables::{rank_rows, Plan, Span};
use tf_engine_host::pack::{Pack, PackError};
use tf_engram::EngramError;

#[test]
fn a_ranks_engram_rows_are_its_whole_hash_columns_the_ranks_tile_the_releases_tables() {
    let c = Config::default();
    for (&layer, &rows) in c.engram_layers.iter().zip(c.engram_rows.iter()) {
        for world in [1u32, 2, 3, 4, 8] {
            let mut cursor: u64 = 0;
            for r in 0..world {
                let s = rank_rows(&c, layer, r, world).unwrap();
                assert_eq!(s.total, rows);
                assert_eq!(s.lo, cursor);
                assert!(s.hi >= s.lo);
                cursor = s.hi;
            }
            assert_eq!(cursor, rows);
        }
    }
    let w4 = rank_rows(&c, 14, 3, 4).unwrap();
    assert!(w4.lo > 0 && w4.hi == w4.total && w4.world == 4 && w4.rank == 3);
    assert_eq!(Span::whole(c.engram_rows[0]), rank_rows(&c, 1, 0, 1).unwrap());
    assert_eq!(rank_rows(&c, 2, 0, 4), Err(EngramError::NotEngram));
    assert_eq!(rank_rows(&c, 1, 4, 4), Err(EngramError::BadEngramHost));
}

#[test]
fn separate_rowwise_scales_use_eight_entries_per_row_not_a_matrix_scale_grid() {
    let mut p = Pack::new();
    p.add_header(
        "table",
        br#"{"layers.1.engram.embed.weight":{"dtype":"F8_E4M3","shape":[4,256],"data_offsets":[0,1024]},"layers.1.engram.embed.scale":{"dtype":"F8_E8M0","shape":[4,8],"data_offsets":[1024,1056]}}"#,
        1056,
    )
    .unwrap();
    let plan = Plan::from_pack(&p, 1, 4).unwrap();
    assert_eq!(plan.rows, 4);
    assert_eq!(plan.weight.nbytes, 1024);
    assert_eq!(plan.scale.nbytes, 32);
    assert_eq!(
        Plan::from_pack(&p, 1, 5).unwrap_err(),
        PackError::InvalidEngramTable
    );
}
