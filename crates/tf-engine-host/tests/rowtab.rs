//! Row-table host tests, ported from `rowtab.zig`.

use tf_engine_host::rowtab::{
    bounds, bucket_rows, check, col_offset, last_pos, pack, plan, rslot32_offset, table_bytes, Col,
    RowTabError, Seg, NCOL,
};

#[test]
fn rowtab_buckets_and_the_largest_bucket_a_cap_allows() {
    assert_eq!(bucket_rows(1, 64), Some(1));
    assert_eq!(bucket_rows(8, 64), Some(8));
    assert_eq!(bucket_rows(9, 64), Some(9));
    assert_eq!(bucket_rows(10, 64), Some(10));
    assert_eq!(bucket_rows(11, 64), Some(12));
    assert_eq!(bucket_rows(13, 64), Some(16));
    assert_eq!(bucket_rows(49, 64), Some(64));
    assert_eq!(bucket_rows(65, 64), None);
    assert_eq!(bucket_rows(17, 16), None);
}

#[test]
fn rowtab_plan_of_a_mix_pads_by_mirroring_the_last_real_row_and_writes_nothing() {
    let mix = [
        Seg {
            slot: 2,
            start: 10,
            rows: 3,
        },
        Seg {
            slot: 0,
            start: 40,
            rows: 2,
        },
    ];
    let ids = [7u32, 8, 9, 100, 101];
    let rmax = 16u32;
    let mut t = vec![0i64; NCOL * rmax as usize];
    let mut r32 = vec![0i32; rmax as usize];
    plan(&mix, &ids, 8, rmax, 4, &mut t, &mut r32).unwrap();
    let col = |c: Col| -> &[i64] {
        let at = (c as usize) * rmax as usize;
        &t[at..at + 8]
    };
    assert_eq!(col(Col::Ids), &[7, 8, 9, 100, 101, 101, 101, 101]);
    assert_eq!(col(Col::Pos), &[10, 11, 12, 40, 41, 41, 41, 41]);
    assert_eq!(col(Col::Rslot), &[2, 2, 2, 0, 0, 0, 0, 0]);
    assert_eq!(col(Col::Wslot), &[2, 2, 2, 0, 0, -1, -1, -1]);
    // prev: the slot's carry for a window's first row, else carries + the row before (carries = 4)
    assert_eq!(col(Col::Prev), &[2, 4, 5, 0, 7, 7, 7, 7]);
    assert_eq!(col(Col::Src), &[0, 1, 2, 3, 4, 4, 4, 4]);
    assert_eq!(&r32[..8], &[2, 2, 2, 0, 0, 0, 0, 0]);
    let mut b = [[0u32; 2]; 2];
    bounds(&mix, &mut b);
    assert_eq!(b[0], [0, 3]);
    assert_eq!(b[1], [3, 5]);
    assert_eq!(last_pos(&mix), 41);
    assert_eq!(
        plan(&mix, &ids, 4, rmax, 4, &mut t, &mut r32),
        Err(RowTabError::TooManyRows)
    );
    assert_eq!(
        plan(&mix, &ids[..4], 8, rmax, 4, &mut t, &mut r32),
        Err(RowTabError::IdCount)
    );
}

#[test]
fn rowtab_checks_slot_twice_rows_a_window_the_limit_and_the_slots() {
    assert!(check(
        &[
            Seg {
                slot: 0,
                start: 0,
                rows: 1
            },
            Seg {
                slot: 3,
                start: 5,
                rows: 16
            },
        ],
        4,
        4096
    )
    .is_ok());
    assert_eq!(
        check(
            &[
                Seg {
                    slot: 1,
                    start: 0,
                    rows: 1
                },
                Seg {
                    slot: 1,
                    start: 5,
                    rows: 1
                },
            ],
            4,
            4096
        ),
        Err(RowTabError::SlotTwice)
    );
    assert_eq!(
        check(
            &[Seg {
                slot: 0,
                start: 0,
                rows: 17
            }],
            4,
            4096
        ),
        Err(RowTabError::SegmentRows)
    );
    assert_eq!(
        check(
            &[Seg {
                slot: 0,
                start: 4095,
                rows: 2
            }],
            4,
            4096
        ),
        Err(RowTabError::PastLimit)
    );
    assert_eq!(
        check(
            &[Seg {
                slot: 4,
                start: 0,
                rows: 1
            }],
            4,
            4096
        ),
        Err(RowTabError::SlotRange)
    );
    assert_eq!(check(&[], 4, 4096), Err(RowTabError::NoWindow));
}

#[test]
fn rowtab_a_mix_packed_into_forwards_under_the_row_cap_each_segment_whole() {
    let mix = [
        Seg {
            slot: 0,
            start: 0,
            rows: 9,
        },
        Seg {
            slot: 1,
            start: 0,
            rows: 7,
        },
        Seg {
            slot: 2,
            start: 0,
            rows: 4,
        },
        Seg {
            slot: 3,
            start: 0,
            rows: 16,
        },
    ];
    let mut out = [[0usize; 2]; 4];
    assert_eq!(pack(&mix, 16, &mut out).unwrap(), 3);
    assert_eq!(out[0], [0, 2]);
    assert_eq!(out[1], [2, 3]);
    assert_eq!(out[2], [3, 4]);
    assert_eq!(pack(&mix, 64, &mut out).unwrap(), 1);
    assert_eq!(pack(&mix, 8, &mut out), Err(RowTabError::SegmentRows));
}

#[test]
fn rowtab_device_table_layout() {
    assert_eq!(table_bytes(64), 8 * 6 * 64 + 4 * 64);
    assert_eq!(col_offset(Col::Pos, 64), 512);
    assert_eq!(rslot32_offset(64), 3072);
}
