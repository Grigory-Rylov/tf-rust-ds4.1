//! CED replay rules, session codec and snapshot tests ported from the DeepSeek-V4.1 family.

use tf_config::Config;
use tf_engine_host::ced::{
    decoder_start, handoff, save_point, snapshot_point, spans, suffix_rows, tail_of, CedError,
    RING_ROWS,
};
use tf_engine_host::forward_types::{Stash, KEEP, RING};
use tf_engine_host::session_codec::{
    validate, Blob, Context, PieceSpec, SessionCodecError, CED_AT, DS_AT, MAX_NGRAM, SLOT_BYTES,
};
use tf_engine_host::session_snapshot::{PieceSpec as SnapPiece, Snap};

#[test]
fn replay_rules_as_replay_py_sessions_py_batch_py() {
    let cfg = Config::default();
    assert_eq!(decoder_start(&cfg).unwrap(), 20);
    assert_eq!(tail_of(0), tf_engine_host::ced::Tail { r0: 0, m: 0 });
    assert_eq!(tail_of(44), tf_engine_host::ced::Tail { r0: 0, m: 44 });
    assert_eq!(tail_of(127), tf_engine_host::ced::Tail { r0: 0, m: 127 });
    assert_eq!(tail_of(128), tf_engine_host::ced::Tail { r0: 1, m: 127 });
    assert_eq!(
        tail_of(32767),
        tf_engine_host::ced::Tail {
            r0: 32768 - 128,
            m: 127
        }
    );
    assert_eq!(snapshot_point(33), 32);
    assert_eq!(snapshot_point(48), 32);
    assert_eq!(snapshot_point(49), 48);
    assert_eq!(save_point(60, 0), None);
    assert_eq!(save_point(65, 0), Some(64));
    assert_eq!(save_point(65, 64), None);
    assert_eq!(save_point(4100, 1024), Some(4096));
    let mut bad = cfg.clone();
    bad.engram_layers = vec![1, 24];
    assert_eq!(decoder_start(&bad), Err(CedError::EngramInDecoder));
    assert_eq!(suffix_rows(&cfg, 127).unwrap(), 127 + 20 * 127);
}

#[test]
fn the_dspark_handoff_the_decoder_passs_rows_whole_a_longer_runs_last_window() {
    let t = tail_of(1535);
    assert_eq!(
        handoff(t.r0, t.m, 128),
        Some(tf_engine_host::ced::Handoff {
            start: 1408,
            row0: 0,
            n: 127
        })
    );
    let t = tail_of(44);
    assert_eq!(
        handoff(t.r0, t.m, 128),
        Some(tf_engine_host::ced::Handoff {
            start: 0,
            row0: 0,
            n: 44
        })
    );
    assert_eq!(
        handoff(4096, 2048, 128),
        Some(tf_engine_host::ced::Handoff {
            start: 4096 + 1920,
            row0: 1920,
            n: 128
        })
    );
    assert_eq!(handoff(0, 0, 128), None);
}

#[test]
fn the_stash_the_last_rows_of_every_segment_a_gap_restarts_it_two_ring_runs_at_most() {
    let mut s = Stash::new();
    let ids: Vec<u32> = (0..300).map(|i| 1000 + i as u32).collect();
    s.extend(0, &ids[0..100]);
    assert!(s.covers(0, 100));
    s.extend(100, &ids[100..300]);
    assert_eq!(s.lo(), 300 - KEEP as u64);
    assert!(s.covers(173, 300));
    assert!(!s.covers(172, 300));
    assert!(!s.covers(173, 299));
    let mut got = [0u32; KEEP as usize];
    s.tail(173, 300, &mut got);
    assert_eq!(&got[..], &ids[173..300]);
    s.extend(500, &ids[0..10]);
    assert_eq!(s.lo(), 500);
    assert!(!s.covers(495, 510));

    let sp = spans(300, 427);
    assert_eq!(
        sp,
        vec![
            tf_engine_host::ced::Span { row: 44, n: 84, at: 0 },
            tf_engine_host::ced::Span { row: 0, n: 43, at: 84 },
        ]
    );
    assert_eq!(
        spans(256, 383),
        vec![tf_engine_host::ced::Span { row: 0, n: 127, at: 0 }]
    );
    assert!(spans(7, 7).is_empty());
}

#[test]
fn ced_compact_tail_and_ring_copies_match_a_linear_sliding_window_oracle_across_chunk_boundaries() {
    let cfg = Config::default();
    let ids: Vec<u32> = (0..521).map(|i| 10000 + 17 * i as u32).collect();
    let origins = [0u64, 65520, (1 << 20) - ids.len() as u64];
    let chunks = [1usize, 15, 16, 17, 127, 128, 129, 257, 521];
    for &origin in &origins {
        for &chunk in &chunks {
            let mut stash = Stash::new();
            let mut device = [0u32; RING as usize];
            let mut used = 0usize;
            while used < ids.len() {
                let next = (used + chunk).min(ids.len());
                stash.extend(origin + used as u64, &ids[used..next]);
                for i in used..next {
                    device[((origin + i as u64) % RING as u64) as usize] = ids[i];
                }
                used = next;
                let end = origin + used as u64;
                let expected: Vec<u32> = ids[..used]
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| end - (origin + *i as u64) < cfg.window as u64)
                    .map(|(_, &id)| id)
                    .collect();
                let count = expected.len();
                let from = end - count as u64;
                assert!(stash.covers(from, end));
                let mut got = [0u32; KEEP as usize];
                stash.tail(from, end, &mut got);
                assert_eq!(&got[..count], &expected[..]);
                let mut copied = [0u32; KEEP as usize];
                let mut total = 0usize;
                for piece in spans(from, end) {
                    copied[piece.at as usize..piece.at as usize + piece.n as usize]
                        .copy_from_slice(
                            &device[piece.row as usize..piece.row as usize + piece.n as usize],
                        );
                    total += piece.n as usize;
                }
                assert_eq!(count, total);
                assert_eq!(&copied[..count], &expected[..]);
                if origin == 0 {
                    let tail = tail_of(end);
                    assert_eq!(from, tail.r0);
                    assert_eq!(count, tail.m as usize);
                }
                if from > 0 {
                    assert!(!stash.covers(from - 1, end));
                }
                assert!(!stash.covers(from, end + 1));
            }
        }
    }
}

#[test]
fn ced_restore_or_rewind_cannot_reuse_stale_rows_before_the_replacement_segment() {
    let old: Vec<u32> = (1..=300).collect();
    let replacement = [901u32, 902, 903, 904];
    for restart in [16u64, 127, 128, 255, 512] {
        let mut stash = Stash::new();
        stash.extend(0, &old);
        stash.extend(restart, &replacement);
        assert!(!stash.covers(restart - 1, restart + replacement.len() as u64));
        assert!(stash.covers(restart, restart + replacement.len() as u64));
        let mut got = [0u32; 4];
        stash.tail(restart, restart + replacement.len() as u64, &mut got);
        assert_eq!(&got, &replacement);
    }
}

const VOCAB: u32 = 1000;
const CAPACITY: u64 = 1 << 24;
const WINDOW: u64 = 128;
const ROLE: &str = "swa_values";

fn image(pos: u64, tail_len: u64, from: u64, hi: u64, ds: u64) -> (Vec<u8>, Vec<u8>) {
    let mut slot = vec![0u8; SLOT_BYTES];
    let piece = vec![0u8; 4];
    let w64 = |slot: &mut Vec<u8>, off: usize, v: u64| {
        slot[off..off + 8].copy_from_slice(&v.to_le_bytes());
    };
    let w32 = |slot: &mut Vec<u8>, off: usize, v: u32| {
        slot[off..off + 4].copy_from_slice(&v.to_le_bytes());
    };
    w64(&mut slot, 0, pos);
    w64(&mut slot, 8, tail_len);
    for i in 0..MAX_NGRAM {
        w32(&mut slot, 16 + 4 * i, 7);
    }
    w64(&mut slot, CED_AT, from);
    w64(&mut slot, CED_AT + 8, hi);
    w64(&mut slot, DS_AT, ds);
    (slot, piece)
}

fn write_id(slot: &mut [u8], off: usize, v: u32) {
    slot[off..off + 4].copy_from_slice(&v.to_le_bytes());
}

fn id_off(i: usize) -> usize {
    CED_AT + 16 + 4 * i
}

fn ctx<'a>(pieces: &'a [PieceSpec<'a>], replay: bool) -> Context<'a> {
    Context {
        pieces,
        capacity: CAPACITY,
        vocab: VOCAB,
        replay,
        window: WINDOW,
    }
}

#[test]
fn session_codec_a_replay_stash_spanning_far_more_than_the_ring_is_a_valid_image() {
    let (slot, piece) = image(59776, 3, 0, 59776, 128);
    let pieces = [PieceSpec { role: ROLE, len: 4 }];
    let blobs = [
        Blob { name: "slot", bytes: &slot },
        Blob { name: ROLE, bytes: &piece },
    ];
    let m = validate(&ctx(&pieces, true), &blobs).unwrap();
    assert_eq!(m.pos, 59776);
    assert_eq!(m.stash.from, 0);
    assert_eq!(m.stash.hi, 59776);
    assert_eq!(m.ds, 128);
}

#[test]
fn session_codec_a_parked_drafter_offset_without_drafter_rings_is_a_valid_image() {
    let (slot, piece) = image(9000, 3, 0, 9000, WINDOW);
    let pieces = [PieceSpec { role: ROLE, len: 4 }];
    let blobs = [
        Blob { name: "slot", bytes: &slot },
        Blob { name: ROLE, bytes: &piece },
    ];
    let m = validate(&ctx(&pieces, true), &blobs).unwrap();
    assert_eq!(m.ds, WINDOW);
}

#[test]
fn session_codec_kept_window_ids_are_validated_and_recycled_rows_are_not() {
    let (mut slot, piece) = image(59776, 3, 0, 59776, 128);
    write_id(&mut slot, id_off(((59776 - 1) % RING_ROWS as u64) as usize), VOCAB);
    let pieces = [PieceSpec { role: ROLE, len: 4 }];
    let blobs = [
        Blob { name: "slot", bytes: &slot },
        Blob { name: ROLE, bytes: &piece },
    ];
    assert_eq!(
        validate(&ctx(&pieces, true), &blobs).unwrap_err(),
        SessionCodecError::BadBlob
    );

    let (mut slot, piece) = image(59776, 3, 0, 59776, 128);
    let below = ((59776 - KEEP as u64 - 1) % RING_ROWS as u64) as usize;
    write_id(&mut slot, id_off(below), 0xFFFF_FFFF);
    let blobs = [
        Blob { name: "slot", bytes: &slot },
        Blob { name: ROLE, bytes: &piece },
    ];
    let m = validate(&ctx(&pieces, true), &blobs).unwrap();
    assert_eq!(m.stash.hi, 59776);
}

#[test]
fn session_codec_refuses_malformed_images() {
    let pieces = [PieceSpec { role: ROLE, len: 4 }];

    // a blob count that is not pieces + 1 fails
    let (slot, piece) = image(9000, 3, 0, 9000, 0);
    let blobs = [
        Blob { name: "slot", bytes: &slot },
        Blob { name: ROLE, bytes: &piece },
    ];
    assert_eq!(
        validate(&ctx(&pieces, true), &blobs[..1]).unwrap_err(),
        SessionCodecError::BadBlob
    );

    // a role the pieces do not declare fails
    let blobs = [
        Blob { name: "slot", bytes: &slot },
        Blob { name: "not_a_role", bytes: &piece },
    ];
    assert_eq!(
        validate(&ctx(&pieces, true), &blobs).unwrap_err(),
        SessionCodecError::BadBlob
    );

    // a piece of the wrong length fails
    let short_piece = vec![0u8; 3];
    let blobs = [
        Blob { name: "slot", bytes: &slot },
        Blob { name: ROLE, bytes: &short_piece },
    ];
    assert_eq!(
        validate(&ctx(&pieces, true), &blobs).unwrap_err(),
        SessionCodecError::BadBlob
    );

    // a slot of the wrong size fails
    let blobs = [
        Blob { name: "slot", bytes: &slot[..SLOT_BYTES - 1] },
        Blob { name: ROLE, bytes: &piece },
    ];
    assert_eq!(
        validate(&ctx(&pieces, true), &blobs).unwrap_err(),
        SessionCodecError::BadBlob
    );

    // a position past the pool's capacity fails
    let (slot, piece) = image(CAPACITY + 1, 3, 0, CAPACITY + 1, 0);
    let blobs = [
        Blob { name: "slot", bytes: &slot },
        Blob { name: ROLE, bytes: &piece },
    ];
    assert_eq!(
        validate(&ctx(&pieces, true), &blobs).unwrap_err(),
        SessionCodecError::BadBlob
    );

    // from ahead of hi, and hi ahead of pos, both fail
    for (from, hi) in [(9001, 9000), (0, 9001)] {
        let (slot, piece) = image(9000, 3, from, hi, 0);
        let blobs = [
            Blob { name: "slot", bytes: &slot },
            Blob { name: ROLE, bytes: &piece },
        ];
        assert_eq!(
            validate(&ctx(&pieces, true), &blobs).unwrap_err(),
            SessionCodecError::BadBlob
        );
    }

    // a tail id past the vocabulary fails
    let (mut slot, piece) = image(9000, 3, 0, 9000, 0);
    write_id(&mut slot, 16, VOCAB);
    let blobs = [
        Blob { name: "slot", bytes: &slot },
        Blob { name: ROLE, bytes: &piece },
    ];
    assert_eq!(
        validate(&ctx(&pieces, true), &blobs).unwrap_err(),
        SessionCodecError::BadBlob
    );

    // a drafter offset past the window fails
    let (slot, piece) = image(9000, 3, 0, 9000, WINDOW + 1);
    let blobs = [
        Blob { name: "slot", bytes: &slot },
        Blob { name: ROLE, bytes: &piece },
    ];
    assert_eq!(
        validate(&ctx(&pieces, true), &blobs).unwrap_err(),
        SessionCodecError::BadBlob
    );

    // a stash outside replay still fails
    let (slot, piece) = image(9000, 3, 0, 9000, 0);
    let blobs = [
        Blob { name: "slot", bytes: &slot },
        Blob { name: ROLE, bytes: &piece },
    ];
    assert_eq!(
        validate(&ctx(&pieces, false), &blobs).unwrap_err(),
        SessionCodecError::BadBlob
    );
}

#[test]
fn snapshot_state_blobs_borrow_source_and_slot_storage_and_preserve_the_source() {
    let chunk = 4096usize;
    let pieces = vec![
        SnapPiece { role: "s.L2.carry".into(), len: chunk + 1 },
        SnapPiece { role: "s.L3.ring".into(), len: 7 },
    ];
    let bytes: Vec<u8> = (0..chunk + 8).map(|i| (i * 73 + 19) as u8).collect();
    let before = bytes.clone();
    let mut tail = [0u32; MAX_NGRAM];
    tail[0] = 11;
    tail[1] = 12;
    let mut stash = Stash::new();
    stash.from = 3;
    stash.hi = 9;
    stash.ids[0] = 21;
    stash.ids[RING as usize - 1] = 22;
    let mut snap = Snap::new(
        pieces,
        bytes,
        9,
        tail,
        2,
        stash,
        4,
        chunk as u64 + 8,
    );
    assert_eq!(snap.nbytes(), std::mem::size_of::<Snap>() as u64 + (chunk as u64 + 8));
    let views = snap.blobs();
    assert_eq!(views.len(), 3);
    assert_eq!(views[0].name, "s.L2.carry");
    assert_eq!(views[0].bytes.len(), chunk + 1);
    assert!(!views[0].owned);
    assert_eq!(views[0].bytes, &before[..chunk + 1]);
    assert_eq!(views[1].name, "s.L3.ring");
    assert_eq!(views[1].bytes.len(), 7);
    assert_eq!(views[1].bytes, &before[chunk + 1..]);
    assert_eq!(views[2].name, "slot");
    assert_eq!(views[2].bytes.len(), SLOT_BYTES);
    let slot = views[2].bytes;
    assert_eq!(u64::from_le_bytes(slot[0..8].try_into().unwrap()), 9);
    assert_eq!(u64::from_le_bytes(slot[8..16].try_into().unwrap()), 2);
    for i in 0..MAX_NGRAM {
        let want = if i < 2 { tail[i] } else { 0 };
        assert_eq!(
            u32::from_le_bytes(slot[16 + 4 * i..20 + 4 * i].try_into().unwrap()),
            want
        );
    }
    let c = &slot[CED_AT..];
    assert_eq!(u64::from_le_bytes(c[0..8].try_into().unwrap()), 3);
    assert_eq!(u64::from_le_bytes(c[8..16].try_into().unwrap()), 9);
    assert_eq!(u32::from_le_bytes(c[16..20].try_into().unwrap()), 21);
    assert_eq!(
        u32::from_le_bytes(c[16 + 4 * 127..20 + 4 * 127].try_into().unwrap()),
        22
    );
    assert_eq!(u64::from_le_bytes(slot[DS_AT..DS_AT + 8].try_into().unwrap()), 4);
    drop(views);
    assert_eq!(snap.bytes, before);
    let _ = &mut snap.bytes;
}
