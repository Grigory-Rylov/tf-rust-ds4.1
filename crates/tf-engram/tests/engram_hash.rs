//! Engram host/hash parity against TensorFold's committed reference fixture
//! `fixtures/engram-hash-ref.bin` (reference NgramHasher on the release config/tokenizer),
//! plus the shared history/lookback contract tests.

use tf_engram::hash::{hash_chunk, hash_values, History, TokenMap, COMPRESSED_VOCAB, DEAD, HEADS, RAW_VOCAB};
use tf_engram::host::Host;
use tf_engram::EngramError;

const FX: &[u8] = include_bytes!("fixtures/engram-hash-ref.bin");

fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes(b[at..at + 4].try_into().unwrap())
}

fn i64_at(b: &[u8], at: usize) -> i64 {
    i64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

#[test]
fn ngram_hashes_match_the_reference_ngramhasher() {
    let l = u32_at(FX, 8) as usize;
    let m = u32_at(FX, 12) as usize;
    let v = u32_at(FX, 16) as usize;
    let header_end = 24 + 4 * l + 8 * l * m;
    let mut at = header_end;

    // A full-size map holding only the entries the fixture's ids use.
    let mut map = vec![0u32; v];
    let used = u32_at(FX, at) as usize;
    at += 4;
    for _ in 0..used {
        map[u32_at(FX, at) as usize] = u32_at(FX, at + 4);
        at += 8;
    }
    let mut bytes = Vec::with_capacity(header_end + 4 * v);
    bytes.extend_from_slice(&FX[..header_end]);
    for x in &map {
        bytes.extend_from_slice(&x.to_le_bytes());
    }

    let h = Host::load_legacy_fixture(&bytes, HEADS as u32, 2, 16_000_000).unwrap();
    // The reference layout: the first and last primes, the last head's offset.
    assert_eq!(h.primes[0][0], 16_000_057);
    assert_eq!(h.primes[1][23], 16_000_889);
    assert_eq!(h.offsets[0][23], 368_005_705);

    let cases = u32_at(FX, at) as usize;
    at += 4;
    for _ in 0..cases {
        let n = u32_at(FX, at) as usize;
        let nb = u32_at(FX, at + 4) as usize;
        at += 8;
        let mut ids = Vec::with_capacity(n);
        for i in 0..n {
            ids.push(u32_at(FX, at + 4 * i));
        }
        at += 4 * n;
        let mut lb = Vec::with_capacity(nb);
        for i in 0..nb {
            lb.push(u32_at(FX, at + 4 * i));
        }
        at += 4 * nb;
        let cols = h.cols() as usize;
        let mut got = vec![0i64; n * l * cols];
        h.hash(&ids, &lb, &mut got);
        for (i, g) in got.iter().enumerate() {
            assert_eq!(i64_at(FX, at + 8 * i), *g);
        }
        at += 8 * got.len();
    }
    assert_eq!(at, FX.len());
    assert_eq!(h.head_shard(1, 2), (12, 12));
    assert_eq!(h.head_shard(2, 3), (16, 8));

    // One hash pass for every layer gives each layer's shardIndex, on every rank.
    let ids = [5u32, 900, 77, 2, 128000, 31, 31, 4096, 9];
    let look = [12u32, 7];
    for (rank, world) in [(0u32, 1u32), (1, 2), (2, 3)] {
        let (_h0, nh) = h.head_shard(rank, world);
        let mut hashes = vec![0i64; ids.len() * l * h.cols() as usize];
        let mut outs = vec![vec![0i64; ids.len() * nh as usize]; l];
        h.shard_index_all(&ids, &look, rank, world, &mut hashes, &mut outs)
            .unwrap();
        for (li, &layer) in h.layer_ids.iter().enumerate() {
            let want = h.shard_index(&ids, &look, layer, rank, world).unwrap();
            assert_eq!(want, outs[li]);
        }
    }
}

#[test]
fn canonical_history_and_chain_lookback_use_one_hash_for_both_layers_and_dead_boundaries() {
    let mut bytes = vec![0u8; RAW_VOCAB as usize * 4];
    for id in 0..RAW_VOCAB as usize {
        bytes[id * 4..id * 4 + 4]
            .copy_from_slice(&((id % COMPRESSED_VOCAB as usize) as u32).to_le_bytes());
    }
    let map = TokenMap { bytes: &bytes };
    let host = Host::from_token_map(&map);
    let ids = [20u32, 800, 2, 129279, 99, 100, 200];
    let mut got = vec![0i64; ids.len() * 2 * 24];
    host.hash(&ids, &[], &mut got);
    for (li, meta) in tf_engram::hash::LAYERS.iter().enumerate() {
        let mut history = History::default();
        let mut out = [[0u32; 24]; 7];
        hash_chunk(&mut history, &map, meta, &ids[..3], None, &mut out[..3]).unwrap();
        let saved = history.snapshot();
        hash_chunk(&mut history, &map, meta, &ids[3..], None, &mut out[3..]).unwrap();
        for (i, row) in out.iter().enumerate() {
            for (col, &value) in row.iter().enumerate() {
                assert_eq!(value as i64, got[(i * 2 + li) * 24 + col]);
            }
        }
        history.rollback(saved);
        let masked = history.push(DEAD, meta).unwrap();
        let mut expected = [0u32; 24];
        hash_values(&[2, 2, 2, 2], &meta.multipliers, &meta.primes, &meta.offsets, 8, &mut expected);
        assert_eq!(expected, masked);
        let before = history;
        assert_eq!(
            hash_chunk(&mut history, &map, meta, &[RAW_VOCAB], None, &mut out[..1]),
            Err(EngramError::InvalidEngramToken)
        );
        assert_eq!(before, history);
    }
}

#[test]
fn legacy_metadata_supports_unaligned_little_endian_bytes_and_rejects_every_truncated_prefix() {
    let mut blob = [0u8; 24 + 4 + 16 + 16 + 1];
    let b = &mut blob[1..];
    b[0..8].copy_from_slice(b"DSV41EH1");
    b[8..12].copy_from_slice(&1u32.to_le_bytes());
    b[12..16].copy_from_slice(&2u32.to_le_bytes());
    b[16..20].copy_from_slice(&4u32.to_le_bytes());
    b[24..28].copy_from_slice(&1u32.to_le_bytes());
    b[28..36].copy_from_slice(&3i64.to_le_bytes());
    b[36..44].copy_from_slice(&5i64.to_le_bytes());
    b[52..56].copy_from_slice(&2u32.to_le_bytes());
    for n in 0..b.len() {
        assert_eq!(
            Host::load_legacy_fixture(&b[..n], 1, 2, 31).unwrap_err(),
            EngramError::BadEngramHost
        );
    }
    let host = Host::load_legacy_fixture(b, 1, 2, 31).unwrap();
    assert_eq!(host.pad_id, 2);
    assert_eq!(TokenMap::parse(b).unwrap_err(), EngramError::InvalidEngramMetadata);
}

#[test]
fn lookback_at_and_tail_after_agree_for_a_window_draft() {
    let mut state: u64 = 56;
    let mut next = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    for _ in 0..500 {
        let keep_n = 3usize;
        let mut tail = [0u32; 8];
        let len = (next() as usize) % (keep_n + 1);
        for t in tail[..len].iter_mut() {
            *t = next() as u32;
        }
        let mut pend = [0u32; 6];
        let pn = 1 + (next() as usize) % pend.len();
        for t in pend[..pn].iter_mut() {
            *t = next() as u32;
        }
        let pos = 100 + (next() % 51);
        let kept = (next() as usize) % pn;
        let start = pos + kept as u64 + 1;
        let mut buf = [0u32; 2 * 8 + 64];
        let before = tf_engram::host::lookback_at(
            &tail[..len],
            pos,
            Some(&pend[..pn]),
            start,
            keep_n,
            &mut buf,
        )
        .unwrap()
        .to_vec();
        let mut after = tail;
        let alen =
            tf_engram::host::tail_after(&mut after, len, keep_n, &pend[..kept + 1]);
        assert_eq!(after[..alen], before[..]);
        let mut buf2 = [0u32; 2 * 8 + 64];
        let before2 = tf_engram::host::lookback_at(
            &after[..alen],
            start,
            None,
            start,
            keep_n,
            &mut buf2,
        )
        .unwrap();
        assert_eq!(before2, &after[..alen]);
    }
}
