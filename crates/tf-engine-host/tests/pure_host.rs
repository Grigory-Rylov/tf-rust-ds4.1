//! Pure host helper tests ported from the DeepSeek-V4.1 family.

use std::cell::Cell;
use std::ptr::copy_nonoverlapping;

use tf_config::{Config, Format};
use tf_engine_host::attn_shape;
use tf_engine_host::greedy;
use tf_engine_host::kv_state::{Encoding, KvError, Region, RegionKind, State};
use tf_engine_host::release_split;
use tf_engine_host::round_progress::{self, Phase, Progress};
use tf_engine_host::stage_range::{self, Rank, RANGES};
use tf_engine_host::target_masks;

#[test]
fn release_split_the_served_world_4_table_whole_groups_a_slice_independent_of_rows() {
    for p in release_split::SERVED.iter() {
        let s = release_split::split(p.k, p.n);
        assert_eq!(p.s, s, "{}: K {} N {} splits {}", p.name, p.k, p.n, s);
        assert!(s == 1 || s == 2 || s == 4 || s == 8);
        assert_eq!((p.k / 32) % s as usize, 0);
    }
    assert_eq!(release_split::split(32, 32), 1);
    assert_eq!(release_split::split(576, 32), 1);
    assert_eq!(release_split::split(8192, 32), 8);
}

#[test]
fn greedy_argmax_the_scalar_loops_column_on_ties_signed_zeros_infinities_and_nan() {
    fn scalar(vals: &[f32]) -> usize {
        let mut best = 0usize;
        for (i, &x) in vals.iter().enumerate() {
            if x > vals[best] {
                best = i;
            }
        }
        best
    }
    let nan = f32::NAN;
    let inf = f32::INFINITY;
    let cases: &[&[f32]] = &[
        &[1.0, 3.0, 3.0, 2.0],
        &[-0.0, 0.0, -0.0],
        &[0.0, -0.0],
        &[-inf, -inf, -inf],
        &[nan, 5.0, 7.0],
        &[2.0, nan, 7.0, nan],
        &[-inf, nan, nan],
        &[inf, inf],
    ];
    for c in cases {
        assert_eq!(greedy::argmax(c), scalar(c));
    }
    let mut state: u64 = 4101;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((state >> 33) % 801) as i32 - 400
    };
    let len = 64_647;
    let mut row = vec![0f32; len];
    for t in 0..200usize {
        for x in row.iter_mut() {
            *x = next() as f32;
        }
        for _ in 0..(t % 7) {
            let idx = (next().rem_euclid(len as i32)) as usize;
            row[idx] = nan;
        }
        if t % 5 == 0 {
            let a = (next().rem_euclid(len as i32)) as usize;
            let b = (next().rem_euclid(len as i32)) as usize;
            row[a] = 401.0;
            row[b] = 401.0;
        }
        if t % 11 == 0 {
            let v = if t % 2 == 0 { 0.0 } else { -0.0 };
            row.fill(v);
        }
        if t % 13 == 0 {
            row[0] = nan;
        }
        assert_eq!(greedy::argmax(&row), scalar(&row));
        let short = 1 + t;
        assert_eq!(greedy::argmax(&row[..short]), scalar(&row[..short]));
    }
}

#[test]
fn round_progress_idle_waits_and_completed_work_never_trigger_nested_native_waits_retain_ownership() {
    let p = Progress::new();
    assert!(p.stalled_at(10, 1_000_000).is_none());
    let mut outer = p.begin_at(Phase::Round, 100);
    let mut inner = p.begin_at(Phase::Follower, 101);
    assert!(p.stalled_at(10, 109).is_none());
    assert_eq!(p.stalled_at(10, 110), Some(Phase::Follower));
    inner.end();
    assert_eq!(p.stalled_at(10, 110), Some(Phase::Round));
    outer.end();
    outer.end();
    assert!(p.stalled_at(10, 1_000_000).is_none());
    assert_eq!(p.active(), 0);
}

#[test]
fn round_progress_advancing_prefill_can_exceed_the_timeout_many_times_without_a_false_exit() {
    let p = Progress::new();
    let mut scope = p.begin_at(Phase::Round, 0);
    for i in 1..1000u64 {
        let at = i * 9;
        assert!(p.stalled_at(10, at).is_none());
        p.touch_at(at);
    }
    assert_eq!(p.stalled_at(10, 999 * 9 + 10), Some(Phase::Round));
    assert!(p.stalled_at(0, 1_000_000).is_none());
    scope.end();
}

#[test]
fn round_progress_the_next_operation_owns_a_fresh_deadline_and_stale_touches_cannot_reverse_progress() {
    let p = Progress::new();
    let mut first = p.begin_at(Phase::Round, 10);
    p.touch_at(25);
    p.touch_at(20);
    assert!(p.stalled_at(10, 34).is_none());
    first.end();
    let mut next = p.begin_at(Phase::Follower, 1000);
    assert!(p.stalled_at(10, 1009).is_none());
    assert_eq!(p.stalled_at(10, 1010), Some(Phase::Follower));
    next.end();
}

#[test]
fn round_progress_stall_timeout_is_opt_in_checked_and_independent_of_health_configuration() {
    assert_eq!(round_progress::timeout_ns(None).unwrap(), 0);
    assert_eq!(round_progress::timeout_ns(Some("0")).unwrap(), 0);
    assert_eq!(
        round_progress::timeout_ns(Some("300")).unwrap(),
        300 * 1_000_000_000
    );
    for text in ["", "-1", "no", "18446744074", "18446744073709551616"] {
        assert!(round_progress::timeout_ns(Some(text)).is_err());
    }
}

#[derive(Clone, Copy)]
struct Fixture {
    live: [u8; 32],
    backup: [u8; 32],
    state: State,
}

impl Fixture {
    fn new() -> Self {
        Self {
            live: [0u8; 32],
            backup: [0u8; 32],
            state: State::default(),
        }
    }

    fn regions(&mut self) -> [Region; 2] {
        let live = self.live.as_mut_ptr() as u64;
        let backup = self.backup.as_mut_ptr() as u64;
        [
            Region {
                live,
                backup,
                row_bytes: 2,
                rows: 8,
                kind: RegionKind::Ring,
                encoding: Encoding::Bf16,
            },
            Region {
                live: live + 16,
                backup: backup + 16,
                row_bytes: 4,
                rows: 1,
                kind: RegionKind::Carry,
                encoding: Encoding::Bf16,
            },
        ]
    }

    fn raw_copy(&mut self) -> impl FnMut(u64, u64, usize) -> Result<(), KvError> {
        move |dst, src, bytes| {
            unsafe {
                copy_nonoverlapping(src as *const u8, dst as *mut u8, bytes);
            }
            Ok(())
        }
    }

    // A deterministic recurrent KV writer. Position and the previous carry affect every written byte.
    fn step(&mut self, pos: u64, token: u8) {
        let at = (pos % 8 * 2) as usize;
        let carry = self.live[16];
        self.live[at] = token.wrapping_add(carry);
        self.live[at + 1] = pos as u8;
        self.live[16] = carry.wrapping_mul(3).wrapping_add(token);
    }

    fn append(&mut self, token: u8) {
        let pos = self.state.position;
        self.step(pos, token);
        self.state.position += 1;
    }

    fn window(&mut self, ids: &[u8]) -> [u8; 4] {
        let regions = self.regions();
        let mut copy = self.raw_copy();
        self.state.begin(&regions, &mut copy, ids.len() as u32).unwrap();
        let mut carries = [0u8; 4];
        for (i, &id) in ids.iter().enumerate() {
            self.step(self.state.position + i as u64, id);
            carries[i] = self.live[16];
        }
        carries
    }
}

#[test]
fn snapshot_state_partial_acceptance_restores_rejected_ring_rows_including_wrap_at_every_accepted_depth() {
    for accepted in 0..5usize {
        let mut f = Fixture::new();
        for i in 0..15 {
            f.append((i + 1) as u8);
        }
        let mut fresh = f;
        let ids = [41u8, 42, 43, 44];
        let carries = f.window(&ids);
        if accepted > 0 {
            f.live[16] = carries[accepted - 1];
        }
        let regions = f.regions();
        let mut copy = f.raw_copy();
        f.state.keep(&regions, &mut copy, accepted as u32).unwrap();
        for &id in &ids[..accepted] {
            fresh.append(id);
        }
        assert_eq!(fresh.state.position, f.state.position);
        assert_eq!(&fresh.live, &f.live);
        f.append(77);
        fresh.append(77);
        assert_eq!(&fresh.live, &f.live);
    }
}

#[test]
fn snapshot_state_resume_at_odd_compression_and_window_seams_equals_fresh_kv_and_dropping_verification_restores_carry() {
    for seam in [1usize, 7, 8, 9, 15, 16, 17] {
        let mut f = Fixture::new();
        for i in 0..seam {
            f.append((i + 1) as u8);
        }
        let snapshot = f;
        let _ = f.window(&[90, 91, 92]);
        let regions = f.regions();
        let mut copy = f.raw_copy();
        f.state.rollback(&regions, &mut copy).unwrap();
        assert_eq!(&snapshot.live, &f.live);
        let mut restored = Fixture::new();
        restored.live = snapshot.live;
        restored.state.position = snapshot.state.position;
        for i in seam..40 {
            restored.append((i + 1) as u8);
        }
        let mut fresh = Fixture::new();
        for i in 0..40 {
            fresh.append((i + 1) as u8);
        }
        assert_eq!(&fresh.live, &restored.live);
    }
}

#[test]
fn snapshot_state_a_failed_rollback_retains_the_transaction_and_retries_before_cursor_publication() {
    let mut f = Fixture::new();
    for i in 0..9 {
        f.append((i + 1) as u8);
    }
    let before = f.live;
    let _ = f.window(&[81, 82]);
    let fail = Cell::new(true);
    let fail_ref = &fail;
    let mut copy = move |dst: u64, src: u64, bytes: usize| {
        if fail_ref.get() {
            return Err(KvError::CopyFailed);
        }
        unsafe {
            copy_nonoverlapping(src as *const u8, dst as *mut u8, bytes);
        }
        Ok(())
    };
    let regions = f.regions();
    assert_eq!(
        f.state.rollback(&regions, &mut copy),
        Err(KvError::CopyFailed)
    );
    assert_eq!(f.state.pending, Some(2));
    assert_eq!(f.state.position, 9);
    fail.set(false);
    f.state.rollback(&regions, &mut copy).unwrap();
    assert_eq!(&before, &f.live);
    assert_eq!(
        f.state.keep(&regions, &mut copy, 1),
        Err(KvError::NoCacheTransaction)
    );
}

fn ring_backup_cost(rows: u32) -> usize {
    let mut live = vec![0x6bu8; rows as usize * 2];
    let mut backup = vec![0xa5u8; rows as usize * 2];
    let copied = Cell::new(0usize);
    let mut copy = {
        let count = &copied;
        move |dst: u64, src: u64, bytes: usize| {
            count.set(count.get() + bytes);
            unsafe {
                copy_nonoverlapping(src as *const u8, dst as *mut u8, bytes);
            }
            Ok(())
        }
    };
    let regions = [Region {
        live: live.as_mut_ptr() as u64,
        backup: backup.as_mut_ptr() as u64,
        row_bytes: 2,
        rows,
        kind: RegionKind::Ring,
        encoding: Encoding::Bf16,
    }];
    let mut state = State {
        position: rows as u64 - 1,
        pending: None,
    };
    let before = live.clone();
    state.begin(&regions, &mut copy, 2).unwrap();
    let cost = copied.get();
    for i in 0..2usize {
        let off = ((rows as usize - 1 + i) % rows as usize) * 2;
        live[off] = (0xf0 + i) as u8;
        live[off + 1] = (0x0f + i) as u8;
    }
    state.rollback(&regions, &mut copy).unwrap();
    assert_eq!(&before, &live);
    cost
}

#[test]
fn snapshot_state_pending_ring_rows_bound_backup_cost_poisoned_spare_rows_stay_unread() {
    let small = ring_backup_cost(8);
    let large = ring_backup_cost(512);
    assert_eq!(small, 4);
    assert_eq!(small, large);
}

#[test]
fn exl3_stage_range_validates_32_8_exl3_checkpoint_geometry_and_refuses_mismatches() {
    let valid = Config::default();
    stage_range::validate(&valid).unwrap();
    assert_eq!(stage_range::FRONT_END, 32);
    assert_eq!(RANGES[Rank::SparkA.index()].first, 0);
    assert_eq!(RANGES[Rank::SparkA.index()].end, 14);
    assert_eq!(RANGES[Rank::SparkB.index()].first, 14);
    assert_eq!(RANGES[Rank::SparkB.index()].end, 32);
    assert_eq!(RANGES[Rank::Studio.index()].first, 32);
    assert_eq!(RANGES[Rank::Studio.index()].end, 40);

    let mut fp8 = valid.clone();
    fp8.format = Format::ReleaseFp8;
    assert!(stage_range::validate(&fp8).is_err());

    let mut short = valid.clone();
    short.layers = 32;
    assert!(stage_range::validate(&short).is_err());

    let mut bad_cand = valid.clone();
    bad_cand.candidate_source = 14;
    assert!(stage_range::validate(&bad_cand).is_err());
}

#[test]
fn target_masks_remap_tree_rows_to_selected_chain_rows() {
    let masks = [1u32, 2, 3, 4, 5, 6, 7, 8];
    let out = target_masks::chain(&masks, 4, &[3, 1, 0]).unwrap();
    assert_eq!(out, vec![7, 8, 3, 4, 1, 2]);
    assert!(target_masks::chain(&masks, 3, &[0]).is_err());
    assert!(target_masks::chain(&[], 0, &[0]).unwrap().is_empty());
}

#[test]
fn attention_shape_requires_positive_even_heads() {
    assert!(attn_shape::check(2).is_ok());
    assert!(attn_shape::check(0).is_err());
    assert!(attn_shape::check(3).is_err());
}
