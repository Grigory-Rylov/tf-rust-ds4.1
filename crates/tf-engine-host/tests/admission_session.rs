//! Admission, session identity/protocol and scheduler-verdict tests ported from the DeepSeek-V4.1 family.

use std::collections::VecDeque;

use tf_config::Config;
use tf_engine_host::block_admission::{self, BlockAdmissionError, Options};
use tf_engine_host::partition::{self, PartitionError};
use tf_engine_host::sched_verdict::{
    held, short, Counts, Refusal, RoundsVerdict, Short, SkipReason, Verdict, WaitReason,
};
use tf_engine_host::session_identity::{bind_hash, Piece};
use tf_engine_host::session_protocol::{
    agree, image_wire, PlanLink, SessionProtocolError, IDENTITY,
};

#[test]
fn partition_shares_are_whole_blocks_with_the_remainder_to_low_ranks() {
    let a = partition::share_on(1024, 128, 0, 4).unwrap();
    assert_eq!(a, partition::Share { lo: 0, len: 256 });
    let b = partition::share_on(1024, 128, 3, 4).unwrap();
    assert_eq!(b, partition::Share { lo: 768, len: 256 });
    let shares: Vec<_> = (0..4)
        .map(|r| partition::share_on(640, 128, r, 4).unwrap())
        .collect();
    assert_eq!(
        shares,
        vec![
            partition::Share { lo: 0, len: 256 },
            partition::Share { lo: 256, len: 128 },
            partition::Share { lo: 384, len: 128 },
            partition::Share { lo: 512, len: 128 },
        ]
    );
    assert_eq!(shares.iter().map(|s| s.len).sum::<u32>(), 640);
    assert_eq!(
        partition::share_on(1024, 128, 0, 0),
        Err(PartitionError::SplitNotOnBlocks)
    );
    assert_eq!(
        partition::share_on(1024, 128, 0, 9),
        Err(PartitionError::SplitNotOnBlocks)
    );
    assert_eq!(
        partition::share_on(1000, 128, 0, 1),
        Err(PartitionError::SplitNotOnBlocks)
    );
    assert_eq!(
        partition::share_on(1024, 128, 4, 4),
        Err(PartitionError::SplitNotOnBlocks)
    );
}

#[test]
fn expert_share_uses_the_checkpoints_block_width() {
    let c = Config::default();
    let s = partition::expert_share(&c, 0, 4).unwrap();
    assert_eq!(s.len, 640);
    let mut rel = c.clone();
    rel.format = tf_config::Format::ReleaseFp8;
    let r = partition::expert_share(&rel, 0, 4).unwrap();
    assert_eq!(r.len, 576);
}

#[test]
fn block_admission_bounds_serving_prefill_options_and_views() {
    let c = Config::default();
    for world in [1u32, 2, 4] {
        block_admission::serving(&c, world).unwrap();
    }
    assert_eq!(
        block_admission::serving(&c, 3),
        Err(BlockAdmissionError::BadWorld)
    );
    for world in [1u32, 2, 4] {
        block_admission::native_prefill(&c, world).unwrap();
    }
    assert_eq!(
        block_admission::native_prefill(&c, 3),
        Err(BlockAdmissionError::BadWorld)
    );
    assert_eq!(
        block_admission::native_prefill(&c, 8),
        Err(BlockAdmissionError::UnsupportedPrefillHeads)
    );

    let opts = Options {
        world: 4,
        rank: 0,
        expert_rows: 1024,
        dspark_rows: 64,
        branch_rows: 0,
        prefill_rows: 0,
        image_rows: 0,
        expert_topp: None,
    };
    block_admission::options(&c, opts, &[0], 1).unwrap();
    assert_eq!(
        block_admission::options(&c, opts, &[c.all_layers()], 1),
        Err(BlockAdmissionError::InvalidBlock)
    );
    let mut bad = opts;
    bad.image_rows = -2;
    assert_eq!(
        block_admission::options(&c, bad, &[0], 1),
        Err(BlockAdmissionError::InvalidBlock)
    );
    let mut bad = opts;
    bad.expert_topp = Some(0.0);
    assert_eq!(
        block_admission::options(&c, bad, &[0], 1),
        Err(BlockAdmissionError::InvalidBlock)
    );
    let mut bad = opts;
    bad.expert_topp = Some(f64::NAN);
    assert_eq!(
        block_admission::options(&c, bad, &[0], 1),
        Err(BlockAdmissionError::InvalidBlock)
    );

    block_admission::tensor(&[2, 3], 4).unwrap();
    assert_eq!(
        block_admission::tensor(&[-1], 4),
        Err(BlockAdmissionError::InvalidBlock)
    );
    assert_eq!(
        block_admission::tensor(&[i64::MAX, 2], 4),
        Err(BlockAdmissionError::InvalidBlock)
    );
    block_admission::view(&[2, 3], &[3, 1], 0, 4).unwrap();
    block_admission::view(&[0, 3], &[3, 1], 0, 4).unwrap();
    assert_eq!(
        block_admission::view(&[2, 3], &[3, 1], -1, 4),
        Err(BlockAdmissionError::InvalidBlock)
    );
    assert_eq!(
        block_admission::view(&[2, 3], &[3, -1], 0, 4),
        Err(BlockAdmissionError::InvalidBlock)
    );
    assert_eq!(
        block_admission::view(&[i64::MAX, 2], &[2, 1], 0, 4),
        Err(BlockAdmissionError::InvalidBlock)
    );
}

struct MockLink {
    world: u32,
    rank: u32,
    queue: VecDeque<Vec<i64>>,
    sent: Vec<(u32, Vec<i64>)>,
}

impl PlanLink for MockLink {
    fn world(&self) -> u32 {
        self.world
    }

    fn rank(&self) -> u32 {
        self.rank
    }

    fn now_ns(&self) -> u64 {
        0
    }

    fn send(
        &mut self,
        peer: u32,
        words: &[i64],
        _deadline: u64,
    ) -> Result<(), SessionProtocolError> {
        self.sent.push((peer, words.to_vec()));
        Ok(())
    }

    fn recv(
        &mut self,
        _peer: u32,
        words: &mut [i64],
        _deadline: u64,
    ) -> Result<(), SessionProtocolError> {
        let next = self.queue.pop_front().ok_or(SessionProtocolError::Io)?;
        if next.len() != words.len() {
            return Err(SessionProtocolError::Io);
        }
        words.copy_from_slice(&next);
        Ok(())
    }
}

#[test]
fn session_protocol_identity_and_image_wire_frames_are_distinct() {
    assert_eq!(IDENTITY[0], 0x4453563431534553);
    assert_eq!(IDENTITY[1], 6);
    assert_ne!(image_wire(true, true), image_wire(true, false));
    assert_ne!(image_wire(true, false), image_wire(false, false));
    assert_eq!(image_wire(true, false), [0x44535634314d4947, 1]);
    assert_eq!(image_wire(false, true), [0x44535634314d4947, 2]);
}

#[test]
fn session_protocol_agree_accepts_identical_ranks_and_refuses_changed_identity() {
    let mut root = MockLink {
        world: 2,
        rank: 0,
        queue: VecDeque::from(vec![IDENTITY.to_vec()]),
        sent: Vec::new(),
    };
    agree(&mut root, IDENTITY).unwrap();
    assert_eq!(root.sent, vec![(1, IDENTITY.to_vec()), (1, vec![1])]);

    let mut root = MockLink {
        world: 2,
        rank: 0,
        queue: VecDeque::from(vec![vec![IDENTITY[0], IDENTITY[1] + 1]]),
        sent: Vec::new(),
    };
    assert_eq!(
        agree(&mut root, IDENTITY),
        Err(SessionProtocolError::SessionProtocolMismatch)
    );
    assert_eq!(root.sent, vec![(1, IDENTITY.to_vec()), (1, vec![0])]);

    let mut follower = MockLink {
        world: 2,
        rank: 1,
        queue: VecDeque::from(vec![IDENTITY.to_vec(), vec![1]]),
        sent: Vec::new(),
    };
    agree(&mut follower, IDENTITY).unwrap();
    assert_eq!(follower.sent, vec![(0, IDENTITY.to_vec())]);

    let mut follower = MockLink {
        world: 2,
        rank: 1,
        queue: VecDeque::from(vec![IDENTITY.to_vec(), vec![0]]),
        sent: Vec::new(),
    };
    assert_eq!(
        agree(&mut follower, IDENTITY),
        Err(SessionProtocolError::SessionProtocolMismatch)
    );

    let mut solo = MockLink {
        world: 1,
        rank: 0,
        queue: VecDeque::new(),
        sent: Vec::new(),
    };
    agree(&mut solo, IDENTITY).unwrap();
    assert!(solo.sent.is_empty());

    let mut bad = MockLink {
        world: 0,
        rank: 0,
        queue: VecDeque::new(),
        sent: Vec::new(),
    };
    assert_eq!(
        agree(&mut bad, IDENTITY),
        Err(SessionProtocolError::BadSessionProtocolRank)
    );
    let mut bad = MockLink {
        world: 2,
        rank: 2,
        queue: VecDeque::new(),
        sent: Vec::new(),
    };
    assert_eq!(
        agree(&mut bad, IDENTITY),
        Err(SessionProtocolError::BadSessionProtocolRank)
    );
}

#[test]
fn session_identity_bind_distinguishes_checkpoint_layers_schema_and_semantics() {
    #[derive(Clone, Copy)]
    enum Kind {
        Base,
        Checkpoint,
        Layers,
        Schema,
        Semantics,
    }
    let mut reference = [0u8; 32];
    for kind in [
        Kind::Base,
        Kind::Checkpoint,
        Kind::Layers,
        Kind::Schema,
        Kind::Semantics,
    ] {
        let checkpoint = [if matches!(kind, Kind::Checkpoint) { 2 } else { 1 }; 32];
        let layers: &[u32] = if matches!(kind, Kind::Layers) { &[0, 1] } else { &[0] };
        let pieces = [Piece {
            role: b"s.L0.swa.s",
            len: if matches!(kind, Kind::Schema) { 16 } else { 8 },
            stride: 0,
        }];
        let semantics: &[u8] = if matches!(kind, Kind::Semantics) { b"replay" } else { b"full" };
        let value = bind_hash(checkpoint, layers, &pieces, semantics);
        if matches!(kind, Kind::Base) {
            reference = value;
        } else {
            assert_ne!(reference, value);
        }
    }
}

#[test]
fn sched_verdict_reports_wait_reason_skip_refusal_and_gib_words() {
    let gib: i64 = 1 << 30;
    let before = Counts::default();
    let mut words = String::new();
    assert_eq!(
        held(Verdict::Admit, before, before, &mut words),
        RoundsVerdict::Admit
    );
    let after = Counts {
        pool_waits: 1,
        ..before
    };
    assert_eq!(
        held(Verdict::Wait, before, after, &mut words),
        RoundsVerdict::Wait(WaitReason::KvPool)
    );
    let after = Counts {
        mem_waits: 1,
        ..before
    };
    assert_eq!(
        held(Verdict::Wait, before, after, &mut words),
        RoundsVerdict::Wait(WaitReason::MemoryFloor)
    );
    assert_eq!(
        held(Verdict::Skip, before, before, &mut words),
        RoundsVerdict::Skip(SkipReason::PrefillConcurrent)
    );
    assert_eq!(
        held(Verdict::Refuse(Refusal::TooLarge), before, before, &mut words),
        RoundsVerdict::Refuse
    );
    assert_eq!(
        words,
        "the request needs more KV pool pages than the pool has"
    );
    let m = Short {
        usable: 8 * gib + gib / 4,
        need: 3 * gib as u64,
        floor_gib: 6.0,
    };
    assert_eq!(
        short(m),
        "the prompt's prefill needs 3.00 GiB but 2.25 GiB is usable above the 6.00 GiB floor (TF_DSV41_FLOOR_HARD_GIB)"
    );
    let m = Short {
        usable: 6 * gib + gib / 2,
        need: 3 * gib as u64,
        floor_gib: 6.0,
    };
    assert_eq!(
        short(m),
        "the prompt's prefill needs 3.00 GiB but 0.50 GiB is usable above the 6.00 GiB floor (TF_DSV41_FLOOR_HARD_GIB)"
    );
    assert_eq!(
        held(Verdict::Refuse(Refusal::Memory(m)), before, before, &mut words),
        RoundsVerdict::Refuse
    );
    assert_eq!(
        words,
        "the prompt's prefill needs 3.00 GiB but 0.50 GiB is usable above the 6.00 GiB floor (TF_DSV41_FLOOR_HARD_GIB)"
    );
}
