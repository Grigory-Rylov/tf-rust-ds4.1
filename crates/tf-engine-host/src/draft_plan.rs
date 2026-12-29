//! The DSpark drafter's pure planning: pool geometry, depths, pass steps, round-cost table and chooseK.
//! Mirrors the pure parts of `families/dsv41/draft.zig`.

pub const MAX_STREAMS: usize = 32;
pub const DEFAULT_STREAMS: usize = 4;
pub const MAX_ROWS: usize = MAX_STREAMS * 5;
pub const PICK_PAD: usize = 16;
pub const RING_EXTRA: usize = 16;
pub const MAX_STAGES: usize = 4;
pub const MAX_BLOCK: usize = 8;
pub const MAX_ABSORB: usize = 64;

/// The served ROUND_MS table: a round's forward ms by its rows, and DRAFT_MS.
pub const ROUND_MS: [f64; 24] = [
    30.0, 35.2, 39.9, 44.9, 48.6, 52.1, 55.6, 59.1, 62.7, 66.3, 69.6, 72.9, 75.5, 78.2,
    81.3, 84.4, 87.5, 90.6, 93.7, 96.8, 99.9, 103.0, 106.1, 109.2,
];
pub const DRAFT_MS: f64 = 3.5;

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum DraftPlanError {
    #[error("DrafterTooLarge")]
    DrafterTooLarge,
}

/// DraftPool: one ring plane a stage, bf16 [slots * ring, head_dim]; slot s's rows [s * ring, (s + 1) * ring).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Pool {
    pub rings: [u64; MAX_STAGES],
    pub stages: usize,
    pub slots: usize,
    pub ring: usize,
    pub hd: usize,
    pub absorbed: [usize; MAX_STREAMS],
}

impl Pool {
    /// Zeros (torch.zeros), as the served pool starts; `window + ring_extra` rows a slot.
    pub fn new(stages: usize, slots: usize, window: usize, hd: usize) -> Result<Self, DraftPlanError> {
        if stages > MAX_STAGES || slots > MAX_STREAMS {
            return Err(DraftPlanError::DrafterTooLarge);
        }
        Ok(Self {
            rings: [0; MAX_STAGES],
            stages,
            slots,
            ring: window + RING_EXTRA,
            hd,
            absorbed: [0; MAX_STREAMS],
        })
    }

    pub fn plane_bytes(&self) -> usize {
        self.slots * self.ring * self.hd * 2
    }

    /// Slot `s`'s rows of stage `j`'s plane (DraftPool.views[s].rings[j]).
    pub fn view(&self, j: usize, s: usize) -> u64 {
        self.rings[j] + (s * self.ring * self.hd * 2) as u64
    }
}

/// MultiDecoder._depth: the most drafts a stream verifies in a round of `live` streams
/// (TF_DS_PARALLEL_DEPTH unset: 5, 5, 3, 3), at most the engine's drafts and the rows a stream may take.
pub fn depth(live: usize, drafts: usize, round_rows: usize) -> usize {
    let by = [5usize, 5, 3, 3];
    let idx = live.min(by.len()).saturating_sub(1);
    let k = by[idx];
    k.min(drafts).min((round_rows / live.max(1)).saturating_sub(1))
}

/// The batched pass's Markov steps for N drafting streams (BatchDraftGraph's `steps` under the served "conf" policy).
pub fn pass_steps(
    n_streams: usize,
    slots: usize,
    drafts: usize,
    round_rows: usize,
    block: usize,
) -> usize {
    let mut s = 0usize;
    let mut live = n_streams.max(1);
    while live <= slots {
        s = s.max(depth(live, drafts, round_rows));
        live += 1;
    }
    1.max(block.min(s))
}

/// MultiDecoder._choose_k: the k in 0 .. kmax with the most expected tokens a millisecond.
pub fn choose_k(
    conf: &[f32],
    kmax: usize,
    live: usize,
    drafts: usize,
    round_rows: usize,
) -> usize {
    let others = live.saturating_sub(1) * (depth(live, drafts, round_rows) + 1);
    let mut best = 0usize;
    let mut best_v: f64 = -1.0;
    let mut surv: f64 = 1.0;
    let mut exp_tokens: f64 = 1.0;
    for kk in 0..=kmax {
        if kk > 0 {
            surv *= 1.0 / (1.0 + (-(conf[kk - 1] as f64)).exp());
            exp_tokens += surv;
        }
        let rows = ROUND_MS.len().min(others + kk + 1);
        let v = exp_tokens * (live as f64) / (ROUND_MS[rows - 1] + DRAFT_MS);
        if v > best_v {
            best = kk;
            best_v = v;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn draft_depths_and_pass_steps_as_multi_py_takes_them() {
        assert_eq!(depth(1, 5, 16), 5);
        assert_eq!(depth(2, 5, 16), 5);
        assert_eq!(depth(3, 5, 16), 3);
        assert_eq!(depth(4, 5, 16), 3);
        assert_eq!(pass_steps(1, 4, 5, 16, 5), 5);
        assert_eq!(pass_steps(2, 4, 5, 16, 5), 5);
        assert_eq!(pass_steps(3, 4, 5, 16, 5), 3);
        assert_eq!(pass_steps(4, 4, 5, 16, 5), 3);
        assert_eq!(depth(1, 5, 8), 5);
        assert_eq!(depth(8, 5, 16), 1);
    }

    #[test]
    fn pool_geometry_and_views() {
        let p = Pool::new(2, 4, 112, 128).unwrap();
        assert_eq!(p.ring, 128);
        assert_eq!(p.plane_bytes(), 4 * 128 * 128 * 2);
        assert_eq!(p.view(0, 0), 0);
        assert_eq!(p.view(1, 2), 2 * 128 * 128 * 2);
        assert!(matches!(Pool::new(5, 4, 128, 128), Err(DraftPlanError::DrafterTooLarge)));
        assert!(matches!(Pool::new(4, 33, 128, 128), Err(DraftPlanError::DrafterTooLarge)));
    }

    #[test]
    fn choose_k_balances_expected_tokens_and_round_cost() {
        let high = [10.0f32; 5];
        assert_eq!(choose_k(&high, 5, 1, 5, 16), 5);
        let low = [-10.0f32; 5];
        assert_eq!(choose_k(&low, 5, 1, 5, 16), 0);
        assert_eq!(choose_k(&high, 0, 1, 5, 16), 0);
        let all = choose_k(&high, 5, 4, 5, 16);
        assert_eq!(all, 5);
        assert_eq!(choose_k(&low, 5, 4, 5, 16), 0);
    }
}
