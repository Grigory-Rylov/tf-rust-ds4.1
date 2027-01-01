//! Round profiling's phase marks and accumulation, and the round's row/phase names.
//! Mirrors the pure parts of `round.PhaseTimer` in `families/dsv41/round.zig`.

pub const MAX_MARKS: usize = 1024;
pub const PHASE_COUNT: usize = 20;
pub const PHASES: [&str; PHASE_COUNT] = [
    "start",
    "embed",
    "engram",
    "mix_attn",
    "attn",
    "gather_a",
    "mix_ffn",
    "moe",
    "gather_m",
    "post",
    "head",
    "a_in",
    "a_q",
    "a_idx",
    "a_core",
    "a_woa",
    "a_x",
    "m_rt",
    "m_gu",
    "m_x",
];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Phase {
    Start = 0,
    Embed = 1,
    Engram = 2,
    MixAttn = 3,
    Attn = 4,
    GatherA = 5,
    MixFfn = 6,
    Moe = 7,
    GatherM = 8,
    Post = 9,
    Head = 10,
    AIn = 11,
    AQ = 12,
    AIdx = 13,
    ACore = 14,
    AWoa = 15,
    AX = 16,
    MRt = 17,
    MGu = 18,
    MX = 19,
}

impl Phase {
    pub fn index(self) -> usize {
        self as usize
    }
}

/// Eager rounds' GPU time by phase: each phase's time is from the mark before it to its own.
#[derive(Clone, Debug)]
pub struct PhaseTimer {
    phases: Vec<Phase>,
    pub ms: [f64; PHASE_COUNT],
    pub rounds: u64,
}

impl Default for PhaseTimer {
    fn default() -> Self {
        Self::new()
    }
}

impl PhaseTimer {
    pub fn new() -> Self {
        Self {
            phases: Vec::new(),
            ms: [0.0; PHASE_COUNT],
            rounds: 0,
        }
    }

    /// Records a mark; past `MAX_MARKS` marks are ignored, as the served timer does.
    pub fn mark(&mut self, p: Phase) -> bool {
        if self.phases.len() == MAX_MARKS {
            return false;
        }
        self.phases.push(p);
        true
    }

    pub fn marks(&self) -> usize {
        self.phases.len()
    }

    /// Reads the round's marks: `elapsed(i)` is the time from mark i to mark i + 1.
    pub fn finish(&mut self, mut elapsed: impl FnMut(usize) -> f64) {
        if self.phases.is_empty() {
            return;
        }
        for i in 1..self.phases.len() {
            self.ms[self.phases[i].index()] += elapsed(i - 1);
        }
        self.phases.clear();
        self.rounds += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phase_count_matches_the_lanes_constant() {
        assert_eq!(PHASE_COUNT, tf_lanes::backend::PHASE_COUNT);
    }

    #[test]
    fn phase_names_match_the_enum_order() {
        assert_eq!(PHASES.len(), PHASE_COUNT);
        assert_eq!(Phase::Start.index(), 0);
        assert_eq!(Phase::Head.index(), 10);
        assert_eq!(Phase::MX.index(), 19);
    }

    #[test]
    fn timer_accumulates_from_the_previous_mark() {
        let mut t = PhaseTimer::new();
        assert!(t.mark(Phase::Start));
        assert!(t.mark(Phase::Embed));
        assert!(t.mark(Phase::Attn));
        t.finish(|i| if i == 0 { 1.0 } else { 2.0 });
        assert_eq!(t.rounds, 1);
        assert_eq!(t.marks(), 0);
        assert_eq!(t.ms[Phase::Start.index()], 0.0);
        assert_eq!(t.ms[Phase::Embed.index()], 1.0);
        assert_eq!(t.ms[Phase::Attn.index()], 2.0);

        t.finish(|_| panic!("no marks"));
        assert_eq!(t.rounds, 1);

        for i in 0..MAX_MARKS {
            assert!(t.mark(if i % 2 == 0 { Phase::Start } else { Phase::Embed }));
        }
        assert!(!t.mark(Phase::Start));
        t.finish(|_| 0.5);
        assert_eq!(t.rounds, 2);
        assert_eq!(t.ms[Phase::Embed.index()], 1.0 + 512.0 * 0.5);
    }
}
