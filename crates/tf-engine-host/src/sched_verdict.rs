//! The planner's verdict as the lane host's: which hold a wait met, its one skip, a refusal's words.
//! Mirrors `sched_verdict.zig`.

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub pool_waits: u64,
    pub mem_waits: u64,
    pub long_waits: u64,
    pub mem_refused: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Short {
    pub usable: i64,
    pub need: u64,
    pub floor_gib: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Refusal {
    TooLarge,
    Memory(Short),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Verdict {
    Admit,
    Wait,
    Skip,
    Refuse(Refusal),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WaitReason {
    KvPool,
    MemoryFloor,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SkipReason {
    PrefillConcurrent,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoundsVerdict {
    Admit,
    Wait(WaitReason),
    Skip(SkipReason),
    Refuse,
}

/// The lane host's verdict for one not admitted; `before`/`after`: its counts; `words`: this pass's refusal words.
pub fn held(
    v: Verdict,
    before: Counts,
    after: Counts,
    words: &mut String,
) -> RoundsVerdict {
    match v {
        Verdict::Admit => RoundsVerdict::Admit,
        // the planner's own counters say which hold it met: the KV pool's pages or the memory floor
        Verdict::Wait => RoundsVerdict::Wait(if after.pool_waits > before.pool_waits {
            WaitReason::KvPool
        } else {
            WaitReason::MemoryFloor
        }),
        Verdict::Skip => RoundsVerdict::Skip(SkipReason::PrefillConcurrent),
        Verdict::Refuse(r) => {
            *words = match r {
                Refusal::TooLarge => {
                    "the request needs more KV pool pages than the pool has".to_string()
                }
                Refusal::Memory(m) => short(m),
            };
            RoundsVerdict::Refuse
        }
    }
}

/// A memory refusal's words: the priced need against usable above the hard floor, each in GiB with two decimals.
pub fn short(m: Short) -> String {
    let gib = 1024.0 * 1024.0 * 1024.0;
    let floor = (m.floor_gib * gib) as i64;
    let above = (m.usable - floor).max(0);
    let need = m.need as f64 / gib;
    let have = above as f64 / gib;
    format!(
        "the prompt's prefill needs {:.2} GiB but {:.2} GiB is usable above the {:.2} GiB floor (TF_DSV41_FLOOR_HARD_GIB)",
        need, have, m.floor_gib
    )
}
