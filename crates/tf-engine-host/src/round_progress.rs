//! Owned work scopes and completed operations distinguish a blocked round from an idle or advancing engine.
//! Mirrors the pure host parts of `round_progress.zig`.

use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::environment::{self, EnvError};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Round,
    Snapshot,
    KvUnion,
    Follower,
}

struct Inner {
    active: u32,
    last_ns: u64,
    phase: Phase,
}

pub struct Progress {
    inner: Mutex<Inner>,
}

pub struct Scope<'a> {
    owner: Option<&'a Progress>,
    previous: Phase,
}

impl Progress {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(Inner {
                active: 0,
                last_ns: 0,
                phase: Phase::Round,
            }),
        }
    }

    pub fn begin(&self, phase: Phase) -> Scope<'_> {
        self.begin_at(phase, now_ns())
    }

    pub fn begin_at(&self, phase: Phase, now_ns: u64) -> Scope<'_> {
        let mut inner = self.inner.lock().unwrap();
        let previous = inner.phase;
        if inner.active == 0 {
            inner.last_ns = now_ns;
        }
        inner.active += 1;
        inner.phase = phase;
        drop(inner);
        Scope {
            owner: Some(self),
            previous,
        }
    }

    pub fn touch(&self) {
        self.touch_at(now_ns());
    }

    pub fn touch_at(&self, now_ns: u64) {
        let mut inner = self.inner.lock().unwrap();
        if inner.active > 0 {
            inner.last_ns = inner.last_ns.max(now_ns);
        }
    }

    pub fn stalled(&self, limit_ns: u64) -> Option<Phase> {
        self.stalled_at(limit_ns, now_ns())
    }

    pub fn stalled_at(&self, limit_ns: u64, now_ns: u64) -> Option<Phase> {
        let inner = self.inner.lock().unwrap();
        if limit_ns == 0 || inner.active == 0 || now_ns.saturating_sub(inner.last_ns) < limit_ns {
            return None;
        }
        Some(inner.phase)
    }

    pub fn active(&self) -> u32 {
        self.inner.lock().unwrap().active
    }
}

impl Default for Progress {
    fn default() -> Self {
        Self::new()
    }
}

impl Scope<'_> {
    pub fn end(&mut self) {
        let Some(owner) = self.owner.take() else {
            return;
        };
        let mut inner = owner.inner.lock().unwrap();
        debug_assert!(inner.active > 0);
        inner.active -= 1;
        inner.phase = self.previous;
    }
}

fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos()
        .min(u64::MAX as u128) as u64
}

/// Seconds, default off. Overflow and malformed operator settings refuse before boot.
pub fn timeout_ns(value: Option<&str>) -> Result<u64, EnvError> {
    let seconds = environment::parse("TF_DSV41_STALL_EXIT_S", value)?.unwrap_or(0);
    seconds
        .checked_mul(1_000_000_000)
        .ok_or(EnvError::InvalidEnvironment)
}
