//! DSpark's statics layout, ring rows and blocks, and the overlapped ingest's renamed scratch roles.
//! Mirrors `dspark_layout.zig`.

use tf_config::Config;

use crate::buffers::scope_of;
use crate::calls::{Arg, Call, Role, Tensor};

/// The rows of one ring (a power of two holding the window and a block).
pub fn ring_rows(cfg: &Config) -> i64 {
    (cfg.window + cfg.dspark_block).next_power_of_two() as i64
}

/// The DSpark blocks' layer indices (after the backbone).
pub fn blocks<'a>(cfg: &Config, out: &'a mut [u32]) -> &'a [u32] {
    let k = out.len().min(cfg.mtp_layers as usize);
    for i in 0..k {
        out[i] = cfg.layers + i as u32;
    }
    &out[..k]
}

/// "w.ds.i64" / "w.ds.i32" element offsets for one slot of `n` rows; `lay`: a several-slot pass (`Layout::of`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Statics {
    pub n: i64,
    pub window: i64,
    pub lay: Option<Layout>,
}

impl Statics {
    pub fn new(n: i64, window: i64) -> Self {
        Self {
            n,
            window,
            lay: None,
        }
    }

    pub fn ids(self) -> i64 {
        match self.lay {
            Some(l) => l.ids,
            None => 0,
        }
    }

    pub fn positions(self) -> i64 {
        match self.lay {
            Some(l) => l.positions,
            None => self.n,
        }
    }

    pub fn ipar(self) -> i64 {
        2 * self.n
    }

    pub fn read_rows(self) -> i64 {
        match self.lay {
            Some(l) => l.read,
            None => 2 * self.n + 4,
        }
    }

    pub fn write_rows(self) -> i64 {
        match self.lay {
            Some(l) => l.write,
            None => 3 * self.n + 4,
        }
    }

    pub fn len64(self) -> i64 {
        match self.lay {
            Some(l) => l.len64,
            None => 4 * self.n + 4,
        }
    }

    pub fn start(self) -> i64 {
        0
    }

    pub fn tokens(self) -> i64 {
        match self.lay {
            Some(l) => l.tokens,
            None => 1,
        }
    }

    pub fn counts(self) -> i64 {
        match self.lay {
            Some(l) => l.counts,
            None => 1 + self.n * self.window,
        }
    }

    pub fn lo(self) -> i64 {
        match self.lay {
            Some(l) => l.lo,
            None => 1 + self.n * self.window + self.n,
        }
    }

    pub fn hi(self) -> i64 {
        match self.lay {
            Some(l) => l.hi,
            None => 1 + self.n * self.window + 2 * self.n,
        }
    }

    pub fn anchor(self) -> i64 {
        1 + self.n * self.window + 3 * self.n
    }

    pub fn fpar(self) -> i64 {
        2 + self.n * self.window + 3 * self.n
    }

    pub fn len32(self) -> i64 {
        match self.lay {
            Some(l) => l.len32,
            None => 5 + self.n * self.window + 3 * self.n,
        }
    }
}

/// A pass over `slots` slots of `n` rows: arrays back to back, each keeping the one-slot pass's 16-byte residue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layout {
    pub ids: i64,
    pub positions: i64,
    pub read: i64,
    pub write: i64,
    pub len64: i64,
    pub tokens: i64,
    pub counts: i64,
    pub lo: i64,
    pub hi: i64,
    pub len32: i64,
    /// the i32 elements the launches read (staged up to here: the role ends here)
    pub end32: i64,
}

impl Layout {
    /// The first offset >= `at` with the one-slot offset's residue mod `m` elements.
    fn place(at: i64, one: i64, m: i64) -> i64 {
        at + (one - at).rem_euclid(m)
    }

    pub fn of(slots: i64, n: i64, window: i64) -> Layout {
        let one = Statics::new(n, window);
        let r = slots * n;
        let ids = Self::place(0, one.ids(), 2);
        let positions = Self::place(ids + r, one.positions(), 2);
        let read = Self::place(positions + r + 4 * slots, one.read_rows(), 2);
        let write = Self::place(read + r, one.write_rows(), 2);
        let len64 = write + r;
        let tokens = Self::place(slots, one.tokens(), 4);
        let counts = Self::place(tokens + r * window, one.counts(), 4);
        let lo = Self::place(counts + r, one.lo(), 4);
        let hi = Self::place(lo + r, one.hi(), 4);
        let end32 = hi + r;
        let len32 = end32 + 4 * slots;
        Layout {
            ids,
            positions,
            read,
            write,
            len64,
            tokens,
            counts,
            lo,
            hi,
            len32,
            end32,
        }
    }
}

/// Several slots' DSpark state: each block's ring holds `ring_slots` stacked rings; ingest from `taps_role`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Slots {
    pub ring_slots: i64,
    pub slot: i64,
    pub taps_role: String,
}

impl Default for Slots {
    fn default() -> Self {
        Self {
            ring_slots: 1,
            slot: 0,
            taps_role: "w.taps".to_string(),
        }
    }
}

/// TF_DSV41_DRAFT_OVERLAP: `cs` (an ingest) with scratch roles renamed "w.ovl.<role>" so it can run on its own stream.
pub fn side_roles(cs: &[Call]) -> Vec<Call> {
    rename_roles(cs, "w.ovl.")
}

/// `cs` with every role `side_role` names renamed `prefix` ++ role.
pub fn rename_roles(cs: &[Call], prefix: &str) -> Vec<Call> {
    cs.iter()
        .map(|c| {
            let mut out = c.clone();
            out.args = c
                .args
                .iter()
                .map(|x| crate::calls::Named {
                    name: x.name.clone(),
                    arg: side_arg(&x.arg, prefix),
                })
                .collect();
            out
        })
        .collect()
}

/// A role `side_roles` renames.
pub fn side_role(role: &str) -> bool {
    scope_of(role) != crate::buffers::Scope::Persistent && role != "w.taps"
}

fn side_arg(x: &Arg, prefix: &str) -> Arg {
    match x {
        Arg::T(t) => Arg::T(side_tensor(t, prefix)),
        Arg::OpaqueTable(t) => Arg::OpaqueTable(side_tensor(t, prefix)),
        Arg::List(items) => Arg::List(items.iter().map(|y| side_arg(y, prefix)).collect()),
        other => other.clone(),
    }
}

fn side_tensor(t: &Tensor, prefix: &str) -> Tensor {
    let mut u = t.clone();
    if let Role::Buf(r) = &t.role {
        if side_role(r) {
            u.role = Role::Buf(format!("{prefix}{r}"));
        }
    }
    u
}
