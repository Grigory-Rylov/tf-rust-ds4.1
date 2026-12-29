//! Plain types the forward shares with its later layers (CED stash, multi-segment runs, gate items, round graph).
//! Mirrors the pure parts of `forward_types.zig`.

pub const REPLAY_ROWS: u32 = 128;
pub const KEEP: u32 = REPLAY_ROWS - 1;
pub const RING: u32 = 128;
pub const STREAM_MIN: i64 = 4096;

/// A slot's stash bookkeeping over `RING` rows: positions `[max(from, hi - keep), hi)`, ids.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stash {
    pub from: u64,
    pub hi: u64,
    pub ids: [u32; RING as usize],
}

impl Default for Stash {
    fn default() -> Self {
        Self {
            from: 0,
            hi: 0,
            ids: [0u32; RING as usize],
        }
    }
}

impl Stash {
    pub fn new() -> Self {
        Self::default()
    }

    /// A segment at `start`; a gap starts the stash over there.
    pub fn extend(&mut self, start: u64, ids: &[u32]) {
        if self.hi != start {
            self.from = start;
        }
        for (i, &t) in ids.iter().enumerate() {
            let at = ((start + i as u64) % RING as u64) as usize;
            self.ids[at] = t;
        }
        self.hi = start + ids.len() as u64;
    }

    /// The first position held.
    pub fn lo(&self) -> u64 {
        self.from.max(self.hi.saturating_sub(KEEP as u64))
    }

    /// The replay check: the stash ends at `end` and holds `[r0, end)`.
    pub fn covers(&self, r0: u64, end: u64) -> bool {
        self.hi == end
            && self.lo() <= r0
            && end.checked_sub(r0).map_or(false, |d| d <= KEEP as u64)
    }

    /// The ids of positions `[r0, end)` (`covers` first).
    pub fn tail(&self, r0: u64, end: u64, out: &mut [u32]) {
        let n = (end - r0) as usize;
        for (i, o) in out[..n].iter_mut().enumerate() {
            *o = self.ids[((r0 + i as u64) % RING as u64) as usize];
        }
    }
}

/// An Engram tail (a slot's last ids before the run).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tail {
    pub ids: [u32; 8],
    pub len: usize,
}

impl Default for Tail {
    fn default() -> Self {
        Self {
            ids: [0u32; 8],
            len: 0,
        }
    }
}

impl Tail {
    pub fn items(&self) -> &[u32] {
        &self.ids[..self.len]
    }
}

/// One segment of a multi-segment run: a slot's prompt ids from its position `start`.
#[derive(Clone, Debug)]
pub struct MultiSeg {
    pub slot: u32,
    pub start: u64,
    pub ids: Vec<u32>,
}

/// The run in flight: its segments, each one's first row and Engram tail at the start, every segment's ids in order.
#[derive(Clone, Debug, Default)]
pub struct Multi {
    pub segs: Vec<MultiSeg>,
    pub row0: Vec<usize>,
    pub tails: Vec<Tail>,
    pub ids: Vec<u32>,
}

/// One slot's decoder replay in a batched run: the tail's first position and rows, its first row in the run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Replayed {
    pub slot: u32,
    pub at: u64,
    pub rows: u32,
    pub row0: u32,
}

/// A window's part on one slot: its ids and the slot's Engram tail (lookback) before them.
#[derive(Clone, Debug)]
pub struct Item {
    pub ids: Vec<u32>,
    pub tail: Vec<u32>,
}

/// TF_DSV41_ROUND_GRAPH (round_graph.zig): the settings read once.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct RoundGraph {
    pub split: bool,
    pub gate: bool,
    /// layers in the head graph
    pub head: u32,
}

impl Default for RoundGraph {
    fn default() -> Self {
        Self {
            split: false,
            gate: false,
            head: 1,
        }
    }
}
