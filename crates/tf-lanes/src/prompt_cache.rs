//! Exact prompt reuse: states are keyed by tokens and canonical decoded intervals through their position.
//!
//! Port of `ref/prompt_cache.zig`.

use std::ffi::c_void;

use crate::backend::BoxError;
use crate::cache_modes::Span;
use crate::prompt_imprint::Imprint;
use crate::rows_store::{Image, Rows};

/// A family's copy of one state.
pub type Saved = *mut c_void;

// SAFETY: VTable holds only function pointers and immutable const pointers (rows Image); it is shared read-only
// from statics across threads.
unsafe impl Send for VTable {}
unsafe impl Sync for VTable {}

/// What a family gives the cache: copies of its state while the prompt pass stands at a chunk end.
pub struct Snapshots {
    pub ptr: *mut c_void,
    pub vtable: *const VTable,
}

impl Clone for Snapshots {
    fn clone(&self) -> Self {
        *self
    }
}

impl Copy for Snapshots {}

/// The family's snapshot callbacks. Required callbacks (`bytes`, `save`, `restore`, `drop`) are present on every
/// family; the rest are optional hooks.
#[derive(Default)]
pub struct VTable {
    /// The most new storage `save` takes at `at` tokens (checked against the budget before any copy).
    pub bytes: Option<fn(*mut c_void, u32) -> u64>,
    /// Copy the live state after `at` prompt tokens into new storage; `owner` is the lane core's stream (null: one stream).
    pub save: Option<fn(*mut c_void, Option<*mut c_void>, u32) -> Result<Saved, BoxError>>,
    /// Make the live state `saved`'s: the next prompt chunk starts at its position.
    pub restore: Option<fn(*mut c_void, Option<*mut c_void>, Saved) -> Result<(), BoxError>>,
    pub drop: Option<fn(*mut c_void, Saved)>,
    /// Whether the family resumes `saved` for a prompt of `len` tokens: find passes a state it refuses over for
    /// an earlier one (null: every state find matches).
    pub resumes: Option<fn(*mut c_void, Saved, u32) -> bool>,
    /// Whether `saved` still holds its state: one that lost it leaves lookup when find meets it (null: always).
    pub live: Option<fn(*mut c_void, Saved) -> bool>,
    /// The storage a kept state holds: new storage up to `bytes`, or the spare storage it took (null: `bytes`).
    pub charged: Option<fn(*mut c_void, Saved) -> u64>,
    /// Free storage the family keeps for later saves, inside the budget (null: none).
    pub spare: Option<fn(*mut c_void) -> u64>,
    /// Free spare storage until at most `room` bytes stay spare.
    pub trim: Option<fn(*mut c_void, u64)>,
    /// Whether a save at `at` would take spare storage (no new storage).
    pub reuses: Option<fn(*mut c_void, u32) -> bool>,
    /// Write `saved` as learned state `key`, in files of the family's own under `dir` (null: nothing kept on disk).
    pub write: Option<fn(*mut c_void, Saved, &str, u64) -> Result<(), BoxError>>,
    /// Learned state `key` of `at` tokens, read back from its files under `dir` into new storage.
    pub read: Option<fn(*mut c_void, &str, u64, u32) -> Result<Saved, BoxError>>,
    /// Peer disk demand and reservation lifetime; null functions mean a single local rank.
    pub reclaim: Option<fn(*mut c_void, &str, u64) -> Result<u64, BoxError>>,
    pub peer_other_used: Option<fn(*mut c_void, u64) -> Result<u64, BoxError>>,
    pub peer_need: Option<fn(*mut c_void, Saved, u64) -> Result<u64, BoxError>>,
    pub peer_reclaim: Option<fn(*mut c_void, u64) -> Result<u64, BoxError>>,
    pub peer_reserve: Option<fn(*mut c_void, Saved, u64, u64) -> Result<(), BoxError>>,
    pub peer_finish: Option<fn(*mut c_void, u64, bool) -> Result<(), BoxError>>,
    pub peer_other_next: Option<fn(*mut c_void, Option<u64>) -> Result<Option<u64>, BoxError>>,
    pub peer_other_bytes: Option<fn(*mut c_void, u64) -> Result<u64, BoxError>>,
    pub peer_other_remove: Option<fn(*mut c_void, u64) -> Result<(), BoxError>>,
    pub forget_checked: Option<fn(*mut c_void, &str, u64) -> Result<(), BoxError>>,
    /// Learned state `key`'s files under `dir` removed (the cap needs room, or they no longer read back).
    pub forget: Option<fn(*mut c_void, &str, u64)>,
    /// `--learn-conversations`: the state's image as rows and parts, and copies out of and into kept states.
    pub rows: Option<*const Image>,
}

/// What a paged store asks of the backend's pages: who holds each, and how many are free.
pub struct Pages {
    pub ptr: *mut c_void,
    pub vtable: *const PagesVTable,
    /// Bytes of one page, over every layer.
    pub bytes: u64,
}

/// Page-holder callbacks for a paged store.
pub struct PagesVTable {
    pub retain: fn(*mut c_void, u32),
    pub release: fn(*mut c_void, u32),
    /// How many hold the page: the store counts as one.
    pub holders: fn(*mut c_void, u32) -> u32,
    /// Pages free and not promised to a stream.
    pub available: fn(*mut c_void) -> usize,
}

/// Background reply passes kept at their end: `On` drops a history mark near the resume point, `Waits` keeps it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Warm {
    #[default]
    Off,
    On,
    Waits,
}

/// What a family's states depend on beyond their position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rules {
    /// Tokens past the position a state read (Flash Next's MTP head keys row at-1 with token at: 1).
    pub lookahead: u32,
    /// Prompt kernels that change arithmetic with a chunk's rows: resume and keep only at the request's chunk starts.
    pub planned: bool,
    /// A planned family's own zero-anchored chunk rows, its starts when a request names none (0: none).
    pub grid: u32,
    /// A mark other than the history's is kept only this far from every other mark and the resume point.
    pub min_gap: u32,
    /// Shorter prompts keep only the history's mark, at a chunk end (`chunk`); a planned family's marks add no call.
    pub min_prompt: u32,
    /// Rows an unplanned pass's chunk runs from its resume point or last cut (1: any row; 0: short prompts keep none).
    pub chunk: u32,
    /// Background reply passes kept at their end: `On` drops a history mark near the resume point, `Waits` keeps it.
    pub warm: Warm,
    /// A paged store (prompt_radix.zig): the tokens a page holds, where its marks and resumes sit (0: not paged).
    pub page: u32,
    /// A paged store also keeps the prompt's last whole page, for a later turn whose history the request did not name.
    pub tail: bool,
}

impl Default for Rules {
    fn default() -> Self {
        Self {
            lookahead: 0,
            planned: false,
            grid: 0,
            min_gap: 256,
            min_prompt: 4096,
            chunk: 0,
            warm: Warm::Off,
            page: 0,
            tail: false,
        }
    }
}

pub struct Entry {
    /// The state's tokens and `lookahead` more.
    pub tokens: Vec<u32>,
    /// Canonical row arithmetic through at, excluding lookahead.
    pub decode_spans: Vec<Span>,
    pub at: u32,
    pub saved: Saved,
    pub bytes: u64,
    /// The prompt length of the request that kept it (a reply's end and its warm pass: that reply's): a later turn's is longer.
    pub born: u32,
    /// The store's clock at its last keep or resume.
    pub used: u64,
    /// The last prompt that kept or resumed it.
    pub last: Vec<u32>,
    /// Kept at a shared system block's cut: other conversations resume it, so its own never supersedes it.
    pub shared: bool,
    /// Resumed again after a later prompt kept a longer state extending it: never superseded.
    pub branched: bool,
    /// Hidden from lookups immediately, reclaimed only at safe host boundaries.
    pub expired: bool,
    /// Outstanding lookups: released by resumed or release, never evicted while borrowed.
    pub borrowers: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub hits: u64,
    pub misses: u64,
    pub kept: u64,
    pub evicted: u64,
    pub refused: u64,
    pub failed: u64,
}

/// Where a prompt pass starts and where it stops to keep its state (marks sorted, in `a`).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Plan {
    pub from: u32,
    pub marks: Vec<u32>,
}

/// The borrowed entry a backend restores; the caller must report resumed or release it, even on cancellation.
#[derive(Debug, Default)]
pub struct Lookup {
    pub entry: Option<*mut Entry>,
    pub marks: Vec<u32>,
}

/// A caller-side condition that becomes true once enough storage has been given back.
pub trait Fits {
    fn fits(&self) -> bool;
}

pub struct Store {
    pub family: Snapshots,
    pub rules: Rules,
    pub budget: u64,
    pub held: u64,
    pub clock: u64,
    pub entries: Vec<*mut Entry>,
    pub counts: Counts,
    /// The tokens of recently planned shared cuts, hashed (at most `SHARED_KEYS`).
    pub shared_keys: Vec<u64>,
    /// `--learn`: shared cuts' states on disk, read back by later sessions and servers.
    pub imprint: Option<*mut Imprint>,
    /// `--learn-conversations`: every kept state written behind to disk, read back where it pays.
    pub disk: Option<*mut Rows>,
    /// The last lookup's rewind state (0: none); hosts keep a pass's states before the next lookup.
    pub active_rewind_at: u32,
}

const SHARED_KEYS: usize = 64;

impl Store {
    pub fn init(family: Snapshots, rules: Rules, budget: u64) -> Store {
        Store {
            family,
            rules,
            budget,
            held: 0,
            clock: 0,
            entries: Vec::new(),
            counts: Counts::default(),
            shared_keys: Vec::new(),
            imprint: None,
            disk: None,
            active_rewind_at: 0,
        }
    }

    pub fn deinit(&mut self) {
        while let Some(e) = self.entries.pop() {
            self.free(e);
        }
        self.shared_keys.clear();
        self.held = 0;
    }

    fn vt(&self) -> &VTable {
        // SAFETY: `Snapshots.vtable` points at a valid family vtable for the store's lifetime.
        unsafe { &*self.family.vtable }
    }

    fn bytes_at(&self, at: u32) -> u64 {
        let bytes = self.vt().bytes.expect("prompt cache family bytes callback");
        bytes(self.family.ptr, at)
    }

    fn free(&mut self, e: *mut Entry) {
        if let Some(r) = self.disk {
            // SAFETY: `e` is a live entry pointer and `r` is a live rows store.
            let entry = unsafe { &*e };
            crate::rows_store::write::dropped(unsafe { &mut *r }, entry);
        }
        let drop_fn = self.vt().drop.expect("prompt cache family drop callback");
        // SAFETY: `e` is a live entry pointer; its saved state is owned by the family.
        let saved = unsafe { (*e).saved };
        drop_fn(self.family.ptr, saved);
        // SAFETY: every entry in `entries` was created by `Box::into_raw`.
        unsafe { drop(Box::from_raw(e)) };
    }

    pub fn remove(&mut self, i: usize) {
        // SAFETY: entry pointers in `entries` are live.
        assert_eq!(unsafe { (*self.entries[i]).borrowers }, 0);
        let e = self.entries.remove(i);
        // SAFETY: `e` is a live entry pointer.
        let bytes = unsafe { (*e).bytes };
        self.held -= bytes;
        self.free(e);
    }

    /// The family's free storage kept for later saves.
    pub fn spare(&self) -> u64 {
        match self.vt().spare {
            Some(f) => f(self.family.ptr),
            None => 0,
        }
    }

    /// A kept state takes `extra` more bytes (a family copied what it shared into it) if the budget has room; never evicts, a pass is under way.
    pub fn grow(&mut self, saved: Saved, extra: u64) -> bool {
        for i in 0..self.entries.len() {
            // SAFETY: entry pointers in `entries` are live.
            let e = unsafe { &mut *self.entries[i] };
            if !e.expired && !e.tokens.is_empty() && e.saved == saved {
                if extra > self.room() {
                    return false;
                }
                e.bytes += extra;
                self.held += extra;
                return true;
            }
        }
        false
    }

    pub fn expired(&mut self, saved: Saved) {
        crate::prompt_cache_lifetime::expired(self, saved);
    }

    pub fn collect_expired(&mut self) {
        crate::prompt_cache_lifetime::collect(self);
    }

    pub fn release(&mut self, e: *mut Entry) {
        crate::prompt_cache_lifetime::release(self, e);
    }

    /// What the budget leaves past the kept states and the spare storage: a family readies storage only inside it.
    pub fn room(&self) -> u64 {
        self.budget.saturating_sub(self.held).saturating_sub(self.spare())
    }

    /// Kept states free their storage, least valuable first and never `restoring`, until `left.fits()` (false: never).
    pub fn give_back<F: Fits + ?Sized>(
        &mut self,
        restoring: Option<Saved>,
        prompt: &[u32],
        left: &F,
    ) -> bool {
        self.collect_expired();
        while !left.fits() {
            let mut skip: Option<*mut Entry> = None;
            if let Some(restoring) = restoring {
                for &ep in &self.entries {
                    // SAFETY: entry pointers in `entries` are live.
                    if unsafe { (*ep).saved } == restoring {
                        skip = Some(ep);
                        break;
                    }
                }
            }
            let Some(i) = self.victim_but(skip, prompt, prompt.len() as u32) else {
                return false;
            };
            self.remove(i);
            self.counts.evicted += 1;
        }
        true
    }

    /// Whether a state at `at` may start or end a prompt pass: anywhere, or a chunk start for planned families.
    fn usable(&self, at: u32, starts: &[u32]) -> bool {
        at > 0 && (!self.rules.planned || self.start_at(starts, at) == at)
    }

    /// The chunk start at or before `at`: the request's, else the family's grid (0 when none).
    fn start_at(&self, starts: &[u32], at: u32) -> u32 {
        if starts.is_empty() && self.rules.grid > 0 {
            return at - at % self.rules.grid;
        }
        crate::prompt_cuts::floor_start(starts, at)
    }

    /// The latest kept state this prompt can resume at `at` or under min_gap before it (null: none).
    fn kept_near(
        &self,
        prompt: &[u32],
        starts: &[u32],
        spans: &[Span],
        at: u32,
    ) -> Option<u32> {
        let mut best: Option<u32> = None;
        for i in 0..self.entries.len() {
            // SAFETY: entry pointers in `entries` are live.
            let e = unsafe { &*self.entries[i] };
            if e.expired
                || e.at > at
                || at - e.at >= self.rules.min_gap
                || e.tokens.len() > prompt.len()
                || !self.usable(e.at, starts)
            {
                continue;
            }
            if prompt[..e.tokens.len()] != e.tokens[..]
                || !crate::cache_modes::equal(&e.decode_spans, spans, e.at)
            {
                continue;
            }
            if best.map_or(true, |b| e.at > b) {
                best = Some(e.at);
            }
        }
        best
    }

    /// Find a kept token prefix with matching canonical spans through its position, leaving at least one row.
    pub fn find(&mut self, prompt: &[u32], starts: &[u32], spans: &[Span]) -> Option<*mut Entry> {
        let mut best: Option<*mut Entry> = None;
        for i in 0..self.entries.len() {
            let ep = self.entries[i];
            // SAFETY: entry pointers in `entries` are live.
            let e = unsafe { &*ep };
            if e.expired
                || e.tokens.len() > prompt.len()
                || e.at as usize >= prompt.len()
                || !self.usable(e.at, starts)
            {
                continue;
            }
            if let Some(b) = best {
                // SAFETY: `b` is a live entry pointer.
                if e.at <= unsafe { (*b).at } {
                    continue;
                }
            }
            let n = e.tokens.len();
            if n == 0 || prompt[n - 1] != e.tokens[n - 1] || prompt[..n] != e.tokens[..] {
                continue;
            }
            if !crate::cache_modes::equal(&e.decode_spans, spans, e.at) {
                continue;
            }
            if !self.family_resumes(ep, prompt.len() as u32) {
                continue;
            }
            best = Some(ep);
        }
        best
    }

    /// Whether the family resumes `e` for a prompt of `len` tokens. A state that lost its rows also leaves lookup now,
    /// as `expired` makes it leave (its storage goes at the next safe boundary); one this prompt only ends too near
    /// stays for the longer prompts of the conversation that kept it.
    fn family_resumes(&mut self, e: *mut Entry, len: u32) -> bool {
        let vt = self.vt();
        let Some(f) = vt.resumes else {
            return true;
        };
        // SAFETY: `e` is a live entry pointer.
        let saved = unsafe { (*e).saved };
        if f(self.family.ptr, saved, len) {
            return true;
        }
        if let Some(g) = vt.live {
            if !g(self.family.ptr, saved) {
                // SAFETY: `e` is a live entry pointer.
                unsafe { (*e).expired = true };
                self.counts.evicted += 1;
            }
        }
        false
    }

    /// Restore the longest prefix matching tokens and canonical spans, then plan prompt-cache marks.
    pub fn begin(
        &mut self,
        prompt: &[u32],
        history_len: u32,
        shared: &[u32],
        starts: &[u32],
        owner: Option<*mut c_void>,
        spans: &[Span],
    ) -> Plan {
        self.begin_rewind(prompt, history_len, 0, shared, starts, owner, spans)
    }

    /// `begin`, also keeping a state before the latest user message (`rewind_len`, 0: none) that its edits resume.
    pub fn begin_rewind(
        &mut self,
        prompt: &[u32],
        history_len: u32,
        rewind_len: u32,
        shared: &[u32],
        starts: &[u32],
        owner: Option<*mut c_void>,
        spans: &[Span],
    ) -> Plan {
        let l = self.lookup_rewind(
            prompt,
            prompt.len() as u32,
            history_len,
            rewind_len,
            shared,
            starts,
            spans,
        );
        let Some(e) = l.entry else {
            return Plan {
                from: 0,
                marks: l.marks,
            };
        };
        // SAFETY: `e` is a live entry pointer.
        let at = unsafe { (*e).at };
        let saved = unsafe { (*e).saved };
        let restore = self.vt().restore.expect("prompt cache family restore callback");
        let ok = match restore(self.family.ptr, owner, saved) {
            Ok(()) => true,
            Err(err) => {
                note(format_args!(
                    "restoring {} tokens failed ({}); prefilling from the start",
                    at, err
                ));
                false
            }
        };
        let from = if ok { at } else { 0 };
        self.resumed(e, prompt, ok);
        // restored: the state it resumed may go too (a peer restores before it drops)
        self.reserve(prompt, prompt.len() as u32, None, &l.marks, spans);
        Plan {
            from,
            marks: l.marks,
        }
    }

    /// Look up canonical-span state and marks without restoring; the caller later reports resumed.
    pub fn lookup(
        &mut self,
        prompt: &[u32],
        history_len: u32,
        shared: &[u32],
        starts: &[u32],
        spans: &[Span],
    ) -> Lookup {
        self.lookup_rewind(
            prompt,
            prompt.len() as u32,
            history_len,
            0,
            shared,
            starts,
            spans,
        )
    }

    /// `lookup` plus a rewind state on the starts or grid (or one under min_gap before it); `born` as in keepBorn.
    pub fn lookup_rewind(
        &mut self,
        prompt: &[u32],
        born: u32,
        history_len: u32,
        rewind_len: u32,
        shared: &[u32],
        starts: &[u32],
        spans: &[Span],
    ) -> Lookup {
        self.collect_expired();
        let planned = self.rules.planned;
        let endpoint = if planned {
            self.start_at(starts, history_len)
        } else {
            history_len
        };
        let rewind = if planned {
            self.start_at(starts, rewind_len.saturating_sub(self.rules.lookahead))
        } else {
            rewind_len.saturating_sub(self.rules.lookahead)
        };
        let plen = prompt.len();
        let lookahead = self.rules.lookahead as u64;
        let endpoint_bytes = if endpoint > 0
            && ((endpoint as usize) < plen
                || (self.rules.warm != Warm::Off && endpoint as usize == plen))
            && endpoint as u64 + lookahead <= plen as u64
        {
            self.bytes_at(endpoint)
        } else {
            0
        };
        let rewind_bytes = if rewind > 0
            && (rewind as usize) < plen
            && rewind as u64 + lookahead <= plen as u64
            && self.usable(rewind, starts)
        {
            self.bytes_at(rewind)
        } else {
            0
        };
        let priority_bytes = if endpoint_bytes <= self.budget {
            endpoint_bytes
        } else {
            0
        };
        self.active_rewind_at = if plen >= self.rules.min_prompt as usize
            && rewind_bytes > 0
            && rewind != endpoint
            && rewind_bytes <= self.budget.saturating_sub(priority_bytes)
        {
            rewind
        } else {
            0
        };
        if self.active_rewind_at > 0 {
            if let Some(at) = self.kept_near(prompt, starts, spans, self.active_rewind_at) {
                self.active_rewind_at = at; // a state kept under min_gap before it is the rewind state: no new copy
            }
        }
        let found = self.find(prompt, starts, spans);
        let recalled = self.recall(prompt, born, starts, spans, found);
        let e = if self.disk.is_some() {
            crate::rows_store::read::recall(self, prompt, born, starts, spans, recalled)
        } else {
            recalled
        };
        if e.is_none() {
            self.counts.misses += 1;
        }
        let from = match e {
            // SAFETY: `e` is a live entry pointer.
            Some(x) => unsafe { (*x).at },
            None => 0,
        };
        let prev: &[u32] = match e {
            // SAFETY: `e` is a live entry pointer.
            Some(x) => unsafe { &(*x).last },
            None => &[],
        };
        let marks = if self.active_rewind_at == 0 {
            let m = self.marks_rewind(prompt, from, history_len, 0, shared, starts, spans, prev);
            self.fitting(m)
        } else {
            let active = self.active_rewind_at;
            let m = self.marks_rewind(prompt, from, history_len, active, shared, starts, spans, prev);
            let m = self.fitting(m);
            self.fitting_rewind(m, endpoint, active, endpoint_bytes)
        };
        // the shared cuts this pass keeps, and a short prompt's mark inside a shared block: other conversations resume them
        for &w in shared {
            let at = if self.rules.planned {
                self.start_at(starts, w)
            } else {
                w
            };
            for &m in &marks {
                if m == at
                    || (m < at && !self.rules.planned && plen < self.rules.min_prompt as usize)
                {
                    let n = m as usize + self.rules.lookahead as usize;
                    self.note_shared(&prompt[..n]);
                }
            }
        }
        self.reserve(prompt, born, e, &marks, spans);
        if let Some(entry) = e {
            // SAFETY: `entry` is a live entry pointer.
            unsafe { (*entry).borrowers += 1 };
        }
        Lookup { entry: e, marks }
    }

    /// Room for every state the pass keeps, made before it: a peer that mirrors the keeps hears of these evictions with the request.
    fn reserve(
        &mut self,
        prompt: &[u32],
        born: u32,
        from: Option<*mut Entry>,
        marks: &[u32],
        spans: &[Span],
    ) {
        let mut need: u64 = 0;
        for &at in marks {
            let n = at as usize + self.rules.lookahead as usize;
            let mut exists = false;
            for i in 0..self.entries.len() {
                // SAFETY: entry pointers in `entries` are live.
                let e = unsafe { &*self.entries[i] };
                if !e.expired
                    && e.at == at
                    && e.tokens.len() == n
                    && n <= prompt.len()
                    && e.tokens[..] == prompt[..n]
                    && crate::cache_modes::equal(&e.decode_spans, spans, at)
                {
                    exists = true;
                    break;
                }
            }
            if !exists {
                need += self.bytes_at(at);
            }
        }
        while self.held.saturating_add(need) > self.budget {
            let Some(i) = self.victim_but(from, prompt, born) else {
                return;
            };
            self.remove(i);
            self.counts.evicted += 1;
        }
    }

    /// Every kept state goes after a weight change, and learned states on disk stop being read: old arithmetic.
    pub fn clear(&mut self) {
        for i in 0..self.entries.len() {
            // SAFETY: entry pointers in `entries` are live.
            unsafe { (*self.entries[i]).expired = true };
        }
        self.collect_expired();
        self.shared_keys.clear();
        self.imprint = None;
        self.disk = None;
        self.active_rewind_at = 0;
    }

    /// Forget a failed peer state matching the token prefix and canonical spans through at.
    pub fn forget(&mut self, prompt: &[u32], at: u32, spans: &[Span]) {
        for i in 0..self.entries.len() {
            // SAFETY: entry pointers in `entries` are live.
            let e = unsafe { &mut *self.entries[i] };
            if !e.expired
                && e.at == at
                && e.tokens.len() <= prompt.len()
                && e.tokens[..] == prompt[..e.tokens.len()]
                && crate::cache_modes::equal(&e.decode_spans, spans, at)
            {
                self.counts.failed += 1;
                e.expired = true;
                self.collect_expired();
                return;
            }
        }
    }

    fn shared_key(tokens: &[u32]) -> u64 {
        let mut h = crate::wyhash::Wyhash::init(0);
        for &t in tokens {
            h.update(&t.to_ne_bytes());
        }
        h.finalize()
    }

    fn note_shared(&mut self, tokens: &[u32]) {
        let k = Self::shared_key(tokens);
        if self.shared_keys.contains(&k) {
            return;
        }
        if self.shared_keys.len() == SHARED_KEYS {
            self.shared_keys.remove(0);
        }
        self.shared_keys.push(k);
    }

    /// The marks whose state the budget can hold (a new slice in `a`); the rest are refused now, so no pass, nor a peer, copies them.
    fn fitting(&mut self, marks: Vec<u32>) -> Vec<u32> {
        let mut out = Vec::with_capacity(marks.len());
        for at in marks {
            let bytes = self.bytes_at(at);
            if bytes <= self.budget {
                out.push(at);
            } else {
                self.counts.refused += 1;
                note(format_args!(
                    "kept nothing at {} tokens: {} MiB passes the {} MiB budget",
                    at,
                    bytes >> 20,
                    self.budget >> 20
                ));
            }
        }
        out
    }

    /// Fitted marks that the budget holds together: the history's first, then the rewind, then the rest in order.
    fn fitting_rewind(
        &mut self,
        marks: Vec<u32>,
        endpoint: u32,
        rewind: u32,
        endpoint_bytes: u64,
    ) -> Vec<u32> {
        let mut out = Vec::new();
        let mut used: u64 = 0;
        if endpoint_bytes <= self.budget && endpoint_bytes > 0 {
            used = endpoint_bytes;
            if marks.contains(&endpoint) {
                out.push(endpoint);
            }
        }
        if self.active_rewind_at == rewind && marks.contains(&rewind) {
            out.push(rewind);
        }
        if self.active_rewind_at == rewind {
            used += self.bytes_at(rewind);
        }
        for at in marks {
            if at == endpoint || at == rewind {
                continue;
            }
            let bytes = self.bytes_at(at);
            if bytes <= self.budget.saturating_sub(used) {
                out.push(at);
                used += bytes;
            }
        }
        out.sort_unstable();
        out
    }

    /// A looked-up entry's restore went through (it is now the prompt's), or failed (dropped: the pass ran from 0).
    pub fn resumed(&mut self, e: *mut Entry, prompt: &[u32], ok: bool) {
        if !self.entries.iter().any(|&p| p == e) {
            return;
        }
        if !ok {
            self.counts.failed += 1;
            // SAFETY: `e` is a live entry pointer.
            unsafe { (*e).expired = true };
            self.release(e);
            return;
        }
        self.clock += 1;
        let extended = crate::prompt_cache_policy::extended(self, e as *const Entry);
        // SAFETY: `e` is a live entry pointer.
        let ent = unsafe { &mut *e };
        ent.used = self.clock;
        ent.branched = ent.branched || extended; // a turn several continuations share (a re-sent, edited or forked one)
        self.counts.hits += 1;
        ent.last = prompt.to_vec();
        self.release(e);
    }

    /// Where a pass from `from` keeps states: the history, then min_gap apart the stable prefix and shared blocks.
    pub fn marks(
        &self,
        prompt: &[u32],
        from: u32,
        history_len: u32,
        shared: &[u32],
        starts: &[u32],
        previous: &[u32],
    ) -> Vec<u32> {
        self.marks_rewind(prompt, from, history_len, 0, shared, starts, &[], previous)
    }

    /// `marks` with the active rewind second: kept however near the other marks, never at or before the resume point.
    fn marks_rewind(
        &self,
        prompt: &[u32],
        from: u32,
        history_len: u32,
        rewind: u32,
        shared: &[u32],
        starts: &[u32],
        spans: &[Span],
        previous: &[u32],
    ) -> Vec<u32> {
        // the history's mark only, where the pass cuts a chunk anyway
        let short = !self.rules.planned && prompt.len() < self.rules.min_prompt as usize;
        if short && self.rules.chunk == 0 {
            return Vec::new();
        }
        let mut out: Vec<u32> = Vec::new();
        let mut want: Vec<u32> = Vec::new();
        // a warm pass (its history the whole prompt) keeps where a state can be keyed, its lookahead before the end
        let warm_pass = self.rules.warm != Warm::Off
            && history_len as usize == prompt.len()
            && self.rules.lookahead > 0;
        let history: u32 = if warm_pass {
            prompt
                .len()
                .saturating_sub(self.rules.lookahead as usize) as u32
        } else {
            history_len
        };
        want.push(if short {
            crate::prompt_cuts::chunk_end(
                self.rules.chunk,
                from,
                history,
                prompt.len(),
                starts,
                spans,
            )
        } else {
            history
        });
        if rewind > 0 && self.active_rewind_at == rewind {
            want.push(rewind);
        }
        if !previous.is_empty() && !short {
            let stable = previous
                .iter()
                .zip(prompt.iter())
                .position(|(a, b)| a != b)
                .unwrap_or(previous.len().min(prompt.len()));
            if stable > 0
                && stable < history_len as usize
                && stable >= history_len as usize / 2
            {
                want.push(stable as u32);
            }
        }
        if !short {
            want.extend_from_slice(shared);
        }
        for (k, &w) in want.iter().enumerate() {
            let at = if self.rules.planned {
                self.start_at(starts, w)
            } else {
                w
            };
            if at <= from
                || at as u64 + self.rules.lookahead as u64 > prompt.len() as u64
                || at as usize >= prompt.len()
                || !self.usable(at, starts)
            {
                continue;
            }
            let is_rewind = rewind > 0 && k == 1 && at == rewind;
            if !is_rewind
                && !(k == 0 && warm_pass)
                && at - from < self.rules.min_gap
                && (k > 0 || (from > 0 && self.rules.warm == Warm::On))
            {
                continue; // near the resume point
            }
            if k > 0 && !is_rewind {
                // the history's mark always (warm families: away from the resume point); the others away from it and each other
                let near = out.iter().any(|&o| o.abs_diff(at) < self.rules.min_gap);
                if near {
                    continue;
                }
            }
            if !out.contains(&at) {
                out.push(at);
            }
        }
        out.sort_unstable();
        out
    }

    /// Keep the state at `at` with its span prefix, evicting within the budget; `starts` are a learned cut's chunks.
    pub fn keep(
        &mut self,
        prompt: &[u32],
        at: u32,
        owner: Option<*mut c_void>,
        starts: &[u32],
        spans: &[Span],
    ) -> bool {
        self.keep_born(prompt, prompt.len() as u32, at, owner, starts, spans)
    }

    /// `keep` as a prompt of `born` tokens: a reply's end and its warm pass supersede none of their request's states.
    pub fn keep_born(
        &mut self,
        prompt: &[u32],
        born: u32,
        at: u32,
        owner: Option<*mut c_void>,
        starts: &[u32],
        spans: &[Span],
    ) -> bool {
        self.collect_expired();
        let n = at as usize + self.rules.lookahead as usize;
        if at == 0 || n > prompt.len() {
            return false;
        }
        self.clock += 1;
        let shared = self.shared_keys.contains(&Self::shared_key(&prompt[..n]));
        for i in 0..self.entries.len() {
            let ep = self.entries[i];
            // SAFETY: entry pointers in `entries` are live.
            let e = unsafe { &mut *ep };
            if !e.expired
                && e.at == at
                && e.tokens[..] == prompt[..n]
                && crate::cache_modes::equal(&e.decode_spans, spans, at)
            {
                e.used = self.clock; // the same state again: no copy
                e.shared = e.shared || shared;
                if shared {
                    crate::prompt_learn::learn(self, ep as *const Entry, starts);
                }
                return true;
            }
        }
        let decoded = crate::cache_modes::prefix(spans, at);
        let bytes = self.bytes_at(at);
        if bytes > self.budget {
            self.counts.refused += 1;
            note(format_args!(
                "kept nothing at {} tokens: {} MiB passes the {} MiB budget",
                at,
                bytes >> 20,
                self.budget >> 20
            ));
            return false;
        }
        while !self.entries.is_empty() {
            // room: spare storage this save can take, else new storage inside the budget
            if let Some(f) = self.vt().reuses {
                if f(self.family.ptr, at) {
                    break;
                }
            }
            let free_ = self.spare();
            if self.held.saturating_add(free_).saturating_add(bytes) <= self.budget {
                break;
            }
            if free_ > 0 {
                if let Some(f) = self.vt().trim {
                    // spare that cannot take this state goes before any state
                    f(
                        self.family.ptr,
                        self.budget
                            .saturating_sub(self.held)
                            .saturating_sub(bytes),
                    );
                }
                if self.spare() < free_ {
                    continue;
                }
            }
            // its storage may come back spare and take this state
            let Some(i) = self.victim_but(None, prompt, born) else {
                return self.fail(at, &"CacheBorrowed");
            };
            self.remove(i);
            self.counts.evicted += 1;
        }
        if self.entries.is_empty() {
            if let Some(f) = self.vt().trim {
                f(self.family.ptr, self.budget.saturating_sub(bytes));
            }
        }
        let tokens = prompt[..n].to_vec();
        let last = prompt.to_vec();
        let save = self.vt().save.expect("prompt cache family save callback");
        let saved = match save(self.family.ptr, owner, at) {
            Ok(saved) => saved,
            Err(err) => return self.fail(at, &err),
        };
        let charged = match self.vt().charged {
            Some(f) => f(self.family.ptr, saved),
            None => bytes,
        };
        let e = Box::new(Entry {
            tokens,
            decode_spans: decoded,
            at,
            saved,
            bytes: charged,
            born,
            used: self.clock,
            last,
            shared,
            branched: false,
            expired: false,
            borrowers: 0,
        });
        let ep = Box::into_raw(e);
        self.entries.push(ep);
        self.held += charged;
        self.counts.kept += 1;
        if shared {
            crate::prompt_learn::learn(self, ep as *const Entry, starts);
        }
        if let Some(r) = self.disk {
            // SAFETY: `ep` is a live entry pointer and `r` is a live rows store.
            let entry = unsafe { &*ep };
            crate::rows_store::write::queued(unsafe { &mut *r }, entry, starts);
        }
        if let Some(f) = self.vt().trim {
            // spare storage only inside what the budget leaves
            f(self.family.ptr, self.budget.saturating_sub(self.held));
        }
        true
    }

    /// A learned state on disk longer than `have`, read back as a shared entry; else `have` (none, or reading failed).
    fn recall(
        &mut self,
        prompt: &[u32],
        born: u32,
        starts: &[u32],
        spans: &[Span],
        have: Option<*mut Entry>,
    ) -> Option<*mut Entry> {
        let Some(im_ptr) = self.imprint else {
            return have;
        };
        let Some(read) = self.vt().read else {
            return have;
        };
        let planned = self.rules.planned;
        let longer_than = match have {
            // SAFETY: `have` is a live entry pointer.
            Some(e) => unsafe { (*e).at },
            None => 0,
        };
        // SAFETY: `im_ptr` is a live imprint pointer owned by the store.
        let im = unsafe { &mut *im_ptr };
        let (m_at, m_key, m_tokens) = {
            let Some(m) = im.best(prompt, starts, planned, longer_than) else {
                return have;
            };
            (m.at, m.key, m.tokens.clone())
        };
        // the request decodes rows the learned prompt pass prefilled
        if !crate::cache_modes::equal(&[], spans, m_at) {
            return have;
        }
        let bytes = self.bytes_at(m_at);
        while bytes <= self.budget
            && self.held.saturating_add(self.spare()).saturating_add(bytes) > self.budget
        {
            let Some(i) = self.victim_but(have, prompt, born) else {
                return have;
            };
            self.remove(i);
            self.counts.evicted += 1;
        }
        if bytes > self.budget {
            return have;
        }
        let saved = match read(self.family.ptr, &im.dir, m_key, m_at) {
            Ok(saved) => saved,
            Err(err) => {
                note(format_args!(
                    "reading the learned {} tokens failed ({}); forgotten, a later pass learns them again",
                    m_at, err
                ));
                crate::prompt_learn::unlearn(self, im, m_key);
                return have;
            }
        };
        im.touch(m_key);
        let e = Box::new(Entry {
            tokens: m_tokens,
            decode_spans: Vec::new(),
            at: m_at,
            saved,
            bytes,
            born,
            used: self.clock,
            last: prompt.to_vec(),
            shared: true,
            branched: false,
            expired: false,
            borrowers: 0,
        });
        let ep = Box::into_raw(e);
        self.entries.push(ep);
        self.held += bytes;
        if !cfg!(test) {
            eprintln!("prompt cache: read {} learned tokens from disk", m_at);
        }
        Some(ep)
    }

    /// One log line after a prompt pass: where it resumed, how many states it kept, and what the store holds.
    pub fn report(&self, prompt: usize, from: u32, kept: u64) {
        if cfg!(test) {
            return;
        }
        eprintln!(
            "prompt cache: {} tokens, resumed at {}, kept {}; {} states, {} MiB and {} MiB spare of {} MiB (hits {}, misses {}, evicted {}, refused {}, failed {})",
            prompt,
            from,
            kept,
            self.entries.len(),
            self.held >> 20,
            self.spare() >> 20,
            self.budget >> 20,
            self.counts.hits,
            self.counts.misses,
            self.counts.evicted,
            self.counts.refused,
            self.counts.failed
        );
    }

    fn fail<E: std::fmt::Display>(&mut self, at: u32, err: &E) -> bool {
        self.counts.failed += 1;
        note(format_args!(
            "keeping {} tokens failed ({}); a later turn prefills them",
            at, err
        ));
        false
    }

    /// The entry to free first, never `skip`: a superseded one, no branch point, oldest; else the oldest, rewind last.
    pub fn victim_but(
        &self,
        skip: Option<*mut Entry>,
        prompt: &[u32],
        born: u32,
    ) -> Option<usize> {
        crate::prompt_cache_policy::victim_but(self, skip, prompt, born)
    }
}

/// A line on the engine's log; tests stay quiet (the build runner fails a test that writes to stderr).
pub fn note(args: std::fmt::Arguments<'_>) {
    if cfg!(test) {
        return;
    }
    eprintln!("prompt cache: {}", args);
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    struct Family {
        per_token: u64,
        spare: Cell<u64>,
        resumes: Cell<bool>,
        live: Cell<bool>,
        restore_fail: Cell<bool>,
        saves: Cell<u32>,
        restores: Cell<u32>,
        drops: Cell<u32>,
    }

    impl Family {
        fn new(per_token: u64) -> Self {
            Self {
                per_token,
                spare: Cell::new(0),
                resumes: Cell::new(true),
                live: Cell::new(true),
                restore_fail: Cell::new(false),
                saves: Cell::new(0),
                restores: Cell::new(0),
                drops: Cell::new(0),
            }
        }
    }

    fn fam(ptr: *mut c_void) -> &'static Family {
        // SAFETY: tests pass a pointer to a live `Family` for the store's lifetime.
        unsafe { &*(ptr as *const Family) }
    }

    fn family_bytes(ptr: *mut c_void, at: u32) -> u64 {
        fam(ptr).per_token * at as u64
    }

    fn family_save(
        ptr: *mut c_void,
        _owner: Option<*mut c_void>,
        at: u32,
    ) -> Result<Saved, BoxError> {
        let f = fam(ptr);
        f.saves.set(f.saves.get() + 1);
        Ok(Box::into_raw(Box::new(at)) as Saved)
    }

    fn family_restore(
        ptr: *mut c_void,
        _owner: Option<*mut c_void>,
        saved: Saved,
    ) -> Result<(), BoxError> {
        let f = fam(ptr);
        f.restores.set(f.restores.get() + 1);
        if saved.is_null() {
            return Err("null saved state".into());
        }
        if f.restore_fail.get() {
            return Err("restore refused".into());
        }
        Ok(())
    }

    fn family_drop(ptr: *mut c_void, saved: Saved) {
        let f = fam(ptr);
        f.drops.set(f.drops.get() + 1);
        if !saved.is_null() {
            // SAFETY: `saved` was allocated by `family_save` as `Box<u32>`.
            unsafe { drop(Box::from_raw(saved as *mut u32)) };
        }
    }

    fn family_spare(ptr: *mut c_void) -> u64 {
        fam(ptr).spare.get()
    }

    fn family_trim(ptr: *mut c_void, room: u64) {
        let f = fam(ptr);
        if f.spare.get() > room {
            f.spare.set(room);
        }
    }

    fn family_resumes(ptr: *mut c_void, _saved: Saved, _len: u32) -> bool {
        fam(ptr).resumes.get()
    }

    fn family_live(ptr: *mut c_void, _saved: Saved) -> bool {
        fam(ptr).live.get()
    }

    fn base_vtable() -> VTable {
        VTable {
            bytes: Some(family_bytes),
            save: Some(family_save),
            restore: Some(family_restore),
            drop: Some(family_drop),
            resumes: Some(family_resumes),
            live: Some(family_live),
            spare: Some(family_spare),
            trim: Some(family_trim),
            ..Default::default()
        }
    }

    fn make_store(family: &mut Family, rules: Rules, budget: u64, vtable: &VTable) -> Store {
        Store::init(
            Snapshots {
                ptr: family as *mut Family as *mut c_void,
                vtable: vtable as *const VTable,
            },
            rules,
            budget,
        )
    }

    fn test_rules() -> Rules {
        Rules {
            min_gap: 4,
            min_prompt: 8,
            chunk: 0,
            ..Rules::default()
        }
    }

    #[test]
    fn keep_lookup_and_resume() {
        let mut family = Family::new(10);
        let vtable = base_vtable();
        let mut store = make_store(&mut family, test_rules(), 10_000, &vtable);
        let prompt = [1u32, 2, 3, 4, 5, 6];
        assert!(store.keep(&prompt, 3, None, &[], &[]));
        assert_eq!(store.entries.len(), 1);
        assert_eq!(store.counts.kept, 1);
        assert_eq!(store.held, 30);
        let entry = store.entries[0];
        // SAFETY: entry pointers in `entries` are live.
        assert_eq!(unsafe { (*entry).at }, 3);
        assert_eq!(unsafe { (*entry).tokens.as_slice() }, &prompt[..3]);

        let l = store.lookup(&prompt, prompt.len() as u32, &[], &[], &[]);
        assert_eq!(l.entry, Some(entry));
        assert_eq!(unsafe { (*entry).borrowers }, 1);
        assert!(l.marks.is_empty());
        store.resumed(entry, &prompt, true);
        assert_eq!(unsafe { (*entry).borrowers }, 0);
        assert_eq!(store.counts.hits, 1);
        assert_eq!(unsafe { (*entry).last.as_slice() }, &prompt[..]);
        assert_eq!(unsafe { (*entry).used }, 2);

        let miss = [1u32, 2, 9, 4];
        let l = store.lookup(&miss, miss.len() as u32, &[], &[], &[]);
        assert!(l.entry.is_none());
        assert_eq!(store.counts.misses, 1);

        store.deinit();
        assert_eq!(family.saves.get(), 1);
        assert_eq!(family.drops.get(), 1);
    }

    #[test]
    fn marks_history_and_shared_gap() {
        let mut family = Family::new(1);
        let vtable = base_vtable();
        let prompt: Vec<u32> = (0..20).collect();

        let r = Rules {
            min_gap: 4,
            min_prompt: 8,
            chunk: 0,
            ..Rules::default()
        };
        let store = make_store(&mut family, r, 1000, &vtable);
        let marks = store.marks(&prompt, 0, 10, &[2, 6, 14], &[], &[]);
        assert_eq!(marks, vec![6, 10, 14]);

        // short prompt keeps only the chunk end when chunk > 0
        let r2 = Rules {
            min_gap: 4,
            min_prompt: 30,
            chunk: 4,
            ..Rules::default()
        };
        let store2 = make_store(&mut family, r2, 1000, &vtable);
        assert_eq!(store2.marks(&prompt, 0, 10, &[6], &[], &[]), vec![8]);

        // chunk 0 and short prompt: none
        let r3 = Rules {
            min_gap: 4,
            min_prompt: 30,
            chunk: 0,
            ..Rules::default()
        };
        let store3 = make_store(&mut family, r3, 1000, &vtable);
        assert!(store3.marks(&prompt, 0, 10, &[6], &[], &[]).is_empty());
    }

    #[test]
    fn eviction_oldest_within_budget() {
        let mut family = Family::new(10);
        let vtable = base_vtable();
        let r = Rules {
            min_gap: 4,
            min_prompt: 0,
            chunk: 0,
            ..Rules::default()
        };
        let mut store = make_store(&mut family, r, 100, &vtable);
        let prompt: Vec<u32> = (0..10).collect();
        assert!(store.keep(&prompt, 2, None, &[], &[]));
        assert!(store.keep(&prompt, 4, None, &[], &[]));
        assert!(store.keep(&prompt, 6, None, &[], &[]));
        assert_eq!(store.counts.evicted, 1);
        assert_eq!(store.counts.kept, 3);
        assert_eq!(store.entries.len(), 2);
        assert_eq!(store.held, 100);
        let ats: Vec<u32> = store
            .entries
            .iter()
            .map(|&e| unsafe { (*e).at })
            .collect();
        assert_eq!(ats, vec![4, 6]);
        store.deinit();
        assert_eq!(family.drops.get(), 3);
    }

    #[test]
    fn expired_waits_for_borrow_release() {
        let mut family = Family::new(10);
        let vtable = base_vtable();
        let mut store = make_store(&mut family, test_rules(), 10_000, &vtable);
        let prompt = [1u32, 2, 3, 4, 5, 6];
        assert!(store.keep(&prompt, 3, None, &[], &[]));
        let entry = store.entries[0];
        let saved = unsafe { (*entry).saved };

        let l = store.lookup(&prompt, prompt.len() as u32, &[], &[], &[]);
        assert_eq!(l.entry, Some(entry));

        store.expired(saved);
        assert_eq!(store.counts.evicted, 1);
        assert!(unsafe { (*entry).expired });
        assert_eq!(store.entries.len(), 1);
        assert!(store.find(&prompt, &[], &[]).is_none());

        store.collect_expired();
        assert_eq!(store.entries.len(), 1); // the borrower still holds it
        store.release(entry);
        assert_eq!(store.entries.len(), 0);
        assert_eq!(family.drops.get(), 1);
    }

    #[test]
    fn failed_resume_expires_and_frees() {
        let mut family = Family::new(10);
        let vtable = base_vtable();
        let mut store = make_store(&mut family, test_rules(), 10_000, &vtable);
        let prompt = [1u32, 2, 3, 4, 5, 6];
        assert!(store.keep(&prompt, 3, None, &[], &[]));
        let l = store.lookup(&prompt, prompt.len() as u32, &[], &[], &[]);
        let entry = l.entry.unwrap();
        store.resumed(entry, &prompt, false);
        assert_eq!(store.counts.failed, 1);
        assert_eq!(store.entries.len(), 0);
        assert_eq!(family.drops.get(), 1);
    }

    #[test]
    fn begin_restores_and_reports_plan() {
        let mut family = Family::new(10);
        let vtable = base_vtable();
        let mut store = make_store(&mut family, test_rules(), 10_000, &vtable);
        let prompt = [1u32, 2, 3, 4, 5, 6];
        assert!(store.keep(&prompt, 3, None, &[], &[]));
        let plan = store.begin(&prompt, prompt.len() as u32, &[], &[], None, &[]);
        assert_eq!(plan.from, 3);
        assert!(plan.marks.is_empty());
        assert_eq!(family.restores.get(), 1);
        assert_eq!(store.counts.hits, 1);
        assert_eq!(store.entries.len(), 1);
        assert_eq!(unsafe { (*store.entries[0]).borrowers }, 0);

        assert!(store.keep(&prompt, 4, None, &[], &[]));
        family.restore_fail.set(true);
        let plan = store.begin(&prompt, prompt.len() as u32, &[], &[], None, &[]);
        assert_eq!(plan.from, 0);
        assert_eq!(store.counts.failed, 1);
        assert_eq!(family.restores.get(), 2);
    }

    #[test]
    fn shared_cut_marks_mark_kept_entry_shared() {
        let mut family = Family::new(10);
        let vtable = base_vtable();
        let r = Rules {
            min_gap: 1,
            min_prompt: 0,
            chunk: 0,
            ..Rules::default()
        };
        let mut store = make_store(&mut family, r, 10_000, &vtable);
        let prompt: Vec<u32> = (0..10).collect();
        let l = store.lookup_rewind(&prompt, 10, 8, 0, &[4], &[], &[]);
        assert!(l.entry.is_none());
        assert_eq!(l.marks, vec![4, 8]);
        assert_eq!(store.shared_keys.len(), 1);
        assert!(store.keep(&prompt, 4, None, &[], &[]));
        assert!(unsafe { (*store.entries[0]).shared });
    }

    struct Always(bool);

    impl Fits for Always {
        fn fits(&self) -> bool {
            self.0
        }
    }

    #[test]
    fn give_back_evicts_until_fits_or_fails() {
        let mut family = Family::new(10);
        let vtable = base_vtable();
        let r = Rules {
            min_gap: 4,
            min_prompt: 0,
            chunk: 0,
            ..Rules::default()
        };
        let mut store = make_store(&mut family, r, 100, &vtable);
        let prompt: Vec<u32> = (0..10).collect();
        assert!(store.keep(&prompt, 2, None, &[], &[]));
        assert!(store.keep(&prompt, 4, None, &[], &[]));
        assert_eq!(store.entries.len(), 2);

        assert!(store.give_back(None, &prompt, &Always(true)));
        assert_eq!(store.entries.len(), 2);
        assert!(!store.give_back(None, &prompt, &Always(false)));
        assert!(store.entries.is_empty());
        assert_eq!(store.counts.evicted, 2);
    }
}
