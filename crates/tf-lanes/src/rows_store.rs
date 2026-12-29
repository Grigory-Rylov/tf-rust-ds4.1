//! Conversation states on disk (--learn-conversations): rows in blocks states share, each state's own parts in a file.
//!
//! Port of `ref/rows_store.zig`.

use std::collections::HashMap;
use std::ffi::c_void;
use std::fmt;
use std::fs::OpenOptions;
use std::io::Write;
use std::os::unix::fs::{DirBuilderExt, FileExt, OpenOptionsExt};
use std::path::Path;

use crate::backend::BoxError;
use crate::cache_modes::Span;
use crate::learned_disk::Admission;
use crate::learned_dirs;
use crate::prompt_cache as pc;
use crate::wyhash::Wyhash;

pub use crate::rows_chain as chain;
pub use crate::rows_file as file;
pub use crate::rows_image as image;
pub use crate::rows_read as read;
pub use crate::rows_write as write;

#[cfg(target_os = "macos")]
const O_NOFOLLOW: i32 = 0x100;
#[cfg(not(target_os = "macos"))]
const O_NOFOLLOW: i32 = 0o400000;

/// The errors the rows store and its files return (Zig's ad-hoc error tags).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RowsError {
    RowsUnsupported,
    RowsLayout,
    RowsRead,
    RowsWrite,
    RowsDir,
    RowsMissing,
    RowsHash,
    RowsStage,
    NotWhole,
    DailyBudgetSpent,
    OverCap,
    UnderFreeDiskFloor,
    PooledRing,
    TooManyGroups,
    ImageDiffers,
    Callback(String),
}

impl fmt::Display for RowsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RowsError::RowsUnsupported => f.write_str("rows unsupported"),
            RowsError::RowsLayout => f.write_str("rows layout"),
            RowsError::RowsRead => f.write_str("rows read"),
            RowsError::RowsWrite => f.write_str("rows write"),
            RowsError::RowsDir => f.write_str("rows dir"),
            RowsError::RowsMissing => f.write_str("rows missing"),
            RowsError::RowsHash => f.write_str("rows hash"),
            RowsError::RowsStage => f.write_str("rows stage"),
            RowsError::NotWhole => f.write_str("not whole"),
            RowsError::DailyBudgetSpent => f.write_str("daily budget spent"),
            RowsError::OverCap => f.write_str("over cap"),
            RowsError::UnderFreeDiskFloor => f.write_str("under free disk floor"),
            RowsError::PooledRing => f.write_str("pooled ring"),
            RowsError::TooManyGroups => f.write_str("too many groups"),
            RowsError::ImageDiffers => f.write_str("image differs"),
            RowsError::Callback(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for RowsError {}

impl From<BoxError> for RowsError {
    fn from(err: BoxError) -> Self {
        RowsError::Callback(err.to_string())
    }
}

/// Tokens a block holds: 256 rows of every row part (the 27B's keys and values: 16 MiB).
#[allow(non_upper_case_globals)]
pub const block_tokens: u32 = 256;

/// What a family gives the store: its kept states' image as parts, and copies out of and into kept states.
pub struct Image {
    /// A state's image at `at`, its parts in order, appended to `out`.
    pub parts: fn(*mut c_void, u32, &mut Vec<image::Part>) -> Result<(), BoxError>,
    /// Copy `ranges` of `saved`'s image into `out`, back to back.
    pub gather: fn(*mut c_void, pc::Saved, &[image::Range], &mut [u8]) -> Result<(), BoxError>,
    /// A new kept state of `at` tokens, its image filled by `scatter` and then restored as any other.
    pub blank: fn(*mut c_void, u32) -> Result<pc::Saved, BoxError>,
    /// Copy `in`, back to back, into `ranges` of `saved`'s image.
    pub scatter: fn(*mut c_void, pc::Saved, &[image::Range], &[u8]) -> Result<(), BoxError>,
    /// Whether `saved`'s image can still be read whole (None: always).
    pub whole: Option<fn(*mut c_void, pc::Saved) -> bool>,
}

/// A state on disk: its name and position, what it read, its file's bytes and its blocks' (each counted whole).
#[derive(Clone, Debug)]
pub struct State {
    pub name: chain::Name,
    pub at: u32,
    pub tokens: Vec<u32>, // position plus lookahead
    pub spans: Vec<Span>, // decoded spans through `at`
    pub starts: Vec<u32>, // a planned family's chunk starts below `at`
    pub own: u64,
    pub rows: u64,
    pub used: u64,
    pub shared: bool,
}

/// A block file's bytes, and how many states name it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Block {
    pub bytes: u64,
    pub refs: u32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub written: u64,
    pub read: u64,
    pub reads: u64,
    pub writes: u64,
    pub skipped: u64,
    pub failed: u64,
    pub evicted: u64,
    pub verified: u64,
    pub differed: u64,
}

/// The store's configuration for one family identity.
#[derive(Clone, Copy, Debug)]
pub struct Options<'a> {
    pub root: &'a str,
    /// The family's identity (weights, arithmetic, build); the store's directory is its own hash of it.
    pub identity: u64,
    /// --learn-gib: bytes under the root, every identity together.
    pub cap: u64,
    /// --learn-min-free-gib.
    pub floor: u64,
    /// --learn-daily-gib: bytes written a day under the root.
    pub daily: u64,
    pub lookahead: u32,
    pub planned: bool,
    /// TF_IMPRINT_VERIFY=1: each state written is read back and compared with the RAM state.
    pub verify: bool,
}

pub struct Rows {
    pub family: pc::Snapshots, // the kept states' family (its drop frees a state read back that failed)
    pub img: *const Image,
    pub root: String,
    pub dir: String,
    pub keying: chain::Keying,
    pub cap: u64,
    pub daily: u64,
    pub admission: Admission,
    pub states: Vec<State>,
    pub blocks: HashMap<chain::Stem, Block>,
    /// Kept states waiting to be written, newest last (written first).
    pub queue: Vec<write::Queued>,
    /// The state being written, a block a step.
    pub job: Option<*mut write::Job>,
    pub stage: file::Stage,
    pub clock: u64,
    /// Bytes a second, measured as states are read.
    pub read_rate: f64,
    /// The family's prompt tokens a second (0: none measured yet).
    pub prefill_rate: f64,
    pub counts: Counts,
    /// Bytes written since the last report line.
    pub turn: u64,
    /// TF_IMPRINT_VERIFY=1: each state written is read back and compared with the RAM state.
    pub verify: bool,
}

impl Rows {
    /// The store under `o.root` for `o.identity` (made 0700 when missing); its files are read, unreferenced blocks go.
    pub fn open(family: pc::Snapshots, o: Options<'_>) -> Result<*mut Rows, RowsError> {
        let verify = o.verify;
        let mut r = Box::new(Self::init(family, o)?);
        make_path(&r.dir)?;
        r.scan()?;
        r.settle();
        r.stamp();
        r.verify = verify;
        Ok(Box::into_raw(r))
    }

    fn init(family: pc::Snapshots, o: Options<'_>) -> Result<Rows, RowsError> {
        // SAFETY: `family.vtable` points at a valid family vtable for the store's lifetime.
        let img = unsafe { (*family.vtable).rows }.ok_or(RowsError::RowsUnsupported)?;
        let mut h = Wyhash::init(0x726f7773);
        h.update(&o.identity.to_ne_bytes());
        let id = h.finalize();
        let root = o.root.to_string();
        let dir = format!("{}/{:016x}", o.root, id);
        Ok(Rows {
            family,
            img,
            root,
            dir,
            keying: chain::Keying {
                identity: id,
                block: block_tokens,
                lookahead: o.lookahead,
                planned: o.planned,
            },
            cap: o.cap,
            daily: o.daily,
            admission: Admission {
                floor: o.floor,
                ..Default::default()
            },
            states: Vec::new(),
            blocks: HashMap::new(),
            queue: Vec::new(),
            job: None,
            stage: file::Stage::default(),
            clock: 0,
            read_rate: 2e9,
            prefill_rate: 0.0,
            counts: Counts::default(),
            turn: 0,
            verify: false,
        })
    }

    /// Frees the store and everything it holds (its files stay on disk).
    pub fn deinit(r: *mut Rows) {
        // SAFETY: `r` came from `Box::into_raw` in `Rows::open` and is deinitialized once.
        let mut b = unsafe { Box::from_raw(r) };
        if let Some(j) = b.job.take() {
            write::abort(&mut b, j);
        }
    }

    /// A staging buffer of at least `bytes` (kept between steps).
    pub fn staged(&mut self, bytes: u64) -> Result<*mut u8, RowsError> {
        if self.stage.cap() as u64 >= bytes {
            return Ok(self.stage.ptr());
        }
        self.stage = file::stage(bytes)?;
        Ok(self.stage.ptr())
    }

    /// A prompt pass of `tokens` in `ns` moves the rate a disk read is weighed against (under 1,024 tokens: none).
    pub fn prefilled(&mut self, tokens: usize, ns: i64) {
        if tokens < 1024 || ns <= 0 {
            return;
        }
        let rate = tokens as f64 / (ns as f64 / 1e9);
        self.prefill_rate = if self.prefill_rate > 0.0 {
            0.5 * self.prefill_rate + 0.5 * rate
        } else {
            rate
        };
    }

    /// Every byte the store holds: its states' files and its blocks.
    pub fn held(&self) -> u64 {
        let mut n: u64 = 0;
        for s in &self.states {
            n += s.own;
        }
        for b in self.blocks.values() {
            n += b.bytes;
        }
        n
    }

    /// A state's image parts at `at`, from its family (a's memory).
    pub fn parts(&self, at: u32) -> Result<Vec<image::Part>, RowsError> {
        // SAFETY: `self.img` is a valid family image vtable for the store's lifetime.
        let img = unsafe { &*self.img };
        let mut list = Vec::new();
        (img.parts)(self.family.ptr, at, &mut list).map_err(RowsError::from)?;
        if !image::valid(&list, at, self.keying.block) {
            return Err(RowsError::RowsLayout);
        }
        Ok(list)
    }

    /// A state's whole blocks (names, groups, bytes), in `out`.
    pub fn wants_of(&self, s: &State, out: &mut Vec<write::Want>) -> Result<(), RowsError> {
        let ps = self.parts(s.at)?;
        self.block_names(&ps, &s.tokens, &s.spans, &s.starts, s.at, out)
    }

    pub fn find(&self, name: &chain::Name) -> Option<usize> {
        self.states.iter().position(|s| &s.name == name)
    }

    /// The names of a state's whole blocks, every group, in `out`.
    pub fn block_names(
        &self,
        layout: &[image::Part],
        tokens: &[u32],
        spans: &[Span],
        starts: &[u32],
        at: u32,
        out: &mut Vec<write::Want>,
    ) -> Result<(), RowsError> {
        let mut gbuf = [0u32; 8];
        let ng = image::groups(layout, &mut gbuf)?;
        for &g in &gbuf[..ng] {
            let w = image::whole_blocks(at, self.keying.block, g);
            if w.end == 0 {
                continue;
            }
            let mut names = vec![[0u8; 32]; w.end as usize];
            let planned_starts = with_at(starts, at, self.keying.planned);
            chain::blocks(
                self.keying,
                tokens,
                spans,
                &planned_starts,
                at,
                g,
                w.end,
                &mut names,
            );
            let bytes =
                image::block_bytes(layout, self.keying.block, g) + std::mem::size_of::<file::Trailer>() as u64;
            for k in w.first..w.end {
                out.push(write::Want {
                    name: names[k as usize],
                    window: g,
                    k,
                    bytes,
                });
            }
        }
        Ok(())
    }

    /// A state's block names named again, each block's refs moved by `delta`.
    pub fn ref_wants(&mut self, wants: &[write::Want], delta: i32) {
        for w in wants {
            if let Some(b) = self.blocks.get_mut(&chain::stem(w.name)) {
                if delta > 0 {
                    b.refs += 1;
                } else {
                    b.refs = b.refs.saturating_sub(1);
                }
            }
        }
    }

    /// State `i` forgotten: its file, and every block no other state names.
    pub fn remove(&mut self, i: usize) {
        let s = self.states.remove(i);
        unlink_name(&self.dir, &s.name, ".st");
        let mut wants: Vec<write::Want> = Vec::new();
        let _ = self.wants_of(&s, &mut wants);
        self.ref_wants(&wants, -1);
        self.collect();
    }

    /// Blocks no state names are deleted (a write that lost its entry, or the last state that named them).
    pub fn collect(&mut self) {
        let mut gone: Vec<chain::Stem> = Vec::new();
        for (stem, b) in &self.blocks {
            if b.refs == 0 && !write::wanted(self, *stem) {
                gone.push(*stem);
            }
        }
        for n in gone {
            unlink_name(&self.dir, &n, ".blk");
            self.blocks.remove(&n);
        }
    }

    /// The disk state reaching furthest into `prompt` past `longer_than`: its tokens a prefix, spans and starts equal.
    pub fn best(
        &self,
        prompt: &[u32],
        starts: &[u32],
        spans: &[Span],
        longer_than: u32,
    ) -> Option<usize> {
        let mut out: Option<usize> = None;
        for (i, s) in self.states.iter().enumerate() {
            if s.at <= longer_than || s.tokens.len() > prompt.len() || s.at as usize >= prompt.len() {
                continue;
            }
            if let Some(o) = out {
                if s.at <= self.states[o].at {
                    continue;
                }
            }
            if prompt[..s.tokens.len()] != s.tokens[..]
                || !crate::cache_modes::equal(&s.spans, spans, s.at)
            {
                continue;
            }
            if self.keying.planned && !same_below(starts, &s.starts, s.at) {
                continue;
            }
            out = Some(i);
        }
        out
    }

    /// State `i` was used now: the newest for eviction.
    pub fn touch(&mut self, i: usize) {
        self.clock += 1;
        self.states[i].used = self.clock;
    }

    /// Room for `bytes` more under the cap: other identities first (least recently opened), then this one's by value.
    pub fn room(&mut self, bytes: u64) -> bool {
        let others = match learned_dirs::total_others(&self.root, &self.dir) {
            Ok(n) => n,
            Err(_) => return false,
        };
        let mut over = (others.saturating_add(self.held()).saturating_add(bytes))
            .saturating_sub(self.cap);
        if over == 0 {
            return true;
        }
        let mut olds: Vec<(u64, u64)> = Vec::new();
        let mut cursor: Option<u64> = None;
        loop {
            match learned_dirs::next(&self.root, &self.dir, cursor) {
                Ok(Some(id)) => {
                    let used = learned_dirs::used(&self.root, id).unwrap_or(0);
                    olds.push((id, used));
                    cursor = Some(id);
                }
                Ok(None) | Err(_) => break,
            }
        }
        olds.sort_by_key(|o| o.1);
        for (id, _) in olds {
            if over == 0 {
                break;
            }
            let b = match learned_dirs::other_bytes(&self.root, &self.dir, id) {
                Ok(b) => b,
                Err(_) => continue,
            };
            if learned_dirs::remove_other(&self.root, &self.dir, id).is_err() {
                continue;
            }
            over = over.saturating_sub(b);
        }
        while over > 0 {
            let Some(i) = self.victim() else {
                return false;
            };
            let before = self.held();
            self.remove(i);
            over = over.saturating_sub(before.saturating_sub(self.held()));
            self.counts.evicted += 1;
        }
        true
    }

    /// The state worth least: tokens saved per byte only it holds (its file, blocks no other names), over 1 + its age.
    fn victim(&self) -> Option<usize> {
        let mut out: Option<usize> = None;
        let mut worst = f64::INFINITY;
        let mut wants: Vec<write::Want> = Vec::new();
        for (i, s) in self.states.iter().enumerate() {
            wants.clear();
            let _ = self.wants_of(s, &mut wants);
            let mut only = s.own;
            for w in &wants {
                if let Some(b) = self.blocks.get(&chain::stem(w.name)) {
                    if b.refs <= 1 {
                        only += b.bytes;
                    }
                }
            }
            let age = self.clock.saturating_sub(s.used) as f64;
            let v = s.at as f64 / only.max(1) as f64 / (1.0 + age);
            if v < worst {
                worst = v;
                out = Some(i);
            }
        }
        out
    }

    /// Whether `bytes` more fit today's write budget (root/written: the day and its bytes, every identity together).
    pub fn budget(&self, bytes: u64) -> bool {
        let w = self.written();
        w.bytes.saturating_add(bytes) <= self.daily
    }

    fn written(&self) -> Day {
        let today = day_now();
        let p = format!("{}/written", self.root);
        let mut opts = OpenOptions::new();
        opts.read(true).custom_flags(O_NOFOLLOW);
        let Ok(f) = opts.open(&p) else {
            return Day {
                day: today,
                bytes: 0,
            };
        };
        let mut buf = [0u8; 16];
        if f.read_at(&mut buf, 0).unwrap_or(0) != 16 {
            return Day {
                day: today,
                bytes: 0,
            };
        }
        let mut day_bytes = [0u8; 8];
        day_bytes.copy_from_slice(&buf[..8]);
        let mut count_bytes = [0u8; 8];
        count_bytes.copy_from_slice(&buf[8..]);
        let d = Day {
            day: u64::from_ne_bytes(day_bytes),
            bytes: u64::from_ne_bytes(count_bytes),
        };
        if d.day != today {
            return Day {
                day: today,
                bytes: 0,
            };
        }
        d
    }

    /// `bytes` written now count against today's budget.
    pub fn spent(&mut self, bytes: u64) {
        self.counts.written += bytes;
        self.turn += bytes;
        let mut d = self.written();
        d.bytes = d.bytes.saturating_add(bytes);
        let p = format!("{}/written", self.root);
        let mut opts = OpenOptions::new();
        opts.write(true)
            .create(true)
            .custom_flags(O_NOFOLLOW)
            .mode(0o600);
        let Ok(f) = opts.open(&p) else {
            return;
        };
        let mut buf = [0u8; 16];
        buf[..8].copy_from_slice(&d.day.to_ne_bytes());
        buf[8..].copy_from_slice(&d.bytes.to_ne_bytes());
        let _ = f.write_at(&buf, 0);
    }

    /// Every state and block of this identity forgotten (DELETE /v1/imprint); the queue too. The bytes freed.
    pub fn forget_all(&mut self) -> u64 {
        if let Some(j) = self.job.take() {
            write::abort(self, j);
        }
        self.queue.clear();
        let before = self.held();
        for s in &self.states {
            unlink_name(&self.dir, &s.name, ".st");
        }
        self.states.clear();
        let names: Vec<chain::Stem> = self.blocks.keys().copied().collect();
        for n in names {
            unlink_name(&self.dir, &n, ".blk");
        }
        self.blocks.clear();
        before
    }

    /// The files under the store's directory: states read back and checked by name, blocks by size; leftovers go.
    fn scan(&mut self) -> Result<(), RowsError> {
        let rd = std::fs::read_dir(&self.dir).map_err(|_| RowsError::RowsDir)?;
        for ent in rd {
            let ent = match ent {
                Ok(e) => e,
                Err(_) => continue,
            };
            let ft = match ent.file_type() {
                Ok(t) => t,
                Err(_) => continue,
            };
            if !ft.is_file() {
                continue;
            }
            let name_os = ent.file_name();
            let Some(name) = name_os.to_str() else {
                continue;
            };
            let p = format!("{}/{}", self.dir, name);
            if name.ends_with(".part") {
                let _ = std::fs::remove_file(&p);
                continue;
            }
            let Some(n) = parse_name(name) else {
                continue;
            };
            if name.ends_with(".blk") {
                let Ok(bytes) = learned_dirs::file_bytes(&p) else {
                    continue;
                };
                self.blocks.insert(n, Block { bytes, refs: 0 });
            } else if name.ends_with(".st") && self.read_state(&p).is_err() {
                let _ = std::fs::remove_file(&p);
            }
        }
        Ok(())
    }

    /// A state file's metadata checked against its name, kept for lookups (its payload is checked when read).
    fn read_state(&mut self, p: &str) -> Result<(), RowsError> {
        let mut o = file::open(p, file::Kind::State, None)?;
        let m = file::meta(&o)?;
        if m.len() < 12 {
            return Err(RowsError::RowsRead);
        }
        let counts = read_u32s(&m[..12]);
        let nt = counts[0] as usize;
        let ns = counts[1] as usize;
        let nst = counts[2] as usize;
        let expect = 12u64
            .checked_add(4u64.checked_mul((nt as u64) + 2 * (ns as u64) + (nst as u64)).ok_or(RowsError::RowsRead)?)
            .ok_or(RowsError::RowsRead)?;
        if m.len() as u64 != expect || nt == 0 {
            return Err(RowsError::RowsRead);
        }
        let t_end = 12 + 4 * nt;
        let s_end = t_end + 8 * ns;
        let st_end = s_end + 4 * nst;
        let tokens = read_u32s(&m[12..t_end]);
        let spans = read_spans(&m[t_end..s_end]);
        let starts = read_u32s(&m[s_end..st_end]);
        let mut s = State {
            name: o.trailer.name,
            at: o.trailer.at,
            tokens,
            spans,
            starts,
            own: o.trailer.payload + o.trailer.meta + std::mem::size_of::<file::Trailer>() as u64,
            rows: 0,
            used: 0,
            shared: o.trailer.flags & 1 != 0,
        };
        if s.at == 0
            || s.tokens.len() != s.at as usize + self.keying.lookahead as usize
            || o.trailer.block != self.keying.block
        {
            return Err(RowsError::RowsRead);
        }
        if chain::state(self.keying, &s.tokens, &s.spans, &s.starts, s.at) != s.name {
            return Err(RowsError::RowsRead);
        }
        if crate::cache_modes::validate(&s.spans).is_err() {
            return Err(RowsError::RowsRead);
        }
        o.close();
        self.clock += 1;
        s.used = self.clock;
        self.states.push(s);
        Ok(())
    }

    /// Each state's blocks counted; a state missing one, or that its family cannot lay out, goes; then idle blocks.
    fn settle(&mut self) {
        let mut i: usize = 0;
        while i < self.states.len() {
            let mut wants: Vec<write::Want> = Vec::new();
            let whole = match self.wants_of(&self.states[i], &mut wants) {
                Ok(()) => {
                    let ok = wants
                        .iter()
                        .all(|w| self.blocks.contains_key(&chain::stem(w.name)));
                    if ok {
                        self.ref_wants(&wants, 1);
                        let rows: u64 = wants.iter().map(|w| w.bytes).sum();
                        self.states[i].rows = rows;
                    }
                    ok
                }
                Err(_) => false,
            };
            if !whole {
                let gone = self.states.remove(i);
                unlink_name(&self.dir, &gone.name, ".st");
                continue;
            }
            i += 1;
        }
        self.collect();
    }

    /// This identity was opened (and wrote): the newest under the root for every identity's sweep.
    pub fn stamp(&self) {
        let clock_path = format!("{}/clock", self.root);
        let now = read_word(&clock_path).saturating_add(1);
        write_word(&clock_path, now);
        let used = format!("{}/used", self.dir);
        write_word(&used, now);
    }
}

/// Whether a prompt's chunk starts below `at` are the state's, and `at` is one of them.
fn same_below(starts: &[u32], kept: &[u32], at: u32) -> bool {
    let mut n: usize = 0;
    while n < starts.len() && starts[n] < at {
        n += 1;
    }
    starts[..n] == kept[..] && starts.contains(&at)
}

/// A planned state's starts with its own position last: its blocks' last chunk ends by it.
pub fn with_at(starts: &[u32], at: u32, planned: bool) -> Vec<u32> {
    if !planned {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(starts.len() + 1);
    out.extend_from_slice(starts);
    out.push(at);
    out
}

fn day_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() / 86400)
        .unwrap_or(0)
}

fn read_u32s(bytes: &[u8]) -> Vec<u32> {
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

fn read_spans(bytes: &[u8]) -> Vec<Span> {
    bytes
        .chunks_exact(8)
        .map(|c| {
            [
                u32::from_ne_bytes([c[0], c[1], c[2], c[3]]),
                u32::from_ne_bytes([c[4], c[5], c[6], c[7]]),
            ]
        })
        .collect()
}

fn hex_nibble(c: u8) -> Option<u8> {
    match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        b'A'..=b'F' => Some(c - b'A' + 10),
        _ => None,
    }
}

/// A file's stem: the first 16 bytes of its name in hex (32 digits), then `.blk` or `.st`.
fn parse_name(name: &str) -> Option<chain::Stem> {
    let b = name.as_bytes();
    if b.len() < 33 || b[32] != b'.' {
        return None;
    }
    let mut n = [0u8; 16];
    for i in 0..16 {
        let hi = hex_nibble(b[i * 2])?;
        let lo = hex_nibble(b[i * 2 + 1])?;
        n[i] = (hi << 4) | lo;
    }
    Some(n)
}

/// The file of name `n` (a Name or a Stem) with extension `ext` removed (a missing one is fine).
pub fn unlink_name<T: AsRef<[u8]> + ?Sized>(dir: &str, n: &T, ext: &str) {
    let stem = chain::hex_str(n.as_ref());
    let p = file::path(dir, &stem, ext, false);
    let _ = std::fs::remove_file(p);
}

fn read_word(p: &str) -> u64 {
    let Ok(f) = OpenOptions::new().read(true).open(p) else {
        return 0;
    };
    let mut buf = [0u8; 8];
    if f.read_at(&mut buf, 0).unwrap_or(0) == 8 {
        u64::from_ne_bytes(buf)
    } else {
        0
    }
}

fn write_word(p: &str, w: u64) {
    let part = format!("{p}.part");
    let mut opts = OpenOptions::new();
    opts.write(true)
        .create(true)
        .truncate(true)
        .custom_flags(O_NOFOLLOW)
        .mode(0o600);
    let Ok(mut f) = opts.open(&part) else {
        return;
    };
    if f.write_all(&w.to_ne_bytes()).is_err() {
        drop(f);
        let _ = std::fs::remove_file(&part);
        return;
    }
    drop(f);
    let _ = std::fs::rename(&part, p);
}

/// `dir` and its parents, 0700.
fn make_path(dir: &str) -> Result<(), RowsError> {
    let mut b = std::fs::DirBuilder::new();
    b.recursive(true).mode(0o700);
    match b.create(dir) {
        Ok(()) => Ok(()),
        Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists && Path::new(dir).is_dir() => Ok(()),
        Err(_) => Err(RowsError::RowsDir),
    }
}

struct Day {
    day: u64,
    bytes: u64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache_modes::Span;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    struct FakeImage {
        data: Vec<u8>,
    }

    fn fake_parts(_ptr: *mut c_void, at: u32, out: &mut Vec<image::Part>) -> Result<(), BoxError> {
        out.push(image::Part {
            bytes: at as u64 * 4,
            row: 4,
            per: 1,
            window: 0,
        });
        Ok(())
    }

    fn fake_gather(
        ptr: *mut c_void,
        saved: pc::Saved,
        ranges: &[image::Range],
        out: &mut [u8],
    ) -> Result<(), BoxError> {
        let _ = ptr;
        // SAFETY: tests store a `Box<FakeImage>` pointer in `Saved`.
        let img = unsafe { &*(saved as *const FakeImage) };
        let mut at = 0usize;
        for r in ranges {
            let from = r.off as usize;
            let len = r.len as usize;
            out[at..at + len].copy_from_slice(&img.data[from..from + len]);
            at += len;
        }
        Ok(())
    }

    fn fake_blank(_ptr: *mut c_void, at: u32) -> Result<pc::Saved, BoxError> {
        Ok(Box::into_raw(Box::new(FakeImage {
            data: vec![0u8; at as usize * 4],
        })) as pc::Saved)
    }

    fn fake_scatter(
        ptr: *mut c_void,
        saved: pc::Saved,
        ranges: &[image::Range],
        input: &[u8],
    ) -> Result<(), BoxError> {
        let _ = ptr;
        // SAFETY: tests store a `Box<FakeImage>` pointer in `Saved`.
        let img = unsafe { &mut *(saved as *mut FakeImage) };
        let mut at = 0usize;
        for r in ranges {
            let from = r.off as usize;
            let len = r.len as usize;
            img.data[from..from + len].copy_from_slice(&input[at..at + len]);
            at += len;
        }
        Ok(())
    }

    fn fake_drop(_ptr: *mut c_void, saved: pc::Saved) {
        if !saved.is_null() {
            // SAFETY: saved came from `Box::into_raw` in `fake_blank`.
            unsafe { drop(Box::from_raw(saved as *mut FakeImage)) };
        }
    }

    static IMAGE: Image = Image {
        parts: fake_parts,
        gather: fake_gather,
        blank: fake_blank,
        scatter: fake_scatter,
        whole: None,
    };

    fn fake_bytes(_ptr: *mut c_void, at: u32) -> u64 {
        at as u64 * 4
    }

    fn test_vtable() -> pc::VTable {
        pc::VTable {
            bytes: Some(fake_bytes),
            drop: Some(fake_drop),
            rows: Some(&IMAGE),
            ..Default::default()
        }
    }

    fn temp_root(tag: &str) -> String {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let root = format!("/tmp/tf-rows-store-{}-{}-{}", tag, std::process::id(), n);
        let _ = std::fs::remove_dir_all(&root);
        root
    }

    fn open_rows(vt: &pc::VTable, tag: &str, cap: u64, daily: u64, planned: bool) -> (*mut Rows, String) {
        let root = temp_root(tag);
        let r = Rows::open(
            pc::Snapshots {
                ptr: std::ptr::null_mut(),
                vtable: vt as *const pc::VTable,
            },
            Options {
                root: &root,
                identity: 7,
                cap,
                floor: 0,
                daily,
                lookahead: 0,
                planned,
                verify: false,
            },
        )
        .unwrap();
        (r, root)
    }

    #[test]
    fn with_at_appends_the_position_only_for_a_planned_family() {
        assert!(with_at(&[1, 2], 3, false).is_empty());
        assert_eq!(with_at(&[1, 2], 3, true), vec![1, 2, 3]);
        assert_eq!(with_at(&[], 5, true), vec![5]);
    }

    #[test]
    fn block_names_cover_each_whole_block_with_its_group_and_trailer() {
        let vt = test_vtable();
        let (r, root) = open_rows(&vt, "names", 1 << 20, 1 << 20, false);
        let rows = unsafe { &*r };
        let parts = rows.parts(600).unwrap();
        let tokens: Vec<u32> = (0..600).collect();
        let mut wants = Vec::new();
        rows.block_names(&parts, &tokens, &[], &[], 600, &mut wants)
            .unwrap();
        assert_eq!(wants.len(), 2);
        assert_eq!(wants[0].k, 0);
        assert_eq!(wants[1].k, 1);
        assert_eq!(wants[0].window, 0);
        assert_eq!(
            wants[0].bytes,
            image::block_bytes(&parts, block_tokens, 0) + std::mem::size_of::<file::Trailer>() as u64
        );
        assert_ne!(wants[0].name, wants[1].name);
        Rows::deinit(r);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn budget_counts_today_bytes_and_room_respects_the_cap() {
        let vt = test_vtable();
        let (r, root) = open_rows(&vt, "budget", 1000, 500, false);
        let rows = unsafe { &mut *r };
        assert!(rows.budget(500));
        assert!(!rows.budget(501));
        rows.spent(200);
        assert_eq!(rows.counts.written, 200);
        assert!(rows.budget(300));
        assert!(!rows.budget(301));
        assert!(rows.room(1000));
        assert!(!rows.room(1001));
        Rows::deinit(r);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn state_eviction_removes_files_and_collects_unreferenced_blocks() {
        let vt = test_vtable();
        let (r, root) = open_rows(&vt, "evict", 1 << 20, 1 << 20, false);
        let rows = unsafe { &mut *r };
        let tokens: Vec<u32> = (0..600).collect();
        let entry = pc::Entry {
            tokens: tokens.clone(),
            decode_spans: Vec::new(),
            at: 600,
            saved: fake_blank(std::ptr::null_mut(), 600).unwrap(),
            bytes: 2400,
            born: 600,
            used: 0,
            last: Vec::new(),
            shared: false,
            branched: false,
            expired: false,
            borrowers: 0,
        };
        write::queued(rows, &entry, &[]);
        assert!(write::pending(rows));
        write::drain(rows, write::now_ns() + 60_000_000_000);
        assert!(!write::pending(rows));
        assert_eq!(rows.states.len(), 1);
        assert_eq!(rows.blocks.len(), 2);
        assert!(rows.blocks.values().all(|b| b.refs == 1));
        rows.remove(0);
        assert!(rows.states.is_empty());
        assert!(rows.blocks.is_empty());
        fake_drop(std::ptr::null_mut(), entry.saved);
        Rows::deinit(r);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn spans_are_compared_through_the_position() {
        let a: Vec<Span> = vec![[0, 2]];
        let b: Vec<Span> = vec![[0, 2], [5, 9]];
        assert!(crate::cache_modes::equal(&a, &b, 3));
    }
}
