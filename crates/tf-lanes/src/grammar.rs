//! Port of `ref/lanes/grammar.zig`: structured output, libtfgrammar (xgrammar, loaded at the first structured
//! request) and a stream's grammar walk.

use std::ffi::CString;
use std::fmt;
use std::os::raw::{c_char, c_int, c_void};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

#[link(name = "dl")]
extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

const RTLD_LAZY: c_int = 1;

type OpenFn = unsafe extern "C" fn(
    *const u8,
    usize,
    c_int,
    *const i32,
    c_int,
    *mut u8,
    usize,
) -> *mut c_void;
type CloseFn = unsafe extern "C" fn(*mut c_void);
type WordsFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type CompileFn =
    unsafe extern "C" fn(*mut c_void, c_int, *const u8, usize, *mut u8, usize) -> *mut c_void;
type FreeFn = unsafe extern "C" fn(*mut c_void);
type MatcherFn = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type MatcherFreeFn = unsafe extern "C" fn(*mut c_void);
type AcceptFn = unsafe extern "C" fn(*mut c_void, i32) -> c_int;
type RollbackFn = unsafe extern "C" fn(*mut c_void, c_int) -> c_int;
type TerminatedFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type FillFn = unsafe extern "C" fn(*mut c_void, *mut i32, c_int) -> c_int;
type DraftsFn = unsafe extern "C" fn(*mut c_void, *mut i32, c_int) -> c_int;

/// libtfgrammar's C entry points.
#[derive(Clone, Copy)]
pub struct Fns {
    pub open: OpenFn,
    pub close: CloseFn,
    pub words: WordsFn,
    pub compile: CompileFn,
    pub free: FreeFn,
    pub matcher: MatcherFn,
    pub matcher_free: MatcherFreeFn,
    pub accept: AcceptFn,
    pub rollback: RollbackFn,
    pub terminated: TerminatedFn,
    pub fill: FillFn,
    pub drafts: DraftsFn,
}

struct LibState {
    lib: Option<Fns>,
    failed: bool,
}

static LIB: Mutex<LibState> = Mutex::new(LibState { lib: None, failed: false });

fn lib() -> Option<Fns> {
    LIB.lock().unwrap_or_else(|e| e.into_inner()).lib
}

fn c_path(p: &Path) -> Option<CString> {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        CString::new(p.as_os_str().as_bytes()).ok()
    }
    #[cfg(not(unix))]
    {
        CString::new(p.to_str()?.as_bytes()).ok()
    }
}

/// The library: the file TENSORFOLD_GRAMMAR_LIB names, else the server's ../lib (an archive's lib, zig build
/// grammar's), beside it, then the loader's path.
fn load() -> Option<Fns> {
    let mut state = LIB.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(l) = state.lib {
        return Some(l);
    }
    if state.failed {
        return None;
    }
    state.failed = true;
    let exe = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|p| p.to_path_buf()))
        .unwrap_or_default();
    let names = [
        exe.join("..").join("lib").join(LIBRARY),
        exe.join(LIBRARY),
        PathBuf::from(LIBRARY),
    ];
    let tries: Vec<PathBuf> = match std::env::var_os(ENV) {
        Some(p) => vec![PathBuf::from(p)],
        None => names.to_vec(),
    };
    let mut dl: *mut c_void = std::ptr::null_mut();
    for name in &tries {
        let Some(path) = c_path(name) else { continue };
        let handle = unsafe { dlopen(path.as_ptr(), RTLD_LAZY) };
        if !handle.is_null() {
            dl = handle;
            break;
        }
    }
    if dl.is_null() {
        return None;
    }
    macro_rules! lookup {
        ($name:literal, $ty:ty) => {{
            let cname = CString::new(concat!("tfg_", $name)).unwrap();
            let p = unsafe { dlsym(dl, cname.as_ptr()) };
            if p.is_null() {
                return None;
            }
            unsafe { std::mem::transmute::<*mut c_void, $ty>(p) }
        }};
    }
    let f = Fns {
        open: lookup!("open", OpenFn),
        close: lookup!("close", CloseFn),
        words: lookup!("words", WordsFn),
        compile: lookup!("compile", CompileFn),
        free: lookup!("free", FreeFn),
        matcher: lookup!("matcher", MatcherFn),
        matcher_free: lookup!("matcher_free", MatcherFreeFn),
        accept: lookup!("accept", AcceptFn),
        rollback: lookup!("rollback", RollbackFn),
        terminated: lookup!("terminated", TerminatedFn),
        fill: lookup!("fill", FillFn),
        drafts: lookup!("drafts", DraftsFn),
    };
    state.failed = false;
    state.lib = Some(f);
    Some(f)
}

/// The library's file name, for the refusal when it cannot be loaded.
pub const LIBRARY: &str = if cfg!(target_os = "macos") {
    "libtfgrammar.dylib"
} else {
    "libtfgrammar.so"
};

/// The environment variable naming the libtfgrammar file to load (the only one tried when it is set).
pub const ENV: &str = "TENSORFOLD_GRAMMAR_LIB";

/// libtfgrammar's kinds in order: structural_tag is xgrammar's JSON form (a tool call's markup around its
/// arguments).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Kind {
    Json,
    JsonSchema,
    Regex,
    Choice,
    Grammar,
    StructuralTag,
}

impl Kind {
    fn backing_int(self) -> c_int {
        self as u8 as c_int
    }
}

/// The grammar errors the walk and the library wrapper report.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrammarError {
    NoGrammarLibrary,
    GrammarSetup,
    Grammar,
    GrammarDeadEnd,
}

impl fmt::Display for GrammarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            GrammarError::NoGrammarLibrary => f.write_str("no grammar library"),
            GrammarError::GrammarSetup => f.write_str("grammar setup failed"),
            GrammarError::Grammar => f.write_str("grammar rejected"),
            GrammarError::GrammarDeadEnd => f.write_str("grammar dead end"),
        }
    }
}

impl std::error::Error for GrammarError {}

/// One tokenizer's grammar compiler; compiled grammars are cached by their text (xgrammar's cache).
pub struct Compiler {
    pub f: Fns,
    pub h: *mut c_void,
    pub words: usize,
    pub mutex: Mutex<()>,
}

// The handle is opaque and every compile call is serialized by `mutex`.
unsafe impl Send for Compiler {}
unsafe impl Sync for Compiler {}

impl Compiler {
    /// `tokenizer_json`: tokenizer.json's text; `vocab`: the logits' width; `stops`: the model's eos ids.
    pub fn open(
        tokenizer_json: &[u8],
        vocab: u32,
        stops: &[u32],
        err: &mut [u8; 512],
    ) -> Result<Compiler, GrammarError> {
        let f = load().ok_or(GrammarError::NoGrammarLibrary)?;
        err[0] = 0;
        let h = unsafe {
            (f.open)(
                tokenizer_json.as_ptr(),
                tokenizer_json.len(),
                vocab as c_int,
                stops.as_ptr() as *const i32,
                stops.len() as c_int,
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if h.is_null() {
            return Err(GrammarError::GrammarSetup);
        }
        let words = unsafe { (f.words)(h) } as usize;
        Ok(Compiler { f, h, words, mutex: Mutex::new(()) })
    }

    pub fn close(&mut self) {
        unsafe { (self.f.close)(self.h) };
    }

    /// The compiled grammar, or `Grammar` with xgrammar's words in `err` (requests compile on their own threads).
    pub fn compile(
        &self,
        kind: Kind,
        text: &[u8],
        err: &mut [u8; 512],
    ) -> Result<Compiled, GrammarError> {
        err[0] = 0;
        let _guard = self.mutex.lock().unwrap_or_else(|e| e.into_inner());
        let h = unsafe {
            (self.f.compile)(
                self.h,
                kind.backing_int(),
                text.as_ptr(),
                text.len(),
                err.as_mut_ptr(),
                err.len(),
            )
        };
        if h.is_null() {
            return Err(GrammarError::Grammar);
        }
        Ok(Compiled { f: self.f, h })
    }

    /// A fresh reply's grammar over `text`, starting after `after` when thinking is on.
    pub fn constraint(
        &self,
        kind: Kind,
        text: &[u8],
        after: Option<u32>,
    ) -> Result<Constraint, GrammarError> {
        let mut err = [0u8; 512];
        let mut g = self.compile(kind, text, &mut err)?;
        let m = match g.matcher() {
            Ok(m) => m,
            Err(e) => {
                g.free();
                return Err(e);
            }
        };
        g.free();
        Ok(Constraint::init(m.rules(), self.words, after))
    }
}

pub struct Compiled {
    pub f: Fns,
    pub h: *mut c_void,
}

impl Compiled {
    pub fn free(&mut self) {
        unsafe { (self.f.free)(self.h) };
    }

    pub fn matcher(&self) -> Result<Matcher, GrammarError> {
        let h = unsafe { (self.f.matcher)(self.h) };
        if h.is_null() {
            Err(GrammarError::Grammar)
        } else {
            Ok(Matcher { f: self.f, h })
        }
    }
}

/// A reply's place in its xgrammar grammar.
pub struct Matcher {
    pub f: Fns,
    pub h: *mut c_void,
}

impl Matcher {
    pub fn free(&mut self) {
        unsafe { (self.f.matcher_free)(self.h) };
    }

    pub fn rules(&self) -> Rules {
        Rules { ptr: self.h, vtable: &MATCHER_VTABLE }
    }
}

static MATCHER_VTABLE: VTable = VTable {
    accept: matcher_accept,
    rollback: matcher_rollback,
    terminated: matcher_terminated,
    fill: matcher_fill,
    drafts: matcher_drafts,
    free: matcher_free_fn,
};

fn matcher_drafts(h: *mut c_void, out: &mut [u32]) -> Result<usize, GrammarError> {
    let l = lib().expect("grammar library loaded");
    let n = unsafe { (l.drafts)(h, out.as_mut_ptr() as *mut i32, out.len() as c_int) };
    if n < 0 {
        Err(GrammarError::Grammar)
    } else {
        Ok(n as usize)
    }
}

fn matcher_accept(h: *mut c_void, token: u32) -> Result<bool, GrammarError> {
    let l = lib().expect("grammar library loaded");
    match unsafe { (l.accept)(h, token as c_int) } {
        1 => Ok(true),
        0 => Ok(false),
        _ => Err(GrammarError::Grammar),
    }
}

fn matcher_rollback(h: *mut c_void, n: usize) -> Result<(), GrammarError> {
    if n > 0 {
        let l = lib().expect("grammar library loaded");
        if unsafe { (l.rollback)(h, n as c_int) } != 0 {
            return Err(GrammarError::Grammar);
        }
    }
    Ok(())
}

fn matcher_terminated(h: *mut c_void) -> bool {
    let l = lib().expect("grammar library loaded");
    unsafe { (l.terminated)(h) == 1 }
}

fn matcher_fill(h: *mut c_void, words: &mut [u32]) -> Result<(), GrammarError> {
    let l = lib().expect("grammar library loaded");
    if unsafe { (l.fill)(h, words.as_mut_ptr() as *mut i32, words.len() as c_int) } != 0 {
        return Err(GrammarError::Grammar);
    }
    Ok(())
}

fn matcher_free_fn(h: *mut c_void) {
    let l = lib().expect("grammar library loaded");
    unsafe { (l.matcher_free)(h) };
}

/// A grammar matcher as the round loop drives it: xgrammar's, or a test's.
pub struct Rules {
    pub ptr: *mut c_void,
    pub vtable: &'static VTable,
}

/// The grammar matcher's operations.
pub struct VTable {
    /// Whether the grammar takes `token` next (it then has); a rejected token leaves it where it was.
    pub accept: fn(*mut c_void, u32) -> Result<bool, GrammarError>,
    pub rollback: fn(*mut c_void, usize) -> Result<(), GrammarError>,
    /// The grammar has taken its stop token.
    pub terminated: fn(*mut c_void) -> bool,
    /// The next token's allowed bits (token t: bit t % 32 of word t / 32).
    pub fill: fn(*mut c_void, &mut [u32]) -> Result<(), GrammarError>,
    /// Tokens spelling the text the grammar forces from here (none where it branches); the matcher stays put.
    pub drafts: fn(*mut c_void, &mut [u32]) -> Result<usize, GrammarError>,
    pub free: fn(*mut c_void),
}

/// A window as the grammar keeps it: the rows an accepted path can use, in window order, and their bits.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Window {
    /// the kept rows' indices in the planned window (row 0, the pending token, always)
    pub rows: Vec<u32>,
    /// each kept row's parent among the kept rows (row 0: -1)
    pub parents: Vec<i32>,
    /// each row's allowed bits, kept rows then `extra` (all set where unconstrained); empty: none
    pub masks: Vec<u32>,
    /// the grammar's own drafts after a chain's last kept row
    pub extra: Vec<u32>,
}

/// One reply's grammar at its committed tokens (Python Constraint).
pub struct Constraint {
    pub rules: Rules,
    pub words: usize,
    /// with thinking on, the grammar starts at the token after this one
    pub after: Option<u32>,
    pub active: bool,
    /// tokens no row allows while another is allowed (the constraint's own, freed with it)
    pub ban: Vec<u32>,
}

impl Constraint {
    pub fn init(rules: Rules, words: usize, after: Option<u32>) -> Constraint {
        Constraint { rules, words, after, active: after.is_none(), ban: Vec::new() }
    }

    pub fn deinit(&mut self) {
        if !self.rules.ptr.is_null() {
            (self.rules.vtable.free)(self.rules.ptr);
            self.rules.ptr = std::ptr::null_mut();
        }
        self.ban = Vec::new();
    }

    /// The grammar has taken its stop token: the reply is complete.
    pub fn finished(&self) -> bool {
        self.active && (self.rules.vtable.terminated)(self.rules.ptr)
    }

    /// Follow a committed token; false when the grammar rejects it (each is chosen under its mask, forced ones
    /// aside).
    pub fn follow(&mut self, token: u32) -> Result<bool, GrammarError> {
        if !self.active {
            self.active = Some(token) == self.after;
            return Ok(true);
        }
        if (self.rules.vtable.terminated)(self.rules.ptr) {
            return Ok(true);
        }
        (self.rules.vtable.accept)(self.rules.ptr, token)
    }

    /// The next token's bits on its own (a first token, or a one-row window); none when unconstrained.
    pub fn next(&mut self) -> Result<Option<Vec<u32>>, GrammarError> {
        if !self.active || self.finished() {
            return Ok(None);
        }
        let mut bits = vec![0u32; self.words];
        self.fill(&mut bits)?;
        Ok(Some(bits))
    }

    /// The next token's bits at the matcher's place, the banned tokens cleared where the row allows another; a
    /// row that allows nothing is a dead grammar, never a draw.
    fn fill(&mut self, bits: &mut [u32]) -> Result<(), GrammarError> {
        (self.rules.vtable.fill)(self.rules.ptr, bits)?;
        if !self.ban.is_empty() && self.allows_other(bits) {
            for &t in &self.ban {
                let w = t as usize / 32;
                if w < bits.len() {
                    bits[w] &= !(1u32 << (t % 32));
                }
            }
        }
        if bits.iter().any(|&w| w != 0) {
            Ok(())
        } else {
            Err(GrammarError::GrammarDeadEnd)
        }
    }

    /// Whether a row allows a token outside the ban.
    fn allows_other(&self, bits: &[u32]) -> bool {
        for (i, &w) in bits.iter().enumerate() {
            let mut rest = w;
            for &t in &self.ban {
                if t as usize / 32 == i {
                    rest &= !(1u32 << (t % 32));
                }
            }
            if rest != 0 {
                return true;
            }
        }
        false
    }

    /// Rows of `tokens` (row 0 pending) an accepted path can use, with bits; `forced` keeps rows, unmasked past a
    /// miss.
    pub fn window(
        &mut self,
        tokens: &[u32],
        parents: &[i32],
        forced: bool,
        room: usize,
    ) -> Result<Window, GrammarError> {
        let n = tokens.len();
        let all: Vec<u32> = (0..n as u32).collect();
        if self.finished()
            || (!self.active
                && !tokens[1..].contains(&self.after.expect("inactive constraint has an after token")))
        {
            // the reply has ended, or no row reaches the grammar
            return Ok(Window {
                rows: all,
                parents: parents.to_vec(),
                masks: Vec::new(),
                extra: Vec::new(),
            });
        }
        if parents[1..]
            .iter()
            .enumerate()
            .all(|(i, &p)| p == i as i32)
        {
            return self.chain(tokens, forced, room);
        }
        let mut bits = vec![u32::MAX; n * self.words];
        let mut kept = vec![forced; n];
        kept[0] = true;
        let active = self.active;
        let filled;
        {
            let mut walk = Walk {
                c: self,
                tokens,
                parents,
                bits: &mut bits,
                kept: &mut kept,
                filled: false,
            };
            walk.visit(0, active)?;
            filled = walk.filled;
        }
        let count = kept.iter().filter(|&&k| k).count();
        let mut rows = vec![0u32; count];
        let mut index = vec![-1i32; n];
        let mut at = 0usize;
        for (r, &k) in kept.iter().enumerate() {
            if k {
                index[r] = at as i32;
                rows[at] = r as u32;
                at += 1;
            }
        }
        let mut out_parents = vec![0i32; count];
        let mut masks = if filled { vec![0u32; count * self.words] } else { Vec::new() };
        for i in 0..count {
            let r = rows[i] as usize;
            out_parents[i] = if r == 0 { -1 } else { index[parents[r] as usize] };
            if filled {
                masks[i * self.words..(i + 1) * self.words]
                    .copy_from_slice(&bits[r * self.words..(r + 1) * self.words]);
            }
        }
        Ok(Window { rows, parents: out_parents, masks, extra: Vec::new() })
    }

    /// A chain walked in order, then grown past its last kept row by the grammar's own drafts up to `room` rows.
    fn chain(
        &mut self,
        tokens: &[u32],
        forced: bool,
        room: usize,
    ) -> Result<Window, GrammarError> {
        let mut masks: Vec<u32> = Vec::new();
        let mut taken: usize = 0; // tokens the matcher took for this walk, all rolled back before returning
        let mut active = self.active;
        let mut free = false; // a forced row the grammar rejected: it and the rows after it stay unconstrained
        let mut ended = false; // a planned draft was the stop token: nothing after it is verified
        let mut filled = false;
        let mut kept: usize = 0;
        while kept < tokens.len() {
            let t = tokens[kept];
            if kept > 0 {
                if !active {
                    active = t == self.after.expect("inactive constraint has an after token");
                } else if !free && (self.rules.vtable.accept)(self.rules.ptr, t)? {
                    taken += 1;
                    if (self.rules.vtable.terminated)(self.rules.ptr) {
                        ended = true;
                        break;
                    }
                } else if forced {
                    free = true;
                } else {
                    break;
                }
            }
            let start = masks.len();
            masks.resize(start + self.words, 0);
            if active && !free {
                self.fill(&mut masks[start..start + self.words])?;
                filled = true;
            } else {
                masks[start..start + self.words].fill(u32::MAX);
            }
            kept += 1;
        }
        let mut extra: Vec<u32> = Vec::new();
        if !forced && !free && !ended && active && room > kept {
            let mut drafts = vec![0u32; room - kept];
            let n = (self.rules.vtable.drafts)(self.rules.ptr, &mut drafts)?;
            for &t in &drafts[..n] {
                if !(self.rules.vtable.accept)(self.rules.ptr, t)? {
                    break;
                }
                taken += 1;
                let start = masks.len();
                masks.resize(start + self.words, 0);
                self.fill(&mut masks[start..start + self.words])?;
                extra.push(t);
            }
        }
        (self.rules.vtable.rollback)(self.rules.ptr, taken)?;
        let rows: Vec<u32> = (0..kept as u32).collect();
        let parents: Vec<i32> = (0..kept as i32).map(|i| i - 1).collect();
        Ok(Window { rows, parents, masks: if filled { masks } else { Vec::new() }, extra })
    }
}

impl Drop for Constraint {
    fn drop(&mut self) {
        self.deinit();
    }
}

struct Walk<'a> {
    c: &'a mut Constraint,
    tokens: &'a [u32],
    parents: &'a [i32],
    bits: &'a mut [u32],
    kept: &'a mut [bool],
    filled: bool,
}

impl Walk<'_> {
    /// The matcher has taken row r's path (when `active`): fill its bits, then each child's.
    fn visit(&mut self, r: usize, active: bool) -> Result<(), GrammarError> {
        let words = self.c.words;
        if active {
            self.c.fill(&mut self.bits[r * words..(r + 1) * words])?;
            self.filled = true;
        }
        let n = self.parents.len();
        for child in 1..n {
            let p = self.parents[child];
            if p != r as i32 {
                continue;
            }
            if !active {
                self.kept[child] = true;
                let tok = self.tokens[child];
                let next = tok == self.c.after.expect("inactive constraint has an after token");
                self.visit(child, next)?;
            } else if (self.c.rules.vtable.accept)(self.c.rules.ptr, self.tokens[child])? {
                if !(self.c.rules.vtable.terminated)(self.c.rules.ptr) {
                    self.kept[child] = true;
                    self.visit(child, true)?;
                }
                (self.c.rules.vtable.rollback)(self.c.rules.ptr, 1)?;
            } // rejected: forced rows stay, unconstrained (kept and all set from the start)
        }
        Ok(())
    }
}

/// Whether `token` is allowed by a row's bits.
pub fn allows(bits: &[u32], token: usize) -> bool {
    let word = token / 32;
    word < bits.len() && (bits[word] >> (token % 32)) & 1 == 1
}

/// A test grammar over small ids: the tokens of `want` in order, then `stop`; its drafts are the rest of `want`.
#[derive(Default)]
pub struct Sequence {
    pub want: Vec<u32>,
    pub stop: u32,
    pub at: usize,
    /// `at` before each accepted token, for rollback
    pub log: Vec<usize>,
}

impl Sequence {
    pub fn rules(&mut self) -> Rules {
        Rules { ptr: self as *mut Sequence as *mut c_void, vtable: &SEQUENCE_VTABLE }
    }

    fn expected(&self) -> Option<u32> {
        if self.at < self.want.len() {
            return Some(self.want[self.at]);
        }
        if self.at == self.want.len() {
            return Some(self.stop);
        }
        None
    }
}

static SEQUENCE_VTABLE: VTable = VTable {
    accept: sequence_accept,
    rollback: sequence_rollback,
    terminated: sequence_terminated,
    fill: sequence_fill,
    drafts: sequence_drafts,
    free: sequence_free,
};

fn sequence_cast<'a>(ptr: *mut c_void) -> &'a mut Sequence {
    unsafe { &mut *(ptr as *mut Sequence) }
}

fn sequence_drafts(ptr: *mut c_void, out: &mut [u32]) -> Result<usize, GrammarError> {
    let s = sequence_cast(ptr);
    let rest = &s.want[s.at.min(s.want.len())..];
    let n = out.len().min(rest.len());
    out[..n].copy_from_slice(&rest[..n]);
    Ok(n)
}

fn sequence_accept(ptr: *mut c_void, token: u32) -> Result<bool, GrammarError> {
    let s = sequence_cast(ptr);
    if s.expected() != Some(token) {
        return Ok(false);
    }
    s.log.push(s.at);
    s.at += 1;
    Ok(true)
}

fn sequence_rollback(ptr: *mut c_void, n: usize) -> Result<(), GrammarError> {
    let s = sequence_cast(ptr);
    for _ in 0..n {
        s.at = s.log.pop().ok_or(GrammarError::Grammar)?;
    }
    Ok(())
}

fn sequence_terminated(ptr: *mut c_void) -> bool {
    sequence_cast(ptr).at > sequence_cast(ptr).want.len()
}

fn sequence_fill(ptr: *mut c_void, words: &mut [u32]) -> Result<(), GrammarError> {
    words.fill(0);
    let s = sequence_cast(ptr);
    if let Some(t) = s.expected() {
        words[t as usize / 32] |= 1u32 << (t % 32);
    }
    Ok(())
}

fn sequence_free(ptr: *mut c_void) {
    let s = sequence_cast(ptr);
    s.log = Vec::new();
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_keeps_drafts_masks_each_kept_row_and_stops_after_stop_token() -> Result<(), GrammarError>
    {
        let mut seq = Sequence { want: vec![5, 6, 7], stop: 2, ..Default::default() };
        let mut c = Constraint::init(seq.rules(), 1, None);
        // a chain: pending 9 (already followed: the grammar is at 5), drafts 5 6 8 (8 rejected) 7
        let w = c.window(&[9, 5, 6, 8, 7], &[-1, 0, 1, 2, 3], false, 1)?;
        assert_eq!(w.rows, vec![0, 1, 2]);
        assert_eq!(w.parents, vec![-1, 0, 1]);
        assert_eq!(w.masks, vec![1 << 5, 1 << 6, 1 << 7]);
        assert_eq!(seq.at, 0); // the walk rolled back
        // a tree: two branches from the pending row, one taken; the stop token's row is not verified
        assert!(c.follow(5)?);
        assert!(c.follow(6)?);
        let t = c.window(&[9, 4, 7, 2, 3], &[-1, 0, 0, 2, 3], false, 1)?;
        assert_eq!(t.rows, vec![0, 2]);
        assert_eq!(t.masks, vec![1 << 7, 1 << 2]);
        // forced rows all stay; the row after a rejected forced token is unconstrained
        let f = c.window(&[9, 4, 3], &[-1, 0, 1], true, 8)?;
        assert_eq!(f.rows, vec![0, 1, 2]);
        assert_eq!(f.masks, vec![1 << 7, u32::MAX, u32::MAX]);
        Ok(())
    }

    #[test]
    fn thinking_starts_grammar_after_think_end_and_rows_before_it_are_unconstrained(
    ) -> Result<(), GrammarError> {
        let mut seq = Sequence { want: vec![5], stop: 2, ..Default::default() };
        let mut c = Constraint::init(seq.rules(), 1, Some(30));
        assert!(c.next()?.is_none());
        let none = c.window(&[9, 10, 11], &[-1, 0, 1], false, 1)?;
        assert_eq!(none.masks.len(), 0);
        // drafts 30 (the think end), then 5 and 4 (rejected)
        let w = c.window(&[9, 30, 5, 4], &[-1, 0, 1, 2], false, 1)?;
        assert_eq!(w.rows, vec![0, 1, 2]);
        assert_eq!(w.masks, vec![u32::MAX, 1 << 5, 1 << 2]);
        assert!(c.follow(30)?);
        assert!(c.active && !c.follow(4)?);
        assert!(c.follow(5)? && c.follow(2)? && c.finished());
        Ok(())
    }

    #[test]
    fn chain_grows_past_last_kept_row_with_drafts_never_past_stop_or_room(
    ) -> Result<(), GrammarError> {
        let mut seq = Sequence { want: vec![5, 6, 7, 8], stop: 2, ..Default::default() };
        let mut c = Constraint::init(seq.rules(), 1, None);
        // the head's 5 is kept and its 4 cut: the grammar drafts 6 and 7 in the four rows of room
        let w = c.window(&[9, 5, 4], &[-1, 0, 1], false, 4)?;
        assert_eq!(w.rows, vec![0, 1]);
        assert_eq!(w.extra, vec![6, 7]);
        assert_eq!(w.masks, vec![1 << 5, 1 << 6, 1 << 7, 1 << 8]);
        assert_eq!(seq.at, 0);
        // with no drafts at all the grammar drafts the rest of its text; its stop token is the last row's draw,
        // not a row
        let g = c.window(&[9], &[-1], false, 16)?;
        assert_eq!(g.extra, vec![5, 6, 7, 8]);
        assert_eq!(g.masks, vec![1 << 5, 1 << 6, 1 << 7, 1 << 8, 1 << 2]);
        // forced rows never grow
        let f = c.window(&[9, 5], &[-1, 0], true, 16)?;
        assert_eq!(f.extra.len(), 0);
        Ok(())
    }

    struct Either {
        taken: usize,
    }

    impl Either {
        fn rules(&mut self) -> Rules {
            Rules { ptr: self as *mut Either as *mut c_void, vtable: &EITHER_VTABLE }
        }
    }

    static EITHER_VTABLE: VTable = VTable {
        accept: either_accept,
        rollback: either_rollback,
        terminated: either_terminated,
        fill: either_fill,
        drafts: either_drafts,
        free: either_free,
    };

    fn either_cast<'a>(ptr: *mut c_void) -> &'a mut Either {
        unsafe { &mut *(ptr as *mut Either) }
    }

    fn either_accept(ptr: *mut c_void, token: u32) -> Result<bool, GrammarError> {
        let e = either_cast(ptr);
        if token != 4 && token != 5 {
            return Ok(false);
        }
        e.taken += 1;
        Ok(true)
    }

    fn either_rollback(ptr: *mut c_void, n: usize) -> Result<(), GrammarError> {
        either_cast(ptr).taken -= n;
        Ok(())
    }

    fn either_terminated(_: *mut c_void) -> bool {
        false
    }

    fn either_fill(_: *mut c_void, words: &mut [u32]) -> Result<(), GrammarError> {
        words.fill(0);
        words[0] = 1 << 4 | 1 << 5;
        Ok(())
    }

    fn either_drafts(_: *mut c_void, _: &mut [u32]) -> Result<usize, GrammarError> {
        Ok(0)
    }

    fn either_free(_: *mut c_void) {}

    #[test]
    fn ban_clears_tokens_from_row_allowing_another_and_keeps_row_allowing_only_them(
    ) -> Result<(), GrammarError> {
        // a grammar that takes 4 or 5 at every step
        let mut either = Either { taken: 0 };
        let mut c = Constraint::init(either.rules(), 1, None);
        assert_eq!(c.next()?.unwrap(), vec![1 << 4 | 1 << 5]);
        c.ban = vec![4];
        assert_eq!(c.next()?.unwrap(), vec![1 << 5]);
        // every row of a window, the walk rolled back
        let w = c.window(&[9, 5], &[-1, 0], false, 1)?;
        assert_eq!(w.masks, vec![1 << 5, 1 << 5]);
        assert_eq!(either.taken, 0);
        // a row whose every allowed token is banned keeps them: the grammar has no other way on
        c.ban = vec![4, 5];
        assert_eq!(c.next()?.unwrap(), vec![1 << 4 | 1 << 5]);
        let mut seq = Sequence { want: vec![5], stop: 2, ..Default::default() };
        let mut s = Constraint::init(seq.rules(), 1, None);
        s.ban = vec![5];
        assert_eq!(s.next()?.unwrap(), vec![1 << 5]);
        Ok(())
    }

    #[test]
    fn grammar_lib_choice_masks_refusal_rollback_and_stop() -> Result<(), GrammarError> {
        // opt-in: TENSORFOLD_GRAMMAR_LIB=<a libtfgrammar build> TF_GRAMMAR_TOKENIZER=<a checkpoint's tokenizer.json>
        // TF_GRAMMAR_VOCAB=<its logits' width> TF_GRAMMAR_STOP=<its eos id>
        if std::env::var_os(ENV).is_none() {
            return Ok(());
        }
        let Ok(path) = std::env::var("TF_GRAMMAR_TOKENIZER") else { return Ok(()) };
        let Ok(vocab) = std::env::var("TF_GRAMMAR_VOCAB") else { return Ok(()) };
        let vocab: u32 = vocab.parse().unwrap();
        let Ok(stop) = std::env::var("TF_GRAMMAR_STOP") else { return Ok(()) };
        let stop: u32 = stop.parse().unwrap();
        let text = std::fs::read(&path).unwrap();
        let mut err = [0u8; 512];
        let mut c = Compiler::open(&text, vocab, &[stop], &mut err).unwrap();
        assert_eq!(c.words, ((vocab + 31) / 32) as usize);
        assert!(matches!(
            c.compile(Kind::Regex, b"(unclosed", &mut err),
            Err(GrammarError::Grammar)
        ));
        assert!(err[0] != 0);
        let mut g = c.compile(Kind::Choice, br#"["yes", "no"]"#, &mut err).unwrap();
        let r = g.matcher().unwrap().rules();
        let mut first = vec![0u32; c.words];
        let mut words = vec![0u32; c.words];
        fn has(w: &[u32], t: u32) -> bool {
            (w[t as usize / 32] >> (t % 32)) & 1 == 1
        }
        (r.vtable.fill)(r.ptr, &mut first)?;
        assert!(!has(&first, stop)); // a choice comes before the stop
        assert!(!(r.vtable.accept)(r.ptr, stop)?); // a forbidden token is refused
        (r.vtable.fill)(r.ptr, &mut words)?;
        assert_eq!(words, first); // and the matcher stays where it was
        let mut taken: usize = 0;
        while !(r.vtable.terminated)(r.ptr) {
            if taken == 16 {
                panic!("grammar took too many tokens");
            }
            (r.vtable.fill)(r.ptr, &mut words)?;
            let t: u32 = if has(&words, stop) {
                stop
            } else {
                let mut found = None;
                for (i, &w) in words.iter().enumerate() {
                    if w != 0 {
                        found = Some(i as u32 * 32 + w.trailing_zeros());
                        break;
                    }
                }
                found.expect("a token is allowed")
            };
            assert!((r.vtable.accept)(r.ptr, t)?);
            if taken == 0 {
                // a rollback gives the first mask back
                (r.vtable.rollback)(r.ptr, 1)?;
                (r.vtable.fill)(r.ptr, &mut words)?;
                assert_eq!(words, first);
                assert!((r.vtable.accept)(r.ptr, t)?);
            }
            taken += 1;
        }
        assert!(taken >= 2); // a choice's tokens, then the stop
        (r.vtable.free)(r.ptr);
        g.free();
        c.close();
        Ok(())
    }
}
