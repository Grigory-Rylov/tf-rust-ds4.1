//! Prompt-cache states on disk (Imprint): a learned harness state outlives the server and serves later fresh sessions.

use std::ffi::c_void;
#[cfg(target_os = "macos")]
use std::ffi::{c_char, c_int};
use std::fs::{self, File, OpenOptions};
use std::io::{Seek, SeekFrom, Write};
use std::os::unix::fs::{DirBuilderExt, FileExt, OpenOptionsExt};
use std::path::Path;

use crate::backend::BoxError;
use crate::learned_dirs::{self, MetaKey};
use crate::wyhash::Wyhash;

/// One state on disk: the tokens it read (position plus lookahead), the chunk starts below it, and its bytes.
#[derive(Clone, Debug)]
pub struct Meta {
    pub key: u64,
    pub at: u32,
    pub tokens: Vec<u32>,
    pub starts: Vec<u32>,
    pub bytes: u64,
    pub used: u64,
}

impl MetaKey for Meta {
    fn key(&self) -> u64 {
        self.key
    }
}

const MAGIC: u32 = 0x494d5052; // "IMPR"
const VERSION: u32 = 2;
const HEAD: usize = 9; // a record's words before its tokens: magic, version, key (2), at, token and start counts, bytes (2)

/// Failures from the imprint's file operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    ImprintRead,
    ImprintWrite,
    ImprintPending,
    ImprintDir,
    ImprintUnlink,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::ImprintRead => f.write_str("imprint read failed"),
            Error::ImprintWrite => f.write_str("imprint write failed"),
            Error::ImprintPending => f.write_str("imprint write already pending"),
            Error::ImprintDir => f.write_str("imprint directory failed"),
            Error::ImprintUnlink => f.write_str("imprint unlink failed"),
        }
    }
}

impl std::error::Error for Error {}

#[cfg(target_os = "macos")]
const O_NOFOLLOW: i32 = 0x100;
#[cfg(not(target_os = "macos"))]
const O_NOFOLLOW: i32 = 0o400000;
#[cfg(target_os = "macos")]
const O_NONBLOCK: i32 = 0x4;
#[cfg(not(target_os = "macos"))]
const O_NONBLOCK: i32 = 0o4000;

pub struct Imprint {
    pub root: String,
    pub dir: String, // root/<identity>: the index, the last-open stamp and each state's files (the family's)
    pub cap: u64, // bytes of learned states this Mac keeps under `root`, every identity together
    pub admission: crate::learned_disk::Admission,
    pub others: u64, // bytes other identities under `root` still hold
    pub metas: Vec<Meta>,
    pub clock: u64, // a meta's `used`: the clock at its last write or read
    pub index_end: u64,
}

impl Imprint {
    /// The states learned under `identity` in `root` (made when missing); other identities past `cap` go, oldest first.
    pub fn open(root: &str, identity: u64, cap: u64) -> Result<Imprint, Error> {
        let dir = format!("{root}/{identity:016x}");
        make_path(&dir)?;
        let mut m = Imprint {
            root: root.to_string(),
            dir,
            cap,
            admission: crate::learned_disk::Admission::default(),
            others: 0,
            metas: Vec::new(),
            clock: 0,
            index_end: 0,
        };
        learned_dirs::cleanup_parts(root).map_err(|_| Error::ImprintRead)?;
        m.load()?;
        learned_dirs::remove_unindexed(&m.dir, &m.metas).map_err(|_| Error::ImprintRead)?;
        m.stamp();
        m.others = learned_dirs::total_others(root, &m.dir).map_err(|_| Error::ImprintRead)?;
        Ok(m)
    }

    pub fn deinit(&mut self) {
        self.metas.clear();
        self.root.clear();
        self.dir.clear();
    }

    pub fn key_of(tokens: &[u32]) -> u64 {
        let mut bytes = Vec::with_capacity(tokens.len() * 4);
        for &t in tokens {
            bytes.extend_from_slice(&t.to_ne_bytes());
        }
        Wyhash::hash(0x1e47, &bytes)
    }

    fn find(&self, key: u64) -> Option<usize> {
        self.metas.iter().position(|x| x.key == key)
    }

    pub fn has(&self, key: u64) -> bool {
        self.find(key).is_some()
    }

    /// The bytes of every state learned under this identity.
    pub fn total(&self) -> u64 {
        let mut n: u64 = 0;
        for x in &self.metas {
            n = n.saturating_add(x.bytes);
        }
        n
    }

    /// Reserve the current index's size too: LRU eviction rewrites it through a temporary file.
    pub fn index_scratch_bytes(&self) -> Result<u64, Error> {
        let path = format!("{}/index", self.dir);
        let file = match OpenOptions::new().read(true).open(&path) {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(0),
            Err(_) => return Err(Error::ImprintRead),
        };
        index_size(&file)
    }

    /// Whether `bytes` more fit under the cap; other identities give room first, least recently opened first.
    pub fn fits(&mut self, bytes: u64) -> bool {
        if self
            .others
            .saturating_add(self.total())
            .saturating_add(bytes)
            > self.cap
        {
            let room = self.cap.saturating_sub(self.total().saturating_add(bytes));
            self.others = sweep(&self.root, &self.dir, room);
        }
        self.others
            .saturating_add(self.total())
            .saturating_add(bytes)
            <= self.cap
    }

    /// The least recently used state learned here: the next to go when the cap needs room.
    pub fn victim(&self) -> Option<u64> {
        let mut out: Option<&Meta> = None;
        for x in &self.metas {
            if out.map_or(true, |o| x.used < o.used) {
                out = Some(x);
            }
        }
        out.map(|x| x.key)
    }

    /// The longest learned state `prompt` resumes: its tokens a prefix, a row left, `starts` below it the prompt's own.
    pub fn best(
        &self,
        prompt: &[u32],
        starts: &[u32],
        planned: bool,
        longer_than: u32,
    ) -> Option<&Meta> {
        let mut out: Option<&Meta> = None;
        for x in &self.metas {
            if x.at <= longer_than || x.tokens.len() > prompt.len() || x.at >= prompt.len() as u32 {
                continue;
            }
            if let Some(o) = out {
                if x.at <= o.at {
                    continue;
                }
            }
            if prompt[..x.tokens.len()] != x.tokens[..] {
                continue;
            }
            if planned && !same_below(starts, &x.starts, x.at) {
                continue;
            }
            out = Some(x);
        }
        out
    }

    /// State `key` was read: the most recently used now.
    pub fn touch(&mut self, key: u64) {
        let Some(i) = self.find(key) else { return };
        self.clock += 1;
        self.metas[i].used = self.clock;
    }

    pub fn pending_write(&self) -> Result<Option<u64>, Error> {
        let path = format!("{}/pending", self.dir);
        let file = match OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW)
            .open(&path)
        {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(_) => return Err(Error::ImprintRead),
        };
        if file.metadata().map(|m| m.len()).unwrap_or(u64::MAX) != 48 {
            return Err(Error::ImprintRead);
        }
        let mut data = [0u8; 48];
        if !read_at(&file, &mut data, 0) {
            return Err(Error::ImprintRead);
        }
        let digest = sha256(&data[0..16]);
        if digest[..] != data[16..48] || u64::from_le_bytes(data[0..8].try_into().unwrap()) != 0x494d5052494e5431 {
            return Err(Error::ImprintRead);
        }
        Ok(Some(u64::from_le_bytes(data[8..16].try_into().unwrap())))
    }

    pub fn begin_write(&self, key: u64) -> Result<(), Error> {
        if self.pending_write()?.is_some() {
            return Err(Error::ImprintPending);
        }
        let tmp = format!("{}/pending.part", self.dir);
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .custom_flags(O_NOFOLLOW)
            .mode(0o600)
            .open(&tmp)
            .map_err(|_| Error::ImprintWrite)?;
        let res = (|| -> Result<(), Error> {
            let mut data = [0u8; 48];
            data[0..8].copy_from_slice(&0x494d5052494e5431u64.to_le_bytes());
            data[8..16].copy_from_slice(&key.to_le_bytes());
            let digest = sha256(&data[0..16]);
            data[16..48].copy_from_slice(&digest);
            write_all(&mut file, &data)?;
            file.sync_all().map_err(|_| Error::ImprintWrite)?;
            Ok(())
        })();
        drop(file);
        if let Err(e) = res {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        let dest = format!("{}/pending", self.dir);
        if fs::rename(&tmp, &dest).is_err() {
            let _ = fs::remove_file(&tmp);
            return Err(Error::ImprintWrite);
        }
        Ok(())
    }

    pub fn clear_pending(&self) -> Result<(), Error> {
        let path = format!("{}/pending", self.dir);
        learned_dirs::unlink(&path).map_err(|_| Error::ImprintUnlink)
    }

    /// Record a state its family has written (`bytes` on this Mac): an index record, fsynced, then the entry.
    pub fn add(
        &mut self,
        key: u64,
        at: u32,
        tokens: &[u32],
        starts: &[u32],
        bytes: u64,
    ) -> Result<(), Error> {
        if tokens.len() > 1 << 22 || at == 0 || at > tokens.len() as u32 || key != Self::key_of(tokens) || !ordered(starts) {
            return Err(Error::ImprintWrite);
        }
        if self.has(key) {
            return Ok(());
        }
        let below = cut(starts, at);
        let path = format!("{}/index", self.dir);
        let mut file = OpenOptions::new()
            .read(true)
            .write(true)
            .append(true)
            .create(true)
            .custom_flags(O_NOFOLLOW | O_NONBLOCK)
            .mode(0o600)
            .open(&path)
            .map_err(|_| Error::ImprintWrite)?;
        index_size(&file).map_err(|_| Error::ImprintWrite)?;
        let mut end = file.seek(SeekFrom::End(0)).map_err(|_| Error::ImprintWrite)?;
        if end != self.index_end {
            self.reload(&mut file)?;
            if self.has(key) {
                return Ok(());
            }
            end = file.seek(SeekFrom::End(0)).map_err(|_| Error::ImprintWrite)?;
            if end != self.index_end {
                return Err(Error::ImprintWrite);
            }
        }
        let t = tokens.to_vec();
        let s = below.to_vec();
        let res = (|| -> Result<(), Error> {
            record(&mut file, key, at, tokens, below, bytes)?;
            file.sync_all().map_err(|_| Error::ImprintWrite)?;
            Ok(())
        })();
        if let Err(e) = res {
            // errdefer ftruncate(fd, end): a failed append leaves no torn record behind.
            let _ = file.set_len(end);
            let _ = file.sync_all();
            return Err(e);
        }
        self.index_end = end + (HEAD * 4 + 4 * (t.len() + s.len())) as u64;
        self.clock += 1;
        self.metas.push(Meta {
            key,
            at,
            tokens: t,
            starts: s,
            bytes,
            used: self.clock,
        });
        Ok(())
    }

    /// Forget state `key`: the index is rewritten without it (its family removes the files).
    pub fn remove(&mut self, key: u64) -> Result<(), Error> {
        let Some(i) = self.find(key) else { return Ok(()) };
        let tmp = format!("{}/index.part", self.dir);
        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp)
            .map_err(|_| Error::ImprintWrite)?;
        let res = (|| -> Result<(), Error> {
            for (j, x) in self.metas.iter().enumerate() {
                if j != i {
                    record(&mut file, x.key, x.at, &x.tokens, &x.starts, x.bytes)?;
                }
            }
            file.sync_all().map_err(|_| Error::ImprintWrite)?;
            Ok(())
        })();
        drop(file);
        if let Err(e) = res {
            let _ = fs::remove_file(&tmp);
            return Err(e);
        }
        let path = format!("{}/index", self.dir);
        if fs::rename(&tmp, &path).is_err() {
            let _ = fs::remove_file(&tmp);
            return Err(Error::ImprintWrite);
        }
        self.metas.remove(i);
        self.index_end = 0;
        for x in &self.metas {
            self.index_end += (HEAD * 4 + 4 * (x.tokens.len() + x.starts.len())) as u64;
        }
        Ok(())
    }

    /// Keep a valid prefix across torn or invalid suffixes; unknown versions and I/O errors refuse learning.
    fn load(&mut self) -> Result<(), Error> {
        let path = format!("{}/index", self.dir);
        let mut file = match OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(O_NOFOLLOW | O_NONBLOCK)
            .open(&path)
        {
            Ok(f) => f,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(()),
            Err(_) => return Err(Error::ImprintRead),
        };
        self.read_index(&mut file)
    }

    fn reload(&mut self, file: &mut File) -> Result<(), Error> {
        let mut fresh = Imprint {
            root: self.root.clone(),
            dir: self.dir.clone(),
            cap: self.cap,
            admission: crate::learned_disk::Admission::default(),
            others: 0,
            metas: Vec::new(),
            clock: 0,
            index_end: 0,
        };
        fresh.read_index(file)?;
        for x in &mut fresh.metas {
            if let Some(i) = self.find(x.key) {
                x.used = self.metas[i].used;
            } else {
                self.clock += 1;
                x.used = self.clock;
            }
        }
        self.metas = fresh.metas;
        self.index_end = fresh.index_end;
        Ok(())
    }

    fn torn(&mut self, file: &mut File, whole: u64, observed: u64) -> Result<(), Error> {
        repair_tail(file, whole, observed)?;
        self.index_end = whole;
        Ok(())
    }

    fn read_index(&mut self, file: &mut File) -> Result<(), Error> {
        let end = index_size(file)?;
        let mut off: u64 = 0;
        while off < end {
            if end - off < (HEAD * 4) as u64 {
                if end - off >= 8 {
                    let version = read_u32s(file, 2, off)?;
                    if version[0] == MAGIC && version[1] != VERSION {
                        return Err(Error::ImprintRead);
                    }
                }
                return self.torn(file, off, end);
            }
            let head = read_u32s(file, HEAD, off)?;
            if head[0] != MAGIC {
                return self.torn(file, off, end);
            }
            if head[1] != VERSION {
                return Err(Error::ImprintRead);
            }
            let n = head[5] as usize;
            let k = head[6] as usize;
            if n > 1 << 22 || k > n || head[4] == 0 || head[4] > n as u32 {
                return self.torn(file, off, end);
            }
            let at = off + (HEAD * 4) as u64;
            let next = at + 4 * (n + k) as u64;
            if next > end {
                return self.torn(file, off, end);
            }
            let tokens = read_u32s(file, n, at)?;
            let starts = read_u32s(file, k, at + 4 * n as u64)?;
            let x = Meta {
                key: word64(&head[2..4]),
                at: head[4],
                tokens,
                starts,
                bytes: word64(&head[7..9]),
                used: 0,
            };
            if x.key != Self::key_of(&x.tokens)
                || !ordered(&x.starts)
                || (!x.starts.is_empty() && x.starts[x.starts.len() - 1] >= x.at)
            {
                return self.torn(file, off, end);
            }
            if !self.has(x.key) {
                self.clock += 1;
                let mut y = x;
                y.used = self.clock;
                self.metas.push(y);
            }
            off = next;
            self.index_end = off;
        }
        Ok(())
    }

    /// This identity was opened: the newest under `root` for the sweep (root/clock counts opens).
    fn stamp(&self) {
        let clock = format!("{}/clock", self.root);
        let now = read_word(&clock).saturating_add(1);
        write_word(&clock, now);
        let used = format!("{}/used", self.dir);
        write_word(&used, now);
    }
}

fn index_size(file: &File) -> Result<u64, Error> {
    let meta = file.metadata().map_err(|_| Error::ImprintRead)?;
    if !meta.is_file() || meta.len() > i64::MAX as u64 {
        return Err(Error::ImprintRead);
    }
    Ok(meta.len())
}

fn repair_tail(file: &mut File, whole: u64, observed: u64) -> Result<(), Error> {
    if file.seek(SeekFrom::End(0)).map_err(|_| Error::ImprintRead)? != observed {
        return Err(Error::ImprintRead);
    }
    file.set_len(whole).map_err(|_| Error::ImprintWrite)?;
    file.sync_all().map_err(|_| Error::ImprintWrite)?;
    Ok(())
}

fn ordered(starts: &[u32]) -> bool {
    for (i, &at) in starts.iter().enumerate() {
        if i > 0 && at <= starts[i - 1] {
            return false;
        }
    }
    true
}

/// One index record: its head, its tokens, then the chunk starts below its position.
fn record(
    file: &mut File,
    key: u64,
    at: u32,
    tokens: &[u32],
    starts: &[u32],
    bytes: u64,
) -> Result<(), Error> {
    let head = [
        MAGIC,
        VERSION,
        key as u32,
        (key >> 32) as u32,
        at,
        tokens.len() as u32,
        starts.len() as u32,
        bytes as u32,
        (bytes >> 32) as u32,
    ];
    let mut buf = Vec::with_capacity(HEAD * 4 + 4 * (tokens.len() + starts.len()));
    for w in head {
        buf.extend_from_slice(&w.to_ne_bytes());
    }
    for &t in tokens {
        buf.extend_from_slice(&t.to_ne_bytes());
    }
    for &s in starts {
        buf.extend_from_slice(&s.to_ne_bytes());
    }
    write_all(file, &buf)
}

fn word64(w: &[u32]) -> u64 {
    w[0] as u64 | (w[1] as u64) << 32
}

/// The chunk starts below `at`.
fn cut(starts: &[u32], at: u32) -> &[u32] {
    let mut n: usize = 0;
    while n < starts.len() && starts[n] < at {
        n += 1;
    }
    &starts[..n]
}

/// Whether a prompt's chunk starts below `at` are the learned pass's (a planned family's state depends on them).
fn same_below(starts: &[u32], learned: &[u32], at: u32) -> bool {
    cut(starts, at) == learned && starts.contains(&at)
}

/// Other identities' directories (16 hex digits, their files only) deleted, oldest first, down to `room` bytes.
fn sweep(root: &str, keep: &str, room: u64) -> u64 {
    let Ok(entries) = fs::read_dir(root) else {
        return 0;
    };
    let mut dirs: Vec<(String, u64, u64)> = Vec::new();
    let mut held: u64 = 0;
    for ent in entries.flatten() {
        let name = ent.file_name().to_string_lossy().into_owned();
        if !is_identity_name(&name) || keep.ends_with(&name) {
            continue;
        }
        let path = format!("{root}/{name}");
        let used = read_word(&format!("{path}/used"));
        let bytes = dir_files_bytes(&path, false);
        held = held.saturating_add(bytes);
        dirs.push((name, bytes, used));
    }
    dirs.sort_by_key(|&(_, _, used)| used);
    for (name, bytes, _) in dirs {
        if held <= room {
            break;
        }
        let path = format!("{root}/{name}");
        dir_files_bytes(&path, true);
        if fs::remove_dir(&path).is_ok() {
            held = held.saturating_sub(bytes);
        }
    }
    held
}

fn is_identity_name(name: &str) -> bool {
    name.len() == 16 && name.bytes().all(|b| b.is_ascii_hexdigit())
}

/// The bytes of the regular files directly in `dir`, each unlinked when `remove`.
fn dir_files_bytes(dir: &str, remove: bool) -> u64 {
    let Ok(entries) = fs::read_dir(dir) else {
        return 0;
    };
    let mut n: u64 = 0;
    for ent in entries.flatten() {
        let Ok(ft) = ent.file_type() else { continue };
        if !ft.is_file() {
            continue;
        }
        let path = ent.path();
        if let Ok(meta) = ent.metadata() {
            n = n.saturating_add(meta.len());
        }
        if remove {
            let _ = fs::remove_file(&path);
        }
    }
    n
}

fn read_word(path: &str) -> u64 {
    let Ok(file) = OpenOptions::new().read(true).open(path) else {
        return 0;
    };
    let mut w = [0u8; 8];
    if read_at(&file, &mut w, 0) {
        u64::from_ne_bytes(w)
    } else {
        0
    }
}

fn write_word(path: &str, w: u64) {
    let part = format!("{path}.part");
    let Ok(mut file) = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .custom_flags(O_NOFOLLOW)
        .mode(0o600)
        .open(&part)
    else {
        return;
    };
    let ok = write_all(&mut file, &w.to_ne_bytes()).is_ok() && file.sync_all().is_ok();
    drop(file);
    if !ok || fs::rename(&part, path).is_err() {
        let _ = fs::remove_file(&part);
    }
}

fn read_at(file: &File, dest: &mut [u8], at: u64) -> bool {
    file.read_exact_at(dest, at).is_ok()
}

fn read_u32s(file: &File, n: usize, at: u64) -> Result<Vec<u32>, Error> {
    let mut bytes = vec![0u8; n * 4];
    if !read_at(file, &mut bytes, at) {
        return Err(Error::ImprintRead);
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| u32::from_ne_bytes(c.try_into().unwrap()))
        .collect())
}

pub fn write_all(file: &mut File, bytes: &[u8]) -> Result<(), Error> {
    file.write_all(bytes).map_err(|_| Error::ImprintWrite)
}

/// This Mac's OS build (sysctl kern.osversion): its Metal compiler can change a kernel's bits.
pub fn os_build(buf: &mut [u8]) -> &[u8] {
    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn sysctlbyname(
                name: *const c_char,
                oldp: *mut c_void,
                oldlenp: *mut usize,
                newp: *const c_void,
                newlen: usize,
            ) -> c_int;
        }
        let mut n = buf.len();
        let name = b"kern.osversion\0";
        if unsafe { sysctlbyname(name.as_ptr() as *const c_char, buf.as_mut_ptr() as *mut c_void, &mut n, std::ptr::null(), 0) }
            != 0
        {
            return &[];
        }
        let end = buf[..n].iter().position(|&b| b == 0).unwrap_or(n);
        &buf[..end]
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = buf;
        &[]
    }
}

/// Where learned states live unless --learn-dir says: $HOME/.cache/tensorfold/learned.
pub fn default_root() -> Result<String, Error> {
    let home = std::env::var("HOME").map_err(|_| Error::ImprintDir)?;
    Ok(format!("{home}/.cache/tensorfold/learned"))
}

/// `dir` and its parents (mode 0700).
fn make_path(dir: &str) -> Result<(), Error> {
    if dir.is_empty() {
        return Err(Error::ImprintDir);
    }
    fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(Path::new(dir))
        .map_err(|_| Error::ImprintDir)
}

/// A learned state's file under `imprint.dir`, read whole into a count (the single-rank reclaim).
pub fn single_reclaim(_: *mut c_void, dir: &str, key: u64) -> Result<u64, BoxError> {
    Ok(learned_dirs::file_bytes(&format!("{dir}/{key:016x}.bin"))?)
}

/// A learned state's file under `imprint.dir` removed (the cap needs room, or it no longer reads back).
pub fn single_forget_checked(_: *mut c_void, dir: &str, key: u64) -> Result<(), BoxError> {
    Ok(learned_dirs::unlink(&format!("{dir}/{key:016x}.bin"))?)
}

/// SHA-256 (the pending marker's digest), matching `std.crypto.hash.sha2.Sha256`.
fn sha256(input: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];
    let mut msg = input.to_vec();
    let bit_len = (input.len() as u64).wrapping_mul(8);
    msg.push(0x80);
    while msg.len() % 64 != 56 {
        msg.push(0);
    }
    msg.extend_from_slice(&bit_len.to_be_bytes());
    for block in msg.chunks_exact(64) {
        let mut w = [0u32; 64];
        for (i, chunk) in block.chunks_exact(4).enumerate() {
            w[i] = u32::from_be_bytes(chunk.try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }
    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failed_tail_truncation_keeps_the_bytes_and_refuses_repair() {
        let path = format!("/tmp/tf-index-repair-{}", std::process::id());
        let _ = fs::remove_file(&path);
        {
            let mut writer = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .mode(0o600)
                .open(&path)
                .unwrap();
            write_all(&mut writer, b"record").unwrap();
        }
        let mut reader = OpenOptions::new().read(true).open(&path).unwrap();
        assert_eq!(repair_tail(&mut reader, 0, 6), Err(Error::ImprintWrite));
        assert_eq!(reader.seek(SeekFrom::End(0)).unwrap(), 6);
        let mut actual = [0u8; 6];
        assert!(read_at(&reader, &mut actual, 0));
        assert_eq!(&actual, b"record");
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn pending_marker_round_trips_and_rejects_corruption() {
        let root = format!("/tmp/tf-imprint-test-{}", std::process::id());
        let _ = fs::remove_dir_all(&root);
        let mut im = Imprint::open(&root, 7, 1 << 20).unwrap();
        assert_eq!(im.pending_write(), Ok(None));
        im.begin_write(0x1234).unwrap();
        assert_eq!(im.pending_write(), Ok(Some(0x1234)));
        assert_eq!(im.begin_write(1), Err(Error::ImprintPending));
        im.clear_pending().unwrap();
        assert_eq!(im.pending_write(), Ok(None));

        let tokens: Vec<u32> = vec![1, 2, 3, 4];
        let key = Imprint::key_of(&tokens);
        im.add(key, 3, &tokens, &[1, 2], 128).unwrap();
        assert!(im.has(key));
        assert!(im.best(&tokens, &[1, 2], true, 0).is_none());
        assert_eq!(im.best(&tokens, &[1, 2, 3], true, 0).map(|m| m.key), Some(key));
        assert_eq!(im.best(&tokens, &[], false, 0).map(|m| m.key), Some(key));
        assert_eq!(im.total(), 128);
        im.remove(key).unwrap();
        assert!(!im.has(key));

        im.deinit();
        let _ = fs::remove_dir_all(&root);
    }
}
