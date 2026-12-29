//! Recall's record on disk: one tokenizer's ids in chunk files of a 0700 directory, the oldest dropped past the cap.
use std::ffi::c_int;
use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::{Read, Write};
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::{DirBuilderExt, FileExt, OpenOptionsExt};
use std::os::unix::io::{AsRawFd, IntoRawFd};

use crate::learned_disk::{Admission, AdmissionResult};
use crate::recall;
use crate::recall::Shared;
use crate::recall_record as rr;

extern "C" {
    #[link_name = "flock"]
    fn c_flock(fd: c_int, operation: c_int) -> c_int;
    #[link_name = "close"]
    fn c_close(fd: c_int) -> c_int;
}

const LOCK_EX: c_int = 2;
const LOCK_NB: c_int = 4;
#[cfg(target_os = "macos")]
const O_NOFOLLOW: c_int = 0x100;
#[cfg(not(target_os = "macos"))]
const O_NOFOLLOW: c_int = 0o400000;

const MAGIC: &[u8; 8] = b"TFRECALL";
const VERSION: u32 = 1;
/// A chunk file's header: magic, version, the vocabulary's size and the identity's first 16 bytes.
const HEAD_BYTES: usize = 32;
/// Match lengths that open each band of landing rates (lanes/recall.zig).
pub const BANDS: [u32; 3] = recall::BANDS;
/// A full chunk file's bytes: what the cap counts.
pub const CHUNK_BYTES: u64 = HEAD_BYTES as u64 + 4 * rr::CHUNK_TOKENS as u64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StoreError {
    ReadOnly,
    Unlinked,
    RecallDir,
    RecallRead,
    RecallWrite,
}

impl fmt::Display for StoreError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            StoreError::ReadOnly => f.write_str("recall store is read only"),
            StoreError::Unlinked => f.write_str("a chunk file could not be removed"),
            StoreError::RecallDir => f.write_str("recall directory"),
            StoreError::RecallRead => f.write_str("recall read failed"),
            StoreError::RecallWrite => f.write_str("recall write failed"),
        }
    }
}

impl std::error::Error for StoreError {}

/// What a record's ids mean: the tokenizer's identity and vocabulary size, and the model whose server first wrote it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Identity {
    pub digest: [u8; 32],
    pub vocab: u32,
    pub name: String,
}

impl Identity {
    /// The digest's first 8 bytes in hex: the default directory's name.
    pub fn short(&self) -> [u8; 16] {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = [0u8; 16];
        for i in 0..8 {
            out[2 * i] = HEX[(self.digest[i] >> 4) as usize];
            out[2 * i + 1] = HEX[(self.digest[i] & 0xf) as usize];
        }
        out
    }
}

fn hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

#[derive(Clone, Copy, Debug)]
pub struct Options<'a> {
    pub dir: &'a str,
    pub cap_bytes: u64,
    pub read_only: bool,
}

/// The store's state for GET /v1/recall and the startup line.
#[derive(Clone, Debug, PartialEq)]
pub struct Stats {
    pub writes: bool,
    pub left: bool, // the last empty left a chunk file: nothing is added until one succeeds
    pub read_only: bool,
    pub ids: u64,
    pub disk_bytes: u64,
    pub ram_bytes: u64,
    pub cap_bytes: u64,
    pub added: u64,
    pub held: u64,
    pub rates: [f64; recall::BANDS.len()],
    pub probe_every: u32,
    pub proposals: u64,
    pub proposed: u64,
    pub accepted: u64,
}

pub struct Store {
    pub shared: Shared,
    pub dir: String,
    pub name: String,
    pub identity: Identity,
    pub cap_chunks: usize,
    pub read_only: bool, // asked to read only: never writes, never takes the lock
    pub writes: bool, // adds what its requests read and write (false: read only, or another server holds the lock)
    pub lock_fd: c_int,
    pub file: Option<File>, // the newest chunk's file, open to append (None: none)
    pub file_chunk: u32,    // the record chunk that file holds
    pub seq0: u64,          // the file number of record chunk 0
    pub failed: bool,       // a write failed: this server adds nothing more
    pub admission: Admission, // the free-disk floor writes stay above
    pub added: u64,         // ids this server added
    pub held: u64,          // ids its requests read or wrote that the record held already
    pub problem: String,    // why the last empty failed
}

impl Store {
    /// The record in `o.dir` (made 0700), or None with `problem` set when another tokenizer wrote it.
    pub fn open(
        identity: Identity,
        o: Options,
        problem: &mut String,
    ) -> Result<Option<Box<Store>>, StoreError> {
        let cap_chunks: usize = 2usize.max((o.cap_bytes / CHUNK_BYTES) as usize);
        let dir = o.dir.to_string();
        let name = identity.name.clone();
        let mut s = Box::new(Store {
            shared: Shared::new(recall::Record::init(Self::bucket_bits(cap_chunks))),
            dir: dir.clone(),
            name,
            identity,
            cap_chunks,
            read_only: o.read_only,
            writes: !o.read_only,
            lock_fd: -1,
            file: None,
            file_chunk: 0,
            seq0: 0,
            failed: false,
            admission: Admission::default(),
            added: 0,
            held: 0,
            problem: String::new(),
        });
        if make_path(&dir).is_err() {
            *problem = format!("--recall cannot make its directory {}", o.dir);
            return Ok(None);
        }
        if !s.check_identity(problem) {
            return Ok(None);
        }
        if s.writes {
            s.take_lock();
        }
        s.load()?;
        Ok(Some(s))
    }

    pub fn close(&mut self) {
        self.close_file();
        if self.lock_fd >= 0 {
            unsafe {
                c_close(self.lock_fd);
            }
            self.lock_fd = -1;
        }
    }

    fn close_file(&mut self) {
        if let Some(f) = self.file.take() {
            let _ = f.sync_all();
        }
    }

    /// The key table's size for a cap: about one bucket for every 8 ids, fixed so growth never rebuilds the index.
    fn bucket_bits(chunks: usize) -> u8 {
        let mut bits: u8 = 16;
        while bits < 28
            && (1usize << bits) < chunks * (rr::CHUNK_TOKENS as usize / 8)
        {
            bits += 1;
        }
        bits
    }

    /// The identity file names the tokenizer that wrote the record: another one is refused by its name.
    fn check_identity(&self, problem: &mut String) -> bool {
        let path = format!("{}/identity", self.dir);
        let want = format!(
            "tensorfold recall {}\ndigest {}\nvocab {}\nname ",
            VERSION,
            hex(&self.identity.digest),
            self.identity.vocab
        );
        let got = match read_small(&path) {
            Ok(got) => got,
            Err(ReadSmall::NotFound) => {
                if self.writes {
                    let content = format!("{}{}\n", want, self.name);
                    if write_small(&path, content.as_bytes()).is_err() {
                        *problem = format!("--recall cannot write {}", path);
                        return false;
                    }
                }
                return true;
            }
            Err(ReadSmall::Other) => {
                *problem = format!("--recall cannot read {}", path);
                return false;
            }
        };
        if got.starts_with(want.as_bytes()) {
            return true;
        }
        let text = String::from_utf8_lossy(&got);
        let mut digest: &str = "?";
        let mut vocab: &str = "?";
        let mut name: &str = "an unnamed model";
        for l in text.split('\n') {
            if l.starts_with("digest ") {
                digest = &l[7..l.len().min(7 + 16)];
            }
            if l.starts_with("vocab ") {
                vocab = &l[6..];
            }
            if l.starts_with("name ") && l.len() > 5 {
                name = &l[5..];
            }
        }
        let mine = self.identity.short();
        let mine = std::str::from_utf8(&mine).unwrap_or("");
        *problem = format!(
            "--recall: {} holds a record written under the tokenizer of {} ({} ids, identity {}); \
             {}'s tokenizer is another ({} ids, identity {}): name another --recall-dir",
            self.dir, name, vocab, digest, self.name, self.identity.vocab, mine
        );
        false
    }

    /// The directory's lock: a second server with the same record reads it as it was and writes nothing.
    fn take_lock(&mut self) {
        let path = format!("{}/lock", self.dir);
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .custom_flags(O_NOFOLLOW)
            .mode(0o600)
            .open(&path);
        let file = match file {
            Ok(f) => f,
            Err(_) => {
                self.read_only();
                return;
            }
        };
        let fd = file.as_raw_fd();
        if unsafe { c_flock(fd, LOCK_EX | LOCK_NB) } != 0 {
            drop(file);
            self.read_only();
            return;
        }
        self.lock_fd = file.into_raw_fd();
    }

    fn read_only(&mut self) {
        self.writes = false;
    }

    /// Chunk files in order from the first: each full but the last, ids read up to the last mark; the rest cut away.
    fn load(&mut self) -> Result<(), StoreError> {
        let seqs = self.list_chunks()?;
        if seqs.is_empty() {
            return Ok(());
        }
        self.seq0 = seqs[0];
        let mut pending: Vec<u32> = Vec::new();
        let mut ids = vec![0u32; 1 << 16];
        for (k, &seq) in seqs.iter().enumerate() {
            if seq != self.seq0 + k as u64 {
                break; // a gap: the files past it go
            }
            let n = match self.read_chunk(seq, &mut pending, &mut ids) {
                Ok(n) => n,
                Err(_) => break,
            };
            if n < rr::CHUNK_TOKENS as usize {
                break; // a short file is the last
            }
        }
        if self.writes {
            self.cut(&seqs);
        }
        while self.shared.record.chunks.len() > self.cap_chunks {
            let _ = self.drop_chunk();
        }
        Ok(())
    }

    /// One chunk file's ids into the record a segment at a time; its count of ids (error: a bad header or id).
    fn read_chunk(
        &mut self,
        seq: u64,
        pending: &mut Vec<u32>,
        ids: &mut [u32],
    ) -> Result<usize, StoreError> {
        let path = self.chunk_path(seq);
        let f = OpenOptions::new()
            .read(true)
            .custom_flags(O_NOFOLLOW)
            .open(&path)
            .map_err(|_| StoreError::RecallRead)?;
        let size = f.metadata().map_err(|_| StoreError::RecallRead)?.len();
        if size < HEAD_BYTES as u64 {
            return Err(StoreError::RecallRead);
        }
        let mut head = [0u8; HEAD_BYTES];
        f.read_exact_at(&mut head, 0)
            .map_err(|_| StoreError::RecallRead)?;
        if head != self.header() {
            return Err(StoreError::RecallRead);
        }
        let count = ((size - HEAD_BYTES as u64) / 4) as usize;
        if count > rr::CHUNK_TOKENS as usize {
            return Err(StoreError::RecallRead);
        }
        let vocab = self.identity.vocab;
        let mut at: usize = 0;
        while at < count {
            let n = ids.len().min(count - at);
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(ids.as_mut_ptr() as *mut u8, n * 4)
            };
            f.read_exact_at(bytes, HEAD_BYTES as u64 + 4 * at as u64)
                .map_err(|_| StoreError::RecallRead)?;
            let r = &mut self.shared.record;
            for &t in &ids[..n] {
                if t == rr::MARK {
                    if !r.room(pending.len()) {
                        return Err(StoreError::RecallRead);
                    }
                    r.add(pending.as_slice());
                    pending.clear();
                } else if t < vocab {
                    pending.push(t);
                } else {
                    return Err(StoreError::RecallRead);
                }
            }
            at += n;
        }
        Ok(count)
    }

    /// The files cut to what the record read: the last one's torn tail truncated, the files after it deleted.
    fn cut(&mut self, seqs: &[u64]) {
        let chunks: usize = (self.shared.record.end as usize + rr::CHUNK_TOKENS as usize - 1)
            / rr::CHUNK_TOKENS as usize;
        let end = self.shared.record.end;
        for (k, &seq) in seqs.iter().enumerate() {
            let path = self.chunk_path(seq);
            if k >= chunks || seq != self.seq0 + k as u64 {
                let _ = std::fs::remove_file(&path);
            } else if k + 1 == chunks {
                let keep = HEAD_BYTES as u64
                    + 4 * (end as u64 - k as u64 * rr::CHUNK_TOKENS as u64);
                if let Ok(f) = OpenOptions::new()
                    .write(true)
                    .custom_flags(O_NOFOLLOW)
                    .open(&path)
                {
                    let _ = f.set_len(keep);
                }
            }
        }
    }

    fn chunk_path(&self, seq: u64) -> String {
        format!("{}/{:016x}.ids", self.dir, seq)
    }

    /// The chunk files' numbers, ascending.
    fn list_chunks(&self) -> Result<Vec<u64>, StoreError> {
        let d = std::fs::read_dir(&self.dir).map_err(|_| StoreError::RecallRead)?;
        let mut out: Vec<u64> = Vec::new();
        for ent in d {
            let ent = ent.map_err(|_| StoreError::RecallRead)?;
            let name = ent.file_name();
            let bytes = name.as_bytes();
            if bytes.len() != 20 || !bytes.ends_with(b".ids") {
                continue;
            }
            let s = match std::str::from_utf8(&bytes[..16]) {
                Ok(s) => s,
                Err(_) => continue,
            };
            if let Ok(seq) = u64::from_str_radix(s, 16) {
                out.push(seq);
            }
        }
        out.sort_unstable();
        Ok(out)
    }

    /// The oldest chunk freed and its file deleted.
    fn drop_chunk(&mut self) -> bool {
        if !self.shared.record.drop_oldest() {
            return false;
        }
        if self.writes {
            let seq = self.seq0 + self.shared.record.first as u64 - 1;
            let _ = std::fs::remove_file(self.chunk_path(seq));
        }
        true
    }

    /// A prompt read from its resume point: the ids an earlier request's state did not cover, less the overlap.
    pub fn read_prompt(&mut self, prompt: &[u32], resumed: u32) {
        let _g = recall::LockGuard::new(&self.shared as *const Shared);
        let start = prompt.len().min(resumed as usize).saturating_sub(Self::OVERLAP);
        self.add(&prompt[start..]);
    }

    /// A finished reply, after its prompt's last `overlap` ids so the keys across the join are found.
    pub fn read_reply(&mut self, prompt: &[u32], reply: &[u32]) {
        if reply.is_empty() {
            return;
        }
        let mut seg = Vec::with_capacity(Self::OVERLAP + reply.len());
        seg.extend_from_slice(&prompt[prompt.len().saturating_sub(Self::OVERLAP)..]);
        seg.extend_from_slice(reply);
        let _g = recall::LockGuard::new(&self.shared as *const Shared);
        self.add(&seg);
    }

    /// The runs of `seg` the record lacks, each with its overlaps (the caller holds the lock).
    fn add(&mut self, seg: &[u32]) {
        if !self.writes || self.failed {
            return;
        }
        let mut fresh: usize = 0; // where the ids not yet written start
        let mut i: usize = 0;
        while i + rr::KEY_LEN as usize <= seg.len() {
            let run = self.shared.record.held_run(&seg[i..]);
            if run.len >= Self::STRIDE {
                let mut j = i; // the run reaches back past i, to the last id decided
                let mut q = run.at;
                {
                    let r = &self.shared.record;
                    while j > fresh && q > r.base() && r.id(q - 1) == seg[j - 1] {
                        j -= 1;
                        q -= 1;
                    }
                }
                if i + run.len - j >= Self::MIN_RUN {
                    self.put(seg, fresh, j);
                    self.held += (i + run.len - j) as u64;
                    fresh = i + run.len;
                    i = fresh;
                    continue;
                }
            }
            i += Self::STRIDE;
        }
        self.put(seg, fresh, seg.len());
    }

    /// The ids `seg[from..to]` with their overlaps, added and written behind the free-disk floor.
    fn put(&mut self, seg: &[u32], from: usize, to: usize) {
        if to <= from {
            return;
        }
        let piece = &seg[from.saturating_sub(Self::OVERLAP)..seg.len().min(to + Self::OVERLAP)];
        if piece.len() < rr::KEY_LEN as usize || !self.shared.record.room(piece.len()) {
            return;
        }
        for &t in piece {
            if t >= self.identity.vocab {
                return; // a load stops at such an id: it never goes in
            }
        }
        let bytes = 4 * (piece.len() as u64 + 1) + HEAD_BYTES as u64;
        if self.admission.reserve(&self.dir, bytes) != AdmissionResult::Ready {
            return;
        }
        let start = self.shared.record.end;
        self.shared.record.add(piece);
        let end = self.shared.record.end;
        let ok = self.write(start, end);
        self.admission.finish(&self.dir, bytes, ok);
        if !ok {
            self.failed = true;
        }
        self.added += piece.len() as u64;
        while self.shared.record.chunks.len() > self.cap_chunks {
            if !self.drop_chunk() {
                break;
            }
        }
    }

    /// The record's positions [start, end) appended to their chunk files.
    fn write(&mut self, start: u32, end: u32) -> bool {
        let mut ids = [0u32; 4096];
        let mut p = start;
        while p < end {
            let k = p / rr::CHUNK_TOKENS;
            if !self.file_for(k) {
                return false;
            }
            let stop = end.min((k + 1) * rr::CHUNK_TOKENS);
            while p < stop {
                let n = ((stop - p) as usize).min(ids.len());
                for (i, slot) in ids[..n].iter_mut().enumerate() {
                    *slot = self.shared.record.id(p + i as u32);
                }
                let bytes =
                    unsafe { std::slice::from_raw_parts(ids.as_ptr() as *const u8, n * 4) };
                match self.file.as_mut() {
                    Some(f) => {
                        if f.write_all(bytes).is_err() {
                            return false;
                        }
                    }
                    None => return false,
                }
                p += n as u32;
            }
        }
        true
    }

    /// The file for record chunk `k`, open to append: the one on disk, or a new one with its header.
    fn file_for(&mut self, k: u32) -> bool {
        if self.file.is_some() && self.file_chunk == k {
            return true;
        }
        self.close_file();
        let path = self.chunk_path(self.seq0 + k as u64);
        let existing = OpenOptions::new()
            .write(true)
            .append(true)
            .custom_flags(O_NOFOLLOW)
            .open(&path);
        let f = match existing {
            Ok(f) => f,
            Err(_) => {
                let created = OpenOptions::new()
                    .write(true)
                    .append(true)
                    .create_new(true)
                    .custom_flags(O_NOFOLLOW)
                    .mode(0o600)
                    .open(&path);
                match created {
                    Ok(mut f) => {
                        let head = self.header();
                        if f.write_all(&head).is_err() {
                            return false;
                        }
                        f
                    }
                    Err(_) => return false,
                }
            }
        };
        self.file = Some(f);
        self.file_chunk = k;
        true
    }

    /// A chunk file's header for this record: magic, version, vocabulary size, the identity's first 16 bytes.
    fn header(&self) -> [u8; HEAD_BYTES] {
        let mut head = [0u8; HEAD_BYTES];
        head[0..8].copy_from_slice(MAGIC);
        head[8..12].copy_from_slice(&VERSION.to_le_bytes());
        head[12..16].copy_from_slice(&self.identity.vocab.to_le_bytes());
        head[16..32].copy_from_slice(&self.identity.digest[0..16]);
        head
    }

    /// Chunk files deleted; record, rates and counters emptied (identity, lock stay). Unlinked: `problem` names one left.
    pub fn empty(&mut self) -> Result<(), StoreError> {
        let _g = recall::LockGuard::new(&self.shared as *const Shared);
        if !self.writes {
            return Err(StoreError::ReadOnly);
        }
        self.close_file();
        let next = self.seq0
            + (self.shared.record.end as u64 + rr::CHUNK_TOKENS as u64)
                / rr::CHUNK_TOKENS as u64;
        self.problem.clear();
        let seqs = match self.list_chunks() {
            Ok(v) => v,
            Err(_) => {
                self.problem = format!("{} could not be listed", self.dir);
                Vec::new()
            }
        };
        for &seq in &seqs {
            let path = self.chunk_path(seq);
            match std::fs::remove_file(&path) {
                Ok(()) => {}
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
                Err(e) => {
                    if self.problem.is_empty() {
                        self.problem = format!("{} could not be removed ({:?})", path, e.kind());
                    }
                }
            }
        }
        self.shared.record.clear();
        self.shared.rates = recall::Rates::default();
        self.added = 0;
        self.held = 0;
        let last = seqs.last().map_or(0, |&s| s + 1);
        self.seq0 = next.max(last);
        self.failed = !self.problem.is_empty();
        if self.failed {
            return Err(StoreError::Unlinked);
        }
        Ok(())
    }

    /// Why the last empty failed, for its reply.
    pub fn why(&self) -> &str {
        &self.problem
    }

    pub fn stats(&self) -> Stats {
        let _g = recall::LockGuard::new(&self.shared as *const Shared);
        let r = &self.shared.record;
        let rates = &self.shared.rates;
        let mut out = Stats {
            writes: self.writes && !self.failed,
            left: !self.problem.is_empty(),
            read_only: self.read_only,
            ids: r.held() as u64,
            disk_bytes: r.chunks.len() as u64 * HEAD_BYTES as u64 + 4 * r.held() as u64,
            ram_bytes: r.ram_bytes(),
            cap_bytes: self.cap_chunks as u64 * CHUNK_BYTES,
            added: self.added,
            held: self.held,
            rates: [0.0; recall::BANDS.len()],
            probe_every: rates.probe_every,
            proposals: rates.proposals,
            proposed: rates.proposed,
            accepted: rates.accepted,
        };
        for b in 0..out.rates.len() {
            out.rates[b] = rates.rate(b);
        }
        out
    }
}

impl Store {
    /// Ids written before and after each new run: keys across its joins are found, matches there reach max_match.
    pub const OVERLAP: usize = rr::MAX_MATCH as usize;
    /// A held run shorter than this is written again: a join costs two overlaps.
    const MIN_RUN: usize = 2 * Self::OVERLAP;
    /// Ids between the starts the dedup checks: runs of min_run ids or more are never missed.
    const STRIDE: usize = 16;
}

impl Drop for Store {
    fn drop(&mut self) {
        self.close();
    }
}

/// `dir` and its missing parents, each made 0700.
fn make_path(dir: &str) -> Result<(), StoreError> {
    std::fs::DirBuilder::new()
        .recursive(true)
        .mode(0o700)
        .create(dir)
        .map_err(|_| StoreError::RecallDir)
}

enum ReadSmall {
    NotFound,
    Other,
}

fn read_small(path: &str) -> Result<Vec<u8>, ReadSmall> {
    let mut f = match OpenOptions::new()
        .read(true)
        .custom_flags(O_NOFOLLOW)
        .open(path)
    {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Err(ReadSmall::NotFound),
        Err(_) => return Err(ReadSmall::Other),
    };
    let size = f.metadata().map_err(|_| ReadSmall::Other)?.len();
    if size > 4096 {
        return Err(ReadSmall::Other);
    }
    let mut out = vec![0u8; size as usize];
    f.read_exact(&mut out).map_err(|_| ReadSmall::Other)?;
    Ok(out)
}

/// `bytes` as the file at `path` (0600), written whole under another name first.
fn write_small(path: &str, bytes: &[u8]) -> Result<(), StoreError> {
    let part = format!("{}.part", path);
    let mut f = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .custom_flags(O_NOFOLLOW)
        .mode(0o600)
        .open(&part)
        .map_err(|_| StoreError::RecallWrite)?;
    f.write_all(bytes).map_err(|_| StoreError::RecallWrite)?;
    f.sync_all().map_err(|_| StoreError::RecallWrite)?;
    drop(f);
    std::fs::rename(&part, path).map_err(|_| StoreError::RecallWrite)?;
    Ok(())
}

/// Where Recall keeps records unless --recall-dir names one: $HOME/.cache/tensorfold/recall/<tokenizer identity>.
pub fn default_dir(identity: &Identity) -> Result<String, StoreError> {
    let home = std::env::var("HOME").map_err(|_| StoreError::RecallDir)?;
    let short = identity.short();
    let short = std::str::from_utf8(&short).unwrap_or("");
    Ok(format!("{}/.cache/tensorfold/recall/{}", home, short))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    const VOCAB: u32 = 5000;

    fn identity(seed: u8, name: &str) -> Identity {
        Identity { digest: [seed; 32], vocab: VOCAB, name: name.to_string() }
    }

    struct Dir {
        path: String,
    }

    impl Dir {
        fn init() -> Dir {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("tf-lanes-recall-{}-{}", std::process::id(), n))
                .to_string_lossy()
                .into_owned();
            Dir { path }
        }
    }

    impl Drop for Dir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    struct OpenOpts {
        cap: u64,
        read_only: bool,
    }

    impl Default for OpenOpts {
        fn default() -> Self {
            Self { cap: 64 << 20, read_only: false }
        }
    }

    fn open(d: &Dir, id: Identity, o: OpenOpts) -> Result<Box<Store>, String> {
        let mut problem = String::new();
        let opts = Options { dir: &d.path, cap_bytes: o.cap, read_only: o.read_only };
        match Store::open(id, opts, &mut problem) {
            Ok(Some(s)) => Ok(s),
            Ok(None) => Err(problem),
            Err(e) => Err(format!("{e}")),
        }
    }

    struct Rng(u64);

    impl Rng {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }

        fn uint_less_than(&mut self, bound: u32) -> u32 {
            (self.next_u64() % bound as u64) as u32
        }
    }

    fn ids(n: usize, seed: u64) -> Vec<u32> {
        let mut rng = Rng(seed);
        (0..n).map(|_| rng.uint_less_than(VOCAB)).collect()
    }

    #[test]
    fn a_record_reloads_to_the_same_lookups_and_a_request_read_again_adds_nothing() {
        let d = Dir::init();
        let prompt = ids(300, 1);
        let reply = ids(200, 2);
        let held: u32;
        {
            let mut s = open(&d, identity(1, "model-a"), OpenOpts::default()).unwrap();
            s.read_prompt(&prompt, 0);
            s.read_reply(&prompt, &reply);
            held = s.shared.record.held();
            assert_eq!(s.added, 300 + 64 + 200);
            s.read_prompt(&prompt, 0); // the same request again: nothing new
            s.read_reply(&prompt, &reply);
            assert_eq!(s.added, 564);
            assert_eq!(s.held, 564);
            s.close();
        }
        let s = open(&d, identity(1, "model-b"), OpenOpts::default()).unwrap(); // another model with the same tokenizer shares it
        assert_eq!(s.shared.record.held(), held);
        let m = s.shared.record.longest(&prompt);
        assert_eq!(m.len, rr::MAX_MATCH);
        let mut out = [0u32; 4];
        assert_eq!(s.shared.record.copy(m.at, &mut out), &reply[0..4]);
        drop(s);
    }

    #[test]
    fn a_growing_conversation_adds_each_turns_new_ids_and_the_overlaps_around_them() {
        let d = Dir::init();
        let mut s = open(&d, identity(2, "m"), OpenOpts::default()).unwrap();
        let turn1 = ids(400, 3);
        s.read_prompt(&turn1, 0);
        let new2 = ids(100, 4);
        let mut turn2 = turn1.clone();
        turn2.extend_from_slice(&new2);
        s.read_prompt(&turn2, 0); // no resume point, as after a restart: the record still holds the first 400
        assert_eq!(s.added, 400 + 64 + 100);
        let new3 = ids(50, 5);
        let mut turn3 = turn2.clone();
        turn3.extend_from_slice(&new3);
        s.read_prompt(&turn3, turn2.len() as u32); // resumed at the second turn's end: the overlap and the new 50
        assert_eq!(s.added, 564 + 64 + 50);
        drop(s);
    }

    #[test]
    fn a_record_written_under_another_tokenizer_is_refused_by_name() {
        let d = Dir::init();
        open(&d, identity(3, "Writer-7B"), OpenOpts::default()).unwrap();
        let mut problem = String::new();
        let opts = Options { dir: &d.path, cap_bytes: 64 << 20, read_only: false };
        let reader =
            Store::open(identity(4, "Reader-27B"), opts, &mut problem).unwrap();
        assert!(reader.is_none());
        assert!(problem.contains("Writer-7B"));
        assert!(problem.contains("Reader-27B"));
    }

    #[test]
    fn a_torn_tail_and_an_id_past_the_vocabulary_are_cut_at_reload_and_writing_goes_on_after_them() {
        let d = Dir::init();
        let a = ids(100, 6);
        {
            let mut s = open(&d, identity(5, "m"), OpenOpts::default()).unwrap();
            s.read_prompt(&a, 0);
            s.close();
        }
        let path = format!("{}/{:016x}.ids", d.path, 0u64);
        {
            let mut f = OpenOptions::new().write(true).append(true).open(&path).unwrap();
            let torn = [7u32, 8, 9]; // a segment whose mark never landed
            f.write_all(unsafe {
                std::slice::from_raw_parts(torn.as_ptr() as *const u8, 12)
            })
            .unwrap();
        }
        let b = ids(80, 7);
        {
            let mut s = open(&d, identity(5, "m"), OpenOpts::default()).unwrap();
            assert_eq!(s.shared.record.held(), 101);
            s.read_prompt(&b, 0);
            s.close();
        }
        let s = open(&d, identity(5, "m"), OpenOpts::default()).unwrap();
        assert_eq!(s.shared.record.held(), 101 + 81);
        assert!(s.shared.record.longest(&b[0..40]).len > 0);
        drop(s);
        let bad = [1u32, 2, VOCAB + 3, rr::MARK];
        {
            let mut f = OpenOptions::new().write(true).append(true).open(&path).unwrap();
            f.write_all(unsafe {
                std::slice::from_raw_parts(bad.as_ptr() as *const u8, 16)
            })
            .unwrap();
        }
        let again = open(
            &d,
            identity(5, "m"),
            OpenOpts { cap: 64 << 20, read_only: true },
        )
        .unwrap();
        assert_eq!(again.shared.record.held(), 182);
        drop(again);
    }

    #[test]
    fn past_the_cap_the_oldest_chunk_goes_file_and_all() {
        let d = Dir::init();
        let mut s = open(
            &d,
            identity(6, "m"),
            OpenOpts { cap: 2 * CHUNK_BYTES, read_only: false },
        )
        .unwrap();
        let first = ids(1000, 8);
        s.read_prompt(&first, 0);
        let bulk = ids(rr::CHUNK_TOKENS as usize * 2 + 1000, 9);
        s.read_prompt(&bulk, 0);
        assert_eq!(s.shared.record.chunks.len(), 2);
        assert_eq!(s.shared.record.longest(&first[0..20]).len, 0);
        let oldest = format!("{}/{:016x}.ids", d.path, 0u64);
        assert!(!std::path::Path::new(&oldest).exists());
        assert_eq!(
            s.shared.record.longest(&bulk[0..bulk.len() - 1]).len,
            rr::MAX_MATCH
        );
        drop(s);
    }

    #[test]
    fn read_only_writes_nothing_and_cannot_empty_a_second_writer_reads_empty_starts_over() {
        let d = Dir::init();
        let a = ids(100, 10);
        let mut w = open(&d, identity(7, "m"), OpenOpts::default()).unwrap();
        w.read_prompt(&a, 0);
        let mut second = open(&d, identity(7, "m"), OpenOpts::default()).unwrap(); // the lock is held: it reads only
        assert!(!second.writes);
        second.read_prompt(&a, 0);
        assert_eq!(second.added, 0);
        second.close();
        w.close();
        let mut r = open(
            &d,
            identity(7, "m"),
            OpenOpts { cap: 64 << 20, read_only: true },
        )
        .unwrap();
        let b = ids(100, 11);
        r.read_prompt(&b, 0);
        assert_eq!(r.added, 0);
        assert_eq!(r.empty(), Err(StoreError::ReadOnly));
        r.close();
        let mut e = open(&d, identity(7, "m"), OpenOpts::default()).unwrap();
        assert_eq!(e.shared.record.held(), 101);
        e.empty().unwrap();
        assert_eq!(e.shared.record.held(), 0);
        e.read_prompt(&b, 0);
        e.close();
        let after = open(&d, identity(7, "m"), OpenOpts::default()).unwrap();
        assert_eq!(after.shared.record.held(), 101);
        assert!(after.shared.record.longest(&b[0..30]).len > 0);
        assert_eq!(after.shared.record.longest(&a[0..30]).len, 0);
        drop(after);
    }

    #[test]
    fn an_empty_that_cannot_remove_a_chunk_file_says_which_keeps_nothing_in_memory_adds_nothing_until_one_succeeds()
    {
        let d = Dir::init();
        let mut s = open(&d, identity(8, "m"), OpenOpts::default()).unwrap();
        let a = ids(300, 12);
        s.read_prompt(&a, 0);
        let stuck = format!("{}/{:016x}.ids", d.path, 0xffu64);
        assert!(std::fs::create_dir(&stuck).is_ok()); // a directory: no unlink removes it
        let keep = format!("{}/x", stuck);
        assert!(std::fs::create_dir(&keep).is_ok());
        assert_eq!(s.empty(), Err(StoreError::Unlinked));
        assert!(s.why().contains("00000000000000ff.ids"));
        assert!(s.shared.record.held() == 0 && s.added == 0 && s.held == 0 && s.stats().left);
        s.read_prompt(&a, 0);
        assert_eq!(s.added, 0); // nothing goes in while a file is left
        let _ = std::fs::remove_dir(&keep);
        let _ = std::fs::remove_dir(&stuck);
        s.empty().unwrap();
        assert!(!s.stats().left);
        s.read_prompt(&a, 0);
        assert_eq!(s.added, 300);
        drop(s);
    }
}
