//! Engram rows from the original FP8 tables on local NVMe: a weight row and its scale row a row id,
//! read by offset with one pread each on a pool of threads (`engram_io.cpp`'s gather_rows2), so a step's
//! random rows cost about one latency. `gather_direct` reads them through O_DIRECT descriptors
//! (gather_rows2_direct_at: each row's 4 KiB-aligned span into an aligned bounce buffer, then the row
//! copied out; the same bytes, the page cache skipped), and `engram_aio` submits a decode round's rows
//! as kernel AIO on the same descriptors. Mirrors `engram_io.zig`.

use std::collections::HashMap;
use std::ffi::CString;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::FileExt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};

use tf_json::Value;

/// Alignment of direct reads and of the bounce buffers.
pub const ALIGNMENT: usize = 4096;

/// The largest row a direct read takes: its span is at most three 4 KiB blocks (`read_row_direct`'s
/// bounce buffer).
pub const DIRECT_ROW_MAX: usize = 2 * ALIGNMENT;

#[cfg(target_os = "linux")]
const O_DIRECT_FLAG: libc::c_int = libc::O_DIRECT;
#[cfg(not(target_os = "linux"))]
const O_DIRECT_FLAG: libc::c_int = 0;

/// Errors of the Engram table reader.
#[derive(thiserror::Error, Clone, Debug, PartialEq, Eq)]
pub enum EngramIoError {
    /// A safetensors header or entry is malformed.
        #[error("bad safetensors header")]
    BadSafetensors,
    /// A table file or directory could not be opened.
        #[error("engram table file not found")]
    FileNotFound,
    /// A table entry has a dtype other than F8_E4M3, F8_E5M2, F8_E8M0, U8, I8, BF16, F16 or F32.
        #[error("unsupported engram table dtype")]
    UnsupportedDType,
    /// A layer's weight and scale rows disagree, or its name has no layer id.
        #[error("bad engram table")]
    BadEngramTable,
    /// A layer has only one of its weight and scale tables.
        #[error("missing engram table half")]
    MissingEngramTable,
    /// A direct read's row is wider than the bounce buffer.
        #[error("engram row too wide")]
    RowTooWide,
    /// The output slices do not match the requested row count and row widths.
        #[error("engram output size mismatch")]
    BadSize,
    /// The read reached the end of the file before filling the request.
        #[error("engram read past end of file")]
    EndOfFile,
    /// A read failed or a row id was outside the table.
        #[error("engram read failed")]
    ReadFailed,
    /// The kernel refused an AIO context.
        #[error("engram AIO unavailable")]
    AioUnavailable,
    /// An AIO batch would need more reads than the ring holds.
        #[error("engram AIO batch too large")]
    TooManyRows,
    /// An AIO row id is negative or outside the table.
        #[error("engram row id out of range")]
    RowOutOfRange,
    /// Any other I/O failure.
        #[error("engram I/O error: {0}")]
    Io(String),
}


/// One layer's table: `[rows, row_w]` FP8 weights and `[rows, row_s]` E8M0 scales, by file and offset;
/// `fd_wd` / `fd_sd` the same files through O_DIRECT (-1 where the file system refuses it: the buffered
/// ones serve).
/// A packed shard (`engram-l<layer>-r<rank>of<world>.bin`) holds one `row_w + row_s` record per row —
/// the FP8 values then their E8M0 scales — for rows `[lo, hi)` of the table's `rows` (`fd_w` / `fd_wd`
/// the shard's descriptors, `base_w` its header).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Table {
    pub fd_w: i32,
    pub base_w: u64,
    pub row_w: usize,
    pub fd_s: i32,
    pub base_s: u64,
    pub row_s: usize,
    pub rows: u64,
    pub fd_wd: i32,
    pub fd_sd: i32,
    pub packed: bool,
    pub lo: u64,
    pub hi: u64,
}

impl Table {
    /// Whether `id` names a row this table's files hold.
    pub fn row_valid(&self, id: i64) -> bool {
        if id < 0 {
            return false;
        }
        let r = id as u64;
        if self.packed {
            r >= self.lo && r < self.hi
        } else {
            r < self.rows
        }
    }
}

/// `engram-l<layer>-r<rank>of<world>.bin` -> (layer, rank, world).
fn packed_shard_name(name: &str) -> Option<(u32, u32, u32)> {
    let rest = name.strip_prefix("engram-l")?.strip_suffix(".bin")?;
    let (layer, rest) = rest.split_once("-r")?;
    let (rank, world) = rest.split_once("of")?;
    Some((layer.parse().ok()?, rank.parse().ok()?, world.parse().ok()?))
}

/// One packed shard opened: its header parsed, a buffered and (where the file system takes it) an
/// O_DIRECT descriptor.
fn open_packed_shard(path: &Path, fds: &mut Vec<i32>) -> Result<(u32, Table), EngramIoError> {
    use tf_engram::rows::{Header, HEADER_BYTES, ROW_BYTES, VALUES};
    let file = std::fs::File::open(path).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            EngramIoError::FileNotFound
        } else {
            EngramIoError::Io(e.to_string())
        }
    })?;
    let size = file
        .metadata()
        .map_err(|_| EngramIoError::BadEngramTable)?
        .len();
    let mut head = [0u8; 48];
    file.read_exact_at(&mut head, 0)
        .map_err(|_| EngramIoError::BadEngramTable)?;
    let h = Header::parse(&head, size).map_err(|_| EngramIoError::BadEngramTable)?;
    let layer = u32::try_from(h.layer).map_err(|_| EngramIoError::BadEngramTable)?;
    drop(file);
    let cpath = CString::new(path.as_os_str().as_bytes()).map_err(|_| EngramIoError::FileNotFound)?;
    let fd = unsafe { libc::open(cpath.as_ptr(), libc::O_RDONLY | libc::O_CLOEXEC) };
    if fd < 0 {
        return Err(EngramIoError::FileNotFound);
    }
    fds.push(fd);
    let mut dfd: i32 = -1;
    if O_DIRECT_FLAG != 0 {
        let d = unsafe {
            libc::open(
                cpath.as_ptr(),
                libc::O_RDONLY | libc::O_CLOEXEC | O_DIRECT_FLAG,
            )
        };
        if d >= 0 {
            fds.push(d);
            dfd = d;
        }
    }
    Ok((
        layer,
        Table {
            fd_w: fd,
            base_w: HEADER_BYTES,
            row_w: VALUES,
            fd_s: fd,
            base_s: HEADER_BYTES,
            row_s: ROW_BYTES as usize - VALUES,
            rows: h.total,
            fd_wd: dfd,
            fd_sd: dfd,
            packed: true,
            lo: h.lo,
            hi: h.hi,
        },
    ))
}

/// Every Engram table found in a directory: the open descriptors and, by Engram layer id
/// (`layers.<id>.engram.embed.*`), its table.
pub struct Tables {
    pub fds: Vec<i32>,
    pub layers: HashMap<u32, Table>,
}

impl Tables {
    /// Every Engram table in `dir`: the packed shards `engram-l<layer>-r<rank>of<world>.bin` of this
    /// rank when there are any, else every `*.safetensors` whose header names a layer's engram.embed
    /// weight or scale.
    pub fn open(dir: &Path, rank: usize, world: usize) -> Result<Tables, EngramIoError> {
        let rd = std::fs::read_dir(dir).map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                EngramIoError::FileNotFound
            } else {
                EngramIoError::Io(e.to_string())
            }
        })?;
        let mut t = Tables {
            fds: Vec::new(),
            layers: HashMap::new(),
        };
        let mut entries: Vec<(String, std::path::PathBuf)> = Vec::new();
        for ent in rd {
            let ent = ent.map_err(|e| EngramIoError::Io(e.to_string()))?;
            let name_os = ent.file_name();
            let Some(name) = name_os.to_str() else {
                continue;
            };
            entries.push((name.to_owned(), dir.join(&name_os)));
        }
        for (name, path) in &entries {
            let Some((layer, r, w)) = packed_shard_name(name) else {
                continue;
            };
            if r as usize != rank || w as usize != world {
                continue;
            }
            let (hlayer, tab) = open_packed_shard(path, &mut t.fds)?;
            if hlayer != layer {
                return Err(EngramIoError::BadEngramTable);
            }
            t.layers.insert(layer, tab);
        }
        if !t.layers.is_empty() {
            return Ok(t);
        }
        let mut halves: HashMap<u32, [Option<Half>; 2]> = HashMap::new();
        for (name, path) in &entries {
            if !name.ends_with(".safetensors") {
                continue;
            }
            let file = std::fs::File::open(path).map_err(|e| {
                if e.kind() == std::io::ErrorKind::NotFound {
                    EngramIoError::FileNotFound
                } else {
                    EngramIoError::Io(e.to_string())
                }
            })?;
            let mut head = [0u8; 8];
            file.read_exact_at(&mut head, 0)
                .map_err(|_| EngramIoError::BadSafetensors)?;
            let n = u64::from_le_bytes(head);
            let meta_len = file
                .metadata()
                .map_err(|_| EngramIoError::BadSafetensors)?
                .len();
            if n.checked_add(8).is_none_or(|end| end > meta_len) {
                return Err(EngramIoError::BadSafetensors);
            }
            let n = usize::try_from(n).map_err(|_| EngramIoError::BadSafetensors)?;
            let mut json = vec![0u8; n];
            file.read_exact_at(&mut json, 8)
                .map_err(|_| EngramIoError::BadSafetensors)?;
            let root = tf_json::parse(&json).map_err(|_| EngramIoError::BadSafetensors)?;
            let obj = match &root {
                Value::Object(o) => o,
                _ => return Err(EngramIoError::BadSafetensors),
            };
            let mut opened: Option<i32> = None;
            let mut direct: i32 = -1;
            for (key, val) in obj.iter() {
                let which = if key.ends_with(b"engram.embed.weight") {
                    0usize
                } else if key.ends_with(b"engram.embed.scale") {
                    1usize
                } else {
                    continue;
                };
                let layer = layer_of(key)?;
                let en = entry(val)?;
                let row = en
                    .cols
                    .checked_mul(en.size)
                    .ok_or(EngramIoError::BadSafetensors)?;
                if opened.is_none() {
                    let cpath = CString::new(path.as_os_str().as_bytes())
                        .map_err(|_| EngramIoError::FileNotFound)?;
                    let fd = unsafe {
                        libc::open(
                            cpath.as_ptr(),
                            libc::O_RDONLY | libc::O_CLOEXEC,
                        )
                    };
                    if fd < 0 {
                        return Err(EngramIoError::FileNotFound);
                    }
                    t.fds.push(fd);
                    opened = Some(fd);
                    if O_DIRECT_FLAG != 0 {
                        let dfd = unsafe {
                            libc::open(
                                cpath.as_ptr(),
                                libc::O_RDONLY | libc::O_CLOEXEC | O_DIRECT_FLAG,
                            )
                        };
                        if dfd >= 0 {
                            t.fds.push(dfd);
                            direct = dfd;
                        }
                    }
                }
                let half = Half {
                    fd: opened.unwrap_or(-1),
                    dfd: direct,
                    base: 8 + n as u64 + en.begin,
                    row,
                    rows: en.rows,
                };
                let slot = halves.entry(layer).or_insert([None, None]);
                slot[which] = Some(half);
            }
        }
        for (layer, [w, s]) in halves {
            let w = w.ok_or(EngramIoError::MissingEngramTable)?;
            let s = s.ok_or(EngramIoError::MissingEngramTable)?;
            if w.rows != s.rows {
                return Err(EngramIoError::BadEngramTable);
            }
            t.layers.insert(
                layer,
                Table {
                    fd_w: w.fd,
                    base_w: w.base,
                    row_w: w.row,
                    fd_s: s.fd,
                    base_s: s.base,
                    row_s: s.row,
                    rows: w.rows,
                    fd_wd: w.dfd,
                    fd_sd: s.dfd,
                    packed: false,
                    lo: 0,
                    hi: w.rows,
                },
            );
        }
        Ok(t)
    }

    fn close_fds(&mut self) {
        for fd in self.fds.drain(..) {
            if fd >= 0 {
                unsafe {
                    libc::close(fd);
                }
            }
        }
    }

    /// Close every descriptor this table set opened.
    pub fn close(mut self) {
        self.close_fds();
    }
}

impl Drop for Tables {
    fn drop(&mut self) {
        self.close_fds();
    }
}

struct Half {
    fd: i32,
    dfd: i32,
    base: u64,
    row: usize,
    rows: u64,
}

struct Entry {
    rows: u64,
    cols: usize,
    size: usize,
    begin: u64,
}

fn nonneg(v: &Value) -> Option<u64> {
    let t = match v {
        Value::Int(t) | Value::NumberString(t) => t,
        _ => return None,
    };
    let s = std::str::from_utf8(t).ok()?;
    let x = s.parse::<i64>().ok()?;
    if x < 0 {
        None
    } else {
        Some(x as u64)
    }
}

/// A 2-d header entry's rows, columns, element size and data begin (from the data region's start).
fn entry(v: &Value) -> Result<Entry, EngramIoError> {
    let obj = v.as_object().ok_or(EngramIoError::BadSafetensors)?;
    let dt = obj
        .get(b"dtype")
        .and_then(Value::as_str)
        .ok_or(EngramIoError::BadSafetensors)?;
    let shape = obj
        .get(b"shape")
        .and_then(Value::as_array)
        .ok_or(EngramIoError::BadSafetensors)?;
    let offs = obj
        .get(b"data_offsets")
        .and_then(Value::as_array)
        .ok_or(EngramIoError::BadSafetensors)?;
    if shape.len() != 2 || offs.len() != 2 {
        return Err(EngramIoError::BadSafetensors);
    }
    let size = match dt {
        b"F8_E4M3" | b"F8_E5M2" | b"F8_E8M0" | b"U8" | b"I8" => 1,
        b"BF16" | b"F16" => 2,
        b"F32" => 4,
        _ => return Err(EngramIoError::UnsupportedDType),
    };
    let rows = nonneg(&shape[0]).ok_or(EngramIoError::BadSafetensors)?;
    let cols_u64 = nonneg(&shape[1]).ok_or(EngramIoError::BadSafetensors)?;
    let begin = nonneg(&offs[0]).ok_or(EngramIoError::BadSafetensors)?;
    let cols = usize::try_from(cols_u64).map_err(|_| EngramIoError::BadSafetensors)?;
    Ok(Entry {
        rows,
        cols,
        size,
        begin,
    })
}

fn layer_of(name: &[u8]) -> Result<u32, EngramIoError> {
    // "layers.<id>.engram.embed.weight" (a "model." prefix allowed)
    let at = name
        .windows(7)
        .position(|w| w == b"layers.")
        .ok_or(EngramIoError::BadEngramTable)?;
    let rest = &name[at + 7..];
    let dot = rest
        .iter()
        .position(|&b| b == b'.')
        .ok_or(EngramIoError::BadEngramTable)?;
    let digits = std::str::from_utf8(&rest[..dot]).map_err(|_| EngramIoError::BadEngramTable)?;
    digits.parse::<u32>().map_err(|_| EngramIoError::BadEngramTable)
}

/// Clear O_DIRECT on `fd`; returns whether the descriptor now reads through the page cache.
fn clear_direct(fd: i32) -> bool {
    #[cfg(target_os = "linux")]
    {
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if flags < 0 {
            return false;
        }
        unsafe { libc::fcntl(fd, libc::F_SETFL, flags & !libc::O_DIRECT) >= 0 }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = fd;
        false
    }
}

/// A row through an O_DIRECT descriptor (`read_row_direct`): its aligned span into `bounce`, then the
/// row copied out.
pub fn read_direct(
    fd: i32,
    bounce: &mut [u8],
    out: &mut [u8],
    at: u64,
) -> Result<(), EngramIoError> {
    if out.is_empty() {
        return Ok(());
    }
    debug_assert_eq!(bounce.as_ptr() as usize % ALIGNMENT, 0);
    let lo = at & !(ALIGNMENT as u64 - 1);
    let want = (at - lo) as usize + out.len();
    let hi = (at + out.len() as u64 + ALIGNMENT as u64 - 1) & !(ALIGNMENT as u64 - 1);
    let whole = (hi - lo) as usize;
    if whole > bounce.len() {
        return Err(EngramIoError::ReadFailed);
    }
    let mut aligned = true;
    let mut got: usize = 0;
    while got < want {
        let ask_at = if aligned {
            got & !(ALIGNMENT - 1)
        } else {
            got
        };
        let ask = whole - ask_at;
        let n = unsafe {
            libc::pread(
                fd,
                bounce[ask_at..].as_mut_ptr() as *mut libc::c_void,
                ask,
                (lo + ask_at as u64) as libc::off_t,
            )
        };
        if n < 0 {
            let e = std::io::Error::last_os_error();
            match e.raw_os_error() {
                Some(libc::EINTR) => continue,
                // a file system that took the O_DIRECT open can still refuse its reads: go through the cache
                Some(libc::EINVAL) if aligned && clear_direct(fd) => {
                    aligned = false;
                    continue;
                }
                _ => return Err(EngramIoError::ReadFailed),
            }
        }
        if n == 0 {
            return Err(EngramIoError::EndOfFile);
        }
        let n = n as usize;
        if n > ask {
            return Err(EngramIoError::ReadFailed);
        }
        let next = ask_at + n;
        if next <= got {
            return Err(EngramIoError::EndOfFile);
        }
        got = next;
    }
    let off = (at - lo) as usize;
    out.copy_from_slice(&bounce[off..off + out.len()]);
    Ok(())
}

/// Read exactly `out.len()` bytes at `at` through a buffered descriptor.
pub fn pread_all(fd: i32, out: &mut [u8], at: u64) -> Result<(), EngramIoError> {
    let mut done = 0usize;
    while done < out.len() {
        let n = unsafe {
            libc::pread(
                fd,
                out[done..].as_mut_ptr() as *mut libc::c_void,
                out.len() - done,
                (at + done as u64) as libc::off_t,
            )
        };
        if n < 0 {
            if std::io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                continue;
            }
            return Err(EngramIoError::ReadFailed);
        }
        if n == 0 {
            return Err(EngramIoError::EndOfFile);
        }
        done += n as usize;
    }
    Ok(())
}

/// A 3-block bounce buffer aligned to 4 KiB, plus room to align it by hand.
struct AlignedBounce {
    raw: Vec<u8>,
    off: usize,
}

impl AlignedBounce {
    fn new() -> AlignedBounce {
        let mut raw = vec![0u8; 3 * ALIGNMENT + ALIGNMENT];
        let base = raw.as_mut_ptr() as usize;
        let off = (ALIGNMENT - (base % ALIGNMENT)) % ALIGNMENT;
        AlignedBounce { raw, off }
    }

    fn slice(&mut self) -> &mut [u8] {
        &mut self.raw[self.off..self.off + 3 * ALIGNMENT]
    }
}

/// One gather's shared work: the table, the inputs and outputs (as addresses; see the safety
/// invariant in `Pool::run`), and the counters workers claim and finish rows with.
struct Job {
    t: Table,
    ids: usize,
    ids_len: usize,
    out_w: usize,
    out_w_len: usize,
    out_s: usize,
    out_s_len: usize,
    direct: bool,
    next: AtomicUsize,
    finished: AtomicUsize,
    failed: AtomicBool,
}

struct State {
    gen: u64,
    stop: bool,
    job: Option<Arc<Job>>,
    /// Worker threads inside `work` on the current job: `gather` returns (and its job goes) only
    /// once they are out.
    active: usize,
}

struct Shared {
    state: Mutex<State>,
    cond: Condvar,
    done_cond: Condvar,
}

/// Reader threads that wait for a gather and share its rows by an atomic counter.
pub struct Pool {
    shared: Arc<Shared>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl Drop for Pool {
    /// Signal the workers to stop, then join all of them.
    fn drop(&mut self) {
        {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.stop = true;
        }
        self.shared.cond.notify_all();
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

impl Pool {
    pub fn init(threads: usize) -> Result<Pool, EngramIoError> {
        let shared = Arc::new(Shared {
            state: Mutex::new(State {
                gen: 0,
                stop: false,
                job: None,
                active: 0,
            }),
            cond: Condvar::new(),
            done_cond: Condvar::new(),
        });
        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let sh = Arc::clone(&shared);
            match std::thread::Builder::new().spawn(move || worker_loop(sh)) {
                Ok(h) => handles.push(h),
                Err(e) => {
                    {
                        let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
                        st.stop = true;
                    }
                    shared.cond.notify_all();
                    for h in handles {
                        let _ = h.join();
                    }
                    return Err(EngramIoError::Io(e.to_string()));
                }
            }
        }
        Ok(Pool { shared, handles })
    }

    /// Signal the workers to stop, then join all of them.
    pub fn deinit(self) {
        drop(self);
    }

    /// Rows `ids` of table `t` into `out_w` (`[ids.len, row_w]`) and `out_s` (`[ids.len, row_s]`);
    /// this thread reads too.
    pub fn gather(
        &mut self,
        t: Table,
        ids: &[i64],
        out_w: &mut [u8],
        out_s: &mut [u8],
    ) -> Result<(), EngramIoError> {
        self.run(t, ids, out_w, out_s, false)
    }

    /// `gather` through the tables' O_DIRECT descriptors (`gather_rows2_direct_at`), the buffered ones
    /// where there are none.
    pub fn gather_direct(
        &mut self,
        t: Table,
        ids: &[i64],
        out_w: &mut [u8],
        out_s: &mut [u8],
    ) -> Result<(), EngramIoError> {
        if t.row_w > DIRECT_ROW_MAX || t.row_s > DIRECT_ROW_MAX {
            return Err(EngramIoError::RowTooWide);
        }
        self.run(t, ids, out_w, out_s, true)
    }

    fn run(
        &mut self,
        t: Table,
        ids: &[i64],
        out_w: &mut [u8],
        out_s: &mut [u8],
        direct: bool,
    ) -> Result<(), EngramIoError> {
        let want_w = ids
            .len()
            .checked_mul(t.row_w)
            .ok_or(EngramIoError::BadSize)?;
        let want_s = ids
            .len()
            .checked_mul(t.row_s)
            .ok_or(EngramIoError::BadSize)?;
        if out_w.len() != want_w || out_s.len() != want_s {
            return Err(EngramIoError::BadSize);
        }
        if ids.is_empty() {
            return Ok(());
        }
        let job = Arc::new(Job {
            t,
            ids: ids.as_ptr() as usize,
            ids_len: ids.len(),
            out_w: out_w.as_mut_ptr() as usize,
            out_w_len: out_w.len(),
            out_s: out_s.as_mut_ptr() as usize,
            out_s_len: out_s.len(),
            direct,
            next: AtomicUsize::new(0),
            finished: AtomicUsize::new(0),
            failed: AtomicBool::new(false),
        });
        // SAFETY: `ids`, `out_w` and `out_s` outlive this call; workers only touch the rows they
        // claim via `job.next` (disjoint ranges), and the wait below returns only once every
        // worker has left the job, so the raw pointers in `job` are never used after return.
        {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.job = Some(Arc::clone(&job));
            st.gen += 1;
            self.shared.cond.notify_all();
        }
        let mut bounce = AlignedBounce::new();
        work(&job, bounce.slice());
        {
            let mut st = self.shared.state.lock().unwrap_or_else(|e| e.into_inner());
            while job.finished.load(Ordering::Acquire) < job.ids_len || st.active > 0 {
                st = self
                    .shared
                    .done_cond
                    .wait(st)
                    .unwrap_or_else(|e| e.into_inner());
            }
            st.job = None;
        }
        if job.failed.load(Ordering::Relaxed) {
            Err(EngramIoError::ReadFailed)
        } else {
            Ok(())
        }
    }
}

fn worker_loop(shared: Arc<Shared>) {
    let mut bounce = AlignedBounce::new();
    let mut seen = 0u64;
    loop {
        let job = {
            let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            while st.gen == seen && !st.stop {
                st = shared.cond.wait(st).unwrap_or_else(|e| e.into_inner());
            }
            if st.stop {
                return;
            }
            seen = st.gen;
            let job = st.job.clone();
            if job.is_some() {
                st.active += 1;
            }
            job
        };
        if let Some(job) = job {
            work(&job, bounce.slice());
            let mut st = shared.state.lock().unwrap_or_else(|e| e.into_inner());
            st.active -= 1;
            shared.done_cond.notify_all();
        }
    }
}

fn work(job: &Job, bounce: &mut [u8]) {
    let t = job.t;
    // SAFETY: `ids` points at the caller's slice, which lives until `gather` returns; `gather`
    // waits for all workers to leave the job before returning, and the ids are only read.
    let ids = unsafe { std::slice::from_raw_parts(job.ids as *const i64, job.ids_len) };
    loop {
        let i = job.next.fetch_add(1, Ordering::Relaxed);
        if i >= job.ids_len {
            return;
        }
        let id = ids[i];
        if !t.row_valid(id) {
            job.failed.store(true, Ordering::Relaxed);
        } else {
            let row = id as u64;
            debug_assert!(i * t.row_w + t.row_w <= job.out_w_len);
            debug_assert!(i * t.row_s + t.row_s <= job.out_s_len);
            // SAFETY: row `i` is claimed by exactly one thread via `job.next`; the caller's
            // output slices live until `gather` returns, which waits for every worker to leave
            // the job. The row slices of different indices are disjoint.
            let w: &mut [u8] = unsafe {
                std::slice::from_raw_parts_mut(
                    (job.out_w as *mut u8).add(i * t.row_w),
                    t.row_w,
                )
            };
            let s: &mut [u8] = unsafe {
                std::slice::from_raw_parts_mut(
                    (job.out_s as *mut u8).add(i * t.row_s),
                    t.row_s,
                )
            };
            let ok = if t.packed {
                // one record per row: the FP8 values then their scales
                let at = t.base_w + (row - t.lo) * (t.row_w + t.row_s) as u64;
                let mut rec = [0u8; tf_engram::rows::ROW_BYTES as usize];
                let rec = &mut rec[..t.row_w + t.row_s];
                let r = if job.direct && t.fd_wd >= 0 {
                    read_direct(t.fd_wd, bounce, rec, at)
                } else {
                    pread_all(t.fd_w, rec, at)
                };
                match r {
                    Ok(()) => {
                        w.copy_from_slice(&rec[..t.row_w]);
                        s.copy_from_slice(&rec[t.row_w..]);
                        Ok(())
                    }
                    Err(e) => Err(e),
                }
            } else {
                let at_w = t.base_w + row * t.row_w as u64;
                let at_s = t.base_s + row * t.row_s as u64;
                let w_ok = if job.direct && t.fd_wd >= 0 {
                    read_direct(t.fd_wd, bounce, w, at_w)
                } else {
                    pread_all(t.fd_w, w, at_w)
                };
                let s_ok = if job.direct && t.fd_sd >= 0 {
                    read_direct(t.fd_sd, bounce, s, at_s)
                } else {
                    pread_all(t.fd_s, s, at_s)
                };
                w_ok.and(s_ok)
            };
            if ok.is_err() {
                job.failed.store(true, Ordering::Relaxed);
            }
        }
        job.finished.fetch_add(1, Ordering::AcqRel);
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    /// A unique temporary directory, removed on drop.
    pub struct TempDir {
        pub path: PathBuf,
    }

    impl TempDir {
        pub fn new(tag: &str) -> TempDir {
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos())
                .unwrap_or(0);
            let path = std::env::temp_dir().join(format!(
                "tf-engram-{tag}-{}-{n}-{nanos}",
                std::process::id()
            ));
            std::fs::create_dir_all(&path).unwrap();
            TempDir { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    /// Write a toy packed shard `engram-l<layer>-r0of1.bin`: the header, then `rows` records of
    /// `row_w` weight bytes and `row_s` scale bytes.
    pub fn write_packed(
        dir: &Path,
        layer: u32,
        rows: usize,
        row_w: usize,
        row_s: usize,
        data: &[u8],
    ) {
        let h = tf_engram::rows::Header {
            layer: layer as u64,
            lo: 0,
            hi: rows as u64,
            total: rows as u64,
            row_bytes: (row_w + row_s) as u64,
        };
        let mut file = vec![0u8; tf_engram::rows::HEADER_BYTES as usize];
        for (i, v) in [
            tf_engram::rows::MAGIC,
            h.layer,
            h.lo,
            h.hi,
            h.total,
            h.row_bytes,
        ]
        .into_iter()
        .enumerate()
        {
            file[8 * i..8 * i + 8].copy_from_slice(&v.to_le_bytes());
        }
        file.extend_from_slice(data);
        std::fs::write(dir.join(format!("engram-l{layer}-r0of1.bin")), file).unwrap();
    }

    /// Write a toy safetensors file with a layer's `[rows, row_w]` weight and `[rows, row_s]` scale
    /// tensors (both U8) followed by `data`.
    pub fn write_safetensors(
        dir: &Path,
        layer: u32,
        rows: usize,
        row_w: usize,
        row_s: usize,
        data: &[u8],
    ) {
        let w_end = rows * row_w;
        let s_end = rows * (row_w + row_s);
        let json = format!(
            "{{\"layers.{layer}.engram.embed.weight\":{{\"dtype\":\"U8\",\"shape\":[{rows},{row_w}],\"data_offsets\":[0,{w_end}]}},\"layers.{layer}.engram.embed.scale\":{{\"dtype\":\"U8\",\"shape\":[{rows},{row_s}],\"data_offsets\":[{w_end},{s_end}]}}}}"
        );
        let mut file = Vec::with_capacity(8 + json.len() + data.len());
        file.extend_from_slice(&(json.len() as u64).to_le_bytes());
        file.extend_from_slice(json.as_bytes());
        file.extend_from_slice(data);
        std::fs::write(dir.join("engram.safetensors"), file).unwrap();
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{write_packed, write_safetensors, TempDir};
    use super::*;

    #[test]
    fn rows_of_a_toy_table_by_id_on_the_pool() {
        let tmp = TempDir::new("pool");
        let data: Vec<u8> = (0..30u8).collect();
        write_safetensors(&tmp.path, 14, 6, 4, 1, &data);
        let t = Tables::open(&tmp.path, 0, 1).unwrap();
        let tab = *t.layers.get(&14).unwrap();
        assert_eq!(tab.row_w, 4);
        let mut pool = Pool::init(3).unwrap();
        let mut w = [0u8; 3 * 4];
        let mut s = [0u8; 3];
        pool.gather(tab, &[5, 0, 2], &mut w, &mut s).unwrap();
        assert_eq!(
            w,
            [20, 21, 22, 23, 0, 1, 2, 3, 8, 9, 10, 11]
        );
        assert_eq!(s, [29, 24, 26]);
        // the O_DIRECT path (or the buffered one where the test's file system refuses it): the same bytes
        w.fill(0);
        s.fill(0);
        pool.gather_direct(tab, &[5, 0, 2], &mut w, &mut s).unwrap();
        assert_eq!(
            w,
            [20, 21, 22, 23, 0, 1, 2, 3, 8, 9, 10, 11]
        );
        assert_eq!(s, [29, 24, 26]);
        assert_eq!(
            pool.gather(tab, &[6], &mut w[0..4], &mut s[0..1]),
            Err(EngramIoError::ReadFailed)
        );
        assert_eq!(
            pool.gather(tab, &[0], &mut w[0..3], &mut s[0..1]),
            Err(EngramIoError::BadSize)
        );
        // an empty gather is a no-op
        pool.gather(tab, &[], &mut [], &mut []).unwrap();
        pool.deinit();
        t.close();
    }

    #[test]
    fn consecutive_gathers_reuse_the_pool_across_a_failed_one() {
        let tmp = TempDir::new("pool-reuse");
        let data: Vec<u8> = (0..30u8).collect();
        write_safetensors(&tmp.path, 14, 6, 4, 1, &data);
        let t = Tables::open(&tmp.path, 0, 1).unwrap();
        let tab = *t.layers.get(&14).unwrap();
        let mut pool = Pool::init(3).unwrap();
        let mut w = [0u8; 3 * 4];
        let mut s = [0u8; 3];
        pool.gather(tab, &[5, 0, 2], &mut w, &mut s).unwrap();
        assert_eq!(&w, &[20, 21, 22, 23, 0, 1, 2, 3, 8, 9, 10, 11]);
        assert_eq!(&s, &[29, 24, 26]);
        // a second gather on the same pool, other rows
        w.fill(0);
        s.fill(0);
        pool.gather(tab, &[1, 4], &mut w[0..8], &mut s[0..2])
            .unwrap();
        assert_eq!(&w[0..8], &[4, 5, 6, 7, 16, 17, 18, 19]);
        assert_eq!(&s[0..2], &[25, 28]);
        // a bad id fails this gather, but the pool stays usable afterwards
        w.fill(0);
        s.fill(0);
        assert_eq!(
            pool.gather(tab, &[2, 6, 0], &mut w, &mut s),
            Err(EngramIoError::ReadFailed)
        );
        w.fill(0);
        s.fill(0);
        pool.gather(tab, &[0, 3], &mut w[0..8], &mut s[0..2])
            .unwrap();
        assert_eq!(&w[0..8], &[0, 1, 2, 3, 12, 13, 14, 15]);
        assert_eq!(&s[0..2], &[24, 27]);
        pool.deinit();
        t.close();
    }

    #[test]
    fn a_packed_shard_reads_its_rows_like_the_release_tables() {
        let tmp = TempDir::new("packed");
        let rows = 6usize;
        let (row_w, row_s) = (256usize, 8usize);
        let data: Vec<u8> = (0..rows * (row_w + row_s))
            .map(|i| ((i * 7 + 3) % 251) as u8)
            .collect();
        write_packed(&tmp.path, 14, rows, row_w, row_s, &data);
        let t = Tables::open(&tmp.path, 0, 1).unwrap();
        let tab = *t.layers.get(&14).unwrap();
        assert!(tab.packed);
        assert_eq!((tab.lo, tab.hi, tab.rows), (0, rows as u64, rows as u64));
        let mut pool = Pool::init(3).unwrap();
        let ids = [5i64, 0, 2];
        let mut w = [0u8; 3 * 256];
        let mut s = [0u8; 3 * 8];
        pool.gather(tab, &ids, &mut w, &mut s).unwrap();
        for (i, &id) in ids.iter().enumerate() {
            let rec = &data[id as usize * (row_w + row_s)..][..row_w + row_s];
            assert_eq!(&w[i * row_w..][..row_w], &rec[..row_w]);
            assert_eq!(&s[i * row_s..][..row_s], &rec[row_w..]);
        }
        // the O_DIRECT path (or the buffered one where the test's file system refuses it): the same bytes
        w.fill(0);
        s.fill(0);
        pool.gather_direct(tab, &ids, &mut w, &mut s).unwrap();
        for (i, &id) in ids.iter().enumerate() {
            let rec = &data[id as usize * (row_w + row_s)..][..row_w + row_s];
            assert_eq!(&w[i * row_w..][..row_w], &rec[..row_w]);
            assert_eq!(&s[i * row_s..][..row_s], &rec[row_w..]);
        }
        // an id past the shard fails
        assert_eq!(
            pool.gather(tab, &[rows as i64], &mut w[..256], &mut s[..8]),
            Err(EngramIoError::ReadFailed)
        );
        pool.deinit();
        t.close();
    }
}
