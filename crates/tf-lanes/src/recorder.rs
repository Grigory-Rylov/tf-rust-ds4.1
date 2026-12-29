//! Drafter training data from serving: each committed row's token, position and tapped features, files per stream.
use std::collections::HashMap;
use std::ffi::{c_char, c_int, CString};
use std::fmt;
use std::fs::{File, OpenOptions};
use std::io::Write;
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::{AsRawFd, FromRawFd};

use crate::backend::{
    Alternative, Backend, BackendResult, BoxError, DraftRequest, Dtype, Features, Feed, Fence,
    Space, Verified, Window,
};
use crate::learned_disk;
use crate::logprob::Row;
use crate::stream::{Held, Stream};

/// A stream's files, appended row by row: u32 tokens, u32 cache rows, u8 kinds (1: a reply's row), the features.
const EXTS: [&str; 4] = [".tok", ".pos", ".kind", ".st"];

const O_RDONLY: c_int = 0;
const O_WRONLY: c_int = 1;
const O_CREAT: c_int = 0o100;
const O_EXCL: c_int = 0o200;
#[cfg(target_os = "macos")]
const O_DIRECTORY: c_int = 0x100000;
#[cfg(not(target_os = "macos"))]
const O_DIRECTORY: c_int = 0o200000;
#[cfg(target_os = "macos")]
const O_NOFOLLOW: c_int = 0x100;
#[cfg(not(target_os = "macos"))]
const O_NOFOLLOW: c_int = 0o400000;
#[cfg(target_os = "macos")]
const O_CLOEXEC: c_int = 0x1000000;
#[cfg(not(target_os = "macos"))]
const O_CLOEXEC: c_int = 0o2000000;

extern "C" {
    fn openat(dirfd: c_int, name: *const c_char, flags: c_int, ...) -> c_int;
}

/// A new file relative to the recorder's opened folder, never following links or overwriting.
fn create_in_dir(dir: &File, name: &str, flags: c_int) -> std::io::Result<File> {
    let c = CString::new(name).map_err(|_| std::io::Error::from(std::io::ErrorKind::InvalidInput))?;
    let fd = unsafe { openat(dir.as_raw_fd(), c.as_ptr(), flags | O_NOFOLLOW | O_CLOEXEC, 0o666u32) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(unsafe { File::from_raw_fd(fd) })
}

#[derive(Debug)]
pub enum RecorderError {
    PathAlreadyExists,
    NoFeatures,
    Io(std::io::Error),
    Backend(BoxError),
}

impl fmt::Display for RecorderError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RecorderError::PathAlreadyExists => f.write_str("path already exists"),
            RecorderError::NoFeatures => f.write_str("no features"),
            RecorderError::Io(e) => write!(f, "{e}"),
            RecorderError::Backend(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for RecorderError {}

impl From<std::io::Error> for RecorderError {
    fn from(e: std::io::Error) -> Self {
        RecorderError::Io(e)
    }
}

impl From<BoxError> for RecorderError {
    fn from(e: BoxError) -> Self {
        RecorderError::Backend(e)
    }
}

/// What the recorder keeps of a stream it writes.
pub struct Open {
    base: String, // the files' path without the extension
    files: [Option<File>; EXTS.len()],
    rows: u64,
    from: Option<u64>,        // the cache length the last verify started from: its kept rows are written before the next
    layout: Option<Features>, // the first rows' row_bytes and dtype; later rows must match
    gap: Option<&'static str>, // why the stream's rows stopped there (static text)
}

pub struct Recorder {
    pub dir: String,   // an existing folder, for the free-space check
    pub space: String, // this recorder's own new folder <dir>/<pid>-<k>; each stream writes <n>.* in it
    pub name: String,  // that folder's name under `dir`
    pub taps: Vec<u32>,
    pub floor: u64, // a stream starts no files below this many free bytes
    pub streams: HashMap<*const Stream, Open>,
    pub made: u64,
    pub scratch: Vec<u8>,
    space_dir: Option<File>, // the space folder held open; every file is created relative to it
}

impl Recorder {
    /// A folder no other recorder or file has under `dir`: created, never reused, opened without following links.
    pub fn init(dir: &str, taps: &[u32]) -> Result<Recorder, RecorderError> {
        Self::init_tries(dir, taps, 1 << 16)
    }

    /// `init` giving up after `tries` names that already exist.
    pub fn init_tries(
        dir: &str,
        taps: &[u32],
        tries: u32,
    ) -> Result<Recorder, RecorderError> {
        let pid = std::process::id();
        let mut k: u32 = 0;
        loop {
            let name = format!("{}-{}", pid, k);
            let space = format!("{}/{}", dir, name);
            match std::fs::create_dir(&space) {
                Ok(()) => {
                    let opened = OpenOptions::new()
                        .read(true)
                        .custom_flags(O_RDONLY | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC)
                        .open(&space)?;
                    return Ok(Recorder {
                        dir: dir.to_string(),
                        space,
                        name,
                        taps: taps.to_vec(),
                        floor: 25 << 30,
                        streams: HashMap::new(),
                        made: 0,
                        scratch: Vec::new(),
                        space_dir: Some(opened),
                    });
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                    if k + 1 == tries {
                        return Err(RecorderError::PathAlreadyExists);
                    }
                    k += 1;
                }
                Err(e) => return Err(RecorderError::Io(e)),
            }
        }
    }

    /// Streams still open end their files here, without their last verify's rows (the target is gone).
    pub fn deinit(&mut self) {
        let keys: Vec<*const Stream> = self.streams.keys().copied().collect();
        for key in keys {
            if let Some(mut o) = self.streams.remove(&key) {
                let s = unsafe { &*key };
                self.close(s, &mut o, Some("the recorder closed first"));
            }
        }
        self.streams.clear();
        self.scratch.clear();
        self.space_dir = None;
    }

    /// Tells the target the taps before any forward; error.NoFeatures if it gives no rows.
    pub fn attach(&self, target: &mut dyn Backend) -> Result<(), RecorderError> {
        if !target.has_features() {
            return Err(RecorderError::NoFeatures);
        }
        target.prepare_features(&self.taps)?;
        Ok(())
    }

    /// After the prompt pass: the stream's files, and the rows it computed (from `cached` on).
    pub fn prompt(&mut self, target: &mut dyn Backend, s: &Stream) {
        if s.yield_check.is_some() {
            return; // a background pass: the request that reads it computes the rows it needs
        }
        let key = s as *const Stream;
        if self.streams.contains_key(&key) {
            return;
        }
        if let Some(free) = learned_disk::available(&self.dir) {
            if free < self.floor {
                return;
            }
        }
        if let Err(e) = self.open(s) {
            eprintln!("recorder: no files for a stream under {} ({})", self.dir, e);
            return;
        }
        if let Some(mut o) = self.streams.remove(&key) {
            if s.prompt_len > s.cached as usize {
                let count = (s.prompt_len - s.cached as usize) as u32;
                self.write(target, s, &mut o, s.cached as u64, count);
            }
            self.streams.insert(key, o);
        }
    }

    /// Before a verify: each window's stream writes the rows its last verify kept, then counts from its cache length.
    pub fn before(&mut self, target: &mut dyn Backend, windows: &[Window<'_>]) {
        for w in windows {
            let key = w.stream as *const Stream;
            if let Some(mut o) = self.streams.remove(&key) {
                self.flush(target, w.stream, &mut o);
                o.from = Some(w.stream.cache_len);
                self.streams.insert(key, o);
            }
        }
    }

    /// A one-token round holds no rows for the recorder: the stream's files end before it.
    pub fn untracked(&mut self, s: &Stream) {
        if let Some(o) = self.streams.get_mut(&(s as *const Stream)) {
            if o.gap.is_none() {
                o.gap = Some("a one-token round");
            }
        }
    }

    /// Before the target releases the stream: its last verify's rows, then its files closed with their summary.
    pub fn finish(&mut self, target: &mut dyn Backend, s: &Stream) {
        let key = s as *const Stream;
        if let Some(mut o) = self.streams.remove(&key) {
            self.flush(target, s, &mut o);
            self.close(s, &mut o, None);
        }
    }

    fn open(&mut self, s: &Stream) -> Result<(), RecorderError> {
        let base = format!("{}", self.made);
        self.made += 1;
        let mut files: [Option<File>; EXTS.len()] = [None, None, None, None];
        let dir = self
            .space_dir
            .as_ref()
            .ok_or(RecorderError::Io(std::io::Error::other("recorder closed")))?;
        for (i, ext) in EXTS.iter().enumerate() {
            let name = format!("{}{}", base, ext);
            files[i] = Some(create_in_dir(dir, &name, O_WRONLY | O_CREAT | O_EXCL)?);
        }
        self.streams.insert(
            s as *const Stream,
            Open { base, files, rows: 0, from: None, layout: None, gap: None },
        );
        Ok(())
    }

    fn flush(&mut self, target: &mut dyn Backend, s: &Stream, o: &mut Open) {
        let from = match o.from.take() {
            Some(f) => f,
            None => return,
        };
        if s.cache_len > from {
            let count = (s.cache_len - from) as u32;
            self.write(target, s, o, from, count);
        }
    }

    /// Cache rows [start, start + count): their tokens, rows, kinds and features, or the gap that stops the stream.
    fn write(
        &mut self,
        target: &mut dyn Backend,
        s: &Stream,
        o: &mut Open,
        start: u64,
        count: u32,
    ) {
        if o.gap.is_some() {
            return;
        }
        o.gap = match self.append(target, s, o, start, count) {
            Ok(gap) => gap,
            Err(_) => Some("a write failed"),
        };
        if let Some(why) = o.gap {
            eprintln!(
                "recorder: {}/{}/{} stops at row {}: {}",
                self.dir, self.name, o.base, start, why
            );
        }
    }

    fn append(
        &mut self,
        target: &mut dyn Backend,
        s: &Stream,
        o: &mut Open,
        start: u64,
        count: u32,
    ) -> Result<Option<&'static str>, RecorderError> {
        if start + count as u64 > s.context.len() as u64 {
            return Ok(Some("rows past the stream's tokens"));
        }
        let f = match target.features(s, &self.taps, start, count) {
            Ok(f) => f,
            Err(_) => return Ok(Some("the target gave no rows")),
        };
        if f.space != Space::Host || f.ready != Fence::None {
            return Ok(Some("rows not ready on the host"));
        }
        if f.rows != count {
            return Ok(Some("the target gave other rows"));
        }
        if let Some(l) = o.layout {
            if l.row_bytes != f.row_bytes || l.dtype != f.dtype {
                return Ok(Some("the rows changed shape"));
            }
        }
        o.layout = Some(f);
        let tokens = &s.context[start as usize..start as usize + count as usize];
        self.scratch.clear();
        self.scratch.reserve(count as usize * 5);
        for i in 0..count {
            let pos = u32::try_from(start + i as u64).unwrap_or(u32::MAX);
            self.scratch.extend_from_slice(&pos.to_ne_bytes());
        }
        for i in 0..count {
            let kind = u8::from(start + i as u64 >= s.prompt_len as u64);
            self.scratch.push(kind);
        }
        let n = count as usize * f.row_bytes as usize;
        let rows: &[u8] = if n == 0 {
            &[]
        } else {
            let ptr = (f.buffer + f.offset) as *const u8;
            unsafe { std::slice::from_raw_parts(ptr, n) }
        };
        let tok_bytes =
            unsafe { std::slice::from_raw_parts(tokens.as_ptr() as *const u8, tokens.len() * 4) };
        let c = count as usize;
        let parts: [&[u8]; EXTS.len()] = [
            tok_bytes,
            &self.scratch[..c * 4],
            &self.scratch[c * 4..],
            rows,
        ];
        for (file, bytes) in o.files.iter_mut().zip(parts.iter()) {
            match file {
                Some(f) => f.write_all(bytes)?,
                None => return Err(RecorderError::Io(std::io::Error::other("file closed"))),
            }
        }
        o.rows += count as u64;
        Ok(None)
    }

    /// The files closed, then `<base>.json`: rows, taps, layout, the first row, and the logprob rows if asked.
    fn close(&mut self, s: &Stream, o: &mut Open, why: Option<&'static str>) {
        for f in o.files.iter_mut() {
            *f = None;
        }
        if let Some(w) = why {
            if o.gap.is_none() {
                o.gap = Some(w);
            }
        }
        if let Err(e) = self.summary(s, o) {
            eprintln!(
                "recorder: no summary for {}/{}/{} ({})",
                self.dir, self.name, o.base, e
            );
        }
    }

    fn summary(&mut self, s: &Stream, o: &Open) -> Result<(), RecorderError> {
        let top: u8 = match s.logprobs {
            Some(k) if !s.rows.is_empty() => k,
            _ => 0,
        };
        if top > 0 {
            self.top_k(s, o, top)?;
        }
        let (row_bytes, dtype) = match o.layout {
            Some(l) => (
                l.row_bytes,
                match l.dtype {
                    Dtype::Bf16 => "bf16",
                    Dtype::F16 => "f16",
                    Dtype::F32 => "f32",
                    Dtype::U32 => "u32",
                },
            ),
            None => (0, ""),
        };
        let gap = match o.gap {
            Some(g) => format!("\"{}\"", g.replace('\\', "\\\\").replace('"', "\\\"")),
            None => "null".to_string(),
        };
        let taps: Vec<String> = self.taps.iter().map(|t| t.to_string()).collect();
        let text = format!(
            "{{\"rows\":{},\"first_row\":{},\"prompt_len\":{},\"taps\":[{}],\"row_bytes\":{},\"dtype\":\"{}\",\"top_k\":{},\"gap\":{}}}",
            o.rows,
            s.cached,
            s.prompt_len,
            taps.join(","),
            row_bytes,
            dtype,
            top,
            gap
        );
        self.create(&format!("{}.json", o.base), text.as_bytes())
    }

    /// A new file in the recorder's folder with these bytes; one already there is an error, never overwritten.
    fn create(&mut self, path: &str, bytes: &[u8]) -> Result<(), RecorderError> {
        let dir = self
            .space_dir
            .as_ref()
            .ok_or(RecorderError::Io(std::io::Error::other("recorder closed")))?;
        let mut f = create_in_dir(dir, path, O_WRONLY | O_CREAT | O_EXCL)?;
        f.write_all(bytes)?;
        Ok(())
    }

    /// Reply token j's logprob row (from cache row prompt_len - 1 + j): k u32 ids, then k f32 logprobs, zero-padded.
    fn top_k(&mut self, s: &Stream, o: &Open, k: u8) -> Result<(), RecorderError> {
        let k = k as usize;
        let mut out = vec![0u8; s.rows.len() * k * 8];
        for (i, row) in s.rows.iter().enumerate() {
            let at = &mut out[i * k * 8..];
            let n = (row.count as usize).min(k);
            let ids_bytes = unsafe {
                std::slice::from_raw_parts(row.ids.as_ptr() as *const u8, n * 4)
            };
            at[..n * 4].copy_from_slice(ids_bytes);
            let lp_bytes = unsafe {
                std::slice::from_raw_parts(row.logprobs.as_ptr() as *const u8, n * 4)
            };
            at[k * 4..k * 4 + n * 4].copy_from_slice(lp_bytes);
        }
        self.create(&format!("{}.top", o.base), &out)
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        self.deinit();
    }
}

/// A target whose prompt passes, verifies, one-token rounds and releases are also shown to the recorder.
pub struct Recorded {
    pub inner: Box<dyn Backend>,
    pub recorder: *mut Recorder,
}

impl Recorded {
    /// The target told the taps; the entries it gives forwarded, and only those.
    pub fn init(
        mut inner: Box<dyn Backend>,
        recorder: &mut Recorder,
    ) -> Result<Recorded, RecorderError> {
        recorder.attach(&mut *inner)?;
        Ok(Recorded { inner, recorder: recorder as *mut Recorder })
    }

    pub fn backend(&mut self) -> &mut dyn Backend {
        self
    }
}

impl Backend for Recorded {
    fn prefill(&mut self, s: &mut Stream) -> BackendResult<()> {
        self.inner.prefill(s)?;
        let rec = unsafe { &mut *self.recorder };
        rec.prompt(&mut *self.inner, s);
        Ok(())
    }

    fn prefill_step(&mut self, s: &mut Stream) -> BackendResult<bool> {
        if !self.inner.has_prefill_step() {
            return Err(crate::backend::BackendError::NoPrefillSteps.into());
        }
        let done = self.inner.prefill_step(s)?;
        if done {
            let rec = unsafe { &mut *self.recorder };
            rec.prompt(&mut *self.inner, s);
        }
        Ok(done)
    }

    fn has_prefill_step(&self) -> bool {
        self.inner.has_prefill_step()
    }

    fn first(&mut self, s: &mut Stream, position: u64) -> BackendResult<u64> {
        self.inner.first(s, position)
    }

    fn queue(&mut self, s: &mut Stream, feed: Feed, position: u64) -> BackendResult<u64> {
        let rec = unsafe { &mut *self.recorder };
        rec.untracked(s);
        self.inner.queue(s, feed, position)
    }

    fn read(&mut self, handle: u64) -> BackendResult<u32> {
        self.inner.read(handle)
    }

    fn verify(&mut self, windows: &[Window<'_>], out: &mut [Verified<'_>]) -> BackendResult<()> {
        let rec = unsafe { &mut *self.recorder };
        rec.before(&mut *self.inner, windows);
        self.inner.verify(windows, out)
    }

    fn keep(&mut self, windows: &[Window<'_>], paths: &[&[u32]]) -> BackendResult<()> {
        self.inner.keep(windows, paths)
    }

    fn draft(&mut self, requests: &[DraftRequest<'_>]) -> BackendResult<()> {
        self.inner.draft(requests)
    }

    fn unspeculate(&mut self, s: &Stream) -> BackendResult<()> {
        self.inner.unspeculate(s)
    }

    fn probabilities(&mut self, s: &Stream, out: &mut [f64]) -> BackendResult<bool> {
        self.inner.probabilities(s, out)
    }

    fn tree(&mut self, s: &Stream) -> BackendResult<Option<Held>> {
        self.inner.tree(s)
    }

    fn alternatives(&mut self, s: &Stream, out: &mut [Alternative]) -> BackendResult<usize> {
        self.inner.alternatives(s, out)
    }

    fn prepare_features(&mut self, taps: &[u32]) -> BackendResult<()> {
        self.inner.prepare_features(taps)
    }

    fn features(
        &mut self,
        s: &Stream,
        taps: &[u32],
        start: u64,
        count: u32,
    ) -> BackendResult<Features> {
        self.inner.features(s, taps, start, count)
    }

    fn has_features(&self) -> bool {
        self.inner.has_features()
    }

    fn first_row(&mut self, s: &Stream) -> BackendResult<Row> {
        self.inner.first_row(s)
    }

    fn first_masked(
        &mut self,
        s: &mut Stream,
        position: u64,
        mask: &[u32],
    ) -> BackendResult<u64> {
        self.inner.first_masked(s, position, mask)
    }

    fn held(&mut self, s: &Stream, out: &mut [u32]) -> BackendResult<()> {
        self.inner.held(s, out)
    }

    fn prompt_rows(&self) -> bool {
        self.inner.prompt_rows()
    }

    fn prefill_one(&self) -> bool {
        self.inner.prefill_one()
    }

    fn release(&mut self, s: &mut Stream) {
        let rec = unsafe { &mut *self.recorder };
        rec.finish(&mut *self.inner, s);
        self.inner.release(s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::c_void;
    use std::os::unix::fs::symlink;
    use std::sync::atomic::{AtomicU64, Ordering};

    use crate::backend::{BackendError, BackendResult};
    use crate::logprob::{Row, MAX_TOP};
    use crate::sampling::Sampling;
    use crate::stream::{Reuse, Spec};

    struct TempDir {
        path: String,
    }

    impl TempDir {
        fn new() -> TempDir {
            static NEXT: AtomicU64 = AtomicU64::new(0);
            let n = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("tf-lanes-recorder-{}-{}", std::process::id(), n))
                .to_string_lossy()
                .into_owned();
            std::fs::create_dir_all(&path).unwrap();
            TempDir { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    /// A host backend whose rows are the stream's own tokens (as the fake target's are).
    struct Mock {
        chunks: usize,
        has_features: bool,
        filling: bool,
        filled: usize,
        history: Vec<u32>,
        prepared: Vec<u32>,
        released: u32,
    }

    impl Mock {
        fn new() -> Mock {
            Mock {
                chunks: 0,
                has_features: true,
                filling: false,
                filled: 0,
                history: Vec::new(),
                prepared: Vec::new(),
                released: 0,
            }
        }

        fn stepped(chunks: usize) -> Mock {
            Mock { chunks, ..Mock::new() }
        }
    }

    impl Backend for Mock {
        fn prefill(&mut self, s: &mut Stream) -> BackendResult<()> {
            if s.reuse.saved.is_some() {
                s.cached = s.reuse.at;
            } else {
                s.cached = 0;
            }
            Ok(())
        }

        fn prefill_step(&mut self, s: &mut Stream) -> BackendResult<bool> {
            if !self.filling {
                self.filling = true;
                self.filled = if s.reuse.saved.is_some() {
                    s.cached = s.reuse.at;
                    s.reuse.at as usize
                } else {
                    0
                };
            }
            let total = s.prompt_len - self.filled;
            let step = if self.chunks > 0 {
                (total + self.chunks - 1) / self.chunks
            } else {
                total
            };
            let step = step.max(1);
            self.filled = (self.filled + step).min(s.prompt_len);
            Ok(self.filled >= s.prompt_len)
        }

        fn has_prefill_step(&self) -> bool {
            self.chunks > 0
        }

        fn first(&mut self, _s: &mut Stream, _position: u64) -> BackendResult<u64> {
            Ok(0)
        }

        fn queue(&mut self, _s: &mut Stream, _feed: Feed, _position: u64) -> BackendResult<u64> {
            Ok(0)
        }

        fn read(&mut self, _handle: u64) -> BackendResult<u32> {
            Ok(0)
        }

        fn verify(
            &mut self,
            _windows: &[Window<'_>],
            _out: &mut [Verified<'_>],
        ) -> BackendResult<()> {
            Ok(())
        }

        fn keep(&mut self, _windows: &[Window<'_>], _paths: &[&[u32]]) -> BackendResult<()> {
            Ok(())
        }

        fn draft(&mut self, _requests: &[DraftRequest<'_>]) -> BackendResult<()> {
            Ok(())
        }

        fn prepare_features(&mut self, taps: &[u32]) -> BackendResult<()> {
            self.prepared = taps.to_vec();
            Ok(())
        }

        fn features(
            &mut self,
            s: &Stream,
            _taps: &[u32],
            start: u64,
            count: u32,
        ) -> BackendResult<Features> {
            if !self.has_features {
                return Err(BackendError::NoFeatures.into());
            }
            let end = (start + count as u64) as usize;
            if end > s.context.len() {
                return Err("rows past context".into());
            }
            self.history = s.context[..end].to_vec();
            Ok(Features {
                buffer: self.history.as_ptr() as u64,
                offset: start * 4,
                rows: count,
                row_bytes: 4,
                space: Space::Host,
                device: 0,
                dtype: Dtype::U32,
                ready: Fence::None,
            })
        }

        fn has_features(&self) -> bool {
            self.has_features
        }

        fn reports_fill(&self) -> bool {
            true
        }

        fn release(&mut self, _s: &mut Stream) {
            self.released += 1;
        }
    }

    fn make_stream(
        prompt: &[u32],
        max_new: u32,
        drafts: bool,
        logprobs: Option<u8>,
        restored: u32,
        sampling: Option<Sampling>,
    ) -> Stream {
        let mut spec = Spec::default();
        spec.id = "s";
        spec.prompt = prompt;
        spec.max_new = max_new;
        spec.eos = &[96];
        spec.drafts = drafts;
        spec.logprobs = logprobs;
        spec.sampling = sampling;
        if restored > 0 {
            spec.reuse = Reuse {
                saved: Some(1 as *mut c_void),
                at: restored,
                ..Default::default()
            };
        }
        Stream::init(spec)
    }

    fn mock_row(token: u32, k: u8) -> Row {
        let mut ids = [0u32; MAX_TOP];
        let mut logprobs = [0f32; MAX_TOP];
        for i in 0..k as usize {
            ids[i] = (token + i as u32) % 90;
            logprobs[i] = -0.5 - i as f32;
        }
        Row { token, logprob: -0.5, count: k, ids, logprobs, rank: 0 }
    }

    fn next_token(s: &Stream) -> u32 {
        let sum: u64 = s.context.iter().map(|&t| t as u64).sum();
        ((sum.wrapping_mul(7).wrapping_add(s.context.len() as u64 * 3)) % 90) as u32
    }

    fn drive_rounds(backend: &mut dyn Backend, s: &mut Stream, logprobs: Option<u8>) {
        while !s.finished {
            let positions = [0u64];
            let win = Window::new(s, 0, 0, &[], None, &positions);
            let mut sampled = [0u32; 1];
            let mut drafts = [0u32; 1];
            let mut rows_out: Vec<Row> = Vec::new();
            let mut verified = if logprobs.is_some() {
                Verified::with_rows(&mut sampled, &mut drafts, &mut rows_out)
            } else {
                Verified::new(&mut sampled, &mut drafts)
            };
            backend.verify(&[win], std::slice::from_mut(&mut verified)).unwrap();
            let tok = next_token(s);
            let rows = match logprobs {
                Some(k) => vec![mock_row(tok, k)],
                None => Vec::new(),
            };
            s.commit(&[tok], &rows).unwrap();
            s.cache_len = s.context.len() as u64;
        }
    }

    struct Files {
        tok: Vec<u8>,
        pos: Vec<u8>,
        kind: Vec<u8>,
        st: Vec<u8>,
        json: String,
        top: Option<Vec<u8>>,
    }

    fn read_files(space: &str, base: &str) -> Files {
        let rd = |ext: &str| std::fs::read(format!("{}/{}.{}", space, base, ext)).unwrap();
        let top_path = format!("{}/{}.top", space, base);
        Files {
            tok: rd("tok"),
            pos: rd("pos"),
            kind: rd("kind"),
            st: rd("st"),
            json: String::from_utf8(rd("json")).unwrap(),
            top: std::fs::read(&top_path).ok(),
        }
    }

    fn json_field<'a>(json: &'a str, key: &str) -> &'a str {
        let pat = format!("\"{}\":", key);
        let at = json
            .find(&pat)
            .unwrap_or_else(|| panic!("no key {key} in {json}"))
            + pat.len();
        &json[at..]
    }

    fn json_u64(json: &str, key: &str) -> u64 {
        let rest = json_field(json, key);
        let end = rest.find(|c| c == ',' || c == '}').unwrap();
        rest[..end].parse().unwrap()
    }

    fn json_opt_str(json: &str, key: &str) -> Option<String> {
        let rest = json_field(json, key);
        if rest.starts_with("null") {
            None
        } else {
            let end = rest[1..].find('"').unwrap() + 1;
            Some(rest[1..end].to_string())
        }
    }

    fn json_u32s(json: &str, key: &str) -> Vec<u32> {
        let rest = json_field(json, key);
        let end = rest.find(']').unwrap();
        rest[1..end]
            .split(',')
            .filter(|s| !s.is_empty())
            .map(|s| s.parse().unwrap())
            .collect()
    }

    fn check_files(files: &Files, json: &str, s: &Stream, restored: u32, logprobs: Option<u8>) {
        let end = s.cache_len as usize;
        assert_eq!(json_u64(json, "rows"), end as u64 - restored as u64);
        assert_eq!(json_u64(json, "first_row"), restored as u64);
        assert_eq!(json_u64(json, "prompt_len"), s.prompt_len as u64);
        assert_eq!(json_u32s(json, "taps"), vec![30, 31]);
        assert_eq!(json_opt_str(json, "dtype").as_deref(), Some("u32"));
        assert_eq!(json_u64(json, "row_bytes"), 4);
        assert_eq!(json_opt_str(json, "gap"), None);
        let want = &s.context[restored as usize..end];
        let want_bytes =
            unsafe { std::slice::from_raw_parts(want.as_ptr() as *const u8, want.len() * 4) };
        assert_eq!(files.tok, want_bytes);
        assert_eq!(files.st, files.tok);
        let pos: Vec<u32> = files
            .pos
            .chunks_exact(4)
            .map(|c| u32::from_ne_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        let want_pos: Vec<u32> = (restored..end as u32).collect();
        assert_eq!(pos, want_pos);
        assert_eq!(files.kind.len(), end - restored as usize);
        for (i, &k) in files.kind.iter().enumerate() {
            let row = restored as usize + i;
            assert_eq!(k, u8::from(row >= s.prompt_len));
        }
        match logprobs {
            Some(k) => {
                assert_eq!(json_u64(json, "top_k"), k as u64);
                let top = files.top.as_ref().expect("top file");
                assert_eq!(top.len(), s.rows.len() * k as usize * 8);
                for (i, row) in s.rows.iter().enumerate() {
                    let at = &top[i * k as usize * 8..];
                    let want_ids = unsafe {
                        std::slice::from_raw_parts(row.ids.as_ptr() as *const u8, k as usize * 4)
                    };
                    assert_eq!(&at[..k as usize * 4], want_ids);
                }
            }
            None => {
                assert_eq!(json_u64(json, "top_k"), 0);
                assert!(files.top.is_none());
            }
        }
    }

    struct RunOut {
        stream: Stream,
        emitted: Vec<u32>,
        files: Option<Files>,
        json: Option<String>,
    }

    fn run_case(
        prompt: &[u32],
        max_new: u32,
        drafts: bool,
        logprobs: Option<u8>,
        restored: u32,
        chunks: usize,
        record: bool,
        sampling: Option<Sampling>,
    ) -> RunOut {
        let tmp = TempDir::new();
        let mut recorder = if record {
            let mut r = Recorder::init(&tmp.path, &[30, 31]).unwrap();
            r.floor = 0;
            Some(r)
        } else {
            None
        };
        let mock = if chunks > 0 { Mock::stepped(chunks) } else { Mock::new() };
        let mut backend: Box<dyn Backend> = if record {
            let recd = Recorded::init(Box::new(mock), recorder.as_mut().unwrap()).unwrap();
            Box::new(recd)
        } else {
            Box::new(mock)
        };
        let mut s = make_stream(prompt, max_new, drafts, logprobs, restored, sampling);
        if chunks > 0 {
            while !backend.prefill_step(&mut s).unwrap() {}
        } else {
            backend.prefill(&mut s).unwrap();
        }
        s.cache_len = s.prompt_len as u64;
        drive_rounds(&mut *backend, &mut s, logprobs);
        backend.release(&mut s);
        let emitted = s.emitted().to_vec();
        let (files, json) = if let Some(r) = recorder.as_ref() {
            let f = read_files(&r.space, "0");
            let j = f.json.clone();
            (Some(f), Some(j))
        } else {
            (None, None)
        };
        RunOut { stream: s, emitted, files, json }
    }

    const P1: [u32; 11] = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5];
    const P2: [u32; 13] = [2, 7, 1, 8, 2, 8, 1, 8, 2, 8, 4, 5, 9];
    const LONG: [u32; 20] = [
        3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4,
    ];

    #[test]
    fn recorded_replies_equal_unrecorded_ones_and_a_streams_files_hold_its_rows_drafted_plain_greedy_and_sampled()
    {
        let sampled = Some(Sampling::new(5));
        for sampling in [None, sampled] {
            for drafts in [true, false] {
                let plain = run_case(&P1, 40, drafts, None, 0, 0, false, sampling);
                let rec = run_case(&P1, 40, drafts, None, 0, 0, true, sampling);
                assert_eq!(plain.emitted, rec.emitted);
                check_files(
                    rec.files.as_ref().unwrap(),
                    rec.json.as_ref().unwrap(),
                    &rec.stream,
                    0,
                    None,
                );
            }
        }
    }

    #[test]
    fn shared_rounds_each_streams_files_hold_its_own_rows() {
        let tmp = TempDir::new();
        let mut recorder = Recorder::init(&tmp.path, &[30, 31]).unwrap();
        recorder.floor = 0;
        let mut recorded = Recorded::init(Box::new(Mock::new()), &mut recorder).unwrap();
        let mut streams = vec![
            make_stream(&P1, 40, true, None, 0, None),
            make_stream(&P2, 40, true, None, 0, Some(Sampling::new(5))),
            make_stream(&LONG, 40, false, None, 0, None),
        ];
        for s in streams.iter_mut() {
            recorded.prefill(s).unwrap();
            s.cache_len = s.prompt_len as u64;
        }
        for s in streams.iter_mut() {
            drive_rounds(&mut recorded, s, None);
            recorded.release(s);
        }
        for (i, s) in streams.iter().enumerate() {
            let files = read_files(&recorder.space, &i.to_string());
            let json = files.json.clone();
            check_files(&files, &json, s, 0, None);
        }
    }

    #[test]
    fn a_restored_prompts_files_start_at_the_first_row_the_pass_computed() {
        for restored in [12u32, 7] {
            let plain = run_case(&LONG, 40, true, None, restored, 0, false, None);
            let rec = run_case(&LONG, 40, true, None, restored, 0, true, None);
            assert_eq!(plain.emitted, rec.emitted);
            check_files(
                rec.files.as_ref().unwrap(),
                rec.json.as_ref().unwrap(),
                &rec.stream,
                restored,
                None,
            );
        }
    }

    #[test]
    fn logprob_rows_land_beside_the_rows_one_a_reply_token() {
        let plain = run_case(&P1, 40, true, Some(5), 0, 0, false, None);
        let rec = run_case(&P1, 40, true, Some(5), 0, 0, true, None);
        assert_eq!(plain.emitted, rec.emitted);
        check_files(
            rec.files.as_ref().unwrap(),
            rec.json.as_ref().unwrap(),
            &rec.stream,
            0,
            Some(5),
        );
        let sampled = Some(Sampling::new(5));
        let plain = run_case(&P2, 40, true, Some(3), 0, 0, false, sampled);
        let rec = run_case(&P2, 40, true, Some(3), 0, 0, true, sampled);
        assert_eq!(plain.emitted, rec.emitted);
        check_files(
            rec.files.as_ref().unwrap(),
            rec.json.as_ref().unwrap(),
            &rec.stream,
            0,
            Some(3),
        );
    }

    #[test]
    fn one_token_rounds_end_a_streams_rows_after_its_prompt_and_say_so() {
        let tmp = TempDir::new();
        let mut recorder = Recorder::init(&tmp.path, &[30, 31]).unwrap();
        recorder.floor = 0;
        let mut recorded = Recorded::init(Box::new(Mock::new()), &mut recorder).unwrap();
        let mut streams = vec![
            make_stream(&P1, 10, false, None, 0, None),
            make_stream(&P2, 10, false, None, 0, None),
        ];
        for s in streams.iter_mut() {
            recorded.prefill(s).unwrap();
            s.cache_len = s.prompt_len as u64;
            while !s.finished {
                recorded.queue(s, Feed::Value(7), s.cache_len).unwrap();
                s.commit(&[7], &[]).unwrap();
                s.cache_len = s.context.len() as u64;
            }
            recorded.release(s);
        }
        for (i, s) in streams.iter().enumerate() {
            let files = read_files(&recorder.space, &i.to_string());
            assert_eq!(json_u64(&files.json, "rows"), s.prompt_len as u64);
            assert_eq!(
                json_opt_str(&files.json, "gap").as_deref(),
                Some("a one-token round")
            );
            let want = unsafe {
                std::slice::from_raw_parts(s.context.as_ptr() as *const u8, s.prompt_len * 4)
            };
            assert_eq!(files.tok, want);
        }
    }

    #[test]
    fn a_prompt_filled_a_chunk_a_call_is_recorded_when_its_last_chunk_completes_one_chunk_and_several() {
        for chunks in [1usize, 3] {
            for restored in [0u32, 7] {
                let plain =
                    run_case(&LONG, 40, true, None, restored, chunks, false, None);
                let rec = run_case(&LONG, 40, true, None, restored, chunks, true, None);
                assert_eq!(plain.emitted, rec.emitted);
                check_files(
                    rec.files.as_ref().unwrap(),
                    rec.json.as_ref().unwrap(),
                    &rec.stream,
                    restored,
                    None,
                );
            }
        }
    }

    #[test]
    fn each_recorder_makes_its_own_new_folder_two_in_one_folder_and_a_link_where_one_would_go_never_followed()
    {
        let tmp = TempDir::new();
        let away = TempDir::new();
        let pid = std::process::id();
        let first = format!("{}-0", pid);
        symlink(&away.path, format!("{}/{}", tmp.path, first)).unwrap();
        let mut one = Recorder::init(&tmp.path, &[1]).unwrap();
        let mut two = Recorder::init(&tmp.path, &[1]).unwrap();
        assert_ne!(one.name, first);
        assert_ne!(two.name, first);
        assert_ne!(one.name, two.name);
        let p = format!("{}/0.tok", one.space);
        let f = OpenOptions::new().write(true).create_new(true).open(&p).unwrap();
        drop(f);
        assert!(OpenOptions::new().write(true).create_new(true).open(&p).is_err());
        assert!(std::fs::metadata(&two.space).is_ok());
        assert!(std::fs::metadata(format!("{}/0.tok", two.space)).is_err());
        assert!(std::fs::read_dir(&away.path).unwrap().next().is_none());
        one.deinit();
        two.deinit();
    }

    #[test]
    fn a_recorder_that_finds_every_name_taken_gives_up_once_owning_its_name() {
        let tmp = TempDir::new();
        let pid = std::process::id();
        for k in 0..3 {
            std::fs::create_dir(format!("{}/{}-{}", tmp.path, pid, k)).unwrap();
        }
        let err = Recorder::init_tries(&tmp.path, &[1], 3)
            .err()
            .expect("every name taken");
        assert!(matches!(err, RecorderError::PathAlreadyExists));
        let r = Recorder::init_tries(&tmp.path, &[1], 4).unwrap();
        assert_eq!(r.name, format!("{}-3", pid));
    }

    #[test]
    fn a_streams_files_are_only_ever_new_ones_links_planted_in_the_recorders_folder_are_not_written_through()
    {
        for name in ["0.tok", "0.st", "0.json"] {
            let tmp = TempDir::new();
            let away = format!("{}/away", tmp.path);
            std::fs::create_dir_all(&away).unwrap();
            let target = format!("{}/x", away);
            let mut recorder = Recorder::init(&tmp.path, &[30, 31]).unwrap();
            recorder.floor = 0;
            symlink(&target, format!("{}/{}", recorder.space, name)).unwrap();
            let mut recorded = Recorded::init(Box::new(Mock::new()), &mut recorder).unwrap();
            let mut s = make_stream(&P1, 40, true, None, 0, None);
            recorded.prefill(&mut s).unwrap();
            s.cache_len = s.prompt_len as u64;
            drive_rounds(&mut recorded, &mut s, None);
            recorded.release(&mut s);
            assert!(
                std::fs::read_dir(&away).unwrap().next().is_none(),
                "link {name} wrote through"
            );
            let plain = run_case(&P1, 40, true, None, 0, 0, false, None);
            assert_eq!(plain.emitted, s.emitted());
        }
    }

    #[test]
    fn a_target_that_gives_no_rows_cannot_be_recorded() {
        let tmp = TempDir::new();
        let mut recorder = Recorder::init(&tmp.path, &[1]).unwrap();
        let mut mock = Mock::new();
        mock.has_features = false;
        let err = Recorded::init(Box::new(mock), &mut recorder)
            .err()
            .expect("no features");
        assert!(matches!(err, RecorderError::NoFeatures));
    }
}
