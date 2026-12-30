//! Row block and state files: payload, a state's tokens, then a trailer; read past the page cache and checked first.
//!
//! Port of `ref/rows_file.zig`.

use std::fs::{File, OpenOptions};
use std::io::{self, Write};
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::os::unix::io::AsRawFd;

use crate::rows_chain::Name;
use crate::rows_store::RowsError;
use crate::wyhash::Wyhash;

const MAGIC: u32 = 0x42524654; // "TFRB"
const VERSION: u32 = 1;

/// Offsets, lengths and buffers of uncached reads align to this (a Mac's VM page; Linux O_DIRECT needs 4 KiB of it).
pub const ALIGNMENT: usize = 16384;

#[cfg(target_os = "linux")]
const O_DIRECT: i32 = 0o40000;
#[cfg(target_os = "macos")]
const O_NOFOLLOW: i32 = 0x100;
#[cfg(not(target_os = "macos"))]
const O_NOFOLLOW: i32 = 0o400000;
#[cfg(target_os = "macos")]
const O_CLOEXEC: i32 = 0x1000000;
#[cfg(not(target_os = "macos"))]
const O_CLOEXEC: i32 = 0o2000000;
#[cfg(target_os = "macos")]
const F_NOCACHE: i32 = 48;

#[cfg(target_os = "linux")]
extern "C" {
    fn posix_fadvise(fd: i32, offset: i64, len: i64, advice: i32) -> i32;
}
#[cfg(target_os = "macos")]
extern "C" {
    fn fcntl(fd: i32, cmd: i32, ...) -> i32;
}

const TRAILER_SIZE: usize = 96;

/// A file's kind, as stored in its trailer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Block = 1,
    State = 2,
}

/// Every file's last 96 bytes: what it is, its sizes and hashes, its name and (a state) its position.
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Trailer {
    pub magic: u32,
    pub version: u32,
    pub kind: u32,
    pub flags: u32,
    pub payload: u64,
    pub payload_hash: u64,
    pub meta: u64,
    pub meta_hash: u64,
    pub name: Name,
    pub at: u32,
    pub block: u32,
    pub reserved: u64,
}

impl Default for Trailer {
    fn default() -> Self {
        Self {
            magic: MAGIC,
            version: VERSION,
            kind: 0,
            flags: 0,
            payload: 0,
            payload_hash: 0,
            meta: 0,
            meta_hash: 0,
            name: [0u8; 32],
            at: 0,
            block: 0,
            reserved: 0,
        }
    }
}

/// An aligned staging buffer (Zig's `Stage`), owned by whoever allocated it.
pub struct Stage {
    ptr: *mut u8,
    cap: usize,
}

impl Stage {
    pub fn new(bytes: u64) -> Result<Stage, RowsError> {
        let total = align_up(std::cmp::max(bytes, 1), ALIGNMENT as u64) as usize;
        let layout =
            std::alloc::Layout::from_size_align(total, ALIGNMENT).map_err(|_| RowsError::RowsStage)?;
        // SAFETY: `total` is nonzero and the layout is valid.
        let ptr = unsafe { std::alloc::alloc(layout) };
        if ptr.is_null() {
            return Err(RowsError::RowsStage);
        }
        Ok(Stage { ptr, cap: total })
    }

    pub fn ptr(&self) -> *mut u8 {
        self.ptr
    }

    pub fn cap(&self) -> usize {
        self.cap
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        if self.cap == 0 {
            return &mut [];
        }
        // SAFETY: `ptr` is a live allocation of `cap` bytes for `&mut self`.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.cap) }
    }

    pub fn as_slice(&self) -> &[u8] {
        if self.cap == 0 {
            return &[];
        }
        // SAFETY: `ptr` is a live allocation of `cap` bytes for `&self`.
        unsafe { std::slice::from_raw_parts(self.ptr, self.cap) }
    }
}

impl Default for Stage {
    fn default() -> Self {
        Stage {
            ptr: std::ptr::NonNull::<u8>::dangling().as_ptr(),
            cap: 0,
        }
    }
}

impl Drop for Stage {
    fn drop(&mut self) {
        if self.cap > 0 {
            if let Ok(layout) = std::alloc::Layout::from_size_align(self.cap, ALIGNMENT) {
                // SAFETY: `ptr` was allocated with this layout in `Stage::new`.
                unsafe { std::alloc::dealloc(self.ptr, layout) };
            }
        }
    }
}

fn align_up(x: u64, align: u64) -> u64 {
    (x + align - 1) & !(align - 1)
}

fn align_down(x: u64, align: u64) -> u64 {
    x & !(align - 1)
}

/// A staging buffer that holds `bytes` read in aligned spans.
pub fn stage(bytes: u64) -> Result<Stage, RowsError> {
    Stage::new(bytes)
}

/// A file's path: `dir`/`stem``ext` (and `.part` while it is written).
pub fn path(dir: &str, stem: &str, ext: &str, part: bool) -> String {
    format!(
        "{dir}/{stem}{ext}{}",
        if part { ".part" } else { "" }
    )
}

/// One file written front to back through a `.part` name (0600, past the page cache), renamed into place last.
pub struct Writer {
    file: Option<File>,
    tmp: String,
    hash: Wyhash,
    payload: u64,
}

impl Writer {
    pub fn open(dir: &str, stem: &str, ext: &str) -> Result<Writer, RowsError> {
        let tmp = path(dir, stem, ext, true);
        let mut opts = OpenOptions::new();
        opts.write(true)
            .create(true)
            .truncate(true)
            .custom_flags(O_NOFOLLOW | O_CLOEXEC)
            .mode(0o600);
        let file = opts.open(&tmp).map_err(|_| RowsError::RowsWrite)?;
        #[cfg(target_os = "macos")]
        {
            // SAFETY: `file` is open; F_NOCACHE takes one int argument.
            let _ = unsafe { fcntl(file.as_raw_fd(), F_NOCACHE, 1) };
        }
        Ok(Writer {
            file: Some(file),
            tmp,
            hash: Wyhash::init(0),
            payload: 0,
        })
    }

    /// Payload bytes, appended.
    pub fn append(&mut self, bytes: &[u8]) -> Result<(), RowsError> {
        self.hash.update(bytes);
        let file = self.file.as_mut().ok_or(RowsError::RowsWrite)?;
        file.write_all(bytes).map_err(|_| RowsError::RowsWrite)?;
        self.payload += bytes.len() as u64;
        Ok(())
    }

    /// The metadata pieces and the trailer, then (a state) fsync, then the rename that makes it a file of the store.
    pub fn finish(
        &mut self,
        trailer: Trailer,
        pieces: &[&[u8]],
        sync: bool,
    ) -> Result<u64, RowsError> {
        let result = self.finish_inner(trailer, pieces, sync);
        if result.is_err() {
            self.abort();
        }
        result
    }

    fn finish_inner(
        &mut self,
        mut trailer: Trailer,
        pieces: &[&[u8]],
        sync: bool,
    ) -> Result<u64, RowsError> {
        trailer.payload = self.payload;
        trailer.payload_hash = self.hash.finalize();
        let mut mh = Wyhash::init(1);
        for m in pieces {
            mh.update(m);
            let file = self.file.as_mut().ok_or(RowsError::RowsWrite)?;
            file.write_all(m).map_err(|_| RowsError::RowsWrite)?;
            trailer.meta += m.len() as u64;
        }
        trailer.meta_hash = mh.finalize();
        {
            // SAFETY: `Trailer` is `#[repr(C)]` with no padding (96 bytes) and the slice borrows it.
            let tbytes = unsafe {
                std::slice::from_raw_parts(
                    &trailer as *const Trailer as *const u8,
                    std::mem::size_of::<Trailer>(),
                )
            };
            let file = self.file.as_mut().ok_or(RowsError::RowsWrite)?;
            file.write_all(tbytes).map_err(|_| RowsError::RowsWrite)?;
        }
        let file = self.file.take().ok_or(RowsError::RowsWrite)?;
        if sync && file.sync_all().is_err() {
            return Err(RowsError::RowsWrite);
        }
        #[cfg(target_os = "linux")]
        {
            let _ = file.sync_data();
            // SAFETY: `file` is open; POSIX_FADV_DONTNEED = 4.
            let _ = unsafe { posix_fadvise(file.as_raw_fd(), 0, 0, 4) };
        }
        drop(file);
        let dest = match self.tmp.strip_suffix(".part") {
            Some(d) => d.to_string(),
            None => self.tmp.clone(),
        };
        if std::fs::rename(&self.tmp, &dest).is_err() {
            let _ = std::fs::remove_file(&self.tmp);
            return Err(RowsError::RowsWrite);
        }
        Ok(trailer.payload + trailer.meta + TRAILER_SIZE as u64)
    }

    /// A write given up: the `.part` file goes.
    pub fn abort(&mut self) {
        self.file.take();
        if !self.tmp.is_empty() {
            let _ = std::fs::remove_file(&self.tmp);
        }
    }
}

fn read_at_retry(file: &File, buf: &mut [u8], at: u64) -> Result<usize, RowsError> {
    loop {
        match file.read_at(buf, at) {
            Ok(n) => return Ok(n),
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return Err(RowsError::RowsRead),
        }
    }
}

fn open_file(file: &str) -> Result<File, RowsError> {
    #[cfg(target_os = "linux")]
    {
        let mut opts = OpenOptions::new();
        opts.read(true)
            .custom_flags(O_CLOEXEC | O_NOFOLLOW | O_DIRECT);
        if let Ok(f) = opts.open(file) {
            return Ok(f);
        }
    }
    let mut opts = OpenOptions::new();
    opts.read(true).custom_flags(O_CLOEXEC | O_NOFOLLOW);
    let f = opts.open(file).map_err(|_| RowsError::RowsMissing)?;
    #[cfg(target_os = "macos")]
    {
        // SAFETY: `f` is open; F_NOCACHE takes one int argument.
        let _ = unsafe { fcntl(f.as_raw_fd(), F_NOCACHE, 1) };
    }
    Ok(f)
}

/// An open file of the store and its checked trailer.
#[derive(Debug)]
pub struct Opened {
    file: Option<File>,
    pub trailer: Trailer,
}

impl Opened {
    pub fn close(&mut self) {
        self.file = None;
    }
}

/// `file` opened past the page cache, its trailer read and checked against its size, kind and (when given) its name.
pub fn open(file: &str, kind: Kind, name: Option<&Name>) -> Result<Opened, RowsError> {
    let f = open_file(file)?;
    let end = f
        .metadata()
        .map_err(|_| RowsError::RowsRead)?
        .len();
    if end < TRAILER_SIZE as u64 {
        return Err(RowsError::RowsRead);
    }
    let at = end - TRAILER_SIZE as u64;
    let lo = align_down(at, 4096);
    let span = align_up(end - lo, 4096);
    let mut raw = Stage::new((TRAILER_SIZE + 2 * 4096) as u64)?;
    let buf = raw.as_mut_slice();
    if span > buf.len() as u64 {
        return Err(RowsError::RowsRead);
    }
    let got = read_at_retry(&f, &mut buf[..span as usize], lo)?;
    if got < (end - lo) as usize {
        return Err(RowsError::RowsRead);
    }
    let mut t = Trailer::default();
    let off = (at - lo) as usize;
    // SAFETY: `Trailer` is `#[repr(C)]` and `off + TRAILER_SIZE` is inside `buf` (the read covered the file tail).
    unsafe {
        std::ptr::copy_nonoverlapping(
            buf[off..].as_ptr(),
            &mut t as *mut Trailer as *mut u8,
            TRAILER_SIZE,
        );
    }
    if t.magic != MAGIC || t.version != VERSION || t.kind != kind as u32 {
        return Err(RowsError::RowsRead);
    }
    if t.payload
        .checked_add(t.meta)
        .and_then(|x| x.checked_add(TRAILER_SIZE as u64))
        != Some(end)
    {
        return Err(RowsError::RowsRead);
    }
    if let Some(want) = name {
        if &t.name != want {
            return Err(RowsError::RowsRead);
        }
    }
    Ok(Opened {
        file: Some(f),
        trailer: t,
    })
}

/// The payload into `into` (aligned reads from offset 0), checked against its hash; the bytes are its first `payload`.
pub fn payload<'a>(o: &Opened, into: &'a mut [u8]) -> Result<&'a [u8], RowsError> {
    let file = o.file.as_ref().ok_or(RowsError::RowsRead)?;
    let n = o.trailer.payload;
    let span = align_up(n, ALIGNMENT as u64);
    if span > into.len() as u64 {
        return Err(RowsError::RowsStage);
    }
    let mut done: u64 = 0;
    while done < n {
        // past the payload the read may run into the metadata or come back short at the file's end
        let from = align_down(done, 4096); // a short O_DIRECT read resumes on an aligned boundary
        let want = std::cmp::min(span - from, 1 << 30) as usize;
        let r = read_at_retry(file, &mut into[from as usize..from as usize + want], from)?;
        if r == 0 {
            return Err(RowsError::RowsRead);
        }
        let next = from + r as u64;
        if next <= done {
            return Err(RowsError::RowsRead);
        }
        done = next;
    }
    let out = &into[..n as usize];
    if Wyhash::hash(0, out) != o.trailer.payload_hash {
        return Err(RowsError::RowsHash);
    }
    Ok(out)
}

/// The metadata (a state's tokens, spans and starts), checked against its hash.
pub fn meta(o: &Opened) -> Result<Vec<u8>, RowsError> {
    let file = o.file.as_ref().ok_or(RowsError::RowsRead)?;
    let mut m = vec![0u8; o.trailer.meta as usize];
    if !read_unaligned(file, &mut m, o.trailer.payload) {
        return Err(RowsError::RowsRead);
    }
    let mut mh = Wyhash::init(1);
    mh.update(&m);
    if mh.finalize() != o.trailer.meta_hash {
        return Err(RowsError::RowsHash);
    }
    Ok(m)
}

#[repr(C, align(4096))]
struct Bounce([u8; 64 * 1024]);

/// `dest.len` bytes at `at` of `file`, through an aligned bounce buffer (O_DIRECT allows no other).
fn read_unaligned(file: &File, dest: &mut [u8], at: u64) -> bool {
    let mut bounce = Bounce([0u8; 64 * 1024]);
    let b = &mut bounce.0;
    let mut done: usize = 0;
    while done < dest.len() {
        let pos = at + done as u64;
        let lo = align_down(pos, 4096);
        let skip = (pos - lo) as usize;
        let want = std::cmp::min(dest.len() - done, b.len() - skip);
        let span = align_up((skip + want) as u64, 4096) as usize;
        let mut got: usize = 0;
        while got < skip + want {
            let n = loop {
                match file.read_at(&mut b[got..got + (span - got)], lo + got as u64) {
                    Ok(n) => break n,
                    Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                    Err(_) => return false,
                }
            };
            if n == 0 {
                return false;
            }
            got += n;
        }
        dest[done..done + want].copy_from_slice(&b[skip..skip + want]);
        done += want;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> String {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = format!("/tmp/tf-rows-{}-{}-{}", tag, std::process::id(), n);
        let _ = std::fs::remove_dir_all(&dir);
        let mut b = std::fs::DirBuilder::new();
        std::os::unix::fs::DirBuilderExt::mode(&mut b, 0o700);
        b.create(&dir).unwrap();
        dir
    }

    #[test]
    fn trailer_is_96_bytes() {
        assert_eq!(std::mem::size_of::<Trailer>(), 96);
    }

    #[test]
    fn a_block_file_reads_back_byte_for_byte_and_a_flipped_byte_a_cut_tail_or_another_name_is_refused() {
        let dir = temp_dir("file");
        let body: Vec<u8> = (0..70_000u32).map(|i| (i * 31 + 7) as u8).collect();
        let name: Name = [5u8; 32];
        let mut w = Writer::open(&dir, "b", ".blk").unwrap();
        w.append(&body[..1000]).unwrap();
        w.append(&body[1000..]).unwrap();
        let bytes = w
            .finish(
                Trailer {
                    kind: Kind::Block as u32,
                    name,
                    ..Default::default()
                },
                &[],
                false,
            )
            .unwrap();
        assert_eq!(bytes, body.len() as u64 + 96);
        let file = path(&dir, "b", ".blk", false);
        let mut s = stage(body.len() as u64).unwrap();
        {
            let mut o = open(&file, Kind::Block, Some(&name)).unwrap();
            let got = payload(&o, s.as_mut_slice()).unwrap();
            assert_eq!(got, &body[..]);
            o.close();
        }
        assert_eq!(
            open(&file, Kind::Block, Some(&[6u8; 32])).unwrap_err(),
            RowsError::RowsRead
        );
        assert_eq!(
            open(&file, Kind::State, None).unwrap_err(),
            RowsError::RowsRead
        );
        {
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(&file)
                .unwrap();
            f.write_at(b"X", 12345).unwrap();
        }
        {
            let o = open(&file, Kind::Block, Some(&name)).unwrap();
            assert_eq!(
                payload(&o, s.as_mut_slice()).unwrap_err(),
                RowsError::RowsHash
            );
        }
        {
            let f = OpenOptions::new().write(true).open(&file).unwrap();
            f.set_len(5000).unwrap();
        }
        assert_eq!(
            open(&file, Kind::Block, Some(&name)).unwrap_err(),
            RowsError::RowsRead
        );
        let _ = std::fs::remove_file(&file);
        let _ = std::fs::remove_dir(&dir);
    }

    #[test]
    fn a_state_files_metadata_reads_back_checked_and_an_aborted_write_leaves_nothing() {
        let dir = temp_dir("meta");
        let tokens = [1u32, 2, 3, 4, 5];
        let token_bytes: Vec<u8> = tokens
            .iter()
            .flat_map(|t| t.to_ne_bytes())
            .collect();
        let mut w = Writer::open(&dir, "s", ".st").unwrap();
        w.append(b"own bytes").unwrap();
        w.finish(
            Trailer {
                kind: Kind::State as u32,
                name: [1u8; 32],
                at: 4,
                ..Default::default()
            },
            &[&token_bytes],
            true,
        )
        .unwrap();
        let file = path(&dir, "s", ".st", false);
        let mut o = open(&file, Kind::State, None).unwrap();
        assert_eq!(o.trailer.at, 4);
        let m = meta(&o).unwrap();
        assert_eq!(m, token_bytes);
        o.close();
        let mut gone = Writer::open(&dir, "g", ".st").unwrap();
        gone.append(b"half").unwrap();
        gone.abort();
        let part = path(&dir, "g", ".st", true);
        assert_eq!(
            open(&part, Kind::State, None).unwrap_err(),
            RowsError::RowsMissing
        );
        let _ = std::fs::remove_file(&file);
        let _ = std::fs::remove_dir(&dir);
    }
}
