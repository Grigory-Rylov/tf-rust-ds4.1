//! Positional pack reads through bounded aligned scratch, or the original buffered descriptor.
//! Mirrors `pack_read.zig` + `core/direct_io.zig`.

use std::fs::{File, OpenOptions};
use std::io;
use std::os::fd::AsRawFd;
use std::os::unix::fs::{FileExt, OpenOptionsExt};
use std::path::Path;

pub const ALIGNMENT: usize = 4096;
pub const LIMIT: usize = 8 << 20;

/// Whether direct loader reads are on: `EngineConfig::load_direct` (`TF_LOAD_DIRECT=0` turns them off).
pub fn enabled(load_direct: bool) -> bool {
    load_direct
}

/// Bytes a read of `len` bytes at `offset` occupies once widened to aligned ends.
pub fn span(offset: u64, len: usize) -> usize {
    let lo = offset & !(ALIGNMENT as u64 - 1);
    let hi = (offset + len as u64 + ALIGNMENT as u64 - 1) & !(ALIGNMENT as u64 - 1);
    (hi - lo) as usize
}

/// The largest read whose span always fits a buffer of `bytes` (whatever its offset).
pub fn fits(bytes: usize) -> usize {
    bytes - 2 * ALIGNMENT
}

#[derive(thiserror::Error, Clone, Debug, PartialEq, Eq)]
pub enum PackReadError {
    #[error("ShortRead")]
    ShortRead,
    #[error("EndOfFile")]
    EndOfFile,
    #[error("ReadFailed")]
    ReadFailed,
    #[error("BufferTooSmall")]
    BufferTooSmall,
    #[error("FileNotFound")]
    FileNotFound,
    #[error("{0}")]
    Io(String),
}

impl From<io::Error> for PackReadError {
    fn from(e: io::Error) -> Self {
        match e.kind() {
            io::ErrorKind::NotFound => PackReadError::FileNotFound,
            io::ErrorKind::UnexpectedEof => PackReadError::ShortRead,
            _ => PackReadError::Io(e.to_string()),
        }
    }
}

#[cfg(target_os = "linux")]
const O_DIRECT_FLAG: libc::c_int = libc::O_DIRECT;
#[cfg(not(target_os = "linux"))]
const O_DIRECT_FLAG: libc::c_int = 0;

trait DirectIo {
    fn pread(&mut self, buf: &mut [u8], offset: u64) -> io::Result<usize>;
    fn disable_direct(&mut self) -> Result<(), PackReadError>;
}

fn read_span<T: DirectIo>(
    io: &mut T,
    buf: &mut [u8],
    offset: u64,
    len: usize,
    mut aligned: bool,
) -> Result<usize, PackReadError> {
    let lo = offset & !(ALIGNMENT as u64 - 1);
    let want = (offset + len as u64 - lo) as usize;
    let whole = span(offset, len);
    if whole > buf.len() {
        return Err(PackReadError::BufferTooSmall);
    }
    let mut got = 0usize;
    while got < want {
        let at = if aligned {
            got & !(ALIGNMENT - 1)
        } else {
            got
        };
        let ask = whole - at;
        let n = match io.pread(&mut buf[at..at + ask], lo + at as u64) {
            Ok(n) => n,
            Err(e) => {
                if e.kind() == io::ErrorKind::Interrupted || e.raw_os_error() == Some(libc::EINTR) {
                    continue;
                }
                if e.raw_os_error() == Some(libc::EINVAL) && aligned {
                    io.disable_direct()?;
                    aligned = false;
                    continue;
                }
                return Err(PackReadError::ReadFailed);
            }
        };
        if n == 0 {
            return Err(PackReadError::EndOfFile);
        }
        if n > ask {
            return Err(PackReadError::ReadFailed);
        }
        let next = at + n;
        if next <= got {
            return Err(PackReadError::EndOfFile);
        }
        got = next;
    }
    Ok((offset - lo) as usize)
}

struct DirectFile {
    file: File,
    direct: bool,
}

impl DirectIo for DirectFile {
    fn pread(&mut self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
        self.file.read_at(buf, offset)
    }

    fn disable_direct(&mut self) -> Result<(), PackReadError> {
        DirectFile::disable_direct(self)
    }
}

impl DirectFile {
    fn open(path: &Path) -> Result<Self, PackReadError> {
        if O_DIRECT_FLAG != 0 {
            let mut opts = OpenOptions::new();
            opts.read(true).custom_flags(O_DIRECT_FLAG);
            if let Ok(file) = opts.open(path) {
                return Ok(Self { file, direct: true });
            }
        }
        let file = File::open(path)?;
        Ok(Self {
            file,
            direct: false,
        })
    }

    /// Reads `len` bytes at `offset` as their aligned span into `buf`; returns the start index of the requested bytes.
    fn read(&mut self, buf: &mut [u8], offset: u64, len: usize) -> Result<usize, PackReadError> {
        let aligned = self.direct;
        read_span(self, buf, offset, len, aligned)
    }

    #[cfg(target_os = "linux")]
    fn disable_direct(&mut self) -> Result<(), PackReadError> {
        let fd = self.file.as_raw_fd();
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if flags < 0 || unsafe { libc::fcntl(fd, libc::F_SETFL, flags & !O_DIRECT_FLAG) } < 0 {
            return Err(PackReadError::ReadFailed);
        }
        self.direct = false;
        Ok(())
    }

    #[cfg(not(target_os = "linux"))]
    fn disable_direct(&mut self) -> Result<(), PackReadError> {
        self.direct = false;
        Ok(())
    }
}

enum Inner {
    Direct(DirectFile),
    Buffered(File),
}

pub struct Reader {
    inner: Inner,
    scratch: Vec<u8>,
    scratch_off: usize,
    scratch_len: usize,
}

impl Reader {
    /// Direct only when `enabled` and the file system took O_DIRECT; otherwise one buffered read per call.
    pub fn open(path: &Path, enabled: bool) -> Result<Reader, PackReadError> {
        if enabled {
            if let Ok(f) = DirectFile::open(path) {
                if f.direct {
                    return Ok(Self {
                        inner: Inner::Direct(f),
                        scratch: Vec::new(),
                        scratch_off: 0,
                        scratch_len: 0,
                    });
                }
            }
        }
        let file = File::open(path)?;
        Ok(Self::from_file(file))
    }

    pub fn from_file(file: File) -> Reader {
        Reader {
            inner: Inner::Buffered(file),
            scratch: Vec::new(),
            scratch_off: 0,
            scratch_len: 0,
        }
    }

    pub fn read(&mut self, out: &mut [u8], offset: u64) -> Result<(), PackReadError> {
        if out.len() == 0 {
            return Ok(());
        }
        match &mut self.inner {
            Inner::Buffered(file) => {
                file.read_exact_at(out, offset)?;
                Ok(())
            }
            Inner::Direct(file) => {
                if self.scratch_len == 0 {
                    let size = span(offset, out.len().min(fits(LIMIT)));
                    self.scratch = vec![0u8; size + ALIGNMENT];
                    let base = self.scratch.as_mut_ptr() as usize;
                    self.scratch_off = ((base + ALIGNMENT - 1) & !(ALIGNMENT - 1)) - base;
                    self.scratch_len = size;
                }
                let mut done = 0usize;
                while done < out.len() {
                    let at = offset + done as u64;
                    let room = self.scratch_len - (at as usize % ALIGNMENT);
                    let n = (out.len() - done).min(room);
                    let start = {
                        let buf = &mut self.scratch
                            [self.scratch_off..self.scratch_off + self.scratch_len];
                        file.read(buf, at, n).map_err(|e| match e {
                            PackReadError::EndOfFile => PackReadError::ShortRead,
                            other => other,
                        })?
                    };
                    let src = self.scratch_off + start;
                    out[done..done + n].copy_from_slice(&self.scratch[src..src + n]);
                    done += n;
                }
                Ok(())
            }
        }
    }

    /// The existing pack policy, restricted to this completed range; never a release of all mapped shards.
    pub fn drop_cache(&self, offset: u64, len: usize) {
        let file = match &self.inner {
            Inner::Direct(f) => &f.file,
            Inner::Buffered(f) => f,
        };
        crate::checkpoint_drop::range(file, offset, len);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn span_and_fits() {
        assert_eq!(span(0, 1), 4096);
        assert_eq!(span(4095, 2), 8192);
        assert_eq!(span(4096, 4096), 4096);
        assert_eq!(span(100, 2 * 4096), 3 * 4096);
        assert!(span(4095, fits(1 << 20)) <= 1 << 20);
    }

    #[derive(Clone)]
    enum Step {
        Bytes(usize),
        Err(i32),
    }

    struct Script {
        plan: Vec<Step>,
        offsets: Vec<u64>,
        i: usize,
        calls: usize,
        bad: bool,
        disabled: usize,
    }

    impl Script {
        fn new(plan: Vec<Step>) -> Self {
            Self {
                plan,
                offsets: Vec::new(),
                i: 0,
                calls: 0,
                bad: false,
                disabled: 0,
            }
        }
    }

    impl DirectIo for Script {
        fn pread(&mut self, buf: &mut [u8], offset: u64) -> io::Result<usize> {
            self.offsets.push(offset);
            self.calls += 1;
            if offset % ALIGNMENT as u64 != 0
                || buf.len() % ALIGNMENT != 0
                || buf.as_ptr() as usize % ALIGNMENT != 0
            {
                self.bad = true;
            }
            let step = self.plan.get(self.i).cloned().unwrap_or(Step::Bytes(buf.len()));
            self.i += 1;
            match step {
                Step::Err(code) => Err(io::Error::from_raw_os_error(code)),
                Step::Bytes(n) => {
                    let n = n.min(buf.len());
                    for (j, b) in buf[..n].iter_mut().enumerate() {
                        *b = ((offset as usize + j) % 251) as u8;
                    }
                    Ok(n)
                }
            }
        }

        fn disable_direct(&mut self) -> Result<(), PackReadError> {
            self.disabled += 1;
            Ok(())
        }
    }

    #[repr(align(4096))]
    struct Aligned([u8; 2 * ALIGNMENT]);

    #[test]
    fn short_direct_reads_retry_from_the_aligned_boundary() {
        let mut buf = Aligned([0u8; 2 * ALIGNMENT]);
        let mut script = Script::new(vec![Step::Bytes(100), Step::Bytes(ALIGNMENT)]);
        let start = read_span(&mut script, &mut buf.0[..ALIGNMENT], 0, ALIGNMENT, true).unwrap();
        assert_eq!(start, 0);
        assert!(!script.bad);
        assert_eq!(script.calls, 2);
        assert_eq!(script.offsets, vec![0, 0]);
        for (i, b) in buf.0[..ALIGNMENT].iter().enumerate() {
            assert_eq!(*b, (i % 251) as u8);
        }

        let mut wide = Aligned([0u8; 2 * ALIGNMENT]);
        let mut script = Script::new(vec![Step::Bytes(ALIGNMENT), Step::Bytes(ALIGNMENT)]);
        read_span(&mut script, &mut wide.0, 0, 2 * ALIGNMENT, true).unwrap();
        assert!(!script.bad);
        assert_eq!(script.offsets, vec![0, ALIGNMENT as u64]);
        assert_eq!(wide.0[ALIGNMENT], (ALIGNMENT % 251) as u8);
    }

    #[test]
    fn interrupted_and_refused_direct_reads_retry_or_fall_back_to_buffered() {
        let mut buf = Aligned([0u8; 2 * ALIGNMENT]);
        let mut script = Script::new(vec![
            Step::Err(libc::EINTR),
            Step::Err(libc::EINTR),
            Step::Bytes(ALIGNMENT),
        ]);
        read_span(&mut script, &mut buf.0, 0, ALIGNMENT, true).unwrap();
        assert_eq!(script.calls, 3);
        assert_eq!(script.offsets, vec![0, 0, 0]);
        assert_eq!(buf.0[7], 7);

        let mut buf = Aligned([0u8; 2 * ALIGNMENT]);
        let mut script = Script::new(vec![Step::Err(libc::EINVAL), Step::Bytes(ALIGNMENT)]);
        read_span(&mut script, &mut buf.0, 0, ALIGNMENT, true).unwrap();
        assert_eq!(script.disabled, 1);
        assert_eq!(script.calls, 2);
        assert_eq!(buf.0[9], 9);
    }

    #[test]
    fn end_of_file_bad_buffer_and_unaligned_offsets_follow_the_span_rules() {
        let mut buf = Aligned([0u8; 2 * ALIGNMENT]);
        let mut script = Script::new(vec![Step::Bytes(0)]);
        assert_eq!(
            read_span(&mut script, &mut buf.0, 0, ALIGNMENT, true).unwrap_err(),
            PackReadError::EndOfFile
        );
        let mut small = [0u8; 100];
        assert_eq!(
            read_span(&mut script, &mut small, 0, 1, false).unwrap_err(),
            PackReadError::BufferTooSmall
        );
        let mut wide = Aligned([0u8; 2 * ALIGNMENT]);
        let mut script = Script::new(vec![Step::Bytes(2 * ALIGNMENT)]);
        let start = read_span(&mut script, &mut wide.0, 12345, 1, true).unwrap();
        assert_eq!(
            start,
            (12345 - (12345 & !(ALIGNMENT as u64 - 1))) as usize
        );
        assert_eq!(wide.0[start], (12345 % 251) as u8);
    }
}
