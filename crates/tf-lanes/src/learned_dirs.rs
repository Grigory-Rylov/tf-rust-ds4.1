//! Bounded-name learned directories: both ranks plan the same identity deletions before either writes.

use std::ffi::{c_char, c_int, c_void, CString};
use std::fmt;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    LearnedDirectoryRead,
    LearnedDirectoryType,
    LearnedUnlink,
    Overflow,
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::LearnedDirectoryRead => write!(f, "learned directory read failed"),
            Error::LearnedDirectoryType => write!(f, "learned directory holds an unexpected entry type"),
            Error::LearnedUnlink => write!(f, "learned unlink failed"),
            Error::Overflow => write!(f, "learned size overflow"),
        }
    }
}

impl std::error::Error for Error {}

const DT_DIR: u8 = 4;
const DT_REG: u8 = 8;
const ENOENT: c_int = 2;
const EINTR: c_int = 4;
const O_RDONLY: c_int = 0;
#[cfg(target_os = "macos")]
const O_DIRECTORY: c_int = 0x100000;
#[cfg(not(target_os = "macos"))]
const O_DIRECTORY: c_int = 0o200000;
#[cfg(target_os = "macos")]
const O_NOFOLLOW: c_int = 0x100;
#[cfg(not(target_os = "macos"))]
const O_NOFOLLOW: c_int = 0o400000;
const SEEK_END: c_int = 2;

#[repr(C)]
struct DirOpaque {
    _private: [u8; 0],
}

#[repr(C)]
#[allow(dead_code)]
#[cfg(not(target_os = "macos"))]
struct Dirent {
    d_ino: u64,
    d_off: i64,
    d_reclen: u16,
    d_type: u8,
    d_name: [u8; 256],
}

#[repr(C)]
#[allow(dead_code)]
#[cfg(target_os = "macos")]
struct Dirent {
    d_ino: u64,
    d_seekoff: u64,
    d_reclen: u16,
    d_namlen: u16,
    d_type: u8,
    d_name: [u8; 1024],
}

extern "C" {
    fn opendir(name: *const c_char) -> *mut DirOpaque;
    fn fdopendir(fd: c_int) -> *mut DirOpaque;
    fn readdir(dir: *mut DirOpaque) -> *mut Dirent;
    fn closedir(dir: *mut DirOpaque) -> c_int;
    fn open(name: *const c_char, flags: c_int, ...) -> c_int;
    fn openat(dirfd: c_int, name: *const c_char, flags: c_int, ...) -> c_int;
    #[link_name = "unlink"]
    fn c_unlink(name: *const c_char) -> c_int;
    fn unlinkat(dirfd: c_int, name: *const c_char, flags: c_int) -> c_int;
    fn rmdir(name: *const c_char) -> c_int;
    fn lseek(fd: c_int, offset: i64, whence: c_int) -> i64;
    fn read(fd: c_int, buf: *mut c_void, count: usize) -> isize;
    fn close(fd: c_int) -> c_int;
    #[cfg(test)]
    fn mkdir(name: *const c_char, mode: u32) -> c_int;
}

fn errno() -> c_int {
    std::io::Error::last_os_error().raw_os_error().unwrap_or(0)
}

fn ent_name(ent: &Dirent) -> &[u8] {
    let len = ent.d_name.iter().position(|&b| b == 0).unwrap_or(ent.d_name.len());
    &ent.d_name[..len]
}

pub fn root_of(dir: &str) -> &str {
    match std::path::Path::new(dir).parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_str().unwrap_or("."),
        _ => ".",
    }
}

fn path(root: &str, id: u64) -> String {
    format!("{root}/{id:016x}")
}

fn is_current(keep: &str, id: u64) -> bool {
    use std::os::unix::ffi::OsStrExt;
    let formatted = format!("{id:016x}");
    match std::path::Path::new(keep).file_name() {
        Some(name) => name.as_bytes() == formatted.as_bytes(),
        None => false,
    }
}

pub fn next(root: &str, keep: &str, after: Option<u64>) -> Result<Option<u64>, Error> {
    let c_root = CString::new(root).map_err(|_| Error::LearnedDirectoryRead)?;
    let d = unsafe { opendir(c_root.as_ptr()) };
    if d.is_null() {
        return Err(Error::LearnedDirectoryRead);
    }
    let res = (|| {
        let mut out: Option<u64> = None;
        loop {
            let p = unsafe { readdir(d) };
            if p.is_null() {
                return Ok(out);
            }
            let ent = unsafe { &*p };
            let name = ent_name(ent);
            if name.len() != 16 {
                continue;
            }
            let s = match std::str::from_utf8(name) {
                Ok(s) => s,
                Err(_) => continue,
            };
            let id = match u64::from_str_radix(s, 16) {
                Ok(v) => v,
                Err(_) => continue,
            };
            if id == u64::MAX {
                return Err(Error::LearnedDirectoryType);
            }
            if ent.d_type != DT_DIR {
                return Err(Error::LearnedDirectoryType);
            }
            if is_current(keep, id) || after.map_or(false, |a| id <= a) {
                continue;
            }
            if out.map_or(true, |o| id < o) {
                out = Some(id);
            }
        }
    })();
    unsafe { closedir(d) };
    res
}

fn unlink_bytes(file: &[u8]) -> Result<(), Error> {
    let c = CString::new(file).map_err(|_| Error::LearnedUnlink)?;
    let rc = unsafe { c_unlink(c.as_ptr()) };
    if rc != 0 && errno() != ENOENT {
        return Err(Error::LearnedUnlink);
    }
    Ok(())
}

pub fn unlink(file: &str) -> Result<(), Error> {
    unlink_bytes(file.as_bytes())
}

fn is_hex_lower(c: u8) -> bool {
    c.is_ascii_digit() || (b'a'..=b'f').contains(&c)
}

fn state_key(name: &[u8]) -> Option<u64> {
    if name.len() < 16 {
        return None;
    }
    if !name[..16].iter().all(|&c| is_hex_lower(c)) {
        return None;
    }
    let suffix = &name[16..];
    if !(suffix == b".bin" || suffix == b".r0.bin" || suffix == b".r1.bin") {
        return None;
    }
    let s = std::str::from_utf8(&name[..16]).ok()?;
    u64::from_str_radix(s, 16).ok()
}

fn part_name(name: &[u8]) -> bool {
    if name == b"index.part" || name == b"pending.part" || name == b"used.part" {
        return true;
    }
    name.ends_with(b".part") && state_key(&name[..name.len() - 5]).is_some()
}

fn identity_name(name: &[u8]) -> bool {
    name.len() == 16 && name.iter().all(|&c| is_hex_lower(c))
}

fn unlink_at(fd: c_int, name: *const c_char) -> Result<(), Error> {
    let rc = unsafe { unlinkat(fd, name, 0) };
    if rc != 0 && errno() != ENOENT {
        return Err(Error::LearnedUnlink);
    }
    Ok(())
}

fn cleanup_identity(sub_fd: c_int, sub: *mut DirOpaque) -> Result<(), Error> {
    loop {
        let p = unsafe { readdir(sub) };
        if p.is_null() {
            return Ok(());
        }
        let ent = unsafe { &*p };
        let name = ent_name(ent);
        if ent.d_type == DT_REG && part_name(name) {
            unlink_at(sub_fd, ent.d_name.as_ptr() as *const c_char)?;
        }
    }
}

fn cleanup_root(fd: c_int, d: *mut DirOpaque) -> Result<(), Error> {
    loop {
        let p = unsafe { readdir(d) };
        if p.is_null() {
            return Ok(());
        }
        let ent = unsafe { &*p };
        let name = ent_name(ent);
        if ent.d_type == DT_REG && name == b"clock.part" {
            unlink_at(fd, ent.d_name.as_ptr() as *const c_char)?;
            continue;
        }
        if !identity_name(name) {
            continue;
        }
        if ent.d_type != DT_DIR {
            return Err(Error::LearnedDirectoryType);
        }
        let sub_fd = unsafe {
            openat(
                fd,
                ent.d_name.as_ptr() as *const c_char,
                O_RDONLY | O_DIRECTORY | O_NOFOLLOW,
                0u32,
            )
        };
        if sub_fd < 0 {
            return Err(Error::LearnedDirectoryRead);
        }
        let sub = unsafe { fdopendir(sub_fd) };
        if sub.is_null() {
            unsafe { close(sub_fd) };
            return Err(Error::LearnedDirectoryRead);
        }
        let res = cleanup_identity(sub_fd, sub);
        unsafe { closedir(sub) };
        res?;
    }
}

/// Only the configured root may be an alias; cleanup never follows an identity or file link.
pub fn cleanup_parts(root: &str) -> Result<(), Error> {
    let c_root = CString::new(root).map_err(|_| Error::LearnedDirectoryRead)?;
    let fd = unsafe { open(c_root.as_ptr(), O_RDONLY | O_DIRECTORY, 0u32) };
    if fd < 0 {
        return Err(Error::LearnedDirectoryRead);
    }
    let d = unsafe { fdopendir(fd) };
    if d.is_null() {
        unsafe { close(fd) };
        return Err(Error::LearnedDirectoryRead);
    }
    let res = cleanup_root(fd, d);
    unsafe { closedir(d) };
    res
}

pub trait MetaKey {
    fn key(&self) -> u64;
}

impl MetaKey for u64 {
    fn key(&self) -> u64 {
        *self
    }
}

/// Payloads have no token metadata to recover a lost index entry; only exact owned, unreferenced names go.
pub fn remove_unindexed<M: MetaKey>(dir: &str, metas: &[M]) -> Result<(), Error> {
    let c_dir = CString::new(dir).map_err(|_| Error::LearnedDirectoryRead)?;
    let fd = unsafe { open(c_dir.as_ptr(), O_RDONLY | O_DIRECTORY | O_NOFOLLOW, 0u32) };
    if fd < 0 {
        return Err(Error::LearnedDirectoryRead);
    }
    let d = unsafe { fdopendir(fd) };
    if d.is_null() {
        unsafe { close(fd) };
        return Err(Error::LearnedDirectoryRead);
    }
    let res = (|| {
        loop {
            let p = unsafe { readdir(d) };
            if p.is_null() {
                return Ok(());
            }
            let ent = unsafe { &*p };
            if ent.d_type != DT_REG {
                continue;
            }
            let name = ent_name(ent);
            let key = match state_key(name) {
                Some(k) => k,
                None => continue,
            };
            if metas.iter().any(|x| x.key() == key) {
                continue;
            }
            unlink_at(fd, ent.d_name.as_ptr() as *const c_char)?;
        }
    })();
    unsafe { closedir(d) };
    res
}

pub fn bytes(dir: &str) -> Result<u64, Error> {
    let c_dir = CString::new(dir).map_err(|_| Error::LearnedDirectoryRead)?;
    let d = unsafe { opendir(c_dir.as_ptr()) };
    if d.is_null() {
        return if errno() == ENOENT {
            Ok(0)
        } else {
            Err(Error::LearnedDirectoryRead)
        };
    }
    let res = (|| {
        let mut n: u64 = 0;
        loop {
            let p = unsafe { readdir(d) };
            if p.is_null() {
                return Ok(n);
            }
            let ent = unsafe { &*p };
            let name = ent_name(ent);
            if name == b"." || name == b".." {
                continue;
            }
            if ent.d_type != DT_REG {
                return Err(Error::LearnedDirectoryType);
            }
            let mut f: Vec<u8> = Vec::with_capacity(dir.len() + 1 + name.len() + 1);
            f.extend_from_slice(dir.as_bytes());
            f.push(b'/');
            f.extend_from_slice(name);
            f.push(0);
            let fd = unsafe { open(f.as_ptr() as *const c_char, O_RDONLY | O_NOFOLLOW, 0u32) };
            if fd < 0 {
                return Err(Error::LearnedDirectoryRead);
            }
            let end = unsafe { lseek(fd, 0, SEEK_END) };
            unsafe { close(fd) };
            if end < 0 {
                return Err(Error::LearnedDirectoryRead);
            }
            n = n.checked_add(end as u64).ok_or(Error::Overflow)?;
        }
    })();
    unsafe { closedir(d) };
    res
}

pub fn file_bytes(file: &str) -> Result<u64, Error> {
    let c = CString::new(file).map_err(|_| Error::LearnedDirectoryRead)?;
    let fd = unsafe { open(c.as_ptr(), O_RDONLY | O_NOFOLLOW, 0u32) };
    if fd < 0 {
        return if errno() == ENOENT {
            Ok(0)
        } else {
            Err(Error::LearnedDirectoryRead)
        };
    }
    let end = unsafe { lseek(fd, 0, SEEK_END) };
    unsafe { close(fd) };
    if end < 0 {
        return Err(Error::LearnedDirectoryRead);
    }
    Ok(end as u64)
}

pub fn other_bytes(root: &str, keep: &str, id: u64) -> Result<u64, Error> {
    if is_current(keep, id) {
        return Ok(0);
    }
    bytes(&path(root, id))
}

pub fn total_others(root: &str, keep: &str) -> Result<u64, Error> {
    let mut cursor: Option<u64> = None;
    let mut n: u64 = 0;
    while let Some(id) = next(root, keep, cursor)? {
        let b = other_bytes(root, keep, id)?;
        n = n.checked_add(b).ok_or(Error::Overflow)?;
        cursor = Some(id);
    }
    Ok(n)
}

pub fn total(root: &str) -> Result<u64, Error> {
    total_others(root, "-")
}

pub fn used(root: &str, id: u64) -> Result<u64, Error> {
    let f = format!("{root}/{id:016x}/used");
    let c = CString::new(f).map_err(|_| Error::LearnedDirectoryRead)?;
    let fd = unsafe { open(c.as_ptr(), O_RDONLY | O_NOFOLLOW, 0u32) };
    if fd < 0 {
        return if errno() == ENOENT {
            Ok(0)
        } else {
            Err(Error::LearnedDirectoryRead)
        };
    }
    let res = (|| {
        let mut data = [0u8; 8];
        let mut done: usize = 0;
        while done < data.len() {
            let count = unsafe {
                read(
                    fd,
                    data.as_mut_ptr().add(done) as *mut c_void,
                    data.len() - done,
                )
            };
            if count < 0 {
                if errno() == EINTR {
                    continue;
                }
                return Err(Error::LearnedDirectoryRead);
            }
            if count == 0 {
                return Ok(0); // A torn recency hint is oldest; it cannot make a learned payload valid.
            }
            done += count as usize;
        }
        Ok(u64::from_ne_bytes(data))
    })();
    unsafe { close(fd) };
    res
}

pub fn remove_other(root: &str, keep: &str, id: u64) -> Result<(), Error> {
    if is_current(keep, id) {
        return Ok(());
    }
    let dir = path(root, id);
    let _ = bytes(&dir)?;
    let c_dir = CString::new(dir.as_str()).map_err(|_| Error::LearnedDirectoryRead)?;
    let d = unsafe { opendir(c_dir.as_ptr()) };
    if d.is_null() {
        return if errno() == ENOENT {
            Ok(())
        } else {
            Err(Error::LearnedDirectoryRead)
        };
    }
    let res = (|| {
        loop {
            let p = unsafe { readdir(d) };
            if p.is_null() {
                return Ok(());
            }
            let ent = unsafe { &*p };
            let name = ent_name(ent);
            if name == b"." || name == b".." {
                continue;
            }
            if ent.d_type != DT_REG {
                return Err(Error::LearnedDirectoryType);
            }
            let mut f: Vec<u8> = Vec::with_capacity(dir.len() + 1 + name.len());
            f.extend_from_slice(dir.as_bytes());
            f.push(b'/');
            f.extend_from_slice(name);
            unlink_bytes(&f)?;
        }
    })();
    unsafe { closedir(d) };
    res?;
    let rc = unsafe { rmdir(c_dir.as_ptr()) };
    if rc != 0 && errno() != ENOENT {
        return Err(Error::LearnedUnlink);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn acknowledged_deletion_refuses_a_directory_and_accepts_an_absent_file() {
        let dir = format!("/tmp/tf-unlink-{}", std::process::id());
        let c_dir = CString::new(dir.as_str()).unwrap();
        assert_eq!(unsafe { mkdir(c_dir.as_ptr(), 0o700) }, 0);
        let result = std::panic::catch_unwind(|| {
            assert_eq!(unlink(&dir), Err(Error::LearnedUnlink));
            let missing = format!("{dir}/absent");
            unlink(&missing).unwrap();
        });
        unsafe { rmdir(c_dir.as_ptr()) };
        if let Err(panic) = result {
            std::panic::resume_unwind(panic);
        }
    }
}
