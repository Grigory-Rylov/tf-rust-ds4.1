//! Linux page-cache advice waits for TP load readiness; mappings can discard their own PTEs while peers still read the file.
//! Mirrors `core/checkpoint_drop.zig`.

use std::fs::File;
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::fs::MetadataExt;
use std::sync::{LazyLock, Mutex};

const ENABLED: bool = cfg!(target_os = "linux");

struct Queue {
    users: usize,
    failed: bool,
    files: Vec<(u128, File)>,
}

impl Queue {
    fn hold(&mut self, file: &File) -> bool {
        if self.users == 0 {
            return false;
        }
        let Ok(id) = identity(file) else {
            return true;
        };
        if self.files.iter().any(|(entry_id, _)| *entry_id == id) {
            return true;
        }
        let Ok(copy) = copy_file(file) else {
            return true;
        };
        self.files.push((id, copy));
        true
    }

    fn end(&mut self, success: bool) {
        self.failed |= !success;
        self.users -= 1;
        if self.users > 0 {
            return;
        }
        if !self.failed {
            for (_, file) in &self.files {
                advise(file);
            }
        }
        self.files.clear();
    }
}

static PENDING: LazyLock<Mutex<Queue>> = LazyLock::new(|| {
    Mutex::new(Queue {
        users: 0,
        failed: false,
        files: Vec::new(),
    })
});

fn lock() -> std::sync::MutexGuard<'static, Queue> {
    PENDING.lock().unwrap_or_else(|e| e.into_inner())
}

fn identity(file: &File) -> std::io::Result<u128> {
    let meta = file.metadata()?;
    Ok((meta.dev() as u128) << 64 | meta.ino() as u128)
}

fn copy_file(file: &File) -> std::io::Result<File> {
    let fd = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_DUPFD_CLOEXEC, 0) };
    if fd < 0 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(unsafe { File::from_raw_fd(fd) })
}

#[cfg(target_os = "linux")]
fn advise(file: &File) {
    unsafe {
        libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_DONTNEED);
    }
}

#[cfg(not(target_os = "linux"))]
fn advise(_: &File) {}

#[cfg(target_os = "linux")]
fn advise_range(file: &File, offset: u64, len: usize) {
    unsafe {
        libc::posix_fadvise(
            file.as_raw_fd(),
            offset as libc::off_t,
            len as libc::off_t,
            libc::POSIX_FADV_DONTNEED,
        );
    }
}

#[cfg(not(target_os = "linux"))]
fn advise_range(_: &File, _: u64, _: usize) {}

/// One TP load's deferred advice. A refusal or failed rendezvous keeps the page cache for ranks still loading.
pub struct Load {
    active: bool,
}

impl Load {
    pub fn begin(tp: bool) -> Load {
        if !ENABLED || !tp {
            return Load { active: false };
        }
        let mut q = lock();
        if q.users == 0 {
            q.failed = false;
        }
        q.users += 1;
        Load { active: true }
    }

    pub fn finish(mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        lock().end(true);
    }

    pub fn finish_after<T, E>(mut self, f: impl FnOnce() -> Result<T, E>) -> Result<T, E> {
        let result = f();
        if self.active {
            self.active = false;
            lock().end(result.is_ok());
        }
        result
    }
}

/// A load-only file's full cache is advised once the TP load finishes.
pub fn drop(file: &File) {
    if !ENABLED {
        return;
    }
    let held = lock().hold(file);
    if !held {
        advise(file);
    }
}

/// Range hash/read advice is suppressed during TP; the final owner selects only load-only files for the queue.
pub fn range(file: &File, offset: u64, len: usize) {
    if !ENABLED {
        return;
    }
    let deferring = lock().users > 0;
    if !deferring {
        advise_range(file, offset, len);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn tp_load_defers_and_finishes_cache_advice() {
        let path = std::env::temp_dir().join(format!("tf-drop-{}", std::process::id()));
        let mut f = File::options()
            .read(true)
            .write(true)
            .create(true)
            .truncate(true)
            .open(&path)
            .unwrap();
        f.write_all(&[7u8; 8192]).unwrap();
        let read = File::open(&path).unwrap();
        let load = Load::begin(true);
        drop(&read);
        range(&read, 0, 4096);
        let ok = load.finish_after(|| Ok::<_, ()>(1));
        assert_eq!(ok, Ok(1));
        let _ = std::fs::remove_file(&path);
    }
}
