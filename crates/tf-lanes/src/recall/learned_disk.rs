//! Reserve learned-state writes above a free-disk floor, with bounded backoff after refusals or write failures.

use std::ffi::{c_char, c_int, c_long, CString};
use std::mem::MaybeUninit;

#[cfg(target_os = "linux")]
type Count = u64;
#[cfg(not(target_os = "linux"))]
type Count = u32;

#[cfg(target_os = "linux")]
const STATVFS_TAIL: usize = 24;
#[cfg(not(target_os = "linux"))]
const STATVFS_TAIL: usize = 0;

#[repr(C)]
#[allow(dead_code)]
struct Statvfs {
    bsize: u64,
    frsize: u64,
    blocks: Count,
    bfree: Count,
    bavail: Count,
    files: Count,
    ffree: Count,
    favail: Count,
    fsid: u64,
    flag: u64,
    namemax: u64,
    tail: [u8; STATVFS_TAIL],
}

#[repr(C)]
#[allow(dead_code)]
struct Timespec {
    sec: c_long,
    nsec: c_long,
}

extern "C" {
    fn statvfs(path: *const c_char, result: *mut Statvfs) -> c_int;
    fn clock_gettime(clock_id: c_int, tp: *mut Timespec) -> c_int;
}

#[cfg(target_os = "macos")]
const CLOCK_MONOTONIC: c_int = 6;
#[cfg(not(target_os = "macos"))]
const CLOCK_MONOTONIC: c_int = 1;

pub fn available(dir: &str) -> Option<u64> {
    let path = CString::new(dir).ok()?;
    let mut stat = MaybeUninit::<Statvfs>::zeroed();
    if unsafe { statvfs(path.as_ptr(), stat.as_mut_ptr()) } != 0 {
        return None;
    }
    let stat = unsafe { stat.assume_init() };
    stat.frsize.checked_mul(stat.bavail as u64)
}

fn now() -> Option<u64> {
    let mut t = MaybeUninit::<Timespec>::zeroed();
    if unsafe { clock_gettime(CLOCK_MONOTONIC, t.as_mut_ptr()) } != 0 {
        return None;
    }
    let t = unsafe { t.assume_init() };
    if t.sec < 0 {
        return None;
    }
    Some(t.sec as u64)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdmissionResult {
    Ready,
    Refused,
    Quiet,
}

pub struct Admission {
    pub floor: u64,
    pub reserved: u64,
    pub failures: u8,
    pub retry_at: u64,
    pub failed_free: Option<u64>,
    pub free: fn(&str) -> Option<u64>,
    pub clock: fn() -> Option<u64>,
}

impl Default for Admission {
    fn default() -> Self {
        Self {
            floor: 4 << 30,
            reserved: 0,
            failures: 0,
            retry_at: 0,
            failed_free: None,
            free: available,
            clock: now,
        }
    }
}

impl Admission {
    pub fn waiting(&self, dir: &str) -> bool {
        let tick = match (self.clock)() {
            Some(t) => t,
            None => return true,
        };
        let free = (self.free)(dir);
        let increased = match (free, self.failed_free) {
            (Some(n), Some(old)) => n > old,
            _ => false,
        };
        tick < self.retry_at && !increased
    }

    pub fn shortfall(&self, dir: &str, bytes: u64) -> Option<u64> {
        (self.clock)()?;
        let need = self.floor.checked_add(self.reserved)?;
        let full = need.checked_add(bytes)?;
        let free = (self.free)(dir)?;
        Some(full.saturating_sub(free))
    }

    pub fn refuse(&mut self, dir: &str) {
        let space = (self.free)(dir);
        self.block(space);
    }

    pub fn reserve(&mut self, dir: &str, bytes: u64) -> AdmissionResult {
        let space = (self.free)(dir);
        let changed = match (space, self.failed_free) {
            (Some(n), Some(old)) => n > old,
            _ => false,
        };
        let tick = match (self.clock)() {
            Some(t) => t,
            None => return self.block(space),
        };
        if tick < self.retry_at && !changed {
            return AdmissionResult::Quiet;
        }
        let need = match self.floor.checked_add(self.reserved) {
            Some(n) => n,
            None => return self.block(space),
        };
        let full = match need.checked_add(bytes) {
            Some(n) => n,
            None => return self.block(space),
        };
        if space.is_none() || space.unwrap() < full {
            return self.block(space);
        }
        self.reserved += bytes;
        AdmissionResult::Ready
    }

    fn block(&mut self, space: Option<u64>) -> AdmissionResult {
        self.failed_free = space;
        self.failures = self.failures.saturating_add(1).min(7);
        let wait = (1u64 << (self.failures - 1)).min(60);
        self.retry_at = (self.clock)().unwrap_or(0).saturating_add(wait);
        AdmissionResult::Refused
    }

    pub fn finish(&mut self, dir: &str, bytes: u64, success: bool) {
        assert!(self.reserved >= bytes);
        self.reserved -= bytes;
        if success {
            self.failures = 0;
            self.retry_at = 0;
            self.failed_free = None;
        } else {
            let space = (self.free)(dir);
            self.block(space);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::Mutex;

    static SPACE: Mutex<Option<u64>> = Mutex::new(Some(110));
    static TICK: AtomicU64 = AtomicU64::new(100);

    fn fake_free(_: &str) -> Option<u64> {
        *SPACE.lock().unwrap()
    }

    fn fake_clock() -> Option<u64> {
        Some(TICK.load(Ordering::SeqCst))
    }

    #[test]
    fn disk_floor_unknown_space_overflow_reservations_and_bounded_write_failure_retries() {
        let mut a = Admission {
            floor: 100,
            free: fake_free,
            clock: fake_clock,
            ..Default::default()
        };
        assert_eq!(a.reserve(".", 10), AdmissionResult::Ready);
        assert_eq!(a.reserve(".", 1), AdmissionResult::Refused);
        a.finish(".", 10, false);
        assert_eq!(a.reserve(".", 10), AdmissionResult::Quiet);
        *SPACE.lock().unwrap() = Some(120);
        assert_eq!(a.reserve(".", 10), AdmissionResult::Ready);
        a.finish(".", 10, true);
        *SPACE.lock().unwrap() = None;
        assert_eq!(a.reserve(".", 1), AdmissionResult::Refused);
        TICK.fetch_add(100, Ordering::SeqCst);
        *SPACE.lock().unwrap() = Some(u64::MAX);
        assert_eq!(a.reserve(".", u64::MAX), AdmissionResult::Refused);
        for _ in 0..20 {
            TICK.fetch_add(100, Ordering::SeqCst);
            let _ = a.reserve(".", u64::MAX);
        }
        assert_eq!(TICK.load(Ordering::SeqCst) + 60, a.retry_at);
        assert_eq!(a.reserved, 0);
    }

    #[test]
    fn real_statvfs_fails_closed_for_a_missing_directory() {
        assert!(available("/this-directory-does-not-exist").is_none());
        assert!(available(".").is_some());
        let expected = if cfg!(target_os = "linux") { 112 } else { 64 };
        assert_eq!(std::mem::size_of::<Statvfs>(), expected);
    }
}
