//! Bytes this process holds in device and pinned host buffers, and the device peak since the last reset.
//! Mirrors the counters of `cuda/memory.zig`.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Usage {
    pub device: u64,
    pub host: u64,
    pub peak: u64,
}

struct Counters {
    device: AtomicU64,
    host: AtomicU64,
    peak: AtomicU64,
    lock: Mutex<()>,
}

impl Counters {
    const fn new() -> Self {
        Self {
            device: AtomicU64::new(0),
            host: AtomicU64::new(0),
            peak: AtomicU64::new(0),
            lock: Mutex::new(()),
        }
    }

    fn usage(&self, reset_peak: bool) -> Usage {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let now = self.device.load(Ordering::Relaxed);
        if reset_peak {
            self.peak.store(now, Ordering::Relaxed);
        }
        Usage {
            device: now,
            host: self.host.load(Ordering::Relaxed),
            peak: now.max(self.peak.load(Ordering::Relaxed)),
        }
    }

    fn held_device(&self, n: usize) {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let now = self.device.fetch_add(n as u64, Ordering::Relaxed) + n as u64;
        self.peak.fetch_max(now, Ordering::Relaxed);
    }

    fn freed_device(&self, n: usize) {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self
            .device
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                Some(v.saturating_sub(n as u64))
            });
    }

    fn held_host(&self, n: usize) {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.host.fetch_add(n as u64, Ordering::Relaxed);
    }

    fn freed_host(&self, n: usize) {
        let _guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        let _ = self
            .host
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |v| {
                Some(v.saturating_sub(n as u64))
            });
    }
}

static GLOBAL: Counters = Counters::new();

/// The counts now; `reset_peak` starts a new peak at the current device bytes.
pub fn usage(reset_peak: bool) -> Usage {
    GLOBAL.usage(reset_peak)
}

pub fn held_device(n: usize) {
    GLOBAL.held_device(n);
}

pub fn freed_device(n: usize) {
    GLOBAL.freed_device(n);
}

pub fn held_host(n: usize) {
    GLOBAL.held_host(n);
}

pub fn freed_host(n: usize) {
    GLOBAL.freed_host(n);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usage_counts_held_bytes_and_the_device_peak() {
        let c = Counters::new();
        let before = c.usage(true);
        c.held_device(1000);
        c.held_host(24);
        c.freed_device(1000);
        let after = c.usage(false);
        assert_eq!(before.device, after.device);
        assert_eq!(before.host + 24, after.host);
        assert_eq!(before.device + 1000, after.peak);
        assert_eq!(before.device, c.usage(true).peak);
        c.freed_host(24);
        assert_eq!(c.usage(false).host, before.host);
    }

    #[test]
    fn freeing_more_than_held_saturates_without_poisoning_the_peak() {
        let c = Counters::new();
        c.held_device(100);
        c.held_host(10);
        c.freed_device(500);
        c.freed_host(50);
        assert_eq!(
            c.usage(false),
            Usage {
                device: 0,
                host: 0,
                peak: 100,
            }
        );
        c.held_device(50);
        assert_eq!(
            c.usage(false),
            Usage {
                device: 50,
                host: 0,
                peak: 100,
            }
        );
    }
}
