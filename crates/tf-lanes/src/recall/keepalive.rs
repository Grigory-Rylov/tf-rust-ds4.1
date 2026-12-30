//! While no request runs, a thread commits a tiny command buffer every 400 ms so macOS keeps the model wired.
//! Port of `ref/keepalive.zig`.

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicI64, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;
use std::time::Instant;

/// One tick: a tiny command buffer on the engine's own queue, touching its residency sets if it holds any.
#[derive(Clone, Copy)]
pub struct Target {
    pub ctx: *mut c_void,
    pub tick: fn(*mut c_void),
}

/// The served interval: macOS unwires an idle model after 1-2 s, so a tick each 400 ms stays well inside it.
const SERVED_INTERVAL_NS: i64 = 400 * 1_000_000;

fn now_ns(start: Instant) -> i64 {
    start.elapsed().as_nanos() as i64
}

// SAFETY: the target's `ctx` stays alive until `stop` joins the thread (the caller's contract, as in Zig).
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

struct Shared {
    target: Target,
    interval_ns: AtomicI64,
    window_ns: AtomicI64,
    busy: AtomicU32,
    idle_since: AtomicI64,
    stopped: AtomicBool,
    start: Instant,
    wake: Mutex<()>,
    wake_cv: Condvar,
}

/// The ticker: commits every 400 ms while no request runs and `--keep-warm` seconds have not passed.
pub struct Keepalive {
    shared: Arc<Shared>,
    thread: Option<JoinHandle<()>>,
}

impl Keepalive {
    /// Starts the ticker for an engine's queue. The target must outlive `stop`.
    pub fn start(target: Target, window_ns: i64) -> Keepalive {
        Self::start_every(target, window_ns, SERVED_INTERVAL_NS)
    }

    /// `start` with its own tick interval, fixed before the thread first reads it.
    pub fn start_every(target: Target, window_ns: i64, interval_ns: i64) -> Keepalive {
        let start = Instant::now();
        let shared = Arc::new(Shared {
            target,
            interval_ns: AtomicI64::new(interval_ns),
            window_ns: AtomicI64::new(window_ns),
            busy: AtomicU32::new(0),
            idle_since: AtomicI64::new(now_ns(start)),
            stopped: AtomicBool::new(false),
            start,
            wake: Mutex::new(()),
            wake_cv: Condvar::new(),
        });
        let loop_shared = Arc::clone(&shared);
        let thread = std::thread::spawn(move || loop_thread(loop_shared));
        Keepalive {
            shared,
            thread: Some(thread),
        }
    }

    /// A request is running: the ticker stops committing until every request ended.
    pub fn begin(&self) {
        self.shared.busy.fetch_add(1, Ordering::AcqRel);
    }

    /// The request ended, any outcome: the keep-warm window restarts when the last request back calls this.
    pub fn end(&self) {
        self.shared.busy.fetch_sub(1, Ordering::AcqRel);
        self.shared
            .idle_since
            .store(now_ns(self.shared.start), Ordering::Release);
    }

    /// Whether a tick is due now: no request runs and the keep-warm window has not passed.
    pub fn due(&self, at: i64) -> bool {
        let window = self.shared.window_ns.load(Ordering::Acquire);
        if window <= 0 {
            return false;
        }
        self.shared.busy.load(Ordering::Acquire) == 0
            && at - self.shared.idle_since.load(Ordering::Acquire) <= window
    }

    /// Stops the thread and frees the ticker. Call before the engine's queue goes away.
    pub fn stop(mut self) {
        self.shared.stopped.store(true, Ordering::Release);
        self.shared.wake_cv.notify_all();
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn loop_thread(shared: Arc<Shared>) {
    while !shared.stopped.load(Ordering::Acquire) {
        // Sleep for one interval (woken by `stop`).
        let guard = shared.wake.lock().unwrap_or_else(|e| e.into_inner());
        let _ = shared
            .wake_cv
            .wait_timeout(guard, std::time::Duration::from_nanos(shared.interval_ns.load(Ordering::Acquire) as u64));
        if shared.stopped.load(Ordering::Acquire) {
            break;
        }
        let at = now_ns(shared.start);
        let window = shared.window_ns.load(Ordering::Acquire);
        let due = window > 0
            && shared.busy.load(Ordering::Acquire) == 0
            && at - shared.idle_since.load(Ordering::Acquire) <= window;
        if due {
            (shared.target.tick)(shared.target.ctx);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicU32;
    use std::time::Duration;

    struct Gated {
        commits: AtomicU32,
        gate: AtomicU32,
    }

    fn tick(ctx: *mut c_void) {
        // SAFETY: the test passes a Gated pointer as ctx.
        let g = unsafe { &*(ctx as *const Gated) };
        g.commits.fetch_add(1, Ordering::SeqCst);
        while g.gate.load(Ordering::Acquire) == 0 {
            std::thread::yield_now();
        }
    }

    fn until(value: &AtomicU32, want: u32) {
        for _ in 0..2000 {
            if value.load(Ordering::Acquire) >= want {
                return;
            }
            std::thread::yield_now();
            std::thread::sleep(Duration::from_millis(1));
        }
        panic!("timed out waiting for {want} ticks");
    }

    #[test]
    fn ticker_commits_while_idle_and_holds_while_a_request_runs() {
        let gated = Gated {
            commits: AtomicU32::new(0),
            gate: AtomicU32::new(0),
        };
        let k = Keepalive::start_every(
            Target {
                ctx: &gated as *const Gated as *mut c_void,
                tick,
            },
            900 * 1_000_000_000,
            10 * 1_000_000,
        );
        until(&gated.commits, 1);
        k.begin();
        gated.gate.store(1, Ordering::Release);
        let mut settled = false;
        for _ in 0..50 {
            std::thread::sleep(Duration::from_millis(5));
            if gated.commits.load(Ordering::Acquire) == 1 {
                settled = true;
                break;
            }
        }
        assert!(settled);
        for _ in 0..20 {
            std::thread::sleep(Duration::from_millis(5));
            assert_eq!(gated.commits.load(Ordering::Acquire), 1);
        }
        k.end();
        until(&gated.commits, 2);
        k.stop();
    }

    #[test]
    fn window_decides_due_without_a_thread() {
        let k = Keepalive {
            shared: Arc::new(Shared {
                target: Target {
                    ctx: std::ptr::null_mut(),
                    tick: |_| {},
                },
                interval_ns: AtomicI64::new(1),
                window_ns: AtomicI64::new(100),
                busy: AtomicU32::new(0),
                idle_since: AtomicI64::new(1000),
                stopped: AtomicBool::new(true),
                start: Instant::now(),
                wake: Mutex::new(()),
                wake_cv: Condvar::new(),
            }),
            thread: None,
        };
        assert!(k.due(1100));
        assert!(!k.due(1101));
        k.begin();
        assert!(!k.due(1050));
        k.end();
        assert!(k.due(k.shared.idle_since.load(Ordering::Acquire) + 50));
        k.shared.window_ns.store(0, Ordering::Release);
        assert!(!k.due(1000));
    }
}
