//! Monotonic time for a reply's timings, in nanoseconds and seconds.
//! Mirrors `clock.zig`.

pub fn now_ns() -> i128 {
    let mut ts = libc::timespec {
        tv_sec: 0,
        tv_nsec: 0,
    };
    let rc = unsafe { libc::clock_gettime(libc::CLOCK_MONOTONIC, &mut ts) };
    if rc != 0 {
        return 0;
    }
    ts.tv_sec as i128 * 1_000_000_000 + ts.tv_nsec as i128
}

pub fn seconds(ns: i128) -> f64 {
    ns as f64 / 1e9
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seconds_converts_nanoseconds_and_clock_is_monotonic() {
        assert_eq!(seconds(1_500_000_000), 1.5);
        assert_eq!(seconds(0), 0.0);
        let first = now_ns();
        let second = now_ns();
        assert!(second >= first);
        assert!(first > 0);
    }
}
