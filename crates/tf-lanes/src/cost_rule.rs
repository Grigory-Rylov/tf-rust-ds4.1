//! Timings steer windows, never bits; retain each entry's fastest run and retime outliers.
//! Port of `ref/lanes/cost_rule.zig`.

/// Timed runs an entry keeps the fastest of, after one untimed.
pub const REPS: usize = 7;
/// An entry timed more than this fraction under the one before it is noise.
pub const DIP: f64 = 0.03;
/// A table this far from the reference at any entry is timed a second time.
pub const DRIFT: f64 = 0.15;

/// A timer: `time(i)` times entry `i` once, in ms.
pub trait Time {
    type Error;
    fn time(&self, i: usize) -> Result<f64, Self::Error>;
}

/// What runs after each width is sampled (head sampling or chain levels).
pub trait AfterWidth {
    type Error;
    fn after_width(&mut self, i: usize) -> Result<(), Self::Error>;
}

/// The fastest of `reps` runs after one untimed.
pub fn fastest<C: Time>(ctx: &C, i: usize) -> Result<f64, C::Error> {
    let _ = ctx.time(i)?;
    let mut best = f64::INFINITY;
    for _ in 0..REPS {
        let t = ctx.time(i)?;
        best = best.min(t);
    }
    Ok(best)
}

/// Retime both entries around a dip up to twice, retaining their faster values.
pub fn smooth<C: Time>(ctx: &C, ms: &mut [f64]) -> Result<(), C::Error> {
    for _ in 0..2 {
        let mut dipped = false;
        for i in 1..ms.len() {
            if ms[i] >= ms[i - 1] * (1.0 - DIP) {
                continue;
            }
            ms[i - 1] = ms[i - 1].min(fastest(ctx, i - 1)?);
            ms[i] = ms[i].min(fastest(ctx, i)?);
            dipped = true;
        }
        if !dipped {
            return Ok(());
        }
    }
    Ok(())
}

/// True when any entry is more than `drift` from the reference's, or the reference has another shape.
pub fn drifted(ms: &[f64], reference: &[f64]) -> bool {
    if ms.len() != reference.len() {
        return true;
    }
    for (&m, &r) in ms.iter().zip(reference.iter()) {
        if !(r > 0.0) || changed(m, r) {
            return true;
        }
    }
    false
}

/// Compare a measured cost with its reference without imposing a positive-reference policy.
pub fn changed(ms: f64, reference: f64) -> bool {
    (ms - reference).abs() > DRIFT * reference
}

/// A second full pass, each entry keeping its faster value.
pub fn again<C: Time>(ctx: &C, ms: &mut [f64]) -> Result<(), C::Error> {
    for (i, m) in ms.iter_mut().enumerate() {
        *m = m.min(fastest(ctx, i)?);
    }
    Ok(())
}

/// Sample each width, then the observer; retries retain each width's faster value.
pub fn measure_widths<W: Time, O: AfterWidth<Error = W::Error>>(
    windows: &W,
    observer: &mut O,
    ms: &mut [f64],
    keep: bool,
) -> Result<(), W::Error> {
    for (i, m) in ms.iter_mut().enumerate() {
        let value = fastest(windows, i)?;
        *m = if keep { m.min(value) } else { value };
        observer.after_width(i)?;
    }
    Ok(())
}

struct HeadObserver<'a, H> {
    heads: &'a H,
    enabled: bool,
    best: f64,
}

impl<H: Time> AfterWidth for HeadObserver<'_, H> {
    type Error = H::Error;

    fn after_width(&mut self, _: usize) -> Result<(), H::Error> {
        if self.enabled {
            let t = self.heads.time(0)?;
            self.best = self.best.min(t);
        }
        Ok(())
    }
}

/// Sample the head between widths, keeping its whole-pass minimum; retries retain each entry's faster value.
pub fn measure<W: Time, H: Time<Error = W::Error>>(
    windows: &W,
    heads: &H,
    ms: &mut [f64],
    head_ms: Option<&mut f64>,
    keep: bool,
) -> Result<(), W::Error> {
    let enabled = head_ms.is_some();
    let mut observer = HeadObserver { heads, enabled, best: f64::INFINITY };
    measure_widths(windows, &mut observer, ms, keep)?;
    if let Some(h) = head_ms {
        *h = if keep { (*h).min(observer.best) } else { observer.best };
    }
    Ok(())
}

/// Keep independent minima for one- and eight-level chains sampled between widths.
pub struct ChainLevel<T> {
    pub timer: T,
    pub best: [f64; 2],
}

impl<T> ChainLevel<T> {
    pub fn new(timer: T) -> Self {
        Self { timer, best: [f64::INFINITY; 2] }
    }

    pub fn level(&self) -> f64 {
        (self.best[1] - self.best[0]) / 7.0
    }
}

impl<T: Time> AfterWidth for ChainLevel<T> {
    type Error = T::Error;

    fn after_width(&mut self, _: usize) -> Result<(), T::Error> {
        for (levels, best) in [1usize, 8].into_iter().zip(self.best.iter_mut()) {
            let t = self.timer.time(levels)?;
            *best = best.min(t);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;

    use super::*;

    #[derive(Debug, PartialEq, Eq)]
    enum TestError {
        UnexpectedHead,
        LevelRejected,
    }

    #[derive(Default)]
    struct Script {
        runs: Vec<Vec<f64>>,
        next: RefCell<Vec<usize>>,
    }

    impl Time for Script {
        type Error = TestError;

        fn time(&self, i: usize) -> Result<f64, TestError> {
            let mut next = self.next.borrow_mut();
            let at = next[i];
            next[i] += 1;
            Ok(self.runs[i][at])
        }
    }

    #[test]
    fn an_entry_keeps_its_fastest_timed_run_never_the_untimed_one() {
        let s = Script {
            runs: vec![vec![1.0, 9.0, 5.0, 6.0, 4.5, 7.0, 8.0, 5.0]],
            next: RefCell::new(vec![0]),
        };
        assert_eq!(fastest(&s, 0).unwrap(), 4.5);
        assert_eq!(s.next.borrow()[0], 8);
    }

    #[test]
    fn a_dip_times_both_entries_again_and_keeps_the_faster_values_a_real_dip_stays() {
        let s = Script {
            runs: vec![vec![4.0; 8], vec![6.0; 8]],
            next: RefCell::new(vec![0, 0]),
        };
        let mut ms = [6.5, 6.0];
        smooth(&s, &mut ms).unwrap();
        assert_eq!(ms, [4.0, 6.0]);
        let real = Script {
            runs: vec![vec![6.5; 16], vec![6.0; 16]],
            next: RefCell::new(vec![0, 0]),
        };
        let mut kept = [6.5, 6.0];
        smooth(&real, &mut kept).unwrap();
        assert_eq!(kept, [6.5, 6.0]);
        assert_eq!(real.next.borrow()[0], 16);
    }

    #[test]
    fn drift_is_any_entry_more_than_15_percent_from_the_reference_or_another_shape() {
        assert!(!drifted(&[10.0, 20.0], &[11.0, 18.0]));
        assert!(drifted(&[10.0, 20.0], &[10.0, 24.0]));
        assert!(drifted(&[10.0], &[10.0, 20.0]));
        assert!(drifted(&[10.0], &[0.0]));
    }

    struct CostScript {
        at: usize,
        window_calls: usize,
        head_calls: usize,
        events: Vec<u8>,
        retry: bool,
        reject_head: bool,
    }

    impl Default for CostScript {
        fn default() -> Self {
            Self {
                at: 0,
                window_calls: 0,
                head_calls: 0,
                events: Vec::new(),
                retry: false,
                reject_head: false,
            }
        }
    }

    impl CostScript {
        fn record(&mut self, event: u8) {
            self.events.push(event);
        }
    }

    struct CostWindows {
        script: *mut CostScript,
    }

    impl Time for CostWindows {
        type Error = TestError;

        fn time(&self, i: usize) -> Result<f64, TestError> {
            let s = unsafe { &mut *self.script };
            s.at = i;
            s.window_calls += 1;
            s.record(i as u8);
            Ok(if s.retry {
                if i == 0 {
                    12.0
                } else {
                    18.0
                }
            } else if i == 0 {
                10.0
            } else {
                20.0
            })
        }
    }

    struct CostHeads {
        script: *mut CostScript,
    }

    impl Time for CostHeads {
        type Error = TestError;

        fn time(&self, _: usize) -> Result<f64, TestError> {
            let s = unsafe { &mut *self.script };
            s.head_calls += 1;
            s.record(255);
            if s.reject_head {
                return Err(TestError::UnexpectedHead);
            }
            Ok(if s.at == 0 {
                if s.retry {
                    0.35
                } else {
                    0.34
                }
            } else {
                0.61
            })
        }
    }

    #[test]
    fn the_head_is_sampled_once_between_widths_and_keeps_the_pass_minimum() {
        let mut s = CostScript::default();
        let mut ms = [0.0f64; 3];
        let mut head = 0.0;
        let sp = &mut s as *mut CostScript;
        measure(
            &CostWindows { script: sp },
            &CostHeads { script: sp },
            &mut ms,
            Some(&mut head),
            false,
        )
        .unwrap();
        assert_eq!(head, 0.34);
        assert_eq!(s.head_calls, 3);
        assert_eq!(s.window_calls, 24);
        for width in 0..3 {
            let start = width * (REPS + 2);
            for &event in &s.events[start..start + REPS + 1] {
                assert_eq!(event, width as u8);
            }
            assert_eq!(s.events[start + REPS + 1], 255);
        }
    }

    #[test]
    fn an_end_only_slow_stretch_cannot_set_the_head_level() {
        let mut s = CostScript::default();
        let mut ms = [0.0f64; 2];
        let mut head = 0.0;
        let sp = &mut s as *mut CostScript;
        measure(
            &CostWindows { script: sp },
            &CostHeads { script: sp },
            &mut ms,
            Some(&mut head),
            false,
        )
        .unwrap();
        assert_eq!(ms, [10.0, 20.0]);
        assert_eq!(head, 0.34);
    }

    #[test]
    fn head_only_drift_retries_the_head_and_windows_while_retaining_faster_values() {
        let mut s = CostScript::default();
        let mut ms = [0.0f64; 2];
        let mut head = 0.5;
        let sp = &mut s as *mut CostScript;
        measure(&CostWindows { script: sp }, &CostHeads { script: sp }, &mut ms, None, false)
            .unwrap();
        assert!(!drifted(&ms, &[10.0, 20.0]));
        assert!(drifted(&[head], &[0.34]));
        s.retry = true;
        let sp = &mut s as *mut CostScript;
        measure(
            &CostWindows { script: sp },
            &CostHeads { script: sp },
            &mut ms,
            Some(&mut head),
            true,
        )
        .unwrap();
        assert_eq!(ms, [10.0, 18.0]);
        assert_eq!(head, 0.35);
        assert_eq!(s.head_calls, 2);
        s.retry = false;
        s.at = 1;
        head = 0.2;
        let sp = &mut s as *mut CostScript;
        measure(
            &CostWindows { script: sp },
            &CostHeads { script: sp },
            &mut ms,
            Some(&mut head),
            true,
        )
        .unwrap();
        assert_eq!(head, 0.2);
    }

    #[test]
    fn headless_passes_never_invoke_the_head_timer_and_head_errors_propagate() {
        let mut s = CostScript { reject_head: true, ..Default::default() };
        let mut ms = [0.0f64; 2];
        let sp = &mut s as *mut CostScript;
        measure(&CostWindows { script: sp }, &CostHeads { script: sp }, &mut ms, None, false)
            .unwrap();
        assert_eq!(s.head_calls, 0);
        let mut head = 0.0;
        let sp = &mut s as *mut CostScript;
        let result = measure(
            &CostWindows { script: sp },
            &CostHeads { script: sp },
            &mut ms,
            Some(&mut head),
            false,
        );
        assert_eq!(result.unwrap_err(), TestError::UnexpectedHead);
    }

    const ROWS: usize = 3;

    #[derive(Clone, Copy, Default)]
    struct Raw {
        verify: [f64; ROWS + 1],
        level: f64,
    }

    #[derive(Clone)]
    struct CudaScript {
        values: [[f64; 64]; ROWS],
        calls: [usize; ROWS],
        chains: [[f64; 2]; ROWS],
        chain_at: usize,
        events: Vec<u8>,
        reject_level: bool,
    }

    impl CudaScript {
        fn init(base: [f64; ROWS], after: [f64; ROWS]) -> Self {
            let mut values = [[0.0f64; 64]; ROWS];
            for row in 0..ROWS {
                for i in 0..64 {
                    values[row][i] = if i % 8 == 0 {
                        0.001
                    } else {
                        let v = if i < 8 { base[row] } else { after[row] };
                        v + ((i - 1) % 7) as f64
                    };
                }
            }
            Self {
                values,
                calls: [0; ROWS],
                chains: [[2.0, 16.0], [4.0, 11.0], [3.0, 13.0]],
                chain_at: 0,
                events: Vec::new(),
                reject_level: false,
            }
        }

        fn record(&mut self, event: u8) {
            self.events.push(event);
        }
    }

    struct CudaWindows {
        s: *mut CudaScript,
    }

    impl Time for CudaWindows {
        type Error = TestError;

        fn time(&self, i: usize) -> Result<f64, TestError> {
            let s = unsafe { &mut *self.s };
            let at = s.calls[i];
            s.calls[i] += 1;
            s.record((i + 1) as u8);
            Ok(s.values[i][at])
        }
    }

    struct CudaChains {
        s: *mut CudaScript,
    }

    impl Time for CudaChains {
        type Error = TestError;

        fn time(&self, levels: usize) -> Result<f64, TestError> {
            let s = unsafe { &mut *self.s };
            s.record((100 + levels) as u8);
            if s.reject_level {
                return Err(TestError::LevelRejected);
            }
            let value = s.chains[s.chain_at][if levels == 1 { 0 } else { 1 }];
            if levels == 8 {
                s.chain_at += 1;
            }
            Ok(value)
        }
    }

    fn legacy_fastest(w: &CudaWindows, i: usize) -> Result<f64, TestError> {
        let mut best = f64::INFINITY;
        for j in 0..8 {
            let value = w.time(i)?;
            if j > 0 {
                best = best.min(value);
            }
        }
        Ok(best)
    }

    fn legacy(s: *mut CudaScript, raw: &mut Raw, keep: bool) -> Result<(), TestError> {
        let w = CudaWindows { s };
        let h = CudaChains { s };
        let mut chains = [f64::INFINITY; 2];
        for r in 1..=ROWS {
            let value = legacy_fastest(&w, r - 1)?;
            raw.verify[r] = if keep { raw.verify[r].min(value) } else { value };
            for (levels, best) in [1usize, 8].into_iter().zip(chains.iter_mut()) {
                let t = h.time(levels)?;
                *best = best.min(t);
            }
        }
        if !keep {
            raw.verify[0] = 0.0;
        }
        for _ in 0..2 {
            let mut steady = true;
            for r in 2..=ROWS {
                if raw.verify[r] < raw.verify[r - 1] * (1.0 - 0.03) {
                    steady = false;
                    raw.verify[r - 1] = raw.verify[r - 1].min(legacy_fastest(&w, r - 2)?);
                    raw.verify[r] = raw.verify[r].min(legacy_fastest(&w, r - 1)?);
                }
            }
            if steady {
                break;
            }
        }
        let level = (chains[1] - chains[0]) / 7.0;
        raw.level = if keep { raw.level.min(level) } else { level };
        Ok(())
    }

    fn shared(s: *mut CudaScript, raw: &mut Raw, keep: bool) -> Result<(), TestError> {
        let windows = CudaWindows { s };
        let mut chains: ChainLevel<CudaChains> = ChainLevel::new(CudaChains { s });
        measure_widths(&windows, &mut chains, &mut raw.verify[1..], keep)?;
        if !keep {
            raw.verify[0] = 0.0;
        }
        smooth(&windows, &mut raw.verify[1..])?;
        let level = chains.level();
        raw.level = if keep { raw.level.min(level) } else { level };
        Ok(())
    }

    struct Equivalent {
        script: CudaScript,
        raw: Raw,
    }

    fn equivalent(fixture: &CudaScript, initial: Raw, keep: bool) -> Result<Equivalent, TestError> {
        let mut old = fixture.clone();
        let mut new = fixture.clone();
        let mut old_raw = initial;
        let mut new_raw = initial;
        legacy(&mut old as *mut CudaScript, &mut old_raw, keep)?;
        shared(&mut new as *mut CudaScript, &mut new_raw, keep)?;
        assert_eq!(old_raw.verify, new_raw.verify);
        assert_eq!(old_raw.level, new_raw.level);
        assert_eq!(old.calls, new.calls);
        assert_eq!(old.events, new.events);
        Ok(Equivalent { script: new, raw: new_raw })
    }

    #[test]
    fn cuda_initial_pass_keeps_seven_timed_minima_and_interleaves_one_then_eight_levels() {
        let fixture = CudaScript::init([10.0, 20.0, 30.0], [10.0, 20.0, 30.0]);
        let result = equivalent(
            &fixture,
            Raw { verify: [123.0; ROWS + 1], level: 0.0 },
            false,
        )
        .unwrap();
        assert_eq!(result.raw.verify, [0.0, 10.0, 20.0, 30.0]);
        assert_eq!(result.raw.level, 9.0 / 7.0);
        assert!(result.raw.level != 1.0);
        for i in 0..ROWS {
            let start = i * 10;
            for &event in &result.script.events[start..start + 8] {
                assert_eq!(event, (i + 1) as u8);
            }
            assert_eq!(&result.script.events[start + 8..start + 10], &[101u8, 108]);
        }
    }

    #[test]
    fn cuda_retry_retains_per_width_and_level_minima_including_verify_index_zero() {
        let mut fixture = CudaScript::init([12.0, 18.0, 40.0], [12.0, 18.0, 40.0]);
        fixture.chains = [[2.0, 19.0], [4.0, 18.0], [3.0, 20.0]];
        let result = equivalent(
            &fixture,
            Raw { verify: [123.0, 10.0, 20.0, 30.0], level: 1.0 },
            true,
        )
        .unwrap();
        assert_eq!(result.raw.verify, [123.0, 10.0, 18.0, 30.0]);
        assert_eq!(result.raw.level, 1.0);
        let mut faster_fixture = CudaScript::init([9.0, 18.0, 30.0], [9.0, 18.0, 30.0]);
        faster_fixture.chains = [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]];
        let faster = equivalent(&faster_fixture, result.raw, true).unwrap();
        assert_eq!(faster.raw.level, 3.0 / 7.0);
    }

    #[test]
    fn cuda_dip_retiming_matches_the_legacy_loop_without_resampling_levels() {
        let corrected = equivalent(
            &CudaScript::init([10.0, 8.0, 12.0], [7.0, 8.0, 12.0]),
            Raw::default(),
            false,
        )
        .unwrap();
        assert_eq!(corrected.raw.verify, [0.0, 7.0, 8.0, 12.0]);
        assert_eq!(corrected.script.calls, [16, 16, 8]);
        assert_eq!(corrected.script.chain_at, ROWS);
        let persistent = equivalent(
            &CudaScript::init([10.0, 8.0, 6.0], [10.0, 8.0, 6.0]),
            Raw::default(),
            false,
        )
        .unwrap();
        assert_eq!(persistent.script.calls, [24, 40, 24]);
        assert_eq!(persistent.script.chain_at, ROWS);
    }

    #[test]
    fn cuda_independent_chain_minima_include_a_slow_end_stretch_and_propagate_timer_errors() {
        let mut fixture = CudaScript::init([10.0, 20.0, 30.0], [10.0, 20.0, 30.0]);
        fixture.chains = [[1.0, 3.38], [1.2, 3.5], [2.0, 6.27]];
        let result = equivalent(&fixture, Raw::default(), false).unwrap();
        assert!((result.raw.level - 0.34).abs() < 0.0000001);
        fixture.reject_level = true;
        let mut raw = Raw::default();
        let err = shared(&mut fixture as *mut CudaScript, &mut raw, false);
        assert_eq!(err.unwrap_err(), TestError::LevelRejected);
    }

    #[test]
    fn cuda_drift_comparison_preserves_its_zero_reference_policy() {
        for pair in [
            [0.0f64, 0.0],
            [1.0, 0.0],
            [10.0, 10.0],
            [11.5, 10.0],
            [11.6, 10.0],
            [-1.0, 0.0],
            [0.0, -1.0],
        ] {
            let old = (pair[0] - pair[1]).abs() > 0.15 * pair[1];
            assert_eq!(old, changed(pair[0], pair[1]));
        }
        assert!(!changed(0.0, 0.0));
        assert!(drifted(&[0.0], &[0.0]));
    }
}
