//! Staggered prompt segments, backend-neutral: calls, segment rows, and the hook order the runners drive.
//! Mirrors `core/stagger.zig`.

/// Segments one chunk can take.
pub const MAX: usize = 4;

/// Where layer i waits for the segment before: ahead of pre (it reads what that one wrote, a conv tail) or of the mixer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Wait {
    Pre,
    Mixer,
}

/// Rows of segment k when `n` rows split `parts` ways (near-equal, the first ones longer).
pub fn rows(n: usize, parts: usize, k: usize) -> usize {
    n / parts + usize::from(k < n % parts)
}

/// The first row of segment k.
pub fn start(n: usize, parts: usize, k: usize) -> usize {
    k * (n / parts) + k.min(n % parts)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Call {
    pub rows: usize,
    pub parts: usize,
}

/// A prompt's next call: `left` rows evenly over the fewest calls of two segments of up to `step`, each `min_rows` or more.
pub fn next(left: usize, step: usize, min_rows: usize) -> Call {
    let calls = 1usize.max((left + 2 * step - 1) / (2 * step));
    let rows = (left + calls - 1) / calls;
    if rows < 2 * min_rows {
        return Call {
            rows: step.min(left),
            parts: 1,
        };
    }
    Call { rows, parts: 2 }
}

/// A prompt's next call of up to `parts` whole serial chunks of `step` rows: each segment is the chunk at its place.
pub fn chunked(left: usize, step: usize, parts: usize) -> Call {
    let rows = left.min(parts * step);
    Call {
        rows,
        parts: 1usize.max((rows + step - 1) / step),
    }
}

/// Rows of segment k of a chunked call of `n` rows.
pub fn chunk_rows(n: usize, step: usize, k: usize) -> usize {
    step.min(n - k * step)
}

/// The hook order: begins; per layer, per segment in row order: pre, mixer, post, k waiting on k-1's post-mixer signal.
pub fn drive<X: StaggerHooks>(
    n: usize,
    layers: usize,
    x: &mut X,
) -> Result<(), X::Error> {
    // k-1's hooks queue before k's (host counters move in row order; a reused event's wait follows its signal)
    for k in 0..n {
        x.begin(k)?;
    }
    for i in 0..layers {
        let w = x.wait(i);
        for k in 0..n {
            if k > 0 && w == Wait::Pre {
                x.wait_for(k, i)?;
            }
            x.pre(k, i)?;
            if k > 0 && w == Wait::Mixer {
                x.wait_for(k, i)?;
            }
            x.mixer(k, i)?;
            if k + 1 < n {
                x.signal(k, i)?;
            }
            x.post(k, i)?;
        }
    }
    for k in 0..n {
        x.finish(k)?;
    }
    Ok(())
}

pub trait StaggerHooks {
    type Error;
    fn begin(&mut self, k: usize) -> Result<(), Self::Error>;
    fn wait(&mut self, i: usize) -> Wait;
    fn wait_for(&mut self, k: usize, i: usize) -> Result<(), Self::Error>;
    fn signal(&mut self, k: usize, i: usize) -> Result<(), Self::Error>;
    fn pre(&mut self, k: usize, i: usize) -> Result<(), Self::Error>;
    fn mixer(&mut self, k: usize, i: usize) -> Result<(), Self::Error>;
    fn post(&mut self, k: usize, i: usize) -> Result<(), Self::Error>;
    fn finish(&mut self, k: usize) -> Result<(), Self::Error>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_starts_and_calls() {
        let mut at = 0usize;
        for k in 0..3 {
            assert_eq!(at, start(10, 3, k));
            at += rows(10, 3, k);
        }
        assert_eq!(at, 10);
        assert_eq!(next(40000, 8192, 4096), Call { rows: 13334, parts: 2 });
        assert_eq!(next(20000, 8192, 4096), Call { rows: 10000, parts: 2 });
        assert_eq!(next(8625, 8192, 4096), Call { rows: 8625, parts: 2 });
        assert_eq!(next(4096, 8192, 4096), Call { rows: 4096, parts: 1 });
        assert_eq!(next(9000, 8192, 8192), Call { rows: 8192, parts: 1 });
        assert_eq!(next(0, 8192, 4096), Call { rows: 0, parts: 1 });
        let mut left = 70001usize;
        while left > 0 {
            let c = next(left, 8192, 4096);
            assert!(c.rows <= 2 * 8192 && (c.parts == 1 || c.rows >= 2 * 4096));
            left -= c.rows;
        }
    }

    #[test]
    fn chunked_calls_cut_a_prompt_exactly_where_serial_chunks_do() {
        assert_eq!(chunked(8203, 2048, 2), Call { rows: 4096, parts: 2 });
        assert_eq!(chunked(11, 2048, 4), Call { rows: 11, parts: 1 });
        assert_eq!(chunked(2059, 2048, 3), Call { rows: 2059, parts: 2 });
        assert_eq!(chunked(2048, 2048, 2), Call { rows: 2048, parts: 1 });
        assert_eq!(chunk_rows(2059, 2048, 1), 11);
        for len in [1usize, 2047, 2048, 2049, 8203, 32789, 70001] {
            for parts in 1..=MAX {
                let mut pos = 0usize;
                while pos < len {
                    let c = chunked(len - pos, 2048, parts);
                    assert!(c.parts >= 1 && c.parts <= parts && c.rows > 0);
                    let mut sum = 0usize;
                    for k in 0..c.parts {
                        let r = chunk_rows(c.rows, 2048, k);
                        assert!((pos + sum) % 2048 == 0 && r > 0 && r <= 2048);
                        assert!(r == 2048 || pos + sum + r == len);
                        sum += r;
                    }
                    assert_eq!(c.rows, sum);
                    pos += c.rows;
                }
                assert_eq!(len, pos);
            }
        }
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    enum Kind {
        Begin,
        Wait,
        Pre,
        Mixer,
        Signal,
        Post,
        Finish,
    }

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    struct Step {
        kind: Kind,
        i: usize,
    }

    struct Recorder {
        steps: Vec<Vec<Step>>,
        early: usize,
    }

    impl Recorder {
        fn new(n: usize, early: usize) -> Self {
            Self {
                steps: vec![Vec::new(); n],
                early,
            }
        }
    }

    impl StaggerHooks for Recorder {
        type Error = ();
        fn begin(&mut self, k: usize) -> Result<(), ()> {
            self.steps[k].push(Step { kind: Kind::Begin, i: 0 });
            Ok(())
        }
        fn wait(&mut self, i: usize) -> Wait {
            if i == self.early { Wait::Pre } else { Wait::Mixer }
        }
        fn wait_for(&mut self, k: usize, i: usize) -> Result<(), ()> {
            self.steps[k].push(Step { kind: Kind::Wait, i });
            Ok(())
        }
        fn signal(&mut self, k: usize, i: usize) -> Result<(), ()> {
            self.steps[k].push(Step { kind: Kind::Signal, i });
            Ok(())
        }
        fn pre(&mut self, k: usize, i: usize) -> Result<(), ()> {
            self.steps[k].push(Step { kind: Kind::Pre, i });
            Ok(())
        }
        fn mixer(&mut self, k: usize, i: usize) -> Result<(), ()> {
            self.steps[k].push(Step { kind: Kind::Mixer, i });
            Ok(())
        }
        fn post(&mut self, k: usize, i: usize) -> Result<(), ()> {
            self.steps[k].push(Step { kind: Kind::Post, i });
            Ok(())
        }
        fn finish(&mut self, k: usize) -> Result<(), ()> {
            self.steps[k].push(Step { kind: Kind::Finish, i: 0 });
            Ok(())
        }
    }

    #[test]
    fn the_schedule_runs_to_the_end_on_queues_and_keeps_each_layers_dependencies() {
        for n in 1..=MAX {
            let mut rec = Recorder::new(n, 1);
            drive(n, 4, &mut rec).unwrap();
            let mut pc = vec![0usize; n];
            let mut signalled: Vec<Option<usize>> = vec![None; n];
            let mut mixed = vec![0usize; n];
            let mut moved = true;
            while moved {
                moved = false;
                for k in 0..n {
                    while pc[k] < rec.steps[k].len() {
                        let s = rec.steps[k][pc[k]];
                        if s.kind == Kind::Wait
                            && (signalled[k - 1].is_none() || signalled[k - 1].unwrap() < s.i)
                        {
                            break;
                        }
                        match s.kind {
                            Kind::Signal => signalled[k] = Some(s.i),
                            Kind::Mixer => {
                                if k > 0 {
                                    assert!(mixed[k - 1] > s.i);
                                }
                                mixed[k] = s.i + 1;
                            }
                            Kind::Pre => {
                                if k > 0 && s.i == rec.early {
                                    assert!(mixed[k - 1] > s.i);
                                }
                            }
                            _ => {}
                        }
                        pc[k] += 1;
                        moved = true;
                    }
                }
            }
            for k in 0..n {
                assert_eq!(rec.steps[k].len(), pc[k]);
            }
            for k in 0..n {
                let want = 2 + 3 * 4 + usize::from(k > 0) * 4 + usize::from(k + 1 < n) * 4;
                assert_eq!(rec.steps[k].len(), want);
            }
        }
    }
}
