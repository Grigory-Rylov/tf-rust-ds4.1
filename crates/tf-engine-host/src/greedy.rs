//! Greedy's host step: a row's largest logit by `x > best`, the lowest column on ties.
//! Mirrors `greedy.zig`.

/// The column the scalar loop `best = 0; for i: if (x[i] > x[best]) best = i` returns.
pub fn argmax(vals: &[f32]) -> usize {
    if vals.is_empty() || vals[0].is_nan() {
        return 0;
    }
    let mut best = 0usize;
    for (i, &x) in vals.iter().enumerate() {
        if x > vals[best] {
            best = i;
        }
    }
    best
}
