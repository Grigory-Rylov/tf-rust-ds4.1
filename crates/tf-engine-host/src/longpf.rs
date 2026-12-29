//! Long-prompt stream top-k planning constants (pure part of `longpf.zig`).

/// stream_topk.SPLIT: keys a program scans (positions mode)
pub const SPLIT_KEYS: i64 = 16384;
/// stream_topk.BUDGET: bytes of selection scratch a launch
pub const BUDGET: i64 = 256 << 20;

/// stream_topk.splits: programs a row over `keys` positions.
pub fn splits(keys: i64) -> i64 {
    ((keys + SPLIT_KEYS - 1) / SPLIT_KEYS).max(1)
}

/// stream_topk.plan: rows a launch so its scratch fits the budget.
pub fn plan(rows: i64, keys: i64, k: i64) -> i64 {
    let per = splits(keys) * 2 * k * 8;
    rows.min(BUDGET / per).max(1)
}
