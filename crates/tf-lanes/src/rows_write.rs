//! Kept states written behind: a block (or a block's worth of a state's own file) a step, only while the engine idles.
//!
//! Port of `ref/rows_write.zig`.

use std::os::raw::{c_int, c_long};

use crate::learned_disk::AdmissionResult;
use crate::prompt_cache as pc;
use crate::rows_chain as chain;
use crate::rows_file as file;
use crate::rows_image as image;
use crate::rows_store::{Block, Rows, RowsError, State};

/// A state's own file goes out in pieces of this many bytes, so a request waits for one piece at most.
const PIECE: u64 = 16 << 20;

/// One whole block a state names: its name, group (window), index and file bytes.
#[derive(Clone, Copy, Debug)]
pub struct Want {
    pub name: chain::Name,
    pub window: u32,
    pub k: u32,
    pub bytes: u64,
}

/// A kept entry waiting to be written, with the chunk starts below it (a planned family's state depends on them).
pub struct Queued {
    pub entry: *const pc::Entry,
    pub starts: Vec<u32>,
}

/// A kept state being written: the blocks the disk lacks, then its own file a piece at a time.
pub struct Job {
    pub entry: *const pc::Entry,
    pub starts: Vec<u32>,
    pub name: chain::Name,
    pub parts: Vec<image::Part>,
    pub wants: Vec<Want>,
    /// The next want to look at.
    pub next: usize,
    pub own: Vec<image::Range>,
    pub own_i: usize,
    pub own_off: u64,
    pub writer: Option<file::Writer>,
    /// New bytes this job writes, reserved under the free-disk floor.
    pub bytes: u64,
    pub reserved: bool,
    /// Blocks it wrote.
    pub blocks: u32,
    pub began: i64,
}

/// A newly kept entry joins the queue (the RAM store calls this on every new keep), with the request's chunk starts.
pub fn queued(r: &mut Rows, e: &pc::Entry, starts: &[u32]) {
    let n = if r.keying.planned {
        starts.iter().take_while(|&&s| s < e.at).count()
    } else {
        0
    };
    let own = starts[..n].to_vec();
    r.queue.push(Queued {
        entry: e as *const pc::Entry,
        starts: own,
    });
}

/// An entry leaving the RAM store leaves the queue, and its write is given up if under way.
pub fn dropped(r: &mut Rows, e: &pc::Entry) {
    let ep = e as *const pc::Entry;
    if let Some(i) = r.queue.iter().position(|q| q.entry == ep) {
        r.queue.remove(i);
    }
    if let Some(j) = r.job {
        // SAFETY: `j` is the live job pointer stored in `r.job`.
        if unsafe { (*j).entry == ep } {
            abort(r, j);
        }
    }
}

/// Whether anything waits to be written.
pub fn pending(r: &Rows) -> bool {
    r.job.is_some() || !r.queue.is_empty()
}

/// Whether the job under way names the block of stem `n` (collection keeps it while its state is written).
pub fn wanted(r: &Rows, n: chain::Stem) -> bool {
    let Some(j) = r.job else {
        return false;
    };
    // SAFETY: `j` is the live job pointer stored in `r.job`.
    let job = unsafe { &*j };
    job.wants.iter().any(|w| w.name[..16] == n[..])
}

/// One unit of writing: a job started, a block, or a piece of a state's file; false when nothing was done.
pub fn step(r: &mut Rows) -> bool {
    let Some(j) = r.job else {
        return start(r);
    };
    if let Err(err) = unit(r, j) {
        r.counts.failed += 1;
        // SAFETY: `j` is the live job pointer stored in `r.job`.
        let at = unsafe { (*(*j).entry).at };
        pc::note(format_args!(
            "imprint: writing {} tokens failed ({}); they stay in RAM only",
            at, err
        ));
        end(r, j, false);
    }
    true
}

/// Write until nothing waits or `deadline_ns` (monotonic) passes; the states left unwritten.
pub fn drain(r: &mut Rows, deadline_ns: i64) -> usize {
    while pending(r) && now_ns() < deadline_ns {
        let _ = step(r);
    }
    let left = r.queue.len() + usize::from(r.job.is_some());
    if left > 0 {
        pc::note(format_args!(
            "imprint: the stop's deadline passed with {} kept states unwritten",
            left
        ));
    }
    left
}

#[repr(C)]
struct Timespec {
    sec: c_long,
    nsec: c_long,
}

#[cfg(target_os = "macos")]
const CLOCK_MONOTONIC: c_int = 6;
#[cfg(not(target_os = "macos"))]
const CLOCK_MONOTONIC: c_int = 1;

extern "C" {
    fn clock_gettime(clock_id: c_int, tp: *mut Timespec) -> c_int;
}

pub fn now_ns() -> i64 {
    let mut t = Timespec { sec: 0, nsec: 0 };
    // SAFETY: `t` is a valid `timespec`; CLOCK_MONOTONIC is a valid clock id.
    let rc = unsafe { clock_gettime(CLOCK_MONOTONIC, &mut t) };
    if rc != 0 {
        return 0;
    }
    (t.sec as i64)
        .saturating_mul(1_000_000_000)
        .saturating_add(t.nsec as i64)
}

/// The newest queued entry made a job (its blocks serve older ones); one on disk, or past budget, cap or floor, skips.
fn start(r: &mut Rows) -> bool {
    let Some(q) = r.queue.pop() else {
        return false;
    };
    // SAFETY: queued entries stay alive until their write is dropped; `entry` is a live `*const Entry`.
    let at = unsafe { (*q.entry).at };
    let prepared = prepare(r, q);
    let j = match prepared {
        Ok(Some(j)) => j,
        Ok(None) => return true,
        Err(err) => {
            r.counts.skipped += 1;
            pc::note(format_args!(
                "imprint: {} tokens stay in RAM only ({})",
                at, err
            ));
            return true;
        }
    };
    r.job = Some(j);
    if let Err(err) = admit(r, j) {
        r.counts.skipped += 1;
        // SAFETY: `j` is the live job pointer stored in `r.job`.
        let at = unsafe { (*(*j).entry).at };
        pc::note(format_args!(
            "imprint: {} tokens stay in RAM only ({})",
            at, err
        ));
        abort(r, j);
    }
    true
}

/// A job for `q` (its starts now the job's), or None when the disk holds its state already.
fn prepare(r: &mut Rows, q: Queued) -> Result<Option<*mut Job>, RowsError> {
    let entry = q.entry;
    // SAFETY: the entry is alive while its state is being kept or queued.
    let e = unsafe { &*entry };
    let name = chain::state(r.keying, &e.tokens, &e.decode_spans, &q.starts, e.at);
    if let Some(i) = r.find(&name) {
        r.touch(i);
        return Ok(None);
    }
    // SAFETY: `r.img` is a valid family image vtable.
    if let Some(whole) = unsafe { (*r.img).whole } {
        if !whole(r.family.ptr, e.saved) {
            return Err(RowsError::NotWhole);
        }
    }
    let parts = r.parts(e.at)?;
    let mut wants: Vec<Want> = Vec::new();
    r.block_names(&parts, &e.tokens, &e.decode_spans, &q.starts, e.at, &mut wants)?;
    let mut own: Vec<image::Range> = Vec::new();
    image::own_ranges(&parts, e.at, r.keying.block, &mut own)?;
    let j = Box::new(Job {
        entry,
        starts: q.starts,
        name,
        parts,
        wants,
        next: 0,
        own,
        own_i: 0,
        own_off: 0,
        writer: None,
        bytes: 0,
        reserved: false,
        blocks: 0,
        began: now_ns(),
    });
    Ok(Some(Box::into_raw(j)))
}

/// The job's new bytes checked against today's budget, the cap (evicting by value) and the free-disk floor.
fn admit(r: &mut Rows, j: *mut Job) -> Result<(), RowsError> {
    // SAFETY: `j` is the live job pointer stored in `r.job`.
    let e = unsafe { &*(*j).entry };
    let mut missing: u64 = 0;
    for w in unsafe { &(*j).wants } {
        if !r.blocks.contains_key(&chain::stem(w.name)) {
            missing += w.bytes;
        }
    }
    let own = unsafe { image::total(&(*j).own) };
    let starts = unsafe { (*j).starts.len() as u64 };
    let meta = 4 * (3 + e.tokens.len() as u64 + 2 * e.decode_spans.len() as u64 + starts)
        + std::mem::size_of::<file::Trailer>() as u64;
    // SAFETY: `j` is live.
    unsafe {
        (*j).bytes += missing + own + meta;
    }
    let bytes = unsafe { (*j).bytes };
    if !r.budget(bytes) {
        return Err(RowsError::DailyBudgetSpent);
    }
    if !r.room(bytes) {
        return Err(RowsError::OverCap);
    }
    match r.admission.reserve(&r.dir, bytes) {
        AdmissionResult::Ready => {
            // SAFETY: `j` is live.
            unsafe { (*j).reserved = true };
            Ok(())
        }
        _ => Err(RowsError::UnderFreeDiskFloor),
    }
}

fn u32_bytes(v: &[u32]) -> &[u8] {
    // SAFETY: u32 has no padding and the slice is contiguous; the result borrows `v`.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

fn span_bytes(v: &[[u32; 2]]) -> &[u8] {
    // SAFETY: [u32; 2] has no padding and the slice is contiguous; the result borrows `v`.
    unsafe { std::slice::from_raw_parts(v.as_ptr() as *const u8, std::mem::size_of_val(v)) }
}

/// The job's next unit of work.
fn unit(r: &mut Rows, j: *mut Job) -> Result<(), RowsError> {
    // SAFETY: `r.img` is a valid family image vtable.
    let img = unsafe { &*r.img };
    let gather = img.gather;
    let whole = img.whole;
    let family_ptr = r.family.ptr;
    // SAFETY: `j` is the live job pointer stored in `r.job`.
    let saved = unsafe { (*(*j).entry).saved };
    if let Some(whole) = whole {
        if !whole(family_ptr, saved) {
            return Err(RowsError::NotWhole);
        }
    }
    loop {
        // SAFETY: `j` is live.
        let next = unsafe { (*j).next };
        let wants = unsafe { &(*j).wants };
        if next >= wants.len() || !r.blocks.contains_key(&chain::stem(wants[next].name)) {
            break;
        }
        // SAFETY: `j` is live.
        unsafe { (*j).next += 1 };
    }
    let next = unsafe { (*j).next };
    if next < unsafe { (*j).wants.len() } {
        // SAFETY: `j` is live and `next` indexes `wants`.
        let w = unsafe { (&(*j).wants)[next] };
        let mut ranges: Vec<image::Range> = Vec::new();
        // SAFETY: `j` is live.
        image::block_ranges(unsafe { &(*j).parts }, r.keying.block, w.window, w.k, &mut ranges)?;
        let n = image::total(&ranges);
        let stage_ptr = r.staged(n)?;
        // SAFETY: `r.staged` returned a buffer of at least `n` bytes.
        let out = unsafe { std::slice::from_raw_parts_mut(stage_ptr, n as usize) };
        gather(family_ptr, saved, &ranges, out)?;
        let mut wr = file::Writer::open(&r.dir, &chain::hex_str(&w.name), ".blk")?;
        let res = (|| -> Result<u64, RowsError> {
            wr.append(out)?;
            wr.finish(
                file::Trailer {
                    kind: file::Kind::Block as u32,
                    name: w.name,
                    block: r.keying.block,
                    ..Default::default()
                },
                &[],
                false,
            )
        })();
        let bytes = match res {
            Ok(b) => b,
            Err(err) => {
                wr.abort();
                return Err(err);
            }
        };
        r.blocks.insert(chain::stem(w.name), Block { bytes, refs: 0 });
        r.spent(bytes);
        // SAFETY: `j` is live.
        unsafe {
            (*j).blocks += 1;
            (*j).next += 1;
        }
        return Ok(());
    }
    if unsafe { (*j).writer.is_none() } {
        // SAFETY: `j` is live.
        let name = unsafe { (*j).name };
        let w = file::Writer::open(&r.dir, &chain::hex_str(&name), ".st")?;
        // SAFETY: `j` is live.
        unsafe { (*j).writer = Some(w) };
    }
    if unsafe { (*j).own_i < (*j).own.len() } {
        let mut pieces: Vec<image::Range> = Vec::new();
        let mut n: u64 = 0;
        while n < PIECE {
            // SAFETY: `j` is live.
            let (own_i, own_len, own_off) = unsafe {
                ((*j).own_i, (*j).own.len(), (*j).own_off)
            };
            if own_i >= own_len {
                break;
            }
            // SAFETY: `own_i` indexes `own`.
            let g = unsafe { (&(*j).own)[own_i] };
            let take = std::cmp::min(g.len - own_off, PIECE - n);
            pieces.push(image::Range {
                off: g.off + own_off,
                len: take,
            });
            n += take;
            // SAFETY: `j` is live.
            unsafe {
                (*j).own_off += take;
                if (*j).own_off == g.len {
                    (*j).own_i += 1;
                    (*j).own_off = 0;
                }
            }
        }
        let stage_ptr = r.staged(n)?;
        // SAFETY: `r.staged` returned a buffer of at least `n` bytes.
        let out = unsafe { std::slice::from_raw_parts_mut(stage_ptr, n as usize) };
        gather(family_ptr, saved, &pieces, out)?;
        // SAFETY: `j` is live and its writer was opened above.
        let w = unsafe { (*j).writer.as_mut().ok_or(RowsError::RowsWrite)? };
        w.append(out)?;
        return Ok(());
    }
    // SAFETY: `j` is live and its entry is alive until the state is kept or dropped.
    let entry = unsafe { &*(*j).entry };
    // SAFETY: `j` is live.
    let counts = [
        entry.tokens.len() as u32,
        entry.decode_spans.len() as u32,
        unsafe { (*j).starts.len() } as u32,
    ];
    // SAFETY: `j` is live.
    let meta: [&[u8]; 4] = [
        u32_bytes(&counts),
        u32_bytes(&entry.tokens),
        span_bytes(&entry.decode_spans),
        u32_bytes(unsafe { &(*j).starts }),
    ];
    let trailer = file::Trailer {
        kind: file::Kind::State as u32,
        // SAFETY: `j` is live.
        name: unsafe { (*j).name },
        at: entry.at,
        block: r.keying.block,
        flags: u32::from(entry.shared),
        ..Default::default()
    };
    let bytes = {
        // SAFETY: `j` is live and its writer was opened above.
        let w = unsafe { (*j).writer.as_mut().ok_or(RowsError::RowsWrite)? };
        w.finish(trailer, &meta, true)?
    };
    // SAFETY: `j` is live.
    unsafe { (*j).writer = None };
    r.spent(bytes);
    let name = unsafe { (*j).name };
    let starts = unsafe { std::mem::take(&mut (*j).starts) };
    let mut state = State {
        name,
        at: entry.at,
        tokens: entry.tokens.clone(),
        spans: entry.decode_spans.clone(),
        starts,
        own: bytes,
        rows: 0,
        used: 0,
        shared: entry.shared,
    };
    // SAFETY: `j` is live.
    let wants = unsafe { &(*j).wants };
    state.rows = wants.iter().map(|w| w.bytes).sum();
    // SAFETY: `j` is live.
    let blocks = unsafe { (*j).blocks };
    let reserved_bytes = unsafe { (*j).bytes };
    let began = unsafe { (*j).began };
    let rows_shared = state.rows;
    let state_idx = r.states.len();
    r.states.push(state);
    r.ref_wants(wants, 1);
    r.touch(state_idx);
    r.counts.writes += 1;
    if !cfg!(test) {
        let ms = (now_ns() - began) as f64 / 1e6;
        eprintln!(
            "imprint: {} tokens on disk: {} new blocks and its own {} MiB ({} MiB this state, {} MiB of rows it shares) in {:.0} ms",
            entry.at,
            blocks,
            bytes >> 20,
            reserved_bytes >> 20,
            rows_shared >> 20,
            ms
        );
    }
    finish_job(r, j, true);
    if r.verify {
        crate::rows_verify::state(r, state_idx, saved);
    }
    Ok(())
}

/// The job under way given up (its entry left RAM, or the store closes): its file in progress goes.
pub fn abort(r: &mut Rows, j: *mut Job) {
    end(r, j, true);
}

/// A job ended unwritten; `disk_ok` false (a write failed) backs the free-disk floor's admission off.
fn end(r: &mut Rows, j: *mut Job, disk_ok: bool) {
    // SAFETY: `j` is the live job pointer.
    unsafe {
        if let Some(w) = (*j).writer.as_mut() {
            w.abort();
        }
        (*j).writer = None;
    }
    finish_job(r, j, disk_ok);
    r.collect();
}

fn finish_job(r: &mut Rows, j: *mut Job, ok: bool) {
    // SAFETY: `j` is the live job pointer and is freed once here.
    unsafe {
        if (*j).reserved {
            r.admission.finish(&r.dir, (*j).bytes, ok);
        }
    }
    r.job = None;
    // SAFETY: `j` came from `Box::into_raw` in `prepare` and is freed once.
    unsafe {
        drop(Box::from_raw(j));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::BoxError;
    use crate::rows_store::{self, Rows};

    struct FakeImage {
        data: Vec<u8>,
    }

    fn fake_parts(_ptr: *mut std::ffi::c_void, at: u32, out: &mut Vec<image::Part>) -> Result<(), BoxError> {
        out.push(image::Part {
            bytes: at as u64 * 4,
            row: 4,
            per: 1,
            window: 0,
        });
        Ok(())
    }

    fn fake_gather(
        _ptr: *mut std::ffi::c_void,
        saved: pc::Saved,
        ranges: &[image::Range],
        out: &mut [u8],
    ) -> Result<(), BoxError> {
        // SAFETY: tests store a `Box<FakeImage>` pointer in `Saved`.
        let img = unsafe { &*(saved as *const FakeImage) };
        let mut at = 0usize;
        for r in ranges {
            let from = r.off as usize;
            let len = r.len as usize;
            out[at..at + len].copy_from_slice(&img.data[from..from + len]);
            at += len;
        }
        Ok(())
    }

    fn fake_blank(_ptr: *mut std::ffi::c_void, at: u32) -> Result<pc::Saved, BoxError> {
        Ok(Box::into_raw(Box::new(FakeImage {
            data: vec![0u8; at as usize * 4],
        })) as pc::Saved)
    }

    fn fake_scatter(
        _ptr: *mut std::ffi::c_void,
        saved: pc::Saved,
        ranges: &[image::Range],
        input: &[u8],
    ) -> Result<(), BoxError> {
        // SAFETY: tests store a `Box<FakeImage>` pointer in `Saved`.
        let img = unsafe { &mut *(saved as *mut FakeImage) };
        let mut at = 0usize;
        for r in ranges {
            let from = r.off as usize;
            let len = r.len as usize;
            img.data[from..from + len].copy_from_slice(&input[at..at + len]);
            at += len;
        }
        Ok(())
    }

    fn fake_drop(_ptr: *mut std::ffi::c_void, saved: pc::Saved) {
        if !saved.is_null() {
            // SAFETY: saved came from `Box::into_raw` in `fake_blank`.
            unsafe { drop(Box::from_raw(saved as *mut FakeImage)) };
        }
    }

    static IMAGE_VTABLE: crate::rows_store::Image = crate::rows_store::Image {
        parts: fake_parts,
        gather: fake_gather,
        blank: fake_blank,
        scatter: fake_scatter,
        whole: None,
    };

    fn fake_bytes(_ptr: *mut std::ffi::c_void, at: u32) -> u64 {
        at as u64 * 4
    }

    fn test_vtable() -> pc::VTable {
        pc::VTable {
            bytes: Some(fake_bytes),
            drop: Some(fake_drop),
            rows: Some(&IMAGE_VTABLE),
            ..Default::default()
        }
    }

    fn entry(tokens: Vec<u32>, saved: pc::Saved) -> pc::Entry {
        pc::Entry {
            tokens,
            decode_spans: Vec::new(),
            at: 600,
            saved,
            bytes: 2400,
            born: 600,
            used: 0,
            last: Vec::new(),
            shared: false,
            branched: false,
            expired: false,
            borrowers: 0,
        }
    }

    fn open(vt: &pc::VTable, tag: &str, planned: bool) -> (*mut Rows, String) {
        let root = format!("/tmp/tf-rows-write-{}-{}", tag, std::process::id());
        let _ = std::fs::remove_dir_all(&root);
        let r = Rows::open(
            pc::Snapshots {
                ptr: std::ptr::null_mut(),
                vtable: vt as *const pc::VTable,
            },
            rows_store::Options {
                root: &root,
                identity: 11,
                cap: 1 << 30,
                floor: 0,
                daily: 1 << 30,
                lookahead: 0,
                planned,
                verify: false,
            },
        )
        .unwrap();
        (r, root)
    }

    #[test]
    fn queued_dropped_and_pending_track_the_planned_starts_below_the_position() {
        let vt = test_vtable();
        let (r, root) = open(&vt, "queue", true);
        // SAFETY: the test owns the rows store.
        let rows = unsafe { &mut *r };
        let mut e = entry(vec![0; 600], std::ptr::null_mut());
        e.at = 250;
        queued(rows, &e, &[100, 200, 300]);
        assert!(pending(rows));
        assert_eq!(rows.queue.len(), 1);
        assert_eq!(rows.queue[0].starts, vec![100, 200]);
        dropped(rows, &e);
        assert!(!pending(rows));
        assert!(rows.queue.is_empty());
        Rows::deinit(r);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn step_writes_blocks_then_the_state_and_pending_clears() {
        let vt = test_vtable();
        let (r, root) = open(&vt, "step", false);
        // SAFETY: the test owns the rows store.
        let rows = unsafe { &mut *r };
        let tokens: Vec<u32> = (0..600).collect();
        let e = entry(tokens, fake_blank(std::ptr::null_mut(), 600).unwrap());
        queued(rows, &e, &[]);
        assert!(pending(rows));
        while pending(rows) {
            assert!(step(rows));
        }
        assert_eq!(rows.states.len(), 1);
        assert_eq!(rows.blocks.len(), 2);
        assert_eq!(rows.counts.writes, 1);
        fake_drop(std::ptr::null_mut(), e.saved);
        Rows::deinit(r);
        let _ = std::fs::remove_dir_all(&root);
    }
}
