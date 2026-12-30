//! Disk states read back: each block and the state's own file checked, then copied into a new kept state of its family.
//!
//! Port of `ref/rows_read.zig`.

use crate::cache_modes::Span;
use crate::prompt_cache as pc;
use crate::rows_chain as chain;
use crate::rows_file as file;
use crate::rows_image as image;
use crate::rows_store::{self, Rows, RowsError};
use crate::rows_write as write;

/// Disk state `i` read into a new kept state of its family; a file that fails a check goes, with every state naming it.
pub fn read(r: &mut Rows, i: usize) -> Result<pc::Saved, RowsError> {
    let at = r.states[i].at;
    let name = r.states[i].name;
    let t0 = write::now_ns();
    let parts = r.parts(at)?;
    let mut wants: Vec<write::Want> = Vec::new();
    {
        let s = &r.states[i];
        r.block_names(&parts, &s.tokens, &s.spans, &s.starts, s.at, &mut wants)?;
    }
    // SAFETY: `r.img` is a valid family image vtable.
    let blank = unsafe { (*r.img).blank };
    let family_ptr = r.family.ptr;
    let saved = blank(family_ptr, at).map_err(RowsError::from)?;
    // SAFETY: the family vtable is valid for the store's lifetime and `drop` is required.
    let drop_fn = unsafe { &*r.family.vtable }
        .drop
        .expect("prompt cache family drop callback");
    let res = (|| -> Result<u64, RowsError> {
        let mut ranges: Vec<image::Range> = Vec::new();
        let mut bytes: u64 = 0;
        for w in &wants {
            ranges.clear();
            image::block_ranges(&parts, r.keying.block, w.window, w.k, &mut ranges)?;
            bytes += one(r, w.name, file::Kind::Block, ".blk", 0, &ranges, saved)?;
        }
        ranges.clear();
        image::own_ranges(&parts, at, r.keying.block, &mut ranges)?;
        bytes += one(r, name, file::Kind::State, ".st", at, &ranges, saved)?;
        Ok(bytes)
    })();
    let bytes = match res {
        Ok(b) => b,
        Err(err) => {
            drop_fn(family_ptr, saved);
            return Err(err);
        }
    };
    let ns = write::now_ns() - t0;
    if ns > 0 && bytes > 64 << 20 {
        r.read_rate = 0.5 * r.read_rate + 0.5 * bytes as f64 / (ns as f64 / 1e9);
    }
    r.counts.read += bytes;
    r.counts.reads += 1;
    r.touch(i);
    if !cfg!(test) {
        eprintln!(
            "imprint: read {} tokens from disk ({} MiB in {:.0} ms)",
            at,
            bytes >> 20,
            ns as f64 / 1e6
        );
    }
    Ok(saved)
}

/// One file's payload read past the page cache, checked, and copied into `ranges` of `saved`; its bytes on disk.
fn one(
    r: &mut Rows,
    name: chain::Name,
    kind: file::Kind,
    ext: &str,
    at: u32,
    ranges: &[image::Range],
    saved: pc::Saved,
) -> Result<u64, RowsError> {
    let n = image::total(ranges);
    let p = file::path(&r.dir, &chain::hex_str(&name), ext, false);
    let o = match file::open(&p, kind, Some(&name)) {
        Ok(o) => o,
        Err(err) => return Err(bad(r, &name, ext, err)),
    };
    if o.trailer.payload != n || o.trailer.block != r.keying.block || o.trailer.at != at {
        return Err(bad(r, &name, ext, RowsError::RowsRead));
    }
    let stage_ptr = r.staged(n)?;
    let cap = r.stage.cap();
    // SAFETY: `r.staged` returned a buffer of `cap >= n` bytes.
    let stage = unsafe { std::slice::from_raw_parts_mut(stage_ptr, cap) };
    let got = match file::payload(&o, stage) {
        Ok(g) => g,
        Err(err) => return Err(bad(r, &name, ext, err)),
    };
    // SAFETY: `r.img` is a valid family image vtable.
    let scatter = unsafe { (*r.img).scatter };
    let family_ptr = r.family.ptr;
    scatter(family_ptr, saved, ranges, got).map_err(RowsError::from)?;
    Ok(o.trailer.payload + o.trailer.meta + std::mem::size_of::<file::Trailer>() as u64)
}

/// A file that failed its checks deleted, with every state that names it; the error passed on.
fn bad(r: &mut Rows, name: &chain::Name, ext: &str, err: RowsError) -> RowsError {
    r.counts.failed += 1;
    pc::note(format_args!(
        "imprint: a disk {} failed its check ({}); it and the states naming it are forgotten",
        if ext == ".blk" { "block" } else { "state" },
        err
    ));
    rows_store::unlink_name(&r.dir, name, ext);
    if ext == ".blk" {
        r.blocks.remove(&chain::stem(*name));
    }
    let mut i: usize = 0;
    let mut wants: Vec<write::Want> = Vec::new();
    while i < r.states.len() {
        let mut names = r.states[i].name == *name;
        if !names {
            wants.clear();
            let _ = r.wants_of(&r.states[i], &mut wants);
            for w in &wants {
                if w.name == *name {
                    names = true;
                }
            }
        }
        if names {
            r.remove(i);
        } else {
            i += 1;
        }
    }
    err
}

/// A disk state reaching further than `have`, read back into a new RAM entry where that costs less than prefilling.
pub fn recall(
    s: &mut pc::Store,
    prompt: &[u32],
    born: u32,
    starts: &[u32],
    spans: &[Span],
    have: Option<*mut pc::Entry>,
) -> Option<*mut pc::Entry> {
    let rp = match s.disk {
        Some(r) => r,
        None => return have,
    };
    // SAFETY: `s.disk` is a live rows store owned by the cache.
    let r = unsafe { &mut *rp };
    let from = match have {
        // SAFETY: `have` is a live entry pointer when present.
        Some(x) => unsafe { (*x).at },
        None => 0,
    };
    let Some(i) = r.best(prompt, starts, spans, from) else {
        return have;
    };
    if !worth(r, i, from) {
        return have;
    }
    let st_at = r.states[i].at;
    let st_shared = r.states[i].shared;
    let tokens = r.states[i].tokens.clone();
    let decode_spans = r.states[i].spans.clone();
    // SAFETY: the family vtable is valid for the store's lifetime and `bytes` is required.
    let vt = unsafe { &*s.family.vtable };
    let bytes_fn = vt.bytes.expect("prompt cache family bytes callback");
    let bytes = bytes_fn(s.family.ptr, st_at);
    if bytes > s.budget {
        return have;
    }
    while s
        .held
        .saturating_add(s.spare())
        .saturating_add(bytes)
        > s.budget
    {
        let Some(v) = s.victim_but(have, prompt, born) else {
            return have;
        };
        s.remove(v);
        s.counts.evicted += 1;
    }
    let last = prompt.to_vec();
    let saved = match read(r, i) {
        Ok(saved) => saved,
        Err(_) => return have,
    };
    let charged = match vt.charged {
        Some(f) => f(s.family.ptr, saved),
        None => bytes,
    };
    let e = Box::new(pc::Entry {
        tokens,
        decode_spans,
        at: st_at,
        saved,
        bytes: charged,
        born,
        used: s.clock,
        last,
        shared: st_shared,
        branched: false,
        expired: false,
        borrowers: 0,
    });
    let ep = Box::into_raw(e);
    s.entries.push(ep);
    s.held += charged;
    Some(ep)
}

/// Whether reading disk state `i` costs less than prefilling the tokens it reaches past `from` (measured rates).
pub fn worth(r: &Rows, i: usize, from: u32) -> bool {
    let s = &r.states[i];
    if r.prefill_rate <= 0.0 {
        return true;
    }
    let read_s = (s.own + s.rows) as f64 / r.read_rate;
    let prefill_s = s.at.saturating_sub(from) as f64 / r.prefill_rate;
    read_s < prefill_s
}

/// Which state the next request would resume from.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ResumeFrom {
    #[default]
    None,
    Ram,
    Disk,
}

/// How much of a prompt the server resumes, and from where, with the estimated wait for the rest.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Resume {
    /// The prompt's tokens.
    pub tokens: u32,
    /// Tokens a kept state in RAM covers.
    pub ram: u32,
    /// Tokens a state on disk covers.
    pub disk: u32,
    pub disk_bytes: u64,
    pub from: ResumeFrom,
    /// The estimated wait: the disk read, then prefilling what is left.
    pub seconds: f64,
}

/// Where `prompt`'s next request would resume, read on the engine thread.
pub fn resumable(
    s: &mut pc::Store,
    prompt: &[u32],
    starts: &[u32],
    spans: &[Span],
) -> Resume {
    let mut out = Resume {
        tokens: prompt.len() as u32,
        ..Default::default()
    };
    if let Some(e) = s.find(prompt, starts, spans) {
        // SAFETY: `e` is a live entry pointer.
        out.ram = unsafe { (*e).at };
    }
    let Some(rp) = s.disk else {
        return finish_resume(s, out, 0.0);
    };
    // SAFETY: `s.disk` is a live rows store owned by the cache.
    let r = unsafe { &*rp };
    if let Some(i) = r.best(prompt, starts, spans, 0) {
        let st = &r.states[i];
        out.disk = st.at;
        out.disk_bytes = st.own + st.rows;
        if st.at > out.ram && worth(r, i, out.ram) {
            return finish_resume(s, out, out.disk_bytes as f64 / r.read_rate);
        }
    }
    finish_resume(s, out, 0.0)
}

fn finish_resume(s: &pc::Store, x: Resume, read_s: f64) -> Resume {
    let mut out = x;
    let start = if read_s > 0.0 { out.disk } else { out.ram };
    out.from = if read_s > 0.0 {
        ResumeFrom::Disk
    } else if out.ram > 0 {
        ResumeFrom::Ram
    } else {
        ResumeFrom::None
    };
    let rate = match s.disk {
        // SAFETY: `s.disk` is a live rows store while the cache lives.
        Some(rp) => unsafe { (*rp).prefill_rate },
        None => 0.0,
    };
    out.seconds = read_s
        + if rate > 0.0 {
            out.tokens.saturating_sub(start) as f64 / rate
        } else {
            0.0
        };
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::BoxError;
    use crate::rows_store::Options;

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

    static IMAGE: crate::rows_store::Image = crate::rows_store::Image {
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
            rows: Some(&IMAGE),
            ..Default::default()
        }
    }

    fn snapshots(vt: &pc::VTable) -> pc::Snapshots {
        pc::Snapshots {
            ptr: std::ptr::null_mut(),
            vtable: vt as *const pc::VTable,
        }
    }

    #[test]
    fn resumable_without_disk_reports_no_resume() {
        let vt = test_vtable();
        let mut store = pc::Store::init(snapshots(&vt), pc::Rules::default(), 1 << 20);
        let prompt: Vec<u32> = (0..700).collect();
        let resume = resumable(&mut store, &prompt, &[], &[]);
        assert_eq!(resume.tokens, 700);
        assert_eq!(resume.from, ResumeFrom::None);
        assert_eq!(resume.ram, 0);
        assert_eq!(resume.disk, 0);
        store.deinit();
    }

    #[test]
    fn resumable_reports_a_disk_state_and_recall_reads_it_back_byte_for_byte() {
        let vt = test_vtable();
        let root = format!("/tmp/tf-rows-read-{}", std::process::id());
        let _ = std::fs::remove_dir_all(&root);
        let r = Rows::open(
            snapshots(&vt),
            Options {
                root: &root,
                identity: 7,
                cap: 1 << 30,
                floor: 0,
                daily: 1 << 30,
                lookahead: 0,
                planned: false,
                verify: false,
            },
        )
        .unwrap();
        // SAFETY: the test owns the rows store.
        let rows = unsafe { &mut *r };
        let tokens: Vec<u32> = (0..600).collect();
        let original = fake_blank(std::ptr::null_mut(), 600).unwrap();
        let orig_data: Vec<u8> = (0..2400u32).map(|i| (i * 13 + 1) as u8).collect();
        // SAFETY: `original` is the `Box<FakeImage>` pointer returned by `fake_blank`.
        unsafe {
            (*(original as *mut FakeImage)).data.copy_from_slice(&orig_data);
        }
        let entry = pc::Entry {
            tokens,
            decode_spans: Vec::new(),
            at: 600,
            saved: original,
            bytes: 2400,
            born: 600,
            used: 0,
            last: Vec::new(),
            shared: false,
            branched: false,
            expired: false,
            borrowers: 0,
        };
        write::queued(rows, &entry, &[]);
        write::drain(rows, write::now_ns() + 60_000_000_000);
        assert_eq!(rows.states.len(), 1);
        fake_drop(std::ptr::null_mut(), original);

        let mut store = pc::Store::init(snapshots(&vt), pc::Rules::default(), 1 << 20);
        store.disk = Some(r);
        let prompt: Vec<u32> = (0..700).collect();
        let resume = resumable(&mut store, &prompt, &[], &[]);
        assert_eq!(resume.tokens, 700);
        assert_eq!(resume.ram, 0);
        assert_eq!(resume.disk, 600);
        assert_eq!(resume.disk_bytes, {
            // SAFETY: `r` is the live rows store stored in `store.disk`.
            let rr = unsafe { &*r };
            rr.states[0].own + rr.states[0].rows
        });
        assert_eq!(resume.from, ResumeFrom::Disk);
        assert!(resume.seconds > 0.0);

        let got = recall(&mut store, &prompt, 700, &[], &[], None).unwrap();
        // SAFETY: `got` is the live entry pointer just created.
        assert_eq!(unsafe { (*got).at }, 600);
        assert_eq!(unsafe { (*got).bytes }, 2400);
        assert_eq!(store.entries.len(), 1);
        assert_eq!(store.held, 2400);
        // SAFETY: `got` is live and its saved points at a `Box<FakeImage>`.
        let saved = unsafe { (*got).saved };
        let got_data = unsafe { &(*(saved as *const FakeImage)).data };
        assert_eq!(got_data, &orig_data);

        store.deinit();
        Rows::deinit(r);
        let _ = std::fs::remove_dir_all(&root);
    }
}
