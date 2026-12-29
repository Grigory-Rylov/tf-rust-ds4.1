//! TF_IMPRINT_VERIFY=1: a state just written is read back from disk and its image compared, piece by piece, with RAM's.
//!
//! Port of `ref/rows_verify.zig`.

use crate::prompt_cache as pc;
use crate::rows_image as image;
use crate::rows_read as read;
use crate::rows_store::{Rows, RowsError};

const PIECE: u64 = 16 << 20;

/// Disk state `i` read into a new state and compared with `saved`, the kept state it was written from; a line logged.
pub fn state(r: &mut Rows, i: usize, saved: pc::Saved) {
    let at = r.states[i].at;
    let quiet = cfg!(test);
    match compare(r, i, saved) {
        Err(err) => {
            r.counts.differed += 1;
            if !quiet {
                eprintln!(
                    "imprint verify: {} tokens read back differ or failed ({})",
                    at, err
                );
            }
        }
        Ok(()) => {
            r.counts.verified += 1;
            if !quiet {
                eprintln!(
                    "imprint verify: {} tokens read back byte-equal to the kept state ({} so far)",
                    at, r.counts.verified
                );
            }
        }
    }
}

fn compare(r: &mut Rows, i: usize, saved: pc::Saved) -> Result<(), RowsError> {
    let at = r.states[i].at;
    let parts = r.parts(at)?;
    let back = read::read(r, i)?;
    // SAFETY: the family vtable is valid for the store's lifetime and `drop` is required.
    let drop_fn = unsafe { &*r.family.vtable }
        .drop
        .expect("prompt cache family drop callback");
    let res = compare_inner(r, &parts, saved, back);
    drop_fn(r.family.ptr, back);
    res
}

fn compare_inner(
    r: &mut Rows,
    parts: &[image::Part],
    saved: pc::Saved,
    back: pc::Saved,
) -> Result<(), RowsError> {
    let cap = image::image_bytes(parts).min(PIECE) as usize;
    let mut a = vec![0u8; cap];
    let mut b = vec![0u8; cap];
    // SAFETY: `r.img` is a valid family image vtable.
    let gather = unsafe { (*r.img).gather };
    let family_ptr = r.family.ptr;
    let mut off: u64 = 0;
    for p in parts {
        let mut done: u64 = 0;
        while done < p.bytes {
            let n = std::cmp::min(PIECE, p.bytes - done) as usize;
            let g = [image::Range {
                off: off + done,
                len: n as u64,
            }];
            gather(family_ptr, saved, &g, &mut a[..n]).map_err(RowsError::from)?;
            gather(family_ptr, back, &g, &mut b[..n]).map_err(RowsError::from)?;
            if a[..n] != b[..n] {
                return Err(RowsError::ImageDiffers);
            }
            done += n as u64;
        }
        off += p.bytes;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::BoxError;
    use crate::cache_modes::Span;
    use crate::rows_file as file;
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
    fn verify_accepts_a_state_just_written_and_counts_it() {
        let vt = test_vtable();
        let root = format!("/tmp/tf-rows-verify-{}", std::process::id());
        let _ = std::fs::remove_dir_all(&root);
        let r = Rows::open(
            snapshots(&vt),
            Options {
                root: &root,
                identity: 5,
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
        // SAFETY: `original` is a `Box<FakeImage>` pointer.
        unsafe {
            let img = &mut *(original as *mut FakeImage);
            for (i, b) in img.data.iter_mut().enumerate() {
                *b = (i * 7 + 3) as u8;
            }
        }
        let entry = pc::Entry {
            tokens,
            decode_spans: Vec::<Span>::new(),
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
        crate::rows_write::queued(rows, &entry, &[]);
        crate::rows_write::drain(rows, crate::rows_write::now_ns() + 60_000_000_000);
        assert_eq!(rows.states.len(), 1);
        // SAFETY: `original` came from `fake_blank`.
        state(rows, 0, original);
        assert_eq!(rows.counts.verified, 1);
        assert_eq!(rows.counts.differed, 0);
        let _ = file::Kind::State;
        fake_drop(std::ptr::null_mut(), original);
        Rows::deinit(r);
        let _ = std::fs::remove_dir_all(&root);
    }
}
