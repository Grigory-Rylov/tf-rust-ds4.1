//! Direct/buffered positional reads, ported from `direct_io.zig` and `pack_read.zig`.

use std::fs;
use std::path::PathBuf;

use tf_engine_host::pack_read::{fits, span, PackReadError, Reader};

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "tf-pr-{tag}-{}-{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn pattern(i: usize) -> u8 {
    (i % 251) as u8
}

#[test]
fn span_and_fits() {
    assert_eq!(span(0, 1), 4096);
    assert_eq!(span(4095, 2), 8192);
    assert_eq!(span(4096, 4096), 4096);
    assert_eq!(span(100, 2 * 4096), 3 * 4096);
    assert!(span(4095, fits(1 << 20)) <= 1 << 20);
}

#[test]
fn direct_reads_return_the_same_bytes_as_buffered_reads() {
    let dir = TempDir::new("same");
    let path = dir.0.join("data.bin");
    let n = (1 << 21) + 123;
    let data: Vec<u8> = (0..n).map(pattern).collect();
    fs::write(&path, &data).unwrap();

    let mut direct = Reader::open(&path, true).unwrap();
    let mut buffered = Reader::open(&path, false).unwrap();
    for (offset, len) in [
        (0usize, 1usize),
        (1, 4095),
        (4095, 2),
        (12345, 100000),
        (8192, 1 << 19),
    ] {
        let mut a = vec![0u8; len];
        let mut b = vec![0u8; len];
        direct.read(&mut a, offset as u64).unwrap();
        buffered.read(&mut b, offset as u64).unwrap();
        assert_eq!(a, &data[offset..offset + len]);
        assert_eq!(b, &data[offset..offset + len]);
        assert_eq!(a, b);
    }
    let mut tail = [0u8; 8];
    assert_eq!(
        direct.read(&mut tail, (n - 3) as u64).unwrap_err(),
        PackReadError::ShortRead
    );
    let mut past = [0u8; 1];
    assert_eq!(
        direct.read(&mut past, (n + 100) as u64).unwrap_err(),
        PackReadError::ShortRead
    );
    assert_eq!(
        buffered.read(&mut past, (n + 100) as u64).unwrap_err(),
        PackReadError::ShortRead
    );
}

#[test]
fn a_read_larger_than_the_direct_scratch_span_is_split_across_aligned_chunks() {
    let dir = TempDir::new("chunk");
    let path = dir.0.join("big.bin");
    let n = 9 << 20;
    let data: Vec<u8> = (0..n).map(pattern).collect();
    fs::write(&path, &data).unwrap();
    let mut r = Reader::open(&path, true).unwrap();
    let mut out = vec![0u8; (8 << 20) + 4096];
    r.read(&mut out, 100).unwrap();
    assert_eq!(out, &data[100..100 + out.len()]);
}
