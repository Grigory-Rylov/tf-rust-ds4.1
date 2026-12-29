//! Engram packing tests ported from `engram_pack_test.zig`.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use tf_engine_host::engram_pack::{layers_of, pack, shard_name, table_of, EngramPackError};
use tf_engine_host::engram_tables::Span;
use tf_engine_host::pack::{Pack, Span as ByteSpan};
use tf_engram::rows::{Header, HEADER_BYTES, ROW_BYTES, VALUES};

const ROWS: usize = 300;

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("tf-ep-{tag}-{}-{n}", std::process::id()));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> String {
        self.0.to_string_lossy().into_owned()
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn release(dir: &TempDir, layer: u32) {
    let weight_len = ROWS * VALUES;
    let scale_len = ROWS * 8;
    let weight_at = 6usize;
    let scale_at = weight_at + weight_len;
    let total = scale_at + scale_len;
    let header = format!(
        "{{\"__metadata__\":{{\"format\":\"pt\"}},\"norm{layer}.weight\":{{\"dtype\":\"BF16\",\"shape\":[3],\"data_offsets\":[0,6]}},\"layers.{layer}.engram.embed.weight\":{{\"dtype\":\"F8_E4M3\",\"shape\":[{ROWS},256],\"data_offsets\":[{weight_at},{scale_at}]}},\"layers.{layer}.engram.embed.scale\":{{\"dtype\":\"F8_E8M0\",\"shape\":[{ROWS},8],\"data_offsets\":[{scale_at},{total}]}}}}"
    );
    let mut bytes = Vec::with_capacity(8 + header.len() + total);
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    let mut data = vec![0u8; total];
    for i in 0..weight_len {
        data[weight_at + i] = (i % 251) as u8;
    }
    for i in 0..scale_len {
        data[scale_at + i] = ((i * 13 + 7) % 255) as u8;
    }
    bytes.extend_from_slice(&data);
    fs::write(dir.0.join(format!("model-{layer}.safetensors")), bytes).unwrap();
}

#[test]
fn engram_pack_the_shard_is_the_header_then_each_rows_256_codes_and_8_scales_however_chunked() {
    let src = TempDir::new("src");
    let out = TempDir::new("out");
    release(&src, 1);
    release(&src, 14);
    let p = Pack::open(&src.path()).unwrap();
    let layers = layers_of(&p);
    assert_eq!(layers, vec![1, 14]);
    let mut progress = |layer: u32, done: u64, total: u64| {
        assert!(layer == 1 || layer == 14);
        assert!(done <= total);
        assert_eq!(total, ROWS as u64);
    };
    assert_eq!(
        pack(&p, &out.path(), 1, Span::whole(ROWS as u64), 77, Some(&mut progress)).unwrap(),
        ROWS as u64
    );
    assert_eq!(
        pack(&p, &out.path(), 14, Span::whole(ROWS as u64), 1 << 20, None).unwrap(),
        ROWS as u64
    );
    for l in layers {
        let name = shard_name(l, Span::whole(ROWS as u64));
        assert_eq!(name, format!("engram-l{l}-r0of1.bin"));
        let bytes = fs::read(out.0.join(&name)).unwrap();
        let hdr: [u8; 48] = bytes[..48].try_into().unwrap();
        let h = Header::parse(&hdr, bytes.len() as u64).unwrap();
        assert_eq!(h.hi, ROWS as u64);
        assert_eq!(h.layer, l as u64);
        assert!(bytes[48..HEADER_BYTES as usize].iter().all(|&b| b == 0));
        let tab = table_of(&p, l).unwrap();
        let mut w = vec![0u8; ROWS * VALUES];
        let mut s = vec![0u8; ROWS * 8];
        p.read(
            tab.weight,
            ByteSpan {
                offset: 0,
                len: w.len() as u64,
                stride: 0,
                count: 1,
            },
            &mut w,
        )
        .unwrap();
        p.read(
            tab.scale,
            ByteSpan {
                offset: 0,
                len: s.len() as u64,
                stride: 0,
                count: 1,
            },
            &mut s,
        )
        .unwrap();
        for r in 0..ROWS {
            let rec = &bytes[HEADER_BYTES as usize + r * ROW_BYTES as usize..][..ROW_BYTES as usize];
            assert_eq!(&rec[..VALUES], &w[r * VALUES..][..VALUES]);
            assert_eq!(&rec[VALUES..], &s[r * 8..][..8]);
        }
    }
    assert!(!out.0.join("engram-l1-r0of1.bin.part").exists());
}

#[test]
fn engram_pack_rank_r_of_w_writes_only_its_rows_at_shard_relative_offsets() {
    let src = TempDir::new("src");
    let out = TempDir::new("out");
    release(&src, 1);
    let p = Pack::open(&src.path()).unwrap();
    let tab = table_of(&p, 1).unwrap();
    let spans = [
        Span {
            rank: 0,
            world: 3,
            lo: 0,
            hi: 100,
            total: ROWS as u64,
        },
        Span {
            rank: 1,
            world: 3,
            lo: 100,
            hi: 233,
            total: ROWS as u64,
        },
        Span {
            rank: 2,
            world: 3,
            lo: 233,
            hi: ROWS as u64,
            total: ROWS as u64,
        },
    ];
    let mut w = vec![0u8; ROWS * VALUES];
    p.read(
        tab.weight,
        ByteSpan {
            offset: 0,
            len: w.len() as u64,
            stride: 0,
            count: 1,
        },
        &mut w,
    )
    .unwrap();
    for sp in spans {
        assert_eq!(pack(&p, &out.path(), 1, sp, 41, None).unwrap(), sp.hi - sp.lo);
        let bytes = fs::read(out.0.join(shard_name(1, sp))).unwrap();
        let hdr: [u8; 48] = bytes[..48].try_into().unwrap();
        let h = Header::parse(&hdr, bytes.len() as u64).unwrap();
        assert_eq!(h.lo, sp.lo);
        assert_eq!(h.hi, sp.hi);
        assert_eq!(h.total, ROWS as u64);
        assert_eq!(
            &bytes[HEADER_BYTES as usize..HEADER_BYTES as usize + VALUES],
            &w[sp.lo as usize * VALUES..][..VALUES]
        );
    }
    assert_eq!(
        pack(
            &p,
            &out.path(),
            1,
            Span {
                lo: 0,
                hi: ROWS as u64 + 1,
                total: ROWS as u64,
                ..Span::whole(ROWS as u64)
            },
            41,
            None
        ),
        Err(EngramPackError::InvalidEngramSpan)
    );
    assert_eq!(
        pack(&p, &out.path(), 1, Span::whole(ROWS as u64), 0, None),
        Err(EngramPackError::InvalidChunk)
    );
}
