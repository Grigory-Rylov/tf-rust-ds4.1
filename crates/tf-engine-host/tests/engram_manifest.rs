//! Engram manifest tests ported from `engram_manifest_test.zig`.

use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use tf_engine_host::engram_manifest::{check, manifest_for, Manifest, FILENAME, TMP_NAME};
use tf_engine_host::engram_pack::{layers_of, pack, table_of};
use tf_engine_host::engram_tables::{Plan, Span};
use tf_engine_host::pack::Pack;
use tf_engram::rows::{HEADER_BYTES, ROW_BYTES, VALUES};

const ROWS: usize = 300;

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("tf-em-{tag}-{}-{n}", std::process::id()));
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

fn release(dir: &TempDir, layer: u32, norm: usize) {
    let weight_len = ROWS * VALUES;
    let scale_len = ROWS * 8;
    let norm_len = norm * 2;
    let weight_at = norm_len;
    let scale_at = weight_at + weight_len;
    let total = scale_at + scale_len;
    let header = format!(
        "{{\"__metadata__\":{{\"format\":\"pt\"}},\"norm{layer}.weight\":{{\"dtype\":\"BF16\",\"shape\":[{norm}],\"data_offsets\":[0,{norm_len}]}},\"layers.{layer}.engram.embed.weight\":{{\"dtype\":\"F8_E4M3\",\"shape\":[{ROWS},256],\"data_offsets\":[{weight_at},{scale_at}]}},\"layers.{layer}.engram.embed.scale\":{{\"dtype\":\"F8_E8M0\",\"shape\":[{ROWS},8],\"data_offsets\":[{scale_at},{total}]}}}}"
    );
    let mut bytes = Vec::with_capacity(8 + header.len() + total);
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    let mut data = vec![0u8; total];
    for i in 0..weight_len {
        data[weight_at + i] = ((i + layer as usize * 17) % 251) as u8;
    }
    for i in 0..scale_len {
        data[scale_at + i] = ((i * 13 + layer as usize * 7 + 7) % 255) as u8;
    }
    bytes.extend_from_slice(&data);
    fs::write(dir.0.join(format!("model-{layer}.safetensors")), bytes).unwrap();
}

fn pack_release(src: &TempDir, out: &TempDir, seed: u64) {
    let p = Pack::open(&src.path()).unwrap();
    let layers = layers_of(&p);
    let mut plans: Vec<Plan> = Vec::new();
    let mut spans: Vec<Span> = Vec::new();
    for &l in &layers {
        let tab = table_of(&p, l).unwrap();
        pack(&p, &out.path(), l, Span::whole(tab.rows), 77, None).unwrap();
        plans.push(tab);
        spans.push(Span::whole(tab.rows));
    }
    let m = Manifest::build(&out.path(), &p, &plans, &spans, seed).unwrap();
    m.write(&out.path()).unwrap();
}

fn flip(path: &PathBuf, at: u64) {
    flip_by(path, at, 1);
}

fn flip_by(path: &PathBuf, at: u64, delta: u8) {
    let mut f = OpenOptions::new().read(true).write(true).open(path).unwrap();
    f.seek(SeekFrom::Start(at)).unwrap();
    let mut b = [0u8; 1];
    f.read_exact(&mut b).unwrap();
    b[0] = b[0].wrapping_add(delta);
    f.seek(SeekFrom::Start(at)).unwrap();
    f.write_all(&b).unwrap();
}

#[test]
fn engram_manifest_a_good_table_passes_the_parse_holds_its_fields_and_full_verifies_every_byte() {
    let src = TempDir::new("src");
    let out = TempDir::new("out");
    release(&src, 1, 3);
    release(&src, 14, 3);
    pack_release(&src, &out, 11);
    let ck = check(&src.path(), &out.path(), false).unwrap();
    assert!(ck.samples > 0);
    let text = fs::read(out.0.join(FILENAME)).unwrap();
    let m = Manifest::parse(&text).unwrap();
    assert_eq!(m.version, 1);
    assert_eq!(m.rows, ROW_BYTES);
    assert_eq!(m.tables.len(), 2);
    assert_eq!(m.sources.len(), 4);
    assert_eq!(m.tables[1].layer, 14);
    assert_eq!(m.tables[1].hi, ROWS as u64);
    assert!(m.samples.len() >= 49);
    let full = check(&src.path(), &out.path(), true).unwrap();
    assert_eq!(ck.samples, full.samples);
    assert!(full.bytes > ck.bytes);
}

#[test]
fn engram_manifest_a_flipped_byte_in_a_sampled_row_refuses_the_boot() {
    let src = TempDir::new("src");
    let out = TempDir::new("out");
    release(&src, 1, 3);
    release(&src, 14, 3);
    pack_release(&src, &out, 11);
    let text = fs::read(out.0.join(FILENAME)).unwrap();
    let m = Manifest::parse(&text).unwrap();
    let x = m.samples[1];
    assert!(x != 0 && x != ROWS as u64 - 1);
    flip(
        &out.0.join("engram-l14-r0of1.bin"),
        HEADER_BYTES + x * ROW_BYTES + 10,
    );
    assert_eq!(
        check(&src.path(), &out.path(), false),
        Err(tf_engine_host::engram_manifest::EngramManifestError::EngramSampleMismatch)
    );
}

#[test]
fn engram_manifest_shards_that_moved_in_the_release_refuse_the_boot() {
    let src = TempDir::new("src");
    let other = TempDir::new("other");
    let out = TempDir::new("out");
    release(&src, 1, 3);
    release(&src, 14, 3);
    pack_release(&src, &out, 11);
    release(&other, 1, 9);
    release(&other, 14, 9);
    assert_eq!(
        check(&other.path(), &out.path(), false),
        Err(tf_engine_host::engram_manifest::EngramManifestError::EngramSourceMismatch)
    );
}

#[test]
fn engram_manifest_the_manifest_path_rebuilds_for_existing_tables_and_refuses_a_flipped_row() {
    let src = TempDir::new("src");
    let out = TempDir::new("out");
    release(&src, 1, 3);
    release(&src, 14, 3);
    pack_release(&src, &out, 11);
    fs::remove_file(out.0.join(FILENAME)).unwrap();
    let mr = manifest_for(&src.path(), &out.path(), 11).unwrap();
    assert_eq!(mr.tables, 2);
    assert!(check(&src.path(), &out.path(), false).unwrap().samples > 0);
    let text = fs::read(out.0.join(FILENAME)).unwrap();
    let m = Manifest::parse(&text).unwrap();
    assert_eq!(m.tables.len(), 2);
    assert_eq!(m.tables[1].layer, 14);
    assert!(m.samples.len() >= 49);

    fs::remove_file(out.0.join(FILENAME)).unwrap();
    let x = ROWS as u64 - 1;
    flip(
        &out.0.join("engram-l14-r0of1.bin"),
        HEADER_BYTES + x * ROW_BYTES + 10,
    );
    assert_eq!(
        manifest_for(&src.path(), &out.path(), 11),
        Err(tf_engine_host::engram_manifest::EngramManifestError::EngramSampleMismatch)
    );
    assert!(!out.0.join(FILENAME).exists());
    assert!(!out.0.join(TMP_NAME).exists());
}

#[test]
fn engram_manifest_no_manifest_beside_the_tables_refuses_the_boot() {
    let src = TempDir::new("src");
    let out = TempDir::new("out");
    release(&src, 1, 3);
    release(&src, 14, 3);
    pack_release(&src, &out, 11);
    fs::remove_file(out.0.join(FILENAME)).unwrap();
    assert_eq!(
        check(&src.path(), &out.path(), false),
        Err(tf_engine_host::engram_manifest::EngramManifestError::EngramManifestMissing)
    );
}

#[test]
fn engram_manifest_a_table_whose_rows_start_at_2_pow_62_is_refused_not_wrapped() {
    let src = TempDir::new("src");
    let out = TempDir::new("out");
    release(&src, 1, 3);
    release(&src, 14, 3);
    pack_release(&src, &out, 11);
    let shift: u64 = 1 << 62;
    let shard = out.0.join("engram-l1-r0of1.bin");
    {
        let mut f = OpenOptions::new().read(true).write(true).open(&shard).unwrap();
        let mut hb = [0u8; 48];
        f.read_exact(&mut hb).unwrap();
        for w in [2usize, 3, 4] {
            let v = u64::from_le_bytes(hb[8 * w..8 * w + 8].try_into().unwrap());
            hb[8 * w..8 * w + 8].copy_from_slice(&v.wrapping_add(shift).to_le_bytes());
        }
        f.seek(SeekFrom::Start(0)).unwrap();
        f.write_all(&hb).unwrap();
    }
    let text = fs::read(out.0.join(FILENAME)).unwrap();
    let mut m = Manifest::parse(&text).unwrap();
    for x in m.samples.iter_mut() {
        *x = x.wrapping_add(shift);
    }
    for t in m.tables.iter_mut() {
        t.lo = t.lo.wrapping_add(shift);
        t.hi = t.hi.wrapping_add(shift);
        t.total = t.total.wrapping_add(shift);
    }
    fs::write(out.0.join(FILENAME), m.render()).unwrap();
    assert_eq!(
        check(&src.path(), &out.path(), false),
        Err(tf_engine_host::engram_manifest::EngramManifestError::EngramShardCorrupt)
    );
}

#[test]
fn engram_manifest_a_ranks_shard_that_starts_past_row_0_reads_at_its_own_offsets_and_guards_both_end_rows() {
    let src = TempDir::new("src");
    let out = TempDir::new("out");
    release(&src, 1, 3);
    let p = Pack::open(&src.path()).unwrap();
    let span = Span {
        rank: 1,
        world: 3,
        lo: 100,
        hi: 233,
        total: ROWS as u64,
    };
    pack(&p, &out.path(), 1, span, 50, None).unwrap();
    let tab = table_of(&p, 1).unwrap();
    let m = Manifest::build(&out.path(), &p, &[tab], &[span], 5).unwrap();
    m.write(&out.path()).unwrap();
    let got = check(&src.path(), &out.path(), false).unwrap();
    assert!(got.samples >= 2);
    let shard = out.0.join("engram-l1-r1of3.bin");
    for local in [0u64, span.hi - span.lo - 1] {
        let at = HEADER_BYTES + local * ROW_BYTES + 17;
        flip(&shard, at);
        assert_eq!(
            check(&src.path(), &out.path(), false),
            Err(tf_engine_host::engram_manifest::EngramManifestError::EngramSampleMismatch)
        );
        flip_by(&shard, at, 0xff);
        check(&src.path(), &out.path(), false).unwrap();
    }
}
