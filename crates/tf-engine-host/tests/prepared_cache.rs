//! Prepared cache tests ported from `prepared.zig` and `prepared_digest_test.zig`.

use std::fs::{self, File, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use sha2::{Digest, Sha256};
use tf_config::{Config, Format};
use tf_engine_host::named::{Builder, Kind, Named};
use tf_engine_host::pack::Pack;
use tf_engine_host::prepared::{self, Cache, Key, PreparedError};
use tf_engine_host::release_shard::Cuts;

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "tf-prepared-cache-{tag}-{}-{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> String {
        self.0.to_string_lossy().into_owned()
    }

    fn dir(&self) -> &std::path::Path {
        &self.0
    }

    fn mkdir(&self, name: &str) {
        fs::create_dir_all(self.0.join(name)).unwrap();
    }

    fn write(&self, name: &str, bytes: &[u8]) {
        fs::write(self.0.join(name), bytes).unwrap();
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn safetensors(specs: &[(&str, &str, &[usize], Vec<u8>)]) -> Vec<u8> {
    let mut json = String::from("{\"__metadata__\":{\"format\":\"pt\"}");
    let mut at = 0usize;
    for (name, dtype, shape, data) in specs {
        let dt = tf_safetensors::DType::parse(dtype.as_bytes()).unwrap();
        let mut n = dt.size();
        for &d in *shape {
            n *= d;
        }
        assert_eq!(n, data.len());
        let shape_text: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        json.push_str(&format!(
            ",\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            name,
            dtype,
            shape_text.join(","),
            at,
            at + n
        ));
        at += n;
    }
    json.push('}');
    let mut out = Vec::with_capacity(8 + json.len() + at);
    out.extend_from_slice(&(json.len() as u64).to_le_bytes());
    out.extend_from_slice(json.as_bytes());
    for (_, _, _, data) in specs {
        out.extend_from_slice(data);
    }
    out
}

fn read_u64(b: &[u8], at: usize) -> u64 {
    u64::from_le_bytes(b[at..at + 8].try_into().unwrap())
}

fn write_u64(b: &mut [u8], at: usize, v: u64) {
    b[at..at + 8].copy_from_slice(&v.to_le_bytes());
}

#[test]
fn a_layers_images_round_trip_through_its_prepared_file_and_another_key_misses() {
    let tmp = TempDir::new("roundtrip");
    let root = tmp.path();
    let p = Pack::new();
    let key = Key {
        rank: 1,
        world: 2,
        o_groups: 8,
        blocks: vec![0, 1, 2],
        dspark: true,
        format: Format::Exl3,
        cuts: None,
        image_bias: false,
    };
    let mut c = Cache::open(&root, prepared::pack_digest(&p).unwrap(), &key, true, true).unwrap();
    let mut b = Builder::new(&p, false);
    // f32, bf16, f16, i16, then the release's u8 FP8 codes, E2M1 pairs and E8M0 scales
    let sizes = [4096usize, 5000, 16, 2, 4096, 2304, 77];
    let kinds = [Kind::F32, Kind::Bf16, Kind::F16, Kind::I16];
    for (i, &n) in sizes.iter().enumerate() {
        let kind = if i < 4 { kinds[i] } else { Kind::U8 };
        let bytes: Vec<u8> = (0..n)
            .map(|j| (j.wrapping_mul(31).wrapping_add(i)) as u8)
            .collect();
        let shape = [n / kind.size(), 1, 1, 1];
        b.out.push(Named {
            name: format!("L1.t{i}.trellis"),
            kind,
            shape,
            rank: 1,
            bytes,
        });
    }
    let mut miss = Builder::new(&p, false);
    assert!(!c.get(&mut miss, "L1", &b.out).unwrap());
    c.put(&b, "L1").unwrap();
    let mut back = Builder::new(&p, false);
    assert!(c.get(&mut back, "L1", &b.out).unwrap());
    assert_eq!(b.out.len(), back.out.len());
    for (x, y) in b.out.iter().zip(&back.out) {
        assert_eq!(x.name, y.name);
        assert_eq!(x.kind, y.kind);
        assert_eq!(x.rank, y.rank);
        assert_eq!(x.shape, y.shape);
        assert_eq!(x.bytes, y.bytes);
    }
    assert_eq!(c.stats.hits, 1);
    let raw = fs::read(format!("{}/L1.bin", c.root)).unwrap();
    assert_eq!(read_u64(&raw, 16 + 40) % 4096, 0);
    // another rank (or blocks, pack, builder source) is another folder
    let other_key = Key {
        rank: 0,
        ..key.clone()
    };
    let mut other = Cache::open(
        &root,
        prepared::pack_digest(&p).unwrap(),
        &other_key,
        false,
        false,
    )
    .unwrap();
    let mut none = Builder::new(&p, false);
    assert!(!other.get(&mut none, "L1", &b.out).unwrap());
    // a damaged payload is refused with VERIFY and the builder stays empty
    let f = OpenOptions::new()
        .read(true)
        .write(true)
        .open(format!("{}/L1.bin", c.root))
        .unwrap();
    f.write_all_at(b"x", 4096).unwrap();
    let mut bad = Builder::new(&p, false);
    assert!(!c.get(&mut bad, "L1", &b.out).unwrap());
    assert_eq!(bad.out.len(), 0);
}

#[test]
fn real_cache_separates_equal_stat_checkpoints_by_payload_and_shares_identical_content() {
    let tmp = TempDir::new("real");
    tmp.mkdir("a");
    tmp.mkdir("b");
    let image_a = safetensors(&[("q", "BF16", &[1], vec![1, 1])]);
    let mut image_b = image_a.clone();
    *image_b.last_mut().unwrap() = 3;
    tmp.write("a/model.safetensors", &image_a);
    tmp.write("b/model.safetensors", &image_b);
    let fa = File::open(tmp.dir().join("a/model.safetensors")).unwrap();
    let stat = fa.metadata().unwrap();
    let fb = OpenOptions::new()
        .read(true)
        .write(true)
        .open(tmp.dir().join("b/model.safetensors"))
        .unwrap();
    fb.set_times(fs::FileTimes::new().set_modified(stat.modified().unwrap()))
        .unwrap();
    assert_eq!(stat.len(), fb.metadata().unwrap().len());
    let dir_a = tmp.dir().join("a").to_string_lossy().into_owned();
    let dir_b = tmp.dir().join("b").to_string_lossy().into_owned();
    let pa = Pack::open(&dir_a).unwrap();
    let pb = Pack::open(&dir_b).unwrap();
    let root = tmp.path();
    let key = Key {
        rank: 0,
        world: 1,
        o_groups: 1,
        blocks: vec![],
        dspark: false,
        format: Format::Exl3,
        cuts: None,
        image_bias: false,
    };
    let mut ca = Cache::open(
        &root,
        prepared::pack_digest(&pa).unwrap(),
        &key,
        true,
        true,
    )
    .unwrap();
    let mut cb = Cache::open(
        &root,
        prepared::pack_digest(&pb).unwrap(),
        &key,
        true,
        true,
    )
    .unwrap();
    let mut original = Builder::new(&pa, false);
    original.out.push(Named {
        name: "q".to_string(),
        kind: Kind::Bf16,
        shape: [1, 1, 1, 1],
        rank: 1,
        bytes: vec![1, 1],
    });
    ca.put(&original, "L0").unwrap();
    let mut back = Builder::new(&pb, false);
    assert!(!cb.get(&mut back, "L0", &original.out).unwrap());
    assert_eq!(back.out.len(), 0);
    let last = image_a.len() - 1;
    fb.write_all_at(&image_a[last..], last as u64).unwrap();
    let digest_b = prepared::pack_digest(&pb).unwrap();
    assert_eq!(digest_b, prepared::pack_digest(&pa).unwrap());
    let mut same = Cache::open(&root, digest_b, &key, false, true).unwrap();
    assert_eq!(ca.root, same.root);
    assert!(same.get(&mut back, "L0", &original.out).unwrap());
}

#[test]
fn prepared_metadata_corruption_is_a_clean_miss_with_no_partial_publication() {
    let tmp = TempDir::new("corrupt");
    let root = tmp.path();
    let p = Pack::new();
    let key = Key {
        rank: 0,
        world: 1,
        o_groups: 1,
        blocks: vec![],
        dspark: false,
        format: Format::Exl3,
        cuts: None,
        image_bias: false,
    };
    let mut c = Cache::open(&root, [1u8; 32], &key, true, false).unwrap();
    let mut b = Builder::new(&p, false);
    b.out.push(Named {
        name: "q".to_string(),
        kind: Kind::Bf16,
        shape: [1, 1, 1, 1],
        rank: 1,
        bytes: vec![7, 7],
    });
    let path = format!("{}/L0.bin", c.root);
    for verify in [false, true] {
        c.verify = verify;
        c.put(&b, "L0").unwrap();
        let mut valid = Builder::new(&p, false);
        assert!(c.get(&mut valid, "L0", &b.out).unwrap());
        for bad_case in 0..10 {
            c.put(&b, "L0").unwrap();
            let mut raw = fs::read(&path).unwrap();
            match bad_case {
                0 => write_u64(&mut raw, 16 + 8, 5120),
                1 => raw[16] = 0,
                2 => write_u64(&mut raw, 16 + 40, u64::MAX),
                3 => raw[17] = 0,
                4 => raw[18..20].copy_from_slice(&u16::MAX.to_le_bytes()),
                5 => write_u64(&mut raw, 16 + 16, u64::MAX),
                7 => {
                    write_u64(&mut raw, 16 + 8, 2);
                    write_u64(&mut raw, 16 + 48, 4);
                }
                8 => raw[16] = 2,
                9 => {
                    write_u64(&mut raw, 16 + 8, u64::MAX);
                    write_u64(&mut raw, 16 + 16, 2);
                    raw[17] = 2;
                }
                6 => raw[12..16].copy_from_slice(&u32::MAX.to_le_bytes()),
                _ => unreachable!(),
            }
            fs::write(&path, &raw).unwrap();
            let mut back = Builder::new(&p, false);
            assert!(!c.get(&mut back, "L0", &b.out).unwrap());
            assert_eq!(back.out.len(), 0);
        }
    }
}

#[test]
fn version_bump_is_bad_version_and_a_clean_miss() {
    let tmp = TempDir::new("version");
    let root = tmp.path();
    let p = Pack::new();
    let key = Key {
        rank: 0,
        world: 1,
        o_groups: 1,
        blocks: vec![],
        dspark: false,
        format: Format::Exl3,
        cuts: None,
        image_bias: false,
    };
    let mut c = Cache::open(&root, [1u8; 32], &key, true, false).unwrap();
    let mut b = Builder::new(&p, false);
    b.out.push(Named {
        name: "q".to_string(),
        kind: Kind::Bf16,
        shape: [1, 1, 1, 1],
        rank: 1,
        bytes: vec![9, 9],
    });
    c.put(&b, "L0").unwrap();
    let path = format!("{}/L0.bin", c.root);
    let mut raw = fs::read(&path).unwrap();
    assert_eq!(u32::from_le_bytes(raw[8..12].try_into().unwrap()), 2);
    raw[8..12].copy_from_slice(&3u32.to_le_bytes());
    fs::write(&path, &raw).unwrap();
    let f = File::open(&path).unwrap();
    let mut back = Builder::new(&p, false);
    assert_eq!(
        prepared::read_into(&f, &mut back, false, &b.out),
        Err(PreparedError::BadVersion)
    );
    assert_eq!(back.out.len(), 0);
    c.verify = false;
    let mut miss = Builder::new(&p, false);
    assert!(!c.get(&mut miss, "L0", &b.out).unwrap());
    assert_eq!(miss.out.len(), 0);
}

#[test]
fn prepared_key_image_bias_gets_its_own_folder_and_text_only_key_keeps_its_name() {
    let digest = [3u8; 32];
    let base = Key {
        rank: 1,
        world: 2,
        o_groups: 8,
        blocks: vec![0, 1],
        dspark: false,
        format: Format::Exl3,
        cuts: None,
        image_bias: false,
    };
    let with = Key {
        image_bias: true,
        ..base.clone()
    };
    let off_explicit = Key {
        image_bias: false,
        ..base.clone()
    };
    let c0 = Cache::open("/nonexistent-prepared", digest, &base, false, false).unwrap();
    let c1 = Cache::open("/nonexistent-prepared", digest, &with, false, false).unwrap();
    let c2 = Cache::open("/nonexistent-prepared", digest, &off_explicit, false, false).unwrap();
    assert_ne!(c0.root, c1.root);
    assert_eq!(c0.root, c2.root);
}

#[test]
fn serving_key_carries_release_format_and_its_ranks_cuts_exl3_keeps_defaults() {
    let mut c = Config::default();
    let exl3 = prepared::key_for(&c, 1, 4, &[0, 1], false, false).unwrap();
    assert_eq!(exl3.format, Format::Exl3);
    assert_eq!(exl3.cuts, None);
    c.format = Format::ReleaseFp8;
    let rel = prepared::key_for(&c, 1, 4, &[0, 1], false, false).unwrap();
    assert_eq!(rel.format, Format::ReleaseFp8);
    assert_eq!(rel.cuts, Some(Cuts::of(&c, 1, 4).unwrap()));
}

#[test]
fn release_key_moves_with_its_resolved_cuts_even_at_the_same_shape() {
    let mut c = Config::default();
    c.format = Format::ReleaseFp8;
    let cuts = Cuts::of(&c, 1, 4).unwrap();
    let mut moved = cuts;
    moved.width.lo += 64;
    let digest = [7u8; 32];
    let mut roots: Vec<String> = Vec::new();
    for k in [Some(cuts), Some(moved), Some(cuts)] {
        let key = Key {
            rank: 1,
            world: 4,
            o_groups: 8,
            blocks: vec![0, 1],
            dspark: false,
            format: Format::ReleaseFp8,
            cuts: k,
            image_bias: false,
        };
        let cache = Cache::open("/nonexistent-prepared", digest, &key, false, false).unwrap();
        roots.push(cache.root);
    }
    assert_ne!(roots[0], roots[1]);
    assert_eq!(roots[0], roots[2]);
}

fn oracle_v3(files: &[(&str, &[u8])]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(b"TensorFold dsv41 pack v3");
    for (name, bytes) in files {
        let sha: [u8; 32] = Sha256::digest(bytes).into();
        h.update((name.len() as u64).to_le_bytes());
        h.update(name.as_bytes());
        h.update((bytes.len() as u64).to_le_bytes());
        h.update(sha);
    }
    h.finalize().into()
}

#[test]
fn pack_digest_frames_sorted_shards_and_pack_identity_reuses_a_cache() {
    let tmp = TempDir::new("digest");
    tmp.mkdir("pack");
    let first = safetensors(&[("a.weight", "BF16", &[65537], vec![3u8; 131074])]);
    let second = safetensors(&[("b.weight", "BF16", &[8, 4], vec![11u8; 64])]);
    tmp.write("pack/b.safetensors", &second);
    tmp.write("pack/a.safetensors", &first);
    let dir = tmp.dir().join("pack").to_string_lossy().into_owned();
    let p = Pack::open(&dir).unwrap();
    assert_eq!(p.files, vec!["a.safetensors", "b.safetensors"]);
    let expected = oracle_v3(&[
        ("a.safetensors", first.as_slice()),
        ("b.safetensors", second.as_slice()),
    ]);
    assert_eq!(prepared::pack_digest(&p).unwrap(), expected);
    assert_eq!(prepared::pack_identity(&p, None).unwrap(), expected);
    let key = Key {
        rank: 0,
        world: 1,
        o_groups: 1,
        blocks: vec![],
        dspark: false,
        format: Format::Exl3,
        cuts: None,
        image_bias: false,
    };
    let cache = Cache::open(&tmp.path(), [0x5a; 32], &key, false, false).unwrap();
    assert_eq!(
        prepared::pack_identity(&p, Some(&cache)).unwrap(),
        cache.pack_digest
    );
    let empty = Pack::new();
    let header_only: [u8; 32] = Sha256::digest(b"TensorFold dsv41 pack v3").into();
    assert_eq!(prepared::pack_digest(&empty).unwrap(), header_only);
    let mut absent = Pack::new();
    absent.dir = "/nonexistent-dsv41-pack".to_string();
    absent.files.push("absent.safetensors".to_string());
    assert_eq!(
        prepared::pack_identity(&absent, None),
        Err(PreparedError::NotFound)
    );
}
