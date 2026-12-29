//! Header-only pack tests ported from `pack.zig`.

use std::fs::{self, OpenOptions};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use tf_engine_host::exl3_layout::{Codebook, MARKER_MCG, MARKER_MUL1};
use tf_engine_host::pack::{Pack, PackError, Span};
use tf_safetensors::{DType, MAX_HEADER_BYTES};

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "tf-pack-{tag}-{}-{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> String {
        self.0.to_string_lossy().into_owned()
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

fn image(specs: &[(&str, &str, &[usize], u8)]) -> Vec<u8> {
    let mut json = String::from("{\"__metadata__\":{\"format\":\"pt\"}");
    let mut at = 0usize;
    for (name, dtype, shape, _) in specs {
        let dt = DType::parse(dtype.as_bytes()).unwrap();
        let mut n = dt.size();
        for &d in *shape {
            n *= d;
        }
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
    for (_, dtype, shape, fill) in specs {
        let mut n = DType::parse(dtype.as_bytes()).unwrap().size();
        for &d in *shape {
            n *= d;
        }
        out.resize(out.len() + n, *fill);
    }
    out
}

#[test]
fn a_folder_by_its_headers_index_order_groups_checked_and_markers() {
    let tmp = TempDir::new("open");
    let one = image(&[
        ("x.trellis", "I16", &[2, 16, 16], 0),
        ("x.suh", "F16", &[32], 0),
        ("x.svh", "F16", &[256], 0),
        ("x.mcg", "I32", &[], 0),
    ]);
    let two = image(&[("y.weight", "BF16", &[3, 2], 7)]);
    tmp.write("b.safetensors", &one);
    tmp.write("a.safetensors", &two);
    let p = Pack::open(&tmp.path()).unwrap();
    assert_eq!(p.files[0], "a.safetensors");
    assert_eq!(p.files[1], "b.safetensors");
    assert_eq!(p.get("y.weight").unwrap().nbytes, 12);
    assert_eq!(p.marker("x").unwrap().as_deref(), Some("x.mcg"));
    assert_eq!(p.marker("y").unwrap(), None);
    assert_eq!(p.scale("y"), None);
    assert_eq!(p.need("missing"), Err(PackError::MissingTensor));
    assert_eq!(p.missing, 0);
}

#[test]
fn index_weight_map_selects_owned_tensors_and_counts_missing_shards() {
    let tmp = TempDir::new("index");
    tmp.write(
        "model.safetensors.index.json",
        br#"{"weight_map":{"a":"a.safetensors","b":"b.safetensors","c":"missing.safetensors"}}"#,
    );
    tmp.write("a.safetensors", &image(&[("a", "U8", &[2], 1)]));
    tmp.write("b.safetensors", &image(&[("b", "U8", &[3], 2)]));
    let p = Pack::open(&tmp.path()).unwrap();
    assert_eq!(p.files, vec!["a.safetensors", "b.safetensors"]);
    assert_eq!(p.missing, 1);
    assert_eq!(p.get("a").unwrap().nbytes, 2);
    assert_eq!(p.get("b").unwrap().nbytes, 3);
    assert_eq!(p.get("c"), None);
}

#[test]
fn bad_indexes_are_refused() {
    let cases = [
        &br#"[]"#[..],
        &br#"{}"#[..],
        &br#"{"weight_map":[]}"#[..],
        &br#"{"weight_map":{}}"#[..],
        &br#"{"weight_map":{"a":"../a.safetensors"}}"#[..],
        &br#"{"weight_map":{"a":"."}}"#[..],
        &br#"{"weight_map":{"a":1}}"#[..],
    ];
    for json in cases {
        let mut p = Pack::new();
        assert_eq!(p.use_index(json), Err(PackError::BadIndex), "{:?}", String::from_utf8_lossy(json));
    }
}

#[test]
fn a_shards_header_length_is_read_as_core_reads_it() {
    let good = image(&[("y.weight", "BF16", &[3, 2], 7)]);
    let lengths: [Option<u64>; 5] = [
        None,
        Some(good.len() as u64 - 7),
        Some(MAX_HEADER_BYTES + 1),
        Some(u64::MAX),
        Some(u64::MAX - 7),
    ];
    for (idx, length) in lengths.into_iter().enumerate() {
        let tmp = TempDir::new(&format!("len{idx}"));
        let mut bytes = good.clone();
        if let Some(n) = length {
            bytes[..8].copy_from_slice(&n.to_le_bytes());
        }
        tmp.write("a.safetensors", &bytes);
        if length == Some(MAX_HEADER_BYTES + 1) {
            let f = OpenOptions::new()
                .read(true)
                .write(true)
                .open(tmp.0.join("a.safetensors"))
                .unwrap();
            f.set_len(MAX_HEADER_BYTES + 16).unwrap();
        }
        match length {
            None => {
                let p = Pack::open(&tmp.path()).unwrap();
                assert_eq!(p.get("y.weight").unwrap().nbytes, 12);
            }
            Some(_) => {
                assert_eq!(Pack::open(&tmp.path()).unwrap_err(), PackError::BadSafetensors);
            }
        }
    }
}

#[test]
fn pack_read_returns_contiguous_and_strided_runs_and_refuses_bad_spans() {
    let tmp = TempDir::new("read");
    let header = r#"{"v":{"dtype":"U8","shape":[12],"data_offsets":[0,12]}}"#;
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend(0u8..12u8);
    tmp.write("a.safetensors", &bytes);
    let p = Pack::open(&tmp.path()).unwrap();
    let info = p.get("v").unwrap();
    let mut out = [0u8; 6];
    p.read(
        info,
        Span {
            offset: 2,
            len: 2,
            stride: 4,
            count: 3,
        },
        &mut out,
    )
    .unwrap();
    assert_eq!(out, [2, 3, 6, 7, 10, 11]);
    let mut one = [0u8; 3];
    p.read(
        info,
        Span {
            offset: 9,
            len: 3,
            stride: 0,
            count: 1,
        },
        &mut one,
    )
    .unwrap();
    assert_eq!(one, [9, 10, 11]);
    let mut bad = [0u8; 8];
    assert_eq!(
        p.read(
            info,
            Span {
                offset: 8,
                len: 8,
                stride: 0,
                count: 1,
            },
            &mut bad
        ),
        Err(PackError::BadSpan)
    );
    assert_eq!(
        p.read(
            info,
            Span {
                offset: 0,
                len: 2,
                stride: 0,
                count: 1,
            },
            &mut bad
        ),
        Err(PackError::BadSpan)
    );
}

#[test]
fn codebook_reads_the_marker_value_and_refuses_odd_half_widths_without_mul1() {
    let tmp = TempDir::new("codebook");
    let mut with_marker = image(&[
        ("p.trellis", "I16", &[8, 8, 32], 0),
        ("p.suh", "F16", &[128], 0),
        ("p.svh", "F16", &[128], 0),
        ("p.mul1", "I32", &[], 0),
    ]);
    let at = with_marker.len() - 4;
    with_marker[at..].copy_from_slice(&MARKER_MUL1.to_le_bytes());
    tmp.write("model.safetensors", &with_marker);
    let p = Pack::open(&tmp.path()).unwrap();
    assert_eq!(p.codebook("p").unwrap(), Codebook::Mul1);

    let mut bad_value = with_marker.clone();
    bad_value[at..].copy_from_slice(&0x1234_5678u32.to_le_bytes());
    tmp.write("model.safetensors", &bad_value);
    let p = Pack::open(&tmp.path()).unwrap();
    assert_eq!(p.codebook("p"), Err(PackError::UnknownCodebookMarker));

    let odd = image(&[
        ("q.trellis", "I16", &[8, 8, 24], 0),
        ("q.suh", "F16", &[128], 0),
        ("q.svh", "F16", &[128], 0),
    ]);
    tmp.write("model.safetensors", &odd);
    let p = Pack::open(&tmp.path()).unwrap();
    assert_eq!(p.codebook("q"), Err(PackError::BadMarker));

    let mut odd_mcg = image(&[
        ("q.trellis", "I16", &[8, 8, 24], 0),
        ("q.suh", "F16", &[128], 0),
        ("q.svh", "F16", &[128], 0),
        ("q.mcg", "I32", &[], 0),
    ]);
    let at = odd_mcg.len() - 4;
    odd_mcg[at..].copy_from_slice(&MARKER_MCG.to_le_bytes());
    tmp.write("model.safetensors", &odd_mcg);
    let p = Pack::open(&tmp.path()).unwrap();
    assert_eq!(p.codebook("q"), Err(PackError::BadMarker));
}

#[test]
fn add_header_dump_indexes_header_bytes_without_payload() {
    let mut p = Pack::new();
    let dump = image(&[("a", "U8", &[4], 0)]);
    p.add_header_dump("dump", &dump).unwrap();
    assert_eq!(p.get("a").unwrap().nbytes, 4);
    assert_eq!(p.files, vec!["dump"]);
    assert_eq!(p.add_header_dump("short", &[0; 7]), Err(PackError::BadSafetensors));
    assert_eq!(p.add_header_dump("bad", &[9, 0, 0, 0, 0, 0, 0, 0]), Err(PackError::BadSafetensors));
}
