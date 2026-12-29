//! Prepared-only boot tests ported from `prepared_only_test.zig` and `prepared_safety_test.zig`.

use std::fs::{self, OpenOptions};
use std::os::fd::AsRawFd;
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use tf_config::Format;
use tf_engine_host::exl3_layout::{Codebook, MARKER_MUL1};
use tf_engine_host::named::{Builder, Kind, Named};
use tf_engine_host::pack::Pack;
use tf_engine_host::prepared::{self, Cache, Key, PreparedError};
use tf_engine_host::prepared_only::{self, PreparedOnlyError};
use tf_engine_host::prepared_json;
use tf_json::{Options, Value};

const CONFIG: &str = r###"{
    "architectures": [
        "DeepseekV41ForCausalLM"
    ],
    "model_type": "deepseek_v41",
    "dtype": "bfloat16",
    "transformers_version": "5.6.0",
    "bos_token_id": 0,
    "eos_token_id": 1,
    "pad_token_id": 2,
    "image_token_id": 129264,
    "quantization_config": {
        "quant_method": "exl3",
        "version": "1.4.2",
        "avg_bits": 2.9,
        "head_bits": 6,
        "calibration": {
            "rows": 250,
            "cols": 2048
        },
        "out_scales": "always",
        "codebook": "mul1",
        "original_quantization_config": {
            "quant_method": "fp8",
            "activation_scheme": "dynamic",
            "weight_block_size": [
                32,
                32
            ],
            "scale_fmt": "ue8m0",
            "expert_dtype": "fp4"
        },
        "mtp_bits": 4
    },
    "text_config": {
        "model_type": "deepseek_v41_text",
        "vocab_size": 129280,
        "hidden_size": 5120,
        "moe_intermediate_size": 2304,
        "num_hidden_layers": 40,
        "num_attention_heads": 64,
        "num_key_value_heads": 1,
        "head_dim": 512,
        "qk_rope_head_dim": 64,
        "q_lora_rank": 1280,
        "o_lora_rank": 1024,
        "o_groups": 8,
        "hidden_act": "silu",
        "swiglu_limit": 10.0,
        "rms_norm_eps": 1e-20,
        "attention_bias": false,
        "attention_dropout": 0.0,
        "initializer_range": 0.02,
        "use_cache": true,
        "tie_word_embeddings": false,
        "max_position_embeddings": 1048576,
        "rope_theta": 10000,
        "rope_scaling": {
            "rope_type": "yarn",
            "factor": 16,
            "beta_fast": 32,
            "beta_slow": 1,
            "original_max_position_embeddings": 65536
        },
        "n_routed_experts": 384,
        "n_shared_experts": 1,
        "num_experts_per_tok": 6,
        "scoring_func": "sqrtsoftplus",
        "topk_method": "noaux_tc",
        "norm_topk_prob": true,
        "routed_scaling_factor": 1.5,
        "sliding_window": 128,
        "compress_ratios": [
            0,
            0,
            2,
            2,
            2,
            2,
            2,
            2,
            2,
            2,
            2,
            2,
            2,
            2,
            2,
            2,
            2,
            2,
            2,
            2,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            1,
            0,
            0,
            0
        ],
        "compress_rope_theta": 160000,
        "kv_source_layer_ids": [
            2,
            8,
            14,
            20
        ],
        "index_source_layer_ids": [
            2,
            8,
            14,
            20,
            24,
            28,
            32,
            36
        ],
        "index_n_heads": 32,
        "index_head_dim": 128,
        "index_topk": 512,
        "candidate_source_layer_id": 20,
        "candidate_topk_blocks": 2048,
        "candidate_block_size": 8,
        "hc_mult": 4,
        "hc_sinkhorn_iters": 20,
        "hc_eps": 1e-06,
        "engram_layer_ids": [
            1,
            14
        ],
        "engram_num_embeddings": [
            384006168,
            384016682
        ],
        "engram_max_ngram_size": 4,
        "engram_vocab_size": 16000000,
        "engram_n_heads": 8,
        "engram_head_dim": 256,
        "engram_pad_token_id": 2,
        "engram_compressed_vocab_size": 99092,
        "num_nextn_predict_layers": 3,
        "dspark_block_size": 5,
        "dspark_noise_token_id": 128799,
        "dspark_target_layer_ids": [
            37,
            38,
            39
        ],
        "dspark_markov_rank": 256,
        "dspark_n_routed_experts": 128,
        "dspark_num_experts_per_tok": 3
    },
    "vision_config": {
        "model_type": "deepseek_v41_vision",
        "num_hidden_layers": 32,
        "hidden_size": 1024,
        "num_attention_heads": 16,
        "intermediate_size": 2816,
        "patch_size": 14,
        "rope_theta": 10000,
        "downsample_ratio": 3,
        "max_image_tokens": 1024,
        "min_pixels": 295936,
        "max_wh_ratio": null
    },
    "engram_table_dir": null
}"###;

static NEXT_DIR: AtomicU64 = AtomicU64::new(0);
static ENV_LOCK: Mutex<()> = Mutex::new(());

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let n = NEXT_DIR.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "tf-prepared-only-{tag}-{}-{n}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&path);
        fs::create_dir_all(&path).unwrap();
        Self(path)
    }

    fn path(&self) -> String {
        self.0.to_string_lossy().into_owned()
    }

    fn dir(&self) -> &Path {
        &self.0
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

fn fixture_key() -> Key {
    Key {
        rank: 0,
        world: 1,
        o_groups: 8,
        blocks: vec![0],
        dspark: false,
        format: Format::Exl3,
        cuts: None,
        image_bias: false,
    }
}

fn write_checkpoint(tmp: &TempDir, config: &str) -> String {
    let dir = tmp.dir().join("checkpoint");
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("config.json"), config).unwrap();
    let weights = safetensors(&[
        ("q.weight", "BF16", &[4], vec![0x45; 8]),
        (
            "head.mul1",
            "I32",
            &[],
            MARKER_MUL1.to_le_bytes().to_vec(),
        ),
    ]);
    fs::write(dir.join("weights.safetensors"), &weights).unwrap();
    dir.to_string_lossy().into_owned()
}

fn images(pack: &Pack) -> Builder<'_> {
    let mut b = Builder::new(pack, false);
    b.out.push(Named {
        name: "q.weight".to_string(),
        kind: Kind::Bf16,
        shape: [4, 1, 1, 1],
        rank: 1,
        bytes: vec![0x45; 8],
    });
    b
}

fn folder_hex(c: &Cache) -> String {
    Path::new(&c.root)
        .parent()
        .unwrap()
        .file_name()
        .unwrap()
        .to_string_lossy()
        .into_owned()
}

fn publish_config(tmp: &TempDir, root: &str, key: &Key, config: &str) -> Cache {
    let cp = write_checkpoint(tmp, config);
    let p = Pack::open(&cp).unwrap();
    let digest = prepared::pack_digest(&p).unwrap();
    let mut c = Cache::open(root, digest, key, true, false).unwrap();
    let b = images(&p);
    c.put(&b, "L0").unwrap();
    c.put(&b, "top").unwrap();
    prepared_only::write(&c, &p, key).unwrap();
    c
}

fn publish(tmp: &TempDir, root: &str, key: &Key) -> Cache {
    publish_config(tmp, root, key, CONFIG)
}

fn manifest_path(c: &Cache) -> PathBuf {
    Path::new(&c.root).join("manifest.json")
}

fn manifest_value(c: &Cache) -> Value {
    let bytes = fs::read(manifest_path(c)).unwrap();
    tf_json::parse(&bytes).unwrap()
}

fn save_manifest(c: &Cache, v: &Value) {
    let bytes = tf_json::stringify(
        v,
        Options {
            ascii: true,
            compact: true,
        },
    );
    fs::write(manifest_path(c), &bytes).unwrap();
}

fn rewrite_manifest(c: &Cache, sources: bool) {
    let mut v = manifest_value(c);
    let top = v.as_object_mut().unwrap();
    let key: &[u8] = if sources {
        b"sources"
    } else {
        b"pack_digest"
    };
    let arr = top.get_mut(key).unwrap().as_array_mut().unwrap();
    match &mut arr[0] {
        Value::Int(t) => {
            let n = std::str::from_utf8(t).unwrap().parse::<u64>().unwrap();
            *t = (n ^ 1).to_string().into_bytes();
        }
        _ => panic!("expected integer"),
    }
    save_manifest(c, &v);
}

fn int(v: u64) -> Value {
    Value::Int(v.to_string().into_bytes())
}

fn get_u64(v: &Value) -> u64 {
    match v {
        Value::Int(t) => std::str::from_utf8(t).unwrap().parse().unwrap(),
        _ => panic!("expected integer"),
    }
}

fn tensor_index(top: &tf_json::Object, name: &str) -> usize {
    top.get(b"tensors")
        .unwrap()
        .as_array()
        .unwrap()
        .iter()
        .position(|t| t.get(b"name").unwrap().as_str() == Some(name.as_bytes()))
        .unwrap()
}

fn tensor_obj_mut<'a>(top: &'a mut tf_json::Object, idx: usize) -> &'a mut tf_json::Object {
    top.get_mut(b"tensors").unwrap().as_array_mut().unwrap()[idx]
        .as_object_mut()
        .unwrap()
}

fn info_obj_mut<'a>(top: &'a mut tf_json::Object, idx: usize) -> &'a mut tf_json::Object {
    tensor_obj_mut(top, idx)
        .get_mut(b"info")
        .unwrap()
        .as_object_mut()
        .unwrap()
}

fn file_obj_mut<'a>(top: &'a mut tf_json::Object, idx: usize) -> &'a mut tf_json::Object {
    top.get_mut(b"files").unwrap().as_array_mut().unwrap()[idx]
        .as_object_mut()
        .unwrap()
}

fn set_shape(info: &mut tf_json::Object, i: usize, v: u64) {
    info.get_mut(b"shape").unwrap().as_array_mut().unwrap()[i] = int(v);
}

fn clear_env() {
    for k in [
        "TF_DSV41_PREPARED_ONLY",
        "TF_DSV41_PREPARED",
        "TF_DSV41_PREPARED_KEY",
        "TF_DSV41_PREPARED_WRITE",
        "TF_DSV41_PREPARED_VERIFY",
    ] {
        std::env::remove_var(k);
    }
}

#[test]
fn write_then_delete_checkpoint_boots_with_exact_images_config_markers_and_session_identity() {
    let tmp = TempDir::new("boot");
    let root = tmp.path();
    let c = publish(&tmp, &root, &fixture_key());
    let identity = c.pack_digest;
    fs::remove_dir_all(tmp.dir().join("checkpoint")).unwrap();
    let mut boot = prepared_only::open(&root, 0, 1, None).unwrap();
    boot.check(&fixture_key()).unwrap();
    assert_eq!(boot.manifest.config_json, CONFIG.as_bytes());
    assert_eq!(boot.cfg.vocab, 129280);
    assert_eq!(boot.pack.handles_len(), 1);
    assert_eq!(boot.pack.dir, "/proc/self/fd");
    assert!(boot.cache.only && boot.cache.verify && !boot.cache.write);
    assert_eq!(
        prepared::pack_identity(&boot.pack, Some(&boot.cache)).unwrap(),
        identity
    );
    assert_eq!(boot.pack.codebook("head").unwrap(), Codebook::Mul1);
    let expected = images(&boot.pack);
    let mut loaded = Builder::new(&boot.pack, false);
    assert!(boot.cache.get(&mut loaded, "L0", &expected.out).unwrap());
    assert_eq!(expected.out.len(), loaded.out.len());
    assert_eq!(expected.out[0].bytes, loaded.out[0].bytes);
    let info = boot.pack.need("q.weight").unwrap();
    let mut buf = [0u8; 8];
    assert!(boot
        .pack
        .read(
            info,
            tf_engine_host::pack::Span {
                offset: 0,
                len: 8,
                stride: 0,
                count: 1,
            },
            &mut buf,
        )
        .is_err());
    assert!(tf_config::Config::read(tmp.dir().join("missing-checkpoint")).is_err());
}

#[test]
fn zero_or_multiple_keys_refuse_explicit_key_selects_and_another_rank_is_ignored() {
    let tmp = TempDir::new("select");
    let root = tmp.path();
    assert_eq!(
        prepared_only::open(&root, 0, 1, None).unwrap_err(),
        PreparedOnlyError::NoPreparedKey
    );
    let first = publish(&tmp, &root, &fixture_key());
    let other_key = Key {
        rank: 1,
        world: 2,
        ..fixture_key()
    };
    let _other = Cache::open(&root, first.pack_digest, &other_key, true, false).unwrap();
    let alone = prepared_only::select(&root, 0, None).unwrap();
    assert_eq!(alone, first.root);
    let second_key = Key {
        blocks: vec![1],
        ..fixture_key()
    };
    let second = Cache::open(&root, first.pack_digest, &second_key, true, false).unwrap();
    let cp = tmp.dir().join("checkpoint").to_string_lossy().into_owned();
    let p = Pack::open(&cp).unwrap();
    prepared_only::write(&second, &p, &second_key).unwrap();
    assert_eq!(
        prepared_only::open(&root, 0, 1, None).unwrap_err(),
        PreparedOnlyError::AmbiguousPreparedKeys
    );
    for c in [&first, &second] {
        let boot = prepared_only::open(&root, 0, 1, Some(&folder_hex(c))).unwrap();
        assert_eq!(boot.cache.root, c.root);
    }
    assert_eq!(
        prepared_only::open(&root, 1, 2, None).unwrap_err(),
        PreparedOnlyError::FileNotFound
    );
    assert_eq!(
        prepared_only::open(&root, 0, 2, Some(&folder_hex(&first))).unwrap_err(),
        PreparedOnlyError::PreparedSettingsMismatch
    );
    let upper = folder_hex(&first).to_uppercase();
    let boot = prepared_only::open(&root, 0, 1, Some(&upper)).unwrap();
    assert_eq!(boot.cache.root, first.root);
    let invalid = "g".repeat(64);
    let long = "a".repeat(65);
    let short = "a".repeat(63);
    for bad in [
        "",
        "..",
        "../key",
        "abcd",
        invalid.as_str(),
        short.as_str(),
        long.as_str(),
    ] {
        assert_eq!(
            prepared_only::open(&root, 0, 1, Some(bad)).unwrap_err(),
            PreparedOnlyError::InvalidPreparedKey
        );
    }
}

#[test]
fn sha256_is_mandatory_and_missing_truncated_or_damaged_entries_never_rebuild() {
    let tmp = TempDir::new("sha");
    let root = tmp.path();
    let mut c = publish(&tmp, &root, &fixture_key());
    let mut boot = prepared_only::open(&root, 0, 1, None).unwrap();
    let expected = images(&boot.pack);
    let path = Path::new(&c.root).join("L0.bin");
    for fault in 0..3 {
        c.put(&expected, "L0").unwrap();
        if fault == 2 {
            fs::remove_file(&path).unwrap();
        } else {
            let f = OpenOptions::new().read(true).write(true).open(&path).unwrap();
            if fault == 0 {
                f.write_all_at(b"X", 4096).unwrap();
            } else {
                f.set_len(10).unwrap();
            }
        }
        let mut loaded = Builder::new(&boot.pack, false);
        boot.cache.verify = false;
        assert_eq!(
            boot.cache.get(&mut loaded, "L0", &expected.out).unwrap_err(),
            PreparedError::PreparedEntryVerificationFailed
        );
        assert_eq!(loaded.out.len(), 0);
        assert_eq!(boot.cache.stats.misses, 0);
        let mut normal = Builder::new(&boot.pack, false);
        c.verify = true;
        assert!(!c.get(&mut normal, "L0", &expected.out).unwrap());
    }
}

#[test]
fn changed_builder_digest_or_manifest_identity_fails_closed() {
    let tmp = TempDir::new("identity");
    let root = tmp.path();
    let c = publish(&tmp, &root, &fixture_key());
    rewrite_manifest(&c, true);
    assert_eq!(
        prepared_only::open(&root, 0, 1, None).unwrap_err(),
        PreparedOnlyError::PreparedSourcesMismatch
    );
    rewrite_manifest(&c, true);
    rewrite_manifest(&c, false);
    assert_eq!(
        prepared_only::open(&root, 0, 1, None).unwrap_err(),
        PreparedOnlyError::PreparedKeyMismatch
    );
}

#[test]
fn missing_manifest_and_every_incompatible_key_setting_refuse() {
    let tmp = TempDir::new("settings");
    let root = tmp.path();
    let c = publish(&tmp, &root, &fixture_key());
    let boot = prepared_only::open(&root, 0, 1, None).unwrap();
    let mut cases = Vec::new();
    cases.push(Key {
        rank: 1,
        ..fixture_key()
    });
    cases.push(Key {
        world: 2,
        ..fixture_key()
    });
    cases.push(Key {
        o_groups: 4,
        ..fixture_key()
    });
    cases.push(Key {
        dspark: true,
        ..fixture_key()
    });
    cases.push(Key {
        format: Format::ReleaseFp8,
        ..fixture_key()
    });
    cases.push(Key {
        blocks: vec![0, 1],
        ..fixture_key()
    });
    cases.push(Key {
        image_bias: true,
        ..fixture_key()
    });
    for changed in cases {
        assert_eq!(
            boot.check(&changed).unwrap_err(),
            PreparedOnlyError::PreparedSettingsMismatch
        );
    }
    fs::remove_file(manifest_path(&c)).unwrap();
    assert_eq!(
        prepared_only::open(&root, 0, 1, None).unwrap_err(),
        PreparedOnlyError::FileNotFound
    );
}

#[test]
fn nested_outer_and_decoded_config_json_and_manifest_size_refuse() {
    let tmp = TempDir::new("json");
    let root = tmp.path();
    let c = publish(&tmp, &root, &fixture_key());
    let nested = format!("{}{}", "[".repeat(65), "]".repeat(65));
    let mut v = manifest_value(&c);
    let top = v.as_object_mut().unwrap();
    top.insert(b"config_json".to_vec(), Value::String(nested.clone().into_bytes()));
    save_manifest(&c, &v);
    assert_eq!(
        prepared_only::open(&root, 0, 1, None).unwrap_err(),
        PreparedOnlyError::PreparedJsonTooDeep
    );
    fs::write(manifest_path(&c), nested.as_bytes()).unwrap();
    assert_eq!(
        prepared_only::open(&root, 0, 1, None).unwrap_err(),
        PreparedOnlyError::PreparedJsonTooDeep
    );
    let f = OpenOptions::new()
        .write(true)
        .open(manifest_path(&c))
        .unwrap();
    f.set_len(prepared_json::MANIFEST_LIMIT as u64 + 1).unwrap();
    assert_eq!(
        prepared_only::open(&root, 0, 1, None).unwrap_err(),
        PreparedOnlyError::StreamTooLong
    );
}

#[test]
fn bad_manifest_tensors_and_files_refuse_cleanly() {
    let tmp = TempDir::new("geometry");
    let root = tmp.path();
    let c = publish(&tmp, &root, &fixture_key());
    let original = fs::read(manifest_path(&c)).unwrap();
    for fault in 0..18 {
        let mut v = tf_json::parse(&original).unwrap();
        let top = v.as_object_mut().unwrap();
        let idx = tensor_index(top, "q.weight");
        match fault {
            0 => {
                let info = info_obj_mut(top, idx);
                let n = get_u64(info.get(b"nbytes").unwrap());
                info.insert(b"nbytes".to_vec(), int(n + 1));
            }
            1 => {
                let info = info_obj_mut(top, idx);
                info.insert(b"start".to_vec(), int(u64::MAX));
            }
            2 => {
                let fsize = {
                    let files = top.get(b"files").unwrap().as_array().unwrap();
                    get_u64(files[0].get(b"size").unwrap())
                };
                let info = info_obj_mut(top, idx);
                info.insert(b"start".to_vec(), int(fsize));
            }
            3 => {
                let flen = top.get(b"files").unwrap().as_array().unwrap().len() as u64;
                let info = info_obj_mut(top, idx);
                info.insert(b"file".to_vec(), int(flen));
            }
            4 => {
                let info = info_obj_mut(top, idx);
                info.insert(b"rank".to_vec(), int(6));
            }
            5 => {
                let info = info_obj_mut(top, idx);
                set_shape(info, 0, u64::MAX);
            }
            6 => {
                let info = info_obj_mut(top, idx);
                info.insert(b"dtype".to_vec(), Value::String(b"f32".to_vec()));
            }
            7 => {
                let (start, nbytes) = {
                    let info = info_obj_mut(top, idx);
                    (
                        get_u64(info.get(b"start").unwrap()),
                        get_u64(info.get(b"nbytes").unwrap()),
                    )
                };
                let f = file_obj_mut(top, 0);
                f.insert(b"size".to_vec(), int(start + nbytes - 1));
            }
            8 => {
                let info = info_obj_mut(top, idx);
                info.insert(b"start".to_vec(), int(0));
            }
            9 => {
                let info = info_obj_mut(top, idx);
                set_shape(info, 0, 0);
            }
            10 => {
                let t = tensor_obj_mut(top, idx);
                t.insert(b"name".to_vec(), Value::String(b"norm.weight".to_vec()));
            }
            11 => {
                let info = info_obj_mut(top, idx);
                set_shape(info, 1, 2);
            }
            12 => {
                let f = file_obj_mut(top, 0);
                f.insert(b"name".to_vec(), Value::String(b"../weights".to_vec()));
            }
            13 => {
                let t = tensor_obj_mut(top, idx);
                t.insert(b"name".to_vec(), Value::String(b"norm.weight".to_vec()));
                let info = t.get_mut(b"info").unwrap().as_object_mut().unwrap();
                set_shape(info, 0, 2);
                set_shape(info, 1, 4);
                info.insert(b"rank".to_vec(), int(2));
                info.insert(b"dtype".to_vec(), Value::String(b"u8".to_vec()));
            }
            14 => {
                let t = tensor_obj_mut(top, idx);
                t.insert(b"name".to_vec(), Value::String(b"head.weight".to_vec()));
                let info = t.get_mut(b"info").unwrap().as_object_mut().unwrap();
                set_shape(info, 0, 2);
                set_shape(info, 1, 2);
                info.insert(b"rank".to_vec(), int(2));
            }
            15 => {
                let t = tensor_obj_mut(top, idx);
                t.insert(
                    b"name".to_vec(),
                    Value::String(b"layers.0.ffn.experts.0.w1.weight".to_vec()),
                );
                let info = t.get_mut(b"info").unwrap().as_object_mut().unwrap();
                set_shape(info, 0, 2);
                set_shape(info, 1, 2);
                info.insert(b"rank".to_vec(), int(2));
            }
            16 => {
                let other = if idx == 0 { 1 } else { 0 };
                let other_start = {
                    let arr = top.get(b"tensors").unwrap().as_array().unwrap();
                    let o = arr[other].as_object().unwrap();
                    let info = o.get(b"info").unwrap().as_object().unwrap();
                    get_u64(info.get(b"start").unwrap())
                };
                let size = {
                    let files = top.get(b"files").unwrap().as_array().unwrap();
                    get_u64(files[0].get(b"size").unwrap())
                };
                let info = info_obj_mut(top, idx);
                info.insert(b"start".to_vec(), int(other_start));
                let f = file_obj_mut(top, 0);
                f.insert(b"size".to_vec(), int(size + 8));
            }
            17 => {
                let info = info_obj_mut(top, idx);
                info.insert(b"rank".to_vec(), int(3));
                set_shape(info, 0, u32::MAX as u64);
                set_shape(info, 1, u32::MAX as u64);
                set_shape(info, 2, u32::MAX as u64);
            }
            _ => unreachable!(),
        }
        save_manifest(&c, &v);
        assert_eq!(
            prepared_only::open(&root, 0, 1, None).unwrap_err(),
            PreparedOnlyError::BadPreparedManifest,
            "fault {fault}"
        );
    }
    fs::write(manifest_path(&c), &original).unwrap();
    let boot = prepared_only::open(&root, 0, 1, None).unwrap();
    assert!(boot.pack.has("q.weight"));
}

#[test]
fn marker_snapshots_resist_writes_and_truncation_and_marker_validation_holds() {
    let tmp = TempDir::new("marker");
    let root = tmp.path();
    let c = publish(&tmp, &root, &fixture_key());
    let boot = prepared_only::open(&root, 0, 1, None).unwrap();
    let fd = boot.pack.handle(0).unwrap().as_raw_fd();
    let n = unsafe { libc::write(fd, b"bad".as_ptr() as *const libc::c_void, 3) };
    assert_eq!(n, -1);
    assert_eq!(
        std::io::Error::last_os_error().raw_os_error(),
        Some(libc::EPERM)
    );
    let t = unsafe { libc::ftruncate(fd, 0) };
    assert_eq!(t, -1);
    assert_eq!(
        std::io::Error::last_os_error().raw_os_error(),
        Some(libc::EPERM)
    );
    assert_eq!(boot.pack.codebook("head").unwrap(), Codebook::Mul1);
    let original = fs::read(manifest_path(&c)).unwrap();
    {
        let mut v = manifest_value(&c);
        let top = v.as_object_mut().unwrap();
        let tensors = top.get_mut(b"tensors").unwrap().as_array_mut().unwrap();
        for t in tensors.iter_mut() {
            let o = t.as_object_mut().unwrap();
            if o.get(b"name").unwrap().as_str() == Some(b"head.mul1") {
                o.insert(b"marker".to_vec(), Value::Null);
            }
        }
        save_manifest(&c, &v);
    }
    assert_eq!(
        prepared_only::open(&root, 0, 1, None).unwrap_err(),
        PreparedOnlyError::BadPreparedManifest
    );
    fs::write(manifest_path(&c), &original).unwrap();
    {
        let mut v = manifest_value(&c);
        let top = v.as_object_mut().unwrap();
        let idx = tensor_index(top, "head.mul1");
        let t = tensor_obj_mut(top, idx);
        t.insert(b"marker".to_vec(), int(0));
        save_manifest(&c, &v);
    }
    assert_eq!(
        prepared_only::open(&root, 0, 1, None).unwrap_err(),
        PreparedOnlyError::BadPreparedManifest
    );
}

#[test]
fn environment_defaults_off_and_explicit_zero_ignores_selector_and_directory() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    clear_env();
    assert!(!prepared_only::enabled().unwrap());
    std::env::set_var("TF_DSV41_PREPARED", "missing-prepared");
    std::env::set_var("TF_DSV41_PREPARED_KEY", "invalid");
    assert!(prepared_only::from_env(0, 1, false).unwrap().is_none());
    std::env::set_var("TF_DSV41_PREPARED_ONLY", "0");
    assert!(prepared_only::from_env(0, 1, true).unwrap().is_none());
    std::env::set_var("TF_DSV41_PREPARED_ONLY", "2");
    assert_eq!(
        prepared_only::enabled().unwrap_err(),
        PreparedOnlyError::InvalidEnvironment
    );
    clear_env();
}

#[test]
fn environment_write_and_boot_work_after_source_deletion_with_verify_zero() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    clear_env();
    let tmp = TempDir::new("env");
    let root = tmp.path();
    std::env::set_var("TF_DSV41_PREPARED", &root);
    std::env::set_var("TF_DSV41_PREPARED_WRITE", "1");
    std::env::set_var("TF_DSV41_PREPARED_VERIFY", "0");
    let cp = write_checkpoint(&tmp, CONFIG);
    let p = Pack::open(&cp).unwrap();
    let mut cache = Cache::from_env(&p, &fixture_key()).unwrap().unwrap();
    let expected = images(&p);
    cache.put(&expected, "L0").unwrap();
    cache.put(&expected, "top").unwrap();
    let hex = folder_hex(&cache);
    fs::remove_dir_all(tmp.dir().join("checkpoint")).unwrap();
    std::env::set_var("TF_DSV41_PREPARED_ONLY", "1");
    std::env::set_var("TF_DSV41_PREPARED_KEY", &hex);
    let mut boot = prepared_only::from_env(0, 1, false).unwrap().unwrap();
    assert_eq!(
        prepared::pack_identity(&boot.pack, Some(&boot.cache)).unwrap(),
        cache.pack_digest
    );
    let mut loaded = Builder::new(&boot.pack, false);
    assert!(boot.cache.get(&mut loaded, "top", &expected.out).unwrap());
    assert_eq!(
        prepared_only::from_env(0, 1, true).unwrap_err(),
        PreparedOnlyError::PreparedStageUnsupported
    );
    std::env::remove_var("TF_DSV41_PREPARED");
    assert_eq!(
        prepared_only::from_env(0, 1, false).unwrap_err(),
        PreparedOnlyError::PreparedDirectoryRequired
    );
    let mut changed = fixture_key();
    changed.blocks = vec![1];
    assert_eq!(
        boot.check(&changed).unwrap_err(),
        PreparedOnlyError::PreparedSettingsMismatch
    );
    clear_env();
}

#[test]
fn ordinary_cache_caller_tolerates_publication_failures() {
    let _guard = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    clear_env();
    let tmp = TempDir::new("publish");
    let root = tmp.path();
    std::env::set_var("TF_DSV41_PREPARED", &root);
    std::env::set_var("TF_DSV41_PREPARED_WRITE", "1");
    std::env::set_var("TF_DSV41_PREPARED_VERIFY", "0");
    let cp = write_checkpoint(&tmp, CONFIG);
    let p = Pack::open(&cp).unwrap();
    let cache = Cache::from_env(&p, &fixture_key()).unwrap().unwrap();
    let manifest = Path::new(&cache.root).join("manifest.json");
    fs::remove_file(&manifest).unwrap();
    fs::create_dir(&manifest).unwrap();
    let mut still = Cache::from_env(&p, &fixture_key()).unwrap().unwrap();
    assert_eq!(still.root, cache.root);
    let tmp_path = Path::new(&cache.root).join("manifest.json.tmp");
    assert!(!tmp_path.exists());
    let images = images(&p);
    still.put(&images, "top").unwrap();
    let mut loaded = Builder::new(&p, false);
    assert!(still.get(&mut loaded, "top", &images.out).unwrap());
    clear_env();
}
