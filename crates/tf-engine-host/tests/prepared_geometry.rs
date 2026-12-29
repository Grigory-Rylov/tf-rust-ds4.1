//! Prepared manifest geometry checks, ported from `prepared_safety_test.zig`.

use tf_config::Config;
use tf_engine_host::names;
use tf_engine_host::pack::Info;
use tf_engine_host::prepared_geometry::{self as geometry, File, GeometryError};
use tf_safetensors::DType;

fn tensor_info(dtype: DType, dims: &[usize]) -> Info {
    let mut shape = [1usize; tf_safetensors::MAX_RANK];
    shape[..dims.len()].copy_from_slice(dims);
    let mut nbytes = dtype.size() as u64;
    for &d in dims {
        nbytes *= d as u64;
    }
    Info {
        file: 0,
        dtype,
        rank: dims.len() as u8,
        shape,
        start: 8,
        nbytes,
    }
}

fn files_for(info: Info) -> Vec<File> {
    vec![File {
        name: "weights.safetensors".into(),
        size: info.start + info.nbytes,
        data_start: 8,
    }]
}

#[test]
fn supported_float_projections_retain_their_native_half_storage_and_shape_rules() {
    let cfg = Config::default();
    let mut supported = 0usize;
    for spec in names::block_groups(&cfg, 2, 0, 1, true).unwrap() {
        let plain = names::plain_of(spec);
        let group = names::group_name(spec, "layers.2");
        let name = format!("{group}.weight");
        for dtype in [DType::Bf16, DType::F16, DType::F32, DType::I16] {
            let info = tensor_info(dtype, &[spec.n as usize, spec.k as usize]);
            let files = files_for(info);
            if let Some(p) = plain {
                if p.store.accepts(dtype) {
                    geometry::tensor(&cfg, &name, info, &files).unwrap();
                } else if dtype != DType::Bf16 {
                    assert_eq!(
                        geometry::tensor(&cfg, &name, info, &files),
                        Err(GeometryError::BadPreparedManifest)
                    );
                }
            } else if dtype != DType::Bf16 {
                assert_eq!(
                    geometry::tensor(&cfg, &name, info, &files),
                    Err(GeometryError::BadPreparedManifest)
                );
            }
            if plain.is_some() && dtype == DType::F16 {
                let mut wrong = info;
                wrong.shape.swap(0, 1);
                assert_eq!(
                    geometry::tensor(&cfg, &name, wrong, &files),
                    Err(GeometryError::BadPreparedManifest)
                );
            }
        }
        supported += usize::from(plain.is_some());
    }
    assert_eq!(supported, 5);
    let mtp = tensor_info(DType::F16, &[cfg.q_lora as usize, cfg.hidden as usize]);
    let files = files_for(mtp);
    assert_eq!(
        geometry::tensor(&cfg, "mtp.0.attn.wq_a.weight", mtp, &files),
        Err(GeometryError::BadPreparedManifest)
    );
}

#[test]
fn confidence_admission_bounds_every_named_rank_and_checks_dtype_and_width() {
    let cfg = Config::default();
    let count = (cfg.hidden + cfg.dspark_markov_rank) as usize;
    let name = "mtp.0.confidence_head.proj.weight";
    for dtype in [DType::F32, DType::Bf16, DType::F16] {
        for rank in 1..=5usize {
            let mut info = tensor_info(dtype, &[count]);
            info.rank = rank as u8;
            let files = files_for(info);
            if rank <= 4 {
                geometry::tensor(&cfg, name, info, &files).unwrap();
            } else {
                assert_eq!(
                    geometry::tensor(&cfg, name, info, &files),
                    Err(GeometryError::BadPreparedManifest)
                );
            }
        }
    }
    for value in [
        tensor_info(DType::I32, &[count]),
        tensor_info(DType::Bf16, &[count - 1]),
    ] {
        let files = files_for(value);
        assert_eq!(
            geometry::tensor(&cfg, name, value, &files),
            Err(GeometryError::BadPreparedManifest)
        );
    }
}

#[test]
fn mtp_main_proj_checks_exl3_trellis_and_release_bf16_geometry() {
    let mut cfg = Config::default();
    let k = 3 * cfg.hidden as usize;
    let n = cfg.hidden as usize;
    let prefix = "mtp.0.main_proj";
    for (suffix, info) in [
        ("trellis", tensor_info(DType::I16, &[k / 16, n / 16, 64])),
        ("suh", tensor_info(DType::F16, &[k])),
        ("svh", tensor_info(DType::F16, &[n])),
    ] {
        let files = files_for(info);
        geometry::tensor(&cfg, &format!("{prefix}.{suffix}"), info, &files).unwrap();
    }
    let wrong = tensor_info(DType::I16, &[16, 16, 64]);
    let files = files_for(wrong);
    assert_eq!(
        geometry::tensor(&cfg, &format!("{prefix}.trellis"), wrong, &files),
        Err(GeometryError::BadPreparedManifest)
    );

    cfg.format = tf_config::Format::ReleaseFp8;
    let good = tensor_info(DType::Bf16, &[n, k]);
    let files = files_for(good);
    geometry::tensor(&cfg, &format!("{prefix}.weight"), good, &files).unwrap();
    let wrong = tensor_info(DType::Bf16, &[n, k - 1]);
    let files = files_for(wrong);
    assert_eq!(
        geometry::tensor(&cfg, &format!("{prefix}.weight"), wrong, &files),
        Err(GeometryError::BadPreparedManifest)
    );
}

#[test]
fn files_ranges_and_model_tensors_are_validated() {
    let cfg = Config::default();
    let good = File {
        name: "weights.safetensors".into(),
        size: 16,
        data_start: 8,
    };
    geometry::file(&good).unwrap();
    for bad in [
        File {
            name: String::new(),
            ..good.clone()
        },
        File {
            name: "a/b".into(),
            ..good.clone()
        },
        File {
            name: "a\\b".into(),
            ..good.clone()
        },
        File {
            name: "..".into(),
            ..good.clone()
        },
        File {
            data_start: 7,
            ..good.clone()
        },
        File {
            data_start: 17,
            ..good.clone()
        },
    ] {
        assert_eq!(geometry::file(&bad), Err(GeometryError::BadPreparedManifest));
    }

    let embed = tensor_info(DType::Bf16, &[cfg.vocab as usize, cfg.hidden as usize]);
    let files = files_for(embed);
    geometry::tensor(&cfg, "embed.weight", embed, &files).unwrap();
    let wrong = tensor_info(DType::Bf16, &[cfg.vocab as usize, cfg.hidden as usize + 1]);
    let files = files_for(wrong);
    assert_eq!(
        geometry::tensor(&cfg, "embed.weight", wrong, &files),
        Err(GeometryError::BadPreparedManifest)
    );
    let mut overlapping = embed;
    overlapping.start = embed.start + 1;
    assert_eq!(
        geometry::ranges(&[embed, overlapping]),
        Err(GeometryError::BadPreparedManifest)
    );
    let mut next = embed;
    next.start = embed.start + embed.nbytes;
    geometry::ranges(&[embed, next]).unwrap();
}
