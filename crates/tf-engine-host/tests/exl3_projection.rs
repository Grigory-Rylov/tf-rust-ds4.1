//! EXL3 group layout and checkpoint projection storage tests ported from `core/exl3_layout.zig` and `format_test.zig`.

use tf_engine_host::exl3_layout::{
    from_marker, Codebook, Exl3LayoutError, Group, Layout, LayoutKind, Part, Span, Split,
};
use tf_engine_host::pack::Pack;
use tf_engine_host::projection::{
    cuda_group, read, release_of, trellis_group, Projection, ProjectionError, Release, ScaleFormat,
};
use tf_safetensors::DType;

fn pack_of(specs: &[(&str, &str, &[usize])]) -> Pack {
    let mut json = String::from("{");
    let mut at = 0usize;
    for (i, (name, dtype, shape)) in specs.iter().enumerate() {
        let dt = DType::parse(dtype.as_bytes()).unwrap();
        let mut n = dt.size();
        for &d in *shape {
            n *= d;
        }
        let dims: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
        if i > 0 {
            json.push(',');
        }
        json.push_str(&format!(
            "\"{}\":{{\"dtype\":\"{}\",\"shape\":[{}],\"data_offsets\":[{},{}]}}",
            name,
            dtype,
            dims.join(","),
            at,
            at + n
        ));
        at += n;
    }
    json.push('}');
    let mut p = Pack::new();
    p.add_header("model.safetensors", json.as_bytes(), at as u64)
        .unwrap();
    p
}

#[test]
fn group_geometry_and_k2() {
    let g = Group::from_shape(&[320, 144, 32]).unwrap();
    assert_eq!(g.k(), 5120);
    assert_eq!(g.n(), 2304);
    assert_eq!(g.k2(), 4);
    assert_eq!(g.bits(), 2.0);
    assert_eq!(
        Group::from_shape(&[320, 144, 30]),
        Err(Exl3LayoutError::BadTrellis)
    );
    assert_eq!(
        Group::from_shape(&[320, 144]),
        Err(Exl3LayoutError::BadTrellis)
    );
    assert_eq!(from_marker(0xCBAC1FED), Ok(Codebook::Mcg));
    assert_eq!(from_marker(0x83DCD12D), Ok(Codebook::Mul1));
    assert_eq!(from_marker(7), Err(Exl3LayoutError::UnknownCodebookMarker));
}

#[test]
fn tp_parts_rows_contiguous_columns_a_run_a_k_tile_row() {
    let w2 = Group::from_shape(&[144, 320, 48]).unwrap();
    let r1 = w2.part(Split::Row, 1, 2).unwrap();
    assert_eq!(r1.group.k_tiles, 72);
    assert_eq!(r1.trellis.len, 72 * 320 * 96);
    assert_eq!(r1.trellis.len, r1.trellis.offset);
    assert_eq!(
        r1.suh,
        Span {
            offset: 2 * 1152,
            len: 2 * 1152,
            stride: 0,
            count: 1
        }
    );
    assert_eq!(r1.svh.len, 2 * 5120);
    let w1 = Group::from_shape(&[320, 144, 32]).unwrap();
    let c1 = w1.part(Split::Col, 1, 2).unwrap();
    assert_eq!(c1.group.n_tiles, 72);
    assert_eq!(c1.trellis.count, 320);
    assert_eq!(c1.trellis.stride, 144 * 64);
    assert_eq!(c1.trellis.offset, 72 * 64);
    assert_eq!(c1.group.trellis_bytes(), c1.trellis.bytes());
    let wk = Group::from_shape(&[32, 8, 128]).unwrap();
    assert_eq!(
        wk.part(Split::Col, 0, 2),
        Err(Exl3LayoutError::SplitNotOnBlocks)
    );
    assert_eq!(
        wk.trellis_bytes(),
        wk.part(Split::Whole, 1, 2).unwrap().trellis.bytes()
    );
}

#[test]
fn expert_layouts_one_width_stacks_mixed_widths_go_ragged_with_aligned_offsets() {
    let two = Group::from_shape(&[144, 320, 32])
        .unwrap()
        .part(Split::Row, 0, 2)
        .unwrap();
    let three = Group::from_shape(&[144, 320, 48])
        .unwrap()
        .part(Split::Row, 0, 2)
        .unwrap();
    let stack = Layout::of(&[two, two, two]).unwrap();
    assert_eq!(stack.kind, LayoutKind::Stack);
    assert_eq!(stack.widths(), 1);
    let mut parts = vec![two; 384];
    parts[200] = three;
    let rag = Layout::of(&parts).unwrap();
    assert_eq!(rag.kind, LayoutKind::Ragged);
    assert_eq!(rag.trellis_bytes(), 566_968_320);
    assert_eq!(rag.histogram()[4], 383);
    assert_eq!(rag.histogram()[6], 1);
    assert_eq!(rag.byte_offset(201) % 16, 0);
    assert_eq!(
        rag.byte_offset(200) + three.trellis.bytes(),
        rag.byte_offset(201)
    );
    let odd = Group::from_shape(&[144, 160, 32])
        .unwrap()
        .part(Split::Row, 0, 2)
        .unwrap();
    assert_eq!(
        Layout::of(&[two, odd]),
        Err(Exl3LayoutError::ExpertShapesDiffer)
    );
}

#[test]
fn the_releases_own_tensor_shapes_are_admitted_as_they_stand() {
    let p = pack_of(&[
        ("wq_a.weight", "F8_E4M3", &[1280, 5120]),
        ("wq_a.scale", "F8_E8M0", &[40, 160]),
        ("wo_b.weight", "F8_E4M3", &[5120, 8192]),
        ("wo_b.scale", "F8_E8M0", &[160, 256]),
        ("shared.w2.weight", "F8_E4M3", &[5120, 2304]),
        ("shared.w2.scale", "F8_E8M0", &[160, 72]),
        ("w1.weight", "I8", &[2304, 2560]),
        ("w1.scale", "F8_E8M0", &[2304, 160]),
        ("w2.weight", "I8", &[5120, 1152]),
        ("w2.scale", "F8_E8M0", &[5120, 72]),
    ]);
    let wq_a = read(&p, "wq_a").unwrap();
    match wq_a {
        Projection::Fp8Block { k, n, .. } => {
            assert_eq!(k, 5120);
            assert_eq!(n, 1280);
        }
        _ => panic!("expected fp8_block"),
    }
    let wo_b = read(&p, "wo_b").unwrap();
    match wo_b {
        Projection::Fp8Block { k, .. } => assert_eq!(k, 8192),
        _ => panic!("expected fp8_block"),
    }
    let shared = read(&p, "shared.w2").unwrap();
    match shared {
        Projection::Fp8Block { k, .. } => assert_eq!(k, 2304),
        _ => panic!("expected fp8_block"),
    }
    let w1 = read(&p, "w1").unwrap();
    match w1 {
        Projection::Mxfp4 { k, n, .. } => {
            assert_eq!(k, 5120);
            assert_eq!(n, 2304);
        }
        _ => panic!("expected mxfp4"),
    }
    let w2 = read(&p, "w2").unwrap();
    match w2 {
        Projection::Mxfp4 { k, n, .. } => {
            assert_eq!(k, 2304);
            assert_eq!(n, 5120);
        }
        _ => panic!("expected mxfp4"),
    }
    assert_eq!(
        wq_a.cuda_group(),
        Err(ProjectionError::UnsupportedProjection)
    );
    assert_eq!(
        w1.cuda_group(),
        Err(ProjectionError::UnsupportedProjection)
    );
}

#[test]
fn the_releases_dense_fp8_blocks_and_its_mxfp4_experts_are_admitted_with_their_scales() {
    let p = pack_of(&[
        ("dense.weight", "F8_E4M3", &[64, 96]),
        ("dense.scale", "F8_E8M0", &[2, 3]),
        ("expert.weight", "I8", &[32, 128]),
        ("expert.scale", "F8_E8M0", &[32, 8]),
    ]);
    let dense = read(&p, "dense").unwrap();
    match dense {
        Projection::Fp8Block {
            k,
            n,
            scale,
            ..
        } => {
            assert_eq!(k, 96);
            assert_eq!(n, 64);
            assert_eq!(scale, p.get("dense.scale").unwrap());
        }
        _ => panic!("expected fp8_block"),
    }
    let expert = read(&p, "expert").unwrap();
    match expert {
        Projection::Mxfp4 {
            k,
            n,
            scale,
            ..
        } => {
            assert_eq!(k, 256);
            assert_eq!(n, 32);
            assert_eq!(scale, p.get("expert.scale").unwrap());
        }
        _ => panic!("expected mxfp4"),
    }
    assert_eq!(
        dense.cuda_group(),
        Err(ProjectionError::UnsupportedProjection)
    );
    assert_eq!(
        expert.cuda_group(),
        Err(ProjectionError::UnsupportedProjection)
    );
}

#[test]
fn the_releases_engram_table_is_scaled_a_row_at_a_time() {
    let p = pack_of(&[
        ("embed.weight", "F8_E4M3", &[64, 256]),
        ("embed.scale", "F8_E8M0", &[64, 8]),
    ]);
    let embed = read(&p, "embed").unwrap();
    match embed {
        Projection::Fp8Rows { k, n, .. } => {
            assert_eq!(k, 256);
            assert_eq!(n, 64);
        }
        _ => panic!("expected fp8_rows"),
    }
    assert_eq!(
        embed.cuda_group(),
        Err(ProjectionError::UnsupportedProjection)
    );
}

#[test]
fn a_release_weight_with_a_bad_scale_shape_or_the_wrong_dtype_is_refused() {
    let p = pack_of(&[
        ("dense.weight", "F8_E4M3", &[64, 64]),
        ("dense.scale", "F8_E8M0", &[4, 2]),
    ]);
    assert_eq!(read(&p, "dense"), Err(ProjectionError::BadScales));
    let q = pack_of(&[("dense.weight", "F8_E4M3", &[64, 64])]);
    assert_eq!(read(&q, "dense"), Err(ProjectionError::MissingTensor));
    let r = pack_of(&[
        ("expert.weight", "I8", &[32, 128]),
        ("expert.scale", "F8_E8M0", &[1, 8]),
    ]);
    assert_eq!(read(&r, "expert"), Err(ProjectionError::BadScales));
    let bad = pack_of(&[("dense.weight", "F32", &[64, 64])]);
    assert_eq!(
        read(&bad, "dense"),
        Err(ProjectionError::UnsupportedProjection)
    );
}

#[test]
fn exl3_trellis_reads_geometry_and_scale_format_and_cuda_group_selects_trellis_over_dense() {
    let p = pack_of(&[
        ("x.trellis", "I16", &[320, 144, 32]),
        ("x.suh", "F16", &[5120]),
        ("x.svh", "F16", &[2304]),
        ("x.mul1", "I32", &[]),
        ("x.weight", "BF16", &[2304, 5120]),
    ]);
    let dense = read(&p, "x").unwrap();
    match dense {
        Projection::Dense { k, n, scales, .. } => {
            assert_eq!(k, 5120);
            assert_eq!(n, 2304);
            assert_eq!(scales.format, ScaleFormat::F16);
        }
        _ => panic!("expected dense"),
    }
    let trellis = trellis_group(&p, "x").unwrap();
    match trellis {
        Projection::Exl3 {
            geometry,
            scales,
            marker,
            ..
        } => {
            assert_eq!(geometry.k(), 5120);
            assert_eq!(geometry.n(), 2304);
            assert_eq!(geometry.k2(), 4);
            assert_eq!(scales.format, ScaleFormat::F16);
            assert_eq!(marker, p.get("x.mul1"));
        }
        _ => panic!("expected exl3"),
    }
    assert_eq!(cuda_group(&p, "x").unwrap(), Group::from_shape(&[320, 144, 32]).unwrap());

    let rel = release_of(&p, "x").unwrap();
    match rel {
        Release::Bf16 { k, n, .. } => {
            assert_eq!(k, 5120);
            assert_eq!(n, 2304);
        }
        _ => panic!("expected bf16 release"),
    }
    let _ = Part {
        group: Group::from_shape(&[16, 16, 16]).unwrap(),
        trellis: Span::default(),
        suh: Span::default(),
        svh: Span::default(),
    };
}

#[test]
fn trellis_scale_errors_and_bad_markers_are_refused_on_the_read_path() {
    let missing = pack_of(&[("x.trellis", "I16", &[32, 16, 16])]);
    assert_eq!(read(&missing, "x"), Err(ProjectionError::MissingTensor));

    let ambiguous = pack_of(&[
        ("x.trellis", "I16", &[32, 16, 16]),
        ("x.suh", "F16", &[512]),
        ("x.svh", "F16", &[256]),
        ("x.su", "I16", &[32]),
    ]);
    assert_eq!(read(&ambiguous, "x"), Err(ProjectionError::AmbiguousScales));

    let packed = pack_of(&[
        ("x.trellis", "I16", &[32, 16, 16]),
        ("x.su", "I16", &[32]),
        ("x.sv", "I16", &[16]),
    ]);
    let proj = read(&packed, "x").unwrap();
    assert_eq!(proj.cuda_group(), Err(ProjectionError::UnsupportedPackedScales));

    let bad_marker = pack_of(&[
        ("x.trellis", "I16", &[32, 16, 24]),
        ("x.suh", "F16", &[512]),
        ("x.svh", "F16", &[256]),
    ]);
    assert_eq!(read(&bad_marker, "x"), Err(ProjectionError::BadMarker));

    let both_markers = pack_of(&[
        ("x.trellis", "I16", &[32, 16, 16]),
        ("x.suh", "F16", &[512]),
        ("x.svh", "F16", &[256]),
        ("x.mul1", "I32", &[]),
        ("x.mcg", "I32", &[]),
    ]);
    assert_eq!(read(&both_markers, "x"), Err(ProjectionError::BadMarker));
}
