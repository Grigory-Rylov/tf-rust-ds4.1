//! AOT needs/keys, KV pool sizing and CUDA catalog geometry tests ported from the DeepSeek-V4.1 family.

use std::collections::HashMap;

use tf_engine_host::aot_key::{
    ci, int, params_of_specs, ptr, program_key, trace_key, trace_line, ParamJson, Spec,
};
use tf_engine_host::aot_needs::{
    options_from_env, pool_from_env, ptr_type, AotError, Fn as AotFn, Needs, Param, PoolError,
};
use tf_engine_host::calls::{contiguous, hold_deferred, is_exchange, launches, Arg, Begin, Call, Dt, Named, Role, Tensor};
use tf_engine_host::catalog::{self, Codebook, Entry};

struct FakeEnv(HashMap<String, String>);

impl FakeEnv {
    fn new() -> Self {
        Self(HashMap::new())
    }

    fn set(&mut self, k: &str, v: &str) {
        self.0.insert(k.to_string(), v.to_string());
    }

    fn unset(&mut self, k: &str) {
        self.0.remove(k);
    }
}

fn get(env: &FakeEnv) -> impl Fn(&str) -> Option<String> + '_ {
    |name| env.0.get(name).cloned()
}

#[test]
fn aot_needs_a_launch_reduces_to_tritons_specialization_constexprs_one_mod16_width_alignment() {
    let params = vec![
        Param { name: "X".into(), constexpr: false, nospec: false, noalign: false },
        Param { name: "Y".into(), constexpr: false, nospec: false, noalign: true },
        Param { name: "N".into(), constexpr: false, nospec: false, noalign: false },
        Param { name: "M".into(), constexpr: false, nospec: true, noalign: false },
        Param { name: "S".into(), constexpr: false, nospec: false, noalign: false },
        Param { name: "F".into(), constexpr: false, nospec: false, noalign: false },
        Param { name: "P".into(), constexpr: false, nospec: false, noalign: false },
        Param { name: "K".into(), constexpr: true, nospec: false, noalign: false },
        Param { name: "E".into(), constexpr: true, nospec: false, noalign: false },
    ];
    let fns = vec![AotFn {
        function: "m._k".into(),
        params,
    }];
    let mut sigs = HashMap::new();
    sigs.insert("_k".to_string(), fns);
    let n = Needs::new(sigs);

    let t = Tensor {
        role: Role::Buf("w.x".into()),
        dt: Dt::Bf16,
        shape: vec![4],
        stride: vec![1],
        offset: 8,
    };
    let y = Tensor {
        role: Role::Buf("w.y".into()),
        dt: Dt::F32,
        shape: vec![4],
        stride: vec![1],
        offset: 0,
    };
    let c = Call::new(
        true,
        "_k",
        vec![
            Named::new("X", Arg::T(t)),
            Named::new("Y", Arg::T(y)),
            Named::new("N", Arg::I(1)),
            Named::new("M", Arg::I(32)),
            Named::new("S", Arg::I(1 << 33)),
            Named::new("F", Arg::F(0.5)),
            Named::new("P", Arg::None),
            Named::new("K", Arg::I(7)),
            Named::new("E", Arg::F(0.125)),
        ],
    );
    let key = n.reduce(&c).unwrap();
    assert_eq!(
        key,
        "{\"fn\":\"_k\",\"function\":\"m._k\",\"consts\":{\"N\":1,\"P\":null,\"K\":7,\"E\":{\"fp64_bits\":\"0x3fc0000000000000\"}},\"runtime\":{\"X\":{\"type\":\"*bf16\",\"div16\":false},\"Y\":{\"type\":\"*fp32\",\"div16\":false},\"M\":{\"type\":\"i32\",\"div16\":false},\"S\":{\"type\":\"i64\",\"div16\":true},\"F\":{\"type\":\"fp32\"}}}"
    );

    let bad = Call::new(true, "_k", vec![Named::new("Z", Arg::I(3))]);
    assert_eq!(n.reduce(&bad), Err(AotError::NoKernel));
}

#[test]
fn aot_needs_program_fingerprint_counts_variant_ids_not_launch_counts() {
    let params = vec![Param { name: "N".into(), constexpr: false, nospec: false, noalign: false }];
    let mut sigs = HashMap::new();
    sigs.insert(
        "_k".to_string(),
        vec![AotFn {
            function: "m._k".into(),
            params,
        }],
    );
    let mut n = Needs::new(sigs);
    let a = Call::new(true, "_k", vec![Named::new("N", Arg::I(1))]);
    let b = Call::new(true, "_k", vec![Named::new("N", Arg::I(1))]);
    let c = Call::new(true, "_k", vec![Named::new("N", Arg::I(3))]);
    let one = n.program(&[a.clone()]).unwrap();
    let dup = n.program(&[a.clone(), b]).unwrap();
    assert_eq!(one, dup);
    let two = n.program(&[a, c]).unwrap();
    assert_ne!(one, two);
    assert_eq!(n.programs, 3);
    assert_eq!(n.keys.len(), 2);
    assert_eq!(n.keys[0].1, 4);
    assert_eq!(n.keys[1].1, 1);
}

#[test]
fn aot_needs_the_pool_is_the_serve_paths_tf_dsv41_needs_pool_aside() {
    let limit: i64 = 1 << 20;
    let cases: [(Option<&str>, Option<&str>, Option<&str>, bool); 6] = [
        (None, None, None, false),
        (None, Some("1"), None, false),
        (Some("3000000"), None, None, true),
        (Some("3000000"), Some("1"), None, true),
        (None, None, Some("1"), true),
        (Some("3000000"), Some("1"), Some("0"), false),
    ];
    let mut env = FakeEnv::new();
    for (tokens, split, force, pool) in cases {
        match tokens {
            Some(v) => env.set("TF_DSV41_POOL_TOKENS", v),
            None => env.unset("TF_DSV41_POOL_TOKENS"),
        }
        match split {
            Some(v) => env.set("TF_DSV41_KV_SPLIT", v),
            None => env.unset("TF_DSV41_KV_SPLIT"),
        }
        match force {
            Some(v) => env.set("TF_DSV41_NEEDS_POOL", v),
            None => env.unset("TF_DSV41_NEEDS_POOL"),
        }
        let got = pool_from_env(limit, 2, &get(&env)).unwrap();
        assert_eq!(pool, got.is_some());
        let served = options_from_env(limit as u64, 2, &get(&env)).unwrap();
        if force.is_none() {
            assert_eq!(served.is_some(), got.is_some());
            if let (Some(k), Some(p)) = (served, got) {
                assert_eq!(k.split, p.split);
            }
        }
        if let Some(p) = got {
            assert_eq!(p.pts, limit >> 8);
        }
    }
    env.set("TF_DSV41_POOL_TOKENS", "3000000");
    env.set("TF_DSV41_KV_SPLIT", "1");
    env.set("TF_DSV41_NEEDS_POOL", "1");
    assert_eq!(
        pool_from_env(limit, 1, &get(&env)),
        Err(PoolError::SplitNeedsTp)
    );
    let p = pool_from_env(limit, 2, &get(&env)).unwrap().unwrap();
    assert_eq!(p.comp_pages, (limit >> 8) / 2 + 2);
    assert_eq!(p.ik_pages, (limit >> 8) + 1);
    assert_eq!(p.union_cap, 128 << 20);
}

#[test]
fn aot_key_trace_key_tells_launch_classes_apart() {
    let tk = |n: i32, addr: u64| {
        trace_key(
            "_k",
            &[ptr("X", "*bf16", addr), int("N", n)],
            &[ci("B", 64)],
        )
    };
    assert_eq!(tk(32, 0x1000), tk(48, 0x2000));
    assert_ne!(tk(32, 0x1000), tk(33, 0x1000));
    assert_ne!(tk(32, 0x1000), tk(1, 0x1000));
    assert_ne!(tk(32, 0x1000), tk(32, 0x1008));
    let line = trace_line("_k", &[ptr("X", "*bf16", 0x1000), int("N", 32)], &[ci("B", 64)], Some("h"));
    assert_eq!(
        line,
        "{\"fn\":\"_k\",\"hit\":\"h\",\"args\":{\"X\":\"*bf16 ptr/16\",\"N\":\"div16\"},\"consts\":{\"B\":64}}\n"
    );
    assert_eq!(ptr_type(Dt::Bool), "*i1");
}

#[test]
fn aot_key_program_key_groups_launch_ints_and_ignores_tensor_location() {
    let specs = vec![Spec {
        function: "_k".into(),
        params: vec![
            ParamJson { name: "X".into(), ty: "*bf16".into(), div16: true, nospec: false },
            ParamJson { name: "N".into(), ty: "i32".into(), div16: true, nospec: false },
        ],
    }];
    let ps = params_of_specs(&specs);
    let t = Tensor {
        role: Role::Buf("w.x".into()),
        dt: Dt::Bf16,
        shape: vec![4],
        stride: vec![1],
        offset: 0,
    };
    let mut u = t.clone();
    u.role = Role::Buf("w.y".into());
    u.offset = 4096;
    let of = |x: &Tensor, n: i64, b: i64| {
        let cs = vec![
            Call::new(false, "ext.f", vec![]),
            Call::new(
                true,
                "_k",
                vec![
                    Named::new("X", Arg::T(x.clone())),
                    Named::new("N", Arg::I(n)),
                    Named::new("B", Arg::I(b)),
                ],
            ),
        ];
        program_key(&cs, &ps)
    };
    assert_eq!(of(&t, 32, 64), of(&u, 48, 64));
    assert_ne!(of(&t, 32, 64), of(&t, 33, 64));
    assert_ne!(of(&t, 32, 64), of(&t, 1, 64));
    assert_ne!(of(&t, 32, 64), of(&t, 32, 128));
    assert_ne!(of(&t, 32, 64), of(&t, 1 << 40, 64));
    assert_ne!(of(&t, 32, 64), program_key(&[], &ps));
}

#[test]
fn catalog_exl3_variants_and_base_geometry() {
    let vs = catalog::variants();
    assert_eq!(vs.len(), 90);
    assert_eq!(vs[0], catalog::Variant { halves: 2, codebook: Codebook::Mul1, warps: 4 });
    assert!(vs.iter().any(|v| catalog::symbol(v.halves, v.codebook, v.warps) == "tf_exl3_linear_2_2_4"));
    assert!(vs.iter().any(|v| catalog::symbol(v.halves, v.codebook, v.warps) == "tf_exl3_linear_13_2_2"));

    let mut entries = vec![
        Entry::new("exl3_linear", "tf_exl3_rot_in"),
        Entry::new("exl3_linear", "tf_exl3_linear_2_2_4"),
        Entry::new("exl3_candidate", "tf_exl3_rotate_f"),
        Entry::new("exl3_candidate", "tf_exl3_unpack"),
        Entry::new("exl3_candidate", "tf_exl3_tc_0"),
        Entry::new("exl3_experts", "tf_exl3_group"),
        Entry::new("exl3_experts", "tf_exl3_grouped_0"),
        Entry::new("exl3_experts", "tf_exl3_gateup_epilogue"),
    ];
    let symbols: Vec<(String, String)> = entries
        .iter()
        .map(|e| (e.image.clone(), e.name.clone()))
        .collect();
    for (image, sym) in &symbols {
        catalog::base(&mut entries, image, sym);
    }
    let get = |image: &str, name: &str| {
        entries
            .iter()
            .find(|e| e.image == image && e.name == name)
            .unwrap()
            .clone()
    };
    let e = get("exl3_linear", "tf_exl3_rot_in");
    assert_eq!((e.threads, e.shared, e.cluster), (128, 0, 1));
    let e = get("exl3_linear", "tf_exl3_linear_2_2_4");
    assert_eq!((e.threads, e.shared), (128, 16384));
    let e = get("exl3_candidate", "tf_exl3_rotate_f");
    assert_eq!((e.threads, e.shared), (32, 0));
    let e = get("exl3_candidate", "tf_exl3_unpack");
    assert_eq!((e.threads, e.shared), (32, 0));
    let e = get("exl3_candidate", "tf_exl3_tc_0");
    assert_eq!((e.threads, e.shared), (256, 0));
    let e = get("exl3_experts", "tf_exl3_group");
    assert_eq!((e.threads, e.shared), (1024, 49152));
    let e = get("exl3_experts", "tf_exl3_grouped_0");
    assert_eq!((e.threads, e.shared), (128, 0));
    let e = get("exl3_experts", "tf_exl3_gateup_epilogue");
    assert_eq!((e.threads, e.shared), (32, 0));
}

#[test]
fn calls_launches_scope_starts_hold_deferred_and_contiguous_strides() {
    let mut g = Call::new(false, "glue.step", vec![]);
    g.glue = true;
    g.begin = Begin::Layer;
    let mut x = Call::new(true, "_k", vec![]);
    x.begin = Begin::None;
    let out = launches(&[g.clone(), x.clone()]);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].begin, Begin::Layer);

    let mut g2 = Call::new(false, "glue.step", vec![]);
    g2.glue = true;
    g2.begin = Begin::Window;
    let out = launches(&[g2.clone(), x.clone()]);
    assert_eq!(out[0].begin, Begin::Window);
    let out = launches(&[g2, g.clone(), x]);
    assert_eq!(out.len(), 1);
    assert_eq!(out[0].begin, Begin::Layer);

    let mut d = Call::new(false, "mhc.coef", vec![]);
    d.defer_side = true;
    let mut ex = Call::new(false, "glue.exchange", vec![]);
    ex.glue = true;
    assert!(is_exchange(&ex));
    let mut j = Call::new(false, "glue.join", vec![]);
    j.defer_join = true;
    let a = Call::new(false, "a", vec![]);
    let mut cs = vec![d.clone(), a, ex, j];
    hold_deferred(&mut cs);
    assert_eq!(cs[0].name, "a");
    assert_eq!(cs[1].name, "mhc.coef");
    assert_eq!(cs[2].name, "glue.exchange");
    assert_eq!(cs[3].defer_join, true);

    let mut only = vec![d];
    hold_deferred(&mut only);
    assert_eq!(only[0].name, "mhc.coef");

    assert_eq!(contiguous(&[2, 3, 4]), vec![12, 4, 1]);
    assert_eq!(contiguous(&[0, 5]), vec![5, 1]);
}
