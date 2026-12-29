//! DSpark statics/layout, side-role renaming and buffer extent tests ported from the DeepSeek-V4.1 family.

use tf_config::Config;
use tf_engine_host::buffers::{dt_size, extent, scope_of, Scope};
use tf_engine_host::calls::{Arg, Call, Dt, Named, Role, Tensor};
use tf_engine_host::dspark_layout::{
    blocks, rename_roles, ring_rows, side_role, side_roles, Layout, Slots, Statics,
};

#[test]
fn one_slot_layout_of_1_equals_the_one_slot_statics() {
    let cfg = Config::default();
    let n = cfg.dspark_block as i64;
    let one = Statics::new(n, cfg.window as i64);
    let l = Layout::of(1, n, cfg.window as i64);
    let lay = Statics {
        n,
        window: cfg.window as i64,
        lay: Some(l),
    };
    assert_eq!(one.ids(), lay.ids());
    assert_eq!(one.positions(), lay.positions());
    assert_eq!(one.read_rows(), lay.read_rows());
    assert_eq!(one.write_rows(), lay.write_rows());
    assert_eq!(one.len64(), lay.len64());
    assert_eq!(one.tokens(), lay.tokens());
    assert_eq!(one.counts(), lay.counts());
    assert_eq!(one.lo(), lay.lo());
    assert_eq!(one.hi(), lay.hi());
    assert_eq!(one.len32(), lay.len32());
    assert_eq!(one.ipar(), lay.ipar());
    assert_eq!(one.anchor(), lay.anchor());
    assert_eq!(one.fpar(), lay.fpar());
    assert_eq!(one.start(), lay.start());
}

#[test]
fn several_slots_keep_each_one_slot_offsets_residue() {
    let l = Layout::of(2, 5, 128);
    assert_eq!(l.ids, 0);
    assert_eq!(l.positions, 11);
    assert_eq!(l.read, 30);
    assert_eq!(l.write, 41);
    assert_eq!(l.len64, 51);
    assert_eq!(l.tokens, 5);
    assert_eq!(l.counts, 1285);
    assert_eq!(l.lo, 1298);
    assert_eq!(l.hi, 1311);
    assert_eq!(l.end32, 1321);
    assert_eq!(l.len32, 1329);
    // residues match the one-slot pass modulo the element width
    assert_eq!(l.ids % 2, 0);
    assert_eq!(l.positions % 2, 5 % 2);
    assert_eq!(l.read % 2, 14 % 2);
    assert_eq!(l.write % 2, 19 % 2);
    assert_eq!(l.tokens % 4, 1 % 4);
    assert_eq!(l.counts % 4, 641 % 4);
    assert_eq!(l.lo % 4, 646 % 4);
    assert_eq!(l.hi % 4, 651 % 4);
}

#[test]
fn ring_rows_blocks_and_side_roles() {
    let cfg = Config::default();
    assert_eq!(ring_rows(&cfg), 256);
    let mut out = [0u32; 4];
    let b = blocks(&cfg, &mut out);
    assert_eq!(b, &[cfg.layers, cfg.layers + 1, cfg.layers + 2]);
    assert_eq!(Slots::default().taps_role, "w.taps");

    assert_eq!(scope_of("s.L2.carry"), Scope::Persistent);
    assert_eq!(scope_of("w.taps"), Scope::Window);
    assert_eq!(scope_of("L3.ring"), Scope::Layer);
    assert!(!side_role("s.L2.carry"));
    assert!(!side_role("w.taps"));
    assert!(side_role("w.ovl.tmp"));
    assert!(side_role("L3.ring"));

    let t = |role: &str| {
        Arg::T(Tensor {
            role: Role::Buf(role.to_string()),
            dt: Dt::F32,
            shape: vec![4],
            stride: vec![1],
            offset: 0,
        })
    };
    let c = Call::new(
        true,
        "_k",
        vec![
            Named::new("a", t("w.tmp")),
            Named::new("b", t("s.keep")),
            Named::new("c", Arg::List(vec![t("L3.ring"), Arg::I(1)])),
        ],
    );
    let renamed = side_roles(&[c.clone()]);
    match &renamed[0].args[0].arg {
        Arg::T(t) => assert_eq!(t.role, Role::Buf("w.ovl.w.tmp".into())),
        _ => panic!(),
    }
    match &renamed[0].args[1].arg {
        Arg::T(t) => assert_eq!(t.role, Role::Buf("s.keep".into())),
        _ => panic!(),
    }
    match &renamed[0].args[2].arg {
        Arg::List(items) => match &items[0] {
            Arg::T(t) => assert_eq!(t.role, Role::Buf("w.ovl.L3.ring".into())),
            _ => panic!(),
        },
        _ => panic!(),
    }
    let again = rename_roles(&[c], "x.");
    match &again[0].args[0].arg {
        Arg::T(t) => assert_eq!(t.role, Role::Buf("x.w.tmp".into())),
        _ => panic!(),
    }
}

#[test]
fn buffer_extents_cover_strided_views_and_empty_tensors() {
    assert_eq!(dt_size(Dt::Bool), 1);
    assert_eq!(dt_size(Dt::Bf16), 2);
    assert_eq!(dt_size(Dt::F32), 4);
    assert_eq!(dt_size(Dt::F64), 8);
    let t = Tensor {
        role: Role::Buf("w.x".into()),
        dt: Dt::F32,
        shape: vec![2, 3],
        stride: vec![3, 1],
        offset: 8,
    };
    assert_eq!(extent(&t), 8 + 6 * 4);
    let empty = Tensor {
        shape: vec![0, 3],
        ..t.clone()
    };
    assert_eq!(extent(&empty), 0);
}
