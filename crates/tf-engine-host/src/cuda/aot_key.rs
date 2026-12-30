//! AOT lookup keys: what `cuda.aot.Set.find` and `Trace.key` tell apart, and `run.programKey`.
//! Mirrors `cuda/aot.zig`'s `Arg`/`Const`/`Trace` and `run.zig`'s `Params`/`programKey`.

use std::collections::HashMap;

use crate::calls::{Arg as CallArg, Call, Dt, Role, Tensor};
use crate::wyhash::Wyhash;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Value {
    Ptr { addr: u64, ty: String },
    I32(i32),
    F32(u32),
    U64(u64),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Arg {
    pub name: String,
    pub value: Value,
}

pub fn ptr(name: &str, ty: &str, addr: u64) -> Arg {
    Arg {
        name: name.to_string(),
        value: Value::Ptr {
            addr,
            ty: ty.to_string(),
        },
    }
}

pub fn int(name: &str, v: i32) -> Arg {
    Arg {
        name: name.to_string(),
        value: Value::I32(v),
    }
}

pub fn float(name: &str, v: f32) -> Arg {
    Arg {
        name: name.to_string(),
        value: Value::F32(v.to_bits()),
    }
}

pub fn word(name: &str, v: u64) -> Arg {
    Arg {
        name: name.to_string(),
        value: Value::U64(v),
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Const {
    pub name: String,
    pub int: Option<i64>,
    pub f32: Option<u32>,
}

pub fn ci(name: &str, v: i64) -> Const {
    Const {
        name: name.to_string(),
        int: Some(v),
        f32: None,
    }
}

pub fn cf(name: &str, v: f32) -> Const {
    Const {
        name: name.to_string(),
        int: None,
        f32: Some(v.to_bits()),
    }
}

fn class(a: &Arg) -> &'static str {
    match &a.value {
        Value::I32(x) => {
            if *x == 1 {
                "1"
            } else if x.rem_euclid(16) == 0 {
                "div16"
            } else {
                "int"
            }
        }
        Value::Ptr { addr, .. } => {
            if addr % 16 == 0 {
                "ptr/16"
            } else {
                "ptr"
            }
        }
        Value::F32(_) => "fp32",
        Value::U64(x) => {
            if x % 16 == 0 {
                "u64/16"
            } else {
                "u64"
            }
        }
    }
}

/// The key's hash: what `matches` tells apart, nothing else (equal keys pick the same variant).
pub fn trace_key(function: &str, args: &[Arg], consts: &[Const]) -> u64 {
    let mut h = Wyhash::init(0);
    h.update(function.as_bytes());
    for a in args {
        h.update(a.name.as_bytes());
        h.update(class(a).as_bytes());
        if let Value::Ptr { ty, .. } = &a.value {
            h.update(ty.as_bytes());
        }
    }
    for c in consts {
        h.update(c.name.as_bytes());
        if let Some(x) = c.int {
            h.update(&x.to_le_bytes());
        }
        if let Some(x) = c.f32 {
            h.update(&x.to_le_bytes());
        }
        h.update(b"|");
    }
    h.finalize()
}

fn float_text(bits: u32) -> String {
    format!("{:e}", f32::from_bits(bits))
}

/// One trace line (as `Trace.line` writes it).
pub fn trace_line(
    function: &str,
    args: &[Arg],
    consts: &[Const],
    hit: Option<&str>,
) -> String {
    let mut out = String::new();
    out.push_str(&format!("{{\"fn\":\"{}\",\"hit\":", function));
    match hit {
        Some(x) => out.push_str(&format!("\"{}\"", x)),
        None => out.push_str("null"),
    }
    out.push_str(",\"args\":{");
    for (i, a) in args.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let (ty, class) = match &a.value {
            Value::Ptr { ty, .. } => (ty.as_str(), class(a)),
            _ => ("", class(a)),
        };
        out.push_str(&format!(
            "\"{}\":\"{}{}{}\"",
            a.name,
            ty,
            if ty.is_empty() { "" } else { " " },
            class
        ));
    }
    out.push_str("},\"consts\":{");
    for (i, c) in consts.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!("\"{}\":", c.name));
        if let Some(x) = c.int {
            out.push_str(&x.to_string());
        } else if let Some(x) = c.f32 {
            out.push_str(&float_text(x));
        } else {
            out.push_str("null");
        }
    }
    out.push_str("}}\n");
    out
}

/// One parameter of a captured Triton variant (`aot.Spec.params`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParamJson {
    pub name: String,
    pub ty: String,
    pub div16: bool,
    pub nospec: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Spec {
    pub function: String,
    pub params: Vec<ParamJson>,
}

/// Each Triton function's runtime parameter names over its variants.
pub type Params = HashMap<String, Vec<String>>;

pub fn params_of_specs(specs: &[Spec]) -> Params {
    let mut out: Params = HashMap::new();
    for sp in specs {
        let list = out.entry(sp.function.clone()).or_default();
        for q in &sp.params {
            if !list.iter().any(|n| n == &q.name) {
                list.push(q.name.clone());
            }
        }
    }
    out
}

fn named(ps: &[String], name: &str) -> bool {
    ps.iter().any(|p| p == name)
}

fn empty_tensor(t: &Tensor) -> bool {
    let mut numel: i64 = 1;
    for &n in &t.shape {
        numel *= n;
    }
    numel == 0 || matches!(t.role, Role::Empty)
}

fn hash_arg(h: &mut Wyhash, x: &CallArg) {
    let tag: u8 = match x {
        CallArg::T(_) => 0,
        CallArg::I(_) => 1,
        CallArg::F(_) => 2,
        CallArg::B(_) => 3,
        CallArg::None => 4,
        CallArg::List(_) => 5,
        CallArg::OpaqueTable(_) => 6,
    };
    h.update(&[tag]);
    match x {
        CallArg::T(t) | CallArg::OpaqueTable(t) => {
            h.update(t.dt.tag_name().as_bytes());
            h.update(&[
                empty_tensor(t) as u8,
                (t.offset.rem_euclid(16) == 0) as u8,
            ]);
        }
        CallArg::I(v) => h.update(&v.to_le_bytes()),
        CallArg::F(v) => h.update(&v.to_bits().to_le_bytes()),
        CallArg::B(v) => h.update(&[*v as u8]),
        CallArg::None => {}
        CallArg::List(items) => {
            for y in items {
                hash_arg(h, y);
            }
        }
    }
}

/// A program's Triton lookups hashed as `find` tells them apart (launch ints by class, tensors by dtype and alignment).
pub fn program_key(cs: &[Call], params: &Params) -> u64 {
    let mut h = Wyhash::init(0x5d41);
    for c in cs {
        if !c.triton {
            continue;
        }
        h.update(c.name.as_bytes());
        let ps: &[String] = params.get(&c.name).map(|v| v.as_slice()).unwrap_or(&[]);
        for x in &c.args {
            h.update(x.name.as_bytes());
            if let CallArg::I(v) = &x.arg {
                if named(ps, &x.name) {
                    let class = [
                        (*v == 1) as u8,
                        (v.rem_euclid(16) == 0) as u8,
                        i32::try_from(*v).is_ok() as u8,
                    ];
                    h.update(&class);
                    continue;
                }
            }
            hash_arg(&mut h, &x.arg);
        }
        h.update(b"|");
    }
    h.finalize()
}

/// The tag byte of `Dt` in `programKey` (`@tagName(t.dt)` is the lowercase enum name).
pub fn dt_tag(dt: Dt) -> &'static str {
    dt.tag_name()
}
