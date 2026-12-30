//! Every Triton variant the served config can launch, reduced to Triton's specialization key.
//! Mirrors the pure host parts of `aot_needs.zig` + `triton_call.zig` + `cuda_kv.zig`'s `optionsFromEnv`.

use std::collections::HashMap;

use crate::calls::{Arg, Call, Dt};
use crate::environment::{self, Env, EnvError};
use crate::wyhash::Wyhash;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Param {
    pub name: String,
    pub constexpr: bool,
    pub nospec: bool,
    pub noalign: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Fn {
    pub function: String,
    pub params: Vec<Param>,
}

pub type Sigs = HashMap<String, Vec<Fn>>;

#[derive(thiserror::Error, Clone, Debug, PartialEq, Eq)]
pub enum AotError {
    #[error("NoKernel")]
    NoKernel,
    #[error("AmbiguousKernel")]
    AmbiguousKernel,
    #[error("UnknownParam")]
    UnknownParam,
    #[error("UnsupportedArg")]
    UnsupportedArg,
}

/// Triton's pointer type of a dtype ("*bf16" ...).
pub fn ptr_type(dt: Dt) -> &'static str {
    match dt {
        Dt::Bf16 => "*bf16",
        Dt::F16 => "*fp16",
        Dt::F32 => "*fp32",
        Dt::F64 => "*fp64",
        Dt::I8 => "*i8",
        Dt::U8 => "*u8",
        Dt::I16 => "*i16",
        Dt::I32 => "*i32",
        Dt::I64 => "*i64",
        Dt::Bool => "*i1",
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Const {
    Null,
    B(bool),
    I(i64),
    F(f64),
}

impl Const {
    fn write(self) -> String {
        match self {
            Const::Null => "null".to_string(),
            Const::B(v) => v.to_string(),
            Const::I(v) => v.to_string(),
            Const::F(v) => format!("{{\"fp64_bits\":\"0x{:016x}\"}}", v.to_bits()),
        }
    }
}

fn const_of(x: &Arg) -> Result<Const, AotError> {
    match x {
        Arg::None => Ok(Const::Null),
        Arg::B(v) => Ok(Const::B(*v)),
        Arg::I(v) => Ok(Const::I(*v)),
        Arg::F(v) => Ok(Const::F(*v)),
        _ => Err(AotError::UnsupportedArg),
    }
}

fn param_of<'a>(f: &'a Fn, name: &str) -> Option<&'a Param> {
    f.params.iter().find(|p| p.name == name)
}

/// The variants seen so far: key (JSON) -> launches.
#[derive(Clone, Debug)]
pub struct Needs {
    pub sigs: Sigs,
    pub keys: Vec<(String, u64)>,
    index: HashMap<String, usize>,
    pub programs: u64,
}

impl Needs {
    pub fn new(sigs: Sigs) -> Self {
        Self {
            sigs,
            keys: Vec::new(),
            index: HashMap::new(),
            programs: 0,
        }
    }

    /// Adds every Triton launch of a program; returns its fingerprint, the set of its variants (counts aside).
    pub fn program(&mut self, cs: &[Call]) -> Result<u64, AotError> {
        let mut ids: Vec<u64> = Vec::new();
        for c in cs {
            if !c.triton {
                continue;
            }
            let key = self.reduce(c)?;
            let id = match self.index.get(&key) {
                Some(&i) => {
                    self.keys[i].1 += 1;
                    i
                }
                None => {
                    let i = self.keys.len();
                    self.keys.push((key.clone(), 1));
                    self.index.insert(key, i);
                    i
                }
            };
            ids.push(id as u64);
        }
        self.programs += 1;
        ids.sort_unstable();
        let mut h = Wyhash::init(0);
        let mut last: Option<u64> = None;
        for id in ids {
            if last == Some(id) {
                continue;
            }
            h.update(&id.to_le_bytes());
            last = Some(id);
        }
        Ok(h.finalize())
    }

    /// The kernel function a launch names: the one whose parameters hold every argument the call passes.
    fn resolve(&self, c: &Call) -> Result<&Fn, AotError> {
        let fns = self.sigs.get(&c.name).ok_or(AotError::NoKernel)?;
        let mut hit: Option<&Fn> = None;
        for f in fns {
            let fits = c.args.iter().all(|x| param_of(f, &x.name).is_some());
            if !fits {
                continue;
            }
            if hit.is_some() {
                return Err(AotError::AmbiguousKernel);
            }
            hit = Some(f);
        }
        hit.ok_or(AotError::NoKernel)
    }

    /// One launch's variant key: {"fn", "function", "consts": {...}, "runtime": {...}}.
    pub fn reduce(&self, c: &Call) -> Result<String, AotError> {
        let f = self.resolve(c)?;
        let mut consts = String::new();
        let mut rt = String::new();
        let mut nc = 0usize;
        let mut nr = 0usize;
        for x in &c.args {
            let p = param_of(f, &x.name).ok_or(AotError::UnknownParam)?;
            let as_const: Option<Const> = if p.constexpr {
                Some(const_of(&x.arg)?)
            } else {
                match &x.arg {
                    Arg::None => Some(Const::Null),
                    Arg::B(v) => Some(Const::B(*v)),
                    Arg::I(v) => {
                        if *v == 1 && !p.nospec {
                            Some(Const::I(1))
                        } else {
                            None
                        }
                    }
                    _ => None,
                }
            };
            if let Some(k) = as_const {
                if nc > 0 {
                    consts.push(',');
                }
                consts.push_str(&format!("\"{}\":{}", x.name, k.write()));
                nc += 1;
                continue;
            }
            if nr > 0 {
                rt.push(',');
            }
            nr += 1;
            rt.push_str(&format!("\"{}\":", x.name));
            match &x.arg {
                Arg::T(t) | Arg::OpaqueTable(t) => {
                    let div16 = !p.noalign && t.offset.rem_euclid(16) == 0;
                    rt.push_str(&format!(
                        "{{\"type\":\"{}\",\"div16\":{}}}",
                        ptr_type(t.dt),
                        div16
                    ));
                }
                Arg::I(v) => {
                    let ty = if *v >= i32::MIN as i64 && *v <= i32::MAX as i64 {
                        "i32"
                    } else {
                        "i64"
                    };
                    let div16 = !p.nospec && v.rem_euclid(16) == 0;
                    rt.push_str(&format!("{{\"type\":\"{}\",\"div16\":{}}}", ty, div16));
                }
                Arg::F(_) => rt.push_str("{\"type\":\"fp32\"}"),
                _ => return Err(AotError::UnsupportedArg),
            }
        }
        Ok(format!(
            "{{\"fn\":\"{}\",\"function\":\"{}\",\"consts\":{{{}}},\"runtime\":{{{}}}}}",
            c.name, f.function, consts, rt
        ))
    }
}

/// The paged KV pool as a window's calls see it (block.Pool).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Pool {
    pub comp_pages: i64,
    pub ik_pages: i64,
    pub pts: i64,
    pub split: bool,
    pub early: bool,
    pub union_cap: i64,
}

impl Pool {
    pub const PAGE: i64 = 256;
}

/// cuda_kv.Options.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvOptions {
    pub tokens: u64,
    pub split: bool,
    pub capacity: u64,
    pub union_cap: u64,
}

#[derive(thiserror::Error, Clone, Debug, PartialEq, Eq)]
pub enum PoolError {
    #[error("{0}")]
    Env(#[from] EnvError),
    #[error("SplitNeedsTp")]
    SplitNeedsTp,
    #[error("BadPoolLimit")]
    BadPoolLimit,
}
/// cuda_kv.optionsFromEnv: null when TF_DSV41_POOL_TOKENS is unset.
pub fn options_from_env<E: Env + ?Sized>(
    capacity: u64,
    world: u32,
    get: &E,
) -> Result<Option<KvOptions>, PoolError> {
    let tokens = match environment::parse(
        "TF_DSV41_POOL_TOKENS",
        get.get("TF_DSV41_POOL_TOKENS").as_deref(),
    )? {
        Some(v) => v,
        None => return Ok(None),
    };
    let split = environment::value_bool(
        "TF_DSV41_KV_SPLIT",
        get.get("TF_DSV41_KV_SPLIT").as_deref(),
        false,
    )?;
    if split && world < 2 {
        return Err(PoolError::SplitNeedsTp);
    }
    let mib = environment::parse(
        "TF_DSV41_KV_SPLIT_UNION_MIB",
        get.get("TF_DSV41_KV_SPLIT_UNION_MIB").as_deref(),
    )?
    .unwrap_or(128);
    let unit = 256u64.checked_mul(world as u64).ok_or(PoolError::BadPoolLimit)?;
    let tokens = tokens
        .checked_add(unit - 1)
        .ok_or(PoolError::BadPoolLimit)?
        / unit
        * unit;
    Ok(Some(KvOptions {
        tokens,
        split,
        capacity,
        union_cap: mib << 20,
    }))
}

/// The served pool as model.zig opens it; null: no pool. TF_DSV41_NEEDS_POOL=1 / 0 forces it.
pub fn pool_from_env<E: Env + ?Sized>(
    limit: i64,
    world: u32,
    get: &E,
) -> Result<Option<Pool>, PoolError> {
    let force = environment::parse("TF_DSV41_NEEDS_POOL", get.get("TF_DSV41_NEEDS_POOL").as_deref())?
        .map(|v| v != 0);
    let ko = options_from_env(limit as u64, world, get)?;
    if !force.unwrap_or(ko.is_some()) {
        return Ok(None);
    }
    if limit < 0 || limit % Pool::PAGE != 0 {
        return Err(PoolError::BadPoolLimit);
    }
    let pages = limit / Pool::PAGE;
    let split = match ko {
        Some(k) => k.split,
        None => environment::value_bool(
            "TF_DSV41_KV_SPLIT",
            get.get("TF_DSV41_KV_SPLIT").as_deref(),
            false,
        )?,
    };
    let comp_pages = if split {
        if pages % 2 != 0 {
            return Err(PoolError::BadPoolLimit);
        }
        pages / 2 + 2
    } else {
        pages + 1
    };
    let early = split
        && environment::value_bool(
            "TF_DSV41_KV_SPLIT_EARLY",
            get.get("TF_DSV41_KV_SPLIT_EARLY").as_deref(),
            false,
        )?;
    Ok(Some(Pool {
        comp_pages,
        ik_pages: pages + 1,
        pts: pages,
        split,
        early,
        union_cap: match ko {
            Some(k) => k.union_cap as i64,
            None => 128 << 20,
        },
    }))
}
