//! A block's launches as the forward issues them, tensors named by role.
//! Mirrors the pure host parts of `block_calls.zig`.

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dt {
    Bf16,
    F16,
    F32,
    F64,
    I8,
    U8,
    I16,
    I32,
    I64,
    Bool,
}

impl Dt {
    pub fn tag_name(self) -> &'static str {
        match self {
            Dt::Bf16 => "bf16",
            Dt::F16 => "f16",
            Dt::F32 => "f32",
            Dt::F64 => "f64",
            Dt::I8 => "i8",
            Dt::U8 => "u8",
            Dt::I16 => "i16",
            Dt::I32 => "i32",
            Dt::I64 => "i64",
            Dt::Bool => "bool",
        }
    }

    pub fn backing_int(self) -> u8 {
        match self {
            Dt::Bf16 => 0,
            Dt::F16 => 1,
            Dt::F32 => 2,
            Dt::F64 => 3,
            Dt::I8 => 4,
            Dt::U8 => 5,
            Dt::I16 => 6,
            Dt::I32 => 7,
            Dt::I64 => 8,
            Dt::Bool => 9,
        }
    }

    pub fn dt_name(self) -> &'static str {
        match self {
            Dt::Bf16 => "bfloat16",
            Dt::F16 => "float16",
            Dt::F32 => "float32",
            Dt::F64 => "float64",
            Dt::I8 => "int8",
            Dt::U8 => "uint8",
            Dt::I16 => "int16",
            Dt::I32 => "int32",
            Dt::I64 => "int64",
            Dt::Bool => "bool",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Role {
    Weight(String),
    Buf(String),
    Empty,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub role: Role,
    pub dt: Dt,
    pub shape: Vec<i64>,
    pub stride: Vec<i64>,
    pub offset: i64,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Arg {
    T(Tensor),
    I(i64),
    F(f64),
    B(bool),
    None,
    List(Vec<Arg>),
    OpaqueTable(Tensor),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Named {
    pub name: String,
    pub arg: Arg,
}

impl Named {
    pub fn new(name: &str, arg: Arg) -> Self {
        Self {
            name: name.to_string(),
            arg,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub enum Begin {
    #[default]
    None,
    Window,
    Layer,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    pub triton: bool,
    pub glue: bool,
    pub begin: Begin,
    pub name: String,
    pub grid: [i64; 3],
    pub args: Vec<Named>,
    pub side: bool,
    pub fork: bool,
    pub join: bool,
    pub mark: u8,
    pub wait: u8,
    pub defer_side: bool,
    pub defer_join: bool,
}

impl Call {
    pub fn new(triton: bool, name: &str, args: Vec<Named>) -> Self {
        Self {
            triton,
            glue: false,
            begin: Begin::None,
            name: name.to_string(),
            grid: [1, 1, 1],
            args,
            side: false,
            fork: false,
            join: false,
            mark: 0,
            wait: 0,
            defer_side: false,
            defer_join: false,
        }
    }
}

/// TF_DSV41_MHC_DEFER_AT=exchange: move each deferred launch to just before the next exchange or its join, in-region.
pub fn hold_deferred(cs: &mut [Call]) {
    let mut i = 0usize;
    while i < cs.len() {
        let c = cs[i].clone();
        if !c.defer_side
            || c.defer_join
            || c.side
            || c.fork
            || c.join
            || c.begin != Begin::None
        {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < cs.len() && !cs[j].defer_join && !cs[j].defer_side && !is_exchange(&cs[j]) {
            j += 1;
        }
        if j == cs.len() || cs[j].defer_side {
            i += 1;
            continue;
        }
        cs[i..j].rotate_left(1);
        i = j;
    }
}

/// A collective exchange step of the forward (glue.exchange / glue.exchange_f32).
pub fn is_exchange(c: &Call) -> bool {
    c.glue && c.name.starts_with("glue.exchange")
}

/// The calls a capture records (the glue steps left out), in order; a dropped step's scope start moves to the next.
pub fn launches(cs: &[Call]) -> Vec<Call> {
    let mut out = Vec::new();
    let mut pending = Begin::None;
    for c in cs {
        if c.glue {
            if c.begin > pending {
                pending = c.begin;
            }
            continue;
        }
        let mut x = c.clone();
        if pending == Begin::Window || (pending == Begin::Layer && x.begin == Begin::None) {
            x.begin = pending;
        }
        pending = Begin::None;
        out.push(x);
    }
    out
}

/// Contiguous strides of `shape` (elements).
pub fn contiguous(shape: &[i64]) -> Vec<i64> {
    let mut s = vec![0i64; shape.len()];
    let mut acc: i64 = 1;
    for i in (0..shape.len()).rev() {
        s[i] = acc;
        acc *= shape[i].max(1);
    }
    s
}
