//! AOT variant selection: each launch picks the captured Triton variant Triton itself would have picked.
//! Mirrors `cuda/aot.zig`'s fits/matches/find/smallestConst over parsed specs.

use std::collections::HashMap;

use crate::aot_key::{Arg, Const, ParamJson, Value};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fit {
    Exact,
    General,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConstJson {
    pub int: Option<i64>,
    pub f32: Option<u32>,
}

impl ConstJson {
    pub fn int(v: i64) -> Self {
        Self {
            int: Some(v),
            f32: None,
        }
    }

    pub fn f32(v: f32) -> Self {
        Self {
            int: None,
            f32: Some(v.to_bits()),
        }
    }
}

/// One captured kernel variant: its function name, hash/name and parameter/constexpr specs.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelSpec {
    pub function: String,
    pub hash: String,
    pub name: String,
    pub num_warps: u32,
    pub num_ctas: u32,
    pub shared: u32,
    pub global_scratch: u32,
    pub global_align: u32,
    pub profile_scratch: u32,
    pub pdl: bool,
    pub params: Vec<ParamJson>,
    pub consts: HashMap<String, ConstJson>,
}

fn const_matches(k: &KernelSpec, c: &Const) -> bool {
    let Some(got) = k.consts.get(&c.name) else {
        return false;
    };
    if let Some(x) = c.int {
        if got.int != Some(x) {
            return false;
        }
    }
    if let Some(x) = c.f32 {
        if got.f32 != Some(x) {
            return false;
        }
    }
    true
}

/// Whether variant `k` may run this launch though compiled for a narrower one: the same constexprs, and every
/// assumption it makes held by the launch. None when it may not, else how many of the launch's own specializations
/// it shares.
pub fn fits(k: &KernelSpec, args: &[Arg], consts: &[Const]) -> Option<usize> {
    for c in consts {
        if !const_matches(k, c) {
            return None;
        }
    }
    let mut held = 0usize;
    let mut runtime = 0usize;
    for a in args {
        let param = k.params.iter().find(|p| p.name == a.name);
        match &a.value {
            Value::I32(x) => {
                let Some(p) = param else {
                    let got = k.consts.get(&a.name)?;
                    if *x != 1 || got.int != Some(1) {
                        return None;
                    }
                    held += 1;
                    continue;
                };
                if p.ty != "i32" {
                    return None;
                }
                let d16 = !p.nospec && *x != 1 && x.rem_euclid(16) == 0;
                if p.div16 && !d16 {
                    return None;
                }
                if p.div16 == d16 && (p.nospec || *x != 1) {
                    held += 1;
                }
            }
            Value::Ptr { addr, ty } => {
                let p = param?;
                if p.ty != *ty {
                    return None;
                }
                let d16 = addr % 16 == 0;
                if p.div16 && !d16 {
                    return None;
                }
                if p.div16 == d16 {
                    held += 1;
                }
            }
            Value::F32(_) => {
                let p = param?;
                if p.ty != "fp32" {
                    return None;
                }
                held += 1;
            }
            Value::U64(x) => {
                let p = param?;
                if p.ty != "u64" {
                    return None;
                }
                let d16 = x % 16 == 0;
                if p.div16 && !d16 {
                    return None;
                }
                if p.div16 == d16 {
                    held += 1;
                }
            }
        }
        runtime += 1;
    }
    if runtime != k.params.len() {
        return None;
    }
    Some(held)
}

/// Whether the variant matches this launch's constexprs and argument specialization under `fit`.
pub fn matches(k: &KernelSpec, args: &[Arg], consts: &[Const], fit: Fit) -> bool {
    for c in consts {
        if !const_matches(k, c) {
            return false;
        }
    }
    let mut runtime = 0usize;
    for a in args {
        let param = k.params.iter().find(|p| p.name == a.name);
        match &a.value {
            Value::I32(x) => {
                let Some(p) = param else {
                    // an int Triton folded: only the value 1 is ever specialized to a constexpr
                    let Some(got) = k.consts.get(&a.name) else {
                        return false;
                    };
                    if *x != 1 || got.int != Some(1) {
                        return false;
                    }
                    continue;
                };
                if p.ty != "i32" {
                    return false;
                }
                // Triton folds a 1 into a constexpr, so a variant reading it at runtime was compiled for other values
                if !p.nospec && *x == 1 {
                    return false;
                }
                let div = !p.nospec && x.rem_euclid(16) == 0;
                match fit {
                    Fit::Exact => {
                        if p.div16 != div {
                            return false;
                        }
                    }
                    Fit::General => {
                        if p.div16 && !div {
                            return false;
                        }
                    }
                }
            }
            Value::Ptr { addr, ty } => {
                let Some(p) = param else {
                    return false;
                };
                if p.ty != *ty {
                    return false;
                }
                let div = addr % 16 == 0;
                match fit {
                    Fit::Exact => {
                        if p.div16 != div {
                            return false;
                        }
                    }
                    Fit::General => {
                        if p.div16 && !div {
                            return false;
                        }
                    }
                }
            }
            Value::F32(_) => {
                let Some(p) = param else {
                    return false;
                };
                if p.ty != "fp32" {
                    return false;
                }
            }
            Value::U64(x) => {
                let Some(p) = param else {
                    return false;
                };
                if p.ty != "u64" {
                    return false;
                }
                let div = x % 16 == 0;
                match fit {
                    Fit::Exact => {
                        if p.div16 != div {
                            return false;
                        }
                    }
                    Fit::General => {
                        if p.div16 && !div {
                            return false;
                        }
                    }
                }
            }
        }
        runtime += 1;
    }
    runtime == k.params.len()
}

/// The chosen variant index and whether it was an exact match.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Selection {
    pub index: usize,
    pub exact: bool,
}

/// The variant of `function` for these args/consts: an exact match first unless `weakest`, else the fitting variant
/// that assumes least less (or most, when `weakest`), first wins ties.
pub fn select(
    variants: &[KernelSpec],
    function: &str,
    args: &[Arg],
    consts: &[Const],
    weakest: bool,
) -> Option<Selection> {
    if !weakest {
        for (index, v) in variants.iter().enumerate() {
            if v.function != function {
                continue;
            }
            if matches(v, args, consts, Fit::Exact) {
                return Some(Selection {
                    index,
                    exact: true,
                });
            }
        }
    }
    let mut best: Option<Selection> = None;
    let mut best_held = 0usize;
    for (index, v) in variants.iter().enumerate() {
        if v.function != function {
            continue;
        }
        let Some(held) = fits(v, args, consts) else {
            continue;
        };
        let better = if weakest {
            held < best_held
        } else {
            held > best_held
        };
        if best.is_none() || better {
            best = Some(Selection {
                index,
                exact: false,
            });
            best_held = held;
        }
    }
    best
}

/// The variant index of `function` for these args/consts: exact first unless `weakest`, else the fitting variant
/// that assumes least less (or most, when `weakest`).
pub fn find(
    variants: &[KernelSpec],
    function: &str,
    args: &[Arg],
    consts: &[Const],
    weakest: bool,
) -> Option<usize> {
    select(variants, function, args, consts, weakest).map(|s| s.index)
}

/// The smallest value of constexpr `name` at or above `at_least` among `function`'s variants.
pub fn smallest_const(
    variants: &[KernelSpec],
    function: &str,
    name: &str,
    at_least: i64,
) -> Option<i64> {
    let mut best: Option<i64> = None;
    for v in variants {
        if v.function != function {
            continue;
        }
        let Some(c) = v.consts.get(name).and_then(|c| c.int) else {
            continue;
        };
        if c >= at_least && best.is_none_or(|b| c < b) {
            best = Some(c);
        }
    }
    best
}


fn value_i64(v: &tf_json::Value) -> Option<i64> {
    match v {
        tf_json::Value::Int(t) | tf_json::Value::NumberString(t) => {
            std::str::from_utf8(t).ok()?.parse::<i64>().ok()
        }
        _ => None,
    }
}

fn value_u32(v: &tf_json::Value) -> Option<u32> {
    match v {
        tf_json::Value::Int(t) | tf_json::Value::NumberString(t) => {
            std::str::from_utf8(t).ok()?.parse::<u32>().ok()
        }
        _ => None,
    }
}

/// Parses `aot.json`'s `kernels` array into selection specs, ignoring unknown fields.
pub fn parse_set(text: &[u8]) -> Result<Vec<KernelSpec>, String> {
    let root = tf_json::parse(text).map_err(|e| e.to_string())?;
    let kernels = root
        .get(b"kernels")
        .and_then(tf_json::Value::as_array)
        .ok_or_else(|| "aot.json has no kernels array".to_string())?;
    let mut out = Vec::with_capacity(kernels.len());
    for (i, k) in kernels.iter().enumerate() {
        let obj = k
            .as_object()
            .ok_or_else(|| format!("kernels[{i}] is not an object"))?;
        let string = |key: &[u8]| -> Result<String, String> {
            let v = obj
                .get(key)
                .ok_or_else(|| format!("kernels[{i}] missing {}", String::from_utf8_lossy(key)))?;
            let bytes = v
                .as_str()
                .ok_or_else(|| format!("kernels[{i}].{} is not a string", String::from_utf8_lossy(key)))?;
            Ok(String::from_utf8_lossy(bytes).into_owned())
        };
        let function = string(b"fn")?;
        let hash = string(b"hash")?;
        let name = string(b"name")?;
        let u32_field = |key: &[u8], default: Option<u32>| -> Result<u32, String> {
            match obj.get(key) {
                None => default.ok_or_else(|| {
                    format!("kernels[{i}] missing {}", String::from_utf8_lossy(key))
                }),
                Some(tf_json::Value::Int(t)) | Some(tf_json::Value::NumberString(t)) => {
                    let text = std::str::from_utf8(t).map_err(|_| {
                        format!("kernels[{i}].{} is not a u32", String::from_utf8_lossy(key))
                    })?;
                    text.parse::<u32>().map_err(|_| {
                        format!("kernels[{i}].{} is not a u32", String::from_utf8_lossy(key))
                    })
                }
                Some(_) => Err(format!(
                    "kernels[{i}].{} is not an integer",
                    String::from_utf8_lossy(key)
                )),
            }
        };
        let bool_field = |key: &[u8], default: bool| -> Result<bool, String> {
            match obj.get(key) {
                None => Ok(default),
                Some(v) => v.as_bool().ok_or_else(|| {
                    format!(
                        "kernels[{i}].{} is not a boolean",
                        String::from_utf8_lossy(key)
                    )
                }),
            }
        };
        let num_warps = u32_field(b"num_warps", None)?;
        let num_ctas = u32_field(b"num_ctas", Some(1))?;
        let shared = u32_field(b"shared", Some(0))?;
        let global_scratch = u32_field(b"global_scratch", Some(0))?;
        let global_align = u32_field(b"global_align", Some(1))?;
        let profile_scratch = u32_field(b"profile_scratch", Some(0))?;
        let pdl = bool_field(b"pdl", false)?;
        let params_value = obj
            .get(b"params")
            .ok_or_else(|| format!("kernels[{i}] missing params"))?;
        let list = params_value
            .as_array()
            .ok_or_else(|| format!("kernels[{i}].params is not an array"))?;
        let mut params = Vec::with_capacity(list.len());
        for (j, p) in list.iter().enumerate() {
            let pobj = p
                .as_object()
                .ok_or_else(|| format!("kernels[{i}].params[{j}] is not an object"))?;
            let pstr = |key: &[u8]| -> Result<String, String> {
                let v = pobj.get(key).ok_or_else(|| {
                    format!(
                        "kernels[{i}].params[{j}] missing {}",
                        String::from_utf8_lossy(key)
                    )
                })?;
                let bytes = v.as_str().ok_or_else(|| {
                    format!(
                        "kernels[{i}].params[{j}].{} is not a string",
                        String::from_utf8_lossy(key)
                    )
                })?;
                Ok(String::from_utf8_lossy(bytes).into_owned())
            };
            let pbool = |key: &[u8]| -> Result<bool, String> {
                let v = pobj.get(key).ok_or_else(|| {
                    format!(
                        "kernels[{i}].params[{j}] missing {}",
                        String::from_utf8_lossy(key)
                    )
                })?;
                v.as_bool().ok_or_else(|| {
                    format!(
                        "kernels[{i}].params[{j}].{} is not a boolean",
                        String::from_utf8_lossy(key)
                    )
                })
            };
            let name = pstr(b"name")?;
            let ty = pstr(b"type")?;
            let div16 = pbool(b"div16")?;
            let nospec = pbool(b"nospec")?;
            params.push(ParamJson {
                name,
                ty,
                div16,
                nospec,
            });
        }
        let consts_value = obj
            .get(b"consts")
            .ok_or_else(|| format!("kernels[{i}] missing consts"))?;
        let cobj = consts_value
            .as_object()
            .ok_or_else(|| format!("kernels[{i}].consts is not an object"))?;
        let mut consts = HashMap::with_capacity(cobj.len());
        for (name, cv) in cobj.iter() {
            let label = String::from_utf8_lossy(name);
            let cvobj = cv
                .as_object()
                .ok_or_else(|| format!("kernels[{i}].consts.{label} is not an object"))?;
            let mut c = ConstJson {
                int: None,
                f32: None,
            };
            if let Some(iv) = cvobj.get(b"int") {
                let x = value_i64(iv).ok_or_else(|| {
                    format!("kernels[{i}].consts.{label}.int is not an i64")
                })?;
                c.int = Some(x);
            }
            if let Some(fv) = cvobj.get(b"f32") {
                let x = value_u32(fv).ok_or_else(|| {
                    format!("kernels[{i}].consts.{label}.f32 is not a u32")
                })?;
                c.f32 = Some(x);
            }
            consts.insert(label.into_owned(), c);
        }
        out.push(KernelSpec {
            function,
            hash,
            name,
            num_warps,
            num_ctas,
            shared,
            global_scratch,
            global_align,
            profile_scratch,
            pdl,
            params,
            consts,
        });
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aot_key::{float, int, ptr, word, cf};

    fn param(name: &str, ty: &str, div16: bool, nospec: bool) -> ParamJson {
        ParamJson {
            name: name.to_string(),
            ty: ty.to_string(),
            div16,
            nospec,
        }
    }

    fn variant(function: &str, hash: &str, params: Vec<ParamJson>, consts: Vec<(&str, ConstJson)>) -> KernelSpec {
        KernelSpec {
            function: function.to_string(),
            hash: hash.to_string(),
            name: function.to_string(),
            num_warps: 4,
            num_ctas: 1,
            shared: 0,
            global_scratch: 0,
            global_align: 1,
            profile_scratch: 0,
            pdl: false,
            params,
            consts: consts.into_iter().map(|(k, v)| (k.to_string(), v)).collect(),
        }
    }

    #[test]
    fn a_variant_captured_without_div16_serves_an_aligned_pointer() {
        let variants = vec![variant(
            "k",
            "a",
            vec![param("P", "*i8", false, false)],
            vec![],
        )];
        assert_eq!(
            find(&variants, "k", &[ptr("P", "*i8", 0x1000)], &[], false),
            Some(0)
        );
    }

    #[test]
    fn a_variant_captured_with_div16_refuses_an_unaligned_pointer() {
        let k = variant("k", "a", vec![param("P", "*i8", true, false)], vec![]);
        let unaligned = [ptr("P", "*i8", 0x1008)];
        assert!(!matches(&k, &unaligned, &[], Fit::Exact));
        assert!(!matches(&k, &unaligned, &[], Fit::General));
    }

    #[test]
    fn an_aligned_pointer_takes_the_div16_variant_when_both_exist() {
        let variants = vec![
            variant("k", "a", vec![param("P", "*i8", false, false)], vec![]),
            variant("k", "b", vec![param("P", "*i8", true, false)], vec![]),
        ];
        let i = find(&variants, "k", &[ptr("P", "*i8", 0x1000)], &[], false).unwrap();
        assert_eq!(variants[i].hash, "b");
        let j = find(&variants, "k", &[ptr("P", "*i8", 0x1008)], &[], false).unwrap();
        assert_eq!(variants[j].hash, "a");
    }

    #[test]
    fn a_launch_of_one_takes_only_the_variant_triton_folded_it_into() {
        let variants = vec![
            variant("k", "a", vec![param("R", "i32", false, false)], vec![]),
            variant("k", "b", vec![], vec![("R", ConstJson::int(1))]),
        ];
        let runtime = &variants[0];
        for fit in [Fit::Exact, Fit::General] {
            assert!(!matches(runtime, &[int("R", 1)], &[], fit));
        }
        assert_eq!(find(&variants, "k", &[int("R", 1)], &[], false), Some(1));
        assert!(matches(runtime, &[int("R", 5)], &[], Fit::Exact));
        assert!(!matches(runtime, &[int("R", 32)], &[], Fit::Exact));
        assert_eq!(find(&variants, "k", &[int("R", 32)], &[], false), Some(0));
        // 32 is divisible by 16, so the runtime variant was captured without div16 and fits generally but not exactly.
        assert_eq!(
            find(&variants, "k", &[int("R", 32)], &[], true),
            Some(0)
        );
    }

    #[test]
    fn constexprs_and_other_argument_kinds_match() {
        let v = variant(
            "f",
            "h",
            vec![
                param("A", "fp32", false, false),
                param("B", "u64", true, false),
                param("C", "i32", false, true),
            ],
            vec![("K", ConstJson::f32(2.5)), ("T", ConstJson::int(1))],
        );
        let args = [
            float("A", 1.5),
            word("B", 16),
            int("C", 1),
            int("T", 1),
        ];
        let consts = [cf("K", 2.5)];
        assert!(matches(&v, &args, &consts, Fit::Exact));
        assert_eq!(fits(&v, &args, &consts), Some(4));
        let mut bad = args.clone();
        bad[1] = word("B", 8);
        assert!(!matches(&v, &bad, &consts, Fit::General));
        assert_eq!(fits(&v, &bad, &consts), None);
        assert_eq!(
            smallest_const(&[v.clone()], "f", "K", 0),
            None
        );
        let with_k = variant("g", "x", vec![], vec![("K", ConstJson::int(4))]);
        let with_k2 = variant("g", "y", vec![], vec![("K", ConstJson::int(8))]);
        assert_eq!(
            smallest_const(&[with_k, with_k2], "g", "K", 5),
            Some(8)
        );
        assert_eq!(find(&[variant("h", "z", vec![], vec![("T", ConstJson::int(1))])], "h", &[int("T", 2)], &[], false), None);
        assert_eq!(find(&[], "none", &[], &[], false), None);
    }

    #[test]
    fn aot_json_parses_into_selectable_variants() {
        let text = br#"{"kernels":[
            {"fn":"k","hash":"a","name":"k","num_warps":4,
             "params":[{"name":"P","type":"*i8","div16":false,"nospec":false}],"consts":{}},
            {"fn":"k","hash":"b","name":"k","num_warps":4,
             "params":[{"name":"P","type":"*i8","div16":true,"nospec":false}],"consts":{}},
            {"fn":"m","hash":"c","name":"m","num_warps":4,
             "params":[],"consts":{"R":{"int":1},"Q":{"f32":1065353216}}}
        ]}"#;
        let specs = parse_set(text).unwrap();
        assert_eq!(specs.len(), 3);
        assert_eq!(
            find(&specs, "k", &[ptr("P", "*i8", 0x1000)], &[], false),
            Some(1)
        );
        assert_eq!(
            find(&specs, "k", &[ptr("P", "*i8", 0x1008)], &[], false),
            Some(0)
        );
        assert_eq!(specs[2].consts.get("R").unwrap().int, Some(1));
        assert_eq!(specs[2].consts.get("Q").unwrap().f32, Some(1065353216));
        assert_eq!(
            find(&specs, "m", &[int("R", 1)], &[cf("Q", 1.0)], false),
            Some(2)
        );
        assert!(parse_set(br#"{"kernels":[]}"#).unwrap().is_empty());
        assert!(parse_set(br#"{}"#).is_err());
        assert!(parse_set(br#"{"kernels":[5]}"#).is_err());
    }

    #[test]
    fn kernel_metadata_parses_with_zig_defaults() {
        let text = br#"{"kernels":[
            {"fn":"k","hash":"a","name":"k","num_warps":4,
             "params":[],"consts":{}},
            {"fn":"k","hash":"b","name":"k","num_warps":8,"num_ctas":2,"shared":49152,
             "global_scratch":0,"global_align":16,"profile_scratch":0,"pdl":true,
             "unknown":123,"params":[],"consts":{}}
        ]}"#;
        let specs = parse_set(text).unwrap();
        let a = &specs[0];
        assert_eq!(a.name, "k");
        assert_eq!(a.num_warps, 4);
        assert_eq!(a.num_ctas, 1);
        assert_eq!(a.shared, 0);
        assert_eq!(a.global_scratch, 0);
        assert_eq!(a.global_align, 1);
        assert_eq!(a.profile_scratch, 0);
        assert!(!a.pdl);
        let b = &specs[1];
        assert_eq!(b.num_warps, 8);
        assert_eq!(b.num_ctas, 2);
        assert_eq!(b.shared, 49152);
        assert_eq!(b.global_align, 16);
        assert!(b.pdl);
    }

    #[test]
    fn kernel_metadata_rejects_missing_and_bad_fields() {
        assert!(parse_set(br#"{"kernels":[{"fn":"k","hash":"a","num_warps":4}]}"#).is_err());
        assert!(parse_set(br#"{"kernels":[{"fn":"k","hash":"a","name":"k"}]}"#).is_err());
        assert!(parse_set(br#"{"kernels":[{"fn":"k","hash":"a","name":"k","num_warps":"4"}]}"#).is_err());
        assert!(parse_set(br#"{"kernels":[{"fn":"k","hash":"a","name":"k","num_warps":-1}]}"#).is_err());
        assert!(parse_set(br#"{"kernels":[{"fn":"k","hash":"a","name":"k","num_warps":4294967296}]}"#).is_err());
        assert!(parse_set(br#"{"kernels":[{"fn":"k","hash":"a","name":"k","num_warps":4,"shared":-1}]}"#).is_err());
        assert!(parse_set(br#"{"kernels":[{"fn":"k","hash":"a","name":"k","num_warps":4,"pdl":1}]}"#).is_err());
        assert!(parse_set(br#"{"kernels":[{"fn":"k","hash":"a","name":5,"num_warps":4}]}"#).is_err());
    }

    #[test]
    fn select_reports_exact_fallback_weakest_and_missing() {
        // a: div16 pointer variant; b: plain pointer variant; both fit an unaligned pointer but only a matches exactly.
        let variants = vec![
            variant("k", "h1", vec![param("P", "*i8", false, false)], vec![]),
            variant("k", "h2", vec![param("P", "*i8", true, false)], vec![]),
        ];
        let aligned = [ptr("P", "*i8", 0x1000)];
        assert_eq!(
            select(&variants, "k", &aligned, &[], false),
            Some(Selection { index: 1, exact: true })
        );
        assert_eq!(
            select(&variants, "k", &aligned, &[], true),
            Some(Selection { index: 0, exact: false })
        );
        let unaligned = [ptr("P", "*i8", 0x1008)];
        assert_eq!(
            select(&variants, "k", &unaligned, &[], false),
            Some(Selection { index: 0, exact: true })
        );
        // Only the div16 variant exists: an unaligned pointer neither matches nor fits.
        let only_div16 = vec![variant("k", "h2", vec![param("P", "*i8", true, false)], vec![])];
        assert_eq!(select(&only_div16, "k", &unaligned, &[], false), None);
        // Fallback picks the variant holding more specializations; ties keep the first.
        let fallback = vec![
            variant(
                "k",
                "f0",
                vec![
                    param("P", "*i8", true, false),
                    param("Q", "*i8", false, false),
                    param("R", "*i8", false, false),
                ],
                vec![],
            ),
            variant(
                "k",
                "f1",
                vec![
                    param("P", "*i8", true, false),
                    param("Q", "*i8", true, false),
                    param("R", "*i8", false, false),
                ],
                vec![],
            ),
            variant(
                "k",
                "f2",
                vec![
                    param("P", "*i8", true, false),
                    param("Q", "*i8", true, false),
                    param("R", "*i8", false, false),
                ],
                vec![],
            ),
        ];
        // All three args are 16-aligned; no variant matches exactly because each has a div16=false arg.
        let args = [
            ptr("P", "*i8", 0x1000),
            ptr("Q", "*i8", 0x1000),
            ptr("R", "*i8", 0x1000),
        ];
        assert_eq!(
            select(&fallback, "k", &args, &[], false),
            Some(Selection { index: 1, exact: false })
        );
        assert_eq!(
            select(&fallback, "k", &args, &[], true),
            Some(Selection { index: 0, exact: false })
        );
        assert_eq!(select(&variants, "nope", &aligned, &[], false), None);
        assert_eq!(select(&[], "k", &aligned, &[], false), None);
    }

    #[test]
    fn params_and_consts_are_strict() {
        let base = |params: &str, consts: &str| -> String {
            format!(
                r#"{{"kernels":[{{"fn":"k","hash":"a","name":"k","num_warps":4,"params":{},"consts":{}}}]}}"#,
                params, consts
            )
        };
        // params: missing / wrong type / bad entries
        assert!(parse_set(br#"{"kernels":[{"fn":"k","hash":"a","name":"k","num_warps":4,"consts":{}}]}"#).is_err());
        assert!(parse_set(base("{}", "{}").as_bytes()).is_err());
        assert!(parse_set(base("[5]", "{}").as_bytes()).is_err());
        assert!(parse_set(base(r#"[{"name":"P","type":"*i8","div16":false}]"#, "{}").as_bytes()).is_err());
        assert!(parse_set(base(r#"[{"name":"P","type":"*i8","div16":false,"nospec":false,"extra":1}]"#, "{}").as_bytes()).is_ok());
        assert!(parse_set(base(r#"[{"name":"P","type":"*i8","div16":1,"nospec":false}]"#, "{}").as_bytes()).is_err());
        assert!(parse_set(base(r#"[{"name":"P","type":5,"div16":false,"nospec":false}]"#, "{}").as_bytes()).is_err());
        assert!(parse_set(base(r#"[{"type":"*i8","div16":false,"nospec":false}]"#, "{}").as_bytes()).is_err());
        // consts: missing / wrong type / bad entries
        assert!(parse_set(br#"{"kernels":[{"fn":"k","hash":"a","name":"k","num_warps":4,"params":[]}]}"#).is_err());
        assert!(parse_set(base("[]", "[]").as_bytes()).is_err());
        assert!(parse_set(base("[]", r#"{"R":5}"#).as_bytes()).is_err());
        assert!(parse_set(base("[]", r#"{"R":{"int":"1"}}"#).as_bytes()).is_err());
        assert!(parse_set(base("[]", r#"{"R":{"int":1.5}}"#).as_bytes()).is_err());
        assert!(parse_set(base("[]", r#"{"R":{"int":9223372036854775808}}"#).as_bytes()).is_err());
        assert!(parse_set(base("[]", r#"{"Q":{"f32":-1}}"#).as_bytes()).is_err());
        assert!(parse_set(base("[]", r#"{"Q":{"f32":4294967296}}"#).as_bytes()).is_err());
        assert!(parse_set(base("[]", r#"{"Q":{"f32":1.5}}"#).as_bytes()).is_err());
        // Empty const object is valid: both fields None.
        let specs = parse_set(base("[]", r#"{"R":{},"Q":{"int":-4,"f32":1065353216}}"#).as_bytes()).unwrap();
        let c = &specs[0].consts;
        assert_eq!(c.get("R"), Some(&ConstJson { int: None, f32: None }));
        assert_eq!(c.get("Q"), Some(&ConstJson { int: Some(-4), f32: Some(1065353216) }));
    }
}
