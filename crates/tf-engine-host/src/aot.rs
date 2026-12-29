//! A captured set of Triton cubins (`aot.json` + `cubins/`): each launch picks the variant Triton itself would have picked.
//! Mirrors `cuda/aot.zig`'s `Set` and `cuda/triton.zig`'s `Kernel` load/launch.

use std::fmt;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::aot_key::{Arg, Const, Value};
use crate::aot_select::{self, KernelSpec, Selection};
use crate::cuda_abi::{DeviceAttribute, Dim3, FunctionAttribute};
use crate::cuda_driver::{CudaError, Driver};
use crate::cuda_launch::{Args, Config};
use crate::cuda_runtime::{Context, Module, Stream};
use crate::cuda_triton::{self, Meta, Scratch};
use crate::model_host::AlignedImage;

const JSON_LIMIT: u64 = 1 << 24;
const CUBIN_LIMIT: u64 = 1 << 26;
const OPTIN_THRESHOLD: i32 = 49152;

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AotError {
    Io(String),
    Json(String),
    ScratchUnsupported,
    MissingTritonVariant { function: String },
    MissingArgument { function: String, param: String },
    Invalid,
    Cuda(CudaError),
}

impl fmt::Display for AotError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            AotError::Io(e) => write!(f, "I/O error: {e}"),
            AotError::Json(e) => write!(f, "aot.json error: {e}"),
            AotError::ScratchUnsupported => {
                write!(f, "captured Triton variant needs scratch memory")
            }
            AotError::MissingTritonVariant { function } => {
                write!(f, "no captured Triton variant of {function} for this launch")
            }
            AotError::MissingArgument { function, param } => {
                write!(f, "launch of {function} has no argument {param}")
            }
            AotError::Invalid => write!(f, "invalid Triton launch"),
            AotError::Cuda(e) => write!(f, "CUDA error: {e:?}"),
        }
    }
}

impl std::error::Error for AotError {}

impl From<CudaError> for AotError {
    fn from(value: CudaError) -> Self {
        AotError::Cuda(value)
    }
}

/// The launch metadata Triton's loader reads for a captured variant; scratch sizes are zero and aligns one because
/// `Set::load` rejects variants that need scratch.
pub fn meta(spec: &KernelSpec) -> Meta {
    Meta {
        name: spec.name.as_bytes().to_vec(),
        num_warps: spec.num_warps,
        num_ctas: spec.num_ctas,
        shared: spec.shared,
        launch_pdl: spec.pdl,
        ..Meta::default()
    }
}

/// The launch geometry Triton uses for `grid`: x times num_ctas, 32 * num_warps threads, metadata shared bytes.
pub fn config(spec: &KernelSpec, grid: [u32; 3]) -> Config {
    cuda_triton::config(
        &meta(spec),
        Dim3 {
            x: grid[0],
            y: grid[1],
            z: grid[2],
        },
    )
}

/// Packs a launch's arguments in the variant's parameter order.
pub fn pack_args(spec: &KernelSpec, args: &[Arg]) -> Result<Args, AotError> {
    let mut packed = Args::new();
    for p in &spec.params {
        let arg = args.iter().find(|a| a.name == p.name).ok_or_else(|| {
            AotError::MissingArgument {
                function: spec.function.clone(),
                param: p.name.clone(),
            }
        })?;
        match &arg.value {
            Value::Ptr { addr, .. } => packed.add(*addr),
            Value::I32(x) => packed.add(*x),
            Value::F32(bits) => packed.add(f32::from_bits(*bits)),
            Value::U64(x) => packed.add(*x),
        }
    }
    Ok(packed)
}

/// The variant of `function` for these constexprs and argument specializations.
pub fn resolve(
    variants: &[KernelSpec],
    function: &str,
    args: &[Arg],
    consts: &[Const],
    weakest: bool,
) -> Result<Selection, AotError> {
    aot_select::select(variants, function, args, consts, weakest).ok_or_else(|| {
        AotError::MissingTritonVariant {
            function: function.to_string(),
        }
    })
}

/// One loaded variant: its parsed spec and cubin module.
pub struct Variant<'s, 'a> {
    pub spec: &'s KernelSpec,
    module: &'s Module<'a>,
}

struct KernelSlot<'a> {
    module: Module<'a>,
    told: AtomicBool,
}

/// A captured set of Triton variants loaded from `dir`/aot.json and `dir`/cubins/.
pub struct Set<'a> {
    specs: Vec<KernelSpec>,
    kernels: Vec<KernelSlot<'a>>,
    weakest: bool,
}

impl<'a> Set<'a> {
    /// Loads every cubin listed in `dir`/aot.json into its own module, opting kernels into shared memory above 48 KiB.
    pub fn load(driver: &'a Driver, ctx: &Context<'_>, dir: &Path) -> Result<Set<'a>, AotError> {
        let json_path = dir.join("aot.json");
        let text = read_limited(&json_path, JSON_LIMIT)?;
        let parsed = aot_select::parse_set(&text).map_err(AotError::Json)?;
        let mut specs = Vec::with_capacity(parsed.len());
        let mut kernels = Vec::with_capacity(parsed.len());
        for spec in parsed {
            if spec.global_scratch != 0 || spec.profile_scratch != 0 {
                return Err(AotError::ScratchUnsupported);
            }
            let cubin_path = dir.join("cubins").join(format!("{}.cubin", spec.hash));
            let cubin = read_limited(&cubin_path, CUBIN_LIMIT)?;
            let aligned = AlignedImage::from_bytes(&cubin);
            let module = Module::load(driver, aligned.bytes())?;
            let f = module.function(&spec.name)?;
            if spec.shared > OPTIN_THRESHOLD as u32 {
                let optin = ctx.attribute(DeviceAttribute::MaxSharedMemoryPerBlockOptin)?;
                if optin > OPTIN_THRESHOLD {
                    f.cache_config_prefer_shared()?;
                    let static_shared = f.attribute(FunctionAttribute::SharedSizeBytes)?;
                    f.set_attribute(
                        FunctionAttribute::MaxDynamicSharedSizeBytes,
                        optin - static_shared,
                    )?;
                }
            }
            specs.push(spec);
            kernels.push(KernelSlot {
                module,
                told: AtomicBool::new(false),
            });
        }
        let weakest = std::env::var_os("TF_AOT_WEAKEST")
            .map(|v| v == "1")
            .unwrap_or(false);
        Ok(Set {
            specs,
            kernels,
            weakest,
        })
    }

    /// The variant of `function` for these constexprs and arguments' specializations; without one, the fitting
    /// variant that assumes least less, named once on stderr.
    pub fn find<'s>(
        &'s self,
        function: &str,
        args: &[Arg],
        consts: &[Const],
    ) -> Result<Variant<'s, 'a>, AotError> {
        let selection = match resolve(&self.specs, function, args, consts, self.weakest) {
            Ok(selection) => selection,
            Err(e) => {
                log_missing(function, args, consts);
                return Err(e);
            }
        };
        let spec = &self.specs[selection.index];
        let slot = &self.kernels[selection.index];
        if !selection.exact && !slot.told.swap(true, Ordering::Relaxed) {
            let hash12: String = spec.hash.chars().take(12).collect();
            eprintln!(
                "{function}: a launch whose specialization no captured variant has runs variant {hash12} (assumes less)"
            );
        }
        Ok(Variant {
            spec,
            module: &slot.module,
        })
    }

    /// The smallest value of constexpr `name` at or above `at_least` among `function`'s variants.
    pub fn smallest_const(&self, function: &str, name: &str, at_least: i64) -> Option<i64> {
        aot_select::smallest_const(&self.specs, function, name, at_least)
    }

    /// Launches `function` on `grid` as Triton's launcher would: runtime arguments in the variant's order, scratch null.
    pub fn run(
        &self,
        stream: &Stream<'_>,
        function: &str,
        grid: [u32; 3],
        args: &[Arg],
        consts: &[Const],
    ) -> Result<(), AotError> {
        let v = self.find(function, args, consts)?;
        let f = v.module.function(&v.spec.name)?;
        let cfg = config(v.spec, grid);
        if v.spec.num_ctas == 16 {
            f.set_attribute(FunctionAttribute::NonPortableClusterSizeAllowed, 1)?;
        }
        let mut packed = pack_args(v.spec, args)?;
        let m = meta(v.spec);
        cuda_triton::append_scratch(&m, &mut packed, Scratch::default(), &[])
            .map_err(|_| AotError::Invalid)?;
        f.launch(cfg, stream, &mut packed)?;
        Ok(())
    }
}

/// Writes the launch's arguments and constexprs to stderr when no variant serves it, as `aot.zig` does.
fn log_missing(function: &str, args: &[Arg], consts: &[Const]) {
    eprintln!("no captured Triton variant of {function} for this launch:");
    for a in args {
        match &a.value {
            Value::Ptr { addr, ty } => {
                eprintln!(
                    "  {}: {} at {:x} (16-aligned {})",
                    a.name,
                    ty,
                    addr,
                    addr % 16 == 0
                );
            }
            Value::I32(x) => eprintln!("  {}: i32 {}", a.name, x),
            Value::F32(bits) => eprintln!("  {}: fp32 {}", a.name, f32::from_bits(*bits)),
            Value::U64(x) => eprintln!("  {}: u64 {}", a.name, x),
        }
    }
    for c in consts {
        if let Some(x) = c.int {
            eprintln!("  constexpr {} = {}", c.name, x);
        }
        if let Some(bits) = c.f32 {
            eprintln!("  constexpr {} = {}", c.name, f32::from_bits(bits));
        }
    }
}

fn read_limited(path: &Path, limit: u64) -> Result<Vec<u8>, AotError> {
    use std::io::Read;
    let file = std::fs::File::open(path).map_err(|e| AotError::Io(e.to_string()))?;
    let mut bytes = Vec::new();
    file.take(limit + 1)
        .read_to_end(&mut bytes)
        .map_err(|e| AotError::Io(e.to_string()))?;
    if bytes.len() as u64 > limit {
        return Err(AotError::Io(format!(
            "{} exceeds {} bytes",
            path.display(),
            limit
        )));
    }
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aot_key::{float, int, ptr, word};
    use crate::aot_key::Value as ArgValue;
    use crate::aot_select::ConstJson;
    use crate::aot_key::ParamJson;
    use std::collections::HashMap;

    fn spec(function: &str, hash: &str, name: &str, params: Vec<ParamJson>) -> KernelSpec {
        KernelSpec {
            function: function.to_string(),
            hash: hash.to_string(),
            name: name.to_string(),
            num_warps: 4,
            num_ctas: 1,
            shared: 0,
            global_scratch: 0,
            global_align: 1,
            profile_scratch: 0,
            pdl: false,
            params,
            consts: HashMap::new(),
        }
    }

    fn param(name: &str, ty: &str, div16: bool, nospec: bool) -> ParamJson {
        ParamJson {
            name: name.to_string(),
            ty: ty.to_string(),
            div16,
            nospec,
        }
    }

    #[test]
    fn meta_and_config_carry_spec_fields() {
        let mut s = spec("k", "h", "kernel_name", vec![]);
        s.num_warps = 8;
        s.num_ctas = 2;
        s.shared = 2048;
        s.pdl = true;
        let m = meta(&s);
        assert_eq!(m.name, b"kernel_name");
        assert_eq!(m.num_warps, 8);
        assert_eq!(m.num_ctas, 2);
        assert_eq!(m.shared, 2048);
        assert_eq!(m.global_scratch_size, 0);
        assert_eq!(m.global_scratch_align, 1);
        assert_eq!(m.profile_scratch_size, 0);
        assert_eq!(m.profile_scratch_align, 1);
        assert!(m.launch_pdl);
        assert!(!m.launch_cooperative_grid);

        let cfg = config(&s, [3, 5, 7]);
        assert_eq!(cfg.grid, Dim3 { x: 6, y: 5, z: 7 });
        assert_eq!(cfg.block, Dim3 { x: 256, y: 1, z: 1 });
        assert_eq!(cfg.shared, 2048);
        assert_eq!(cfg.cluster, Some(Dim3 { x: 2, y: 1, z: 1 }));
        assert!(cfg.cluster_spread);
        assert!(cfg.pdl);
        assert!(!cfg.cooperative);

        let mut plain = spec("k", "h", "k", vec![]);
        plain.num_warps = 4;
        let cfg = config(&plain, [1, 2, 3]);
        assert_eq!(cfg.grid, Dim3 { x: 1, y: 2, z: 3 });
        assert_eq!(cfg.block, Dim3 { x: 128, y: 1, z: 1 });
        assert_eq!(cfg.shared, 0);
        assert_eq!(cfg.cluster, None);
        assert!(!cfg.cluster_spread);
        assert!(cfg.plain());
    }

    #[test]
    fn pack_args_follows_spec_param_order_and_kinds() {
        let s = spec(
            "k",
            "h",
            "k",
            vec![
                param("B", "u64", false, false),
                param("P", "*i8", false, false),
                param("N", "i32", false, false),
                param("F", "fp32", false, false),
            ],
        );
        let args = vec![
            float("F", -1.5),
            int("N", -7),
            ptr("P", "*i8", 0x1000),
            word("B", 0x1122_3344_5566_7788),
        ];
        let packed = pack_args(&s, &args).unwrap();
        assert_eq!(packed.len(), 4);
        assert_eq!(packed.integer(0), Some(0x1122_3344_5566_7788));
        assert_eq!(packed.integer(1), Some(0x1000));
        assert_eq!(packed.integer(2), Some((-7i32) as u32 as u64));
        let mut ptrs = packed.clone();
        let raw = ptrs.pointers().unwrap();
        let arr = unsafe { std::slice::from_raw_parts_mut(raw, ptrs.len()) };
        assert_eq!(unsafe { *(arr[2] as *const i32) }, -7);
        assert_eq!(unsafe { *(arr[3] as *const f32) }, -1.5);

        // F32 bits are preserved exactly (including -0.0).
        let neg_zero = Arg {
            name: "F".to_string(),
            value: ArgValue::F32((-0.0f32).to_bits()),
        };
        let s1 = spec("k", "h", "k", vec![param("F", "fp32", false, false)]);
        let mut p1 = pack_args(&s1, &[neg_zero]).unwrap();
        let raw = p1.pointers().unwrap();
        let arr = unsafe { std::slice::from_raw_parts_mut(raw, 1) };
        assert_eq!(unsafe { *(arr[0] as *const u32) }, (-0.0f32).to_bits());
    }

    #[test]
    fn pack_args_reports_missing_argument() {
        let s = spec("fn", "h", "k", vec![param("P", "*i8", false, false)]);
        let err = match pack_args(&s, &[]) {
            Err(e) => e,
            Ok(_) => panic!("missing argument was accepted"),
        };
        assert_eq!(
            err,
            AotError::MissingArgument {
                function: "fn".to_string(),
                param: "P".to_string(),
            }
        );
        assert_eq!(
            err.to_string(),
            "launch of fn has no argument P"
        );
    }

    #[test]
    fn resolve_selects_exact_fallback_weakest_and_missing() {
        let mut plain = spec("k", "h1", "k", vec![param("P", "*i8", false, false)]);
        plain.consts = HashMap::from([("T".to_string(), ConstJson::int(1))]);
        let mut div16 = spec("k", "h2", "k", vec![param("P", "*i8", true, false)]);
        div16.consts = plain.consts.clone();
        let variants = vec![plain, div16];

        let aligned = [ptr("P", "*i8", 0x1000)];
        assert_eq!(
            resolve(&variants, "k", &aligned, &[], false).unwrap(),
            Selection { index: 1, exact: true }
        );
        let unaligned = [ptr("P", "*i8", 0x1008)];
        assert_eq!(
            resolve(&variants, "k", &unaligned, &[], false).unwrap(),
            Selection { index: 0, exact: true }
        );
        // The only div16 variant cannot serve an unaligned pointer.
        assert_eq!(
            resolve(&variants[1..], "k", &unaligned, &[], false).unwrap_err(),
            AotError::MissingTritonVariant {
                function: "k".to_string()
            }
        );
        // Neither variant matches exactly (both read P without div16), but both fit generally; first wins ties.
        let mut both = variants.clone();
        both[1].params[0].div16 = false;
        let sel = resolve(&both, "k", &aligned, &[], false).unwrap();
        assert_eq!(sel, Selection { index: 0, exact: false });
        assert_eq!(
            resolve(&variants, "none", &aligned, &[], false).unwrap_err(),
            AotError::MissingTritonVariant {
                function: "none".to_string()
            }
        );
        // Weakest skips exact and picks the variant assuming most.
        assert_eq!(
            resolve(&variants, "k", &aligned, &[], true).unwrap(),
            Selection { index: 0, exact: false }
        );
    }

    #[test]
    fn zero_scratch_appends_two_trailing_zero_pointers() {
        let s = spec(
            "k",
            "h",
            "k",
            vec![param("P", "*i8", false, false), param("N", "i32", false, false)],
        );
        let args = [ptr("P", "*i8", 0x2000), int("N", 3)];
        let mut packed = pack_args(&s, &args).unwrap();
        let m = meta(&s);
        cuda_triton::append_scratch(&m, &mut packed, Scratch::default(), &[]).unwrap();
        assert_eq!(packed.len(), s.params.len() + 2);
        assert_eq!(packed.integer(2), Some(0));
        assert_eq!(packed.integer(3), Some(0));
        // Scratch sizes are zero, so zero pointers are accepted.
        assert_eq!(m.global_scratch_size, 0);
        assert_eq!(m.profile_scratch_size, 0);
        assert!(matches!(
            cuda_triton::append_scratch(&m, &mut packed, Scratch::default(), &[]),
            Ok(())
        ));
    }

    #[test]
    fn error_display_and_from_cuda() {
        assert_eq!(
            AotError::from(CudaError::Invalid).to_string(),
            "CUDA error: Invalid"
        );
        assert_eq!(AotError::ScratchUnsupported.to_string(), "captured Triton variant needs scratch memory");
        assert_eq!(AotError::Invalid.to_string(), "invalid Triton launch");
        assert_eq!(AotError::Io("x".into()).to_string(), "I/O error: x");
        assert_eq!(AotError::Json("y".into()).to_string(), "aot.json error: y");
    }
}
