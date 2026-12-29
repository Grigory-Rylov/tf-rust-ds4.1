//! Triton kernels compiled ahead of time: metadata, launch geometry and argument/scratch checks.
//! Mirrors the pure parts of `cuda/triton.zig`.

use tf_json::Value;

use crate::cuda_abi::{DevicePtr, Dim3};
use crate::cuda_launch::{Args, Config};

/// The launch facts Triton writes into a kernel's metadata JSON.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Meta {
    pub name: Vec<u8>,
    pub num_warps: u32,
    pub num_ctas: u32,
    pub shared: u32,
    pub global_scratch_size: u32,
    pub global_scratch_align: u32,
    pub profile_scratch_size: u32,
    pub profile_scratch_align: u32,
    pub launch_cooperative_grid: bool,
    pub launch_pdl: bool,
}

impl Default for Meta {
    fn default() -> Self {
        Self {
            name: Vec::new(),
            num_warps: 0,
            num_ctas: 1,
            shared: 0,
            global_scratch_size: 0,
            global_scratch_align: 1,
            profile_scratch_size: 0,
            profile_scratch_align: 1,
            launch_cooperative_grid: false,
            launch_pdl: false,
        }
    }
}

fn get_str<'a>(obj: &'a tf_json::Object, key: &[u8]) -> Option<&'a [u8]> {
    obj.get(key).and_then(Value::as_str)
}

fn field_u32(obj: &tf_json::Object, key: &[u8]) -> Result<Option<u32>, String> {
    let Some(value) = obj.get(key) else {
        return Ok(None);
    };
    match value {
        Value::Int(t) | Value::NumberString(t) => std::str::from_utf8(t)
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .map(Some)
            .ok_or_else(|| format!("{} is not a u32", String::from_utf8_lossy(key))),
        _ => Err(format!(
            "{} is not an integer",
            String::from_utf8_lossy(key)
        )),
    }
}

fn field_bool(obj: &tf_json::Object, key: &[u8]) -> Result<Option<bool>, String> {
    let Some(value) = obj.get(key) else {
        return Ok(None);
    };
    value.as_bool().map(Some).ok_or_else(|| {
        format!(
            "{} is not a boolean",
            String::from_utf8_lossy(key)
        )
    })
}

/// Parses Triton's kernel metadata JSON; unknown fields are ignored and defaulted fields use Triton's defaults.
pub fn parse_meta(text: &[u8]) -> Result<Meta, String> {
    let value = tf_json::parse(text).map_err(|e| e.to_string())?;
    let obj = value
        .as_object()
        .ok_or_else(|| "triton metadata is not an object".to_string())?;
    let name = get_str(obj, b"name")
        .ok_or_else(|| "triton metadata has no name".to_string())?;
    let num_warps = field_u32(obj, b"num_warps")?
        .ok_or_else(|| "triton metadata has no num_warps".to_string())?;
    Ok(Meta {
        name: name.to_vec(),
        num_warps,
        num_ctas: field_u32(obj, b"num_ctas")?.unwrap_or(1),
        shared: field_u32(obj, b"shared")?.unwrap_or(0),
        global_scratch_size: field_u32(obj, b"global_scratch_size")?.unwrap_or(0),
        global_scratch_align: field_u32(obj, b"global_scratch_align")?.unwrap_or(1),
        profile_scratch_size: field_u32(obj, b"profile_scratch_size")?.unwrap_or(0),
        profile_scratch_align: field_u32(obj, b"profile_scratch_align")?.unwrap_or(1),
        launch_cooperative_grid: field_bool(obj, b"launch_cooperative_grid")?.unwrap_or(false),
        launch_pdl: field_bool(obj, b"launch_pdl")?.unwrap_or(false),
    })
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scratch {
    pub global: DevicePtr,
    pub profile: DevicePtr,
}

#[derive(thiserror::Error, Clone, Copy, Debug, PartialEq, Eq)]
pub enum TritonError {
    #[error("Invalid")]
    Invalid,
}

/// The launch geometry Triton uses for a grid: x times num_ctas, 32 * num_warps threads, metadata shared bytes.
pub fn config(meta: &Meta, grid: Dim3) -> Config {
    Config {
        grid: Dim3 {
            x: grid.x * meta.num_ctas,
            y: grid.y,
            z: grid.z,
        },
        block: Dim3 {
            x: 32 * meta.num_warps,
            y: 1,
            z: 1,
        },
        shared: meta.shared,
        cluster: (meta.num_ctas != 1).then_some(Dim3 {
            x: meta.num_ctas,
            y: 1,
            z: 1,
        }),
        cluster_spread: meta.num_ctas != 1,
        pdl: meta.launch_pdl,
        cooperative: meta.launch_cooperative_grid,
    }
}

/// Bytes of global scratch a launch of `grid` needs (Triton: blocks * num_ctas * size).
pub fn global_scratch_bytes(meta: &Meta, grid: Dim3) -> usize {
    grid.x as usize
        * grid.y as usize
        * grid.z as usize
        * meta.num_ctas as usize
        * meta.global_scratch_size as usize
}

/// Whether the launch needs the non-portable cluster size attribute (16 CTAs).
pub fn needs_non_portable_cluster(meta: &Meta) -> bool {
    meta.num_ctas == 16
}

/// Validates `divisible16` indices and scratch pointers, then appends the two scratch pointers as Triton's launcher does.
pub fn append_scratch(
    meta: &Meta,
    args: &mut Args,
    scratch: Scratch,
    divisible16: &[u32],
) -> Result<(), TritonError> {
    for &i in divisible16 {
        let v = args.integer(i as usize).ok_or(TritonError::Invalid)?;
        if v % 16 != 0 {
            return Err(TritonError::Invalid);
        }
    }
    if meta.global_scratch_size > 0 && scratch.global == 0 {
        return Err(TritonError::Invalid);
    }
    if meta.profile_scratch_size > 0 && scratch.profile == 0 {
        return Err(TritonError::Invalid);
    }
    args.add(scratch.global);
    args.add(scratch.profile);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metadata_parses_with_triton_defaults() {
        let m = parse_meta(
            br#"{"name":"k","num_warps":4,"shared":17408,"global_scratch_size":0,"unknown":1}"#,
        )
        .unwrap();
        assert_eq!(m.name, b"k");
        assert_eq!(m.num_warps, 4);
        assert_eq!(m.num_ctas, 1);
        assert_eq!(m.shared, 17408);
        assert_eq!(m.global_scratch_align, 1);
        assert_eq!(m.profile_scratch_align, 1);
        assert!(!m.launch_pdl);
        assert!(!m.launch_cooperative_grid);

        let m = parse_meta(
            br#"{"name":"k","num_warps":8,"num_ctas":2,"launch_pdl":true,"launch_cooperative_grid":true}"#,
        )
        .unwrap();
        assert_eq!(m.num_ctas, 2);
        assert!(m.launch_pdl);
        assert!(m.launch_cooperative_grid);
        assert!(parse_meta(br#"{"name":"k"}"#).is_err());
        assert!(parse_meta(br#"{"num_warps":4}"#).is_err());
        assert!(parse_meta(br#"[]"#).is_err());
        assert!(parse_meta(br#"{"name":"k","num_warps":4,"shared":"65536"}"#).is_err());
        assert!(parse_meta(br#"{"name":"k","num_warps":4,"global_scratch_size":-1}"#).is_err());
        assert!(parse_meta(br#"{"name":"k","num_warps":4,"launch_pdl":1}"#).is_err());
        assert!(parse_meta(br#"{"name":"k","num_warps":4294967296}"#).is_err());
    }

    #[test]
    fn launch_config_scales_grid_and_sets_cluster_and_attributes() {
        let meta = Meta {
            name: b"k".to_vec(),
            num_warps: 4,
            num_ctas: 2,
            shared: 2048,
            launch_pdl: true,
            launch_cooperative_grid: true,
            ..Meta::default()
        };
        let cfg = config(&meta, Dim3 { x: 3, y: 5, z: 7 });
        assert_eq!(cfg.grid, Dim3 { x: 6, y: 5, z: 7 });
        assert_eq!(cfg.block, Dim3 { x: 128, y: 1, z: 1 });
        assert_eq!(cfg.shared, 2048);
        assert_eq!(cfg.cluster, Some(Dim3 { x: 2, y: 1, z: 1 }));
        assert!(cfg.cluster_spread);
        assert!(cfg.pdl);
        assert!(cfg.cooperative);

        let plain = Meta {
            name: b"k".to_vec(),
            num_warps: 8,
            ..Meta::default()
        };
        let cfg = config(&plain, Dim3 { x: 1, y: 2, z: 3 });
        assert_eq!(cfg.grid, Dim3 { x: 1, y: 2, z: 3 });
        assert_eq!(cfg.block, Dim3 { x: 256, y: 1, z: 1 });
        assert!(cfg.plain());
    }

    #[test]
    fn scratch_bytes_validation_and_append() {
        let meta = Meta {
            name: b"k".to_vec(),
            num_warps: 4,
            num_ctas: 2,
            global_scratch_size: 128,
            profile_scratch_size: 64,
            ..Meta::default()
        };
        assert_eq!(
            global_scratch_bytes(&meta, Dim3 { x: 3, y: 5, z: 7 }),
            3 * 5 * 7 * 2 * 128
        );
        assert!(needs_non_portable_cluster(&meta) == false);
        assert!(needs_non_portable_cluster(&Meta {
            num_ctas: 16,
            ..Meta::default()
        }));

        let mut args = Args::new();
        args.add(0x10u64);
        assert_eq!(
            append_scratch(&meta, &mut args, Scratch::default(), &[]),
            Err(TritonError::Invalid)
        );
        let mut args = Args::new();
        args.add(0x10u64);
        assert_eq!(
            append_scratch(
                &meta,
                &mut args,
                Scratch {
                    global: 0x100,
                    profile: 0x200
                },
                &[0]
            ),
            Ok(())
        );
        assert_eq!(args.len(), 3);
        assert_eq!(args.integer(1), Some(0x100));
        assert_eq!(args.integer(2), Some(0x200));

        let mut bad = Args::new();
        bad.add(0x18u64);
        let no_scratch = Meta {
            global_scratch_size: 0,
            profile_scratch_size: 0,
            ..Meta::default()
        };
        assert_eq!(
            append_scratch(&no_scratch, &mut bad, Scratch::default(), &[0]),
            Err(TritonError::Invalid)
        );
    }
}
