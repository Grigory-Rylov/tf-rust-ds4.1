//! GPU parity probe of the native gemv router (`router_gemv.cu`) against the Triton `rowmm_gate` + `route` path
//! and against the host reference (`router_gemv::route_host` / the lane's exact fp32 FMA chain).
//!
//! `#[ignore]`: needs a CUDA device, the captured Triton kit (`TF_DSV41_ROUTER_PARITY_KIT`, the `aot/` directory)
//! and, for the model's real gate weights, the rank cache (`TF_DSV41_ROUTER_PARITY_CACHE`, optional: synthetic
//! fp16 gate weights otherwise). Run on a spark:
//!
//! ```text
//! TF_DSV41_ROUTER_PARITY_KIT=/home/g/ds41-rust-data/kit/aot \
//! TF_DSV41_ROUTER_PARITY_CACHE=/home/g/ds41-rust-data/rank-cache/rank0of2-*.bin \
//! cargo test --release --offline -p tf-engine-host --test router_parity -- --ignored --nocapture
//! ```
//!
//! The kit's decode variants are specialized for the backbone shape (D 5120, 384 routed experts, top-6, 7 slots)
//! and rows <= 16 (`_rowmm_parts` / `_route_parts`); the wide gemv kernel (rows > 16) is checked against the host
//! reference alone.

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::path::Path;

use tf_engine_host::aot;
use tf_engine_host::cuda_driver::Driver;
use tf_engine_host::cuda_memory::DeviceBuffer;
use tf_engine_host::cuda_runtime::{Context, Stream};
use tf_engine_host::rank_cache;
use tf_engine_host::router_gemv::{self, Prune};
use tf_engine_host::tri::Tri;
use tf_engine_host::tri_norm;
use tf_engine_host::weights::{named, narrow_half};

const D: usize = 5120;
const EXPERTS: usize = 384;
const TOPK: usize = 6;
const SLOTS: usize = TOPK + 1;
const SHARED: usize = EXPERTS;
const SCALE: f32 = 1.5;

struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed)
    }
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn f32(&mut self) -> f32 {
        (self.next() as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
}

fn bytes_of_f32(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

/// A bf16 value encoded exactly in fp16 (the bf16-rounded gate as Triton's fp16 input).
fn bf16_to_f16_bytes(src: &[u8]) -> Vec<u8> {
    let mut out = vec![0u8; src.len()];
    for (i, c) in src.chunks_exact(2).enumerate() {
        let h = u16::from_le_bytes([c[0], c[1]]);
        let f = named::bf16_widen(h);
        out[2 * i..2 * i + 2].copy_from_slice(&narrow_half(f).to_le_bytes());
    }
    out
}

fn read_real_gate(cache: &Path, ix: &rank_cache::Index, layer: usize) -> (Vec<u8>, Vec<f32>) {
    let file = File::open(cache).expect("rank cache file");
    let w = ix
        .get(&format!("layers.{layer}.ffn.gate.weight|torch.float16"))
        .expect("gate weight in the rank cache");
    let mut gate = vec![0u8; w.bytes as usize];
    file.read_exact_at(&mut gate, w.offset).expect("read gate");
    let b = ix
        .get(&format!("layers.{layer}.ffn.gate.bias|torch.float32"))
        .expect("gate bias in the rank cache");
    let mut bias_bytes = vec![0u8; b.bytes as usize];
    file.read_exact_at(&mut bias_bytes, b.offset)
        .expect("read bias");
    let bias: Vec<f32> = bias_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    (gate, bias)
}

fn synthetic_gate(rng: &mut Rng) -> (Vec<u8>, Vec<f32>) {
    let mut gate = vec![0u8; EXPERTS * D * 2];
    for i in 0..EXPERTS * D {
        let sign = (rng.next() & 1) << 15;
        let exp = 8 + (rng.next() % 5); // fp16 exponent 8..12: ~0.004..0.25
        let man = rng.next() & 0x3ff;
        let h = (sign | (exp << 10) | man) as u16;
        gate[2 * i..2 * i + 2].copy_from_slice(&h.to_le_bytes());
    }
    let bias: Vec<f32> = (0..EXPERTS).map(|_| rng.f32() * 0.1).collect();
    (gate, bias)
}

fn random_bf16_rows(rng: &mut Rng, rows: usize) -> Vec<u8> {
    let mut out = vec![0u8; rows * D * 2];
    for i in 0..rows * D {
        let h = named::bf16_round(rng.f32());
        out[2 * i..2 * i + 2].copy_from_slice(&h.to_le_bytes());
    }
    out
}

/// The kernel's gate GEMV: each lane accumulates 8 values per vector for 20 vectors (`__fmaf_rn`), then the
/// 16/8/4/2/1 xor butterfly, exactly `gemv_kernel` / `narrow_kernel`.
fn host_gemv(x: &[u8], gate: &[u8], rows: usize, experts: usize) -> Vec<f32> {
    let x: Vec<u16> = x
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let gate: Vec<u16> = gate
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect();
    let mut out = vec![0.0f32; rows * experts];
    for r in 0..rows {
        for e in 0..experts {
            let mut lane = [0.0f32; 32];
            for (l, acc) in lane.iter_mut().enumerate() {
                let mut a = 0.0f32;
                for j in 0..20 {
                    let base = j * 256 + l * 8;
                    for i in 0..8 {
                        let xv = named::bf16_widen(x[r * D + base + i]);
                        let wv = named::bf16_widen(gate[e * D + base + i]);
                        a = xv.mul_add(wv, a);
                    }
                }
                *acc = a;
            }
            for o in [16usize, 8, 4, 2, 1] {
                let mut nxt = [0.0f32; 32];
                for l in 0..32 {
                    nxt[l] = lane[l] + lane[l ^ o];
                }
                lane = nxt;
            }
            out[r * experts + e] = lane[0];
        }
    }
    out
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn i32s(bytes: &[u8]) -> Vec<i32> {
    bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

/// Compares two [rows, slots] pick/wts pairs; returns (differing pick slots, differing rows, max abs wts diff).
fn compare(
    pick_a: &[i32],
    wts_a: &[f32],
    pick_b: &[i32],
    wts_b: &[f32],
    rows: usize,
) -> (usize, usize, f32) {
    let mut slot_diffs = 0usize;
    let mut row_diffs = 0usize;
    let mut max_w = 0.0f32;
    for r in 0..rows {
        let mut diff = false;
        for t in 0..SLOTS {
            let i = r * SLOTS + t;
            if pick_a[i] != pick_b[i] {
                slot_diffs += 1;
                diff = true;
            }
            max_w = max_w.max((wts_a[i] - wts_b[i]).abs());
        }
        if diff {
            row_diffs += 1;
        }
    }
    (slot_diffs, row_diffs, max_w)
}

#[test]
#[ignore]
fn router_gemv_parity_probe() {
    let kit = std::env::var("TF_DSV41_ROUTER_PARITY_KIT")
        .expect("set TF_DSV41_ROUTER_PARITY_KIT to the kit's aot/ directory");
    let cache = std::env::var("TF_DSV41_ROUTER_PARITY_CACHE").ok();
    let mut rng = Rng::new(0x5eed_e95);

    let driver = Driver::open().expect("libcuda");
    let ctx = Context::new(&driver, 0).expect("CUDA context");
    let stream = Stream::new(&driver, true).expect("CUDA stream");
    let set = aot::Set::load(&driver, &ctx, Path::new(&kit), false).expect("aot kit");
    let tri = Tri::default();
    let kernels =
        router_gemv::Kernels::load(&driver, tf_kernels::ROUTER_GEMV).expect("router_gemv image");

    let cache_ix = cache.as_ref().map(|p| rank_cache::open(Path::new(p)).expect("rank cache"));
    let layers: Vec<usize> = if cache.is_some() {
        vec![0, 5, 10, 15, 20, 25, 30, 35, 39]
    } else {
        vec![0]
    };

    let max_rows = 32usize;
    let x = DeviceBuffer::alloc(&driver, max_rows * D * 2).unwrap();
    let w_orig = DeviceBuffer::alloc(&driver, EXPERTS * D * 2).unwrap();
    let w_bf16 = DeviceBuffer::alloc(&driver, EXPERTS * D * 2).unwrap();
    let w_bf16_as_f16 = DeviceBuffer::alloc(&driver, EXPERTS * D * 2).unwrap();
    let b = DeviceBuffer::alloc(&driver, EXPERTS * 4).unwrap();
    let gl_t = DeviceBuffer::alloc(&driver, 16 * (D / 256) * EXPERTS * 4).unwrap();
    let gl_g = DeviceBuffer::alloc(&driver, max_rows * EXPERTS * 4).unwrap();
    let pick_t = DeviceBuffer::alloc(&driver, 16 * SLOTS * 4).unwrap();
    let wts_t = DeviceBuffer::alloc(&driver, 16 * SLOTS * 4).unwrap();
    let pick_t2 = DeviceBuffer::alloc(&driver, 16 * SLOTS * 4).unwrap();
    let wts_t2 = DeviceBuffer::alloc(&driver, 16 * SLOTS * 4).unwrap();
    let pick_g = DeviceBuffer::alloc(&driver, max_rows * SLOTS * 4).unwrap();
    let wts_g = DeviceBuffer::alloc(&driver, max_rows * SLOTS * 4).unwrap();
    let pick_p = DeviceBuffer::alloc(&driver, max_rows * SLOTS * 4).unwrap();
    let wts_p = DeviceBuffer::alloc(&driver, max_rows * SLOTS * 4).unwrap();
    let cnt = DeviceBuffer::alloc(&driver, router_gemv::CNT_MAX * 4).unwrap();
    cnt.upload(0, &vec![0u8; router_gemv::CNT_MAX * 4]).unwrap();

    let run_triton = |w: &DeviceBuffer<'_>,
                      pick: &DeviceBuffer<'_>,
                      wts: &DeviceBuffer<'_>,
                      rows: usize| {
        let (l, kc) = tri_norm::rowmm_gate(
            &tri,
            x.ptr(),
            D,
            w.ptr(),
            gl_t.ptr(),
            rows,
            D,
            EXPERTS,
        );
        set.run(&stream, &l.name, l.grid, &l.args, &l.consts)
            .unwrap_or_else(|e| panic!("{}: {e:?}", l.name));
        let l = tri_norm::route(
            &tri,
            gl_t.ptr(),
            kc,
            b.ptr(),
            TOPK,
            SCALE,
            SHARED,
            pick.ptr(),
            wts.ptr(),
            rows,
            EXPERTS,
            SLOTS,
        );
        set.run(&stream, &l.name, l.grid, &l.args, &l.consts)
            .unwrap_or_else(|e| panic!("{}: {e:?}", l.name));
    };

    let rows_list = [1usize, 2, 3, 4, 4, 4, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
    let mut total_rows = 0usize;
    let mut batches = 0usize;
    let mut diffs_orig_slots = 0usize;
    let mut diffs_orig_rows = 0usize;
    let mut max_w_orig = 0.0f32;
    let mut diffs_bf16_slots = 0usize;
    let mut diffs_bf16_rows = 0usize;
    let mut max_w_bf16 = 0.0f32;
    let mut host_gemv_max = 0.0f32;
    let mut host_pick_slots = 0usize;
    let mut host_wts_max = 0.0f32;
    let mut first_diff: Option<String> = None;
    let mut prune_checked = 0usize;
    let mut prune_pick_slots = 0usize;
    let mut prune_wts_max = 0.0f32;
    let mut shared_bad = 0usize;

    for &layer in &layers {
        let (gate_fp16, bias) = match (&cache, &cache_ix) {
            (Some(p), Some(ix)) => read_real_gate(Path::new(p), ix, layer),
            _ => synthetic_gate(&mut rng),
        };
        assert_eq!(gate_fp16.len(), EXPERTS * D * 2);
        assert_eq!(bias.len(), EXPERTS);
        let gate_bf16 = named::f16_to_bf16_bytes(&gate_fp16);
        let gate_bf16_fp16 = bf16_to_f16_bytes(&gate_bf16);
        w_orig.upload(0, &gate_fp16).unwrap();
        w_bf16.upload(0, &gate_bf16).unwrap();
        w_bf16_as_f16.upload(0, &gate_bf16_fp16).unwrap();
        b.upload(0, &bytes_of_f32(&bias)).unwrap();

        for (bi, &rows) in rows_list.iter().enumerate() {
            let xb = random_bf16_rows(&mut rng, rows);
            x.upload(0, &xb).unwrap();
            run_triton(&w_orig, &pick_t, &wts_t, rows);
            run_triton(&w_bf16_as_f16, &pick_t2, &wts_t2, rows);
            router_gemv::route(
                &kernels,
                &stream,
                x.ptr(),
                D,
                w_bf16.ptr(),
                b.ptr(),
                pick_g.ptr(),
                wts_g.ptr(),
                gl_g.ptr(),
                cnt.ptr(),
                rows,
                EXPERTS,
                TOPK,
                SLOTS,
                SCALE,
                false,
                Prune::default(),
                0.0,
            )
            .unwrap();
            stream.synchronize().unwrap();
            let mut pt = vec![0u8; rows * SLOTS * 4];
            let mut wt = vec![0u8; rows * SLOTS * 4];
            let mut pt2 = vec![0u8; rows * SLOTS * 4];
            let mut wt2 = vec![0u8; rows * SLOTS * 4];
            let mut pg = vec![0u8; rows * SLOTS * 4];
            let mut wg = vec![0u8; rows * SLOTS * 4];
            pick_t.download(0, &mut pt).unwrap();
            wts_t.download(0, &mut wt).unwrap();
            pick_t2.download(0, &mut pt2).unwrap();
            wts_t2.download(0, &mut wt2).unwrap();
            pick_g.download(0, &mut pg).unwrap();
            wts_g.download(0, &mut wg).unwrap();
            let (pt, wt, pt2, wt2, pg, wg) = (
                i32s(&pt),
                f32s(&wt),
                i32s(&pt2),
                f32s(&wt2),
                i32s(&pg),
                f32s(&wg),
            );
            let (s0, r0, w0) = compare(&pt, &wt, &pg, &wg, rows);
            diffs_orig_slots += s0;
            diffs_orig_rows += r0;
            max_w_orig = max_w_orig.max(w0);
            let (s1, r1, w1) = compare(&pt2, &wt2, &pg, &wg, rows);
            diffs_bf16_slots += s1;
            diffs_bf16_rows += r1;
            max_w_bf16 = max_w_bf16.max(w1);
            if first_diff.is_none() && (s0 > 0 || s1 > 0) {
                let mut msg = format!(
                    "layer {layer} rows={rows}: orig fp16 diffs slots={s0} rows={r0}; bf16 gate diffs slots={s1} rows={r1}\n"
                );
                for r in 0..rows.min(4) {
                    msg.push_str(&format!(
                        "  row {r}: triton_orig pick {:?} wts {:?}\n           triton_bf16 pick {:?} wts {:?}\n           gemv pick {:?} wts {:?}\n",
                        &pt[r * SLOTS..(r + 1) * SLOTS],
                        &wt[r * SLOTS..(r + 1) * SLOTS],
                        &pt2[r * SLOTS..(r + 1) * SLOTS],
                        &wt2[r * SLOTS..(r + 1) * SLOTS],
                        &pg[r * SLOTS..(r + 1) * SLOTS],
                        &wg[r * SLOTS..(r + 1) * SLOTS],
                    ));
                }
                first_diff = Some(msg);
            }
            total_rows += rows;
            batches += 1;

            // Host reference of the gemv kernel: exact GEMV logits and the selection rule (a few batches).
            if bi == 3 || bi == 16 {
                let mut gl = vec![0u8; rows * EXPERTS * 4];
                gl_g.download(0, &mut gl).unwrap();
                let gl = f32s(&gl);
                let want = host_gemv(&xb, &gate_bf16, rows, EXPERTS);
                for (a, b) in gl.iter().zip(&want) {
                    host_gemv_max = host_gemv_max.max((a - b).abs());
                }
                let mut p_host = vec![0i32; rows * SLOTS];
                let mut w_host = vec![0.0f32; rows * SLOTS];
                router_gemv::route_host(
                    &gl,
                    &bias,
                    rows,
                    EXPERTS,
                    TOPK,
                    SLOTS,
                    SCALE,
                    0.0,
                    false,
                    &Prune::default(),
                    &mut p_host,
                    &mut w_host,
                );
                let (s, _, w) = compare(&p_host, &w_host, &pg, &wg, rows);
                host_pick_slots += s;
                host_wts_max = host_wts_max.max(w);
            }
        }

        // The prune path: topp 0.85, min_k 3, scale 1.5, drop = Et (385), kit rounding after the prune.
        if layer == layers[0] {
            let rows = 4usize;
            let xb = random_bf16_rows(&mut rng, rows);
            x.upload(0, &xb).unwrap();
            let prune = Prune {
                min_w: 0.0,
                topp: 0.85,
                scale: SCALE,
                min_k: 3,
                orig: 0,
                drop: (EXPERTS + 1) as i32,
                dup: 0,
                on: 1,
            };
            router_gemv::route(
                &kernels,
                &stream,
                x.ptr(),
                D,
                w_bf16.ptr(),
                b.ptr(),
                pick_p.ptr(),
                wts_p.ptr(),
                gl_g.ptr(),
                cnt.ptr(),
                rows,
                EXPERTS,
                TOPK,
                SLOTS,
                SCALE,
                true,
                prune,
                0.0,
            )
            .unwrap();
            stream.synchronize().unwrap();
            let mut gl = vec![0u8; rows * EXPERTS * 4];
            let mut pg = vec![0u8; rows * SLOTS * 4];
            let mut wg = vec![0u8; rows * SLOTS * 4];
            gl_g.download(0, &mut gl).unwrap();
            pick_p.download(0, &mut pg).unwrap();
            wts_p.download(0, &mut wg).unwrap();
            let gl = f32s(&gl);
            let pg = i32s(&pg);
            let wg = f32s(&wg);
            let mut p_host = vec![0i32; rows * SLOTS];
            let mut w_host = vec![0.0f32; rows * SLOTS];
            router_gemv::route_host(
                &gl,
                &bias,
                rows,
                EXPERTS,
                TOPK,
                SLOTS,
                SCALE,
                0.0,
                true,
                &prune,
                &mut p_host,
                &mut w_host,
            );
            let (s, _, w) = compare(&p_host, &w_host, &pg, &wg, rows);
            prune_pick_slots += s;
            prune_wts_max = prune_wts_max.max(w);
            prune_checked += rows;
            for r in 0..rows {
                if pg[r * SLOTS + TOPK] != SHARED as i32 || wg[r * SLOTS + TOPK] != 1.0 {
                    shared_bad += 1;
                }
            }
        }
    }

    // The wide gemv kernel (rows > 16): the kit has no `_rowmm` for 384 experts, so compare with the host reference.
    let mut wide_logits_max = 0.0f32;
    let mut wide_pick_slots = 0usize;
    {
        let (gate_fp16, bias) = match (&cache, &cache_ix) {
            (Some(p), Some(ix)) => read_real_gate(Path::new(p), ix, 0),
            _ => synthetic_gate(&mut rng),
        };
        let gate_bf16 = named::f16_to_bf16_bytes(&gate_fp16);
        w_bf16.upload(0, &gate_bf16).unwrap();
        b.upload(0, &bytes_of_f32(&bias)).unwrap();
        for rows in [17usize, 20] {
            let xb = random_bf16_rows(&mut rng, rows);
            x.upload(0, &xb).unwrap();
            router_gemv::route(
                &kernels,
                &stream,
                x.ptr(),
                D,
                w_bf16.ptr(),
                b.ptr(),
                pick_g.ptr(),
                wts_g.ptr(),
                gl_g.ptr(),
                cnt.ptr(),
                rows,
                EXPERTS,
                TOPK,
                SLOTS,
                SCALE,
                false,
                Prune::default(),
                0.0,
            )
            .unwrap();
            stream.synchronize().unwrap();
            let mut gl = vec![0u8; rows * EXPERTS * 4];
            let mut pg = vec![0u8; rows * SLOTS * 4];
            let mut wg = vec![0u8; rows * SLOTS * 4];
            gl_g.download(0, &mut gl).unwrap();
            pick_g.download(0, &mut pg).unwrap();
            wts_g.download(0, &mut wg).unwrap();
            let gl = f32s(&gl);
            let pg = i32s(&pg);
            let wg = f32s(&wg);
            let want = host_gemv(&xb, &gate_bf16, rows, EXPERTS);
            for (a, b) in gl.iter().zip(&want) {
                wide_logits_max = wide_logits_max.max((a - b).abs());
            }
            let mut p_host = vec![0i32; rows * SLOTS];
            let mut w_host = vec![0.0f32; rows * SLOTS];
            router_gemv::route_host(
                &gl,
                &bias,
                rows,
                EXPERTS,
                TOPK,
                SLOTS,
                SCALE,
                0.0,
                false,
                &Prune::default(),
                &mut p_host,
                &mut w_host,
            );
            let (s, _, _) = compare(&p_host, &w_host, &pg, &wg, rows);
            wide_pick_slots += s;
        }
    }

    println!(
        "router parity: {total_rows} rows, {batches} batches, {} layers (kit {kit}, cache {})",
        layers.len(),
        cache.as_deref().unwrap_or("synthetic")
    );
    println!(
        "  gemv vs triton (stored fp16 gate): pick slot diffs {diffs_orig_slots} in {diffs_orig_rows} rows, max |wts diff| {max_w_orig:e}"
    );
    println!(
        "  gemv vs triton (bf16-rounded gate as fp16): pick slot diffs {diffs_bf16_slots} in {diffs_bf16_rows} rows, max |wts diff| {max_w_bf16:e}"
    );
    println!(
        "  gemv vs host reference: GEMV logit max abs diff {host_gemv_max:e}, pick slot diffs {host_pick_slots}, max |wts diff| {host_wts_max:e}"
    );
    println!(
        "  prune (topp 0.85, min_k 3, kit after): {prune_checked} rows, pick slot diffs {prune_pick_slots}, max |wts diff| {prune_wts_max:e}, shared slot bad {shared_bad}"
    );
    println!(
        "  wide kernel (rows 17, 20): GEMV logit max abs diff {wide_logits_max:e}, pick slot diffs {wide_pick_slots}"
    );
    if let Some(d) = &first_diff {
        println!("first differing batch:\n{d}");
    }
    assert_eq!(
        host_gemv_max, 0.0,
        "the narrow gemv kernel's logits differ from the host FMA chain"
    );
    assert_eq!(
        wide_logits_max, 0.0,
        "the wide gemv kernel's logits differ from the host FMA chain"
    );
    assert_eq!(host_pick_slots, 0, "the gemv selection differs from the host reference");
    assert_eq!(wide_pick_slots, 0, "the wide gemv selection differs from the host reference");
    assert_eq!(prune_pick_slots, 0, "the pruned selection differs from the host reference");
    assert_eq!(shared_bad, 0, "the shared expert slot was pruned or moved");
}
