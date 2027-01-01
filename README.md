# ds41-rust — TensorFold DeepSeek-V4.1 engine in Rust

Rust port of the TensorFold DeepSeek-V4.1-Flash engine (EXL3 mul1 weights, TP=2 on two
DGX Spark GB10 nodes). Behavior, wire format and environment knobs follow the Zig engine
(`ref/` holds the reference Zig sources).

Status: runs on a two-node DGX Spark GB10 cluster — rank 0 `serve`, rank 1 `follow` — answers
OpenAI-compatible `/v1/chat/completions` (streaming and non-streaming) and passes the
`bench-real-prefill.sh` prefill/decode benchmark of the
[llm-bench](https://github.com/Grigory-Rylov/llm-bench) repo.

Not in this build (refused with a named error, not a silent panic):
world 4 / 2D split, RDMA gather rings, `TF_DS_WAVES`, neighbor RDMA.

## Speed

`bench-parallel-decode.py` (40k/200k prompt, 512 generated, PRUNS=2, wave admission on,
pool 2M tokens, 64 GiB prompt cache), Rust vs Zig on the same bench:

| workload | Rust | Zig |
|---|---|---|
| 40k C=4: system / decode / ITL p50 / TTFT p50 | **25.7 / 111.1 / 36.1 ms / 60.7 s** | 9.9 / 74.0 / 59.1 ms / 182 s |
| 40k C=4 PRUNS=1 | 25.7 / 111.1 / 36.1 ms / 60.7 s | 17.7 / 114.4 / 39.3 ms / 60.1 s |
| 200k C=4: system / decode / ITL p50 / TTFT p50 | **6.1 / 186.6 / 23.3 ms / 325 s** | 5.2 / 110.0 / 39.1 ms / 376 s |
| 200k C=2 | **6.0 / 86.4 / 24.5 ms / 157 s** | 4.5 / 57.6 / 38.7 ms / 180 s |
| 40k C=1 | 20.1 / 49.6 / 20.1 ms / 15.1 s | — |

Pure decode (no prefill interference): Rust ~34 ms/token, Zig ~42 ms/token — the Rust decode
round does not grow with context (40k: 47.3 ms/round, 200k: 40.3 ms/round; MoE is 57% of the
round). The bench ITL gap without wave admission was prefill interference: Rust admitted
requests early and their blocking prompt passes stalled the decode rounds; `TF_DS_WAVE_ADMIT=1`
admits a batch only while the engine is idle and delivers its first tokens after its prefills.

`bench-real-prefill.sh` (40k prefill, cold, graphs + L2 prefetch + 64 GiB prompt cache):

| engine | prefill tok/s | TTFT |
|---|---|---|
| Rust | **2638.1** | **15.04 s** |
| Zig | 2531 engine / 2611.5 client | 15.17 s |

Code bench (40k tokens from this repo's own `crates/**/*.rs`):

| engine | corpus | prefill tok/s | decode tok/s | TTFT | MTP |
|---|---|---|---|---|---|
| Rust | code | **2671.1** | **95.7** | **15.0 s** | 80.4% |
| Zig | code | 2589.2 | 91.5 | 15.45 s | 77.8% |
| Rust | books | **2638.9** | 55.9 (C=1) / **83.7** (C=4) | **15.0 s** | 87.8% |
| Zig | books | 2559.3 | 52.9 | 15.43 s | 55.4% |

## Quick start

```bash
cargo build --release --offline          # vendored crates
cargo test --workspace --offline         # ~1000 tests
```

The release binary is `target/release/tensorfold-native`.

1. Download the weights (see [Weights](#weights)).
2. Prepare the rank cache, the kernel kit and the Engram shards (see [Weights](#weights)).
3. Run rank 0 (`serve`) and rank 1 (`follow`):

```bash
# rank 0
TF_TP_MASTER=MASTER_HOST TF_TP_PORT=29571 TF_TP_WORLD=2 TF_TP_RANK=0 \
TF_DS_RANK_CACHE=DATA/rank-cache TF_DS_KIT=DATA/kit \
TF_DS_ENGRAM=DATA/engram-r0 TF_DS_TOKEN_MAP=MODEL/engram/dsv41_token_map.json \
TF_DS_WAVE_ADMIT=1 \
tensorfold-native serve MODEL --host 0.0.0.0 --port 8889 --name DeepSeek-V4.1-Flash-1214 \
  --context 524288 --max-tokens 65536 --temperature 1.0 --top-p 0.95 --top-k 20 \
  --parallel 4 --prompt-cache-gib 64

# rank 1
TF_TP_MASTER=MASTER_HOST TF_TP_PORT=29571 TF_TP_WORLD=2 TF_TP_RANK=1 \
TF_DS_RANK_CACHE=DATA/rank-cache TF_DS_KIT=DATA/kit \
TF_DS_ENGRAM=DATA/engram-r1 \
tensorfold-native follow MODEL DATA/kit --context 524288 --pool 2097152 --streams 4
```

NCCL needs `LD_LIBRARY_PATH` with the NCCL and CUDA libraries and
`NCCL_SOCKET_IFNAME`, `NCCL_IB_HCA`, `NCCL_IB_GID_INDEX`, `NCCL_PROTO`, ... for RoCE.

`scripts/ds41-switch.sh` does the whole switch on the Sparks: stops Zig on :8888, starts the
Rust engine on :8889, runs the smoke test and the bench, stops Rust and **always** restores Zig
(EXIT/INT/TERM trap, watchdog, waits for the Rust process to exit and SIGKILLs it, 3 start
attempts). `scripts/RUN-ON-SPARKS.md` — how an agent that does not run on the engine host drives
the switch.

### `serve` flags

`--host`, `--port`, `--name`, `--api-key`, `--api-key-file`, `--context`, `--max-tokens`,
`--temperature`, `--top-p`, `--top-k`, `--min-p`, `--thinking`/`--no-thinking`,
`--no-drafts`, `--parallel N` (1..32), `--keep-warm SECONDS`, `--prompt-cache-gib G`,
`--device N`.

## Weights

The engine serves the EXL3 (`mul1`, 2.9 bpw) quantization of DeepSeek-V4.1-Flash-1214:

| what | Hugging Face repo | notes |
|---|---|---|
| EXL3 checkpoint | [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw) | the served weights (EXL3 1.7.1, `mul1` codebook, 2.92 bpw) |
| EXL3 checkpoint (derisked) | [`Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw`](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1214-DERISKED-EXL3-v3-2.9bpw) | isolated caches variant |
| Engram tables (shards 47–48) | [`deepseek-ai/DeepSeek-V4.1-Flash-1214`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214) | unquantized FP8 Engram embeddings, kept external (~189 GiB) |

### Download

```bash
pip install -U huggingface_hub

# the EXL3 checkpoint
hf download Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw \
  --local-dir ~/models/hf/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw

# Engram shards 47 and 48 of the base model (the EXL3 checkpoint skips them)
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 \
  --include model-00047-of-00048.safetensors \
  --include model-00048-of-00048.safetensors \
  --include model.safetensors.index.json --include config.json \
  --local-dir ~/models/hf/DeepSeek-V4.1-Flash-1214
```

### Prepare

1. **Rank cache** (per rank, `TFDSRK01`): the checkpoint's weights split for this rank of the
   world.

```bash
tensorfold-native prepare MODEL --out DATA/rank-cache --rank 0 --world 2
tensorfold-native prepare MODEL --out DATA/rank-cache --rank 1 --world 2
```

2. **Kernel kit** (cubins, `aot/`, rope tables, vision, grammar) built from the Zig kit
   directory:

```bash
tensorfold-native prepare MODEL --out DATA --rank 0 --world 2 --kit SRC_KIT
```

3. **Engram shards** (per rank, `engram-l<layer>-r<rank>of<world>.bin`, one 264-byte record per
   row: 256 FP8 values then 8 E8M0 scales, rows `[lo, hi)` of the table):

```bash
tensorfold-native pack-engram BASE_MODEL --out DATA/engram-r0 --rank 0 --world 2
tensorfold-native pack-engram BASE_MODEL --out DATA/engram-r1 --rank 1 --world 2
```

`BASE_MODEL` is the base-model directory with the Engram shards 47–48 and its
`model.safetensors.index.json`. The packed shards are the same files Zig reads
(`engram-l<layer>-r<rank>of<world>.bin`); a directory with only the release `*.safetensors`
still works (the old two-pread path).

4. **Token map**: `MODEL/engram/dsv41_token_map.json` (ships with the checkpoint).

## Live analytics (`/stats`, `/metrics`)

`GET /stats` (dashboard on) carries an `"engine"` object next to the existing fields:

```json
"engine": {
  "rounds": 334, "rows": 2260, "rows_per_round": 6.767,
  "forward_ms": 17034.0, "send_ms": 1.2, "logits_ms": 0.4, "sample_ms": 0.3,
  "draft_passes": 310, "draft_streams_per_pass": 3.7, "draft_pass_ms": 1888.0,
  "prefills": 4, "prefill_ms": 60000.0,
  "phase_rounds": 334,
  "phases": {"moe": 10900.0, "attn": 4200.0, "m_rt": 850.0, "...": 0.0},
  "prefill_phase_rounds": 4,
  "prefill_phases": {"moe": 12000.0, "engram": 3400.0, "...": 0.0}
}
```

- `/stats` is on by default (`TENSORFOLD_DASHBOARD=0` hides it); `TF_DS_STATS=off` makes the engine object empty.
- Counters (`rounds`, `rows`, `draft_passes`, `draft_streams`, `prefills`) are always on.
- Timing sums (`forward_ms` …) are wall/synced only under `TF_DS_PROFILE=1`.
- `phases` / `prefill_phases` appear when `TF_DS_STATS=phases` (or `TF_DS_PROFILE=2`): the CUDA-event
  phase timer, ms summed over the run by phase (`round_plan::PHASES`: start, embed, engram, mix_attn,
  attn, gather_a, mix_ffn, moe, gather_m, post, head, a_in, a_q, a_idx, a_core, a_woa, a_x, m_rt,
  m_gu, m_x) — eager rounds, graphs off.
- `GET /metrics` adds the matching gauges: `tensorfold:dsv41_rounds_total`, `dsv41_rows_total`,
  `dsv41_rows_per_round`, `dsv41_forward_ms_per_round`, `dsv41_draft_pass_ms`,
  `dsv41_draft_streams_per_pass`, `dsv41_prefills_total`, `dsv41_prefill_ms_per_call`,
  `dsv41_round_phase_ms{phase="moe"}`, `dsv41_prefill_phase_ms{phase="engram"}`.

## Scripts

- `scripts/ds41-switch.sh` — stops Zig on :8888, starts the Rust engine on :8889, runs the smoke
  test and the bench, stops Rust and **always** restores Zig (EXIT/INT/TERM trap, watchdog,
  waits for the Rust process to exit and SIGKILLs it, 3 start attempts).
  Knobs: `MODE=prefill|8k|parallel`, `GRAPHS`, `PREFETCH`, `PROMPT_CACHE_GIB`, `DSPARK_WIDTH`,
  `ROUND_ROWS`, `PROFILE`, `CONCURRENCY`, `PMAX`, `PRUNS`, `DEPTHS`, `RUNS`, `DECODE_TOKENS`,
  `PASS_ROWS`, `PASS_FROM`, `PF_DENSE`, `PF_DENSE_FP8`, `GM_V2`, `GM_V3`, `FIX_K`,
  `X3LD_EPI`, `X3LD_EPI_PD`, `L2PF`, `L2PF_MB`, `L2PF_O_MB`, `L2PF_F_MB`, `L2PF_X_MB`,
  `L2PF_HEAD_MB`, `L2PF_PACE_GBPS`, `L2PF_F2`, `L2PF_ENGRAM_LATE`, `DS_L2PF_MASK`,
  `DRAFT_CHAIN`, `DRAFT_CHAIN_CUDA`, `DRAFT_GRAPHS`, `MARKOV_FULL`, `MARKOV_FP8`, `NUCLEUS`,
  `ROUTER`, `EXPERT_TOPP`, `GATHER_BF16`, `ENGRAM_DEDUP`, `WAVE_ADMIT`, `DATA_DIR`, `POOL_SIZE`,
  `WATCHDOG_SECS`, `BENCH_TIMEOUT`, `PBENCH_TIMEOUT`.
- `scripts/RUN-ON-SPARKS.md` — how an agent that does not run on the engine host drives the switch.
- `scripts/bench-8k.py` — 8k-token prefill + 512-token decode bench against `:8889`.
- `scripts/bench-zig.sh` — the same `bench-real-prefill.sh` against Zig on :8888.

## Measurements

`bench-real-prefill.sh` (DEPTHS=40000,150000,200000, RUNS=3, DECODE_TOKENS=2048, DECODE_RUNS=3,
engine timings, cold prefill), Rust with graphs + L2 prefetch + 64 GiB prompt cache:

| depth | prefill tok/s | decode tok/s | TTFT | MTP accept |
|---|---|---|---|---|
| 40k | 2278.7 | 53.2 | 17.4 s | 54.9% |
| 150k | 2216.4 | 56.9 | 66.9 s | 57.8% |
| 200k | 2180.7 | 75.5 | 90.9 s | 72.6% |

(measured on the packed per-rank Engram shards, prompt cache 64 GiB; memory: 116 GiB used /
4 GiB available per rank.)

Zig on the same bench: 2575.1 / 2313.0 tok/s prefill at 40k / 200k, 50.8 / 61.5 tok/s decode.

### After the Zig prefill ports (31.12)

`TF_DSV41_PF_DENSE=fused` (+ FP8 QMMA path, K2 10/12) and the x3gm prompt MoE (v2/v3, the served
env's `GM_V2=1`, `GM_V3=1`) are ported from the served Zig tree:

| 40k prefill (`bench-real-prefill.sh`, RUNS=1, W=5) | tok/s | TTFT |
|---|---|---|
| before (graphs, prefetch, 64 GiB cache) | 2274.6 | 17.47 s |
| + pfdense fused (`0e806cb`) | 2395.8 (+5.3%) | 16.59 s |
| + x3gm v2/v3 (`9096541`) | **2638.1** (+16.0%) | **15.04 s** |
| live Zig (`tf-83b5b7f`, same day) | 2531 engine / 2611.5 client | 15.17 s |

`bench-parallel-decode.py` (PMAX=512, PRUNS=2, W=5, PF_DENSE=fused, GM_V2=1, GM_V3=1):

| concurrency | system tok/s | decode tok/s | TTFT p50 | ITL p50/p95 | MTP |
|---|---|---|---|---|---|
| 1 | 36.6 | 54.1 | 4.5 s | 18.5 / 19.0 ms | 66% |
| 4 | 54.4 | 77.8 | 9.4 s | 50.9 / 64.4 ms | 81% |

The Rust engine now beats the live Zig engine on 40k prefill (+4.2% engine, TTFT −0.13 s) and is
within ~25% of it on C=4 decode (x3ld/x3ld_epi and the other decode features are the remaining gap).

### Decode and prefill ports (01.01)

| change | effect |
|---|---|
| `x3ld`/`x3ld_epi` decode MoE (`e451413`, `7374d32`: gu pd=1, dn pd=2) | neutral vs the Triton path (same MMA-trellis kernel family) |
| table-based L2 prefetch (`cdd45eb`: `.o/.f/.x/head` sites, F2, X_REORDER, ENGRAM_LATE, draft-pass mask) | C=4 55.5 / 80.1; `TF_DSV41_L2PF=1` default with the served budgets (12/16/11/16/16 MiB, pace 150 GB/s) |
| native gemv router + folded top-p prune (`91f7a43`, `TF_DSV41_EXPERT_TOPP=0.85`) | C=1 37.7 / 56.5, C=4 **57.3 / 81.2**; MoE −17.5%, round 51.9 → 45.7 ms; prune is the served default, gemv is used only when prune is on (Triton route is 2× cheaper in `m_rt` without it) |
| DSpark draft pass (chain, full-vocab Markov FP8, nucleus) (`062a303`, `d6f77b0`) | per-pass 3.90 vs 4.02 ms; host draft stays the default (`TF_DSV41_DRAFT_CHAIN=1` opts in) |
| `TF_DS_GRAPHS=0` default (`a0e157d`) | parity (54.8 / 77.9 vs 54.9 / 76.7) |
| Engram n-gram dedup (`97548ba`, `TF_DSV41_ENGRAM_DEDUP=1`) | prefill +2.0–2.8% on code chunks (49152 rows → 15619–18899 unique, 61–68% saved); neutral on unique book text |
| bf16 partial exchange (`f2d2c5b`, `TF_DSV41_GATHER_BF16=1`, opt-in, lossy) | prefill +1.1% books / +0.6% code, C=4 parallel +2.7% (86.0 vs 83.7) |

Code bench (`bench-real-prefill.sh` with chunks built from this repo's own `crates/**/*.rs`
by `make-code-chunks.py` in llm-bench; 40k tokens, quiet windows, zig vs rust):

| engine | corpus | prefill tok/s | decode tok/s | TTFT | MTP |
|---|---|---|---|---|---|
| Rust | code | **2671.1** | **95.7** | **15.0 s** | 80.4% |
| Zig | code | 2589.2 | 91.5 | 15.45 s | 77.8% |
| Rust | books | **2638.9** | 55.9 (C=1) / **83.7** (C=4) | **15.0 s** | 87.8% |
| Zig | books | 2559.3 | 52.9 | 15.43 s | 55.4% |

Rust is ahead of Zig on both corpora (prefill +3–5%, decode parity or better); parallel C=4 on
code: system 66.8 / decode 103.3 tok/s.

`bench-8k.py` (7974 prompt, 512 generated, k=5): prefill 2052.7 tok/s, decode 47.8 tok/s,
speculative rounds=295 drafted=396 accepted=217 (55%), 1.74 tokens/round.

`bench-parallel-decode.py` (chunk depth 10000, MAX_TOKENS=512, PRUNS=2), after the server stopped
serializing requests (Engine::complete is `&self`, metrics behind a mutex):

| concurrency | system tok/s | decode tok/s | per-user | TTFT p50/p95 | ITL p50/p95 | MTP |
|---|---|---|---|---|---|---|
| 1 | 35.5 | 53.5 | 35.6 | 4.9 / 4.9 s | 18.7 / 19.4 ms | 67% |
| 4 | 53.5 | 77.2 | 14.2 | 9.9 / 18.0 s | 50.9 / 66.1 ms | 76% |

(eff C4 = 0.38; memory 116 GiB used / 4 GiB available per rank; earlier rows with prompt cache 8 GiB
were 34.7/52.4 and 51.9/73.8 — the packed Engram shards + 64 GiB prompt cache give +9% decode
at both depths, prefill unchanged.)

Before the fix the connection held the server mutex for the whole request: C=4 system 47.0 tok/s
(eff 0.27), TTFT p50 121.7 s. `TF_DS_PROFILE=1` shows where the step time goes (C=4): round forward
54.6 ms/round (31.9 ms at C=1, 2.4 -> 7.4 rows/round), draft pass 6.3 ms, send/logits/sample
< 0.2 ms/round, prefill 4030 ms/request at C=4 (2602 ms at C=1, shared with decode rounds).
The forward is the wall and is sublinear in rows: the trellis decode is ALU-bound, not the queue.

`TF_DS_PROFILE=2` (PhaseTimer CUDA events, eager rounds — graphs off) splits the round and the
prefill by phase (C=1 / C=4, ms over the run, % of the round):

| phase | C=1 ms (%) | C=4 ms (%) |
|---|---|---|
| moe (trellis experts, p2b) | 8005 (44%) | 21991 (62%) |
| attention family (attn + a_* + gather_a) | 6785 (38%) | 9104 (26%) |
| gather_m (NCCL all-gather after MoE) | 978 (5%) | 1528 (4%) |
| engram | 856 (5%) | 1090 (3%) |
| head | 605 (3%) | 803 (2%) |
| mix_ffn / mix_attn / post | 1357 (8%) | 1848 (5%) |

Prefill has the same shape (moe 48%, attn ~19%). The MoE/p2b trellis decode dominates and grows
with concurrency; `gather_a + gather_m` (NCCL all-gather) is 9-12% of the round. `NCCL_PROTO`
sweep on 2 ranks: Simple 51.9 system tok/s at C=4, LL128 51.2 (parity), LL 46.0 (worse) —
`Simple` stays the default (`PROTO`/`ALGO` knobs in the switch script).

`TF_EXL3_DECODE=old` (the six-launch path with `grouped_kernel<2, 8, 4, 1, 2, 10>` + epilogues,
the same kernel family Zig carries) is bit-identical to fused (greedy response byte-identical) but
slower: C=1 system 33.7 vs 34.7 tok/s, ITL 20.0 vs 19.1 ms; C=4 system 50.6 vs 51.9, ITL 58.7 vs
57.4 ms. Fused stays the default.

Same bench (`bench-parallel-decode.py`, chunk 10000, MAX_TOKENS=512, PRUNS=2) on the freshly
restored Zig stack (:8888): C=1 system 17.9 / decode 29.7 tok/s / ITL 33.6 ms; C=4 system 26.2-31.5
/ decode 76.3-77.2 / ITL 51.7-61.4 ms (two runs, second warmer). The earlier 79.2 tok/s Zig figure
was a warm-stack measurement; on the same cold-stack protocol Rust is ahead at C=1 (35.5 system /
54.6 decode / ITL 18.3) and at C=4 on system TPS (52.5 vs 31.5), decode comparable (74.7 vs 76.3).

`TF_DS_ENGRAM_AIO=1` + `TF_DS_HC_SIDE=1` (now defaults; set `0` to disable): C=1 system 34.7 ->
35.5 (+2.3%), decode 52.4 -> 54.6 (+4.2%), ITL 19.1 -> 18.3 ms, MTP 64% -> 67%; C=4 system
51.9 -> 52.5 (+1.2%), decode 73.8 -> 74.7, ITL 57.4 -> 56.5 ms.

Other knob experiments (C=1 / C=4, same bench):

- `TF_DS_FIX_K` (force the draft depth k): fixed k loses to the adaptive depth rule on both levels —
  C=1 k=3/4/5: system 33.2/31.5/30.0, MTP 34/27/22% vs 35.5 / 67% default; C=4 k=2/3: 49.9/48.5
  vs 52.5. The adaptive allocator stays.
- `NCCL_GRAPH_MIXING_SUPPORT=0` (`NCCL_MIX=0`): parity (C=4 ITL 55.0 vs 56.5 ms, system 52.4 vs
  52.5) — the in-graph all-gather is not on the critical path. Default unchanged.
- Chunked prefill (`FILL_CHUNKS=2 FILL_FIRST=5 FILL_MANY=1 FILL_ROUNDS=7`): C=4 TTFT p50 10.5 s ->
  5.3 s and per-user 13.6 -> 14.5 tok/s, but decode 74.7 -> 69.9 and ITL 56.5 -> 59.3 ms; system
  TPS unchanged (52.5). Trade-off: better median TTFT for short interactive requests, worse decode
  throughput. Default stays one-shot prefill.
- MoE decode kernel ring depth (`grouped_cp_kernel`'s S, rebuilt `experts_cb2.cu` with S=2/S=4
  cubins, `TF_EXL3_CB_CUBIN` + `TF_EXL3_DECODE_STAGES`): parity with S=3 on both levels
  (S=2: C=1 35.4/54.1, C=4 52.5/74.9; S=4: C=1 35.9/55.1, C=4 52.4/74.9 vs S=3 35.5/54.6 and
  52.5/74.7). The ring depth is not the limit; S=3 stays. (Rebuilt cubins are bit-identical in
  SASS to the kit's; the variant knobs remain for future kernel experiments.)
- DSpark block width (`TF_DSV41_DSPARK_WIDTH`, default **3**): the kit was completed with the
  variants the draft pass needs for every block width (211 kernels on both ranks): `_rowmm_parts`
  N=128 RB=1..16 (BN=16 for rows 1..6, BN=8 for rows 7..16; the draft gate launches with
  rows = streams * width) and `_hc_mix_part` RB=1,2,3,4,8. Sweep (parallel bench, max_tokens 512):

  | width | C=1 system/decode, ITL, MTP | C=4 system/decode, ITL, MTP |
  |---|---|---|
  | 5 (checkpoint) | 35.4 / 53.5, 18.7 ms, 65% | 52.4 / 74.3, 54.1 ms, 79% |
  | **3** | **37.8 / 58.9, 17.0 ms, 71%** | **52.7 / 75.2, 54.0 ms, 80%** |
  | 4 | 36.1 / 54.8, 18.3 ms, 66% | 52.5 / 74.4, 57.0 ms, 78% |
  | 2 | 22.9 / 34.1, 29.4 ms, 74% | 31.8 / 68.1, 60.6 ms, 80% |

  Width 3 wins on both levels (+7% system, +10% decode at C=1; +1% decode at C=4) — the default;
  `TF_DSV41_DSPARK_WIDTH=0` serves the same default, `1..=dspark_block` overrides.

### Wave admission (01.01)

`TF_DS_WAVE_ADMIT=1` (default in `scripts/ds41-switch.sh`, code default off): a batch is admitted
only while the engine is idle and its first tokens are delivered after its prefills, so decode
rounds never stall behind another request's prompt pass. 40k C=4 PRUNS=2: decode 41.1 -> 111.1
tok/s, ITL 79.3 -> 36.1 ms, TTFT 23.1 -> 60.7 s, system unchanged (25.7). 200k C=4: decode 25.4 ->
186.6 tok/s, ITL 178.2 -> 23.3 ms, TTFT 246 -> 325 s. C=1 unchanged (TTFT 15.1 s).

## Known limitations

- **AOT kit variant coverage.** The Triton kernel variants come from the kit (`aot.json`);
  the Triton sources live in bertholomus/TensorFold branch `deepseek-v41-tp2`
  (`src/tensorfold/families/deepseek_v41/cuda/kernels.py`), not in this repo. A launch shape
  the kit did not capture fails with `no captured Triton variant of <kernel> for this launch`.
  The kit now covers `_rowmm_parts` N=128/384 RB=1..16, `_rowmm2r` RB=3..16, `_hc_mix_part`
  RB=1,2,3,4,8 and `_hc_mix_pf` RB=1..8.
- **Tool calls are parsed natively.** With `tools` in the request the engine renders them into
  the prompt and parses DSML replies with `tf-tools`: `message.tool_calls`
  (`{id, type: "function", function: {name, arguments}}`), `finish_reason: "tool_calls"`, and
  streamed `delta.tool_calls` deltas (name, then argument fragments); DSML markup does not
  reach `content`. Verified on the live engine (non-stream and stream). `parallel_tool_calls`
  (`single_tool_call`) is not enforced yet.
- **Prompt cache** is host-side and budgeted by `--prompt-cache-gib` (64 GiB, as Zig);
  no disk tier is wired (`--learn`/`--prompt-cache-disk` from Zig are not exposed by the CLI).
- **Images (lane vision).** The ViT tower runs in-process on rank 0 (no Python vision server;
  Pillow is spawned only for non-PNG formats). `image_url` parts must be `data:...;base64` URLs;
  each image's placeholder token expands to its prepared span, and the prompt cache keys each
  image's span by its payload digest. The kit needs `vision/torch_fmha_sm120.cubin` and
  `vision/gate_bias_vl.safetensors`.
- **Graphs** are piecewise: stretches cut before each Engram layer (the round's Engram reads
  happen on the host between stretches); draft passes are captured separately.

## Environment (`EngineConfig`)

| variable | default | meaning |
|---|---|---|
| `TF_TP_WORLD` | 2 | only 2 is supported |
| `TF_TP_RANK` | 0 | 0 = serve, 1 = follow |
| `TF_TP_MASTER`, `TF_TP_PORT` | — | link bootstrap |
| `TF_DS_RANK_CACHE`, `TF_DS_KIT` | — | prepared rank cache and kernel kit |
| `TF_DS_ENGRAM`, `TF_DS_TOKEN_MAP` | — | Engram tables and token map. `TF_DS_ENGRAM` names the packed per-rank directory of this rank (`engram-<rev>-r<rank>` with `engram-l<layer>-r<rank>of<world>.bin`, the same shards Zig reads; one 264-byte record per row — 256 FP8 values then 8 E8M0 scales, rows `[lo, hi)` of the table). A directory with only the release `*.safetensors` still works (the old two-pread path). |
| `TF_DS_GRAPHS` | 1 | rounds' stretches as CUDA graphs (`=0` off) |
| `TF_DS_L2_PREFETCH` | 1 | paced L2 prefetch on its own stream (`=0` off) |
| `TF_DS_HC_SIDE` | 1 | mHC side stream (measured +1-2%; `0` disables) |
| `TF_DS_ENGRAM_AIO` | 1 | Engram reads by Linux AIO (measured +2-4%; `0` disables) |
| `TF_DS_WAVE_ADMIT` | 0 | wave admission: a batch is admitted only while the engine is idle and its first tokens are delivered after its prefills (decode rounds never stall behind another request's prompt pass; `scripts/ds41-switch.sh` sets it to 1) |
| `TF_DS_ROUND_ROWS`, `TF_DS_STREAMS`, `TF_DS_WINDOW` | 16, 4, — | round/stream/pool sizing |
| `TF_DS_ROUND_MS`, `TF_DS_FIX_K`, `TF_DS_SERVED_K` | — | draft depth and cost overrides |
| `TF_DSV41_DSPARK_WIDTH` | 0 | 0 = default width 3 (capped at the checkpoint's `dspark_block_size`); 1..=dspark_block overrides |
| `TF_DS_PROFILE` | 0 | 1 = time the backend (round forward/send/logits/sample, draft pass, prefill) and print the summary on exit; 2 = also the per-phase round/prefill timers (CUDA events, eager rounds: graphs off) |
| `TF_DS_STATS` | counters | Live analytics for `/stats` and `/metrics`: `counters` (rounds, rows, draft passes/streams, prefills), `phases` (also the round/prefill CUDA-event phase timer, eager rounds: graphs off), `off` (the engine object is empty) |
| `TENSORFOLD_DASHBOARD` | 1 | `0`/`false`/`off` hides `/stats` (404); it is on by default |
| `TF_EXL3_DECODE` | fused | `fused` = routed()'s fused decode (decode_prep + grouped_cp_kernel x2, PDL); `old` = the six-launch path (group, rot_in, grouped_kernel gate/up, gateup_epilogue, grouped_kernel down, down_combine) — same bits, measured slower (see Measurements) |

`TF_DS_GRAPHS`, `TF_DS_L2_PREFETCH`, `TF_DS_HC_SIDE` and `TF_DS_ENGRAM_AIO` are on by default.
