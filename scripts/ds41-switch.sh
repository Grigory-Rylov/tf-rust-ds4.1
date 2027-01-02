#!/usr/bin/env bash
# Switch the two Sparks (213 rank 0, 214 rank 1) from the Zig stack to the Rust engine, verify it
# answers, then stop the Rust engine and ALWAYS bring the Zig stack back.
#
# Run from a host that does NOT depend on 213:8888 (e.g. 212 where glimmer lives).
# Guarantees: every exit path (ok, error, signal, watchdog) restores Zig on :8888.
set -uo pipefail

LOG="${LOG:-/tmp/ds41-switch.log}"
: > "$LOG"
echo $$ > /tmp/ds41-switch.pid
say() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$LOG"; }

R0=g@192.168.1.213
R1=g@192.168.1.214
DATA=/home/g/ds41-rust-data
MODEL=/home/g/dsv41-2.9-exl3-v3/model
ENGRAM_BASE=/home/g/.cache/dsv41-tensorfold/engram-8108c1f4  # packed per-rank shards (as Zig): $ENGRAM_BASE-r0 / -r1
TOKEN_MAP=/home/g/dsv41-2.9-exl3-v3/engram/dsv41_token_map.json
MASTER=10.100.80.1
TP_PORT=29571
API=http://192.168.1.213:8889
ZIG_API=http://192.168.1.213:8888
BIN0=/home/g/ds41-rust/target/release/tensorfold-native
BIN1=/home/g/ds41-rust/bin/tensorfold-native
BENCH=/home/grishberg/projects/py/llm-bench/bench-real-prefill.sh
BENCH8K=/home/grishberg/projects/rust/ds41-rust/scripts/bench-8k.py
BENCHPAR=/home/grishberg/projects/py/llm-bench/bench-parallel-decode.py
MODE="${MODE:-prefill}"   # prefill = bench-real-prefill.sh, 8k = bench-8k.py, parallel = bench-parallel-decode.py
WATCHDOG_SECS="${WATCHDOG_SECS:-1500}"
BENCH_TIMEOUT="${BENCH_TIMEOUT:-900}"

PROTO="${PROTO:-Simple}"                   # NCCL_PROTO (Simple | LL | LL128)
ALGO="${ALGO:-}"                           # NCCL_ALGO (Ring | Tree | ...; empty = NCCL default)
ALGO_ENV=""; [ -n "$ALGO" ] && ALGO_ENV="NCCL_ALGO=$ALGO"
# NCCL_IB_GID_INDEX: empty = the first RoCE v2 GID of the 10.100.80.x fabric on rank 0 (the table
# shifts across reboots: index 4 after install, 3 after the 30.12 reboot); set to force one.
if [ -z "${NCCL_IB_GID_INDEX:-}" ]; then
  NCCL_IB_GID_INDEX=$(timeout 20 ssh -o BatchMode=yes "$R0" 'for i in 0 1 2 3 4 5 6 7; do
    g=$(cat /sys/class/infiniband/rocep1s0f0/ports/1/gids/$i 2>/dev/null)
    t=$(cat /sys/class/infiniband/rocep1s0f0/ports/1/gid_attrs/types/$i 2>/dev/null)
    case "$t $g" in "RoCE v2 "*:0a64:50*) echo "$i"; break;; esac
  done' 2>/dev/null | tail -1)
  NCCL_IB_GID_INDEX="${NCCL_IB_GID_INDEX:-3}"
fi
say "NCCL_IB_GID_INDEX=$NCCL_IB_GID_INDEX"
NCCL_ENV="NCCL_SOCKET_IFNAME=enp1s0f0np0 NCCL_IB_HCA=rocep1s0f0,roceP2p1s0f0 NCCL_IB_GID_INDEX=$NCCL_IB_GID_INDEX NCCL_PROTO=$PROTO $ALGO_ENV NCCL_MAX_NCHANNELS=4 NCCL_BUFFSIZE=2097152 NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0"
GRAPHS="${GRAPHS:-0}"            # TF_DS_GRAPHS (piecewise stretches cut before each Engram layer); eager measured at parity (54.8/77.9 vs 54.9/76.7), so 0
PREFETCH="${PREFETCH:-1}"        # TF_DS_L2_PREFETCH (paced L2 prefetch on its own stream)
PROMPT_CACHE_GIB="${PROMPT_CACHE_GIB:-64}"  # like zig (--prompt-cache-gib 64)
DSPARK_WIDTH="${DSPARK_WIDTH:-0}"           # TF_DSV41_DSPARK_WIDTH: 0 = default 3, 1..=5 overrides
ROUND_ROWS="${ROUND_ROWS:-}"                # TF_DS_ROUND_ROWS (16..64): a shared round's rows (4 streams x 6 = 24 -> 32)
ROUND_MS="${ROUND_MS:-}"                    # TF_DS_ROUND_MS: shared-round cost table (csv, ms per row count); overrides the built-in ROUND_MS fit
CHUNK_DEPTH="${CHUNK_DEPTH:-}"              # bench-parallel-decode --chunk-depth: prompt files <depth>-<slot>.txt (default 10000)
BENCH_TEMP="${BENCH_TEMP:-}"               # bench-parallel-decode --temperature: override target temperature per request (0 = greedy)
TEMP="${TEMP:-}"                            # serve --temperature (default 1.0); 0 = greedy target for draft-acceptance A/B
POOL_TOK="${POOL_TOK:-}"                    # engine KV pool tokens for follow --pool (default 2097152)
WAVE_ADMIT="${WAVE_ADMIT:-1}"              # TF_DS_WAVE_ADMIT (1 default): wave admission — batch prefills before first token; 0 = TTFT-priority
PROFILE="${PROFILE:-0}"                     # TF_DS_PROFILE=1: per-round forward/send/logits/sample, draft pass and prefill ms (printed on exit)
STATS="${STATS:-counters}"                  # TF_DS_STATS (off|counters|phases; default counters): live /stats engine object + /metrics gauges; phases = round/prefill phase timer (eager rounds)
DECODE="${DECODE:-fused}"                   # TF_EXL3_DECODE: fused (grouped_cp_kernel) or old (grouped_kernel + epilogues)
ENGRAM_AIO="${ENGRAM_AIO:-1}"               # TF_DS_ENGRAM_AIO: 1 = Engram reads by Linux AIO on O_DIRECT (measured +2-4%)
HC_SIDE="${HC_SIDE:-1}"                     # TF_DS_HC_SIDE: 1 = the mHC mixes' side work on a stream of its own (measured +1-2%)
FIX_K="${FIX_K:-}"                          # TF_DS_FIX_K: force the draft depth k (2..5); empty = the depth rule
DRAFT_FLOOR="${DRAFT_FLOOR:-}"              # TF_DS_DRAFT_FLOOR: minimum drafts per stream in a shared round (0 = allocator's choice)
CORPUS_DRAFT="${CORPUS_DRAFT:-}"            # TF_DS_CORPUS_DRAFT: 1 = Tundra's corpus draft (recent replies' tokens propose continuations)
ROUND_ENV=""; [ -n "$ROUND_ROWS" ] && ROUND_ENV="TF_DS_ROUND_ROWS=$ROUND_ROWS"
[ -n "$ROUND_MS" ] && ROUND_ENV="$ROUND_ENV TF_DS_ROUND_MS=$ROUND_MS"
WAVE_ENV=""; [ -n "$WAVE_ADMIT" ] && WAVE_ENV="TF_DS_WAVE_ADMIT=$WAVE_ADMIT"
PF_DENSE="${PF_DENSE:-}"                    # TF_DSV41_PF_DENSE (off|fused): fused pfdense dense prefill GEMM
PF_DENSE_FP8="${PF_DENSE_FP8:-}"            # TF_DSV41_PF_DENSE_FP8 (1 default, 0 off): the FP8 QMMA pfdense path
PF_ENV=""
[ -n "$PF_DENSE" ] && PF_ENV="$PF_ENV TF_DSV41_PF_DENSE=$PF_DENSE"
[ -n "$PF_DENSE_FP8" ] && PF_ENV="$PF_ENV TF_DSV41_PF_DENSE_FP8=$PF_DENSE_FP8"
GM_V2="${GM_V2:-}"                          # TF_DSV41_GM_V2 (0|1|split; default 1 = one): x3gm prompt MoE
GM_V3="${GM_V3:-}"                          # TF_DSV41_GM_V3 (0|1; default 1): x3gm through gm3_kernel
GM_ENV=""
[ -n "$GM_V2" ] && GM_ENV="$GM_ENV TF_DSV41_GM_V2=$GM_V2"
[ -n "$GM_V3" ] && GM_ENV="$GM_ENV TF_DSV41_GM_V3=$GM_V3"
X3LD_EPI="${X3LD_EPI:-}"                    # TF_DSV41_X3LD_EPI (0|1; default 1): x3ld with the epilogues in its tail
X3LD_EPI_PD="${X3LD_EPI_PD:-}"              # TF_DSV41_X3LD_EPI_PD (1|2; default 2): the down launch's per-warp split
X3LD_ENV=""
[ -n "$X3LD_EPI" ] && X3LD_ENV="$X3LD_ENV TF_DSV41_X3LD_EPI=$X3LD_EPI"
[ -n "$X3LD_EPI_PD" ] && X3LD_ENV="$X3LD_ENV TF_DSV41_X3LD_EPI_PD=$X3LD_EPI_PD"
PASS_ROWS="${PASS_ROWS:-}"                  # TF_DS_PASS_ROWS: a prompt segment's rows past PASS_FROM (2048 or 4096)
L2_ATTN_MB="${L2_ATTN_MB:-}"                # TF_DS_L2_ATTN_MB: the attn fork's L2 prefetch MiB (default 16)
L2_MOE_MB="${L2_MOE_MB:-}"                  # TF_DS_L2_MOE_MB: the moe fork's MiB (default 8)
L2_NEXT_MB="${L2_NEXT_MB:-}"                # TF_DS_L2_NEXT_MB: the next fork's MiB (default 16)
L2_STRETCH_END_MB="${L2_STRETCH_END_MB:-}"  # TF_DS_L2_STRETCH_END_MB: the stretch-end MiB (default 4)
L2_RATE_GBPS="${L2_RATE_GBPS:-}"            # TF_EXL3_L2_RATE_GBPS: the paced prefetch's bandwidth (default 230)
L2_DELAY_NS="${L2_DELAY_NS:-}"              # TF_EXL3_L2_DELAY_NS: the paced prefetch's start delay (default 3000)
L2_SKIP="${L2_SKIP:-}"                      # TF_DS_L2_SKIP: bitmask of forks to leave out (1 attn, 2 moe, 4 next)
L2_ENV=""
[ -n "$L2_ATTN_MB" ] && L2_ENV="$L2_ENV TF_DS_L2_ATTN_MB=$L2_ATTN_MB"
[ -n "$L2_MOE_MB" ] && L2_ENV="$L2_ENV TF_DS_L2_MOE_MB=$L2_MOE_MB"
[ -n "$L2_NEXT_MB" ] && L2_ENV="$L2_ENV TF_DS_L2_NEXT_MB=$L2_NEXT_MB"
[ -n "$L2_STRETCH_END_MB" ] && L2_ENV="$L2_ENV TF_DS_L2_STRETCH_END_MB=$L2_STRETCH_END_MB"
[ -n "$L2_RATE_GBPS" ] && L2_ENV="$L2_ENV TF_EXL3_L2_RATE_GBPS=$L2_RATE_GBPS"
[ -n "$L2_DELAY_NS" ] && L2_ENV="$L2_ENV TF_EXL3_L2_DELAY_NS=$L2_DELAY_NS"
[ -n "$L2_SKIP" ] && L2_ENV="$L2_ENV TF_DS_L2_SKIP=$L2_SKIP"
DRAFT_CHAIN="${DRAFT_CHAIN:-}"              # TF_DSV41_DRAFT_CHAIN (0|1): the draft chain on the device (default 0 = host)
DRAFT_CHAIN_CUDA="${DRAFT_CHAIN_CUDA:-}"    # TF_DSV41_DRAFT_CHAIN_CUDA (0|1; default 1): native CUDA chain kernel
DRAFT_GRAPHS="${DRAFT_GRAPHS:-}"            # TF_DSV41_DRAFT_GRAPHS (0|1): graph the draft pass (default 0 = host/eager)
MARKOV_FULL="${MARKOV_FULL:-}"              # TF_DSV41_MARKOV_FULL (0|1|2; default 2): full-vocab Markov (FULL3/FULL5)
MARKOV_FP8="${MARKOV_FP8:-}"                # TF_DSV41_MARKOV_FP8 (0|1; default 0): FP8 markov weights
NUCLEUS="${NUCLEUS:-}"                      # TF_DSV41_NUCLEUS: nucleus candidate cap (default 512)
DS_DRAFT_NUC="${DS_DRAFT_NUC:-}"            # TF_DSV41_DS_DRAFT_NUC (0|1; default 1)
DRAFT_ENV=""
[ -n "$DRAFT_CHAIN" ] && DRAFT_ENV="$DRAFT_ENV TF_DSV41_DRAFT_CHAIN=$DRAFT_CHAIN"
[ -n "$DRAFT_CHAIN_CUDA" ] && DRAFT_ENV="$DRAFT_ENV TF_DSV41_DRAFT_CHAIN_CUDA=$DRAFT_CHAIN_CUDA"
[ -n "$DRAFT_GRAPHS" ] && DRAFT_ENV="$DRAFT_ENV TF_DSV41_DRAFT_GRAPHS=$DRAFT_GRAPHS"
[ -n "$MARKOV_FULL" ] && DRAFT_ENV="$DRAFT_ENV TF_DSV41_MARKOV_FULL=$MARKOV_FULL"
[ -n "$MARKOV_FP8" ] && DRAFT_ENV="$DRAFT_ENV TF_DSV41_MARKOV_FP8=$MARKOV_FP8"
[ -n "$NUCLEUS" ] && DRAFT_ENV="$DRAFT_ENV TF_DSV41_NUCLEUS=$NUCLEUS"
[ -n "$DS_DRAFT_NUC" ] && DRAFT_ENV="$DRAFT_ENV TF_DSV41_DS_DRAFT_NUC=$DS_DRAFT_NUC"
L2PF="${L2PF:-1}"                           # TF_DSV41_L2PF (0|1): table-based L2 prefetch (served env: 1; measured +1-2% C1)
L2PF_MB="${L2PF_MB:-12}"                    # TF_DSV41_L2PF_MB (base site budget MiB, default 12)
L2PF_O_MB="${L2PF_O_MB:-16}"                # TF_DSV41_L2PF_O_MB (site .o MiB, 0 = base)
L2PF_F_MB="${L2PF_F_MB:-11}"                # TF_DSV41_L2PF_F_MB (site .f MiB, 0 = base)
L2PF_X_MB="${L2PF_X_MB:-16}"                # TF_DSV41_L2PF_X_MB (site .x MiB, 0 = base)
L2PF_HEAD_MB="${L2PF_HEAD_MB:-16}"          # TF_DSV41_L2PF_HEAD_MB (head site MiB, 0 = off)
L2PF_PACE_GBPS="${L2PF_PACE_GBPS:-150}"     # TF_DSV41_L2PF_PACE_GBPS (default 150)
L2PF_CHUNK_KB="${L2PF_CHUNK_KB:-}"          # TF_DSV41_L2PF_CHUNK_KB (default 32)
L2PF_F2="${L2PF_F2:-1}"                     # TF_DSV41_L2PF_F2 (1: F2 16 K-stripe early heads)
L2PF_ENGRAM_LATE="${L2PF_ENGRAM_LATE:-1}"   # TF_DSV41_L2PF_ENGRAM_LATE (1: defer an Engram layer's .x)
DS_L2PF_MASK="${DS_L2PF_MASK:-15}"          # TF_DSV41_DS_L2PF_MASK (draft pass sites bitmask, served env 15)
L2PF_ENV=""
[ -n "$L2PF" ] && L2PF_ENV="$L2PF_ENV TF_DSV41_L2PF=$L2PF"
[ -n "$L2PF_MB" ] && L2PF_ENV="$L2PF_ENV TF_DSV41_L2PF_MB=$L2PF_MB"
[ -n "$L2PF_O_MB" ] && L2PF_ENV="$L2PF_ENV TF_DSV41_L2PF_O_MB=$L2PF_O_MB"
[ -n "$L2PF_F_MB" ] && L2PF_ENV="$L2PF_ENV TF_DSV41_L2PF_F_MB=$L2PF_F_MB"
[ -n "$L2PF_X_MB" ] && L2PF_ENV="$L2PF_ENV TF_DSV41_L2PF_X_MB=$L2PF_X_MB"
[ -n "$L2PF_HEAD_MB" ] && L2PF_ENV="$L2PF_ENV TF_DSV41_L2PF_HEAD_MB=$L2PF_HEAD_MB"
[ -n "$L2PF_PACE_GBPS" ] && L2PF_ENV="$L2PF_ENV TF_DSV41_L2PF_PACE_GBPS=$L2PF_PACE_GBPS"
[ -n "$L2PF_CHUNK_KB" ] && L2PF_ENV="$L2PF_ENV TF_DSV41_L2PF_CHUNK_KB=$L2PF_CHUNK_KB"
[ -n "$L2PF_F2" ] && L2PF_ENV="$L2PF_ENV TF_DSV41_L2PF_F2=$L2PF_F2"
[ -n "$L2PF_ENGRAM_LATE" ] && L2PF_ENV="$L2PF_ENV TF_DSV41_L2PF_ENGRAM_LATE=$L2PF_ENGRAM_LATE"
[ -n "$DS_L2PF_MASK" ] && L2PF_ENV="$L2PF_ENV TF_DSV41_DS_L2PF_MASK=$DS_L2PF_MASK"
ROUTER="${ROUTER:-auto}"                    # TF_DSV41_ROUTER (auto|gemv|triton; auto = gemv iff the prune is on, else Triton — gemv's m_rt is 2x)
EXPERT_TOPP="${EXPERT_TOPP:-0.85}"          # TF_DSV41_EXPERT_TOPP (0..1; unset/0 off): the router's folded top-p prune (served env 0.85)
ENGRAM_DEDUP="${ENGRAM_DEDUP:-1}"           # TF_DSV41_ENGRAM_DEDUP (1: dedup Engram n-gram rows; 0: read/decode every row)
GATHER_BF16="${GATHER_BF16:-0}"             # TF_DSV41_GATHER_BF16 (1: bf16 TP partial exchange, half the bytes, lossy)
DATA_DIR="${DATA_DIR:-}"                    # bench --data-dir: реальные чанки вместо дефолтного realdata (prefill-скрипт наследует env сам)
POOL_SIZE="${POOL_SIZE:-}"                  # bench-parallel-decode.py --pool-size: число слотов чанкового пула (дефолт 12)
ROUTER_ENV=""
[ -n "$ROUTER" ] && ROUTER_ENV="$ROUTER_ENV TF_DSV41_ROUTER=$ROUTER"
[ -n "$EXPERT_TOPP" ] && ROUTER_ENV="$ROUTER_ENV TF_DSV41_EXPERT_TOPP=$EXPERT_TOPP"
[ -n "$ENGRAM_DEDUP" ] && ROUTER_ENV="$ROUTER_ENV TF_DSV41_ENGRAM_DEDUP=$ENGRAM_DEDUP"
GATHER_ENV=""
[ -n "$GATHER_BF16" ] && GATHER_ENV="TF_DSV41_GATHER_BF16=$GATHER_BF16"
PASS_FROM="${PASS_FROM:-}"                  # TF_DS_PASS_FROM: positions below it take RESUME_ROWS (2048) segments
PASS_ENV=""
[ -n "$PASS_ROWS" ] && PASS_ENV="$PASS_ENV TF_DS_PASS_ROWS=$PASS_ROWS"
[ -n "$PASS_FROM" ] && PASS_ENV="$PASS_ENV TF_DS_PASS_FROM=$PASS_FROM"
FIXK_ENV=""; [ -n "$FIX_K" ] && FIXK_ENV="TF_DS_FIX_K=$FIX_K"
[ -n "$DRAFT_FLOOR" ] && FIXK_ENV="$FIXK_ENV TF_DS_DRAFT_FLOOR=$DRAFT_FLOOR"
[ -n "$CORPUS_DRAFT" ] && FIXK_ENV="$FIXK_ENV TF_DS_CORPUS_DRAFT=$CORPUS_DRAFT"
FILL_CHUNKS="${FILL_CHUNKS:-}"              # TF_FILL_CHUNKS: prefill chunks a step (0 = one go)
FILL_FIRST="${FILL_FIRST:-}"                # TF_FILL_FIRST: the first step's chunks
FILL_MANY="${FILL_MANY:-}"                  # TF_FILL_MANY: 1 = a fill step may hold several streams
FILL_ROUNDS="${FILL_ROUNDS:-}"              # TF_FILL_ROUNDS: decode rounds between a pass's steps
FILL_ENV=""
[ -n "$FILL_CHUNKS" ] && FILL_ENV="$FILL_ENV TF_FILL_CHUNKS=$FILL_CHUNKS"
[ -n "$FILL_FIRST" ] && FILL_ENV="$FILL_ENV TF_FILL_FIRST=$FILL_FIRST"
[ -n "$FILL_MANY" ] && FILL_ENV="$FILL_ENV TF_FILL_MANY=$FILL_MANY"
[ -n "$FILL_ROUNDS" ] && FILL_ENV="$FILL_ENV TF_FILL_ROUNDS=$FILL_ROUNDS"
NCCL_MIX="${NCCL_MIX:-}"                    # NCCL_GRAPH_MIXING_SUPPORT (1 default; 0 = no graph mixing kernels)
CB_CUBIN="${CB_CUBIN:-}"                    # TF_EXL3_CB_CUBIN: the experts codebook cubin in kit/cubins (default experts_cb.cubin)
DECODE_STAGES="${DECODE_STAGES:-}"          # TF_EXL3_DECODE_STAGES: grouped_cp_kernel ring stages S (default 3)
MIX_ENV=""; [ -n "$NCCL_MIX" ] && MIX_ENV="NCCL_GRAPH_MIXING_SUPPORT=$NCCL_MIX"
CUBIN_ENV=""; [ -n "$CB_CUBIN" ] && CUBIN_ENV="TF_EXL3_CB_CUBIN=$CB_CUBIN"
[ -n "$DECODE_STAGES" ] && CUBIN_ENV="$CUBIN_ENV TF_EXL3_DECODE_STAGES=$DECODE_STAGES"
PROFILE_ENV="TF_DS_PROFILE=$PROFILE TF_DS_STATS=$STATS TF_EXL3_DECODE=$DECODE TF_DS_ENGRAM_AIO=$ENGRAM_AIO TF_DS_HC_SIDE=$HC_SIDE $FIXK_ENV $FILL_ENV $MIX_ENV $CUBIN_ENV $DRAFT_ENV $L2PF_ENV $ROUTER_ENV"
COMMON_ENV="TF_TP_MASTER=$MASTER TF_TP_PORT=$TP_PORT TF_TP_WORLD=2 TF_DS_RANK_CACHE=$DATA/rank-cache TF_DS_KIT=$DATA/kit TF_DS_TOKEN_MAP=$TOKEN_MAP TF_DS_GRAPHS=$GRAPHS TF_DS_L2_PREFETCH=$PREFETCH TF_DSV41_DSPARK_WIDTH=$DSPARK_WIDTH $ROUND_ENV $WAVE_ENV $PASS_ENV $PF_ENV $GM_ENV $X3LD_ENV $L2_ENV $PROFILE_ENV $GATHER_ENV LD_LIBRARY_PATH=/home/g/ds41-rust/nccl:/usr/local/cuda/lib64 $NCCL_ENV"

RESTORED=0
# native = production engine (systemd tf-native-serve/follow on :8888); zig = the old stack.
RESTORE_ENGINE="${RESTORE_ENGINE:-native}"
zig_up() { curl -s --max-time 3 "$ZIG_API/v1/models" >/dev/null 2>&1; }

restore_engine() {
  (( RESTORED )) && return 0
  RESTORED=1
  trap '' INT TERM
  say "stopping any rust engine"
  timeout 30 ssh -o BatchMode=yes "$R0" 'pkill -f "[t]ensorfold-native serve" || true' >>"$LOG" 2>&1
  timeout 30 ssh -o BatchMode=yes "$R1" 'pkill -f "[t]ensorfold-native follow" || true' >>"$LOG" 2>&1
  # The rust engine frees ~105 GiB of unified memory on exit; wait for it (SIGKILL if stuck) so the
  # zig boot's memory check (PoolDoesNotFit) sees the freed RAM.
  for i in $(seq 1 30); do
    timeout 10 ssh -o BatchMode=yes "$R0" 'pgrep -f "[t]ensorfold-native serve" >/dev/null' || break
    sleep 1
  done
  timeout 30 ssh -o BatchMode=yes "$R0" 'pkill -9 -f "[t]ensorfold-native serve" || true' >>"$LOG" 2>&1
  timeout 30 ssh -o BatchMode=yes "$R1" 'pkill -9 -f "[t]ensorfold-native follow" || true' >>"$LOG" 2>&1
  timeout 30 ssh -o BatchMode=yes "$R0" 'rm -f /tmp/tf-native-bench.lock' >>"$LOG" 2>&1
  timeout 30 ssh -o BatchMode=yes "$R1" 'rm -f /tmp/tf-native-bench.lock' >>"$LOG" 2>&1
  if [ "$RESTORE_ENGINE" = native ]; then
    local attempt i
    for attempt in 1 2 3; do
      say "restoring the native engine: systemctl start tf-native-serve (attempt $attempt)"
      # tf-native-serve on 213 also starts the follower on 214; no separate start there.
      timeout 60 ssh -o BatchMode=yes "$R0" 'echo Ojpx55zesw | sudo -S -p "" systemctl start tf-native-serve' >>"$LOG" 2>&1
      for i in $(seq 1 60); do
        if zig_up; then
          say "NATIVE IS BACK on :8888 (attempt $attempt, after $((i * 3))s)"
          return 0
        fi
        sleep 3
      done
      say "WARN: native engine did not answer on :8888 within 3 min (attempt $attempt)"
      sleep 20
    done
    say "FATAL: NATIVE IS NOT BACK on :8888 - START IT MANUALLY: systemctl start tf-native-serve on 213 + tf-native-follow on 214"
    return 1
  fi
  local attempt i
  for attempt in 1 2 3; do
    say "restoring the zig stack: ./start.sh on 213 (attempt $attempt)"
    timeout 600 ssh -o BatchMode=yes "$R0" 'cd /home/g/dsv41-zig && ./start.sh' >>"$LOG" 2>&1
    for i in $(seq 1 60); do
      if zig_up; then
        say "ZIG IS BACK on :8888 (attempt $attempt, after $((i * 3))s)"
        return 0
      fi
      sleep 3
    done
    say "WARN: zig did not answer on :8888 within 3 min (attempt $attempt)"
    sleep 20
  done
  say "FATAL: ZIG IS NOT BACK on :8888 - START IT MANUALLY: ssh g@192.168.1.213 'cd /home/g/dsv41-zig && ./start.sh'"
  return 1
}
trap 'say "exit trap"; restore_engine' EXIT
trap 'say "signal trap"; exit 1' INT TERM

# Watchdog: whatever happens, restore zig after 25 minutes.
( sleep "$WATCHDOG_SECS"; echo "[$(date +%H:%M:%S)] WATCHDOG: ${WATCHDOG_SECS}s elapsed, restoring zig" >>"$LOG"; kill -TERM "$$" 2>/dev/null ) &
WATCHDOG=$!

fail() { say "RESULT: FAILED - $*"; exit 1; }

# 1. Prepare artifacts present on both ranks.
for r in 0 1; do
  host="$R0"; (( r )) && host="$R1"
  timeout 30 ssh -o BatchMode=yes "$host" "ls $DATA/rank-cache/rank${r}of2-*.bin >/dev/null 2>&1 && test -f $DATA/kit/aot/aot.json && test -f $DATA/kit/rope.json" \
    || fail "prepare artifacts missing on rank $r"
done
if [ -n "$CB_CUBIN" ]; then
  for r in 0 1; do
    host="$R0"; (( r )) && host="$R1"
    timeout 30 ssh -o BatchMode=yes "$host" "test -f $DATA/kit/cubins/$CB_CUBIN" \
      || fail "CB_CUBIN $CB_CUBIN is missing in $DATA/kit/cubins on rank $r"
  done
  say "CB_CUBIN $CB_CUBIN present on both ranks"
fi
say "prepare artifacts present on both ranks"

# 2. Stop the zig stack.
say "stopping the zig stack"
timeout 300 ssh -o BatchMode=yes "$R0" 'cd /home/g/dsv41-zig && ./stop.sh' >>"$LOG" 2>&1 || fail "stop.sh failed"
for i in $(seq 1 30); do
  timeout 10 ssh -o BatchMode=yes "$R0" 'ss -ltn 2>/dev/null | grep -q ":8888 "' || break
  sleep 2
done
timeout 10 ssh -o BatchMode=yes "$R0" 'ss -ltn 2>/dev/null | grep -q ":8888 "' && fail ":8888 still bound after stop.sh"
say "zig stopped, :8888 free"

# 3. Start rank 0 on 213.
# Hold the production systemd services off while the bench owns the GPUs.
say "parking the systemd native services (bench lock)"
timeout 30 ssh -o BatchMode=yes "$R0" 'touch /tmp/tf-native-bench.lock; echo Ojpx55zesw | sudo -S -p "" systemctl stop tf-native-serve' >>"$LOG" 2>&1
timeout 30 ssh -o BatchMode=yes "$R1" 'touch /tmp/tf-native-bench.lock; echo Ojpx55zesw | sudo -S -p "" systemctl stop tf-native-follow' >>"$LOG" 2>&1
say "starting rust rank 0 on 213:8889"
timeout 30 ssh -o BatchMode=yes "$R0" "{ cd $DATA && rm -f serve.log && setsid nohup env $COMMON_ENV TF_DS_ENGRAM=$ENGRAM_BASE-r0 TF_TP_RANK=0 $BIN0 serve $MODEL --host 0.0.0.0 --port 8889 --name DeepSeek-V4.1-Flash-1214 --context 524288 --max-tokens 65536 --temperature ${TEMP:-1.0} --top-p 0.95 --top-k 20 --parallel 4 --prompt-cache-gib $PROMPT_CACHE_GIB > $DATA/serve.log 2>&1 < /dev/null & } ; echo started" >>"$LOG" 2>&1

listening=0
for i in $(seq 1 120); do
  timeout 10 ssh -o BatchMode=yes "$R0" 'ss -ltn 2>/dev/null | grep -q ":29571 "' && { listening=1; break; }
  timeout 10 ssh -o BatchMode=yes "$R0" "pgrep -f '[t]ensorfold-native serve' >/dev/null" || { say "rank 0 exited before listening"; break; }
  sleep 5
done
if (( ! listening )); then
  say "serve.log:"
  timeout 20 ssh -o BatchMode=yes "$R0" "tail -40 $DATA/serve.log" | tee -a "$LOG"
  fail "rank 0 did not listen on :$TP_PORT"
fi
say "rank 0 listening on :$TP_PORT"

# 4. Start rank 1 (follow) on 214.
say "starting rust rank 1 (follow) on 214"
timeout 30 ssh -o BatchMode=yes "$R1" "{ cd $DATA && rm -f follow.log && setsid nohup env $COMMON_ENV TF_DS_ENGRAM=$ENGRAM_BASE-r1 TF_TP_RANK=1 $BIN1 follow $MODEL $DATA/kit --context 524288 --pool ${POOL_TOK:-2097152} --streams 4 > $DATA/follow.log 2>&1 < /dev/null & } ; echo started" >>"$LOG" 2>&1

# 5. Wait for the HTTP API on 213:8889.
up=0
for i in $(seq 1 120); do
  curl -s --max-time 3 "$API/v1/models" >/dev/null 2>&1 && { up=1; break; }
  timeout 10 ssh -o BatchMode=yes "$R0" "pgrep -f '[t]ensorfold-native serve' >/dev/null" || { say "rank 0 exited during startup"; break; }
  timeout 10 ssh -o BatchMode=yes "$R1" "pgrep -f '[t]ensorfold-native follow' >/dev/null" || { say "rank 1 exited during startup"; break; }
  sleep 5
done
if (( ! up )); then
  say "serve.log:"
  timeout 20 ssh -o BatchMode=yes "$R0" "tail -40 $DATA/serve.log" | tee -a "$LOG"
  say "follow.log:"
  timeout 20 ssh -o BatchMode=yes "$R1" "tail -40 $DATA/follow.log" | tee -a "$LOG"
  fail "rust engine did not come up"
fi
say "rust engine is up: $(curl -s --max-time 5 "$API/v1/models" | head -c 200)"

# 6. Smoke: "2+2=?".
say "POST /v1/chat/completions 2+2=?"
RESP=$(curl -s --max-time 300 "$API/v1/chat/completions" -H 'Content-Type: application/json' \
  -d '{"model":"DeepSeek-V4.1-Flash-1214","messages":[{"role":"user","content":"2+2=?"}],"max_tokens":256}')
say "response: $(echo "$RESP" | head -c 800)"

# 7. Bench: parallel decode sweep (MODE=parallel), 8k-context/512-token prefill+decode (MODE=8k),
# DSML tool-call smoke (MODE=smoke) or bench-real-prefill.sh (default).
if [ "$MODE" = "smoke" ]; then
  TOOLS='[{"type":"function","function":{"name":"get_weather","description":"Get the weather for a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]'
  say "POST /v1/chat/completions with tools (non-stream)"
  RESP=$(curl -s --max-time 300 "$API/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"DeepSeek-V4.1-Flash-1214\",\"messages\":[{\"role\":\"user\",\"content\":\"What is the weather in Moscow? Use the get_weather tool.\"}],\"tools\":$TOOLS,\"max_tokens\":256}")
  say "tools non-stream response: $(echo "$RESP" | head -c 2000)"
  say "POST /v1/chat/completions with tools (stream)"
  RESP=$(curl -s --max-time 300 -N "$API/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"DeepSeek-V4.1-Flash-1214\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"What is the weather in Moscow? Use the get_weather tool.\"}],\"tools\":$TOOLS,\"max_tokens\":256}")
  say "tools stream response: $(echo "$RESP" | head -c 3000)"
elif [ "$MODE" = "vision" ]; then
  # a 64x64 PNG: white background with a red disc
  PNG_B64='iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAvElEQVR4nO3ZsQ2AMAxEUSZh/6GYhIoCCYnOsR0fwf+UPv+1yXYuvk0dEB0A9QCoB0A9AOoBUA/Ae8e+W07ijWkAY3o6IwHgSE9kRAHB+rjBD0hJjzOcgPR6t8EDmFTvM/QDTK13GMYABfWjhk6AsvohQxtAcb3dAAAAAAAAAAAAAOCLBmNVJ0ClwZ7UDFBjGOrp9y70B8A8g6Ok6+t0LiMS0P6H5ll9+j1+KdUDoB4A9QCoB0A9AOotD7gAIbn0bqqdkWYAAAAASUVORK5CYII='
  say "POST /v1/chat/completions with an image_url data URL (non-stream)"
  RESP=$(curl -s --max-time 300 "$API/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"DeepSeek-V4.1-Flash-1214\",\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"What color is the shape in this image? Answer in one word.\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,$PNG_B64\"}}]}],\"max_tokens\":128}")
  say "vision non-stream response: $(echo "$RESP" | head -c 2000)"
  say "POST /v1/chat/completions with an image_url data URL (stream)"
  RESP=$(curl -s --max-time 300 -N "$API/v1/chat/completions" -H 'Content-Type: application/json' \
    -d "{\"model\":\"DeepSeek-V4.1-Flash-1214\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"What color is the shape in this image? Answer in one word.\"},{\"type\":\"image_url\",\"image_url\":{\"url\":\"data:image/png;base64,$PNG_B64\"}}]}],\"max_tokens\":128}")
  say "vision stream response: $(echo "$RESP" | head -c 3000)"
  say "serve.log vision lines:"
  timeout 20 ssh -o BatchMode=yes "$R0" "grep -a -i 'vision\|image' $DATA/serve.log | head -10" | tee -a "$LOG"
elif [ "$MODE" = "parallel" ]; then
  say "running bench-parallel-decode.py (CONCURRENCY=${CONCURRENCY:-1,2,4}, MAX_TOKENS=${PMAX:-512}, RUNS=${PRUNS:-2}${DATA_DIR:+, DATA_DIR=$DATA_DIR}${POOL_SIZE:+, POOL_SIZE=$POOL_SIZE})"
  BENCH_EXTRA=""; [ -n "$DATA_DIR" ] && BENCH_EXTRA="$BENCH_EXTRA --data-dir $DATA_DIR"
  [ -n "$POOL_SIZE" ] && BENCH_EXTRA="$BENCH_EXTRA --pool-size $POOL_SIZE"
  [ -n "$CHUNK_DEPTH" ] && BENCH_EXTRA="$BENCH_EXTRA --chunk-depth $CHUNK_DEPTH"
  [ -n "$BENCH_TEMP" ] && BENCH_EXTRA="$BENCH_EXTRA --temperature $BENCH_TEMP"
  if timeout "${PBENCH_TIMEOUT:-1500}" python3 "$BENCHPAR" -u "$API" $BENCH_EXTRA \
      --concurrency "${CONCURRENCY:-1,2,4}" --max-tokens "${PMAX:-512}" --runs "${PRUNS:-2}" >>"$LOG" 2>&1; then
    say "bench-parallel OK"
  else
    say "bench-parallel FAILED (exit $?)"
  fi
elif [ "$MODE" = "8k" ]; then
  say "running bench-8k.py (PROMPT_TOKENS=${PROMPT_TOKENS:-8000}, MAX_TOKENS=${MAX_TOKENS:-512})"
  if URL="$API" PROMPT_TOKENS="${PROMPT_TOKENS:-8000}" MAX_TOKENS="${MAX_TOKENS:-512}" \
      timeout 1800 python3 "$BENCH8K" >>"$LOG" 2>&1; then
    say "bench-8k OK"
  else
    say "bench-8k FAILED (exit $?)"
  fi
else
  say "running bench-real-prefill.sh (URL=$API, DEPTHS=${DEPTHS:-40000,150000,200000}, RUNS=${RUNS:-3}, MAX_TOKENS=${MAX_TOKENS:-16}, DECODE_PROBE=${DECODE_PROBE:-1}, DECODE_TOKENS=${DECODE_TOKENS:-2048}, DECODE_RUNS=${DECODE_RUNS:-3}, CLIENT=${CLIENT:-0}, QUIET=${QUIET:-1})"
  if URL="$API" \
      DATA_DIR="${DATA_DIR:-}" \
      DEPTHS="${DEPTHS:-40000,150000,200000}" \
      RUNS="${RUNS:-3}" \
      MAX_TOKENS="${MAX_TOKENS:-16}" \
      DECODE_PROBE="${DECODE_PROBE:-1}" \
      DECODE_TOKENS="${DECODE_TOKENS:-2048}" \
      DECODE_RUNS="${DECODE_RUNS:-3}" \
      CLIENT="${CLIENT:-0}" \
      QUIET="${QUIET:-1}" \
      timeout "$BENCH_TIMEOUT" bash "$BENCH" >>"$LOG" 2>&1; then
    say "bench-real-prefill.sh OK"
  else
    say "bench-real-prefill.sh FAILED (exit $?)"
  fi
fi

# 8. Stop the rust engine.
say "stopping the rust engine"
timeout 30 ssh -o BatchMode=yes "$R0" 'pkill -f "[t]ensorfold-native serve" || true' >>"$LOG" 2>&1
timeout 30 ssh -o BatchMode=yes "$R1" 'pkill -f "[t]ensorfold-native follow" || true' >>"$LOG" 2>&1
sleep 3

# 9. Restore the production engine and report.
kill "$WATCHDOG" 2>/dev/null
if restore_engine; then
  say "RESULT: OK (rust engine verified, $RESTORE_ENGINE restored on :8888)"
else
  say "RESULT: FAILED (engine restore failed - see above)"
  exit 1
fi
exit 0
