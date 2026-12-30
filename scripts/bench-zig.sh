#!/usr/bin/env bash
# Run bench-real-prefill.sh against the running Zig stack on :8888 (no switch, no restart).
# The bench defaults apply (DEPTHS=40000,150000,200000; RUNS=3; DECODE_TOKENS=2048; DECODE_RUNS=3).
set -uo pipefail
LOG=/tmp/ds41-bench-zig.log
: > "$LOG"
BENCH=/home/grishberg/projects/py/llm-bench/bench-real-prefill.sh
URL="${URL:-http://192.168.1.213:8888}" \
DEPTHS="${DEPTHS:-40000,150000,200000}" \
RUNS="${RUNS:-3}" \
MAX_TOKENS="${MAX_TOKENS:-16}" \
DECODE_PROBE="${DECODE_PROBE:-1}" \
DECODE_TOKENS="${DECODE_TOKENS:-2048}" \
DECODE_RUNS="${DECODE_RUNS:-3}" \
CLIENT="${CLIENT:-0}" \
QUIET="${QUIET:-1}" \
timeout "${BENCH_TIMEOUT:-2700}" bash "$BENCH" >"$LOG" 2>&1
rc=$?
cat "$LOG"
echo "RESULT: exit=$rc (log $LOG)"
