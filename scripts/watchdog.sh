#!/usr/bin/env bash
# Operational watchdog for the two-node Rust engine (rank 0 on this host, rank 1 on 214).
# Second line of defence behind the engine's own exit-on-fault: every run probes the HTTP API
# and the peer, and kills a process that is alive but not serving so the wrapper restarts it.
#   - serve alive, /health fails N times in a row -> kill serve (wrapper restarts it)
#   - serve alive, follower missing N times in a row -> kill serve (both sides restart together)
#   - serve dead, follower alive -> kill the orphan follower
#   - serve dead, wrapper dead -> start the wrapper
set -u
DATA=/home/g/ds41-rust-data
URL=http://127.0.0.1:8888/health
R1=g@192.168.1.214
MAX_FAILS=${WATCHDOG_MAX_FAILS:-3}
FAILS_FILE=$DATA/watchdog.fails
PEER_FILE=$DATA/watchdog.peer
LOG=$DATA/watchdog.log

log() { echo "$(date -Is) $*" >> "$LOG"; }

serve_pid() { pgrep -f "tensorfold-native serve" | head -1; }
follow_pid() { ssh -o BatchMode=yes -o ConnectTimeout=5 "$R1" 'pgrep -f "tensorfold-native follow" | head -1' 2>/dev/null; }

sp=$(serve_pid)
fp=$(follow_pid)

if [ -z "$sp" ]; then
  echo 0 > "$FAILS_FILE"
  echo 0 > "$PEER_FILE"
  if ! pgrep -f "native-up.sh 0" >/dev/null; then
    log "serve and wrapper gone; starting native-up.sh 0"
    nohup /home/g/ds41-rust/scripts/native-up.sh 0 >> "$DATA/serve.log" 2>&1 &
  fi
  if [ -n "$fp" ]; then
    log "orphan follower pid=$fp (serve dead); killing"
    ssh -o BatchMode=yes -o ConnectTimeout=5 "$R1" "kill -9 $fp" 2>/dev/null
  fi
  exit 0
fi

if curl -sf -m 5 "$URL" >/dev/null 2>&1; then
  echo 0 > "$FAILS_FILE"
else
  n=$(( $(cat "$FAILS_FILE" 2>/dev/null || echo 0) + 1 ))
  echo "$n" > "$FAILS_FILE"
  log "health check failed ($n/$MAX_FAILS), serve pid=$sp"
  if [ "$n" -ge "$MAX_FAILS" ]; then
    log "killing zombie serve pid=$sp"
    kill -9 "$sp" 2>/dev/null
    echo 0 > "$FAILS_FILE"
    exit 0
  fi
fi

if [ -z "$fp" ]; then
  n=$(( $(cat "$PEER_FILE" 2>/dev/null || echo 0) + 1 ))
  echo "$n" > "$PEER_FILE"
  log "follower missing ($n/$MAX_FAILS), serve pid=$sp"
  if [ "$n" -ge "$MAX_FAILS" ]; then
    log "killing serve pid=$sp (follower gone)"
    kill -9 "$sp" 2>/dev/null
    echo 0 > "$PEER_FILE"
  fi
else
  echo 0 > "$PEER_FILE"
fi
