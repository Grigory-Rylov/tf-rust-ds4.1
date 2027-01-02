#!/usr/bin/env bash
# Production starter for tensorfold-native. rank 0 (213) owns both ranks: it starts the
# follower on 214 and the serve process in the same second, because ncclCommInitRank only
# gives the peers a few seconds to meet and both spend ~27 s loading first. rank 1 (214)
# is kept for manual starts; at boot only the 213 unit runs (tf-native-follow is disabled).
set -u
RANK="$1"
R1=g@192.168.1.214
DATA=/home/g/ds41-rust-data
BIN=/home/g/ds41-rust/bin/tensorfold-native
MODEL=/home/g/dsv41-2.9-exl3-v3/model
ENGRAM=/home/g/.cache/dsv41-tensorfold/engram-8108c1f4
TOKEN_MAP=/home/g/dsv41-2.9-exl3-v3/engram/dsv41_token_map.json
[ -e /tmp/tf-native-bench.lock ] && exit 0
# The RoCE v2 GID index shifts across reboots (4 after install, 3 after the 30.12 reboot).
GID=$(for i in 0 1 2 3 4 5 6 7; do
  g=$(cat /sys/class/infiniband/rocep1s0f0/ports/1/gids/$i 2>/dev/null)
  t=$(cat /sys/class/infiniband/rocep1s0f0/ports/1/gid_attrs/types/$i 2>/dev/null)
  case "$t $g" in "RoCE v2 "*:0a64:50*) echo "$i"; break;; esac
done)
GID="${GID:-3}"
ENVV="TF_TP_MASTER=10.100.80.1 TF_TP_PORT=29571 TF_TP_WORLD=2 TF_DS_RANK_CACHE=$DATA/rank-cache TF_DS_KIT=$DATA/kit TF_DS_TOKEN_MAP=$TOKEN_MAP TF_DS_GRAPHS=0 TF_DS_L2_PREFETCH=1 TF_DSV41_DSPARK_WIDTH=5 TF_DS_WAVE_ADMIT=1 TF_DSV41_PF_DENSE=fused TF_DSV41_GM_V2=1 TF_DSV41_GM_V3=1 TF_DS_ENGRAM=$ENGRAM-r$RANK TF_TP_RANK=$RANK LD_LIBRARY_PATH=/home/g/ds41-rust/nccl:/usr/local/cuda/lib64 NCCL_SOCKET_IFNAME=enp1s0f0np0 NCCL_IB_HCA=rocep1s0f0,roceP2p1s0f0 NCCL_IB_GID_INDEX=$GID NCCL_PROTO=Simple NCCL_MAX_NCHANNELS=4 NCCL_BUFFSIZE=2097152 NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0"
# Each host owns its own rank: the follower has its own systemd unit (tf-native-follow on
# 214). Starting a second follower here would double the boot spike and earlyoom kills it.
# The engine only completes its NCCL rendezvous when spawned by sshd (every manual and
# switch-script launch), not as a direct systemd child: the unit therefore loops a
# loopback ssh so the process keeps the known-good lineage and environment.
# A clean exit (rc=0) is not a stop: the engine exits 0 on a bounded teardown too, and the wrapper
# must bring it back. Only the stop marker ends the loop.
if [ "$RANK" = 0 ]; then
  while :; do
    ssh -o BatchMode=yes -o StrictHostKeyChecking=no localhost "cd $DATA && exec env $ENVV $BIN serve $MODEL --host 0.0.0.0 --port 8888 --name DeepSeek-V4.1-Flash-1214 --context 524288 --max-tokens 65536 --temperature 1.0 --top-p 0.95 --top-k 20 --parallel 4 --prompt-cache-gib 64"
    rc=$?
    [ -e "$DATA/stop" ] && break
    echo "serve exited rc=$rc, restarting" >&2
    sleep 2
  done
else
  while :; do
    ssh -o BatchMode=yes -o StrictHostKeyChecking=no localhost "cd $DATA && exec env $ENVV $BIN follow $MODEL $DATA/kit --context 524288 --pool 2097152 --streams 4"
    rc=$?
    [ -e "$DATA/stop" ] && break
    echo "follow exited rc=$rc, retry in 10s" >&2
    sleep 10
  done
fi