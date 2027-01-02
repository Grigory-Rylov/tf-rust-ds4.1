# Running the Rust engine on the two Sparks (213 rank 0, 214 rank 1)

`scripts/ds41-switch.sh` does the whole switch and **always restores the Zig stack on :8888**
(EXIT trap, INT/TERM trap and a 25-minute watchdog; two attempts of `./start.sh`, each verified
by `curl :8888/v1/models`).

## Who runs it

Run it from a host that does **not** depend on `213:8888` — i.e. the glimmer agent on 212.
The agent that talks to the user runs on `213:8888` (the Zig server), so it must not stop Zig itself.

## Steps for the other agent

1. Run the switch and wait for it to finish (3–15 minutes; it prints `RESULT: OK` or `RESULT: FAILED`):

   ```bash
   bash /home/grishberg/ds41-rust/scripts/ds41-switch.sh; echo "EXIT=$?"
   ```

   Do not run it in the background. Do not ssh to 213/214, kill or start processes yourself, or edit files.

2. Read the full log: `cat /tmp/ds41-switch.log`.

3. Verify Zig is back on `:8888`:

   ```bash
   curl -s --max-time 5 http://192.168.1.213:8888/v1/models | head -c 200
   ```

   It must return JSON. If it is empty or not JSON, run

   ```bash
   ssh g@192.168.1.213 'cd /home/g/dsv41-zig && ./start.sh'
   ```

   and poll the curl every 10 s for up to 3 minutes until it answers.

4. Report: the script output, `/tmp/ds41-switch.log`, and the curl result proving Zig is back.

## What the script does

1. Checks the prepare artifacts on both ranks: `$DATA/rank-cache/rank{0,1}of2-*.bin`, `$DATA/kit/aot/aot.json`, `$DATA/kit/rope.json`.
2. Stops Zig: `ssh g@192.168.1.213 'cd /home/g/dsv41-zig && ./stop.sh'`; waits until `:8888` is free.
3. Starts rank 0 on 213:8889 (`tensorfold-native serve /home/g/dsv41-2.9-exl3-v3/model --port 8889 --context 524288 --parallel 4 ...`).
4. Starts rank 1 on 214 (`tensorfold-native follow /model /data/kit --context 524288 --pool 524288 --streams 4`).
5. Waits for `http://192.168.1.213:8889/v1/models`, sends `2+2=?` (`max_tokens: 256`), runs
   `~/projects/py/llm-bench/bench-real-prefill.sh` (RUNS=1, DEPTHS=40000,150000,200000, DECODE_PROBE=0).
6. Stops the Rust engine and restores Zig (`./start.sh`), verifying `:8888/v1/models` answers.

## Environment (set by the script)

```
TF_TP_MASTER=10.100.80.1 TF_TP_PORT=29571 TF_TP_WORLD=2 TF_TP_RANK=0|1
TF_DS_RANK_CACHE=/home/g/ds41-rust-data/rank-cache
TF_DS_KIT=/home/g/ds41-rust-data/kit
TF_DS_ENGRAM=/home/g/engram-1214
TF_DS_TOKEN_MAP=/home/g/dsv41-2.9-exl3-v3/engram/dsv41_token_map.json
NCCL_SOCKET_IFNAME=enp1s0f0np0 NCCL_IB_HCA=rocep1s0f0,roceP2p1s0f0 NCCL_IB_GID_INDEX=4
NCCL_PROTO=Simple NCCL_MAX_NCHANNELS=4 NCCL_BUFFSIZE=2097152 NCCL_CUMEM_ENABLE=0 NCCL_CUMEM_HOST_ENABLE=0
LD_LIBRARY_PATH=/home/g/ds41-rust/nccl:/usr/local/cuda/lib64
```

## Binaries

- rank 0 (213): `/home/g/ds41-rust/target/release/tensorfold-native` (built on 213 from the synced `crates/`).
- rank 1 (214): `/home/g/ds41-rust/bin/tensorfold-native` (copied from 213).

Sync + rebuild after code changes:

```bash
rsync -a --delete --exclude target crates/ g@192.168.1.213:/home/g/ds41-rust/crates/
ssh g@192.168.1.213 'cd /home/g/ds41-rust && PATH=$HOME/.cargo/bin:$PATH cargo build --release --offline -p tf-native && rsync -a target/release/tensorfold-native g@10.100.80.2:/home/g/ds41-rust/bin/'
```

## 8k-context / 512-token prefill+decode bench

`MODE=8k` runs `scripts/bench-8k.py` instead of `bench-real-prefill.sh`: it sizes the prompt
with the engine's own `/tokenize` to `PROMPT_TOKENS` (default 8000), sends a streaming
completion with `MAX_TOKENS` (default 512), thinking off, and prints prefill/decode rates
client-side (TTFT, wall) and engine-side (`/metrics` `request_prefill_seconds` /
`request_decode_seconds` deltas). Zig is restored the same way.

```bash
MODE=8k bash /home/grishberg/projects/rust/ds41-rust/scripts/ds41-switch.sh; echo "EXIT=$?"
```

## Watchdog and fault injection (zombie serve)

The engine exits on its own when a key part dies: a panic in any thread aborts the process
(panic hook), the accept loop exits(1) when the engine thread is gone, and a teardown that
hangs (NCCL destroy / engine-thread join with a dead peer) is cut after 15 s. `native-up.sh`
restarts on any exit (rc=0 included) unless `$DATA/stop` exists.

Second line of defence: `scripts/watchdog.sh` (systemd user timer `tf-native-watchdog.timer`,
every 30 s on 213): `/health` fails 3 times in a row while serve is alive -> `kill -9 serve`;
follower missing 3 times -> kill serve; serve dead but follower alive -> kill the orphan
follower; serve and wrapper both dead -> start the wrapper.

Fault injection for the tests (env on the serve process):

- `TF_DS_FAULT=panic` — a background thread panics after 5 s; the process must abort with
  `tensorfold-native: panic in thread ...` in serve.log and the wrapper must restart it.
- `TF_DS_FAULT=teardown` — the teardown hangs after the listener closes; the process must exit
  after 15 s with `teardown did not finish in 15 s; exiting` and the wrapper must restart it.

Install the timer on 213 (user systemd):

```bash
mkdir -p ~/.config/systemd/user
cp /home/g/ds41-rust/scripts/tf-native-watchdog.{service,timer} ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now tf-native-watchdog.timer
```

The stale `dsv41-tensorfold.service` (Zig `start.sh`, failed since 01.01) must be disabled so
it does not fight the Rust engine: `systemctl --user disable --now dsv41-tensorfold.service`.
