#!/usr/bin/env python3
"""Prefill+decode bench for the Rust engine: an ~8k-token context, 512 generated tokens.

The prompt is sized with the engine's own `/tokenize` (its chat template and tokenizer), so the
context is PROMPT_TOKENS. Prefill and decode are reported two ways:

  * client: TTFT (request send -> first non-empty delta) and completion / (wall - TTFT)
  * engine: the /metrics deltas of `request_prefill_seconds` and `request_decode_seconds`
    divided into the prompt/generation token counters of the measured request

Env:
  URL           default http://192.168.1.213:8889
  MODEL         default: first id from /v1/models
  CHUNK         default ~/projects/py/llm-bench/realdata/chunks/10000-0.txt
  PROMPT_TOKENS default 8000
  MAX_TOKENS    default 512
"""

import http.client
import json
import os
import random
import string
import time
import urllib.parse
import urllib.request
from datetime import datetime, timezone

URL = os.environ.get("URL", "http://192.168.1.213:8889").rstrip("/")
CHUNK = os.environ.get(
    "CHUNK", "/home/grishberg/projects/py/llm-bench/realdata/chunks/10000-0.txt"
)
PROMPT_TOKENS = int(os.environ.get("PROMPT_TOKENS", "8000"))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "512"))
u = urllib.parse.urlparse(URL)
HOST, PORT = u.hostname, u.port or (443 if u.scheme == "https" else 80)


def post_json(path, obj, timeout=600):
    data = json.dumps(obj).encode()
    req = urllib.request.Request(
        URL + path, data=data, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def get_model():
    with urllib.request.urlopen(f"{URL}/v1/models", timeout=10) as r:
        return json.load(r)["data"][0]["id"]


def salt():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "".join(
        random.choices(string.ascii_lowercase, k=6)
    )


def count_tokens(messages):
    return post_json(
        "/tokenize", {"messages": messages, "add_generation_prompt": True}, timeout=60
    )["count"]


def prompt_for(text, header, target):
    """Longest text prefix whose templated prompt is closest to `target` tokens."""
    lo, hi = 0, len(text)
    best_len, best_n = 0, count_tokens([{"role": "user", "content": header}])
    while lo <= hi:
        mid = (lo + hi) // 2
        prompt = header + text[:mid]
        n = count_tokens([{"role": "user", "content": prompt}])
        if abs(n - target) < abs(best_n - target):
            best_len, best_n = mid, n
        if n < target:
            lo = mid + 1
        elif n > target:
            hi = mid - 1
        else:
            break
    return header + text[:best_len], best_n


def stream_completion(model, prompt, max_tokens):
    """POST /v1/chat/completions with SSE streaming, thinking disabled.
    Returns (ttft, wall, usage, first_text). TTFT = first non-empty delta."""
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "stream": True,
            "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False},
        }
    ).encode()
    conn = http.client.HTTPConnection(HOST, PORT, timeout=3600)
    t0 = time.perf_counter()
    conn.request(
        "POST",
        "/v1/chat/completions",
        body=body,
        headers={"Content-Type": "application/json", "Content-Length": str(len(body))},
    )
    r = conn.getresponse()
    if r.status != 200:
        msg = r.read(500).decode("utf-8", "replace")
        conn.close()
        raise RuntimeError(f"HTTP {r.status}: {msg}")
    ttft = None
    usage = None
    first_text = ""
    while True:
        line = r.readline()
        if not line:
            break
        line = line.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            break
        try:
            ev = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if ev.get("usage"):
            usage = ev["usage"]
        for ch in ev.get("choices", []):
            d = ch.get("delta") or {}
            text = d.get("content") or d.get("reasoning_content") or ""
            if text:
                if ttft is None:
                    ttft = time.perf_counter() - t0
                    first_text = text[:60]
    wall = time.perf_counter() - t0
    conn.close()
    if ttft is None:
        raise RuntimeError("no token received")
    if usage is None:
        raise RuntimeError("no usage in stream (engine did not echo prompt_tokens)")
    return ttft, wall, usage, first_text


def metrics():
    with urllib.request.urlopen(f"{URL}/metrics", timeout=10) as r:
        text = r.read().decode()
    out = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        name, _, val = line.partition(" ")
        if not name.startswith("tensorfold:"):
            continue
        try:
            out[name[len("tensorfold:"):]] = float(val)
        except ValueError:
            pass
    return out


def delta(after, before, name):
    return after.get(name, 0.0) - before.get(name, 0.0)


def main():
    model = os.environ.get("MODEL") or get_model()
    text = open(CHUNK, encoding="utf-8").read()
    header = (
        f"[bench8k {salt()}] Read the following text, then CONTINUE it in the same style "
        f"and voice, picking up exactly where it stops. Write at least 900 words. "
        f"Do not stop early, do not summarize, do not comment.\n\n"
    )
    prompt, ptoks = prompt_for(text, header, PROMPT_TOKENS)

    # Warmup keeps the first measured run out of the cold-idle outlier.
    warm = "warmup pass for the 8k prefill/decode bench, plain on purpose. " * 160
    stream_completion(model, f"[warm {salt()}] {warm}", 4)

    m0 = metrics()
    ttft, wall, usage, first_text = stream_completion(model, prompt, MAX_TOKENS)
    m1 = metrics()

    p = usage.get("prompt_tokens", ptoks)
    c = usage.get("completion_tokens", 0)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0)

    d_prompt = delta(m1, m0, "prompt_tokens_total")
    d_gen = delta(m1, m0, "generation_tokens_total")
    d_pref = delta(m1, m0, "request_prefill_seconds_sum")
    d_dec = delta(m1, m0, "request_decode_seconds_sum")
    d_ttft = delta(m1, m0, "time_to_first_token_seconds_sum")

    client_prefill = p / ttft if ttft > 0 else 0.0
    client_decode = c / (wall - ttft) if wall > ttft else 0.0
    engine_prefill = d_prompt / d_pref if d_pref > 0 else 0.0
    engine_decode = d_gen / d_dec if d_dec > 0 else 0.0

    print("== 8k prefill + 512 decode bench ==")
    print(f"model                 {model}")
    print(f"url                   {URL}")
    print(f"prompt tokens         {p}  (target {PROMPT_TOKENS}, cached {cached})")
    print(f"generated tokens      {c}  (max_tokens {MAX_TOKENS})")
    print(f"ttft client           {ttft * 1000:.0f} ms")
    print(f"wall client           {wall * 1000:.0f} ms")
    print(f"prefill  client       {client_prefill:.1f} tok/s   (prompt / TTFT)")
    print(f"prefill  engine       {engine_prefill:.1f} tok/s   "
          f"(engine prefill {d_pref * 1000:.0f} ms, ttft {d_ttft * 1000:.0f} ms)")
    print(f"decode   client       {client_decode:.1f} tok/s   (completion / (wall - TTFT))")
    print(f"decode   engine       {engine_decode:.1f} tok/s   "
          f"(engine decode {d_dec * 1000:.0f} ms, {d_gen:.0f} tokens)")
    print(f"first text            {first_text!r}")
    flags = []
    if cached:
        flags.append(f"CACHE HIT cached={cached}")
    if c < MAX_TOKENS * 0.9:
        flags.append(f"SHORT-STOP comp={c}")
    if flags:
        print("flags                 " + "; ".join(flags))
    print(
        f"RESULT: prompt={p} completion={c} ttft_ms={ttft * 1000:.0f} "
        f"prefill_client_tps={client_prefill:.1f} prefill_engine_tps={engine_prefill:.1f} "
        f"decode_client_tps={client_decode:.1f} decode_engine_tps={engine_decode:.1f}"
    )


if __name__ == "__main__":
    main()
