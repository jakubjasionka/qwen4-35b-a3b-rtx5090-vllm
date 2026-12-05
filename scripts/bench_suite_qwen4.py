#!/usr/bin/env python3
"""Standardized A/B quality + speed benchmark for Qwen4-35B-A3B-NVFP4 + DFlash2."""

import argparse
import asyncio
import json
import re
import subprocess
import time
import urllib.request

import aiohttp


def get_gpu_mem() -> str:
    out = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=memory.used,memory.free,memory.total",
            "--format=csv,noheader",
        ],
        text=True,
    ).strip()
    return out.splitlines()[0]


def get_model_id(base_url: str) -> str:
    with urllib.request.urlopen(f"{base_url}/v1/models", timeout=10) as r:
        return json.loads(r.read().decode())["data"][0]["id"]


def fetch_metrics(base_url: str) -> tuple[dict[str, float], dict[str, str]]:
    text = urllib.request.urlopen(f"{base_url}/metrics", timeout=5).read().decode("utf-8", "replace")
    nums: dict[str, float] = {}
    for k in (
        "vllm:spec_decode_num_drafts_total",
        "vllm:spec_decode_num_draft_tokens_total",
        "vllm:spec_decode_num_accepted_tokens_total",
    ):
        m = re.search(rf"^{re.escape(k)}\{{[^}}]*\}}\s+([0-9eE.+-]+)", text, re.M)
        if m:
            nums[k] = float(m.group(1))
    for m in re.finditer(
        r'^vllm:spec_decode_num_accepted_tokens_per_pos_total\{[^}]*position="(\d+)"[^}]*\}\s+([0-9eE.+-]+)',
        text,
        re.M,
    ):
        nums[f"pos_{m.group(1)}"] = float(m.group(2))
    info: dict[str, str] = {}
    cm = re.search(r"^vllm:cache_config_info\{([^}]+)\}", text, re.M)
    if cm:
        for kv in re.finditer(r'([a-zA-Z0-9_]+)="([^"]*)"', cm.group(1)):
            if kv.group(1) in (
                "block_size",
                "cache_dtype",
                "mamba_ssm_cache_dtype",
                "kv_cache_memory_bytes",
                "kv_cache_size_tokens",
                "kv_cache_max_concurrency",
                "num_gpu_blocks",
                "enable_prefix_caching",
            ):
                info[kv.group(1)] = kv.group(2)
    return nums, info


def diff_spec(m0: dict[str, float], m1: dict[str, float], dt: float) -> str:
    dd = m1.get("vllm:spec_decode_num_drafts_total", 0) - m0.get("vllm:spec_decode_num_drafts_total", 0)
    dk = m1.get("vllm:spec_decode_num_draft_tokens_total", 0) - m0.get("vllm:spec_decode_num_draft_tokens_total", 0)
    da = m1.get("vllm:spec_decode_num_accepted_tokens_total", 0) - m0.get("vllm:spec_decode_num_accepted_tokens_total", 0)
    if dd <= 0 or dk <= 0:
        return "spec=n/a"
    p0 = m1.get("pos_0", 0) - m0.get("pos_0", 0)
    p0_str = f" p0={100*p0/dd:4.1f}%" if "pos_0" in m1 else ""
    ms_step = (dt / dd) * 1000.0
    return (
        f"acc={100*da/dk:4.1f}%{p0_str} AL={1+da/dd:4.2f} "
        f"steps/s={dd/dt:5.1f} ({ms_step:4.1f}ms/step)"
    )


async def post_chat(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int,
    thinking: bool,
) -> dict:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": thinking},
    }
    t0 = time.perf_counter()
    tf = None
    usage = {}
    out_parts = []
    async with session.post(f"{base_url}/v1/chat/completions", json=payload) as resp:
        resp.raise_for_status()
        async for raw in resp.content:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data: "):
                continue
            body = line[6:]
            if body == "[DONE]":
                break
            ev = json.loads(body)
            if ev.get("usage"):
                usage = ev["usage"]
            ch = ev.get("choices") or []
            if ch:
                d = ch[0].get("delta") or {}
                txt = d.get("content") or d.get("reasoning") or d.get("reasoning_content") or ""
                if txt:
                    if tf is None:
                        tf = time.perf_counter()
                    out_parts.append(txt)
    t1 = time.perf_counter()
    ttft = (tf - t0) if tf is not None else (t1 - t0)
    gen_s = max(t1 - (tf or t0), 1e-6)
    pt = usage.get("prompt_tokens", 0)
    ct = usage.get("completion_tokens", 0)
    return {
        "pt": pt,
        "ct": ct,
        "ttft_ms": ttft * 1000.0,
        "gen_s": gen_s,
        "wall_s": t1 - t0,
        "decode_tps": max(ct - 1, 1) / gen_s if ct > 1 else 0.0,
        "prefill_tps": pt / ttft if pt and ttft > 0 else 0.0,
        "text": "".join(out_parts),
    }


def make_unique_prompt(approx_tokens: int, tag: str) -> str:
    block = (
        "The hybrid sparse attention transformer routes tokens across experts while "
        "maintaining linear recurrent state in Gated DeltaNet blocks and retrieving "
        "bigram trigram entries from pinned host memory. "
    )
    reps = max(1, (approx_tokens - 40) // 28)
    lines = [f"[{tag}-{i}] {block}" for i in range(reps)]
    return f"RunID={tag}. " + "\n".join(lines) + "\nSummarize the architecture in one sentence."


async def run(base_url: str, tag: str, skip_prefill: bool):
    model = get_model_id(base_url)
    _, info = fetch_metrics(base_url)
    print(f"=== BENCH [{tag}] | {model} ===")
    print(f"VRAM start: {get_gpu_mem()}")
    print(f"KV config : {info}")

    timeout = aiohttp.ClientTimeout(total=600)
    async with aiohttp.ClientSession(timeout=timeout) as s:
        # Warmup + sanity
        ts = int(time.time() * 1000)
        w = await post_chat(
            s, base_url, model,
            f"[{ts}] Compute 37 * 43 and return just the number and the capital of Poland.",
            64, False,
        )
        ok_37 = "1591" in w["text"].replace(",", "").replace(" ", "")
        ok_wa = "warsaw" in w["text"].lower() or "warszawa" in w["text"].lower()
        print(f"SANITY: 1591={ok_37} warsaw={ok_wa} | text={w['text'].strip()[:100]!r}")

        print("\n--- SINGLE-STREAM (c=1, uncached, temp=0) ---")
        cases = [
            ("prose", False, 384, "Write a clear technical overview of B-tree versus LSM-tree storage engines in modern databases, covering write amplification, read latency, and compaction trade-offs."),
            ("conv", False, 384, "Hey! Can you explain in a friendly conversational way how HTTP/2 multiplexing differs from HTTP/1.1 keep-alive? Give a short everyday analogy."),
            ("code-lru", False, 512, "Write a complete, production-ready Python LRU cache class using a doubly linked list and dictionary, with full type annotations, get/put/delete/clear methods, and unit tests."),
            ("struct-json", False, 512, "Generate a JSON array of 15 objects with keys id (1..15), name (user_01..user_15), role ('viewer'), active (true), and created_at ('2026-01-01T00:00:00Z'). Output only JSON."),
            ("gsm8k-think", True, 512, "Janet's ducks lay 16 eggs per day. She eats three for breakfast every morning and bakes muffins for her friends every day with four. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day?"),
            ("math-think", True, 512, "A store sells apples for $1.25 each and oranges for $0.80 each. If Alice buys 14 fruits total and spends $14.35, how many apples and how many oranges did she buy?"),
        ]
        c1_rates = []
        for name, thinking, mt, prompt in cases:
            m0, _ = fetch_metrics(base_url)
            r = await post_chat(s, base_url, model, f"[id={ts}-{name}] {prompt}", mt, thinking)
            m1, _ = fetch_metrics(base_url)
            sp = diff_spec(m0, m1, r["gen_s"])
            c1_rates.append(r["decode_tps"])
            extra = ""
            if name == "gsm8k-think":
                extra = f" | ok18={'18' in r['text']}"
            elif name == "math-think":
                extra = f" | ok7_7={('7' in r['text'])}"
            print(f"  {name:12s}: ct={r['ct']:3d} TTFT={r['ttft_ms']:5.1f}ms dec={r['decode_tps']:6.1f} tok/s | {sp}{extra}")
        print(f"  AVG c=1 dec : {sum(c1_rates)/len(c1_rates):6.1f} tok/s")

        print("\n--- CONCURRENCY SWEEP (prose C++, 256 tok, thinking=False) ---")
        for bs in (1, 2, 4, 8):
            m0, _ = fetch_metrics(base_url)
            prompts = [
                f"[bs{bs}-{ts}-{i}] Write a detailed step-by-step explanation of lock-free ring buffers in C++20 with acquire-release memory ordering, cache-line padding, and a complete code example."
                for i in range(bs)
            ]
            t0 = time.perf_counter()
            rs = await asyncio.gather(*[post_chat(s, base_url, model, p, 256, False) for p in prompts])
            wall = time.perf_counter() - t0
            m1, _ = fetch_metrics(base_url)
            tot_ct = sum(x["ct"] for x in rs)
            avg_dec = sum(x["decode_tps"] for x in rs) / bs
            avg_ttft = sum(x["ttft_ms"] for x in rs) / bs
            sp = diff_spec(m0, m1, wall)
            print(f"  c={bs}: per_stream={avg_dec:6.1f} agg={tot_ct/wall:6.1f} tok/s TTFT={avg_ttft:6.1f}ms | {sp}")

        if not skip_prefill:
            print("\n--- PREFILL SWEEP + NEEDLE (uncached, max_tokens=24) ---")
            for plen in (1024, 8192, 16384, 32768):
                ptag = f"pf{plen}_{ts}"
                prompt = make_unique_prompt(plen, ptag)
                r = await post_chat(s, base_url, model, prompt, 16, False)
                print(f"  actual={r['pt']:5d} tok | TTFT={r['ttft_ms']:7.1f}ms | prefill={r['prefill_tps']:8.0f} tok/s")
            # Clean 33K and 64K needle checks
            def filler(n: int, ftag: str) -> str:
                blk = "Log entry observing routine meteorological readings across coastal stations without notable anomalies. "
                return "\n".join(f"[{ftag}-{i}] {blk}" for i in range(n))
            for n_half in (700, 1350):
                n_tag = f"ndl{n_half}_{ts}"
                q = (
                    filler(n_half, n_tag + "a")
                    + "\n[SECRET_RECORD] The verification launch passcode is COBALT-7492-SIGMA.\n"
                    + filler(n_half, n_tag + "b")
                    + "\nQuestion: What is the exact verification launch passcode mentioned in [SECRET_RECORD]? Reply with only the passcode."
                )
                nr = await post_chat(s, base_url, model, q, 32, False)
                print(f"  NEEDLE ({nr['pt']} tok): hit={'COBALT-7492-SIGMA' in nr['text']} | TTFT={nr['ttft_ms']:.0f}ms | ans={nr['text'].strip()[:80]!r}")

    print(f"VRAM end  : {get_gpu_mem()}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8002")
    ap.add_argument("--tag", default="run")
    ap.add_argument("--skip-prefill", action="store_true")
    args = ap.parse_args()
    asyncio.run(run(args.url.rstrip("/"), args.tag, args.skip_prefill))


if __name__ == "__main__":
    main()
