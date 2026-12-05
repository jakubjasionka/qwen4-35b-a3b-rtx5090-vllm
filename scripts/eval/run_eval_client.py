#!/usr/bin/env python3
"""Reusable OpenAI-compatible (/v1/completions) evaluation runner for full_eval_suite.json.gz.
Used identically against local Run G2 (RTX 5090) and remote original BF16 (Modal B200).
Uses compact string-interned gzip JSON so ~500K tokens serialize in ~1-2s (~4-6 MB gz).
"""

import argparse
import concurrent.futures
import gzip
import json
import math
import time
import urllib.request
from pathlib import Path


def post_json(url: str, payload: dict, timeout: int = 600, retries: int = 3) -> dict:
    body = json.dumps(payload).encode("utf-8")
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read())
        except Exception as e:
            last_err = e
            if attempt < retries - 1:
                time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"POST {url} failed after {retries} attempts: {last_err}")


class StringInterner:
    def __init__(self) -> None:
        self.s2i: dict[str, int] = {}
        self.i2s: list[str] = []

    def intern(self, s: str | None) -> int:
        if s is None:
            return -1
        idx = self.s2i.get(s)
        if idx is None:
            idx = len(self.i2s)
            self.s2i[s] = idx
            self.i2s.append(s)
        return idx


def eval_ppl_domain(
    base_url: str,
    model: str,
    dom_name: str,
    chunks: list[list[int]],
    top5_chunk_indices: set[int],
    workers: int,
) -> dict:
    t0 = time.perf_counter()
    url = f"{base_url}/v1/completions"
    n_chunks = len(chunks)
    raw_out: list[tuple[list[int], list[str | None], list[list[tuple[str, int]]] | None, float, int]] = [None] * n_chunks  # type: ignore

    def _one(ci: int) -> tuple[int, list[int], list[str | None], list[list[tuple[str, int]]] | None, float, int]:
        ids = chunks[ci]
        keep_t5 = ci in top5_chunk_indices
        d = post_json(
            url,
            {
                "model": model,
                "prompt": ids,
                "max_tokens": 1,
                "temperature": 0.0,
                "echo": True,
                "logprobs": 5 if keep_t5 else 1,
            },
        )
        lp = d["choices"][0]["logprobs"]
        tok_lps = lp["token_logprobs"][: len(ids)]
        top_lps = lp["top_logprobs"][: len(ids)]
        # Quantize NLL to 1e-4 nats (int) for tiny compact storage (max rounding err 5e-5 nat!)
        nlls_q: list[int] = []
        top1_s: list[str | None] = []
        t5_list: list[list[tuple[str, int]]] | None = [] if keep_t5 else None
        sum_nll = 0.0
        cnt = 0
        for i in range(1, len(ids)):
            v = tok_lps[i]
            if v is not None:
                fv = -float(v)
                sum_nll += fv
                cnt += 1
                nlls_q.append(int(round(fv * 10000.0)))
            else:
                nlls_q.append(-999999999)
            td = top_lps[i] or {}
            if keep_t5:
                s_items = sorted(td.items(), key=lambda kv: -kv[1])[:5]
                top1_s.append(s_items[0][0] if s_items else None)
                assert t5_list is not None
                t5_list.append([(k, int(round(float(val) * 10000.0))) for k, val in s_items])
            else:
                if td:
                    best_k = max(td.items(), key=lambda kv: kv[1])[0]
                    top1_s.append(best_k)
                else:
                    top1_s.append(None)
        return ci, nlls_q, top1_s, t5_list, sum_nll, cnt

    done = 0
    if workers <= 1:
        for ci in range(n_chunks):
            _, nq, t1, t5, sn, cn = _one(ci)
            raw_out[ci] = (nq, t1, t5, sn, cn)
            done += 1
            if done % 32 == 0 or done == n_chunks:
                print(f"    [{dom_name}] {done}/{n_chunks} chunks ({time.perf_counter()-t0:.1f}s)", flush=True)
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            futs = [ex.submit(_one, ci) for ci in range(n_chunks)]
            for fut in concurrent.futures.as_completed(futs):
                ci, nq, t1, t5, sn, cn = fut.result()
                raw_out[ci] = (nq, t1, t5, sn, cn)
                done += 1
                if done % 32 == 0 or done == n_chunks:
                    print(f"    [{dom_name}] {done}/{n_chunks} chunks ({time.perf_counter()-t0:.1f}s)", flush=True)

    interner = StringInterner()
    all_nlls_q: list[int] = []
    all_top1_i: list[int] = []
    top5_packed: dict[str, list[list[int]]] = {}  # chunk_idx -> list of [s0,lp0,s1,lp1,...]
    tot_sum = 0.0
    tot_cnt = 0
    for ci, (nq, t1, t5, sn, cn) in enumerate(raw_out):
        all_nlls_q.extend(nq)
        all_top1_i.extend(interner.intern(s) for s in t1)
        tot_sum += sn
        tot_cnt += cn
        if t5 is not None:
            packed = []
            for pairs in t5:
                row: list[int] = []
                for k, lpq in pairs:
                    row.append(interner.intern(k))
                    row.append(lpq)
                packed.append(row)
            top5_packed[str(ci)] = packed

    mean_nll = tot_sum / tot_cnt
    ppl = math.exp(mean_nll)
    dt = time.perf_counter() - t0
    print(
        f"  [PPL {dom_name:16s}] n={tot_cnt:7,d} | mean_nll={mean_nll:.5f} | PPL={ppl:7.4f} | "
        f"t5_chunks={len(top5_packed):2d} | {dt:.1f}s ({tot_cnt/dt:,.0f} tok/s)",
        flush=True,
    )
    return {
        "n_chunks": n_chunks,
        "chunk_len": len(chunks[0]) if chunks else 0,
        "n_scored": tot_cnt,
        "mean_nll": mean_nll,
        "ppl": ppl,
        "elapsed_s": round(dt, 2),
        "scale": 10000,
        "vocab": interner.i2s,
        "nlls_q": all_nlls_q,
        "top1_i": all_top1_i,
        "top5_packed": top5_packed,
    }


def eval_mc_logprobs(
    base_url: str,
    model: str,
    name: str,
    items: list[dict],
    valid_letters: str,
    workers: int,
) -> list[dict]:
    if not items:
        return []
    t0 = time.perf_counter()
    url = f"{base_url}/v1/completions"
    out: list[dict] = [None] * len(items)  # type: ignore

    def _one(idx: int) -> tuple[int, dict]:
        it = items[idx]
        n_opt = it.get("n_options", len(valid_letters))
        allowed = valid_letters[:n_opt]
        d = post_json(
            url,
            {
                "model": model,
                "prompt": it["prompt_ids"],
                "max_tokens": 1,
                "temperature": 0.0,
                "logprobs": 20,
            },
        )
        ch = d["choices"][0]
        txt = ch["text"]
        tlp = (ch.get("logprobs") or {}).get("top_logprobs") or [{}]
        td = tlp[0] or {}
        letter_lps: dict[str, float] = {}
        for tok_s, lv in sorted(td.items(), key=lambda kv: -kv[1]):
            c = tok_s.strip()
            if len(c) == 1 and c in allowed and c not in letter_lps:
                letter_lps[c] = round(float(lv), 5)
        if letter_lps:
            pred = max(letter_lps.items(), key=lambda kv: kv[1])[0]
        else:
            c0 = txt.strip()[:1].upper()
            pred = c0 if c0 in allowed else "?"
        return idx, {
            "pred": pred,
            "raw_text": txt,
            "letter_lps": letter_lps,
        }

    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for idx, rec in ex.map(lambda i: _one(i), range(len(items))):
            out[idx] = rec

    acc = sum(1 for it, r in zip(items, out) if r["pred"] == it["answer"]) / len(items)
    dt = time.perf_counter() - t0
    print(f"  [MC  {name:16s}] n={len(items):4d} | acc={100*acc:5.2f}% | {dt:.1f}s", flush=True)
    return out


def eval_generation(
    base_url: str,
    model: str,
    name: str,
    items: list[dict],
    id_key: str,
    workers: int,
    skip_special_tokens: bool = True,
) -> list[dict]:
    if not items:
        return []
    t0 = time.perf_counter()
    url = f"{base_url}/v1/completions"
    out: list[dict] = [None] * len(items)  # type: ignore
    tot_ct = 0

    def _one(idx: int) -> tuple[int, dict]:
        it = items[idx]
        d = post_json(
            url,
            {
                "model": model,
                "prompt": it["prompt_ids"],
                "max_tokens": it["max_tokens"],
                "temperature": 0.0,
                "seed": 42,
                "skip_special_tokens": skip_special_tokens,
            },
            timeout=600,
        )
        ch = d["choices"][0]
        txt = ch["text"]
        for eos in ("<|im_end|>", "<|endoftext|>"):
            if txt.endswith(eos):
                txt = txt[: -len(eos)]
        ct = d["usage"]["completion_tokens"]
        return idx, {
            "id": it[id_key],
            "text": txt,
            "completion_tokens": ct,
            "finish_reason": ch.get("finish_reason"),
        }

    done = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_one, i) for i in range(len(items))]
        for fut in concurrent.futures.as_completed(futs):
            idx, rec = fut.result()
            out[idx] = rec
            tot_ct += rec["completion_tokens"]
            done += 1
            if done % 20 == 0 or done == len(items):
                el = time.perf_counter() - t0
                print(f"    [{name}] {done}/{len(items)} done | {tot_ct:,d} gen tok | {tot_ct/el:,.1f} tok/s | {el:.1f}s", flush=True)

    dt = time.perf_counter() - t0
    print(f"  [GEN {name:16s}] n={len(items):4d} | tot_tok={tot_ct:6,d} | agg={tot_ct/dt:,.1f} tok/s | {dt:.1f}s", flush=True)
    return out


def run_suite(
    base_url: str,
    model: str,
    label: str,
    suite: dict,
    ppl_workers_2k: int = 1,
    ppl_workers_8k: int = 1,
    mc_workers: int = 4,
    gen_workers: int = 2,
    extra_meta: dict | None = None,
) -> dict:
    t_all = time.perf_counter()
    print(f"=== RUNNING FULL EVAL SUITE [{label}] ({model}) ===", flush=True)
    print(f"  workers: ppl2k={ppl_workers_2k} ppl8k={ppl_workers_8k} mc={mc_workers} gen={gen_workers}", flush=True)

    ppl_res: dict[str, dict] = {}
    for dom_name, dom in suite["ppl_domains"].items():
        chunks = dom["chunks"]
        n_c = len(chunks)
        # Keep exact top-5 logprobs on up to 32 uniformly-spaced chunks per domain
        # (100% of pl_wiki, python_csn, wikitext2_long8k, and 32/145 evenly-spaced WikiText-2 chunks!)
        if n_c <= 32:
            t5_idx = set(range(n_c))
        else:
            step = n_c / 32.0
            t5_idx = {int(i * step) for i in range(32)}
        w = ppl_workers_8k if dom["ctx"] >= 8192 else ppl_workers_2k
        ppl_res[dom_name] = eval_ppl_domain(base_url, model, dom_name, chunks, t5_idx, workers=w)

    mmlu_res = eval_mc_logprobs(base_url, model, "mmlu_pro_500", suite["mmlu_pro"], "ABCDEFGHIJ", workers=mc_workers)
    bb_res = eval_mc_logprobs(base_url, model, "belebele_pl", suite.get("belebele_pl", []), "ABCD", workers=mc_workers)
    he_res = eval_generation(base_url, model, "humaneval_164", suite["humaneval"], "task_id", workers=gen_workers, skip_special_tokens=True)
    math_res = eval_generation(base_url, model, "math500_hard_50", suite["math500_hard"], "unique_id", workers=gen_workers, skip_special_tokens=False)
    pl_res = eval_generation(base_url, model, "polish_hard_20", suite["polish_hard"], "id", workers=gen_workers, skip_special_tokens=True)

    wall = round(time.perf_counter() - t_all, 2)
    print(f"=== SUITE [{label}] COMPLETE in {wall:.1f}s ===", flush=True)
    return {
        "label": label,
        "model": model,
        "eval_wall_s": wall,
        "workers": {
            "ppl_2k": ppl_workers_2k,
            "ppl_8k": ppl_workers_8k,
            "mc": mc_workers,
            "gen": gen_workers,
        },
        "meta": extra_meta or {},
        "ppl": ppl_res,
        "mmlu_pro": mmlu_res,
        "belebele_pl": bb_res,
        "humaneval": he_res,
        "math500_hard": math_res,
        "polish_hard": pl_res,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8002")
    ap.add_argument("--model", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--suite", default="./full_eval_suite.json.gz")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ppl-workers-2k", type=int, default=1)
    ap.add_argument("--ppl-workers-8k", type=int, default=1)
    ap.add_argument("--mc-workers", type=int, default=4)
    ap.add_argument("--gen-workers", type=int, default=2)
    args = ap.parse_args()

    suite = json.loads(gzip.decompress(Path(args.suite).read_bytes()).decode("utf-8"))
    res = run_suite(
        args.url,
        args.model,
        args.label,
        suite,
        ppl_workers_2k=args.ppl_workers_2k,
        ppl_workers_8k=args.ppl_workers_8k,
        mc_workers=args.mc_workers,
        gen_workers=args.gen_workers,
    )
    raw = json.dumps(res, ensure_ascii=False).encode("utf-8")
    gz = gzip.compress(raw, compresslevel=5)
    Path(args.out).write_bytes(gz)
    print(f"Saved -> {args.out} ({len(gz)/1024/1024:.2f} MB gz, {len(raw)/1024/1024:.2f} MB raw)", flush=True)


if __name__ == "__main__":
    main()
