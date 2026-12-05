#!/usr/bin/env python3
"""Lightweight local Chat UI + live RTX 5090 / vLLM / DFlash2 telemetry server.
Pure Python stdlib + optional libnvidia-ml.so.1 via ctypes (zero subprocess spawn).
"""

from __future__ import annotations

import concurrent.futures
import ctypes
import http.client
import json
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

HOST = os.environ.get("CHAT_UI_HOST", "127.0.0.1")
PORT = int(os.environ.get("CHAT_UI_PORT", "8080"))
VLLM_URL = os.environ.get("VLLM_URL", "http://127.0.0.1:8002").rstrip("/")
STATIC_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------
# Fast in-process NVML reader (no nvidia-smi subprocess spikes!)
# ---------------------------------------------------------------------------
class _NvmlMemory(ctypes.Structure):
    _fields_ = [
        ("total", ctypes.c_ulonglong),
        ("free", ctypes.c_ulonglong),
        ("used", ctypes.c_ulonglong),
    ]


class _NvmlUtilization(ctypes.Structure):
    _fields_ = [
        ("gpu", ctypes.c_uint),
        ("memory", ctypes.c_uint),
    ]


class NvmlReader:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._lib: ctypes.CDLL | None = None
        self._handle = ctypes.c_void_p()
        self._name = "Unknown GPU"
        try:
            lib = ctypes.CDLL("libnvidia-ml.so.1")
            if lib.nvmlInit_v2() == 0:
                h = ctypes.c_void_p()
                if lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h)) == 0:
                    buf = ctypes.create_string_buffer(96)
                    if lib.nvmlDeviceGetName(h, buf, ctypes.c_uint(96)) == 0:
                        self._name = buf.value.decode("utf-8", "ignore")
                    self._lib = lib
                    self._handle = h
        except Exception:
            self._lib = None

    def read(self) -> dict[str, Any]:
        if self._lib is None:
            return {"available": False}
        with self._lock:
            lib, h = self._lib, self._handle
            clk_gr = ctypes.c_uint()
            clk_mem = ctypes.c_uint()
            max_mem = ctypes.c_uint()
            max_gr = ctypes.c_uint()
            pstate = ctypes.c_uint()
            temp = ctypes.c_uint()
            pwr = ctypes.c_uint()
            pl = ctypes.c_uint()
            mem_off = ctypes.c_int()
            gpc_off = ctypes.c_int()
            mem = _NvmlMemory()
            util = _NvmlUtilization()

            lib.nvmlDeviceGetClockInfo(h, 0, ctypes.byref(clk_gr))
            lib.nvmlDeviceGetClockInfo(h, 2, ctypes.byref(clk_mem))
            lib.nvmlDeviceGetMaxClockInfo(h, 2, ctypes.byref(max_mem))
            lib.nvmlDeviceGetMaxClockInfo(h, 0, ctypes.byref(max_gr))
            lib.nvmlDeviceGetPerformanceState(h, ctypes.byref(pstate))
            lib.nvmlDeviceGetTemperature(h, 0, ctypes.byref(temp))
            lib.nvmlDeviceGetPowerUsage(h, ctypes.byref(pwr))
            lib.nvmlDeviceGetEnforcedPowerLimit(h, ctypes.byref(pl))
            lib.nvmlDeviceGetMemoryInfo(h, ctypes.byref(mem))
            lib.nvmlDeviceGetUtilizationRates(h, ctypes.byref(util))
            rc_mo = lib.nvmlDeviceGetMemClkVfOffset(h, ctypes.byref(mem_off))
            rc_go = lib.nvmlDeviceGetGpcClkVfOffset(h, ctypes.byref(gpc_off))

            p0_gbps = round(max_mem.value * 2.0 / 1000.0, 2)
            p1_clk = max(0, max_mem.value - 200)
            p1_gbps = round(p1_clk * 2.0 / 1000.0, 2)
            # 512-bit = 64 bytes/transfer
            theo_p0_gbs = round(p0_gbps * 64.0, 1)
            theo_p1_gbs = round(p1_gbps * 64.0, 1)

            return {
                "available": True,
                "name": self._name,
                "pstate": f"P{pstate.value}",
                "clk_gr_mhz": clk_gr.value,
                "max_gr_mhz": max_gr.value,
                "clk_mem_mhz": clk_mem.value,
                "max_mem_mhz": max_mem.value,
                "p0_gbps": p0_gbps,
                "p1_clk_mhz": p1_clk,
                "p1_gbps": p1_gbps,
                "theo_p0_gbs": theo_p0_gbs,
                "theo_p1_gbs": theo_p1_gbs,
                "mem_vf_offset_mhz": mem_off.value if rc_mo == 0 else None,
                "gpc_vf_offset_mhz": gpc_off.value if rc_go == 0 else None,
                "temp_c": temp.value,
                "power_w": round(pwr.value / 1000.0, 1),
                "power_limit_w": round(pl.value / 1000.0, 1),
                "vram_used_mib": round(mem.used / (1024**2), 1),
                "vram_free_mib": round(mem.free / (1024**2), 1),
                "vram_total_mib": round(mem.total / (1024**2), 1),
                "gpu_util_pct": util.gpu,
                "mem_util_pct": util.memory,
            }


NVML = NvmlReader()


def read_host_ram() -> dict[str, float]:
    info: dict[str, int] = {}
    try:
        with open("/proc/meminfo", "r", encoding="utf-8") as f:
            for ln in f:
                k, _, rest = ln.partition(":")
                if k in ("MemTotal", "MemAvailable", "MemFree", "SwapTotal", "SwapFree"):
                    parts = rest.strip().split()
                    if parts:
                        info[k] = int(parts[0])  # KiB
    except Exception:
        return {}
    tot = info.get("MemTotal", 0) / (1024**2)
    avail = info.get("MemAvailable", 0) / (1024**2)
    return {
        "total_gib": round(tot, 2),
        "available_gib": round(avail, 2),
        "used_gib": round(max(0.0, tot - avail), 2),
    }


# ---------------------------------------------------------------------------
# vLLM Prometheus /metrics & /v1/models parser
# ---------------------------------------------------------------------------
_RE_METRIC_VAL = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(\{[^}]*\})?\s+([0-9eE.+\-]+|NaN|Inf)")
_RE_KV_LABEL = re.compile(r'([a-zA-Z_][a-zA-Z0-9_]*)="([^"]*)"')


def fetch_vllm_metrics(timeout: float = 1.5) -> dict[str, Any]:
    out: dict[str, Any] = {
        "online": False,
        "drafts": 0,
        "draft_tokens": 0,
        "accepted_tokens": 0,
        "per_pos": {},
        "kv_usage_pct": 0.0,
        "running": 0,
        "waiting": 0,
        "prefix_hits": 0.0,
        "prefix_queries": 0.0,
        "kv_info": {},
    }
    try:
        with urllib.request.urlopen(f"{VLLM_URL}/metrics", timeout=timeout) as r:
            text = r.read().decode("utf-8", "ignore")
    except Exception:
        return out

    out["online"] = True
    for ln in text.splitlines():
        if not ln or ln[0] == "#":
            continue
        m = _RE_METRIC_VAL.match(ln)
        if not m:
            continue
        name, lbls_raw, val_s = m.group(1), m.group(2) or "", m.group(3)
        try:
            val = float(val_s)
        except ValueError:
            continue
        if name == "vllm:spec_decode_num_drafts_total":
            out["drafts"] += int(val)
        elif name == "vllm:spec_decode_num_draft_tokens_total":
            out["draft_tokens"] += int(val)
        elif name == "vllm:spec_decode_num_accepted_tokens_total":
            out["accepted_tokens"] += int(val)
        elif name == "vllm:spec_decode_num_accepted_tokens_per_pos_total":
            lm = dict(_RE_KV_LABEL.findall(lbls_raw))
            if "position" in lm:
                pos = int(lm["position"])
                out["per_pos"][pos] = out["per_pos"].get(pos, 0) + int(val)
        elif name == "vllm:kv_cache_usage_perc":
            out["kv_usage_pct"] = round(val * 100.0, 2)
        elif name == "vllm:num_requests_running":
            out["running"] = int(val)
        elif name == "vllm:num_requests_waiting":
            out["waiting"] = int(val)
        elif name == "vllm:prefix_cache_hits_total":
            out["prefix_hits"] += val
        elif name == "vllm:prefix_cache_queries_total":
            out["prefix_queries"] += val
        elif name == "vllm:cache_config_info":
            out["kv_info"] = dict(_RE_KV_LABEL.findall(lbls_raw))
    return out


_MODEL_CACHE: dict[str, Any] = {"ts": 0.0, "data": None}


def fetch_model_info() -> dict[str, Any]:
    now = time.monotonic()
    if _MODEL_CACHE["data"] is not None and (now - _MODEL_CACHE["ts"]) < 10.0:
        return _MODEL_CACHE["data"]
    try:
        with urllib.request.urlopen(f"{VLLM_URL}/v1/models", timeout=1.5) as r:
            d = json.loads(r.read())
        items = d.get("data") or []
        if items:
            res = {
                "id": items[0].get("id", ""),
                "max_model_len": items[0].get("max_model_len", 0),
                "root": items[0].get("root", ""),
            }
            _MODEL_CACHE["ts"] = now
            _MODEL_CACHE["data"] = res
            return res
    except Exception:
        _MODEL_CACHE["data"] = None
    return {}


def compute_spec_delta(m0: dict[str, Any], m1: dict[str, Any], decode_s: float) -> dict[str, Any]:
    d_drafts = max(0, m1.get("drafts", 0) - m0.get("drafts", 0))
    d_dtok = max(0, m1.get("draft_tokens", 0) - m0.get("draft_tokens", 0))
    d_acc = max(0, m1.get("accepted_tokens", 0) - m0.get("accepted_tokens", 0))
    positions = sorted(set(m0.get("per_pos", {})) | set(m1.get("per_pos", {})))
    per_pos_pct = []
    for p in positions:
        dp = max(0, m1.get("per_pos", {}).get(p, 0) - m0.get("per_pos", {}).get(p, 0))
        per_pos_pct.append(round(100.0 * dp / d_drafts, 1) if d_drafts > 0 else 0.0)
    al = round(1.0 + (d_acc / d_drafts), 2) if d_drafts > 0 else None
    acc_pct = round(100.0 * d_acc / d_dtok, 1) if d_dtok > 0 else None
    steps_s = round(d_drafts / decode_s, 1) if (d_drafts > 0 and decode_s > 0.005) else None
    ms_step = round(1000.0 * decode_s / d_drafts, 2) if (d_drafts > 0 and decode_s > 0.005) else None
    return {
        "draft_steps": d_drafts,
        "draft_tokens": d_dtok,
        "accepted_tokens": d_acc,
        "avg_accept_len": al,
        "accept_rate_pct": acc_pct,
        "p0_pct": per_pos_pct[0] if per_pos_pct else None,
        "per_pos_pct": per_pos_pct,
        "steps_per_sec": steps_s,
        "ms_per_step": ms_step,
    }


def _vllm_host_port() -> tuple[str, int]:
    parsed = urllib.parse.urlparse(VLLM_URL)
    return parsed.hostname or "127.0.0.1", parsed.port or 8002


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------
class ChatUIHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        # Quiet normal polling logs; keep errors visible
        if args and isinstance(args[0], str) and "/api/telemetry" in args[0]:
            return
        super().log_message(format, *args)

    def _send_json(self, obj: Any, status: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _read_body_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        if path in ("/", "/index.html"):
            html_path = STATIC_DIR / "index.html"
            raw = html_path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            self.wfile.write(raw)
            return
        if path == "/api/health":
            self._send_json({"ok": True, "vllm_url": VLLM_URL})
            return
        if path == "/api/telemetry":
            m = fetch_vllm_metrics(timeout=1.2)
            mi = fetch_model_info() if m["online"] else {}
            drafts = m["drafts"]
            per_pos_pct = []
            for p in sorted(m["per_pos"]):
                per_pos_pct.append(round(100.0 * m["per_pos"][p] / drafts, 1) if drafts > 0 else 0.0)
            prefix_pct = (
                round(100.0 * m["prefix_hits"] / m["prefix_queries"], 1)
                if m["prefix_queries"] > 0
                else 0.0
            )
            kv_info = m.get("kv_info") or {}
            payload = {
                "ts": time.time(),
                "gpu": NVML.read(),
                "ram": read_host_ram(),
                "vllm": {
                    "online": m["online"],
                    "url": VLLM_URL,
                    "model_id": mi.get("id") or "RadixArk/Qwen4-35B-A3B-NVFP4",
                    "max_model_len": mi.get("max_model_len", 131072),
                    "kv_usage_pct": m["kv_usage_pct"],
                    "kv_size_tokens": int(kv_info["kv_cache_size_tokens"])
                    if "kv_cache_size_tokens" in kv_info
                    else None,
                    "kv_max_concurrency": round(float(kv_info["kv_cache_max_concurrency"]), 2)
                    if "kv_cache_max_concurrency" in kv_info
                    else None,
                    "kv_dtype": kv_info.get("cache_dtype"),
                    "kv_block_size": kv_info.get("block_size"),
                    "num_gpu_blocks": kv_info.get("num_gpu_blocks"),
                    "mamba_dtype": kv_info.get("mamba_ssm_cache_dtype"),
                    "running": m["running"],
                    "waiting": m["waiting"],
                    "prefix_hit_rate_pct": prefix_pct,
                    "spec_drafts": drafts,
                    "spec_accept_len": round(1.0 + m["accepted_tokens"] / drafts, 2)
                    if drafts > 0
                    else None,
                    "spec_accept_pct": round(100.0 * m["accepted_tokens"] / m["draft_tokens"], 1)
                    if m["draft_tokens"] > 0
                    else None,
                    "spec_per_pos_pct": per_pos_pct,
                },
            }
            self._send_json(payload)
            return
        self._send_json({"error": "Not found"}, 404)

    def do_POST(self) -> None:
        path = urllib.parse.urlparse(self.path).path
        if path == "/api/chat":
            self._handle_chat_stream()
            return
        if path == "/api/parallel_bench":
            self._handle_parallel_bench()
            return
        self._send_json({"error": "Not found"}, 404)

    def _write_sse(self, data_str: str, event: str | None = None) -> bool:
        try:
            chunk = b""
            if event:
                chunk += f"event: {event}\n".encode("utf-8")
            chunk += f"data: {data_str}\n\n".encode("utf-8")
            self.wfile.write(chunk)
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, OSError):
            return False

    def _handle_chat_stream(self) -> None:
        try:
            req_body = self._read_body_json()
        except Exception as exc:
            self._send_json({"error": f"Invalid JSON: {exc}"}, 400)
            return

        # Enforce streaming + usage so metrics are exact
        mi = fetch_model_info()
        model_id = req_body.get("model") or mi.get("id") or "RadixArk/Qwen4-35B-A3B-NVFP4"
        max_ctx = int(mi.get("max_model_len") or 131072)
        upstream_payload = dict(req_body)
        upstream_payload["model"] = model_id
        upstream_payload["stream"] = True
        upstream_payload["stream_options"] = {"include_usage": True}
        # Auto/Max mode: omit max_tokens when empty/0 or >= max_model_len so vLLM
        # grants full remaining context (max_model_len - prompt_tokens) without HTTP 400.
        mt = upstream_payload.get("max_tokens")
        if mt is None or mt == "" or (isinstance(mt, (int, float)) and (mt <= 0 or mt >= max_ctx)):
            upstream_payload.pop("max_tokens", None)

        m0 = fetch_vllm_metrics(timeout=1.2)
        if not m0["online"]:
            self._send_json({"error": f"vLLM offline at {VLLM_URL} (still starting?)"}, 503)
            return

        host, port = _vllm_host_port()
        raw_body = json.dumps(upstream_payload, ensure_ascii=False).encode("utf-8")
        conn = http.client.HTTPConnection(host, port, timeout=300)
        t_start = time.perf_counter()
        try:
            conn.request(
                "POST",
                "/v1/chat/completions",
                body=raw_body,
                headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
            )
            resp = conn.getresponse()
        except Exception as exc:
            conn.close()
            self._send_json({"error": f"Cannot reach vLLM: {exc}"}, 502)
            return

        if resp.status != 200:
            err_txt = resp.read().decode("utf-8", "ignore")
            conn.close()
            self._send_json({"error": f"vLLM HTTP {resp.status}: {err_txt[:600]}"}, resp.status)
            return

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache, no-store")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()
        self.close_connection = True

        t_first: float | None = None
        prompt_tokens = 0
        cached_tokens = 0
        completion_tokens = 0
        reasoning_chunks = 0
        content_chunks = 0
        aborted = False
        finish_reason = None

        # Sample peak GPU watts/temp lightly during long prefills/generations via NVML ctypes
        stop_ev = threading.Event()
        peak = {"pwr": 0.0, "temp": 0, "gr": 0, "mem": 0}

        def _watch_gpu() -> None:
            # Fast initial offset + 60 ms polling catches real power even on short <250 ms replies
            stop_ev.wait(0.02)
            while not stop_ev.is_set():
                g = NVML.read()
                if g.get("available"):
                    if g["power_w"] > peak["pwr"]:
                        peak["pwr"] = g["power_w"]
                    if g["temp_c"] > peak["temp"]:
                        peak["temp"] = g["temp_c"]
                    if g["clk_gr_mhz"] > peak["gr"]:
                        peak["gr"] = g["clk_gr_mhz"]
                    if g["clk_mem_mhz"] > peak["mem"]:
                        peak["mem"] = g["clk_mem_mhz"]
                stop_ev.wait(0.06)

        wt = threading.Thread(target=_watch_gpu, daemon=True)
        wt.start()

        try:
            while True:
                raw_ln = resp.readline()
                if not raw_ln:
                    break
                ln = raw_ln.decode("utf-8", "ignore").strip()
                if not ln.startswith("data: "):
                    continue
                payload = ln[6:]
                if payload == "[DONE]":
                    break
                try:
                    obj = json.loads(payload)
                except json.JSONDecodeError:
                    continue
                usage = obj.get("usage")
                if usage:
                    prompt_tokens = usage.get("prompt_tokens", prompt_tokens) or prompt_tokens
                    completion_tokens = (
                        usage.get("completion_tokens", completion_tokens) or completion_tokens
                    )
                    ptd = usage.get("prompt_tokens_details") or {}
                    cached_tokens = ptd.get("cached_tokens", cached_tokens) or cached_tokens
                choices = obj.get("choices") or []
                if choices:
                    fr = choices[0].get("finish_reason")
                    if fr:
                        finish_reason = fr
                    delta = choices[0].get("delta") or {}
                    rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    ct = delta.get("content") or ""
                    if rc:
                        reasoning_chunks += 1
                    if ct:
                        content_chunks += 1
                    if (rc or ct) and t_first is None:
                        t_first = time.perf_counter()
                if not self._write_sse(payload):
                    aborted = True
                    break
        except (BrokenPipeError, ConnectionResetError, socket.timeout, OSError):
            aborted = True
        finally:
            stop_ev.set()
            wt.join(timeout=0.5)
            conn.close()

        t_end = time.perf_counter()
        if not aborted:
            m1 = fetch_vllm_metrics(timeout=1.2)
            ttft_s = (t_first - t_start) if t_first is not None else (t_end - t_start)
            total_s = max(0.001, t_end - t_start)
            decode_s = max(0.001, (t_end - t_first) if t_first is not None else 0.001)
            est_ct = completion_tokens or (reasoning_chunks + content_chunks)
            # Match bench_suite_qwen4.py formula: completion_tokens / (t_end - t_first)
            decode_tps = round(max(1, est_ct - 1) / decode_s, 1) if est_ct > 1 else round(est_ct / total_s, 1)
            if completion_tokens >= 16:
                decode_tps = round(completion_tokens / decode_s, 1)
            prefill_tps = round(prompt_tokens / max(0.001, ttft_s), 0) if prompt_tokens > 0 else None
            uncached_prompt = max(0, prompt_tokens - cached_tokens)
            spec = compute_spec_delta(m0, m1, decode_s)
            tel_event = {
                "ttft_ms": round(ttft_s * 1000.0, 1),
                "decode_ms": round(decode_s * 1000.0, 1),
                "total_ms": round(total_s * 1000.0, 1),
                "prompt_tokens": prompt_tokens,
                "cached_tokens": cached_tokens,
                "uncached_tokens": uncached_prompt,
                "completion_tokens": completion_tokens,
                "prefill_tps": int(prefill_tps) if prefill_tps is not None else None,
                "decode_tps": decode_tps,
                "e2e_tps": round(completion_tokens / total_s, 1) if completion_tokens else None,
                "finish_reason": finish_reason,
                "peak_power_w": round(peak["pwr"], 1),
                "peak_temp_c": peak["temp"],
                "peak_clk_gr_mhz": peak["gr"],
                "peak_clk_mem_mhz": peak["mem"],
                "kv_usage_pct": m1.get("kv_usage_pct", 0.0),
                **spec,
            }
            self._write_sse(json.dumps(tel_event), event="telemetry")
            self._write_sse("[DONE]")

    def _handle_parallel_bench(self) -> None:
        try:
            body = self._read_body_json()
        except Exception as exc:
            self._send_json({"error": str(exc)}, 400)
            return

        c = max(1, min(4, int(body.get("concurrency", 2))))
        max_tokens = max(32, min(1024, int(body.get("max_tokens", 256))))
        thinking = bool(body.get("enable_thinking", False))
        prompt_base = body.get(
            "prompt",
            "Write a clear, dense technical note explaining C++20 move semantics, NRVO, cache-friendly struct-of-arrays layouts, and lock-free atomics.",
        )
        mi = fetch_model_info()
        model_id = mi.get("id") or "RadixArk/Qwen4-35B-A3B-NVFP4"
        m0 = fetch_vllm_metrics(timeout=1.5)
        if not m0["online"]:
            self._send_json({"error": "vLLM offline"}, 503)
            return

        nonce_base = int(time.time() * 1000) % 1_000_000

        def _one(idx: int) -> dict[str, Any]:
            host, port = _vllm_host_port()
            payload = {
                "model": model_id,
                "messages": [
                    {"role": "user", "content": f"[bench-c{c}-{nonce_base}-{idx}] {prompt_base}"}
                ],
                "temperature": 0.0,
                "seed": 42,
                "max_tokens": max_tokens,
                "stream": True,
                "stream_options": {"include_usage": True},
                "chat_template_kwargs": {"enable_thinking": thinking},
            }
            conn = http.client.HTTPConnection(host, port, timeout=180)
            t0 = time.perf_counter()
            tf = None
            ct = 0
            try:
                conn.request(
                    "POST",
                    "/v1/chat/completions",
                    body=json.dumps(payload).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                )
                r = conn.getresponse()
                while True:
                    ln = r.readline()
                    if not ln:
                        break
                    s = ln.decode("utf-8", "ignore").strip()
                    if not s.startswith("data: "):
                        continue
                    p = s[6:]
                    if p == "[DONE]":
                        break
                    d = json.loads(p)
                    if d.get("usage"):
                        ct = d["usage"].get("completion_tokens", ct) or ct
                    ch = d.get("choices") or []
                    if ch:
                        dl = ch[0].get("delta") or {}
                        if (dl.get("content") or dl.get("reasoning_content") or dl.get("reasoning")) and tf is None:
                            tf = time.perf_counter()
            finally:
                conn.close()
            t1 = time.perf_counter()
            ttft_ms = ((tf or t1) - t0) * 1000.0
            dec_s = max(0.001, t1 - (tf or t0))
            return {
                "idx": idx,
                "tokens": ct,
                "ttft_ms": round(ttft_ms, 1),
                "decode_tps": round(ct / dec_s, 1),
                "wall_s": round(t1 - t0, 3),
            }

        tw0 = time.perf_counter()
        with concurrent.futures.ThreadPoolExecutor(max_workers=c) as ex:
            results = list(ex.map(_one, range(c)))
        tw = max(0.001, time.perf_counter() - tw0)
        m1 = fetch_vllm_metrics(timeout=1.5)
        tot_tok = sum(r["tokens"] for r in results)
        avg_per_stream = round(sum(r["decode_tps"] for r in results) / c, 1)
        avg_ttft = round(sum(r["ttft_ms"] for r in results) / c, 1)
        spec = compute_spec_delta(m0, m1, tw)
        self._send_json(
            {
                "concurrency": c,
                "max_tokens": max_tokens,
                "wall_s": round(tw, 3),
                "total_tokens": tot_tok,
                "aggregate_tps": round(tot_tok / tw, 1),
                "per_stream_tps": avg_per_stream,
                "avg_ttft_ms": avg_ttft,
                "streams": results,
                **spec,
            }
        )


def main() -> None:
    server = ThreadingHTTPServer((HOST, PORT), ChatUIHandler)
    server.daemon_threads = True
    print(f"Qwen4 Studio Chat UI listening on http://{HOST}:{PORT} -> vLLM {VLLM_URL}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
