#!/usr/bin/env python3
"""Run the full deterministic quality benchmark suite on the original unquantized
Qwen/Qwen4-35B-A3B (full BF16) using a single Modal B200 (180 GiB).

Reuses the exact same modal.Image spec as modal_ppl_qwen4_bf16.py so the already-cached
vllm/vllm-openai:cu135-nightly image layer builds in 0s. Zero hardcoded credentials.
"""

import gzip
import json
from pathlib import Path
import modal

MODEL_ID = "Qwen/Qwen4-35B-A3B"

# Keep BYTE-IDENTICAL to modal_ppl_qwen4_bf16.py to hit cached Modal image layer!
image = (
    modal.Image.from_registry("vllm/vllm-openai:cu135-nightly", add_python="3.12")
    .entrypoint([])
    .env({
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "HF_XET_HIGH_PERFORMANCE": "1",
        "TOKENIZERS_PARALLELISM": "false",
        "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
    })
)

app = modal.App("qwen4-35b-bf16-full-eval", image=image)


@app.function(
    gpu="B200",
    memory=131072,
    cpu=16,
    timeout=1500,  # 25 min hard safety ceiling
)
def eval_bf16_full(suite_gz: bytes, client_src: str) -> bytes:
    import glob
    import os
    import shutil
    import subprocess
    import sys
    import threading
    import time
    import urllib.request

    t_job = time.perf_counter()
    os.environ["HF_HOME"] = "/tmp/hf_cache"
    os.makedirs("/tmp/hf_cache", exist_ok=True)
    Path("/tmp/run_eval_client.py").write_text(client_src, encoding="utf-8")
    Path("/tmp/suite.json.gz").write_bytes(suite_gz)

    # Locate preinstalled vLLM interpreter
    vllm_py = None
    for cand in ("/usr/bin/python3", "/opt/venv/bin/python3", "/opt/venv/bin/python", "/usr/local/bin/python3", sys.executable):
        if cand and os.path.exists(cand):
            r = subprocess.run([cand, "-c", "import vllm, huggingface_hub; print(vllm.__version__)"], capture_output=True, text=True)
            if r.returncode == 0:
                vllm_py = cand
                vllm_ver = r.stdout.strip()
                print(f"Found vLLM Python: {cand} (vllm {vllm_ver})", flush=True)
                break
    if vllm_py is None:
        vllm_bin = shutil.which("vllm")
        if vllm_bin:
            fl = open(vllm_bin, "rb").readline().decode("utf-8", "ignore").strip()
            if fl.startswith("#!"):
                vllm_py = fl[2:].strip().split()[0]
    if vllm_py is None:
        raise RuntimeError(f"Could not find vLLM python: {glob.glob('/**/site-packages/vllm/__init__.py', recursive=True)}")

    gpu_info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
        text=True,
    ).strip()
    ver_info = subprocess.check_output(
        [vllm_py, "-c", "import vllm, torch; print(f'vllm={vllm.__version__} torch={torch.__version__}')"],
        text=True,
    ).strip()
    print(f"=== CONTAINER: {gpu_info} | {ver_info} ===", flush=True)

    print(f"\n=== DOWNLOADING {MODEL_ID} ===", flush=True)
    t_dl = time.perf_counter()
    local_dir = "/tmp/qwen4_bf16"
    subprocess.run(
        [
            vllm_py, "-c",
            f"from huggingface_hub import snapshot_download; "
            f"snapshot_download(repo_id={MODEL_ID!r}, local_dir={local_dir!r}, max_workers=16)",
        ],
        check=True,
    )
    dl_s = round(time.perf_counter() - t_dl, 1)
    du_out = subprocess.check_output(["du", "-sh", local_dir], text=True).strip()
    print(f"Downloaded {du_out} in {dl_s}s", flush=True)

    cfg = json.loads(Path(local_dir, "config.json").read_text(encoding="utf-8"))
    tc = cfg.get("text_config", cfg)
    qcfg = cfg.get("quantization_config") or tc.get("quantization_config")
    print(f"Config dtype={tc.get('dtype') or tc.get('torch_dtype')} quant={qcfg} layers={tc.get('num_hidden_layers')}", flush=True)

    cmd = [
        vllm_py, "-m", "vllm.entrypoints.openai.api_server",
        "--model", local_dir,
        "--served-model-name", MODEL_ID,
        "--trust-remote-code",
        "--language-model-only",
        "--dtype", "bfloat16",
        "--kv-cache-dtype", "auto",
        "--mamba-ssm-cache-dtype", "float32",
        "--max-model-len", "10240",
        "--max-num-seqs", "32",
        "--max-num-batched-tokens", "16384",
        "--gpu-memory-utilization", "0.92",
        "--enforce-eager",
        "--no-enable-prefix-caching",
        "--host", "127.0.0.1",
        "--port", "8010",
    ]
    print("Launching vLLM:", " ".join(cmd), flush=True)
    t_srv = time.perf_counter()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    logs: list[str] = []

    def _pump() -> None:
        assert proc.stdout is not None
        for ln in proc.stdout:
            logs.append(ln)
            if any(k in ln for k in ("Model loading took", "GPU KV cache", "ERROR", "Error", "PLE", "utils.py:415", "Application startup complete")):
                print(f"[vllm] {ln.rstrip()[:280]}", flush=True)

    threading.Thread(target=_pump, daemon=True).start()
    ready = False
    for _ in range(240):  # up to 480s startup allowance
        if proc.poll() is not None:
            print("".join(logs[-50:]), flush=True)
            raise RuntimeError(f"vLLM exited early rc={proc.returncode}")
        try:
            with urllib.request.urlopen("http://127.0.0.1:8010/v1/models", timeout=2) as r:
                if r.status == 200:
                    ready = True
                    break
        except Exception:
            pass
        time.sleep(2.0)
    if not ready:
        print("".join(logs[-50:]), flush=True)
        proc.kill()
        raise RuntimeError("Timed out waiting for vLLM BF16 server")
    srv_s = round(time.perf_counter() - t_srv, 1)
    print(f"vLLM BF16 READY in {srv_s}s!", flush=True)

    try:
        sys.path.insert(0, "/tmp")
        import run_eval_client  # type: ignore

        suite = json.loads(gzip.decompress(suite_gz).decode("utf-8"))
        res = run_eval_client.run_suite(
            base_url="http://127.0.0.1:8010",
            model=MODEL_ID,
            label="Qwen4-35B-A3B_ORIGINAL_BF16_B200",
            suite=suite,
            ppl_workers_2k=4,
            ppl_workers_8k=2,
            mc_workers=24,
            gen_workers=24,
            extra_meta={
                "gpu": gpu_info,
                "versions": ver_info,
                "disk_size": du_out,
                "quantization_config": qcfg,
                "download_s": dl_s,
                "vllm_boot_s": srv_s,
                "b200_total_s": round(time.perf_counter() - t_job, 1),
            },
        )
        res["meta"]["b200_total_s"] = round(time.perf_counter() - t_job, 1)
        raw = json.dumps(res, ensure_ascii=False).encode("utf-8")
        gz = gzip.compress(raw, compresslevel=5)
        print(f"DONE on B200 in {res['meta']['b200_total_s']}s | payload={len(gz)/1024/1024:.2f} MB gz", flush=True)
        return gz
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except Exception:
            proc.kill()


@app.local_entrypoint()
def main(
    suite: str = "./full_eval_suite.json.gz",
    client: str = "scripts/eval/run_eval_client.py",
    out: str = "./full_results_bf16_b200.json.gz",
):
    suite_gz = Path(suite).read_bytes()
    client_src = Path(client).read_text(encoding="utf-8")
    print(f"Uploading suite ({len(suite_gz)/1024:.1f} KB gz) -> Modal B200 ...", flush=True)
    res_gz = eval_bf16_full.remote(suite_gz, client_src)
    Path(out).write_bytes(res_gz)
    print(f"Saved B200 BF16 full results -> {out} ({len(res_gz)/1024/1024:.2f} MB gz)")
