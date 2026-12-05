# Qwen4-35B-A3B-NVFP4 + DFlash2 on a Single RTX 5090 (vLLM `sm_120` Tuning)

> **Unmodified RadixArk disk weights** · **`142K → 824,777` tokens KV cache (`5.79×`)** · **`10.0 ms → 5.7–5.9 ms/step` (`632.6 tok/s` AVG `c=1`, up to `948.8 tok/s` JSON / `1,020 tok/s` `MATH-500` `c=2` / `1,448.7 tok/s` `c=8`)** · **`31.3–31.8K tok/s` cold real-code prefill (`36.6K tok/s` synthetic, `125K` Needle EXACT in `3.58 s`)** · **Verified `+1.39%` PPL vs. original unquantized `BF16` (`427.8K` tok), `93.9%` `HumanEval`, `47/50` `MATH-500` L4–L5 tie** — all on a **single 32 GiB RTX 5090** (`PCIe 4.0 x16`, 6-core Ryzen 5 5600, 62 GiB host RAM).

No third-party repacked model formats, no disk weight mutation, and no runtime loss of `temp=0` determinism. Everything lives as 11 clean, non-overlapping patches over vLLM & FlashInfer, a single hybrid Triton FP8 kernel, launch/benchmark scripts, an offline Chat UI with in-process NVML telemetry, and a verified `systemd` VF-offset service.

---

## Headline Progression (Unmodified Disk Weights, `DFlash2 K=7`, `131,072` Context, `temp=0`, Uncached)

| Run | Key Changes | KV Pool (`tok` / `131K×`) | Step `c=1` (`st/s`) | `AVG c=1` | `prose` | `conv` | `code-lru` | `struct-json` | `gsm8k` | `math` | `c=4` | `c=8` | Prefill `16.8K` / `69K` | Needle `111.2K` | Free VRAM post-111K |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|
| **Start** | Stock vLLM + PR #66787 (`b12x` unshared) | `142,414` (`1.09×`) | `~10.1 ms` | — | `244.3`* | — | `315.6`* | `483.0`* | `307.5`* | — | `424.6` | `504.3` | `17,412` / `17,907` | — | `311 MiB` |
| **Baseline** | Shared `b12x` workspace (`-2.82 GiB`) + `_fc2_input_scale` fix | `297,432` (`2.27×`) | `10.0 ms` (`100`) | `357.2` | `209.3` | `239.4` | `308.3` | `550.6` | `339.2` | `496.7` | `630.9` | `748.3` | `17,313` / `17,633` | `6.21 s` | `378 MiB` |
| **Run C** | `NVFP4` QSA KV + THP PLE + `HcUp` `sm_120` + shared BF16 `lm_head` | `532,039` (`4.06×`) | `9.6–9.7 ms` (`104`) | `379.7` | `225.2` | `242.2` | `333.8` | `562.5` | `365.3` | `549.5` | `671.6` | `1,185.8` | `20,495` / `20,768` | `5.28 s` | `455 MiB` |
| **Run D** | Separate `draft_lm_head=nvfp4` *(prose AL regressed `2.15→1.91`)* | `505,966` (`3.86×`) | `9.1–9.2 ms` (`109`) | `394.6` | `209.1` | `260.3` | `336.2` | `608.8` | `409.2` | `543.6` | `691.0` | `1,259.7` | `20,244` / `20,498` | `5.32 s` | `433 MiB` |
| **Run E** | `SM120_SKINNY_GEMM` + `HcDownSilu sk=2` + shared FP8 Marlin `lm_head` | `572,911` (`4.37×`) | `7.0–7.1 ms` (`142`) | `514.6` | `294.7` | `310.1` | `473.5` | `807.9` | `506.3` | `695.0` | `749.9` | `1,414.4` | `19,439` / `19,671` | `5.57 s` | `507 MiB` |
| **Run F1** | Online FP8 `s6` + hybrid Triton W8A16 (`M≤32`) + `b12x mac=136`, `b=2048` | `691,299` (`5.27×`) | `6.3–6.4 ms` (`158`) | `559.2` | `302.6` | `318.6` | `461.7` | `859.2` | `690.5` | `804.1` | `722.6` | `1,377.9` | `18,109` / `18,501` | `5.93 s` | `596 MiB` |
| **Run F3** | Hybrid Triton W8A16 (`M≤24`), **`batch=4096`** (`Cutlass` FP8 W8A8 prefill) | `612,831` (`4.68×`) | `6.4–6.6 ms` (`155`) | `551.5` | `286.8` | `367.1` | `462.1` | `841.1` | `531.4` | `820.5` | `801.0` | `1,273.0` | `34,844` / `33,979` | `3.36 s` | `726 MiB` |
| **Run F3 + OC** | + Verified GDDR7 `31.0 Gbps` (`NVML +3000`, zero ECC retry) | `612,831` (`4.68×`) | `5.96–6.1 ms` (`166`) | `569.7`† | `306.5` | `379.7` | `485.1` | `862.3` | `584.7` | `799.8` | `869.3`† | **`1,448.7`** | `34,842` / `34,612` | `3.30 s` | `717 MiB` |
| **Run G** | + THP UVA `embed_tokens` + `CandidateSelector` (`-1.18 GiB` bit-exact) + `DFlash2` dense FP8 (`-220 MiB`) | `801,073` (`6.11×`) | `6.0 ms` (`166`) | `620.2` | **`334.2`** | `375.4` | `549.5` | `905.4` | **`693.1`** | `863.7` | `800.6` | `1,392.5` | `34,644` / `34,614` | `3.28 s` | `469 MiB` |
| **Run G + GPC** | + `NVML GPC +200 MHz` *(unchanged factory `600 W` VBIOS cap)* | `801,073` (`6.11×`) | **`5.7–5.9 ms` (`172`)** | **`632.6`** | `314.8` | **`388.0`** | **`579.2`** | **`948.8`** | `673.1` | **`891.7`** | `856.4` | `1,434.6` | **`36,554` / `36,524`** | **`3.09 s`** | `469 MiB` |
| **Run G2 (default)** | Same as Run G + GPC, `max_num_seqs=4`, graphs `[1,2,4,8,16,24,32]` (`0.22 GiB`) | **`824,777` (`6.29×`)** | `5.8–6.0 ms` (`166–172`) | *(see below)* | — | — | — | — | — | — | `674–856` | *(cap `c=4`)* | `34,911` @ `125K` | **`3.58 s` @ `124.9K`** | **`317 MiB` @ `125K`** |

<sup>*Early prompt set. †Same-server A/B sweep hit `587.3 tok/s` AVG `c=1` and `922.2 tok/s` `c=4`. All Needle rows verified EXACT match (`COBALT-7492-SIGMA` / `COBALT-5917-SIGMA`). All post-Run-E runs verified `0 NVRM: Xid` and `temp=0` bit-exact determinism. Full raw transcripts live under [`logs/`](logs/).</sup>

---

## Exact Model Weights & Checksums (Zero Disk Modifications)

Both checkpoints are served directly from original Hugging Face `.safetensors` files with **zero weight repacking on disk**. Online FP8 quantization (`fp8_per_channel`) runs in-memory during startup (`~0.12 s`).

| Role | Checkpoint | Format on Disk | Producer | Shards / Size | Architecture |
|---|---|---|---|---|---|
| **Target LM** | `RadixArk/Qwen4-35B-A3B-NVFP4` (`--language-model-only`) | ModelOpt `MIXED_PRECISION` (`group_0`: NVFP4 `E2M1` + `FP8_E4M3` group-16 scales on 40×256 routed experts; `group_1`: `FP8_E4M3` PLE n-gram table; all dense/attn/embed/`lm_head`/shared-expert/HC in `BF16`) | `modelopt 0.48.0` | `11` shards / `44 GiB` (`43.66 GiB`) | `qwen4_moe_text`, `40` layers (`30` Gated DeltaNet `linear_attention` + `10` QSA sparse `full_attention`), `256` experts (`top-8` active) + `1` shared expert, `hidden=2048`, `moe_inter=512`, `hc_count=4`, `hc_lowrank=256`, `vocab=248,320`, `tie_word_embeddings=false`, `max_position_embeddings=1,048,576` |
| **Drafter** | `RadixArk/Qwen4-35B-A3B-Dflash2` | `BF16` (`online fp8_per_channel` applied to 16 dense projections at load in Run G) | — | `1` shard / `754 MiB` (`0.74 GiB`) | `DFlash2Qwen3ForCausalLM`, `5` dense GQA `sliding_attention` layers (`window=2048`), `block_size=8` (`K=7`), `target_layer_ids=[19,23,27,31,35]`, `conv_kernel_size=2`, `conv_group_size=16`, `selector_rank=256`, `selector_top_k=16`, shares target `embed_tokens` & `lm_head` |

### SHA-256 Fingerprints
```text
# RadixArk/Qwen4-35B-A3B-NVFP4
a8ef46632c62dbc4a69372d806da844df0a7add1da899a8c9d4b973666f684e7  config.json
d9a3a102b669ec1be69fb9fd532e4f8dab63a6505240c677ae3a276ab215294c  model.safetensors.index.json
dacf3dea8f63a9bc102a4b87368266b19af6a5d1a15284921ce8e1f2902fe228  hf_quant_config.json
fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc  generation_config.json

# RadixArk/Qwen4-35B-A3B-Dflash2
62812584d0cb5a1824a8141d7996cd546a97df952fe785a8e6e0c07e96a0801f  config.json
50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d  model.safetensors
```

### Runtime Memory Placement (Run G2)
- **Target routed experts (40 × 256):** `15.00 GiB` NVFP4 (`U8`) + `1.875 GiB` `FP8_E4M3` block scales in **VRAM** *(note: the extra `1.500 GiB` BF16 expert tensors in the checkpoint belong to `mtp.layers.0` and are not loaded when serving DFlash2)*.
- **Target PLE n-gram table (`layers.1.ple`):** `19.07 GiB` `FP8_E4M3` in **THP pinned host RAM** (CUDA UVA, `6.1 µs` fetch hidden under Layer 0).
- **Target `embed_tokens` (shared with DFlash2):** `970.0 MiB` `BF16` → **THP pinned host RAM** (CUDA UVA, **`2.0 MiB` VRAM**, bit-exact, `8.36 µs` @ `M=8` / `12.58 µs` @ `M=64` over PCIe 4.0 x16).
- **DFlash2 `CandidateSelector` codebooks (`predecessor` + `successor`):** `242.5 MiB` `BF16` → **THP pinned host RAM** (CUDA UVA, bit-exact).
- **Target dense `s6` + `lm_head`:** Online `fp8_per_channel` (`*lm_head`, `*linear_attn.{in_proj_qkvz,out_proj}`, `*self_attn.{qkv_proj,o_proj}`, `*indexer.index_qk_proj`, `*ple.kv_proj`).
- **DFlash2 dense (16 layers):** Online `fp8_per_channel` (`*mlp.{gate_up_proj,down_proj}`, `*self_attn.o_proj`, `*fc`; `qkv_proj` kept BF16 for fused KV projection).
- **Target `hyper_connection` (`678 MiB`), `shared_expert` (`246 MiB`), routers (`40 MiB`):** Kept `BF16` for accuracy & cooperative `sm_120` kernels.
- **Total loaded weights in VRAM:** **`20.19 GiB`** (down from `21.59 GiB` in Run F3 and `~24.4 GiB` baseline).
- **KV cache reserved:** `8.75 GB` (`8.15 GiB`) → **`824,777` tokens** (`1,183` blocks, `NVFP4` QSA KV, `FP8` indexer KV, `BF16` GDN SSM & DFlash2 KV) = **`6.29×` concurrency for `131,072` tokens**.
- **CUDA graph pool:** **`0.22 GiB`** (`[1, 2, 4, 8, 16, 24, 32]`, down from `0.37 GiB` for 17 buckets).
- **Host RAM footprint:** `~27 GiB` used / `62.7 GiB` total (`~35 GiB` available).

---

## Hardware & Software Stack

| Component | Exact Value |
|---|---|
| GPU | Gigabyte AORUS GeForce RTX 5090 MASTER ICE 32G (`sm_120`, 170 SMs, 96 MiB L2, 512-bit GDDR7, PCI sub-id `0x41991458`) |
| VBIOS / ROM | `98.02.2E.00.C9` (`GV-N5090AORUSM ICE-32GD/F1/11A5`), factory power limit `600.00 W` (min `400 W`, max `600 W`) |
| CPU / Board / RAM | AMD Ryzen 5 5600 (6C/12T), Gigabyte B550M AORUS ELITE (**PCIe 4.0 x16**, **Re-Size BAR disabled: `BAR1 = 256 MiB`**), `62.7 GiB` RAM |
| OS / Kernel | Ubuntu `24.04.4 LTS`, Linux `7.0.0-44-generic` |
| Driver / CUDA / Nsight | NVIDIA `610.57.04`, CUDA `13.3` (`/usr/local/cuda-13.3`), `nsys 2026.1.3` |
| Python / vLLM / PyTorch | Python `3.12.3`, `vllm 0.35.0rc1.dev272+g98c7ff973`, `torch 2.14.0+cu132`, `transformers 5.25.1` |
| Kernel Libraries | `flashinfer-python 0.7.6.post1`, `triton 3.8.0`, `nvidia-cutlass-dsl 4.8.0`, `quack-kernels 0.6.5`, `humming-kernels 0.1.20`, `cuda-python 13.5.0` |

---

## Cold Prefill Proof (Real Non-Repetitive Python Code vs. Prefix Cache Hit)

To confirm the `30K+ tok/s` prefill numbers are **not** inflated by vLLM prefix caching or repetitive synthetic filler, we queried live `:8002` with unique-nonced slices of real Python source files and measured **both** `usage.prompt_tokens_details.cached_tokens` and the Prometheus `vllm:prefix_cache_hits_total` delta:

| Prompt (real Python corpus) | `prompt_tokens` | `cached_tokens` (API) | Prometheus `prefix_hits Δ` | `TTFT` | Throughput | Peak Power |
|---|---:|---:|---:|---:|---:|---:|
| **COLD ~16K** *(zero cache)* | `16,747` | **`0`** | **`0 / 16,747`** | `534.8 ms` | **`31,314 tok/s`** | *(P8 ramp window)* |
| **COLD ~34K** *(zero cache)* | `33,947` | **`0`** | **`0 / 33,947`** | `1,079.1 ms` | **`31,458 tok/s`** | `534.1 W` |
| **COLD ~68K** *(zero cache)* | `67,411` | **`0`** | **`0 / 67,411`** | `2,117.8 ms` | **`31,831 tok/s`** | `550.9 W` |
| **WARM CACHED ~68K** *(contrast)* | `67,411` | **`66,880` (`99.2%`)** | **`66,880 / 67,411`** | **`97.9 ms`** | **`688,849 tok/s`** | *(last 531 tok only)* |

Why real high-entropy code runs **`~31.3–31.8K tok/s`** vs **`~36.5K tok/s`** on meteorological filler (`~13%` delta):
1. Wider MoE routing scatter across 256 experts (lower L2 reuse, smaller per-expert groups).
2. More unique n-gram rows fetched across PCIe 4.0 from the `19.07 GiB` `PLE` host table and `embed_tokens`.
3. Slightly higher CPU tokenization time on `245 KB` of varied code (included inside end-to-end `TTFT`).

Because only `~3B` parameters are active per token (`NVFP4` MoE + `FP8 W8A8` dense Cutlass Tensor Cores), with `30` `O(N)` GDN layers and `10` sparse `O(N·k)` QSA layers, cold prefill stays completely flat from `16K` to `68K` (`~260–320 TFLOPS` effective at `534–596 W`).

---

## Honest Real-World Decode Note (Language & Entropy vs. Hardware Step Time)

Hardware decode step latency stays **`5.7–6.3 ms/step` (`158–174 steps/s`)** from `60` to `15,000+` tokens of context. Realized `tok/s` equals `steps/s × AL` (DFlash2 mean acceptance length):

| Workload | `AL` (`K=7`) | `p0` accept | `step` | Realized `decode tok/s` |
|---|---:|---:|---:|---:|
| Structured JSON (EN) | `5.4–5.8` | `92–98%` | `5.9 ms` | **`862–949 tok/s`** |
| Math reasoning `<think>` (EN) | `4.8–5.5` | `90–96%` | `5.8 ms` | **`800–920 tok/s`** |
| Code generation (Python LRU / binary search) | `3.3–4.4` | `76–100%` | `5.8–6.0 ms` | **`549–725 tok/s`** |
| Technical prose / long 5.6K→2K doc (EN) | `2.0–2.6` | `57–67%` | `5.9–6.3 ms`* | **`315–402 tok/s`** |
| Technical reasoning `<think>` (Polish, `temp=0.6`) | `2.08` | `56.8%` | `5.8 ms` | **`357 tok/s`** |
| Casual chat / creative poetry (Polish) | `1.22–1.71` | `15–41%` | `5.9–6.5 ms` | **`193–270 tok/s`** |

<sup>*Tip for single-GPU desktop Linux: rendering streaming Markdown at 60 FPS inside a browser preempts RTX 5090 CUDA graphs (`+0.8–1.0 ms/step` on 2K-token replies). Our bundled `chat_ui/index.html` throttles streaming DOM repaints to `90 ms` (`~11 FPS`).</sup>

---

## Quality & Perplexity vs. Original Unquantized `Qwen/Qwen4-35B-A3B` (`BF16` on `B200`)

Measured end-to-end against full unquantized **`Qwen/Qwen4-35B-A3B`** (`quantization_config=null`, `106 GB` disk, **`65.45 GiB` VRAM** + pinned `BF16` PLE, `BF16` KV, `FP32` Mamba SSM) on a Modal `NVIDIA B200 180 GiB` vs. our live **`Run G2`** (`44 GB` disk, **`20.19 GiB` VRAM = `3.24×` smaller**, `NVFP4` MoE + `FP8` PLE + online `FP8 s6` dense/`lm_head` + `NVFP4` QSA KV + `mem+3000/gpc+200`). Full methodology, `8K` quartile check, and per-task flips live in **[`docs/quality_eval_bf16_vs_runG2.md`](docs/quality_eval_bf16_vs_runG2.md)** and [`logs/full_eval_report.txt`](logs/full_eval_report.txt).

### Per-Token Perplexity (`493,351` Total Scored Tokens · `427,823` Unique `2K` Tokens, `Cutlass W8A8` path)

| Public Dataset | Scored `N` | `PPL BF16` | `PPL Run G2` | `ΔPPL %` (`95% CI`) | `Top-1` | `G2∈BF@5` | `KL₅` |
|---|---:|---:|---:|---:|---:|---:|---:|
| `wikitext2_test` *(full official test, `145×2048`)* | `296,815` | `7.2383` | `7.3277` | **`+1.24%`** `[+1.03%, +1.44%]` | `87.09%` | `99.13%` | `0.0547` |
| `pl_wiki` *(`wikimedia/wikipedia 20231101.pl`, `32×2048`)* | `65,504` | `6.7357` | `6.8322` | **`+1.43%`** `[+0.92%, +1.94%]` | `87.40%` | `99.12%` | `0.0711` |
| `python_csn` *(`code_search_net` Python test, `32×2048`)* | `65,504` | `2.2168` | `2.2629` | **`+2.08%`** `[+1.64%, +2.52%]` | `93.17%` | `99.44%` | `0.0558` |
| **Unique 2K Total** | **`427,823`** | **`5.9726`** | **`6.0559`** | **`+1.39%`** `[+1.22%, +1.57%]` | **`88.07%`** | **`99.23%`** | **`0.0606`** |
| `wikitext2_long8k` *(`8×8192`, `NVFP4` QSA KV stress)* | `65,528` | `6.6424` | `6.7334` | **`+1.37%`** `[+0.96%, +1.78%]` | `87.88%` | `99.31%` | `0.0505` |

*Same first `65,536` WikiText-2 tokens: `ctx=2048` is `+1.19%` vs `ctx=8192` `+1.37%`, with flat position quartiles (`Q1 +1.67%`, `Q2 +1.02%`, `Q3 +1.57%`, `Q4 +1.22%`) — zero `NVFP4` QSA KV error accumulation up to `8K`.*

### Downstream Benchmarks (`temp=0.0`, `seed=42`, Run G2 `c=2` → 100% `Triton W8A16` + `DFlash2` decode)

| Benchmark (`N`) | `BF16` (`B200`) | `Run G2` (`RTX 5090`) | `Δ` | Flips (`BF✓G2✗ / BF✗G2✓`) | McNemar `p` | Run G2 Speed |
|---|---:|---:|---:|---:|---:|---:|
| **`HumanEval`** *(full `164/164`, real unit tests `pass@1`)* | `153/164` (`93.29%`) | **`154/164` (`93.90%`)** | `+0.61 pp` | `4 / 5` (`85` exact) | `1.0000` | `725.9 tok/s` (`46.3 s`) |
| **`MATH-500 Hard`** *(`25×L4 + 25×L5`, `<think>`, audited)* | `47/50` (`94.0%`)* | **`47/50` (`94.0%`)** | **`0.0 pp`** | `1 / 1` | `1.0000` | **`1,020.4 tok/s`** (`41.4 s`) |
| **`Belebele-PL`** *(`300` Polish reading comp, 4-way)* | `270/300` (`90.00%`) | **`274/300` (`91.33%`)** | `+1.33 pp` | `7 / 11` (`93.7%` agree) | `0.4807` | `11.0 s` |
| **`MMLU-Pro`** *(`500`, 14 subjects, 10-way `0-shot no-CoT`)* | `282/500` (`56.40%`) | **`301/500` (`60.20%`)** | `+3.80 pp`† | `26 / 45` (`75.2%` agree) | `0.0319` | `18.4 s` |
| **`Polish Hard 20`** *(tech/law/lit/grammar/logic)* | `5/5`, `0` CJK, `0/20` EN CS | `5/5`, `0` CJK, `0/20` EN CS | `0` | — | — | `404.4 tok/s` (`15.5 s`) |

<sup>*Strict automated `\boxed{}` at `max_tokens=2560` is `45/50` vs `47/50` (`p=0.625`); `2` BF16 traces had already finished `</think>` with exact answers (`440`, `7/2`) before hitting the writeup length cap, so the true audited reasoning score is an exact **`47/50` vs `47/50` tie**. †Zero-shot `no-CoT` 1-token `MMLU-Pro` reflects lower `B/D` guess bias on hard STEM calculations rather than extra knowledge (`13` of `+19` net flips were `no-CoT` STEM guesses); see [`docs/quality_eval_bf16_vs_runG2.md`](docs/quality_eval_bf16_vs_runG2.md). Entire `493K`-token + `1,034`-task suite finished in **`165.2 s` (`2m 45s`)** on RTX 5090.</sup>

---

## Why `nsys` Ruled Out Rewriting vLLM in Rust for Decode Speed

Nsight Systems captures (`--trace=cuda,nvtx --cuda-graph-trace=node`) on Run D (20 decode steps) and Run E (`c=1 M=8` + `c=4 M=32`, 87,584 events) showed:
- **GPU busy:** **`97.95%`** (Run D), **`97.58%`** (Run E `c=1`), **`97.89%`** (Run E `c=4`) — only **`~185 µs/step`** idle.
- **CPU / Python (`async_scheduling`):** completely hidden even on a 6-core Ryzen 5 5600.
- **PLE UVA host lookup:** `6.1 µs`, 100% overlapped under Layer 0.

The optional Rust + CUDA 13.3 device-side `WHILE` engine blueprint is archived in [`docs/qwen4_rtx5090_rust_blueprint.md`](docs/qwen4_rtx5090_rust_blueprint.md) (useful only for `<5 s` cold boot vs `~69 s` in vLLM, since the `~2 GiB` VRAM savings were already achieved directly inside vLLM via Run G/G2).

---

## All 11 Non-Overlapping Patches (`patches/`)

| # | File | Target | Impact |
|---|---|---|---|
| `01` | `01_pr66787_qwen4_dflash2.patch` | `vllm` | Qwen4Exp DFlash2 allowlist + aux hidden-state capture `(20, 24, 28, 32, 36)` |
| `02` | `02_b12x_shared_workspace.patch` | `vllm` | Shares `flashinfer_b12x` MoE workspace across 40 sequential layers (**`-2.82 GiB` VRAM**); fixes aliased `_fc2_input_scale` overwritten from `1.0 → 133.57` during `deep_gemm_warmup` (caused `"2222..."` garbage output); adds `VLLM_B12X_EXACT_ALPHA=1` (`relL2 15.25% → 13.29%`) |
| `03` | `03_qsa_nvfp4_sm120.patch` | `vllm` + `flashinfer` | Enables `--kv-cache-dtype nvfp4` on `sm_120` (`cos=0.995013`) |
| `04` | `04_hc_up_gate_mix_sm120.patch` | `vllm` | Enables `hc_up_gate_mix_small_m` on `sm_120` up to `small_m_limit=64` |
| `05` | `05_ple_thp_fix.patch` | `vllm` | Allocates `19.07 GiB` pinned PLE table with `MADV_HUGEPAGE` (2 MiB THP) + `cudaHostRegister` |
| `06` | `06_dflash_config_lm_head_quant.patch` | `vllm` | Wires `draft_lm_head_quantization` in `dflash/config.py` |
| `07` | `07_dflash_uva_fp8_reclaim.patch` | `vllm` | Shared target `lm_head` + env-gated THP UVA host offload for `embed_tokens` (`970 MiB`) and `CandidateSelector` codebooks (`242.5 MiB`, total **`-1.18 GiB` bit-exact**) + env-gated online `fp8_per_channel` for 16 DFlash2 dense layers (**`-220 MiB`**) |
| `08` | `08_sm120_skinny_gemm.patch` | `vllm` | Cold-L2-tuned `SM120_SKINNY_GEMM_PLANS` (`out_proj 22.3→9.5 µs`, `sh gate_up 11.6→3.4 µs` unblocking cooperative MoE, DFlash2 `_fused_kv_weight`) + draft warmup |
| `09` | `09_hc_down_silu_sm120.patch` | `vllm` | Tuned split-K (`K=8192`) for `HcDownSilu` on `sm_120` (`6.52→4.00 µs` @ `M=8`, `9.75→4.95 µs` @ `M=32`) |
| `10` | `10_fp8_hybrid_w8a16_sm120.patch` + `_fp8_w8a16_triton.py` | `vllm` | Zero-repack hybrid Triton FP8 W8A16 per-channel GEMM sharing `CutlassFP8`'s contiguous `[N, K]` storage for `M ≤ VLLM_FP8_TRITON_W8A16_MAX_M` (`24`, `40/40` unit tests passed, CUDA-graph safe); `M > 24` uses AOT Cutlass FP8 W8A8 Tensor Cores |
| `11` | `11_flashinfer_b12x_sm120_mac136_k4vec.patch` | `flashinfer` | Overrides 110-SM `_STATIC_MAC_LADDER` (`92 → 136` CTAs for 170-SM RTX 5090: `-603 µs` @ `M=16`, `-505 µs` @ `M=64`) + vectorized `k_segments==4` (`K=2048`) 16 B `ld_global_nc_v4_u32` (`cos=0.999993`, `75.6→73.6 µs/L` @ `M=8`) |

> **CUDA graph sizing note (`DFlash2 K=7`):** `--cudagraph-capture-sizes` counts **tokens per verification step**, not concurrent requests. With `block_size=8`, `c=1..4` correspond to `M = 8, 16, 24, 32`. Run G2 uses `MAX_NUM_SEQS=4` and `1 2 4 8 16 24 32` (`0.22 GiB`). Do **not** drop `8` or even `c=1` will fall back to eager execution.

---

## Linux NVML Overclocking & Silent GDDR7 ECC Retry Finding

NVML exposes VF clock offsets on Linux natively with `Persistence Mode = 1` (no VBIOS mod, no X11 Coolbits). On RTX 5090, NVML memory offset uses a **`2:1` scale** (`+1000 NVML = +500 MHz clocks.mem = +1.0 Gbps`, equivalent to `+500` in MSI Afterburner). Under CUDA workloads the card runs in **`P1`** (`-200 MHz` below `P0` max).

### GDDR7 Bandwidth ABBA Sweep & Sustained vLLM Decode (`logs/gddr7_oc_abba.log`, `logs/bench_sustained_oc.log`)

| NVML Mem Offset | Active P1 / P0 `clocks.mem` (`Gbps`) | Theoretical Pin Peak P1 / P0 | Measured `Read1G` (`std=0.0%`) | `lm_head` Triton FP8 | Sustained vLLM `8×384 tok` med (`min..max`) | Status |
|---:|---:|---:|---:|---:|---:|---|
| `+0` (stock) | `13,801 / 14,001` (`27.6 / 28.0G`) | `1,766.5 / 1,792.1 GB/s` | `1,640.4 GB/s` (`92.9%` P1) | `1,660.5 GB/s` | `158.2 st/s` (`6.32 ms`, `154.8..159.4`) | Baseline |
| `+1000` | `14,301 / 14,501` (`28.6 / 29.0G`) | `1,830.5 / 1,856.1 GB/s` | `1,700.7 GB/s` (`+3.68%`) | `1,720.9 GB/s` | — | Linear (`101.5%`) |
| `+2000` | `14,801 / 15,001` (`29.6 / 30.0G`) | `1,894.5 / 1,920.1 GB/s` | `1,758.1 GB/s` (`+7.18%`) | `1,772.4 GB/s` | `164.1 st/s` *(A/B)* | Linear (`99.1%`) |
| **`+3000` (24/7)** | **`15,301 / 15,501` (`30.6 / 31.0G`)** | **`1,958.4 / 1,984.0 GB/s`** | **`1,814.4 GB/s` (`92.6%` P1)** | **`1,812.1 GB/s` (`92.5%` P1)** | **`167.7 st/s` (`5.96 ms`, `166.9..168.4`)** | **Zero dips · `+200 MHz` margin** |
| `+3400` | `15,501 / 15,701` (`31.0 / 31.4G`) | `1,984.1 / 2,009.7 GB/s` | `1,838.6 GB/s` max | — | `169.0 st/s` (`5.92 ms`, `168.4..169.7`) | Knee (2 minor A/B dips) |
| `+4000` | `15,801 / 16,001` (`31.6 / 32.0G`) | `2,022.5 / 2,048.1 GB/s` | `1,841.9 GB/s` *(flat)* | `1,827.5 GB/s` | **`166.6 st/s` (`6.00 ms`, `160.2..170.9`)** | **Silent ECC retries (`10.7 st/s` jitter; dips to `121–147`)** |

> **Key takeaway:** At `+4000` (`32.0 Gbps`), a thermal-soaked **29.0 GiB × 20-pass memtest (`1.87 TB` verified, 6 PAM3 patterns + `addr-PRNG` + `~addr-PRNG` interleaved with `~400 W` BF16 GEMM)** still passed with **0 bit errors and 0 `Xid`**, and `temp=0` outputs remained bit-exact vs stock — because GDDR7 on-die ECC/CRC caught and replayed errors silently. Those silent replays dropped **median vLLM decode throughput below `+3000`**. Always benchmark bandwidth linearity and sustained step jitter, not just bit errors.  
> Note: On consumer Blackwell Linux drivers, NVML does not expose per-chip GDDR7 Memory Junction temperature (`NVML_FI_DEV_MEMORY_TEMP` returns `NOT_SUPPORTED`), so keeping `+200 MHz` headroom below the `15,501 MHz` knee (`+3000`) is the recommended 24/7 setting.

### Core Boost Offset (`NVML GPC +200 MHz`) & `12V-2x6` Power Check
- The factory VBIOS power ceiling (**`600.00 W`**) is untouched.
- `94K`-token uncached prefill stress (`GPC +0` vs `GPC +200`):
  - `GPC +0`: `33,296 tok/s`, median `579.8 W` / max **`582.7 W`**, `2,940 MHz`, max `53°C`.
  - `GPC +200`: **`35,039 tok/s` (`+5.2%`)**, median `593.4 W` / max **`596.4 W`** (`+13.7 W` = `~+0.19 A` per 12 V pin, inside factory `600 W` cap), `3,112 MHz`, max `55°C`.
- Cross-offset `temp=0` determinism (`GPC +200` vs `GPC +0`, 6 requests): **`0 / 6` diffs, `0` new `Xid`**.
- Optional conservative connector power cap (keeps `+200 MHz` V/F efficiency while cutting peak prefill current by `12.5%`, zero impact on `~475 W` `c=1` decode): `sudo nvidia-smi -pl 525`.

---

## Quickstart

### 1. Apply Patches (to matching vLLM + FlashInfer venv)
```bash
# Dry-run first
./patches/apply_patches.sh /path/to/venv/lib/python3.12/site-packages --dry-run

# Apply (auto-creates .orig backups)
./patches/apply_patches.sh /path/to/venv/lib/python3.12/site-packages
```
*(Note: If FlashInfer JIT complains about `-lcudart`, symlink `nvidia/cu13/lib64 -> lib` and unversioned `*.so` inside your venv.)*

### 2. Launch vLLM Server (`:8002`)
```bash
# Default Run G2 (824,777 tok KV, max_num_seqs=4, batch=4096, UVA offload + DFlash2 FP8)
MODEL_DIR=/path/to/RadixArk-Qwen4-35B-A3B-NVFP4 \
DFLASH_MODEL=/path/to/RadixArk-Qwen4-35B-A3B-Dflash2 \
FOREGROUND=1 bash scripts/start_qwen4_35b_nvfp4.sh

# Prefer ~2.3 GiB FREE VRAM instead of extra KV cache:
KV_CACHE_MEMORY_BYTES=6500000000 FOREGROUND=1 bash scripts/start_qwen4_35b_nvfp4.sh

# Restore c=8 concurrency (801,073 tok KV):
MAX_NUM_SEQS=8 CUDAGRAPH_CAPTURE_SIZES="1 2 4 8 16 24 32 40 48 56 64" \
KV_CACHE_MEMORY_BYTES=8500000000 FOREGROUND=1 bash scripts/start_qwen4_35b_nvfp4.sh
```

### 3. Launch Offline Chat UI (`http://127.0.0.1:8080`)
Pure Python 3 stdlib + in-process `ctypes` `libnvidia-ml.so.1` (zero `npm`, zero `nvidia-smi` spawns). Features streaming Markdown + `<think>` drawer, `Auto 128K` `max_tokens`, live GPU/RAM/KV/DFlash2 `p0..p6` telemetry, drag-and-drop long-context files, and 1-click presets (`Prose`, `Code LRU`, `JSON`, `Math Think`, `Prefill 16K`, `Needle 32K/64K/111K`, `Determinism 2×`, `Parallel c=2/c=4`):
```bash
bash scripts/start_chat_ui.sh
# Optional LAN bind: CHAT_UI_HOST=0.0.0.0 bash scripts/start_chat_ui.sh
```

### 4. Run Reproducible Benchmarks & OC Verification
```bash
# Full uncached decode + concurrency + prefill + Needle 55.8K/111.2K suite
python scripts/bench_suite_qwen4.py --url http://127.0.0.1:8002 --tag my_run

# Full 493K-token PPL + MMLU-Pro + Belebele-PL + HumanEval + MATH-500 Hard quality suite (see docs/quality_eval_bf16_vs_runG2.md)
python scripts/eval/build_full_eval_suite.py --tokenizer /path/to/RadixArk-Qwen4-35B-A3B-NVFP4
python scripts/eval/run_eval_client.py --url http://127.0.0.1:8002 --model RadixArk/Qwen4-35B-A3B-NVFP4 --label RunG2 --out ./full_results_runG2.json.gz

# Stepwise GDDR7 OC + ECC-retry guard + full-VRAM bit-exact memtest (stop vLLM first!)
sudo python scripts/test_gddr7_oc.py --max-gbps 32.0 --step-gbps 1.0 --memtest-gb 29.5 --memtest-passes 2
```

### 5. Optional Persistent `systemd` VF-Offset Service (Test Your Own Silicon First!)
> ⚠️ **Warning:** Silicon lottery varies. Always verify stability with `scripts/test_gddr7_oc.py` before enabling persistent offsets. `systemd/rtx5090-mem-oc.py` enforces hard safety bounds (`mem [-2000, +4000]`, `gpc [-500, +250]`).

```bash
sudo install -m 755 systemd/rtx5090-mem-oc.py /usr/local/sbin/rtx5090-mem-oc.py
sudo install -m 644 systemd/rtx5090-mem-oc.service /etc/systemd/system/rtx5090-mem-oc.service
sudo systemctl daemon-reload
sudo systemctl enable --now rtx5090-mem-oc.service

# Instant rollback to stock (0 / 0):
sudo systemctl disable --now rtx5090-mem-oc.service
```

---

## License

Patches, scripts, benchmark tools, and Chat UI in this repository are licensed under **Apache-2.0** (matching vLLM and Qwen4). Model weights are subject to their respective upstream Hugging Face licenses (`RadixArk/Qwen4-35B-A3B-NVFP4`, `RadixArk/Qwen4-35B-A3B-Dflash2`).
