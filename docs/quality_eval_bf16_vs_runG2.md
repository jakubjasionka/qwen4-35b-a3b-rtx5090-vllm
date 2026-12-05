# Quality & Perplexity Evaluation: Original Unquantized `Qwen/Qwen4-35B-A3B` (`BF16`) vs. Run G2 (`RTX 5090`)

> **TL;DR:** Shrinking the loaded model from **`106 GB` disk / `65.45 GiB` VRAM (+ pinned `BF16` PLE)** down to **`44 GB` disk / `20.19 GiB` VRAM (`3.24×` smaller VRAM)** costs **`+1.39%` PPL** across **`427,823` unique scored tokens** (`+1.24%` on full official `WikiText-2` test, `+1.43%` on Polish Wikipedia, `+2.08%` on `CodeSearchNet Python`), shows **flat zero-growth error from `2K` to `8K` context** (`NVFP4` QSA KV cache: `+1.19% → +1.37%`, quartiles `+1.67% / +1.02% / +1.57% / +1.22%`), and preserves downstream accuracy across **full `HumanEval` (`93.29% → 93.90%`)**, **`MATH-500` Hard L4–L5 (`47/50` vs. `47/50` audited tie)**, **`Belebele-PL` (`90.00% → 91.33%`)**, **`MMLU-Pro` (`56.40% → 60.20%`, 0-shot no-CoT)**, and **`Polish Hard 20` (`0` CJK chars, `0/20` EN code-switching, `5/5` logic/math)**.

---

## 1. Compared Configurations

| Dimension | Reference (`BF16`, Modal `B200`) | Candidate (`Run G2`, local `RTX 5090`) |
|---|---|---|
| Checkpoint | `Qwen/Qwen4-35B-A3B` (`quantization_config=null`, Apache-2.0) | `RadixArk/Qwen4-35B-A3B-NVFP4` + `DFlash2` (`K=7`) |
| Disk footprint | `106 GB` (`55` files) | `44 GB` target + `754 MiB` drafter (`2.4×` smaller) |
| Loaded VRAM weights | `65.45 GiB` (+ pinned `BF16` PLE in host RAM) | **`20.19 GiB`** (**`3.24×` smaller**) + `19.07 GiB` `FP8` PLE + `1.18 GiB` `BF16` UVA `embed_tokens`/selector |
| Linear / Dense / `lm_head` | `466` `unquantized [w=bfloat16]` | Online `fp8_per_channel` (`s6` + `lm_head`): `Cutlass W8A8` (`M > 24`), `Triton W8A16` (`M ≤ 24`); `HC`/`shared_expert`/routers `BF16` |
| MoE Routed Experts (40 × 256) | `TrtLlmBf16ExpertsMonolithic` (`BF16`) | ModelOpt `NVFP4` (`E2M1` + group-16 `FP8_E4M3` scales, `flashinfer_b12x` + exact alpha) |
| KV / SSM Cache | `auto` (`BF16`), `FP32` Mamba SSM | `NVFP4` QSA KV, `FP8` indexer KV, `BF16` GDN SSM & DFlash2 KV |
| GPU & Clocks | `NVIDIA B200 183,359 MiB` (driver `620.70.06`, eager `c=24`) | `RTX 5090 32 GiB` (`NVML mem +3000 / gpc +200`, CUDA graphs `c=2`) |
| Software | `vllm 0.35.0rc1.dev290+cu135`, `torch 2.16.0.dev+cu135` | `vllm 0.35.0rc1.dev272+cu132`, `torch 2.14.0+cu132` |
| Full Suite Eval Wall Time | `393.7 s` (`770.8 s` incl. download & JIT warmup) | **`165.2 s`** (`2m 45s`) |

### Precision Path Disclosure
- **Part A (PPL, `echo=True`, `ctx=2048/8192`):** Because `M > 24`, Run G2 executes its **`Cutlass W8A8`** (dynamic per-token FP8 activation) path on dense layers and `lm_head`. Single-stream interactive decode (`c=1..3`, `M ≤ 24`) runs **`Triton W8A16`** (`BF16` activations, lower per-layer `relL2`), so interactive perplexity overhead is bounded above by the `echo=True` numbers.
- **Part B1 (`MMLU-Pro` / `Belebele-PL`, 1-token MC):** Prefill runs `W8A8` (`M > 24`) to score exact answer-letter logprobs (`logprobs=20`).
- **Parts B2–B4 (`HumanEval`, `MATH-500`, `Polish Hard 20`):** Run G2 was executed at **`gen_workers=2` (`M = 2 × 8 = 16 ≤ 24`)**, guaranteeing **100% of decode verification steps exercised the real `Triton W8A16` + `DFlash2` path** (no accidental spill to `W8A8`).
- **End-to-end scope:** This benchmark compares Run G2 **directly against full unquantized `Qwen/Qwen4-35B-A3B` (`BF16`)**, capturing the *combined* effect of RadixArk's `NVFP4` MoE + `FP8` PLE checkpoint **and** our runtime online `FP8 s6` dense/`lm_head` + `NVFP4` QSA KV + `mem+3000/gpc+200` patches.

---

## 2. Part A — Exact Per-Token Perplexity & Top-5 Logprob Drift (`493,351` Scored Tokens)

Suite fingerprint: `full_eval_suite.json.gz` (`seed=42`, `sha256=ab079fe8e3737591`, exact shared Qwen4 tokenizer, `vocab=248,320`).
Exact `top1` agreement and per-token `ΔNLL` are computed on **100% of tokens**; exact top-5 metrics (`G2@5`, `BF@5`, `KL₅`, `Cov₅`) are computed on **`262,040` tokens** (`32` uniformly-spaced chunks of `wikitext2_test` plus **100%** of `pl_wiki`, `python_csn`, and `wikitext2_long8k`).

| Domain (Public HF Source) | Scored `N` | `PPL BF16` | `PPL G2` | `ΔPPL` | `ΔPPL %` (`95% CI`) | Paired `t` | `mean ΔNLL` | `med \|Δ\|` | `p95 \|Δ\|` | `Top-1 %` | `G2∈BF@5` | `BF∈G2@5` | `KL₅` | `Δ>+1 / Δ<−1` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`wikitext2_test`** *(full `wikitext-2-raw-v1` test, `145×2048`)* | `296,815` | `7.2383` | `7.3277` | `+0.0894` | **`+1.24%`** `[+1.03%, +1.44%]` | `+11.83` | `+0.01228` | `0.1045` | `1.1554` | `87.09%` | `99.13%` | `99.18%` | `0.0547` | `10,013 / 9,150` |
| **`pl_wiki`** *(`wikimedia/wikipedia 20231101.pl`, `32×2048`)* | `65,504` | `6.7357` | `6.8322` | `+0.0965` | **`+1.43%`** `[+0.92%, +1.94%]` | `+5.54` | `+0.01422` | `0.0639` | `1.4049` | `87.40%` | `99.12%` | `99.02%` | `0.0711` | `3,159 / 2,832` |
| **`python_csn`** *(`claudios/code_search_net` Python test, `32×2048`)* | `65,504` | `2.2168` | `2.2629` | `+0.0462` | **`+2.08%`** `[+1.64%, +2.52%]` | `+9.35` | `+0.02061` | `0.0053` | `1.0532` | `93.17%` | `99.44%` | `99.41%` | `0.0558` | `1,943 / 1,514` |
| **Unique 2K Total** *(non-overlapping)* | **`427,823`** | **`5.9726`** | **`6.0559`** | **`+0.0833`** | **`+1.39%`** `[+1.22%, +1.57%]` | **`+15.62`** | **`+0.01385`** | **`0.0762`** | **`1.1891`** | **`88.07%`** | **`99.23%`** | **`99.20%`** | **`0.0606`** | `15,115 / 13,496` |
| **`wikitext2_long8k`** *(first `8×8192` of WikiText-2 test)* | `65,528` | `6.6424` | `6.7334` | `+0.0910` | **`+1.37%`** `[+0.96%, +1.78%]` | `+6.65` | `+0.01360` | `0.0974` | `1.0669` | `87.88%` | `99.31%` | `99.34%` | `0.0505` | `1,962 / 1,748` |

*Shared top-5 tokens per position averaged **`4.12 / 5`** (`97.12%` of BF16 top-5 probability mass covered).*

### Controlled `NVFP4` QSA KV Cache & `GDN` Context-Length Check (`2K` vs. `8K`)
Evaluated on the **exact same first `65,536` tokens of `WikiText-2` test**:
- **`ctx=2048` (`32 × 2048`):** `BF16 = 7.3477` → `Run G2 = 7.4348` (**`+1.19%`**)
- **`ctx=8192` (`8 × 8192`):** `BF16 = 6.6424` → `Run G2 = 6.7334` (**`+1.37%`**) — both models gain `-0.70 PPL` from longer context equally.

Position quartile breakdown inside the `8 × 8,192`-token blocks shows **zero error accumulation with depth**:

| Position Quartile | `PPL BF16` | `PPL Run G2` | `ΔPPL %` |
|---|---:|---:|---:|
| `Q1` (`1 – 2,047`) | `7.417` | `7.542` | `+1.67%` |
| `Q2` (`2,048 – 4,095`) | `6.808` | `6.877` | `+1.02%` |
| `Q3` (`4,096 – 6,143`) | `6.119` | `6.215` | `+1.57%` |
| `Q4` (`6,144 – 8,191`) | `6.301` | `6.377` | **`+1.22%`** |

---

## 3. Parts B1–B4 — Downstream Public Benchmarks (`temp=0.0`, `seed=42`)

| Benchmark | Split / `N` | Mode | `BF16` (`B200`) | `Run G2` (`RTX 5090`) | `Δ` | Flips (`BF✓G2✗` / `BF✗G2✓`) | McNemar `p` |
|---|---|---|---:|---:|---:|---:|---:|
| **`HumanEval`** *(full executable unit tests)* | `164 / 164` | `no-think`, `pass@1`, `W8A16` | `153 / 164` (`93.29%`) | **`154 / 164` (`93.90%`)** | `+0.61 pp` | `4 / 5` | `1.0000` |
| **`MATH-500 Hard`** *(strict `\boxed{}`)* | `50` (`25×L4, 25×L5`) | `<think>`, `max=2560`, `W8A16` | `45 / 50` (`90.0%`)* | **`47 / 50` (`94.0%`)** | `+4.0 pp`* | `1 / 3` | `0.6250` |
| **`MATH-500 Hard`** *(audited `<think>`)* | `50` (`25×L4, 25×L5`) | incl. solved pre-cutoff | **`47 / 50` (`94.0%`)** | **`47 / 50` (`94.0%`)** | **`0.0 pp`** | `1 / 1` | `1.0000` |
| **`Belebele-PL`** *(official Polish RC, 4-way)* | `300` | `0-shot`, logprobs | `270 / 300` (`90.00%`) | **`274 / 300` (`91.33%`)** | `+1.33 pp` | `7 / 11` | `0.4807` |
| **`MMLU-Pro`** *(14 subjects, 10-way)* | `500` | `0-shot no-CoT`, logprobs† | `282 / 500` (`56.40%`) | **`301 / 500` (`60.20%`)** | `+3.80 pp`† | `26 / 45` | `0.0319` |
| **`Polish Hard 20`** *(tech/law/lit/grammar)* | `20` | `no-think`, `W8A16` | `5/5` obj, `0` CJK, `0/20` EN CS | `5/5` obj, `0` CJK, `0/20` EN CS | `0` | — | — |

### Detailed Audit Notes (Full Transparency)

1. **`*MATH-500 Hard` (`max_tokens=2560`) truncation audit:**
   - Strict automated `\boxed{}` grading scores `BF16 = 45/50` (`4` truncated at `2,560` tok) vs `Run G2 = 47/50` (`2` truncated).
   - Manual inspection of `BF16`'s 4 truncated traces showed **2 of them (`test/intermediate_algebra/1411.json` → `440`, `test/geometry/561.json` → `7/2`) had already finished `</think>` with the exact correct answer** and only hit the `2,560`-token cap while formatting the Markdown explanation before printing `\boxed{}`.
   - Counting those 2 solved proofs honestly gives an **exact `47/50 (94.0%)` vs. `47/50 (94.0%)` tie**:
     - `BF16✓ / G2✗ (1)`: `L5 test/precalculus/1133.json` (`gold=3R^2`, G2 hit 2,560 tok mid-think).
     - `BF16✗ / G2✓ (1)`: `L5 test/prealgebra/1930.json` (`gold=7`, BF16 hit 2,560 tok mid-think).
     - `Both✗ (2)`: `L4 test/prealgebra/874.json` (`gold=116`: BF16 `64`, G2 truncated), `L4 test/counting_and_probability/430.json` (`gold=1/3`: both answered `1/6`).
   - Run G2 generated all `42,215` thinking tokens across the 50 olympiad problems in **`41.4 s` (`1,020.4 tok/s` aggregate at `c=2` on a single RTX 5090)** vs. `223.7 s` (`186.1 tok/s` eager `c=24`) on B200.

2. **`HumanEval` (`164/164` isolated subprocess execution, `timeout=5s`):**
   - `85 / 164` solutions (`51.8%`) were **character-for-character identical** between unquantized BF16 and Run G2 (`34,092` vs. `33,576` total generated tokens).
   - `BF16✓ / G2✗ (4)`: `HumanEval/{32, 75, 125, 147}`.
   - `BF16✗ / G2✓ (5)`: `HumanEval/{91, 101, 108, 118, 127}`.
   - `Both✗ (6)`: `HumanEval/{93, 120, 129, 130, 132, 145}`.
   - Run G2 completed all 164 problems in **`46.3 s` (`725.9 tok/s` at `c=2`)**.

3. **`†MMLU-Pro` (`500`, 10-way, `0-shot no-CoT`) caveat:**
   - Do **not** read `+3.80 pp` (`60.20%` vs `56.40%`) as quantization making the model "smarter" than BF16.
   - Without chain-of-thought (`max_tokens=1, enable_thinking=False`), hard STEM calculation questions force a 1-token guess (`~103` BF16 / `~107` G2 prompts initially tried to start explaining with `**`/`Looking`/`#`, resolved via `top_logprobs=20`; on the `n=341` bare-letter subset the same gap held: `67.16% → 70.97%`, `82.11%` agreement).
   - `BF16` showed slightly stronger position bias toward `B` (`102` vs `90`) and `D` (`81` vs `68`) compared to gold (`53` / `62`), and `13` of the `+19` net flips (`22` vs `9`) occurred on 1-token no-CoT STEM guesses (`math/physics/chemistry/engineering`). The honest takeaway is **zero measurable degradation in 10-way knowledge retention**.
   - Per-category (`BF16 → G2`): `biology 33→34/36`, `business 14→14/36`, `chemistry 9→13/36`, `CS 19→20/36`, `economics 25→24/36`, `engineering 13→18/36`, `health 26→22/36`, `history 22→26/36`, `law 20→21/36`, `math 18→20/36`, `other 24→29/35`, `philosophy 27→27/35`, `physics 9→11/35`, `psychology 23→22/35`.

4. **Polish Quality (`pl_wiki` + `Belebele-PL` + `Polish Hard 20`):**
   - Polish Wikipedia `ΔPPL` is **`+1.43%`** (`6.7357 → 6.8322`, `KL₅ = 0.0711` vs `0.0547` English — modestly wider subword variance `p95 |ΔNLL| = 1.40` vs `1.16`, mostly symmetric `3,159` vs `2,832`).
   - Official `Belebele-PL` (`300`): **`90.00% → 91.33%`** (`93.67%` exact agreement, `KL = 0.2407`).
   - `Polish Hard 20`: **`0` CJK characters**, **`0/20` English code-switching flags** across `6,277` generated tokens, **`5/5`** objective logic/math. *(In an earlier unconstrained `8K`-token pilot without explicit Polish-only prompting, 1 technical PAM3 reply on Run G2 inserted a 4-word English clause `"using three voltage levels"` — adding a Polish-language instruction eliminates it cleanly.)*

---

## 4. Reproducing From Scratch (Zero Auth / Zero Hardcoded Tokens)

```bash
# 1. Build deterministic pre-tokenized public dataset bundle (~9 s, ~1 MB .json.gz)
python scripts/eval/build_full_eval_suite.py \
  --tokenizer /path/to/RadixArk-Qwen4-35B-A3B-NVFP4 \
  --out ./full_eval_suite.json.gz

# 2. Score local Run G2 (~2m 45s on RTX 5090; gen-workers=2 keeps 100% decode on Triton W8A16)
python scripts/eval/run_eval_client.py \
  --url http://127.0.0.1:8002 \
  --model RadixArk/Qwen4-35B-A3B-NVFP4 \
  --label RunG2_RTX5090 \
  --suite ./full_eval_suite.json.gz \
  --out ./full_results_runG2.json.gz \
  --ppl-workers-2k 1 --ppl-workers-8k 1 --mc-workers 4 --gen-workers 2

# 3. Score original unquantized Qwen/Qwen4-35B-A3B (BF16) on Modal B200 (~13 min cold)
modal run scripts/eval/modal_full_eval_bf16.py \
  --suite ./full_eval_suite.json.gz \
  --client scripts/eval/run_eval_client.py \
  --out ./full_results_bf16_b200.json.gz

# 4. Run full deterministic grader (PPL + 8K quartiles + McNemar + HumanEval + MATH-500 SymPy + Polish)
python scripts/eval/grade_full_eval.py \
  --suite ./full_eval_suite.json.gz \
  --ref ./full_results_bf16_b200.json.gz \
  --cmp ./full_results_runG2.json.gz \
  --out ./full_eval_report.txt \
  --json-out ./full_eval_summary.json
```

Raw transcripts archived in [`logs/full_eval_report.txt`](../logs/full_eval_report.txt) and [`logs/full_eval_summary.json`](../logs/full_eval_summary.json).
