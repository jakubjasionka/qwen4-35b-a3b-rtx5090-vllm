# Blueprint: Autorski silnik Rust + CUDA pod `Qwen4-35B-A3B-NVFP4` + `DFlash2` (RTX 5090)

> [!NOTE]
> Wszystkie rozmiary wag, symbole ABI, nagłówki CUDA i limity systemowe zostały zweryfikowane bezpośrednio na tej maszynie (`RTX 5090 sm_120`, `31.39 GiB` użytecznego VRAM, `600 W`, `1,792 GB/s` GDDR7, `96 MB` L2, sterownik Open Kernel Module `610.57.04`, `CUDA 13.3` w `/usr/local/cuda-13.3`, `AMD Ryzen 5 5600 6C/12T`, `62 GiB` RAM, płyta `B550M AORUS ELITE` → **PCIe 4.0 x16**, `ReBAR` obecnie wyłączony: `BAR1 = 256 MiB`).

---

## 1. Zweryfikowana topologia modelu

* **Target:** [RadixArk-Qwen4-35B-A3B-NVFP4](file:///mnt/d/qwen_models/RadixArk-Qwen4-35B-A3B-NVFP4) — `40` warstw, `H=2048`, `vocab=248,320`, `max_pos=1,048,576`.
  * **30× GDN (`linear_attention`):** `16` głów K, `32` głowy V, `d_k=d_v=128`, `conv_kernel=4`, natywnie `mamba_ssm_dtype=float32`.
  * **10× QSA (`layers.{3,7,11,15,19,23,27,31,35,39}`):** `16` głów Q (spakowane z bramką sigmoid → `q_proj [8192, 2048]`), `2` głowy KV, `head_dim=256`, `rotary_dim=64` (`theta=1e7`; dla text-only M-RoPE redukuje się do zwykłego 1D NeoX RoPE). Indexer MQA: `4` Q, `1` KV, `d=128`, `compress_ratio=4`, `budget=2048` (`top-512` bloków).
  * **HyperConnection (4 strumienie, szerokość `8192`, `rank=256`):** 80 modułów + finalny mixer; opóźnione `combine` + `GemmaRMSNorm` `(1+w)`.
  * **PLE (`layer_idx=1`):** tablica n-gramów FP8 E4M3 w RAM hosta (`160,003,584 × 128 B = 19.074 GiB`, 16 głów: bigramy + trigramy), hash `int64` z **floored mod** `((x % s) + s) % s` (uwaga na ucinające `%` w C++!), `conv1d` `kernel=4`, **`dilation=3`** (`state_len = 9`).
  * **MoE:** `40 × 256` ekspertów NVFP4 W4A4 (`group_size=16`, `top_k=8`, `d_ff=512`) + `1` shared expert BF16.
  * **Tapy DFlash2:** `target_layer_ids = [19, 23, 27, 31, 35]` → wejścia warstw `(20, 24, 28, 32, 36)` po `combine_and_mix` jako `mean(hidden_states.view(T, 4, 2048), dim=1)`.
  * **Tokenizer:** `tiktoken.model` (`4.7 MB`, brak `tokenizer.json`) → w Ruście użyć `tiktoken-rs`.
* **Drafter:** [RadixArk-Qwen4-35B-A3B-Dflash2](file:///mnt/d/qwen_models/RadixArk-Qwen4-35B-A3B-Dflash2) — `5` gęstych warstw GQA (`16` Q, `2` KV, `head_dim=128`, pełne RoPE `128`, `sliding_window=2048`), współdzieli `embed_tokens` i `lm_head`, blok `8` (`1` anchor + `7` `<|MASK|>=248077`), `DFlashGroupedConv` (`k=2`, **wyłącznie wewnątrz bloku — zero stanu między krokami!**), `CandidateSelector` (`top_k=16`, `rank=256`, sekwencyjny 1-warpowy walk).

---

## 2. Statyczna arena VRAM (`31.39 GiB` = `32,143.4 MiB`, jedno `cudaMalloc`, zero fragmentacji)

### Dokładne wagi (z nagłówków safetensors; `vision` `851.8 MiB` i `mtp` `1,637.7 MiB` pominięte)

| Komponent | MiB | GiB | Precyzja |
| --- | ---: | ---: | --- |
| MoE NVFP4 wagi (`U8`) + skale (`F8_E4M3`) + `F32` | `17,280.23` | `16.875` | NVFP4 |
| `linear_attn` GDN (30 warstw) | `1,929.39` | `1.884` | BF16 |
| `full_attn` QSA + indexer (10 warstw) | `545.01` | `0.532` | BF16 |
| `hyper_connection` (80 + final mixer) | `654.27` | `0.639` | BF16 |
| `shared_expert` + `gate` + routery (40 warstw) | `280.16` | `0.274` | BF16 |
| `layer.1.ple` (część GPU) | `40.11` | `0.039` | BF16 |
| `embed_tokens` + `lm_head` (`248,320 × 2048` × 2) | `1,940.00` | `1.895` | BF16 (współdzielone z DFlash2) |
| **Razem Target (BF16 dense)** | **`22,669.17`** | **`22.138`** | 0% PTQ |
| **DFlash2 Draft** (`511.0` lin. + `242.5` codebooks) | **`753.71`** | **`0.736`** | BF16 |
| **Łącznie wagi na GPU** | **`23,422.87`** | **`22.874`** | |
| *PLE FP8 w RAM hosta (DDR4, pinned 2 MiB THP)* | *`19,531.69`* | *`19.074`* | *FP8 E4M3* |

### Stałe stany na sekwencję (z *deferred-replay GDN* zamiast 8 pełnych kopii `S` → **oszczędza `416 MiB/seq`!**)
* `GDN S_commit` (`30 × [32, 128, 128]` FP32): **`60.00 MiB`** + 8-tok bufor replay `(k,v,g,β)`: **`3.87 MiB`**
* `GDN conv1d` (`30 × [10, 8192]` BF16): `4.69 MiB` | `PLE conv1d` (`[16, 8192]` BF16): `0.25 MiB`
* `QSA raw-K ring` (`10 × [16, 128]` BF16): `0.04 MiB` | `DFlash2 SWA KV` (`2064` slotów **BF16**): `10.08 MiB`
* **Razem:** **`78.86 MiB` (`c=1`)** / **`315.45 MiB` (`c=4`)** *(w vLLM przez brak deferred-replay + padding PLE wychodzi aż **`789.5 MiB/seq`** w FP32!)*.

### Pojemność KV cache (rezerwa `256 MiB` scratchpad + `512 MiB` kontekst CUDA/cuBLASLt/graf)
Koszt na token (10 warstw QSA + indexer): `FP8+FP8` = **`10,560 B/tok`**, `NVFP4+FP8` = **`6,080 B/tok`**.

| Konfiguracja areny | Wagi | Stany | Scratch+Ctx | **Pula KV** | Max ctx **FP8+FP8** | Max ctx **NVFP4+FP8** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **BF16 dense, `c=1`** | `22.874 GiB` | `78.9 MiB` | `768 MiB` | **`7.689 GiB`** | **`763.5 K`** | **`1,048.6 K` (1M!)** *(+1.75 GiB luzu)* |
| **BF16 dense, `c=4`** | `22.874 GiB` | `315.5 MiB` | `832 MiB` | **`7.396 GiB`** | **`734.4 K`** | **`1,275.5 K`** |
| **FP8 dense + `lm_head`, `c=1`** | `20.748 GiB` | `78.9 MiB` | `768 MiB` | **`9.815 GiB`** | **`974.6 K`** | **`1M`** *(+3.88 GiB luzu)* |
| **FP8 all + DFlash2 FP8, `c=1`** | `19.911 GiB` | `78.9 MiB` | `768 MiB` | **`10.652 GiB`** | **`1M`!** | **`1M`** *(+4.71 GiB luzu)* |

> [!TIP]
> **PLE przez PCIe 4.0 x16:** 1 krok weryfikacji 8 tokenów (`c=1`) czyta z RAM hosta tylko `8 × 16 × 128 B =` **`16 KiB`** (`128` wyrównanych wierszy po 2 linie cache = ~`5–15 µs`, w całości chowane za warstwą 0 `~140 µs`). Wewnątrz `cudaGraphCondTypeWhile` użyj `cudaHostAllocMapped` (nigdy `cudaMallocManaged`!) + **2 MiB hugepages** (obecnie `ulimit -l = 7.84 GiB` — podnieść `LimitMEMLOCK=infinity` lub użyć `vm.nr_hugepages=9900`). W BIOS płyty warto też włączyć **Resizable BAR**.

---

## 3. Pętla `CUDA Graph Conditional WHILE` + rollback stanów na GPU

CUDA **13.3** (`cuda_runtime_api.h:13357`, `libcuda.so.610.57.04`) wspiera natywnie `cudaGraphConditionalHandleCreate` i `cudaGraphCondTypeWhile` — Ryzen 5 5600 wywołuje **`cudaGraphLaunch` raz na całą odpowiedź**, a wątek w Ruście tylko odczytuje lock-free ring buffer w `cudaHostAllocMapped` (bez żadnego `cudaDeviceSynchronize`).

```mermaid
flowchart TD
    A["Rust: 1x cudaGraphLaunch"] --> B["init_step_kernel (seq_len, bonus_tok, m_prev=0, cond=1)"]
    B --> C{"WHILE (cond_handle != 0)"}
    C --> D["1. DFlash2 context KV (tylko t < m_prev) + 5-warstwowy draft (T=8)"]
    D --> E["2. DFlash2 lm_head top-16 + CandidateSelector 1-warp walk"]
    E --> F1["Fork A: PLE ngram hash + 16 KiB UVA gather"]
    E --> F2["Fork B: Target embed + Layer 0 (GDN + NVFP4 MoE)"]
    F1 --> G["Join -> Layers 1..39 (PLE L1, aux taps 20/24/28/32/36, GDN replay, QSA)"]
    F2 --> G
    G --> H["Final HC mixer + target lm_head (T=8)"]
    H --> I["accept_reject_commit: m in 1..8, seq_len+=m, ring->tokens + __threadfence_system()"]
    I --> J["cudaGraphSetConditional(cond, !EOS && !max_tok && !cancel)"]
    J --> C
```

### Kluczowe rollbacki stanów odrzuconych tokenów (`m ∈ [1..8]`)
1. **GDN `S` (60 MiB FP32) — *deferred replay*:** nigdy nie odwracaj delta-rule (niestabilne numerycznie!). Trzymaj 1 zatwierdzone `S_commit` + `3.87 MiB` bufor `(k, v, g, β)` z poprzednich 8 tokenów. Na początku kolejnego kroku CTA wczytuje `S_commit` do rejestrów **raz**, odtwarza `0..m_prev-1`, zapisuje `S_commit`, i od razu jedzie `0..7` nowego bloku (`60 MiB R + 60 MiB W` zamiast `1R + 8W = 540 MiB`!).
2. **GDN `conv1d` (`[10, 8192]`):** przesunięcie okna o `m_prev - 1`.
3. **PLE dilated `conv1d` (`dilation=3`, `[16, 8192]`):** osobny kernel odczytu i zapisu z offsetem `clamp(m_prev - 1, 0, 7)`.
4. **QSA raw-K ring:** rozmiar **min. `16`** (`next_pow2(4 + 7)`), inaczej odrzucone tokeny nadpiszą otwartą 4-tokenową grupę kompresji.
5. **QSA main KV + compressed indexer:** odrzucone wpisy powyżej `seq_len + m` są po prostu nadpisywane w kolejnym kroku.
6. **DFlash2 SWA KV (`2064` slotów BF16):** zapis kontekstu tylko dla `t < m_prev`; 8 tymczasowych K/V zapytania w slotach `[2048..2055]` eliminuje kolizję zawijania modulo `2048`.

### Szkielet CUDA 13.3 + Rust (zero-copy streaming)

```cpp
// csrc/graph_loop.cu (sygnatury zweryfikowane w /usr/local/cuda-13.3/include)
struct alignas(64) HostRingBuffer {
    uint32_t tokens[8192];
    alignas(64) uint64_t tail;   // GPU release.sys -> Rust Acquire
    alignas(64) uint32_t cancel; // Rust Release (SSE drop) -> GPU acquire.sys
    alignas(64) uint32_t done;   // 1=EOS, 2=max_tok, 3=ctx_limit, 4=cancel
};

__device__ __forceinline__ uint32_t ld_acq_sys(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
}

// Wewnątrz accept_reject_commit_kernel:
//   ring->tokens[(tail + i) & 8191] = accepted[i];
//   __threadfence_system();
//   atomicExch_system((unsigned long long*)&ring->tail, tail + m);
//   cudaGraphSetConditional(cond_handle, stop_reason == 0 ? 1u : 0u);

// Budowa grafu (CUDA 13.3 6-arg cudaGraphAddNode):
//   cudaGraphConditionalHandleCreate(&handle, outer, 1, cudaGraphCondAssignDefault);
//   p.type = cudaGraphNodeTypeConditional; p.conditional.type = cudaGraphCondTypeWhile;
//   cudaGraphAddNode(&while_node, outer, nullptr, nullptr, 0, &p);
//   cudaStreamBeginCaptureToGraph(stream, p.conditional.phGraph_out[0], ...);
```

```rust
// crates/qwen4-engine/src/runner.rs — CPU niemal 0% podczas decode
loop {
    let tail = ring.tail.load(Ordering::Acquire);
    while head < tail {
        let tok = unsafe { std::ptr::read_volatile(&ring.tokens[(head & 8191) as usize]) };
        head += 1;
        if tx.send(tok).await.is_err() {
            ring.cancel.store(1, Ordering::Release); // GPU kończy WHILE w <8 ms
            return;
        }
    }
    if ring.done.load(Ordering::Acquire) != 0 && head == ring.tail.load(Ordering::Acquire) { break; }
    tokio::time::sleep(Duration::from_micros(150)).await;
}
```

---

## 4. Gotowe kernele do ponownego użycia bez Pythona/PyTorcha (`115 MB` w cache)

W [vllm_qwen4_cache](file:///mnt/d/qwen_setup/vllm_qwen4_cache) mamy już skompilowane na `sm_120` binaria **bez ani jednego symbolu Pythona/PyTorcha**:
* **FlashInfer `b12x_moe_sm120a_cute_dsl/` (`6× .o`, `1.4M`)** + **`gdn_delta_rule_dsl_sm120a_cute_dsl/` (`8× .o`, `2.1M`):** linkowalne wprost `g++ -shared <x>.o -ltvm_ffi -lcute_dsl_runtime` (albo lekki 120-liniowy shim pod 15 symboli CUDA/TVM-FFI) i wywoływane przez `TVMFFISafeCallType`.
* **`topk.so` (`20M`, 13 eksportów `__tvm_ffi_*`)** + **`sampling.so` (`2.6M`, 11 eksportów)** + **`qsa_sparse_paged_attention` (NVFP4/FP8/BF16):** wyłącznie `libcudart.so.13` + `libtvm_ffi.so` (`1.8M`).
* **Triton `.cubin` (`118` plików, `66` unikalnych kerneli, `7.69 MiB`):** QSA, GDN, PLE, HC, DFlash2, sampling — **0 kerneli** wymaga `global_scratch` lub `tmem`, ładowalne wprost przez `cuModuleLoadData` + `cuLaunchKernel`.
* **Brakuje na dysku:** `rustc`/`cargo` (przy instalacji ustawić `RUSTUP_HOME`/`CARGO_HOME`/`CARGO_TARGET_DIR` na `/mnt/d`, bo `/` ma tylko `12 GiB` wolne!).

---

## 5. Realistyczne projekcje prędkości (`c=1`, fizyczna ściana `1,792 GB/s` GDDR7)

| Silnik / konfiguracja (`c=1`) | Ruch GDDR7 / krok | Realne `ms/krok` | `AL=2.5` (proza) | `AL=3.9` (kod / GSM8K) | `AL=5.8` (struct / math) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Rust+CUDA `WHILE` (**100% BF16 dense**, ≤16K) | `9.5–10.4 GB` | **`7.4–8.8 ms`** | `284–338` | `443–527` | `659–784 tok/s` |
| Rust+CUDA `WHILE` (**100% BF16 dense**, 512K) | `9.7–10.5 GB` | **`8.0–9.6 ms`** | `260–313` | `406–488` | `604–725 tok/s` |
| Rust+CUDA `WHILE` (**FP8 dense + `lm_head` + df2**, ≤16K) | `6.5–7.3 GB` | **`5.2–6.4 ms`** | `391–481` | `609–750` | `906–1,115 tok/s` |

*(Plan wdrożenia: Faza 1 eager parity 2–3 tyg. → Faza 2 single-step CUDA graph 1 tydz. → Faza 3 `WHILE` + ring buffer + `axum` SSE 1 tydz. → Faza 4 opcjonalne FP8 dense + fuzje 2–3 tyg.)*
