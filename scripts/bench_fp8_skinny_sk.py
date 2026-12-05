import torch
import triton
import triton.language as tl

device = "cuda"
wu = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16)
for _ in range(80):
    _ = wu @ wu
torch.cuda.synchronize()
del wu


def bench_graph_us(make_fn, n_rep, iters=32):
    g = torch.cuda.CUDAGraph()
    make_fn()
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        make_fn()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    st = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    en = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        st[i].record()
        g.replay()
        en[i].record()
    torch.cuda.synchronize()
    ds = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(st, en))
    mid = ds[iters // 4 : 3 * iters // 4]
    return sum(mid) / len(mid) / n_rep


@triton.jit
def _fp8_w8a16_mma(
    A_ptr, W_ptr, S_ptr, O_ptr,
    stride_am, stride_wn, stride_om,
    M_REAL, N, K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M_REAL
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(A_ptr + offs_m[:, None] * stride_am + offs_k[None, :], mask=mask_m[:, None], other=0.0)
        w = tl.load(W_ptr + offs_n[:, None] * stride_wn + offs_k[None, :], mask=mask_n[:, None], other=0.0, eviction_policy="evict_first").to(tl.bfloat16)
        acc = tl.dot(a, tl.trans(w), acc)
    s = tl.load(S_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    tl.store(O_ptr + offs_m[:, None] * stride_om + offs_n[None, :], (acc * s[None, :]).to(tl.bfloat16), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _fp8_w8a16_mma_sk_part(
    A_ptr, W_ptr, P_ptr,
    stride_am, stride_wn,
    M_REAL, N: tl.constexpr, K: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M_REAL
    mask_n = offs_n < N
    k_per: tl.constexpr = K // SPLIT_K
    k_start = pid_k * k_per
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, k_per, BLOCK_K):
        offs_k = k_start + k0 + tl.arange(0, BLOCK_K)
        a = tl.load(A_ptr + offs_m[:, None] * stride_am + offs_k[None, :], mask=mask_m[:, None], other=0.0)
        w = tl.load(W_ptr + offs_n[:, None] * stride_wn + offs_k[None, :], mask=mask_n[:, None], other=0.0, eviction_policy="evict_first").to(tl.bfloat16)
        acc = tl.dot(a, tl.trans(w), acc)
    tl.store(P_ptr + pid_k * (M_REAL * N) + offs_m[:, None] * N + offs_n[None, :], acc, mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def _fp8_sk_reduce(
    P_ptr, S_ptr, O_ptr,
    M_REAL, N: tl.constexpr, SPLIT_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    base = pid_m * N + offs_n
    stride_k = M_REAL * N
    for sk in tl.static_range(0, SPLIT_K):
        acc += tl.load(P_ptr + sk * stride_k + base, mask=mask_n, other=0.0)
    s = tl.load(S_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    tl.store(O_ptr + base, (acc * s).to(tl.bfloat16), mask=mask_n)


# Also atomic FP32 accumulate + scale? No, atomic_add bf16 or single-pass 2-kernel split-K
scratch = torch.empty(8 * 64 * 12288, device=device, dtype=torch.float32)

for label, N, K in [
    ("GDN qkvz", 12288, 2048),
    ("QSA qkv",   9856, 2048),
    ("out_proj",  2048, 4096),
    ("DF down",   2048, 6144),
    ("DF fc",     2048,10240),
    ("DF o_proj", 2048, 2048),
    ("DF qkv",    2560, 2048),
    ("lm_head", 248320, 2048),
]:
    mb = N * K / 1e6
    n_rep = 1 if N > 50000 else max(4, min(20, int(180 / mb) + 1))
    wf0 = torch.randn(N, K, device=device, dtype=torch.bfloat16).clamp(-400, 400).to(torch.float8_e4m3fn).contiguous()
    wfs = [wf0] + [wf0.clone() for _ in range(n_rep - 1)]
    sb1 = torch.full((N,), 0.001, device=device, dtype=torch.float32)
    x8 = torch.randn(8, K, device=device, dtype=torch.bfloat16)
    o8 = torch.empty(8, N, device=device, dtype=torch.bfloat16)

    best1 = (9999.0, "")
    for bn, bk, nw, ns in [
        (16, 128, 2, 4), (16, 256, 2, 3), (16, 256, 4, 4),
        (32, 128, 2, 3), (32, 128, 2, 4), (32, 128, 4, 4), (32, 128, 4, 5),
        (32, 256, 4, 3), (32, 256, 4, 4),
        (64, 128, 4, 4), (64, 256, 4, 3),
    ]:
        if N % bn != 0 or K % bk != 0: continue
        try:
            t = bench_graph_us(lambda: [_fp8_w8a16_mma[(N//bn,)](x8, ww, sb1, o8, K, K, N, 8, N, K, 16, bn, bk, num_warps=nw, num_stages=ns) for ww in wfs], n_rep, iters=20)
            if t < best1[0]: best1 = (t, f"sk1 bn={bn} bk={bk} w={nw} s={ns}")
        except Exception:
            pass

    best_sk = (9999.0, "")
    if N <= 2560:
        for sk in (2, 4, 8):
            if K % sk != 0: continue
            k_per = K // sk
            for bn, bk, nw, ns in [(16, 128, 2, 3), (32, 128, 2, 3), (32, 128, 4, 3), (32, 256, 4, 3), (16, 256, 4, 3)]:
                if N % bn != 0 or k_per % bk != 0: continue
                try:
                    def run_sk():
                        for ww in wfs:
                            _fp8_w8a16_mma_sk_part[(N//bn, sk)](x8, ww, scratch, K, K, 8, N, K, 16, bn, bk, sk, num_warps=nw, num_stages=ns)
                            _fp8_sk_reduce[(N//256, 8)](scratch, sb1, o8, 8, N, sk, 256, num_warps=4)
                    t = bench_graph_us(run_sk, n_rep, iters=20)
                    if t < best_sk[0]: best_sk = (t, f"sk{sk} bn={bn} bk={bk} w={nw} s={ns}")
                except Exception:
                    pass
    bt, bs = (best1 if best1[0] <= best_sk[0] else best_sk)
    print(f"  {label:<10} [{N:6d},{K:5d}] {mb:5.1f}M | best={bt:5.1f}us ({mb*1e3/bt:4.0f} GB/s) [{bs}] | sk1={best1[0]:5.1f} skN={best_sk[0]:6.1f}")
    del wfs, wf0, sb1, x8, o8
    torch.cuda.empty_cache()
