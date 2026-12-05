import torch
import triton
import triton.language as tl
from vllm import _custom_ops as ops

device = "cuda"
wu = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16)
for _ in range(80):
    _ = wu @ wu
torch.cuda.synchronize()
del wu


def bench_graph_us(make_fn, n_rep, iters=28):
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
def _fp8_w8a16_mma_kernel(
    A_ptr,
    W_ptr,
    S_ptr,
    O_ptr,
    stride_am,
    stride_wn,
    stride_om,
    M_REAL,
    N,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M_REAL
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(
            A_ptr + offs_m[:, None] * stride_am + offs_k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        w = tl.load(
            W_ptr + offs_n[:, None] * stride_wn + offs_k[None, :],
            mask=mask_n[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.bfloat16)
        acc = tl.dot(a, tl.trans(w), acc)
    s = tl.load(S_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    out = (acc * s[None, :]).to(tl.bfloat16)
    tl.store(
        O_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
        out,
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _fp8_w8a16_simt_kernel(
    A_ptr,
    W_ptr,
    S_ptr,
    O_ptr,
    stride_am,
    stride_wn,
    stride_om,
    M: tl.constexpr,
    N,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_m = tl.arange(0, M)
    acc = tl.zeros((M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        a = tl.load(A_ptr + offs_m[:, None] * stride_am + offs_k[None, :]).to(
            tl.float32
        )
        w = tl.load(
            W_ptr + offs_n[:, None] * stride_wn + offs_k[None, :],
            mask=mask_n[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.float32)
        acc += tl.sum(a[:, None, :] * w[None, :, :], axis=2)
    s = tl.load(S_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    out = (acc * s[None, :]).to(tl.bfloat16)
    tl.store(
        O_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
        out,
        mask=mask_n[None, :],
    )


@triton.jit
def _fp8_w8a16_mma_sk_kernel(
    A_ptr,
    W_ptr,
    S_ptr,
    O_ptr,
    stride_am,
    stride_wn,
    stride_om,
    M_REAL,
    N,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M_REAL
    mask_n = offs_n < N
    k_per_split: tl.constexpr = K // SPLIT_K
    k_start = pid_k * k_per_split
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, k_per_split, BLOCK_K):
        offs_k = k_start + k0 + tl.arange(0, BLOCK_K)
        a = tl.load(
            A_ptr + offs_m[:, None] * stride_am + offs_k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        w = tl.load(
            W_ptr + offs_n[:, None] * stride_wn + offs_k[None, :],
            mask=mask_n[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.bfloat16)
        acc = tl.dot(a, tl.trans(w), acc)
    s = tl.load(S_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    res = (acc * s[None, :]).to(tl.bfloat16)
    tl.atomic_add(
        O_ptr + offs_m[:, None] * stride_om + offs_n[None, :],
        res,
        mask=mask_m[:, None] & mask_n[None, :],
        sem="relaxed",
    )


# Also test 2-stage split-K into fp32 scratch? No, check pure sm_120 bf16 mma first + BN=16 gives 128 CTAs for N=2048, 256 CTAs with SPLIT_K=2!
@triton.jit
def _fp8_w8a16_mma_sk_f32_kernel(
    A_ptr,
    W_ptr,
    P_ptr,
    stride_am,
    stride_wn,
    M_REAL,
    N: tl.constexpr,
    K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < M_REAL
    mask_n = offs_n < N
    k_per_split: tl.constexpr = K // SPLIT_K
    k_start = pid_k * k_per_split
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, k_per_split, BLOCK_K):
        offs_k = k_start + k0 + tl.arange(0, BLOCK_K)
        a = tl.load(
            A_ptr + offs_m[:, None] * stride_am + offs_k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        w = tl.load(
            W_ptr + offs_n[:, None] * stride_wn + offs_k[None, :],
            mask=mask_n[:, None],
            other=0.0,
            eviction_policy="evict_first",
        ).to(tl.bfloat16)
        acc = tl.dot(a, tl.trans(w), acc)
    tl.store(
        P_ptr + pid_k * (M_REAL * N) + offs_m[:, None] * N + offs_n[None, :],
        acc,
        mask=mask_m[:, None] & mask_n[None, :],
    )


print("=== ZERO-REPACK FP8 W8A16 (row-major [N,K]) vs Cutlass W8A8 (col-major [K,N] view!) ===")
for label, N, K, cnt in [
    ("GDN qkvz", 12288, 2048, 35),
    ("QSA qkv", 9856, 2048, 10),
    ("out_proj", 2048, 4096, 40),
    ("DF down", 2048, 6144, 5),
    ("DF fc", 2048, 10240, 1),
    ("DF o_proj", 2048, 2048, 5),
    ("DF qkv", 2560, 2048, 6),
    ("sh gateup", 1024, 2048, 40),
    ("lm_head", 248320, 2048, 2),
]:
    mb_fp8 = N * K / 1e6
    n_rep = 1 if N > 50000 else max(4, min(20, int(180 / mb_fp8) + 1))
    w0 = torch.randn(N, K, device=device, dtype=torch.bfloat16) * 0.02
    sb = (w0.abs().amax(dim=1, keepdim=True).float() / 448.0).clamp_min(1.0 / (448.0 * 512.0))
    wf0 = (w0.float() / sb).clamp(-448, 448).to(torch.float8_e4m3fn).contiguous()
    del w0
    wfs = [wf0] + [wf0.clone() for _ in range(n_rep - 1)]
    sb1 = sb.view(-1).contiguous()
    sbc = sb.view(1, N).contiguous()
    x8 = torch.randn(8, K, device=device, dtype=torch.bfloat16)
    x32 = torch.randn(32, K, device=device, dtype=torch.bfloat16)

    def rcut(xx):
        for ww in wfs:
            q, s = ops.scaled_fp8_quant(xx, use_per_token_if_dynamic=True)
            ops.cutlass_scaled_mm(q, ww.t(), scale_a=s, scale_b=sbc, out_dtype=torch.bfloat16)

    tc8 = bench_graph_us(lambda: rcut(x8), n_rep, iters=20)
    tc32 = bench_graph_us(lambda: rcut(x32), n_rep, iters=20)

    out8 = torch.empty(8, N, device=device, dtype=torch.bfloat16)
    best = (9999.0, "")
    for bn, bk, nw, ns in [
        (16, 128, 2, 3),
        (16, 256, 4, 3),
        (16, 512, 4, 2),
        (32, 128, 4, 3),
        (32, 256, 4, 3),
        (64, 128, 4, 3),
        (64, 256, 8, 3),
    ]:
        if N % bn != 0 or K % bk != 0:
            continue
        try:
            t = bench_graph_us(
                lambda: [
                    _fp8_w8a16_mma_kernel[(N // bn,)](
                        x8, ww, sb1, out8, K, K, N, 8, N, K, 16, bn, bk, num_warps=nw, num_stages=ns
                    )
                    for ww in wfs
                ],
                n_rep,
                iters=18,
            )
            if t < best[0]:
                best = (t, f"mma bn={bn} bk={bk} w={nw} s={ns}")
        except Exception:
            pass
    if N <= 2560 and K >= 2048:
        for bn, bk, nw in [(1, 1024, 4), (2, 512, 4), (4, 256, 4), (1, 512, 2), (2, 1024, 4), (2, 256, 2)]:
            if N % bn != 0 or K % bk != 0:
                continue
            try:
                t = bench_graph_us(
                    lambda: [
                        _fp8_w8a16_simt_kernel[(N // bn,)](
                            x8, ww, sb1, out8, K, K, N, 8, N, K, bn, bk, num_warps=nw
                        )
                        for ww in wfs
                    ],
                    n_rep,
                    iters=18,
                )
                if t < best[0]:
                    best = (t, f"simt bn={bn} bk={bk} w={nw}")
            except Exception:
                pass
    # Also test M=32 MMA W8A16
    out32 = torch.empty(32, N, device=device, dtype=torch.bfloat16)
    best32 = 9999.0
    for bn, bk, nw, ns in [(32, 128, 4, 3), (64, 128, 4, 3), (16, 256, 4, 3)]:
        if N % bn != 0 or K % bk != 0:
            continue
        try:
            t = bench_graph_us(
                lambda: [
                    _fp8_w8a16_mma_kernel[(N // bn,)](
                        x32, ww, sb1, out32, K, K, N, 32, N, K, 32, bn, bk, num_warps=nw, num_stages=ns
                    )
                    for ww in wfs
                ],
                n_rep,
                iters=16,
            )
            if t < best32:
                best32 = t
        except Exception:
            pass

    ref = torch.nn.functional.linear(x8.float(), wf0.float() * sb).float()
    _fp8_w8a16_mma_kernel[(N // 16,)](x8, wf0, sb1, out8, K, K, N, 8, N, K, 16, 16, 128, num_warps=2, num_stages=3)
    err = ((out8.float() - ref).norm() / ref.norm() * 100).item()
    print(
        f"  {label:<10} x{cnt:2d} [{N:6d},{K:5d}] {mb_fp8:5.1f}M | M8: Cut={tc8:5.1f}({mb_fp8*1e3/tc8:4.0f}G) TriW8A16={best[0]:5.1f}({mb_fp8*1e3/best[0]:4.0f}G, {best[1]}, e={err:.2f}%) d={(tc8-best[0])*cnt:+5.0f}us | M32: Cut={tc32:5.1f} Tri={best32:5.1f}"
    )
    del wfs, wf0, sb, sb1, sbc, out8, out32, ref
    torch.cuda.empty_cache()
