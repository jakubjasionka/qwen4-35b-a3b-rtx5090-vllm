# SPDX-License-Identifier: Apache-2.0
"""Zero-repack Triton FP8 (E4M3) W8A16 per-channel GEMM for small decode M on sm_120.

Operates directly on the contiguous row-major `[N, K]` `float8_e4m3fn` storage
already held by `CutlassFP8ScaledMMLinearKernel` (where `layer.weight` is its
zero-copy transposed column-major `[K, N]` view with `stride(0) == 1`).
Allows dynamic hybrid dispatch with ZERO extra VRAM:
  - M <= max_m (decode c=1..4): this W8A16 kernel (no activation quantization,
    relL2 ~2.66% vs ~3.75% W8A8, faster than both Cutlass W8A8 and Marlin W8A16).
  - M >  max_m (c=8 & prefill):  AOT Cutlass FP8 W8A8 Tensor Core GEMM.
"""

from __future__ import annotations

import os

import torch
import triton
import triton.language as tl

_SCRATCH_BY_STREAM: dict[tuple[int, int], torch.Tensor] = {}


def get_hybrid_w8a16_max_m() -> int:
    return int(os.environ.get("VLLM_FP8_TRITON_W8A16_MAX_M", "32"))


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
def _fp8_w8a16_mma_sk_part_kernel(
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
    k_per: tl.constexpr = K // SPLIT_K
    k_start = pid_k * k_per
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, k_per, BLOCK_K):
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


@triton.jit
def _fp8_sk_reduce_kernel(
    P_ptr,
    S_ptr,
    O_ptr,
    M_REAL,
    N: tl.constexpr,
    SPLIT_K: tl.constexpr,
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


def _get_scratch(device: torch.device, min_elems: int) -> torch.Tensor:
    if torch.cuda.is_current_stream_capturing():
        # Allocate from the active CUDA graph memory pool (reused across layers
        # inside the same graph; never cached globally across graph lifetimes).
        return torch.empty(min_elems, device=device, dtype=torch.float32)
    stream_id = int(torch.cuda.current_stream(device).cuda_stream)
    key = (device.index or 0, stream_id)
    buf = _SCRATCH_BY_STREAM.get(key)
    if buf is None or buf.numel() < min_elems:
        cap = max(min_elems, 8 * 32 * 4096)
        buf = torch.empty(cap, device=device, dtype=torch.float32)
        _SCRATCH_BY_STREAM[key] = buf
    return buf


def fp8_w8a16_triton_mm(
    x: torch.Tensor,
    w_kn: torch.Tensor,
    weight_scale: torch.Tensor,
    logical_n: int | None = None,
) -> torch.Tensor | None:
    """Compute `x @ (w_kn * scale)` in BF16 without quantizing `x`.

    Returns None when shape/alignment/dtype does not qualify (caller falls back
    to `CutlassFP8ScaledMMLinearKernel`).
    """
    if (
        x.dtype != torch.bfloat16
        or not x.is_cuda
        or x.ndim != 2
        or x.stride(1) != 1
        or w_kn.dtype != torch.float8_e4m3fn
        or w_kn.ndim != 2
        or w_kn.stride(0) != 1
    ):
        return None

    m, k = x.shape
    wk, n = w_kn.shape
    if wk != k or k % 128 != 0 or n % 32 != 0:
        return None
    if weight_scale.numel() != n or weight_scale.dtype != torch.float32:
        return None

    w_nk = w_kn.t()  # zero-copy contiguous [N, K] row-major view
    if w_nk.stride(1) != 1:
        return None
    s_1d = weight_scale.reshape(n)
    if not s_1d.is_contiguous():
        return None

    out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    block_m = 16 if m <= 16 else 32

    # Split-K beats sk=1 on RTX 5090 (170 SMs) when N <= 2560 and K >= 2048 at M <= 16.
    split_k = 1
    if m <= 16 and n <= 2560 and n % 256 == 0:
        if k in (4096, 10240):
            split_k = 8
        elif k in (2048, 6144):
            split_k = 4

    if split_k > 1 and (k // split_k) % 128 == 0:
        scratch = _get_scratch(x.device, split_k * m * n)
        _fp8_w8a16_mma_sk_part_kernel[(n // 32, split_k)](
            x,
            w_nk,
            scratch,
            x.stride(0),
            w_nk.stride(0),
            m,
            n,
            k,
            BLOCK_M=block_m,
            BLOCK_N=32,
            BLOCK_K=128,
            SPLIT_K=split_k,
            num_warps=4,
            num_stages=3,
        )
        _fp8_sk_reduce_kernel[(n // 256, m)](
            scratch,
            s_1d,
            out,
            m,
            n,
            SPLIT_K=split_k,
            BLOCK_N=256,
            num_warps=4,
        )
    else:
        num_warps = 2 if (n == 9856 and m <= 16) else 4
        num_stages = 4 if n >= 200000 else 3
        block_k = 256 if (n <= 2560 and k % 256 == 0 and m > 16) else 128
        _fp8_w8a16_mma_kernel[(n // 32,)](
            x,
            w_nk,
            s_1d,
            out,
            x.stride(0),
            w_nk.stride(0),
            out.stride(0),
            m,
            n,
            k,
            BLOCK_M=block_m,
            BLOCK_N=32,
            BLOCK_K=block_k,
            num_warps=num_warps,
            num_stages=num_stages,
        )

    if logical_n is not None and logical_n != n:
        return out[:, :logical_n].contiguous()
    return out
