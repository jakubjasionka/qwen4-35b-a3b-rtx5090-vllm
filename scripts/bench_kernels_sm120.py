import torch
from vllm import _custom_ops as ops
from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
    prepare_fp8_layer_for_marlin,
    apply_fp8_marlin_linear,
)

device = "cuda"
# Warm GPU boost clock
wu = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16)
for _ in range(100):
    _ = wu @ wu
torch.cuda.synchronize()
del wu

l2 = torch.empty(48 * 1024 * 1024, dtype=torch.int32, device=device)

def bench_us(fn, warmup=10, iters=28, flush=True):
    for _ in range(warmup):
        if flush:
            l2.zero_()
        fn()
    torch.cuda.synchronize()
    st = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    en = [torch.cuda.Event(enable_timing=True) for _ in range(iters)]
    for i in range(iters):
        if flush:
            l2.zero_()
        st[i].record()
        fn()
        en[i].record()
    torch.cuda.synchronize()
    ds = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(st, en))
    mid = ds[iters // 4 : 3 * iters // 4]
    return sum(mid) / len(mid)

def bench_graph_us(make_fn, n_rep, iters=40):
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

def make_marlin_fp8(w_bf16):
    N, K = w_bf16.shape
    amax = w_bf16.abs().amax(dim=1, keepdim=True).float()
    sb = (amax / 448.0).clamp_min(1.0 / (448.0 * 512.0))
    wf = (w_bf16.float() / sb).clamp(-448, 448).to(torch.float8_e4m3fn)
    ml = torch.nn.Module()
    ml.weight = torch.nn.Parameter(wf.t().clone(), requires_grad=False)
    ml.weight_scale = torch.nn.Parameter(sb.view(N).contiguous(), requires_grad=False)
    ml.output_size_per_partition = N
    ml.input_size_per_partition = K
    ml.logical_widths = [N]
    ml.weight_block_size = None
    ml.orig_dtype = torch.bfloat16
    ml.params_dtype = torch.bfloat16
    ml.input_dtype = torch.bfloat16
    prepare_fp8_layer_for_marlin(ml, size_k_first=True)
    return wf.t(), sb.view(1, N).contiguous(), ml

print("=== 1. LM_HEAD [248320, 2048] (1017.1MB BF16 / 508.6MB FP8, L2-flushed) ===")
N, K = 248320, 2048
w = torch.randn(N, K, device=device, dtype=torch.bfloat16) * 0.02
wfc, sbc, ml = make_marlin_fp8(w)
x8 = torch.randn(8, K, device=device, dtype=torch.bfloat16)
ref = torch.nn.functional.linear(x8, w).float()
xq, xs = ops.scaled_fp8_quant(x8, use_per_token_if_dynamic=True)
oc = ops.cutlass_scaled_mm(xq, wfc, scale_a=xs, scale_b=sbc, out_dtype=torch.bfloat16).float()
om_t = apply_fp8_marlin_linear(x8, ml.weight, ml.weight_scale, None, N, K, bias=None, use_fp32_reduce=True).float()
om_f = apply_fp8_marlin_linear(x8, ml.weight, ml.weight_scale, None, N, K, bias=None, use_fp32_reduce=False).float()
print(f"  relL2: Cutlass W8A8={((oc-ref).norm()/ref.norm()*100):.2f}% | Marlin W8A16 fp32={((om_t-ref).norm()/ref.norm()*100):.2f}% | bf16={((om_f-ref).norm()/ref.norm()*100):.2f}%")

for M in (1, 7, 8, 16, 32, 64):
    x = torch.randn(M, K, device=device, dtype=torch.bfloat16)
    tb = bench_us(lambda: torch.nn.functional.linear(x, w), iters=28)
    def run_cut():
        q, s = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
        return ops.cutlass_scaled_mm(q, wfc, scale_a=s, scale_b=sbc, out_dtype=torch.bfloat16)
    tc = bench_us(run_cut, iters=28)
    tmt = bench_us(lambda: apply_fp8_marlin_linear(x, ml.weight, ml.weight_scale, None, N, K, bias=None, use_fp32_reduce=True), iters=28)
    tmf = bench_us(lambda: apply_fp8_marlin_linear(x, ml.weight, ml.weight_scale, None, N, K, bias=None, use_fp32_reduce=False), iters=28)
    print(f"  M={M:2d} | BF16={tb:5.1f}us ({1017.1e3/tb:4.0f}G) | FP8 Cut={tc:5.1f}us ({508.6e3/tc:4.0f}G) | FP8 Mar(fp32={tmt:5.1f}us {508.6e3/tmt:4.0f}G | bf16={tmf:5.1f}us {508.6e3/tmf:4.0f}G)")
del w, wfc, sbc, ml
torch.cuda.empty_cache()

print("\n=== 2. DENSE SHAPES (cold L2 via >180MB rotating weights inside CUDA Graph) ===")
shapes = [
    ("GDN in_proj_qkvz", 12288, 2048, 30),
    ("QSA qkv_proj+idx",  9856, 2048, 10),
    ("GDN/QSA out_proj",  2048, 4096, 40),
    ("DF down_proj",      2048, 6144,  5),
    ("DF fc",             2048,10240,  1),
    ("DF o_proj",         2048, 2048,  5),
    ("DF qkv_proj",       2560, 2048,  6),
    ("shared gate_up",    1024, 2048, 40),
    ("shared down_proj",  2048,  512, 40),
]
for label, N, K, cnt in shapes:
    mb = N * K * 2 / 1e6
    n_rep = max(4, min(16, int(180 / mb) + 1))
    ws = [torch.randn(N, K, device=device, dtype=torch.bfloat16) * 0.02 for _ in range(n_rep)]
    x8 = torch.randn(8, K, device=device, dtype=torch.bfloat16)
    x16 = torch.randn(16, K, device=device, dtype=torch.bfloat16)
    x64 = torch.randn(64, K, device=device, dtype=torch.bfloat16)
    tb8  = bench_graph_us(lambda: [torch.nn.functional.linear(x8, ww) for ww in ws], n_rep)
    tb16 = bench_graph_us(lambda: [torch.nn.functional.linear(x16, ww) for ww in ws], n_rep)
    tb64 = bench_graph_us(lambda: [torch.nn.functional.linear(x64, ww) for ww in ws], n_rep)
    # Also test split-K=2 or 4 in pure PyTorch for wide-K BF16 [2048, >=4096]
    tbsk = float("nan")
    if N == 2048 and K >= 4096:
        sk = 4 if K >= 6144 else 2
        w_sk = [ww.view(N, sk, K // sk).permute(1, 0, 2).contiguous() for ww in ws]
        x8_sk = x8.view(8, sk, K // sk).permute(1, 0, 2).contiguous()
        tbsk = bench_graph_us(lambda: [torch.bmm(x8_sk, wwk.transpose(1, 2)).sum(dim=0) for wwk in w_sk], n_rep)
        del w_sk
    wfc, sbc, ml = make_marlin_fp8(ws[0])
    del ws
    torch.cuda.empty_cache()
    n_rf = max(4, min(18, int(180 / (mb / 2)) + 1))
    wfcs = [wfc.clone() for _ in range(n_rf)]
    def rcut(xx):
        for ww in wfcs:
            q, s = ops.scaled_fp8_quant(xx, use_per_token_if_dynamic=True)
            ops.cutlass_scaled_mm(q, ww, scale_a=s, scale_b=sbc, out_dtype=torch.bfloat16)
    tc8 = bench_graph_us(lambda: rcut(x8), n_rf)
    tc64 = bench_graph_us(lambda: rcut(x64), n_rf)
    del wfcs
    torch.cuda.empty_cache()
    mlws = [ml.weight.clone() for _ in range(n_rf)]
    tm8 = bench_graph_us(lambda: [apply_fp8_marlin_linear(x8, mw, ml.weight_scale, None, N, K, bias=None, use_fp32_reduce=True) for mw in mlws], n_rf)
    tm64 = bench_graph_us(lambda: [apply_fp8_marlin_linear(x64, mw, ml.weight_scale, None, N, K, bias=None, use_fp32_reduce=True) for mw in mlws], n_rf)
    sk_s = f" bmmSK={tbsk:4.1f}" if N == 2048 and K >= 4096 else ""
    print(f"  {label:<17} x{cnt:2d} [{N:5d},{K:5d}] {mb:4.1f}M | BF16: M8={tb8:4.1f}({mb*1e3/tb8:4.0f}G) M16={tb16:4.1f} M64={tb64:4.1f}{sk_s} | FP8 M8: cut={tc8:4.1f} mar={tm8:4.1f} | M64: cut={tc64:4.1f} mar={tm64:4.1f}")
    del wfc, sbc, ml, mlws
    torch.cuda.empty_cache()

print("\n=== 3. HcDownSiluMma [M, 8192] @ [260, 8192].T (4.26MB x 80 = 340.8MB/step!) ===")
from vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_down_silu import HcDownSiluGemm
from vllm.models.qwen4_exp.nvidia.ops.cute_dsl._hc_down_silu_mma import HcDownSiluMma
import cutlass.cute as cute
from cutlass import BFloat16
from quack.compile_utils import make_fake_tensor

n_rep = 45 # 45 * 4.46MB = 200 MB > 96 MB L2
ws_hc = [torch.randn(272, 8192, device=device, dtype=torch.bfloat16) * 0.02 for _ in range(n_rep)]
x8_hc = torch.randn(8, 8192, device=device, dtype=torch.bfloat16)
out_hc = torch.empty(8, 260, device=device, dtype=torch.bfloat16)
x16_hc = torch.randn(16, 8192, device=device, dtype=torch.bfloat16)
out16_hc = torch.empty(16, 260, device=device, dtype=torch.bfloat16)
x64_hc = torch.randn(64, 8192, device=device, dtype=torch.bfloat16)

tb_hc8 = bench_graph_us(lambda: [torch.nn.functional.linear(x8_hc, ww) for ww in ws_hc], n_rep)
tb_hc16 = bench_graph_us(lambda: [torch.nn.functional.linear(x16_hc, ww) for ww in ws_hc], n_rep)
print(f"  cuBLAS BF16 (no SiLU): M8={tb_hc8:.2f}us ({4.46e3/tb_hc8:.0f}G) | M16={tb_hc16:.2f}us")

for sk, stages, tn in [(6, 5, 8), (4, 5, 8), (4, 4, 8), (4, 3, 8), (8, 4, 8), (8, 3, 8), (2, 5, 8), (4, 4, 16), (8, 4, 16)]:
    try:
        gemm = HcDownSiluMma(tile_n=tn, num_stages=stages, split_k=sk, rank=256, hc=4)
        M_s, K_s, N_s = cute.sym_int(), cute.sym_int(), cute.sym_int()
        compiled = cute.compile(
            gemm,
            make_fake_tensor(BFloat16, (M_s, K_s), divisibility=8),
            make_fake_tensor(BFloat16, (N_s, K_s), divisibility=8),
            make_fake_tensor(BFloat16, (M_s, 260), divisibility=4),
            options="--enable-tvm-ffi",
        )
        t8 = bench_graph_us(lambda: [compiled(x8_hc, ww, out_hc) for ww in ws_hc], n_rep)
        t16 = bench_graph_us(lambda: [compiled(x16_hc, ww, out16_hc) for ww in ws_hc], n_rep)
        print(f"  HcDownSiluMma sk={sk} st={stages} tn={tn:2d} (ctas={((260+tn-1)//tn)*sk:3d}): M8={t8:.2f}us ({4.26e3/t8:.0f}G, 80x={80*t8:.0f}us) | M16={t16:.2f}us (80x={80*t16:.0f}us)")
    except Exception as e:
        print(f"  HcDownSiluMma sk={sk} st={stages} tn={tn:2d}: ERR {str(e)[:90]}")
