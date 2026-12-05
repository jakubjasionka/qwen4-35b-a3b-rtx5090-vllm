#!/usr/bin/env python3
"""Safe stepwise GDDR7 memory OC & full-VRAM ECC/bit-error verifier for RTX 5090."""

import argparse
import os
import statistics
import subprocess
import sys
import time

import pynvml
import torch


def get_telemetry(handle):
    clk_gr = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_GRAPHICS)
    clk_mem = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_MEM)
    max_mem = pynvml.nvmlDeviceGetMaxClockInfo(handle, pynvml.NVML_CLOCK_MEM)
    pstate = pynvml.nvmlDeviceGetPerformanceState(handle)
    temp = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
    pwr = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
    off_mem = pynvml.nvmlDeviceGetMemClkVfOffset(handle)
    return dict(clk_gr=clk_gr, clk_mem=clk_mem, max_mem=max_mem, pstate=pstate, temp=temp, pwr=pwr, off_mem=off_mem)


def count_xid():
    try:
        out = subprocess.check_output(["dmesg"], text=True, stderr=subprocess.DEVNULL)
        return sum(1 for ln in out.splitlines() if "NVRM: Xid" in ln)
    except Exception:
        return -1


def set_mem_offset(handle, offset_mhz: int):
    pynvml.nvmlDeviceSetMemClkVfOffset(handle, int(offset_mhz))


def warm_p0(handle, secs=0.5):
    # Warm BOTH core boost clock (~3 GHz) and memory P1/P0 clock cleanly
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    s = torch.empty(128 * 1024 * 1024, device="cuda", dtype=torch.float32)  # 512 MB
    d = torch.empty_like(s)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < secs:
        _ = a @ a
        d.copy_(s)
    tel = get_telemetry(handle)
    torch.cuda.synchronize()
    del a, s, d
    torch.cuda.empty_cache()
    return tel


def bench_bandwidth_suite(handle, sg_cls, sg_fn, fp8_mm_fn):
    device = "cuda"
    # 1. Pure SM GDDR7 stream copy: 512 MiB src -> 512 MiB dst (1.074 GB R+W traffic >> 96 MiB L2)
    # Use vectorized int64 SM kernel (bitwise_not) in CUDA Graph to avoid Copy Engine jitter
    n_bytes = 512 * 1024 * 1024
    elems = n_bytes // 8
    src = torch.randint(-(1 << 62), (1 << 62), (elems,), device=device, dtype=torch.int64)
    dst = torch.empty_like(src)
    cg_cp = torch.cuda.CUDAGraph()
    for _ in range(10):
        torch.bitwise_not(src, out=dst)
    torch.cuda.synchronize()
    with torch.cuda.graph(cg_cp):
        torch.bitwise_not(src, out=dst)
    for _ in range(60):
        cg_cp.replay()
    st = [torch.cuda.Event(True) for _ in range(48)]
    en = [torch.cuda.Event(True) for _ in range(48)]
    for i in range(48):
        st[i].record()
        cg_cp.replay()
        en[i].record()
    for _ in range(10):
        cg_cp.replay()
    tel_copy = get_telemetry(handle)
    torch.cuda.synchronize()
    d_copy_ms = sorted(s.elapsed_time(e) for s, e in zip(st, en))
    d_copy_mid = d_copy_ms[12:-12]
    copy_med_ms = statistics.median(d_copy_mid)
    copy_gbps = (2.0 * n_bytes / 1e9) / (copy_med_ms / 1e3)
    copy_std_pct = 100.0 * statistics.stdev(d_copy_mid) / statistics.mean(d_copy_mid)
    # Bit-exact check on stream R+W
    torch.bitwise_not(dst, out=dst)
    if not torch.equal(src, dst):
        raise RuntimeError("SM stream 512 MiB R+W MISMATCH detected!")
    del cg_cp, src, dst
    torch.cuda.empty_cache()

    # 2. Real Qwen4 out_proj [2048, 4096] BF16 ShapeDynamicSkinnyGemm (24 copies = 402 MB >> 96 MB L2)
    N, K = 2048, 4096
    n_rep = 24
    ws = [torch.randn(N, K, device=device, dtype=torch.bfloat16) * 0.02 for _ in range(n_rep)]
    x8 = torch.randn(8, K, device=device, dtype=torch.bfloat16)
    ck = sg_cls(8, 128, 1, 1, 8, static_k=K)
    # Reference check
    ref_sg = (x8.float() @ ws[0].float().T).to(torch.bfloat16)
    out0 = sg_fn(x8, ws[0], ck)
    sg_err = ((out0.float() - ref_sg.float()).norm() / ref_sg.float().norm()).item()
    if sg_err > 0.01 or not out0.isfinite().all():
        raise RuntimeError(f"SkinnyGemm accuracy anomaly: relL2={sg_err:.4f}")
    cg = torch.cuda.CUDAGraph()
    for _ in range(3):
        for w in ws:
            sg_fn(x8, w, ck)
    torch.cuda.synchronize()
    with torch.cuda.graph(cg):
        for w in ws:
            sg_fn(x8, w, ck)
    for _ in range(15):
        cg.replay()
    st = [torch.cuda.Event(True) for _ in range(36)]
    en = [torch.cuda.Event(True) for _ in range(36)]
    for i in range(36):
        st[i].record()
        cg.replay()
        en[i].record()
    for _ in range(8):
        cg.replay()
    tel_sg = get_telemetry(handle)
    torch.cuda.synchronize()
    sg_us = sorted(s.elapsed_time(e) * 1000.0 / n_rep for s, e in zip(st, en))
    sg_mid = sg_us[8:-8]
    sg_med = statistics.median(sg_mid)
    sg_gbps = (N * K * 2 / 1e3) / sg_med
    sg_std_pct = 100.0 * statistics.stdev(sg_mid) / statistics.mean(sg_mid)
    del cg, ws, x8, ref_sg, out0
    torch.cuda.empty_cache()

    # 3. Real Qwen4 lm_head [248320, 2048] FP8 Triton W8A16 (508.6 MB >> 96 MB L2)
    N, K = 248320, 2048
    w_fp8 = torch.randint(-60, 60, (N, K), device=device, dtype=torch.int8).to(torch.float8_e4m3fn).contiguous()
    w_kn = w_fp8.t()
    sc = torch.full((N, 1), 0.001, device=device, dtype=torch.float32)
    x8 = torch.randn(8, K, device=device, dtype=torch.bfloat16) * 0.1
    cg = torch.cuda.CUDAGraph()
    o_ref = fp8_mm_fn(x8, w_kn, sc).clone()
    torch.cuda.synchronize()
    with torch.cuda.graph(cg):
        o_cg = fp8_mm_fn(x8, w_kn, sc)
    for _ in range(12):
        cg.replay()
    torch.cuda.synchronize()
    if not torch.equal(o_ref, o_cg):
        raise RuntimeError("lm_head FP8 determinism mismatch inside CUDA graph!")
    st = [torch.cuda.Event(True) for _ in range(40)]
    en = [torch.cuda.Event(True) for _ in range(40)]
    for i in range(40):
        st[i].record()
        cg.replay()
        en[i].record()
    torch.cuda.synchronize()
    lm_us = sorted(s.elapsed_time(e) * 1000.0 for s, e in zip(st, en))
    lm_mid = lm_us[5:-5]
    lm_med = statistics.median(lm_mid)
    lm_gbps = (N * K / 1e3) / lm_med
    lm_std_pct = 100.0 * statistics.stdev(lm_mid) / statistics.mean(lm_mid)
    del cg, w_fp8, w_kn, sc, x8, o_ref, o_cg
    torch.cuda.empty_cache()

    return dict(
        tel_copy=tel_copy,
        tel_sg=tel_sg,
        copy_gbps=copy_gbps,
        copy_std_pct=copy_std_pct,
        sg_us=sg_med,
        sg_gbps=sg_gbps,
        sg_std_pct=sg_std_pct,
        lm_us=lm_med,
        lm_gbps=lm_gbps,
        lm_std_pct=lm_std_pct,
    )


def run_vram_memtest(handle, target_gib: float = 29.8, passes: int = 2):
    """Allocate chunks covering almost all 32 GiB VRAM (incl. upper memory banks)
    and verify bit-exact integrity across PAM3/SSN stress patterns."""
    torch.cuda.empty_cache()
    free_b, total_b = torch.cuda.mem_get_info()
    # Use 256 MiB chunks so scratch + base_prng only need 512 MiB total -> covers ~29.2 GiB VRAM!
    chunk_b = 256 * 1024 * 1024  # 256 MiB (int64 = 32M elems)
    reserve_b = int(1.0 * (1024**3))  # 512 MiB for base_prng+scratch + ~512 MiB display/driver headroom
    want_b = min(int(target_gib * (1024**3)), free_b - reserve_b)
    n_chunks = max(1, want_b // chunk_b)
    elems = chunk_b // 8
    actual_gib = (n_chunks * chunk_b) / (1024**3)
    print(f"\n=== FULL-VRAM STRESS TEST: {n_chunks} x 256 MiB = {actual_gib:.2f} GiB (free before={free_b/1024**3:.2f} GiB, passes={passes}) ===")

    # Allocate reusable base_prng + scratch FIRST (in-place math, zero extra temp OOM!)
    base_prng = torch.arange(elems, device="cuda", dtype=torch.int64)
    scratch = torch.bitwise_right_shift(base_prng, 13)
    base_prng.mul_(6364136223846793005)
    base_prng.bitwise_xor_(scratch)
    base_prng.bitwise_xor_(0x5A5A5A5AA5A5A5A5)
    torch.cuda.synchronize()

    chunks = [torch.empty(elems, device="cuda", dtype=torch.int64) for _ in range(n_chunks)]
    free_after, _ = torch.cuda.mem_get_info()
    print(f"  Allocated {actual_gib:.2f} GiB (+0.50 GiB pattern/scratch = {actual_gib+0.5:.2f} GiB) | remaining free VRAM = {free_after/1024**2:.0f} MiB")

    const_patterns = [
        ("0x5555..5555", 0x5555555555555555),
        ("0xAAAA..AAAA", -0x5555555555555556),  # 0xAAAAAAAAAAAAAAAA in signed int64
        ("0x00FF..00FF", 0x00FF00FF00FF00FF),
        ("0x0F0F..F0F0", 0x0F0F0F0FF0F0F0F0),
    ]

    xid0 = count_xid()
    t_start = time.perf_counter()
    errors = 0

    for p in range(passes):
        # 1. Constant switching patterns across ALL banks simultaneously
        for pname, val in const_patterns:
            for c in chunks:
                c.fill_(val)
            torch.cuda.synchronize()
            for ci, c in enumerate(chunks):
                bad = int((c != val).sum().item())
                if bad:
                    print(f"  [FAIL] pass={p} pat={pname} chunk={ci}: {bad} bad int64 words!")
                    errors += bad

        # 2. Address-unique PRNG pattern across ALL banks (catches address-line & crosstalk faults)
        for ci, c in enumerate(chunks):
            salt = (ci + 1) * 0x102030405060708 + p * 0x111111111111111
            torch.bitwise_xor(base_prng, salt, out=c)
        torch.cuda.synchronize()
        tel_mid = get_telemetry(handle)
        for ci, c in enumerate(chunks):
            salt = (ci + 1) * 0x102030405060708 + p * 0x111111111111111
            torch.bitwise_xor(base_prng, salt, out=scratch)
            if not torch.equal(c, scratch):
                bad = int((c != scratch).sum().item())
                print(f"  [FAIL] pass={p} pat=addr-PRNG chunk={ci}: {bad} bad int64 words!")
                errors += bad

        # 3. Bitwise-inverted PRNG (forces every single bit of all ~30 GiB to flip simultaneously!)
        for c in chunks:
            torch.bitwise_not(c, out=c)
        torch.cuda.synchronize()
        for ci, c in enumerate(chunks):
            salt = (ci + 1) * 0x102030405060708 + p * 0x111111111111111
            torch.bitwise_xor(base_prng, salt, out=scratch)
            torch.bitwise_not(scratch, out=scratch)
            if not torch.equal(c, scratch):
                bad = int((c != scratch).sum().item())
                print(f"  [FAIL] pass={p} pat=~addr-PRNG chunk={ci}: {bad} bad int64 words!")
                errors += bad

        # 4. High-BW bank-to-bank copy ring (chunk[i] -> scratch -> verify vs chunk[i])
        for ci in range(n_chunks):
            scratch.copy_(chunks[ci])
            if not torch.equal(scratch, chunks[ci]):
                bad = int((scratch != chunks[ci]).sum().item())
                print(f"  [FAIL] pass={p} pat=D2D-verify chunk={ci}: {bad} bad int64 words!")
                errors += bad

        print(
            f"  Pass {p+1}/{passes} done | errors={errors} | "
            f"clk_mem={tel_mid['clk_mem']} MHz clk_gr={tel_mid['clk_gr']} MHz "
            f"temp={tel_mid['temp']}C pwr={tel_mid['pwr']:.0f}W"
        )

    dt = time.perf_counter() - t_start
    xid1 = count_xid()
    del chunks, base_prng, scratch
    torch.cuda.empty_cache()
    xid_delta = (xid1 - xid0) if (xid0 >= 0 and xid1 >= 0) else 0
    print(f"  MEMTEST RESULT: {'PASS' if (errors == 0 and xid_delta == 0) else 'FAIL'} | {actual_gib:.2f} GiB x {passes} passes in {dt:.1f}s | bit_errors={errors} | new_Xid={xid_delta}")
    return errors == 0 and xid_delta == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-gbps", type=float, default=32.0, help="Hard ceiling in Gbps (default 32.0 = 16001 MHz)")
    ap.add_argument("--step-gbps", type=float, default=1.0, help="Step size in Gbps (default 1.0 = +500 MHz mem clk)")
    ap.add_argument("--memtest-gb", type=float, default=29.5, help="GiB to allocate for full-VRAM stress test")
    ap.add_argument("--memtest-passes", type=int, default=2)
    ap.add_argument("--keep-best", action="store_true", help="Leave GPU at highest clean verified offset (else reset to 0)")
    ap.add_argument("--set-only", type=int, default=None, help="Only set exact NVML offset (e.g. 0) and exit")
    args = ap.parse_args()

    pynvml.nvmlInit()
    handle = pynvml.nvmlDeviceGetHandleByIndex(0)
    mn, mx = pynvml.nvmlDeviceGetMemClkMinMaxVfOffset(handle)
    print(f"GPU: {pynvml.nvmlDeviceGetName(handle)} | NVML mem offset range: ({mn}, {mx}) MHz")

    if args.set_only is not None:
        set_mem_offset(handle, args.set_only)
        print(f"Set NVML mem offset -> {pynvml.nvmlDeviceGetMemClkVfOffset(handle)} MHz")
        pynvml.nvmlShutdown()
        return

    xid_start = count_xid()
    best_offset = 0
    best_gbps_copy = 0.0
    best_gbps_sg = 0.0
    results = []

    try:
        # 0. Reset to 0 for clean baseline
        set_mem_offset(handle, 0)
        base_tel = warm_p0(handle, 0.4)
        base_max = base_tel["max_mem"]
        print(f"\nBaseline P{base_tel['pstate']} clk_mem={base_tel['clk_mem']} MHz (P0 max={base_max} MHz = {base_max*2/1000:.2f} Gbps), temp={base_tel['temp']}C, pwr={base_tel['pwr']:.0f}W")

        # 1. Calibrate NVML unit scale using max_mem (instantaneous, independent of P1/P0 lag)
        set_mem_offset(handle, 1000)
        probe_max = pynvml.nvmlDeviceGetMaxClockInfo(handle, pynvml.NVML_CLOCK_MEM)
        delta_max = probe_max - base_max
        set_mem_offset(handle, 0)
        if 450 <= delta_max <= 550:
            nvml_per_mem_mhz = 2
        elif 950 <= delta_max <= 1050:
            nvml_per_mem_mhz = 1
        else:
            raise RuntimeError(f"Unexpected max_mem delta for NVML +1000: base={base_max} probe={probe_max} (delta={delta_max})")
        print(f"Scale calibration: NVML +1000 -> P0 max_mem +{delta_max} MHz => ratio = {nvml_per_mem_mhz}:1 (NVML MT/s : clocks.mem MHz)")

        # Build step list up to max_gbps (based on P0 max clock: 28.0 -> 32.0 Gbps)
        base_gbps = round(base_max * 2 / 1000.0, 1)  # 28.0
        steps_gbps = []
        g = base_gbps
        while g <= args.max_gbps + 1e-6:
            steps_gbps.append(round(g, 2))
            g += args.step_gbps

        # Pre-import vLLM kernels ONCE before timing so baseline stays thermally/P-state warm
        from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
            SkinnyGemmConfig,
            shape_dynamic_skinny_gemm,
        )
        from vllm.model_executor.layers.quantization.online._fp8_w8a16_triton import (
            fp8_w8a16_triton_mm,
        )

        print("\n=== STEPWISE GDDR7 BANDWIDTH & ECC-RETRY SWEEP ===")
        print(f"{'Target':>6} {'NVML':>6} {'P1/P0 MHz':>11} {'StreamRW':>9} {'std%':>5} {'out_proj(us)':>14} {'std%':>5} {'lm_head(us)':>14} {'std%':>5} {'Cum/IncEff':>12} {'State/Clk/T/W':>18}")
        base_res = None

        for gbps in steps_gbps:
            want_mem_delta = int(round((gbps - base_gbps) * 500.0))  # 1 Gbps = +500 MHz clocks.mem
            nvml_off = want_mem_delta * nvml_per_mem_mhz
            if nvml_off > mx:
                print(f"  Skipping {gbps} Gbps (nvml_off={nvml_off} > max={mx})")
                break
            set_mem_offset(handle, nvml_off)
            time.sleep(0.35)
            warm_p0(handle, 0.5)
            try:
                res = bench_bandwidth_suite(handle, SkinnyGemmConfig, shape_dynamic_skinny_gemm, fp8_w8a16_triton_mm)
            except Exception as e:
                print(f"  [STOP] Error at {gbps:.1f} Gbps (NVML +{nvml_off}): {e}")
                break

            xid_now = count_xid()
            if xid_start >= 0 and xid_now > xid_start:
                print(f"  [STOP] New NVRM Xid detected at {gbps:.1f} Gbps! Rolling back.")
                break

            clk_m = res["tel_sg"]["max_mem"]
            cur_m = res["tel_sg"]["clk_mem"]
            reason = ""
            if base_res is None:
                base_res = res
                scale_eff_s = "     base"
                clean = True
            else:
                clk_ratio = cur_m / base_res["tel_sg"]["clk_mem"]
                d2d_ratio = res["copy_gbps"] / base_res["copy_gbps"]
                lm_ratio = res["lm_gbps"] / base_res["lm_gbps"]
                # Cumulative & incremental efficiency on the two >=500 MB pure GDDR7 streaming benchmarks
                avg_gain = ((d2d_ratio + lm_ratio) / 2.0) - 1.0
                clk_gain = clk_ratio - 1.0
                eff = (avg_gain / clk_gain * 100.0) if clk_gain > 0 else 100.0
                prev = results[-1][2]
                inc_clk = (cur_m / prev["tel_sg"]["clk_mem"]) - 1.0
                inc_d2d = (res["copy_gbps"] / prev["copy_gbps"]) - 1.0
                inc_lm = (res["lm_gbps"] / prev["lm_gbps"]) - 1.0
                inc_eff = (((inc_d2d + inc_lm) / 2.0) / inc_clk * 100.0) if inc_clk > 0 else 100.0
                scale_eff_s = f"{eff:5.1f}/{inc_eff:5.1f}%"
                # Detect silent ECC retry plateau: each +1 Gbps step must grow StreamRW & lm_head
                reasons = []
                if inc_d2d <= 0.010:
                    reasons.append(f"StreamRW +{100*inc_d2d:.2f}%<=1.0%")
                if inc_lm <= 0.010:
                    reasons.append(f"lm_head +{100*inc_lm:.2f}%<=1.0%")
                if eff < 65.0:
                    reasons.append(f"CumEff={eff:.1f}%<65%")
                if inc_eff < 45.0:
                    reasons.append(f"IncEff={inc_eff:.1f}%<45%")
                if res["copy_std_pct"] >= max(3.5, base_res["copy_std_pct"] * 3.0):
                    reasons.append(f"copy_std={res['copy_std_pct']:.2f}%")
                if res["sg_std_pct"] >= 3.5:
                    reasons.append(f"sg_std={res['sg_std_pct']:.2f}%>=3.5%")
                if res["lm_std_pct"] >= 3.5:
                    reasons.append(f"lm_std={res['lm_std_pct']:.2f}%>=3.5%")
                clean = len(reasons) == 0
                reason = ", ".join(reasons)

            print(
                f"{gbps:5.1f}G {nvml_off:+6d} {cur_m:5d}/{clk_m:5d} "
                f"{res['copy_gbps']:8.1f}  {res['copy_std_pct']:4.2f}% "
                f"{res['sg_gbps']:6.1f}({res['sg_us']:5.2f}u) {res['sg_std_pct']:4.2f}% "
                f"{res['lm_gbps']:6.1f}({res['lm_us']:5.1f}u) {res['lm_std_pct']:4.2f}% "
                f"{scale_eff_s:>12} "
                f"P{res['tel_sg']['pstate']} {res['tel_sg']['clk_gr']}M {res['tel_sg']['temp']:2d}C/{res['tel_sg']['pwr']:3.0f}W"
            )
            results.append((gbps, nvml_off, res))
            if clean:
                best_offset = nvml_off
                best_gbps_copy = res["copy_gbps"]
                best_gbps_sg = res["sg_gbps"]
            else:
                print(f"  [ECC-PLATEAU GUARD] Stopped at {gbps:.1f} Gbps ({reason}); best clean NVML offset = {best_offset:+d}")
                break

        # 2. Full-VRAM stress test at best_offset (step down if any error!)
        verified_offset = 0
        cand_list = [off for _, off, _ in reversed(results) if off <= best_offset]
        for off in cand_list:
            if off == 0:
                verified_offset = 0
                break
            set_mem_offset(handle, off)
            time.sleep(0.2)
            print(f"\nTesting full VRAM at NVML offset {off:+d} MHz...")
            ok = run_vram_memtest(handle, target_gib=args.memtest_gb, passes=args.memtest_passes)
            if ok:
                verified_offset = off
                break
            else:
                print(f"  Stepping down from {off:+d} MHz due to memtest error!")

        final_off = verified_offset if args.keep_best else 0
        set_mem_offset(handle, final_off)
        print(f"\n=== SUMMARY: best_verified_nvml_offset={verified_offset:+d} MHz | applied_now={pynvml.nvmlDeviceGetMemClkVfOffset(handle):+d} MHz ===")
    except Exception:
        set_mem_offset(handle, 0)
        raise
    finally:
        pynvml.nvmlShutdown()


if __name__ == "__main__":
    main()
