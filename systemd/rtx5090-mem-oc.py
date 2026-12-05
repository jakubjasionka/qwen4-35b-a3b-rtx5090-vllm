#!/usr/bin/env python3
"""Apply verified NVML GDDR7 mem & optional GPC VF clock offsets on GPU 0 (pure stdlib ctypes)."""
import ctypes
import sys

def main() -> int:
    if len(sys.argv) not in (2, 3):
        print("Usage: rtx5090-mem-oc.py <mem_offset_mhz> [gpc_offset_mhz]", file=sys.stderr)
        return 2
    mem_off = int(sys.argv[1])
    gpc_off = int(sys.argv[2]) if len(sys.argv) == 3 else None
    if not (-2000 <= mem_off <= 4000):
        print(f"Refusing mem_off={mem_off} outside safety guard [-2000, +4000] (<=32.0 Gbps)", file=sys.stderr)
        return 2
    if gpc_off is not None and not (-500 <= gpc_off <= 250):
        print(f"Refusing gpc_off={gpc_off} outside safety guard [-500, +250] MHz", file=sys.stderr)
        return 2
    lib = ctypes.CDLL("libnvidia-ml.so.1")
    rc = lib.nvmlInit_v2()
    if rc != 0:
        print(f"nvmlInit_v2 failed: rc={rc}", file=sys.stderr)
        return 1
    try:
        h = ctypes.c_void_p()
        rc = lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h))
        if rc != 0:
            print(f"nvmlDeviceGetHandleByIndex_v2 failed: rc={rc}", file=sys.stderr)
            return 1
        cur_m = ctypes.c_int()
        lib.nvmlDeviceGetMemClkVfOffset(h, ctypes.byref(cur_m))
        if cur_m.value != mem_off:
            rc = lib.nvmlDeviceSetMemClkVfOffset(h, mem_off)
            if rc != 0:
                print(f"nvmlDeviceSetMemClkVfOffset({mem_off}) failed: rc={rc}", file=sys.stderr)
                return 1
            lib.nvmlDeviceGetMemClkVfOffset(h, ctypes.byref(cur_m))
        cur_g = ctypes.c_int()
        lib.nvmlDeviceGetGpcClkVfOffset(h, ctypes.byref(cur_g))
        if gpc_off is not None and cur_g.value != gpc_off:
            rc = lib.nvmlDeviceSetGpcClkVfOffset(h, gpc_off)
            if rc != 0:
                print(f"nvmlDeviceSetGpcClkVfOffset({gpc_off}) failed: rc={rc}", file=sys.stderr)
                return 1
            lib.nvmlDeviceGetGpcClkVfOffset(h, ctypes.byref(cur_g))
        max_mem = ctypes.c_uint()
        lib.nvmlDeviceGetMaxClockInfo(h, 2, ctypes.byref(max_mem))
        print(
            f"GPU 0 NVML offsets: mem={cur_m.value:+d} MHz "
            f"(P0 max={max_mem.value} MHz = {max_mem.value*2/1000:.2f} Gbps), "
            f"gpc={cur_g.value:+d} MHz"
        )
    finally:
        lib.nvmlShutdown()
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
