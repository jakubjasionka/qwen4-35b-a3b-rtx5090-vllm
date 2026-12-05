#!/usr/bin/env bash
# Apply all 11 non-overlapping vLLM / FlashInfer sm_120 patches cleanly.
# Usage:
#   ./patches/apply_patches.sh /path/to/venv/lib/python3.12/site-packages [--dry-run]
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <site-packages-dir> [--dry-run]" >&2
    exit 2
fi

SITE_PKGS="$(realpath "$1")"
DRY_RUN=0
if [ "${2:-}" = "--dry-run" ]; then
    DRY_RUN=1
fi

PATCH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

if [ ! -d "$SITE_PKGS/vllm" ] || [ ! -d "$SITE_PKGS/flashinfer" ]; then
    echo "ERROR: Expected both vllm/ and flashinfer/ under $SITE_PKGS" >&2
    exit 1
fi

PATCHES=(
    01_pr66787_qwen4_dflash2.patch
    02_b12x_shared_workspace.patch
    03_qsa_nvfp4_sm120.patch
    04_hc_up_gate_mix_sm120.patch
    05_ple_thp_fix.patch
    06_dflash_config_lm_head_quant.patch
    07_dflash_uva_fp8_reclaim.patch
    08_sm120_skinny_gemm.patch
    09_hc_down_silu_sm120.patch
    10_fp8_hybrid_w8a16_sm120.patch
    11_flashinfer_b12x_sm120_mac136_k4vec.patch
)

echo "Target site-packages: $SITE_PKGS (dry_run=$DRY_RUN)"
for p in "${PATCHES[@]}"; do
    f="$PATCH_DIR/$p"
    echo "  Checking $p ..."
    patch -d "$SITE_PKGS" -p1 --dry-run --forward --batch < "$f" >/dev/null
done
echo "All ${#PATCHES[@]} patches passed dry-run cleanly!"

if [ "$DRY_RUN" = "1" ]; then
    exit 0
fi

for p in "${PATCHES[@]}"; do
    f="$PATCH_DIR/$p"
    # Preserve .orig backups only if not already present
    while IFS= read -r rel; do
        target="$SITE_PKGS/$rel"
        if [ -f "$target" ] && [ ! -f "${target}.orig" ]; then
            cp -p "$target" "${target}.orig"
        fi
    done < <(grep -E '^--- a/' "$f" | sed 's|^--- a/||')
    echo "  Applying $p ..."
    patch -d "$SITE_PKGS" -p1 --forward --batch < "$f"
done

TRITON_DST="$SITE_PKGS/vllm/model_executor/layers/quantization/online/_fp8_w8a16_triton.py"
echo "  Installing _fp8_w8a16_triton.py -> $TRITON_DST"
cp -p "$PATCH_DIR/_fp8_w8a16_triton.py" "$TRITON_DST"

echo "Done. Remember to run python -m py_compile on patched files if desired."
