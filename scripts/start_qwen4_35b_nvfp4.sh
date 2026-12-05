#!/usr/bin/env bash
# Launcher for RadixArk/Qwen4-35B-A3B-NVFP4 on RTX 5090 (32 GiB VRAM, sm_120)
# Text-only, port 8002, PLE 20B n-gram table pinned in host RAM (UVA).
# Zero writes to root NVMe (/): venv, model, and all JIT caches live on /mnt/d.
set -euo pipefail

VENV="/mnt/d/venvs/vllm_qwen4"
MODEL_DIR="${MODEL_DIR:-/mnt/d/qwen_models/RadixArk-Qwen4-35B-A3B-NVFP4}"
SERVED_NAME="${SERVED_NAME:-RadixArk/Qwen4-35B-A3B-NVFP4}"
CACHE_BASE="/mnt/d/qwen_setup/vllm_qwen4_cache"
LOG_FILE="${LOG_FILE:-/mnt/d/qwen_setup/vllm_qwen4.log}"
PID_FILE="${PID_FILE:-/mnt/d/qwen_setup/vllm_qwen4.pid}"

PORT="${PORT:-8002}"
MOE_BACKEND="${MOE_BACKEND:-flashinfer_b12x}"
KV_DTYPE="${KV_DTYPE:-nvfp4}"
INDEXER_KV_DTYPE="${INDEXER_KV_DTYPE:-fp8}"
MAMBA_SSM_CACHE_DTYPE="${MAMBA_SSM_CACHE_DTYPE-bfloat16}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-131072}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-4}"
MAX_BATCHED_TOKENS="${MAX_BATCHED_TOKENS:-4096}"
GPU_MEM_UTIL="${GPU_MEM_UTIL:-0.95}"
DISABLE_EXTENSIBLE_KV="${DISABLE_EXTENSIBLE_KV:-1}"
# Run G2 default (~8.15 GiB -> ~825K tok KV, max_num_seqs=4, batch=4096 -> 36.6K tok/s prefill):
#   UVA THP host offload of embed_tokens (-970 MiB, bit-exact) + DFlash2 selector (-242 MiB, bit-exact)
#   + DFlash2 dense FP8 (-220 MiB) + CUDA graphs trimmed to c=1..4 (1 2 4 8 16 24 32; DFlash2 K=7 = 8 tok/req!).
#   Set KV_CACHE_MEMORY_BYTES=6500000000 if you prefer ~2.3 GiB FREE VRAM instead of extra KV cache.
#   For c=8 concurrency restore MAX_NUM_SEQS=8 CUDAGRAPH_CAPTURE_SIZES="1 2 4 8 16 24 32 40 48 56 64" KV_CACHE_MEMORY_BYTES=8500000000.
# Run F3 (6.05 GiB -> 612,831 tok KV, all lookup tables in VRAM): VLLM_UVA_EMBED_TOKENS=0 VLLM_UVA_DFLASH2_SELECTOR=0 VLLM_DFLASH2_FP8_DENSE=0 MAX_NUM_SEQS=8 KV_CACHE_MEMORY_BYTES=6500000000
# Run F1 max-KV (6.76 GiB -> 691,299 tok KV): MAX_BATCHED_TOKENS=2048 KV_CACHE_MEMORY_BYTES=7256949350
# Run E pure-BF16 backbone (5.60 GiB -> 572,911 tok KV): FP8_DENSE_MODE="" TARGET_LM_HEAD_QUANT=fp8_w8a16 MAX_BATCHED_TOKENS=2048 KV_CACHE_MEMORY_BYTES=6012954214
# Run C shared-BF16 lm_head (5.20 GiB -> 532,039 tok KV): FP8_DENSE_MODE="" TARGET_LM_HEAD_QUANT="" MAX_BATCHED_TOKENS=2048 KV_CACHE_MEMORY_BYTES=5583667200
KV_CACHE_MEMORY_BYTES="${KV_CACHE_MEMORY_BYTES-8750000000}"
CUDAGRAPH_CAPTURE_SIZES="${CUDAGRAPH_CAPTURE_SIZES:-1 2 4 8 16 24 32}"
SPEC_METHOD="${SPEC_METHOD:-dflash}"
MTP_TOKENS="${MTP_TOKENS:-3}"
DFLASH_MODEL="${DFLASH_MODEL:-/mnt/d/qwen_models/RadixArk-Qwen4-35B-A3B-Dflash2}"
DFLASH_TOKENS="${DFLASH_TOKENS:-7}"
DRAFT_KV_DTYPE="${DRAFT_KV_DTYPE:-bfloat16}"
# Online FP8 mode (zero disk changes; weights quantized in-place from original RadixArk BF16):
#   FP8_DENSE_MODE="s6" (default, Run F3): *lm_head + GDN (in_proj_qkvz, out_proj) +
#       QSA (fused qkv_proj + index_qk_proj, o_proj) + ple.kv_proj (-1.22 GiB vs Run E).
#       Uses hybrid zero-repack Triton W8A16 for M <= VLLM_FP8_TRITON_W8A16_MAX_M (default 24: c=1..3)
#       and AOT Cutlass FP8 W8A8 Tensor Cores for M > 24 (c=4, c=8, prefill).
#   FP8_DENSE_MODE="" : falls back to TARGET_LM_HEAD_QUANT ("fp8_w8a16" | "fp8_w8a8" | "").
FP8_DENSE_MODE="${FP8_DENSE_MODE-s6}"
TARGET_LM_HEAD_QUANT="${TARGET_LM_HEAD_QUANT-fp8_w8a16}"
DRAFT_LM_HEAD_QUANT="${DRAFT_LM_HEAD_QUANT-}"
DRAFT_SAMPLE_METHOD="${DRAFT_SAMPLE_METHOD:-}"
USE_THP="${USE_THP:-true}"
STOP_QWEN38="${STOP_QWEN38:-1}"
FOREGROUND="${FOREGROUND:-0}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

if [ ! -d "$MODEL_DIR" ]; then
    echo "ERROR: Model dir not found: $MODEL_DIR" >&2
    exit 1
fi

mkdir -p \
    "$CACHE_BASE/vllm" \
    "$CACHE_BASE/flashinfer" \
    "$CACHE_BASE/triton" \
    "$CACHE_BASE/inductor" \
    "$CACHE_BASE/nv" \
    "$CACHE_BASE/xdg" \
    "$CACHE_BASE/humming" \
    /mnt/d/tmp

# Stop any previous Qwen4 instance started by this script
if [ -f "$PID_FILE" ]; then
    OLD_PID=$(cat "$PID_FILE" 2>/dev/null || true)
    if [ -n "$OLD_PID" ] && kill -0 "$OLD_PID" 2>/dev/null; then
        echo "Stopping previous vLLM Qwen4 (PID $OLD_PID)..."
        kill -TERM "$OLD_PID" 2>/dev/null || true
        for _ in {1..30}; do
            kill -0 "$OLD_PID" 2>/dev/null || break
            sleep 0.5
        done
        kill -KILL "$OLD_PID" 2>/dev/null || true
    fi
    rm -f "$PID_FILE"
fi

# Optionally stop competing qwen38-nvfp4-text container (without deleting it!)
if [ "$STOP_QWEN38" = "1" ] && docker ps --format '{{.Names}}' 2>/dev/null | grep -qx 'qwen38-nvfp4-text'; then
    echo "Temporarily stopping qwen38-nvfp4-text to free RTX 5090 VRAM..."
    docker update --restart=no qwen38-nvfp4-text >/dev/null 2>&1 || true
    docker stop -t 5 qwen38-nvfp4-text >/dev/null 2>&1 || true
    for _ in {1..20}; do
        USED=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n1 | tr -d ' ')
        [ "${USED:-0}" -le 3500 ] && break
        sleep 0.5
    done
fi

# CUDA / JIT environment pointing strictly to /mnt/d
export CUDA_HOME="$VENV/lib/python3.12/site-packages/nvidia/cu13"
export PATH="$VENV/bin:$CUDA_HOME/bin:$PATH"
export FLASHINFER_CUDA_ARCH_LIST="12.0f"
export TORCH_CUDA_ARCH_LIST="12.0"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export VLLM_CACHE_ROOT="$CACHE_BASE/vllm"
export FLASHINFER_WORKSPACE_BASE="$CACHE_BASE/flashinfer"
export TRITON_CACHE_DIR="$CACHE_BASE/triton"
export TORCHINDUCTOR_CACHE_DIR="$CACHE_BASE/inductor"
export CUDA_CACHE_PATH="$CACHE_BASE/nv"
export XDG_CACHE_HOME="$CACHE_BASE/xdg"
export HUMMING_CACHE_DIR="$CACHE_BASE/humming"
export HF_HOME="/mnt/d/hf_cache"
export HF_HUB_OFFLINE="1"
export TMPDIR="/mnt/d/tmp"
export VLLM_ALLOW_LONG_MAX_MODEL_LEN="1"
export TOKENIZERS_PARALLELISM="false"
# Workaround for vLLM flashinfer_b12x bug: deep_gemm_warmup calls
# get_fused_moe_quant_config() -> refill_derived("_a2_gscale"), overwriting
# _fc2_input_scale in-place from 1.0 back to ~133.6 and corrupting outputs.
export VLLM_USE_DEEP_GEMM="${VLLM_USE_DEEP_GEMM:-0}"
export VLLM_MOE_USE_DEEP_GEMM="${VLLM_MOE_USE_DEEP_GEMM:-0}"
# Exact FP32 w1/w2 alpha (unbaked from FP8 E4M3 subnormal rounding, relL2 15.25% -> 13.29%).
export VLLM_B12X_EXACT_ALPHA="${VLLM_B12X_EXACT_ALPHA:-1}"
# Bit-exact THP pinned host RAM offload via CUDA UVA + online FP8 for DFlash2 dense layers (~+1.43 GiB freed).
export VLLM_UVA_EMBED_TOKENS="${VLLM_UVA_EMBED_TOKENS:-1}"
export VLLM_UVA_DFLASH2_SELECTOR="${VLLM_UVA_DFLASH2_SELECTOR:-1}"
export VLLM_DFLASH2_FP8_DENSE="${VLLM_DFLASH2_FP8_DENSE:-1}"
# Hybrid FP8 cutoff on sm_120: Triton W8A16 (0 act-quant loss) for M<=24, Cutlass W8A8 for M>=32 & prefill.
export VLLM_FP8_TRITON_W8A16_MAX_M="${VLLM_FP8_TRITON_W8A16_MAX_M:-24}"

# Add NVIDIA pip libraries to LD_LIBRARY_PATH so nvrtc/cupti/nccl resolve cleanly
NVIDIA_LIBS=$(find "$VENV/lib/python3.12/site-packages/nvidia" -maxdepth 2 -type d -name lib 2>/dev/null | paste -sd: -)
export LD_LIBRARY_PATH="${NVIDIA_LIBS}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

read -r -a CG_SIZES_ARR <<< "$CUDAGRAPH_CAPTURE_SIZES"
CMD=(
    "$VENV/bin/python" -m vllm.entrypoints.openai.api_server
    --model "$MODEL_DIR"
    --served-model-name "$SERVED_NAME"
    --quantization modelopt_mixed
    --trust-remote-code
    --language-model-only
    --tensor-parallel-size 1
    --dtype bfloat16
    --moe-backend "$MOE_BACKEND"
    --kv-cache-dtype "$KV_DTYPE"
    --attention-config.indexer_kv_dtype "$INDEXER_KV_DTYPE"
    --engram-config "{\"cpu_offload\":true,\"use_thp\":${USE_THP}}"
    --max-model-len "$MAX_MODEL_LEN"
    --gpu-memory-utilization "$GPU_MEM_UTIL"
    --max-num-seqs "$MAX_NUM_SEQS"
    --max-num-batched-tokens "$MAX_BATCHED_TOKENS"
    --enable-prefix-caching
    --enable-chunked-prefill
    --compilation-config '{"cudagraph_mode":"FULL_AND_PIECEWISE"}'
    --cudagraph-capture-sizes "${CG_SIZES_ARR[@]}"
    --enable-auto-tool-choice
    --tool-call-parser qwen4
    --reasoning-parser qwen4
    --enable-prompt-tokens-details
    --host 0.0.0.0
    --port "$PORT"
)

QUANT_DESC="bf16"
if [ -n "$FP8_DENSE_MODE" ]; then
    if [ -n "$DRAFT_LM_HEAD_QUANT" ]; then
        echo "ERROR: Cannot set both FP8_DENSE_MODE ($FP8_DENSE_MODE) and DRAFT_LM_HEAD_QUANT ($DRAFT_LM_HEAD_QUANT); DFlash2 shares target lm_head automatically." >&2
        exit 1
    fi
    case "$FP8_DENSE_MODE" in
        s6)
            CMD+=(--quantization-config '{"targets":{"*lm_head":"fp8_per_channel","*linear_attn.in_proj_qkvz":"fp8_per_channel","*linear_attn.out_proj":"fp8_per_channel","*self_attn.qkv_proj":"fp8_per_channel","*indexer.index_qk_proj":"fp8_per_channel","*self_attn.o_proj":"fp8_per_channel","*ple.kv_proj":"fp8_per_channel"}}')
            QUANT_DESC="fp8_s6(w8a16<=M${VLLM_FP8_TRITON_W8A16_MAX_M})"
            ;;
        *)
            echo "ERROR: Unsupported FP8_DENSE_MODE='$FP8_DENSE_MODE' (expected 's6' or empty)" >&2
            exit 1
            ;;
    esac
elif [ -n "$TARGET_LM_HEAD_QUANT" ]; then
    if [ -n "$DRAFT_LM_HEAD_QUANT" ]; then
        echo "ERROR: Cannot set both TARGET_LM_HEAD_QUANT ($TARGET_LM_HEAD_QUANT) and DRAFT_LM_HEAD_QUANT ($DRAFT_LM_HEAD_QUANT); DFlash2 shares target lm_head automatically." >&2
        exit 1
    fi
    case "$TARGET_LM_HEAD_QUANT" in
        fp8_w8a16)
            # Avoid upstream online/fp8.py:539 missing processed_weight_dims crash in Humming
            if [[ ",${VLLM_DISABLED_KERNELS:-}," != *",HummingFP8ScaledMMLinearKernel,"* ]]; then
                export VLLM_DISABLED_KERNELS="${VLLM_DISABLED_KERNELS:+${VLLM_DISABLED_KERNELS},}HummingFP8ScaledMMLinearKernel"
            fi
            CMD+=(--quantization-config '{"targets":{"*lm_head":{"weight":"fp8_per_channel_static","activation":null}}}')
            QUANT_DESC="lm_head=fp8_w8a16"
            ;;
        fp8_w8a8)
            CMD+=(--quantization-config '{"targets":{"*lm_head":"fp8_per_channel"}}')
            QUANT_DESC="lm_head=fp8_w8a8"
            ;;
        *)
            echo "ERROR: Unsupported TARGET_LM_HEAD_QUANT='$TARGET_LM_HEAD_QUANT' (expected fp8_w8a16, fp8_w8a8, or empty)" >&2
            exit 1
            ;;
    esac
fi

if [ -n "$MAMBA_SSM_CACHE_DTYPE" ]; then
    CMD+=(--mamba-ssm-cache-dtype "$MAMBA_SSM_CACHE_DTYPE")
fi
if [ "$DISABLE_EXTENSIBLE_KV" = "1" ]; then
    CMD+=(--disable-extensible-kv-cache)
fi
if [ -n "$KV_CACHE_MEMORY_BYTES" ]; then
    CMD+=(--kv-cache-memory-bytes "$KV_CACHE_MEMORY_BYTES")
fi

if [ "$SPEC_METHOD" = "dflash" ] && [ "${DFLASH_TOKENS}" -gt 0 ] 2>/dev/null; then
    if [ ! -d "$DFLASH_MODEL" ]; then
        echo "ERROR: DFlash2 model dir not found: $DFLASH_MODEL" >&2
        exit 1
    fi
    SAMPLE_FIELD=""
    if [ -n "$DRAFT_SAMPLE_METHOD" ]; then
        SAMPLE_FIELD=",\"draft_sample_method\":\"${DRAFT_SAMPLE_METHOD}\""
    fi
    LM_QUANT_FIELD=""
    if [ -n "$DRAFT_LM_HEAD_QUANT" ]; then
        LM_QUANT_FIELD=",\"draft_lm_head_quantization\":\"${DRAFT_LM_HEAD_QUANT}\""
    fi
    CMD+=(--speculative-config "{\"method\":\"dflash\",\"model\":\"${DFLASH_MODEL}\",\"num_speculative_tokens\":${DFLASH_TOKENS},\"kv_cache_dtype\":\"${DRAFT_KV_DTYPE}\"${LM_QUANT_FIELD}${SAMPLE_FIELD}}")
    SPEC_DESC="dflash(k=${DFLASH_TOKENS},kv=${DRAFT_KV_DTYPE}${DRAFT_LM_HEAD_QUANT:+,lmq=${DRAFT_LM_HEAD_QUANT}})"
elif [ "$SPEC_METHOD" = "mtp" ] && [ "${MTP_TOKENS}" -gt 0 ] 2>/dev/null; then
    CMD+=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_TOKENS},\"index_share_for_mtp_iteration\":true}")
    SPEC_DESC="mtp(k=${MTP_TOKENS})"
else
    SPEC_DESC="none"
fi

if [ -n "$EXTRA_ARGS" ]; then
    # shellcheck disable=SC2206
    CMD+=($EXTRA_ARGS)
fi

echo "Starting Qwen4-35B-A3B-NVFP4 on :${PORT} | moe=${MOE_BACKEND} kv=${KV_DTYPE} mamba=${MAMBA_SSM_CACHE_DTYPE:-auto} kv_bytes=${KV_CACHE_MEMORY_BYTES:-auto} fp8=${QUANT_DESC} len=${MAX_MODEL_LEN} seqs=${MAX_NUM_SEQS} batched=${MAX_BATCHED_TOKENS} spec=${SPEC_DESC} thp=${USE_THP} exact_alpha=${VLLM_B12X_EXACT_ALPHA} util=${GPU_MEM_UTIL}"
if [ "$FOREGROUND" = "1" ]; then
    exec "${CMD[@]}"
else
    : > "$LOG_FILE"
    nohup "${CMD[@]}" >> "$LOG_FILE" 2>&1 < /dev/null &
    NEW_PID=$!
    echo "$NEW_PID" > "$PID_FILE"
    echo "PID=$NEW_PID | Log: $LOG_FILE"
fi
