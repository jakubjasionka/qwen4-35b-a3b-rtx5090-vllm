#!/usr/bin/env bash
# Launch Qwen4-35B-A3B RTX 5090 Local Chat UI (pure stdlib Python + NVML ctypes)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export CHAT_UI_HOST="${CHAT_UI_HOST:-127.0.0.1}"
export CHAT_UI_PORT="${CHAT_UI_PORT:-8080}"
export VLLM_URL="${VLLM_URL:-http://127.0.0.1:8002}"
export PYTHONDONTWRITEBYTECODE=1

exec python3 -u "$REPO_ROOT/chat_ui/server.py"
