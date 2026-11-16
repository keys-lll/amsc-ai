#!/usr/bin/env bash
set -Eeuo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
download_env=${HF_DOWNLOAD_ENV:-"$HOME/.local/share/amsc-ai/hf-download"}
model_dir=${QWEN_MODEL_DIR:-"$root/Qwen3.5-2B-NPU/models"}
python3 -m venv "$download_env"
"$download_env/bin/python" -m pip install --upgrade huggingface_hub
export HF_HUB_DOWNLOAD_TIMEOUT=${HF_HUB_DOWNLOAD_TIMEOUT:-120}
export HF_HUB_ETAG_TIMEOUT=${HF_HUB_ETAG_TIMEOUT:-120}
"$download_env/bin/hf" download Qengineering/Qwen3.5-2B-rk3588 \
  qwen3.5-2b_w8a8_rk3588.rkllm qwen3.5-2b_vision_rk3588.rknn \
  --local-dir "$model_dir" --max-workers 1
