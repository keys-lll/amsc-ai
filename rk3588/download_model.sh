#!/usr/bin/env bash
set -Eeuo pipefail
model_dir=${QWEN_MODEL_DIR:-"$HOME/models/Qwen3-8B"}
download_env=${HF_DOWNLOAD_ENV:-"$HOME/.local/share/amsc-ai/hf-download"}
python3 -m venv "$download_env"
"$download_env/bin/python" -m pip install --upgrade huggingface_hub
mkdir -p "$model_dir"
export HF_HUB_DOWNLOAD_TIMEOUT=${HF_HUB_DOWNLOAD_TIMEOUT:-120}
export HF_HUB_ETAG_TIMEOUT=${HF_HUB_ETAG_TIMEOUT:-120}
"$download_env/bin/hf" download Qwen/Qwen3-8B-GGUF Qwen3-8B-Q8_0.gguf \
  --local-dir "$model_dir" --max-workers 1
