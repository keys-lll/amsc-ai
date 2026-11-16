#!/usr/bin/env bash
set -Eeuo pipefail
if [[ $(uname -m) != aarch64 ]]; then
  echo '請在 RK3588 的 64 位元 Ubuntu 上編譯。' >&2
  exit 1
fi
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
sudo apt-get update
sudo apt-get install -y build-essential cmake pkg-config libopencv-dev python3-venv
cmake -S "$root" -B "$root/build-qwen35" \
  -DCMAKE_BUILD_TYPE=Release \
  -DRK_LIB_PATH="$root/Qwen3.5-2B-NPU/aarch64/library"
cmake --build "$root/build-qwen35" --target cabin_qwen -j2
