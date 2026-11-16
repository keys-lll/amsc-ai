#!/usr/bin/env bash
set -Eeuo pipefail
if [[ $(uname -m) != aarch64 ]]; then
  echo '請在 RK3588 64 位元 Linux 上執行此腳本。' >&2
  exit 1
fi
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
llama_repo=${LLAMA_CPP_REPO:-https://github.com/invisiofficial/rk-llama.cpp.git}
llama_ref=${LLAMA_CPP_REF:-e1862168d04f13a9e61826a4167e8be032eedbd9}
llama_dir=${LLAMA_CPP_DIR:-"$root/third_party/rk-llama.cpp"}
sudo apt-get update
sudo apt-get install -y git build-essential cmake pkg-config libcurl4-openssl-dev python3-venv
if [[ ! -d "$llama_dir/.git" ]]; then
  mkdir -p "$llama_dir"
  git -C "$llama_dir" init
  git -C "$llama_dir" remote add origin "$llama_repo"
fi
if [[ -n $(git -C "$llama_dir" status --porcelain) ]]; then
  echo 'llama.cpp 來源有未提交修改，停止以免覆蓋。' >&2
  exit 1
fi
git -C "$llama_dir" fetch --depth 1 origin "$llama_ref"
git -C "$llama_dir" checkout --detach FETCH_HEAD
cmake -S "$llama_dir" -B "$llama_dir/build" \
  -DLLAMA_RKNPU2=ON -DLLAMA_BUILD_TESTS=OFF -DGGML_NATIVE=ON -DCMAKE_BUILD_TYPE=Release
cmake --build "$llama_dir/build" --target llama-server -j2
printf '\n已建置版本：\n'
git -C "$llama_dir" rev-parse HEAD
printf '\n請確認 NPU 驅動與使用者存取權限，再執行 python3 rk3588/server.py。\n'
