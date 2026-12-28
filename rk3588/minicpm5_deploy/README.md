# RK3588 部署教學：MiniCPM5-15B-A2.5B（CPU + 3-Core NPU MoE）

本目錄收錄在 **Rockchip RK3588 / RK3588S（16 GB RAM）** 上部署 **`openbmb/MiniCPM5-15B-A2.5B`** 與 **`DSpark`** 推測解碼加速引擎的完整原始碼、離線權重打包腳本與操作步驟。

> **授權說明**：本目錄內 C++ 推論引擎與打包工具、上游 `openbmb/MiniCPM5-15B-A2.5B` 及 `openbmb/MiniCPM5-15B-A2.5B-DSpark` 權重皆採用 **Apache-2.0** 開源授權。模型權重檔（約 8.6 GB）不提交至 GitHub，請依下方步驟自官方 Hugging Face 下載並離線轉換。

---

## 系統需求與硬體環境

| 項目 | 規格 |
| :--- | :--- |
| 開發板 | Rockchip RK3588 / RK3588S（4× Cortex-A76 + 4× Cortex-A55 + 3-Core RKNPU） |
| 記憶體 | **16 GB LPDDR4X**（建議鎖頻 2112 MHz / 4224 MT/s，可用 RAM 需 ≥ 10 GB） |
| 作業系統 | Linux aarch64（Kernel 5.10+，含 RKNPU driver） |
| 依賴函式庫 | Rockchip RKNN Runtime（`librknnrt.so` 與 `rknn_matmul_api.h`，請自官方 [rknn-toolkit2](https://github.com/airockchip/rknn-toolkit2) 取得） |
| 編譯與工具 | `g++`（支援 `-march=armv8.2-a+dotprod+fp16`）、Python 3.10+、`numpy`、`tokenizers` |

---

## 核心技術架構

- **模型結構**：28 層 Sparse MoE（Layer 0 Dense，Layers 1–27 為 160 選 16 專家 + 1 共享專家，總參數 15B、單步激活 2.5B）。
- **異質運算分工**：
  - **3-Core RKNPU（2M-W4A8 + QuaRot H2048 + RKP4）**：執行 Attention（QKV / O）、Layer 0 Dense、Shared Expert 與 10-chunk `lm_head` 矩陣運算。
  - **4× Cortex-A76 CPU（ARMv8.2 SDOT `vdotq_s32`）**：執行 16-of-160 Routed Experts 與非線性運算。
  - **DSpark Tree Speculative Decoding（`--dspark-tree`）**：5 層輕量 Draft 模型（`minicpm5_dspark_rkp4.bin`，285 MB）於 NPU 進行多分支草稿驗證加速。
- **實測成效**：開機 `3.7–4.1s` 預載 + `1-token` 預熱常駐；Prefill **`67.0 tok/s`**，Decode **`11.98 tok/s`（Baseline）→ 最高 `19.82 tok/s`（`--dspark-tree`）**；座艙對話首字延遲（TTFT）**`0.77s`**，25 字繁中完整句 **`2.36s`**。

---

## RK3588S 實測效能與加速展示

測試平台：**Rockchip RK3588S**（4×A76 @ 2.4 GHz + 4×A55 + 3-Core RKNPU，16 GB LPDDR4X 鎖定 2112 MHz / 實測頻寬 ~19.9 GB/s）。

### 1. 智慧座艙端到端延遲優化（優化前 vs. 優化後）

| 項目 | 優化前 | 優化後（現行） | 提升幅度 |
| :--- | :--- | :--- | :--- |
| **首字回應延遲（TTFT）** | ~3–5s+（純 CPU 推論） | **`0.77s`**（MiniCPM5 CPU+NPU + 預載常駐） | **縮短 4–6×** |
| **繁中完整回覆（25 字）** | ~5–10s+（純 CPU 推論） | **`2.36s`**（逐字串流 + 分段 TTS） | **提速 3–4×** |
| **模型冷啟動** | 請求時熱機等待 | **`4.1s` 開機預載 + 1-token 預熱（使用時 0s）** | **零冷啟動** |
| **CPU ASR（40 秒測試音檔）** | `21.7s`（A55 小核 0–3） | **`7.3s`**（A76 大核 4–7 錯峰） | **提速 3.0×** |

### 2. Baseline（2M-W4A8 CPU+NPU）vs. DSpark-Tree（`--dspark-tree`）實測對比

在 60 題公開基準（`pub60`，`max_gen=256`）下，Baseline 2M-W4A8 平均 Prefill **`66.98 tok/s`**、Decode **`11.98 tok/s`**（載入 `3.72s`）；開啟 `--dspark-tree` 多分支推測解碼後，生成速度進一步提升 **`1.48× – 1.75×`**：

| 測試題目 | Baseline Decode | DSpark-Tree Decode | 單步平均接受長度 | 加速倍率 |
| :--- | :---: | :---: | :---: | :---: |
| `HumanEval_42` | `11.35 tok/s` | **`16.90 tok/s`** | `4.85 tok/step` | **`1.49×`** |
| `HumanEval_41` | `11.57 tok/s` | **`17.13 tok/s`** | `5.03 tok/step` | **`1.48×`** |
| `HumanEval_91` | `11.31 tok/s` | **`18.19 tok/s`** | `5.23 tok/step` | **`1.61×`** |
| `HumanEval_9` | `11.32 tok/s` | **`19.82 tok/s`** | `5.62 tok/step` | **`1.75×`** |
| `logiqa_1` | `12.69 tok/s` | **`13.71 tok/s`** | `3.00 tok/step` | **`1.08×`** |
| `mgsm_1` | `11.55 tok/s` | **`11.74 tok/s`** | `2.94 tok/step` | **`1.02×`** |

---

## 目錄檔案說明

| 檔案 | 說明 |
| :--- | :--- |
| `minicpm5_15b_npu.cpp` | RK3588 CPU + 3-Core NPU MoE 推論引擎本體（支援 `--draft` / `--dspark` / `--dspark-tree`） |
| `convert_experts_to_rkp4.cpp` | 將 row-major INT4 專家權重（`RME4`）零重新量化重排為 3-Core NPU INT4 原生佈局（`RMP4`） |
| `pack_minicpm5_15b_rkp4.py` | 串流讀取 Q4_K_M GGUF（峰值 RAM < 1.5 GB），套用 QuaRot H2048 旋轉並輸出 RKE1/RMR1/RKP4/RME4 |
| `pack_dspark_rkp4.py` | 將官方 `MiniCPM5-15B-A2.5B-DSpark`（`model.safetensors`）打包為 `minicpm5_dspark_rkp4.bin`（`RKD5`） |
| `config.json` | `openbmb/MiniCPM5-15B-A2.5B` 模型結構設定檔 |
| `../minicpm_adapter.py` | Ollama 相容 HTTP / NDJSON 串流轉接層（支援開機預載預熱與 ChatML 非思考模式） |

---

## 步驟一：取得模型權重（推薦直接下載預打包版）

### 方式 A（推薦）：直接從 Hugging Face 下載已打包好的 `packed_rkp4/`（免轉檔）

我們已將 QuaRot H2048 + 2M-W4A8 + 3-Core NPU 原生佈局預打包完成的權重（Apache-2.0，約 8.6 GB）上傳至 Hugging Face：

👉 **https://huggingface.co/Liao00a00/MiniCPM5-15B-A2.5B-RK3588-RKP4**

```bash
pip install -U huggingface_hub
hf download Liao00a00/MiniCPM5-15B-A2.5B-RK3588-RKP4 --local-dir /userdata/minicpm5_15b
cp rk3588/minicpm5_deploy/minicpm5_15b_npu.cpp /userdata/minicpm5_15b/
```

使用方式 A 可**直接略過步驟二**，跳至「步驟三：編譯 RK3588 C++ 推論引擎」。

### 方式 B：從官方上游模型自行離線打包

在 RK3588 上建立工作目錄 `/userdata/minicpm5_15b`：

```bash
mkdir -p /userdata/minicpm5_15b/packed_rkp4 /userdata/minicpm5_15b/dspark
cp rk3588/minicpm5_deploy/* /userdata/minicpm5_15b/
```

從 Hugging Face 取得官方 Apache-2.0 模型檔案：

1. **主模型（`openbmb/MiniCPM5-15B-A2.5B`）**：
   - 取得 `tokenizer.json` 與 `MiniCPM5-15B-A2.5B-Q4_K_M.gguf`（約 8.5 GB），放入 `/userdata/minicpm5_15b/`。
   - 若官方僅提供 safetensors，可使用 `llama.cpp` 的 `convert_hf_to_gguf.py` + `llama-quantize` 轉為 `Q4_K_M`。
2. **DSpark Draft 模型（`openbmb/MiniCPM5-15B-A2.5B-DSpark`，可選但強烈建議）**：
   - 下載 `model.safetensors`（約 818 MB）與 `config.json` 至 `/userdata/minicpm5_15b/dspark/`。

---

## 步驟二：離線打包為 RK3588 NPU 原生格式（`packed_rkp4/`）

### 2.1 編譯專家權重重排工具
```bash
cd /userdata/minicpm5_15b
g++ -O3 -std=c++17 convert_experts_to_rkp4.cpp -o convert_experts_to_rkp4
```

### 2.2 轉換主模型 GGUF → QuaRot H2048 + 2M-W4A8（RKP4 + RME4）
```bash
python3 pack_minicpm5_15b_rkp4.py \
  /userdata/minicpm5_15b/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  /userdata/minicpm5_15b/packed_rkp4
```

### 2.3 重排 MoE 專家權重為 3-Core NPU 原生佈局
```bash
./convert_experts_to_rkp4 \
  /userdata/minicpm5_15b/packed_rkp4/minicpm5_experts_q4.bin \
  /userdata/minicpm5_15b/packed_rkp4/minicpm5_experts_rkp4.bin

# 轉換完成後可刪除中繼檔節省空間
rm -f /userdata/minicpm5_15b/packed_rkp4/minicpm5_experts_q4.bin
```

### 2.4 打包 DSpark Draft 模型（用於 `--dspark-tree` 模式）
```bash
python3 pack_dspark_rkp4.py \
  /userdata/minicpm5_15b/dspark/model.safetensors \
  /userdata/minicpm5_15b/MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
  /userdata/minicpm5_15b/packed_rkp4/minicpm5_dspark_rkp4.bin
```

完成後 `/userdata/minicpm5_15b/packed_rkp4/` 應包含以下 5 個檔案（總計約 8.6 GB）：
- `emb_quarot_f16.bin`（~511 MB）
- `minicpm5_router.bin`（~34 MB）
- `minicpm5_dense_rkp4.bin`（~569 MB）
- `minicpm5_experts_rkp4.bin`（~7.2 GB）
- `minicpm5_dspark_rkp4.bin`（~285 MB）

---

## 步驟三：編譯 RK3588 C++ 推論引擎

請先確認系統已安裝 Rockchip `librknnrt.so`（通常位於 `/usr/lib/librknnrt.so`）與 `rknn_matmul_api.h`（從 `rknn-toolkit2` 複製至 `/usr/include/` 或以 `-I<路徑>` 指定）：

```bash
cd /userdata/minicpm5_15b
g++ -O3 -std=c++17 -march=armv8.2-a+dotprod+fp16 \
  minicpm5_15b_npu.cpp -o minicpm5_15b_npu \
  -I/usr/include -L/usr/lib -lrknnrt -lpthread -ldl
```

### 快速驗證推論引擎
執行前務必設定 `ulimit -n 65536`（NPU 多層權重需較高檔案描述子上限）：

```bash
ulimit -n 65536
/userdata/minicpm5_15b/minicpm5_15b_npu /userdata/minicpm5_15b/packed_rkp4 --dspark-tree
```

支援的 stdin 互動指令：
- `RESET`：清空 KV Cache
- `RUN <n_tok> <max_gen> <token_id_1> <token_id_2> ...`：推論並逐 token 輸出

---

## 步驟四：啟動 HTTP 串流 API 與完整 AMSC AI 服務

### 4.1 鎖定效能頻率（建議）
```bash
for c in 4 5 6 7; do echo performance | sudo tee /sys/devices/system/cpu/cpu${c}/cpufreq/scaling_governor; done
echo performance | sudo tee /sys/class/devfreq/fdab0000.npu/governor
```

### 4.2 啟動 MiniCPM5 HTTP 轉接服務（`:8088`，自動預載與 1-token 預熱）
```bash
python3 rk3588/minicpm_adapter.py \
  --host 127.0.0.1 \
  --port 8088 \
  --model-name minicpm5-15b \
  --mode dspark-tree \
  --max-tokens 160
```

測試健康檢查與即時生成：
```bash
curl http://127.0.0.1:8088/health
curl http://127.0.0.1:8088/api/generate \
  -H 'Content-Type: application/json' \
  -d '{"model":"minicpm5-15b","prompt":"請用繁體中文簡短提醒疲勞駕駛注意安全","stream":false}'
```

### 4.3 搭配 AMSC AI 其餘常駐服務（錯峰配置）
為避免與 MiniCPM5 競爭 3-Core NPU，其餘服務建議依以下核心分配啟動：
- **SenseVoiceSmall ASR（`:8089`）**：以 ONNX Runtime int8 運行於 A76 大核（`taskset -c 4-7`），不佔用 NPU。
- **BGE-M3 Embeddings（`:18081` / `:11434`）**：CPU 小核常駐（`taskset -c 0-3`）。
- **視覺疲勞偵測 `brain1`（`:5002`）**：預設使用 CPU MediaPipe（`taskset -c 0-3,7`），防止與 15B NPU 引擎在 RKNPU 驅動層互鎖。
- **判斷與對話中樞 `brain2`（`:5001`）**：
  ```bash
  RK3588_LLM_URL=http://127.0.0.1:8088 LOCAL_LLM_MODEL=minicpm5-15b \
    .venv/bin/python -m brain2.app
  ```

---

## 致謝與授權
- 上游模型：[OpenBMB / MiniCPM5-15B-A2.5B](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B)（Apache-2.0）
- 推測解碼模型：[OpenBMB / MiniCPM5-15B-A2.5B-DSpark](https://huggingface.co/openbmb)（Apache-2.0）
- RK3588 2M-W4A8 / QuaRot / RKP4 推論引擎原始碼：Apache-2.0
