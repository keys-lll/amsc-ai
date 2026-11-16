# RK3588：Qwen3-8B + 第三方 rk-llama.cpp

本地文字生成從 Qwen3-VL-2B RKLLM 改為 Qwen3-8B GGUF，直接連 llama-server 的 `/v1/chat/completions`。
無雲端 AI。Android 相機、語音、Flask、MediaPipe、BGE-M3 及意圖分類維持原本設計。
BGE-M3 仍透過 localhost:11434 的 Ollama 提供向量，與這次替換的文字生成服務分開。

## 引擎與模型

- 第三方 NPU 後端：https://github.com/invisiofficial/rk-llama.cpp ，分支 `rknpu2`。
- 預設固定 commit：`e1862168d04f13a9e61826a4167e8be032eedbd9`。
- 模型：https://huggingface.co/Qwen/Qwen3-8B-GGUF ，`Qwen3-8B-Q8_0.gguf`，約 8.71GB。
- Q8_0 是該 NPU 後端支援的格式；不預設使用 Q4_K_M，以免無法利用 NPU。
- 此處的 8B 指 Qwen3-8B 文字模型，不是 Qwen3-VL。

16GB 板子仍需為 NPU 工作緩衝、KV cache、視覺和向量模型保留記憶體。檔案大小不是總記憶體需求，
目前未在板上驗證所有服務同時運行的峰值；若不足，先停其他工作或減少上下文，再評估其他量化版本。
不保證第三方 NPU 後端比 CPU 更快或與原始模型有相同精度，需用實際任務驗證。

## 1. 在 RK3588 建置

需要 64 位元 Ubuntu、廠商 RKNPU 驅動與裝置存取權限。腳本不更換核心或驅動。

```bash
cd ~/amsc-hackathon-cabin-ai
bash rk3588/setup_llama.sh
```

下載並編譯的來源保存在 `rk3588/third_party/rk-llama.cpp`，不提交到 Git。
需要換用另一個相容 fork 時，同時設定 `LLAMA_CPP_REPO`、`LLAMA_CPP_REF`，並使用不同的 `LLAMA_CPP_DIR`。

## 2. 下載模型

```bash
bash rk3588/download_model.sh
```

預設存到 `~/models/Qwen3-8B/Qwen3-8B-Q8_0.gguf`。
可在有網路的筆電下載再複製到板上；不需要重新轉成 RKLLM/RKNN。

## 3. 啟動模型服務

```bash
python3 rk3588/server.py
```

預設只監聽 `127.0.0.1:8088`、單一推論槽、上下文 2048、輸出上限 768 tokens、四條 CPU 執行緒。
啟用 `RKNPU_HYBRID=W8A8_STANDARD`，並檢查引擎可列出 RKNPU 裝置；NPU 是否實際工作仍需看板端日誌與量測。
關閉 Qwen3 思考模式，回覆直接提供最終答案。

```bash
curl http://127.0.0.1:8088/health
curl http://127.0.0.1:8088/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen3-8B","messages":[{"role":"user","content":"請用繁體中文介紹疲勞駕駛的預防方式"}],"max_tokens":256,"stream":false,"chat_template_kwargs":{"enable_thinking":false}}'
```

## 4. 啟動原判斷端

在原本 Python 環境中：

```bash
export RK3588_LLM_URL=http://127.0.0.1:8088
export LOCAL_LLM_MODEL=Qwen3-8B
python -m brain2.app
```

伺服器與 Flask 可在同一塊 RK3588 上。若分開主機，使用 `server.py --host 0.0.0.0`，
並把 `RK3588_LLM_URL` 設成板子的 IP；僅在可信區網使用，服務未設定登入驗證。
Python 函式舊名稱 `call_ollama_generate` 保留給既有呼叫端，實際走 llama.cpp，沒有再呼叫 Ollama 生成。
模型常駐由 llama-server 管理；定期保溫改為 `/health`，不再傳送 Ollama 的 keep_alive。

一般問答等待預算仍為 120 秒、短警示仍為原本的短句。8B 較慢時有可能逾時回到範本，實際板端速度需量測。
Android APK 與後端 URL 不必因模型替換而修改；App 仍透過 Flask 的 5001 埠，影像走 5002 埠。

## 驗證範圍

已測試 HTTP 請求與回應解析、健康檢查、空回應／異常回應處理、啟動參數及純本地生成流程。
尚未連入 RK3588，未完成板端編譯、模型載入、NPU 推論與記憶體壓力測試。
