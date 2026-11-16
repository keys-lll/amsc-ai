# RK3588：Qwen3.5-2B 視覺語言模型

依使用者確認，模型是 **Qwen3.5-2B**；先前的 Qwen3-VL-2B 與 Qwen3-8B／llama.cpp 已從目前部署路徑移除。
使用 Qengineering 的 C++ RK35llm 介面與配套 RKLLM／RKNN Runtime。

- 來源：https://github.com/Qengineering/Qwen3.5-2B-NPU
- 固定版本：604aa4dfc7565d28545687014a5a56714034d03a
- 預轉換模型：https://huggingface.co/Qengineering/Qwen3.5-2B-rk3588
- 語言模型：`qwen3.5-2b_w8a8_rk3588.rkllm`
- 視覺編碼器：`qwen3.5-2b_vision_rk3588.rknn`

此上游版本配套 RKLLM Runtime 1.3.0，README 指定 RKNPU driver 0.9.8。請核對板端相容性，
不要混用舊的 Qwen3-VL-2B Runtime 1.2.3。專案使用內附函式庫，不覆蓋 `/usr/local/lib` 或板端驅動。

## 板端建置與下載

在 RK3588 Ubuntu 的專案目錄：

```bash
bash rk3588/setup_rkllm.sh
bash rk3588/download_model.sh
python3 rk3588/server.py
```

使用獨立 `build-qwen35` 建置目錄，避免沿用舊版 CMake 的函式庫快取。
模型預設放在 `rk3588/Qwen3.5-2B-NPU/models`，權重不提交 Git。

## 啟動判斷端

在原本 Python 環境另開終端機：

```bash
export RK3588_LLM_URL=http://127.0.0.1:8088
export LOCAL_LLM_MODEL=qwen3.5-2b
python -m brain2.app
```

模型服務預設只監聽 `127.0.0.1:8088`；文字輸出上限 768 tokens，上下文 2048，關閉思考模式。
HTTP 介面恢復為 `/api/generate`、`/api/tags` 和 `/health`。Python 舊函式名稱維持相容，
實際生成由 Qwen3.5-2B 的 RKLLM 執行，BGE-M3 向量仍由 localhost:11434 的 Ollama 提供。

```bash
curl http://127.0.0.1:8088/health
curl http://127.0.0.1:8088/api/generate -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.5-2b","prompt":"請用繁體中文詳細介紹疲勞駕駛的預防方式","stream":false}'
```

模型常駐記憶體，每次生成前清除前次歷史。忙碌時回 503，由原本備援處理；推論超過 180 秒會停止 worker，需重啟服務。
一般問答仍可詳細回答（最多等待 120 秒），警示仍保持簡短。無雲端 AI，Android 相機、語音、疲勞偵測及意圖分類保持原樣。

這次沿用原本的文字問答整合：視覺模型檔案隨上游 LoadModel 一併載入，但沒有新增向 Qwen 傳圖片或影片的功能。
Android 影像仍傳給 brain1 做 MediaPipe 疲勞分析。App 仍連 Flask 5001 埠，影像走 5002 埠，無須因本次模型替換重編 APK。

## 驗證範圍

已測試模型名稱／請求介面、健康檢查、Unicode 文字、忙碌／錯誤回應及原本純本地回答規則。
尚未連入 RK3588，未完成板端編譯與 NPU 推論實測。

回覆語氣：警示、追問、環境提醒與一般問答都採溫柔貼心的繁體中文，先理解感受再提供建議，避免責備或生硬命令；安全提醒仍明確。
