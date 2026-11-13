# RK3588 本地 LLM 替換

此版本僅替換文字生成：Ollama Gemma → Qengineering Qwen3-VL-2B-NPU。
BGE-M3 向量服務仍使用 localhost:11434，意圖分類器、視覺、雲端、Android 均保留。
既有 call_ollama 等函式名稱保留，避免修改呼叫端；實際生成改連 RK3588_LLM_URL（預設 http://127.0.0.1:8088）。
目前只接文字輸入，沒有新增看圖功能。

## 在 RK3588 Ubuntu 編譯

```bash
sudo apt install cmake g++ pkg-config libopencv-dev
cd ~/amsc-hackathon-cabin-ai
cmake -S rk3588 -B rk3588/build
cmake --build rk3588/build -j2
```

附帶的 Qengineering 原始碼版本：8e76ac18729babf3bfcbb549239063c625406f72。
來源：https://github.com/Qengineering/Qwen3-VL-2B-NPU
保留其 LICENSE。使用專案內附函式庫，不需要覆蓋 /usr/local/lib。
上游說明要求 RKLLM Runtime 1.2.3、RKNPU driver 0.9.8，請先核對板端相容性；不要直接降級現有驅動。

## 下載上游指定的配套模型（約 2.3GB，尚未隨專案下載）

```bash
cd ~/amsc-hackathon-cabin-ai/rk3588/Qwen3-VL-2B-NPU/models
wget -c https://storage.qengineering.eu/qwen3-vl-2b-instruct_w8a8_rk3588.rkllm
wget -c https://storage.qengineering.eu/qwen3-vl-2b-vision_rk3588.rknn
```

上游 LoadModel 會初始化兩個模型，因此即使僅輸入文字也需要視覺編碼器檔案。

## 啟動

在 RK3588 第一個終端執行（常駐服務，預設輸出 768 tokens、上下文 2048）：

```bash
cd ~/amsc-hackathon-cabin-ai
python3 rk3588/server.py
```

模型載入完成後才開始監聽。第二個終端使用原專案的 Python 環境啟動：

```bash
cd ~/amsc-hackathon-cabin-ai
export RK3588_LLM_URL=http://127.0.0.1:8088
python -m brain2.app
```

BGE-M3 的 Ollama 服務仍需另行啟動。模型狀態探測與 LLM 暖機已改接 8088；其餘原本操作不變。
若判斷端留在另一台電腦，可用 `python3 rk3588/server.py --host 0.0.0.0`，
並於判斷端設定 `RK3588_LLM_URL=http://板子IP:8088`。此服務沒有驗證，只在可信區網使用。

測試：

```bash
curl http://127.0.0.1:8088/health
curl http://127.0.0.1:8088/api/generate -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-vl-2b","prompt":"用一句繁體中文提醒駕駛休息","stream":false}'
```

服務將 NPU 請求序列化，忙碌時回 503，由原本備援流程處理。原專案時間預算未修改；
若板端推論比原本預算慢，原程式可能仍顯示固定範本，需板端測量後再另行決定是否調整。
推論超過服務的 180 秒保護時間會停止 worker，需重新啟動服務。
`keep_alive` 在此介面代表常駐模型的健康檢查；Ollama 的逐次生成 options 不套用，
token 上限改由服務啟動參數 --max-new-tokens 設定。

## 驗證範圍

筆電上檢查 Python 語法與模擬 HTTP 協定；尚未在 RK3588 上編譯或實測 NPU 推論。

目前版本已移除雲端 AI（Gemini SDK 與金鑰需求）；地圖、天氣等非 AI 網路資料保留。開放問答最多等待 120 秒，Android 對話區可捲動閱讀完整回覆；短警示仍維持原本字數限制。
