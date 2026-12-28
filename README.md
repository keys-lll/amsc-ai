# AMSC AI｜智慧座艙疲勞偵測系統

🌐 **公開專案展示網站（含實機展示影片）**：https://keys-lll.github.io/amsc-ai/  
📦 **Android 車機 APK 下載**：https://github.com/keys-lll/amsc-ai/releases  
⚡ **RK3588 MiniCPM5-15B 獨立部署倉庫**：https://github.com/keys-lll/MiniCPM5-15B-RK3588-NPU  
🤗 **預打包權重下載（Hugging Face）**：https://huggingface.co/Liao00a00/MiniCPM5-15B-A2.5B-RK3588-RKP4

結合 **Rockchip RK3588S（CPU + 3-Core NPU）異質邊緣運算** 與 **Android 原生車機（Kotlin + Jetpack Compose）**，實現「即時疲勞偵測 → 主動語音關懷 → 本地大模型對話 → 休息站畫面內導航」完整閉環，**100% 離線可獨立運行**。

---

## 實測效能與速度提升（RK3588S 16 GB LPDDR4X）

### 端到端智慧座艙優化對比

| 指標 | 優化前 | 優化後（現行架構） | 提升幅度 |
| :--- | :--- | :--- | :--- |
| **主模型首字延遲（TTFT）** | ~3–5 秒以上（純 CPU） | **`0.77 秒`**（MiniCPM5 CPU+NPU 預載常駐） | **縮短 4–6×** |
| **繁中完整回覆（25 字）** | ~5–10+ 秒（純 CPU） | **`2.36 秒`**（搭配分段 TTS 約 1.5s 開口） | **提速 3–4×** |
| **15B MoE 生成速度（Decode）** | `11.3–12.0 tok/s`（Baseline CPU+NPU） | **最高 `19.82 tok/s`**（`--dspark-tree` 推測解碼） | **最高再提速 `1.75×`** |
| **Prefill 吞吐量** | — | **`67.0 tok/s`**（最高 `73.7 tok/s`，3-Core NPU） | 15B 級模型即時處理 |
| **離線語音辨識（40 秒測試檔）** | `21.7 秒`（A55 小核 0–3） | **`7.3 秒`**（A76 大核 4–7 錯峰；一般語音 `0.4–0.9s`） | **提速 `3.0×`** |
| **意圖分類延遲** | ~11.9 秒／句（雲端 LLM） | **`0.025 秒／句`**（BGE-M3 + LR，準確率 `92.9%`） | **提速 >400×** |

> 完整 RK3588 逐題實測數據（60 題公開測試集 `pub60` 與 Baseline vs. DSpark-Tree 實測）、C++ 引擎與離線打包教學請見獨立部署倉庫 **[keys-lll/MiniCPM5-15B-RK3588-NPU](https://github.com/keys-lll/MiniCPM5-15B-RK3588-NPU)**，預打包權重見 **[Hugging Face](https://huggingface.co/Liao00a00/MiniCPM5-15B-A2.5B-RK3588-RKP4)**。

---

## 核心架構與模組

| 資料夾 | 模組職責 | 技術與模型 | 預設埠位 |
| :--- | :--- | :--- | :--- |
| `hmi/` | **Android 車機端（v1.0.14）**：前鏡頭取像、喚醒詞「小安」、串流文字與分段 TTS、OpenStreetMap 免金鑰內建導航 | Kotlin 2.2、Jetpack Compose、CameraX + UDP、`osmdroid` + OSRM | 連線 `:5001` / `:5002` |
| `brain1/` | **視覺疲勞偵測**：478 點人臉特徵、開機個人校正、Stats-LR 與非對稱 EMA 疲勞儀表 | Python、MediaPipe、OpenCV、Stats-LR | UDP/TCP `:5002` |
| `brain2/` | **判斷與對話中樞**：警示分級與冷卻控管、安全預規則、0.025s 本地意圖分類、休息站搜尋與語音直接導航 | Python、Flask、BGE-M3 + Logistic Regression、Overpass / Open-Meteo | HTTP `:5001` |
| `rk3588/` | **RK3588 異質邊緣推論引擎**：主模型、語音辨識、部署腳本與轉接層 | MiniCPM5-15B-A2.5B（CPU+NPU）、SenseVoiceSmall（A76 CPU）、BGE-M3 | `:8088` / `:8089` / `:11434` |
| `website/` | **專案展示網站**：互動模擬儀表、1080p 實機展示影片、RK3588S 實拍照與優化數據 | 靜態 HTML/CSS/JS + GitHub Pages 自動部署 | GitHub Pages |

---

## 系統資料流

```text
Android 車機前鏡頭 ──UDP 分塊 (8 FPS)──→ brain1 (:5002) ──POST /detect──→ brain2 (:5001)
Android 車機語音   ──POST /asr─────────→ SenseVoice ASR (:8089)            ↓
Android 車機對話   ──POST /respond/stream──────────────────────────→ MiniCPM5-15B (:8088)
Android 車機介面   ←──GET /status (400ms) + OSM 畫面內導航────────── brain2 (:5001)
```

---

## 部署與建置文件

- **RK3588 MiniCPM5-15B（CPU + 3-Core NPU）獨立部署倉庫**：https://github.com/keys-lll/MiniCPM5-15B-RK3588-NPU
- **RK3588 服務整合說明**：[rk3588/README.md](rk3588/README.md)
- **Android 前鏡頭串流說明**：[rk3588/ANDROID_CAMERA.md](rk3588/ANDROID_CAMERA.md)
- **Android APK 建置指南**：[rk3588/BUILD_ANDROID.md](rk3588/BUILD_ANDROID.md)

---

## 開源授權

本專案採用 **[Apache License 2.0](LICENSE)** 授權。  
上游語言模型 `openbmb/MiniCPM5-15B-A2.5B` 與 `MiniCPM5-15B-A2.5B-DSpark` 亦採用 Apache-2.0 授權；RK3588 預打包權重與推論部署方式請參閱獨立倉庫 [keys-lll/MiniCPM5-15B-RK3588-NPU](https://github.com/keys-lll/MiniCPM5-15B-RK3588-NPU)。
