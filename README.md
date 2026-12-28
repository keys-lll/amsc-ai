# AMSC AI｜智慧座艙疲勞偵測系統

🌐 **公開專案展示網站（含實機展示影片）**：https://keys-lll.github.io/amsc-ai/  
📦 **Android 車機 APK 下載**：https://github.com/keys-lll/amsc-ai/releases  
📘 **RK3588 MiniCPM5-15B 邊緣部署教學**：[rk3588/minicpm5_deploy/README.md](rk3588/minicpm5_deploy/README.md)

結合 **Rockchip RK3588S（CPU + 3-Core NPU）異質邊緣運算** 與 **Android 原生車機（Kotlin + Jetpack Compose）**，實現「即時疲勞偵測 → 主動語音關懷 → 本地大模型對話 → 休息站畫面內導航」完整閉環，**100% 離線可獨立運行**。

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

- **RK3588 MiniCPM5-15B-A2.5B（CPU + 3-Core NPU）完整部署教學**：[rk3588/minicpm5_deploy/README.md](rk3588/minicpm5_deploy/README.md)
- **RK3588 服務總覽**：[rk3588/README.md](rk3588/README.md)
- **Android 前鏡頭串流說明**：[rk3588/ANDROID_CAMERA.md](rk3588/ANDROID_CAMERA.md)
- **Android APK 建置指南**：[rk3588/BUILD_ANDROID.md](rk3588/BUILD_ANDROID.md)

---

## 開源授權

本專案採用 **[Apache License 2.0](LICENSE)** 授權。  
上游語言模型 `openbmb/MiniCPM5-15B-A2.5B` 與 `MiniCPM5-15B-A2.5B-DSpark` 亦採用 Apache-2.0 授權；模型權重檔案因體積龐大（~8.6 GB）未納入 Git 儲存庫，請參閱 [rk3588/minicpm5_deploy/README.md](rk3588/minicpm5_deploy/README.md) 取得與打包。
