# AMSC AI 座艙疲勞偵測系統

目前版本使用 RK3588 Qwen3-8B GGUF＋第三方 rk-llama.cpp 本地 AI；雲端 AI 已移除。Android 負責語音與前鏡頭取像。
一般問答採較完整的繁體中文回覆，警示維持簡短。部署見 `rk3588/README.md`、`rk3588/ANDROID_CAMERA.md`，APK 建置見 `rk3588/BUILD_ANDROID.md`。


攝影機發現駕駛累了，系統不只響警報，還會開口問、聽懂回答、帶駕駛去休息；斷網也能用。

## 三個部分

| 資料夾 | 負責 | 技術 | 怎麼啟動 |
|---|---|---|---|
| `brain1/` | **視覺端**：攝影機看臉，判斷閉眼、哈欠、分心，算疲勞儀表 | Python、MediaPipe、numpy | `cd brain1 && .venv/bin/python main.py` |
| `brain2/` | **判斷端**：警示分級、聽懂駕駛、雲端／本地 AI、找休息站 | Python、Flask、Gemini、Ollama | `.venv/bin/python -m brain2.app`（5001 埠） |
| `hmi/` | **車機介面**：平板畫面、唸警示、聽回答、畫面內導航、喚醒詞「小安」 | Kotlin、Jetpack Compose | 用 Android Studio 開啟 `hmi/`，見 `hmi/docs/BUILD_CHECKLIST.md` |

一鍵啟動 Mac 上的視覺端＋判斷端：`bash scripts/start_mac_demo.sh`（現場步驟在 `scripts/MAC_DEMO.md`）。

## 資料流

```
攝影機 → 視覺端 ──POST /detect──→ 判斷端 ←──GET /status（每秒）── 車機介面
                                   ↑ POST /respond（駕駛說的話）
                                   ↑ POST /location（每 10 秒 GPS）
```

## 金鑰（不進 git）

- 判斷端：根目錄 `.env`，放 `GEMINI_API_KEY`、`GOOGLE_PLACES_API_KEY`
- 車機介面：`hmi/local.properties`，放 `MAPS_API_KEY`、`BRAIN2_BASE_URL`

## 文件

- `docs/`：講義與設計規格；交件文件 `docs/third-party-disclosure.md`（附件三 AI 元件揭露稿）、`docs/competition-compliance.md`（規章對照）
- `.superpowers/sdd/`：每次修改的審查報告、實驗紀錄、兩輪五人批判
- `brain1/ml/reports/`：模型與規則的評估報告（所有數字附考法）
- 測試：`pytest`（判斷端）、`cd brain1 && .venv/bin/python -m pytest tests`（視覺端）、`cd hmi && ./gradlew :app:testDebugUnitTest`（車機介面）

## 分支

主要開發在 `plan1-brain2-foundation`。視覺端與車機介面以 git subtree 併入，各自的完整歷史都保留在這個分支裡。