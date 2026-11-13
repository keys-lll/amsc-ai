# 駕駛疲勞 HMI（Android 平板 App）

給駕駛看的人機介面（HMI, Human-Machine Interface）。它每秒向「判斷端」（Hybrid AI 中繼站，Flask）查詢狀態，自動唸出警示、主動詢問駕駛、聆聽回答，並把駕駛位置每 10 秒回報給判斷端。

> 比喻：視覺端 是眼睛（視覺偵測），判斷端 是判斷中樞，HMI 是儀表板加喇叭加耳朵。

## 快速開始（10 步）

> 每一步的細節、截圖位置、錯誤處理都在 [`docs/BUILD_CHECKLIST.md`](docs/BUILD_CHECKLIST.md)；這裡只列順序。**提前一天先確認桌機的 Android Studio 版本夠新（清單 0-1）**。**這份程式在寫的機器上沒有編譯過**，第一次 Sync／Run 若有紅字，請看清單第 9 節。

1. **複製**：把整個 `hmi/` 資料夾複製到桌機（路徑最好沒有中文／空格）。
2. **開專案**：Android Studio → File → Open → 選 `hmi` 資料夾。
3. **同步**：等 Gradle Sync 跑完（第一次要下載很多東西，需要網路），預期 BUILD SUCCESSFUL。
4. **填 `local.properties`**（Sync 後自動產生，保留 `sdk.dir` 那行，最後加兩行；等號兩邊不要空白、不要引號）：
   ```properties
   MAPS_API_KEY=你的金鑰
   BRAIN2_BASE_URL=http://10.0.2.2:5001/
   ```
   上面範例是「整套在桌機」時的模擬器值；預設（判斷端在 Mac）要填 `http://<Mac IP>:5001/`。改完要重新 Sync。
5. **啟動判斷端**（預設：判斷端留在 **Mac**，brain1／brain2／Ollama 都在那；桌機只帶 `hmi/`）：在 Mac 主專案根目錄 `python -m brain2.app`，看到 `Running on http://<IP>:5001`，記下 Mac 的區網 IP，**步驟 4 的 `BRAIN2_BASE_URL` 填 `http://<Mac IP>:5001/`**（模擬器也一樣，不能填 10.0.2.2）。替代方案：整個 repo 搬到桌機跑，模擬器才填 `10.0.2.2`。兩種拓樸的對照與學校 Wi-Fi 客戶端隔離的備案（手機熱點）見清單第 0 節。
6. **跑前置檢查**（在 `hmi/`）：`bash scripts/preflight.sh`（Windows：`powershell -ExecutionPolicy Bypass -File scripts\preflight.ps1`），預期 0 個錯誤。
7. **選裝置**：模擬器要選「有 Play Store」的平板映像，並登入 Google 帳號、開過一次 Google 地圖；真平板要 USB 偵錯＋與桌機同一個 Wi-Fi。
8. **Run**：按綠色 ▶；第一次跳出位置與麥克風權限，兩個都「允許」。
9. **看連線面板六燈**：判斷端／視覺偵測／雲端／本地 AI／GPS／網路；至少「判斷端」要綠。模擬器要先在 Extended controls → Location 設座標，GPS 才會亮。
10. **演練 demo**：照 [`docs/DEMO_SCRIPT.md`](docs/DEMO_SCRIPT.md) 走一遍三分鐘腳本（含斷網與導航段落）；觸發警示用 `scripts/demo_events.sh drowsy`（Windows：`scripts\demo_events.ps1`），不要手打 JSON。

單元測試（純邏輯，不需要裝置）：`./gradlew :app:testDebugUnitTest`（Windows 用 `gradlew.bat`）。

## 功能總覽

| 功能 | 說明 |
|---|---|
| 連線面板 | 頂端六顆燈：判斷端、視覺偵測、雲端、本地 AI、GPS、網路；雲端狀態切換時顯示一次性提示（離線模式／雲端已恢復） |
| 顏色對應 | 依 `priority` 決定：`urgent` 紅、`normal` 黃、其他綠；副駕屏只在 `urgent` 時紅屏 |
| 來源標籤 | 訊息旁顯示「雲端語音／本地語音／系統提醒」，放大上色 |
| 疲勞儀表 | 半圓弧 0–100：<40 綠、40–70 黃、>70 紅 |
| 自動詢問流程 | 新 urgent episode → 唸警示 → 「請問您還好嗎？」→ 聆聽 → 送判斷端 → 唸回覆；追問、重問（最多 5 次）、被新 episode 打斷 |
| 手動控制 | 🎤 單次手動聆聽、文字框送出、「結束」立即停止 |
| 位置回報 | 每 10 秒 `POST /location`；中控區顯示 Google 地圖與車輛圖釘（定位前顯示假地圖＋「定位中…」） |
| 離線降級 | 雲端斷線時改由本地 AI 回答，來源標籤為「本地語音」 |

## 主要檔案

位置：`app/src/main/java/com/example/driverhmi/`

| 檔案 | 做什麼 |
|---|---|
| `ContractDisplay.kt` | 契約值 → 顯示文字的純函式：`intentDisplayText`、`intentSourceDisplayText`（含 `safety`／`local+safety`／`cloud+safety`／`nav_rule`／`ack_rule`）、`buildIntentLine`、`sourceCuePrefix`（來源提示）、`parseBooleanFlag` |
| `NavigationHelper.kt` | 目的地 → `google.navigation:`／`geo:` 網址字串（純邏輯） |
| `ConnectionPanel.kt` | 六燈連線面板；`deriveConnectionState`（純函式，輸入狀態→輸出每顆燈顏色）、`priorityColor`（紅黃綠對應）、`sourceLabel`（來源標籤文字） |
| `FatigueGauge.kt` | 用 Canvas 畫的半圓疲勞儀表，數值平滑動畫，輸入先夾在 0–100 |
| `VoiceFlow.kt` | 語音流程的**純狀態機**（FSM）：輸入事件（`Status`、`SpeakDone`、`Heard`、`HeardNothing`、`Replied`、`SendFailed`、`ManualStart`、`ManualStop`、`ManualSend`）、輸出動作（`Speak`、`Listen`、`Send`、`PlayAlertSound`、`Stop`）。不碰 Android API，所以能做單元測試（`VoiceFlowTest`）。`Replied` 事件帶 `navigation`，另有 `StartNavigation` 動作 |

`MainActivity.kt` 負責「把事件餵給 VoiceFlow、把動作做出來」（TTS／STT／網路）；`ApiClient.kt` 放資料結構與 Retrofit 介面。

## 契約欄位對照表

權威定義在專案根目錄 `README.md`（判斷端 的 API 文件）。

### `GET /status` ↔ `StatusResponse`

| 欄位 | 型別 | 用途 |
|---|---|---|
| `has_alert` | Boolean | 是否有警示（不再用來決定顏色） |
| `message` | String | 顯示／唸出的文字。2026-10-03 起是**乾淨文字**，不再帶「(雲端語音)」等字尾；來源看 `source` |
| `priority` | String | `urgent`／`normal`／`none`；決定顏色與副駕紅屏 |
| `source` | String | `cloud`／`local`／`template`；對應畫面來源標籤，也可選擇在唸警示前加短提示（`SPEAK_SOURCE_CUE`，預設關） |
| `reference` | String | 安全準則原文 |
| `episode_id` | Int | 變了且 `priority == urgent` → 觸發唸警示與主動詢問 |
| `signal_type` | String | `drowsiness`／`yawning`／`inattention`／空字串 |
| `confidence` | Double | 視覺模型信心 0–1 |
| `fatigue_index` | Int | 疲勞指數 0–100，餵疲勞儀表 |
| `cloud_available` | Boolean | 雲端燈 |
| `local_llm_available` | Boolean | 本地 AI 燈 |
| `brain1_last_seen_sec` | Double? | 視覺偵測燈（null = 從未回報） |
| `last_cloud_check_at` | String | 最近一次雲端探測時間 |
| `poi_fallback_active` | Boolean | `true`＝判斷端用離線種子資料回答地點；連線面板顯示小字「地圖：備援資料」 |

（判斷端 另回 `enhancing`；`weather`、`time_period` 為空字串時 HMI 不顯示天氣區塊。）

### `POST /respond` ↔ `RespondResponse`

請求：`{"reply", "lat"?, "lon"?}`

| 欄位 | 型別 | 用途 |
|---|---|---|
| `message` | String | 要唸的回覆 |
| `alert_sound` | Boolean | `true` → 播警示音 |
| `conversation_over` | Boolean | `false` → 再聽一次再送一次 |
| `intent` | String | 駕駛意圖（如需要休息），顯示在「判定」行 |
| `intent_confidence` | Double | 意圖信心 |
| `intent_source` | String | 意圖判定來源：`local`／`cloud`／`safety`／`local+safety`／`cloud+safety`／`nav_rule`／`ack_rule`／`template`／`extended` |
| `intent_normalized` | String? | 語音辨識錯字糾正後的句子；沒改動為 `null`（顯示在判定行） |
| `navigation` | NavigationInfo? | 導航動作，見下方「導航功能」；沒有為 `null` |

> 注意：`intent`／`intent_confidence`／`intent_source` 由判斷端 的計畫 2 提供（2026-10-02 已完成並 commit 在 `plan1-brain2-foundation` 分支）；若接到舊版判斷端，欄位在 HMI 端有預設值，不會崩潰，只是「判定」行不會出現。

### `POST /location` ↔ `LocationRequest`／`OkResponse`

請求 `{"lat", "lon"}`，回 `{"ok": true}`；HMI 每 10 秒送一次。

## 位址設定

`ApiClient.BASE_URL`（2026-10-03 起）不再寫死在程式裡：預設 `http://10.0.2.2:5001/`（模擬器，來自 `local.defaults.properties` 的 `BRAIN2_BASE_URL`）。
真平板請在 gitignored 的 `hmi/local.properties` 加一行 `BRAIN2_BASE_URL=http://<桌機區網IP>:5001/` 後重新編譯，**不用改程式**；詳見 `docs/BUILD_CHECKLIST.md` 第 3、5 節。

判斷端是 http（不是 https），明文流量由 `app/src/main/res/xml/network_security_config.xml` 放行（Android 的這個設定**不支援** `192.168.0.0/16` 這類網段寫法，所以檔內是全部放行明文，說明見該檔註解）。

## 可調開關（`local.properties`，改完要重新 Sync＋Run）

| 鍵 | 預設 | 說明 |
|---|---|---|
| `MAPS_API_KEY` | `MISSING_KEY` | Google Maps 金鑰；沒填地圖灰屏但不崩 |
| `BRAIN2_BASE_URL` | `http://10.0.2.2:5001/` | 判斷端網址（結尾要 `/`，漏打 App 會自動補） |
| `SPEAK_SOURCE_CUE` | `false` | `true`＝唸警示前加「雲端，」「本地，」；`template` 不加 |

## 導航功能（2026-10-03）

`/respond` 回應多一個 `navigation`（可為 null）：`{"action": "propose"|"start"|"cancel"|"ask_destination", "destination": {...}}`，對應 `NavigationInfo`／`NavDestination`。

- `start`：`VoiceFlow` 在唸完回覆的動作後面發 `StartNavigation`，`MainActivity` 用 `google.navigation:q=<lat>,<lon>`（或編碼過的地名）開 Google 地圖；沒裝就退回 `geo:` 通用地圖，再不行 Toast「找不到地圖 App」。
- `cancel`：只唸話，**不改變導航狀態**（cancel 也代表「導航中拒絕換點提議」，此時 Google 地圖仍在導舊目的地）；導航狀態只由「取消導航」按鈕或新的 `start` 改變。
- `propose`／`ask_destination`：不開導航，**一律再聽駕駛回答**（即使後端誤給 `conversation_over=true` 也強制續聽）；等回答時沒聽到最多再聽 2 次。
- 導航中畫面頂部（連線面板下方）常駐紅色「取消導航」大按鈕；🎤 與文字框照常可用，可中途換點；但 Google 地圖在前景時本 App 在背景，Android 11+ 禁止背景 App 使用麥克風，所以駕駛要先切回本 App（或按取消導航按鈕）再按🎤。
- 網址組裝的純邏輯在 `NavigationHelper.kt`（`NavigationHelperTest` 測試）。

## 金鑰

Google Maps 金鑰放在 `hmi/local.properties` 的 `MAPS_API_KEY=...`（已被 git 忽略）。**不要把金鑰貼到聊天或提交到 git。**
