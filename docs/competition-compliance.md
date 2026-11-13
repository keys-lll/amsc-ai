# 規章對照與命題定位

日期：2026-10-05。依分支 `plan1-brain2-foundation` 的實際程式碼與 `.superpowers/sdd/` 內的審查、實驗紀錄撰寫。文件骨架借自隊友版本（2026-10-03），內容已依本 repo 改寫。

正式依據：2026 AI 座艙感知與視覺化 Hackathon 競賽簡章 V10（`AI座艙感知與視覺化Hackathon_紀錄.md` 有摘要）。

## 命題定位

| 層次 | 定位 | 本作品對應內容 |
|---|---|---|
| 主命題 | AI Cabin Perception Visualization | DMS 感知（閉眼、哈欠、分心、視線）→ 疲勞儀表（0–100、三級）、警示分級、副駕紅屏、連線與來源面板 |
| 延伸方向 | Context-Aware Smart Cockpit UX | 依疲勞、天氣、位置、時段、連線狀態改變對話內容與休息提議；斷網自動切本地並在畫面提示 |
| 互動亮點 | Next Generation AI Agent Interface | 緊急時主動開口問「還好嗎」、聽懂口語回答、確認後直接開導航；每句回答標示來源（雲端／本地／範本） |
| AI 架構 | Offline-Ready、Cloud-Enhanced Hybrid AI | 離線核心全在本機；連網後雲端優先、本地熱備援同時起跑 |

目標使用者：長途與通勤駕駛。要解決的問題：疲勞徵兆自己察覺不到、行動網路不穩、AI 有沒有在工作看不出來。不是自動駕駛、醫療設備或車規安全系統。

## 規章逐條對照

| 規章 | 本專案現況 | 證據與尚待確認 |
|---|---|---|
| 三個命題 | 採上表定位；不宣稱 OMS、乘客身分、情緒、兒童遺留 | — |
| 多螢幕協作（建議） | 駕駛主畫面＋副駕紅屏在同一平板分區；未驗證實體多螢幕、HUD、CDC | — |
| Android 14+、Target SDK 34，可用 Emulator／Tablet | `hmi/app/build.gradle.kts`：**targetSdk 34**（2026-10-05 由 36 改回）、compileSdk 36.1、minSdk 26 | 模擬器 Pixel Tablet 實跑；真平板待驗 |
| 不依賴品牌專屬 SDK | 只用 AndroidX／Compose／Google Play Services Maps；沒有 Samsung／Xiaomi SDK | — |
| Hybrid：離線至少一項核心 AI、連網至少一項雲端增強，現場示範斷網與恢復 | 離線核心：MediaPipe 感知、規則分級、3 秒事件模型、PERCLOS 儀表、bge-m3＋LR 意圖分類、gemma4 本地回答、內建休息站清單。連網增強：Gemini 回答、Google Places 即時店家、Open-Meteo 天氣、Google 地圖導航。判斷端每 30 秒主動探測雲端（`brain2/app.py` probe_connectivity_once），車機介面自動顯示「離線模式／雲端已恢復」 | Gemini 與 Ollama 2026-10-05 均實際呼叫成功。**真的拔 WAN 再恢復的完整錄影尚未做**，排在交件後、決賽前（`.superpowers/sdd/2026-10-05-compare-classmate/debate-and-integration.md` 決賽前第 1 項） |
| 至少一項可操作端到端情境，影片不能完全替代 | 情境：真人閉眼 → 視覺端事件 → 判斷端 urgent → 平板變紅＋語音「還好嗎」→ 駕駛說「好累」→ 查最近超商 → 「要導航嗎」→ 說「好」→ Google 地圖開始導航 | 三端各自驗證過；三端接起來的真人測試在研究室進行中（Mac 跑視覺端＋判斷端，桌機跑車機介面） |
| 模型、工具、授權、API、資料與素材揭露（附件三） | 見 [third-party-disclosure.md](third-party-disclosure.md) | 隊長簽署前核對資料集條款 |
| Hybrid 技術加權 +30% | 只適用實作組「技術完成度」原始分數，不是總分加 30；由評審依現場 demo 認定 | 需現場斷網示範成功 |
| 繳交資料 | 20 頁簡報（含封面）、3 分鐘影片、報名表、附件三 PDF，10/7 12:00 | 製作中 |
| 保密、第三方權利、既有成果與新增內容 | 保留視覺端 MIT 著作權標示；資料集影像不進 repo、不公開；金鑰只在 `.env`／`local.properties`（gitignored，git 歷史查無金鑰） | — |

## 離線核心與連網增強（誰在哪裡做什麼）

| 功能 | 離線行為 | 連網後增加 | 證據狀態 |
|---|---|---|---|
| 感知 | 視覺端本機 MediaPipe；啟動 2 秒校正取個人 EAR／MAR 基準；規則：閉眼 0.72×基準 ≥0.5 秒、哈欠 MAR 2.5×基準 ≥1.2 秒、頭轉 20／30／20° ≥1 秒、看不到臉 ≥3 秒 | 不需要雲端 | 規則命中率與每小時誤報在 `brain1/ml/reports/threshold_rules_eval.md`；真相機 Mac 實跑 |
| 第二意見 | 3 秒事件模型（邏輯迴歸）給四類機率；哈欠可由規則或模型任一判定 | 不需要雲端 | FL3D 跨駕駛 holdout 數字在 `brain1/ml/reports/stats_lr_model.md` |
| 疲勞儀表 | 60 秒 PERCLOS 趨勢 ＋ 事件峰值（半衰期 20 秒）→ 0–100；開車前 60 秒顯示「計算中」，斷線顯示「未偵測」，不假裝清醒 | 不需要雲端 | UTA-RLDD KSS 區分力在 `brain1/ml/reports/fatigue_gauge_eval.md` |
| 警示分級 | 判斷端規則：閉眼超過 2 秒 urgent、15 秒緊急保持；先回範本句，不等 AI | Gemini 潤飾警示句（預熱快取） | 判斷端 946 個測試 |
| 聽懂駕駛 | 安全預規則（緊急／酒駕／微睡眠／否定）→ bge-m3 向量 → 邏輯迴歸意圖；0.025–0.05 秒 | 不需要雲端（Ollama 本機） | held-out 91.1% |
| 回答開放問題 | gemma4:e2b 本地（think=False，約 1.1 秒；開機暖機＋keep_alive 30 分鐘常駐） | Gemini 優先（0.8–2.3 秒），雲端與本地同時起跑，雲端先等 | `.superpowers/sdd/2026-10-05-answer-race/` |
| 找休息站 | 快取與內建清單（Google 預先產生） | Google Places 即時 → Overpass → 內建 | `brain2/nearby_stops_client.py` 三層；`/status` 顯示 poi_provider |
| 天氣 | 上一次結果 | Open-Meteo 以駕駛目前座標查詢 | — |
| 導航 | 說「好」或「規劃路線到○○」→ 中控畫面內導航（OSRM 路線＋Maps SDK，鏡頭跟車、轉彎提示、剩餘距離）；離線時取不到路線只標目的地 | 即時路線由 Google 地圖計算 | 模擬器實跑真地圖 |
| 語音 | 系統辨識 `EXTRA_PREFER_OFFLINE=true`；辨識失敗退回文字框 | — | **沒有離線語言包時會走雲端**，現場先裝離線中文包 |

離線核心的前提：視覺端、判斷端、車機介面在同一區網能互通、Ollama 已啟動且模型已安裝。Ollama 沒開時，感知、規則、儀表、意圖分類（不含向量）與範本句仍可用，但回答會標示 `template`。

## 資料邊界

| 路徑 | 會送出 | 不會送出 |
|---|---|---|
| 視覺端 → 判斷端 `/detect`（區網） | 事件種類、持續秒數、EAR／MAR、疲勞指數、gauge_ready | 影像、特徵點座標 |
| 車機介面 ↔ 判斷端 `/status` `/respond` `/location`（區網） | 狀態、駕駛說的話（文字）、GPS | 音訊 |
| Ollama（本機 localhost） | 提示詞、駕駛的話、知識庫句子 | 不出本機 |
| Gemini（連網） | 訊號名稱、等級、駕駛的話、天氣一句、最近店家名稱與距離、時段 | 影像、音訊、金鑰、完整對話歷史 |
| Google Places／Overpass／Open-Meteo | 座標（Overpass 四捨五入三位）、類別 | 駕駛的話、影像 |
| （Google 地圖 App 已不使用，導航在畫面內） | — | — |
| 系統語音辨識 | 音訊（可能經 Google 雲端） | — |

判斷端 `logs/brain2.log` 目前會記駕駛原話前 20 字，`logs/` 已 gitignored；決賽前改成只記長度與意圖（整合清單第 6 項）。

## 示意、真實與尚未完成

| 類別 | 可以怎麼說 | 不可以怎麼說 |
|---|---|---|
| 規則與模型數字 | 以受試者分組的交叉驗證與跨駕駛 holdout 為準，附信賴區間與每小時誤報 | 不引用上游 README 的 23.3 fps／88.8% 等無法重現的數字 |
| 雲端呼叫 | 2026-10-05 實際成功，回覆秒數有紀錄 | 不把預設模型名稱當成每次都成功 |
| 斷網示範 | 判斷端自動探測與切換已實作、單元測試通過 | **真的拔網路再恢復的錄影尚未完成**，不說已驗收 |
| 端到端 | 三端各自驗證，接起來的真人測試進行中 | 不說實車驗證 |
| 內建休息站 | Google 預先產生的斷網備援 | 不是完整即時搜尋 |
| 尚未做 | 實體多螢幕、AAOS／CDC、車輛 CAN 資料、噪音下語音驗收、頭轉誤報降低 | 不列為已完成 |

## 決賽 demo 流程（現場）

1. 起 Mac：`bash scripts/start_mac_demo.sh`（視覺端＋判斷端＋Ollama 暖機）；平板裝 APK（targetSdk 34），`BRAIN2_BASE_URL` 指到 Mac 區網 IP。
2. 連網：真人閉眼 → 平板變紅 → 「還好嗎」→ 「好累」→ 雲端回答（來源顯示雲端、poi_provider=google）→ 導航。
3. 拔 WAN、保留區網：30 秒內判斷端顯示離線、平板橫幅「離線模式」；再閉眼一次 → 本地 gemma4 回答（來源顯示本地）、內建休息站。
4. 恢復 WAN：探測到後橫幅「雲端已恢復」；再問一句 → 來源回到雲端。
5. 留存 `/status` 截圖與短錄影。
