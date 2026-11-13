# 三分鐘 Demo 腳本（DEMO_SCRIPT）

> 前提：已照 [`BUILD_CHECKLIST.md`](BUILD_CHECKLIST.md) 做完，`scripts/preflight.sh`（或 `.ps1`）顯示 0 個錯誤，判斷端（`python -m brain2.app`）與 App 都在跑。
> 每一步格式：**操作 → 預期畫面／語音 → 若沒出現，看哪裡**。
> **幕後按鈕**：用 `scripts/demo_events.sh`（macOS/Linux）或 `scripts/demo_events.ps1`（Windows）送事件，**不要手打 JSON**。
> （Windows 的 PowerShell 會把 `curl.exe -d '{"a":1}'` 裡的雙引號吃掉，判斷端收到壞 JSON、回 400、畫面不會變紅。）
>
> | 動作 | macOS / Linux（在 `hmi/`） | Windows PowerShell（在 `hmi\`） |
> |---|---|---|
> | 嚴重疲勞（urgent） | `bash scripts/demo_events.sh drowsy` | `powershell -ExecutionPolicy Bypass -File scripts\demo_events.ps1 drowsy` |
> | 打哈欠（normal） | `... yawn` | `... yawn` |
> | 結束目前警示 | `... end` | `... end` |
> | 等 16 秒 | `... wait` | `... wait` |
> | 結束＋等 16 秒 | `... reset` | `... reset` |
> | 看 priority／episode_id | `... status` | `... status` |
>
> 網址預設讀 `local.properties` 的 `BRAIN2_BASE_URL`（`10.0.2.2` 會換成 `127.0.0.1`）；判斷端在別台機器（預設拓樸 B，見 `BUILD_CHECKLIST.md` 第 0 節）時，`BRAIN2_BASE_URL` 就是那台的區網 IP，腳本會直接用。想強制指定：`DEMO_URL=http://192.168.1.23:5001 bash scripts/demo_events.sh drowsy`（PowerShell：先 `$env:DEMO_URL='http://192.168.1.23:5001'`）。
>
> **為什麼一定要「結束＋等 16 秒」才能再送新事件**（已實測）：判斷端只有在「上一段警示（episode）結束」之後才會產生新的 `episode_id`。結束條件＝先收到一次 `detected:false` 的事件，**而且**超過 15 秒（`URGENT_HOLD_SECONDS`），`/status` 降級後才算。同一段 episode 內再送 drowsy／yawn 都**不會**觸發新的警示（畫面維持紅色、HMI 不會重新唸、也不會變黃）。單純「等一下」沒有用，一定要先送 `end`。
> 以下每個要「再送一次事件」的步驟前，都先做 `reset`（= `end` + 等 16 秒）。
>
> 沒有腳本時的手動版（`curl`，macOS/Linux）：`curl -X POST http://<判斷端IP>:5001/detect -H "Content-Type: application/json" -d '{"signal_type":"drowsiness","detected":false,"duration_sec":0}'`
> Windows 手動版（PowerShell）：`Invoke-RestMethod -Method Post -Uri http://<判斷端IP>:5001/detect -ContentType 'application/json' -Body '{"signal_type":"drowsiness","detected":false,"duration_sec":0}'`
> 比喻：這是一場「舞台劇」，腳本是幕後工作人員按的按鈕，駕駛（你）只管說話。

## 演前 5 分鐘

- [ ] 判斷端終端機沒有紅字；跑 `status`（腳本）或用瀏覽器開 `<判斷端網址>/status` 看得到 JSON。
- [ ] App 連線面板：「判斷端」綠、「雲端」綠（`cloud_available`）、「本地 AI」綠、GPS 綠（模擬器要先 Set location）。
- [ ] 關掉桌機上**不必要的分頁（尤其 YouTube）**：背景分頁吃 CPU 會讓雲端／本地 AI 同時變慢（曾經的真因）。
- [ ] **暖機**：先送一次 `drowsy`（步驟 2）讓 TTS 唸一遍、等它講完，再 `reset`。第一則警示偶爾無聲（TTS 剛啟動）。
- [ ] 音量調大；模擬器麥克風已開（Virtual microphone uses host audio input）。
- [ ] 暖機後要回到乾淨狀態：`reset`（結束警示並等 16 秒）。

---

## 第 0:00–0:30　正常狀態

1. **操作**：什麼都不做，讓畫面停 5 秒，講解六顆燈。
   - **預期**：頂端六燈：判斷端 綠、視覺偵測（沒開視覺端＝灰「未連線」；有開＝綠「視覺偵測 N 秒前」）、雲端綠「☁ 雲端連線中」、本地 AI 綠、GPS 綠「已定位」、網路綠；主畫面綠色「正常」；中控區地圖＋車輛圖釘。
   - **若沒出現**：
     - 判斷端 紅 → 判斷端沒開／網址錯 → `BUILD_CHECKLIST.md` 第 9 節。
     - 雲端黃 → `.env` 沒設 `GEMINI_API_KEY` 或沒網；`status` 腳本或瀏覽器開 `<判斷端網址>/status` 看 `cloud_available`、`last_cloud_check_at`（探測每 30 秒一次，剛啟動要等一下）。
     - 本地 AI 紅 → Ollama 沒開。GPS 黃／紅 → 位置權限或模擬器沒設座標。地圖灰 → 沒 `MAPS_API_KEY`。

---

## 第 0:30–1:15　疲勞警示＋主動詢問

2. **操作**：送一個嚴重疲勞事件：`drowsy`。
   （等同 `curl -X POST <判斷端>/detect -H "Content-Type: application/json" -d '{"signal_type":"drowsiness","detected":true,"duration_sec":4,"fatigue_index":80,"confidence":0.9}'`；
   PowerShell：`Invoke-RestMethod -Method Post -Uri http://<判斷端IP>:5001/detect -ContentType 'application/json' -Body '{"signal_type":"drowsiness","detected":true,"duration_sec":4,"fatigue_index":80,"confidence":0.9}'`）

   - **預期（約 1 秒內）**：主畫面變**紅**「請立即注意」、副駕屏紅屏、疲勞儀表指到 80 且紅；來源標籤顯示「雲端語音」（藍）或「本地語音」（橘）或「系統提醒」（灰）。
     隨後**自動唸**警示 →「請問您還好嗎？」→ 開始聆聽（不必按任何鍵）。
     若開了 `SPEAK_SOURCE_CUE=true`：警示前會多唸「雲端，」或「本地，」。
   - **若沒出現**：
     - 畫面沒變紅 → 腳本有沒有印錯誤（400＝JSON 壞掉，Windows 請用 `.ps1`）；`status` 看 `priority` 是否 `urgent`；`episode_id` 沒變＝上一段警示還沒結束，先 `reset`。
     - 變紅但**沒聲音** → TTS 沒中文語音包／第一則無聲（先 `reset` 再 `drowsy`，`episode_id` 變了才會再觸發）；畫面提示「語音播放尚未就緒」→ `BUILD_CHECKLIST.md` 7-2。
     - 唸完不聆聽 → 麥克風權限（7-1）；提示「此裝置沒有可用的語音辨識服務」→ 7-3。

3. **操作（對麥克風說）**：「我好累，想休息」。
   - **預期**：判定行出現「判定：需要休息 ‧ 信心 N% ‧ 本地分類器／雲端…」；AI 唸出休息建議並**提議最近的地點**，唸完**自動再聽**一次；畫面**沒有**開地圖。
     實際用語（brain2 實測）：「建議您先找地方休息。最近的**超商**是7-Eleven（○○門市），距離約 0.5 公里，要導航過去嗎？」——預設座標 3 公里內沒有休息站（rest_area），所以**退到超商是正常的**；有休息站時才會說「最近的休息站是…」。
   - **若沒出現**：
     - 判定行沒出現 → 判斷端版本舊（沒有 `intent` 欄位），或 `/respond` 失敗（畫面寫「目前無法連線到 AI 對話服務」→ 判斷端沒活著）。
     - 只有「通用建議、一句話結束」沒有提議 → 地圖查詢逾時（上限 3 秒）且沒有任何快取，屬備援行為。Overpass 失敗時判斷端會先改用**離線種子資料**，仍會提議超商，這時連線面板出現小字「**地圖：備援資料**」（`/status.poi_fallback_active=true`）；駕駛位置離種子點超過 5 公里才會真的沒有提議。
     - 說了沒反應 → STT 沒聽到：畫面會寫「沒有辨識到語音」；最多重問 5 次。

---

## 第 1:15–2:00　導航段落

4. **操作（回答提議）**：說「好」。
   - **預期**：AI 唸「好的，開始導航…」類確認話 → **Google 地圖 App 開啟並進入導航**；回到本 App 時頂部有紅色大按鈕「**取消導航（前往：○○）**」。
   - **若沒出現**：
     - Toast「找不到地圖 App」→ 映像沒 Google 地圖或沒登入（`BUILD_CHECKLIST.md` 3A-2～3A-4）。
     - 地圖開了但停在歡迎畫面 → 要先手動開過 Google 地圖並同意條款。
     - 沒開地圖、AI 又問一次 → 你的回答沒被判成確認詞；清楚說「好」「可以」「導航」。

5. **操作（中途換目的地）**：先**切回本 App**（點返回或最近使用，或直接按紅色按鈕），按 🎤 說「換個加油站」。
   - **預期**：AI 提議新目的地（`propose`），再聽；回答「好」→ 導航切到新地點。
   - **注意**：Google 地圖在前景時，本 App 在背景，Android 11+ **不允許背景 App 用麥克風**，所以一定要先切回本 App 再按 🎤。
   - **若沒出現**：按 🎤 沒反應 → 還在 Google 地圖畫面（沒切回）。
   - 想試「只說換、沒說去哪」：說「換個目的地」→ AI 唸「好的，要改去哪裡？」→ 自動再聽 → 說「台中車站」→ 提議 → 「好」→ 以地名搜尋導航（`ask_destination`）。

6. **操作**：按紅色「取消導航」按鈕。
   - **預期**：按鈕消失，回到本 App（Google 地圖不會被關掉，這是預期行為）。
   - 備援展示（選）：提議時說「不用了」→ AI 唸「好的，請注意行車安全。」不開地圖（`cancel`）。

7. **操作（導航中被新警示打斷）**：這一步要**新的 episode**：先 `reset`（= `end` + 等 16 秒；若剛好在導航中，等待期間不用動 App），再 `drowsy`。
   - **預期**：舊的對話立刻中斷，重新「警示 → 請問您還好嗎 → 聆聽」；舊回覆不會被唸。
   - **若沒出現**：用 `status` 看 `episode_id` 有沒有變。沒變＝上一段警示沒結束：先 `end`、等 16 秒（不是只等，一定要先 `end`）再 `drowsy`；還不行才重啟判斷端。

---

## 第 2:00–2:45　斷網段落（雲端 → 本地備援）

> 要講清楚：視覺端→判斷端、HMI→判斷端（模擬器 `10.0.2.2` 其實是桌機本機）、Ollama 都在本機，**不受斷網影響**；只有雲端 AI（Gemini）、天氣、休息站查詢（Overpass）會斷——這正是要展示的「降級仍可用」。
> 真平板 demo：平板與桌機要在同一個「無對外網際網路」的路由器，或改用模擬器展示斷網。

8. **操作**：關閉桌機 Wi-Fi（或拔網路線）。
   - **預期**：「雲端」燈變**黃**，標籤「⚡ 離線模式（本地 AI）」，頂端出現 3 秒提示「已切換至離線模式，核心功能持續運作」。
   - **若沒出現**：雲端狀態由判斷端定期探測（每 30 秒一次；情境更新每 5 分鐘），**最多等約 30～60 秒**，不要急著重啟。
   - 「網路」燈：真平板會變紅「無網路」；模擬器的虛擬網路常不會變，**屬預期**。

9. **操作**：先 `reset`（結束上一段警示、等 16 秒），再 `drowsy`。
   - **預期**：**仍然自動警示、詢問、聽回答**；來源標籤顯示「**本地語音**」（橘）。說「我好累」→ 本地分類器判定，回覆正常。休息站提議可能退回「通用建議、一句話結束」（沒網查不到），**這是備援行為**。
   - **若沒出現**：本地 AI 燈紅 → Ollama 沒開（這段完全靠它）；還是「雲端語音」→ 雲端燈尚未翻黃，再等。

10. **操作**：重新連上 Wi-Fi。
    - **預期**：一般約 30 秒內、最壞約 150 秒（30 秒探測＋120 秒冷卻）雲端燈回**綠**，提示「雲端連線已恢復」。**demo 只需要點出「會自動恢復」，不必真的等。**

---

## 第 2:45–3:00　收尾

11. **操作**：先 `reset`（若上一段還是 urgent，yawn 會被併進同一段、畫面不會變黃），再 `yawn`，展示優先度顏色。

    - **預期**：主畫面**黃**「需要注意」，副駕屏**不**紅（副駕只在 urgent 才紅）。
    - **若沒出現**：沒變黃 → 多半是上一段 urgent 還沒結束（沒做 `reset`）；用 `status` 看 `priority`／`episode_id`。
    - 顏色對照：`urgent` 紅、`normal` 黃、`none` 綠。

12. **收尾話術**：「感測在本地、判斷分兩層（雲端＋本地），斷網也能降級；導航、休息建議全程語音，不需要動手。」

---

## 備援提示（現場出狀況）

| 狀況 | 馬上做 |
|---|---|
| 語音辨識（STT）不靈 | 改用 App 的**文字框**輸入「我好累」→ 送出，走同一條流程，回覆一樣會被唸出來 |
| 整個流程卡住 | 按「**結束**」（對話中 🎤 會變成「結束」）立即停止，回到待機，再按 🎤 |
| Google 地圖開不起來 | 說明「備援：退回通用地圖／Toast 提示」；展示紅色按鈕以外的功能，不要硬撐 |
| 雲端、本地同時失敗 | **先別改程式**：看桌機 CPU／load（背景分頁如 YouTube 常是真因），關掉再試 |
| Windows 上畫面不變紅、腳本回 400 | 別用 `curl.exe -d '{...}'`（引號被吃掉），改用 `demo_events.ps1` 或 `Invoke-RestMethod` |
| 判斷端掛了 | App 顯示「AI 連線異常」、燈紅；重啟 `python -m brain2.app` 後約 1 秒內自動恢復，不用重開 App |
| 想重來一遍 | `reset`（結束警示＋等 16 秒），再 `drowsy` |
