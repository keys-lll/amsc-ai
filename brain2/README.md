# 判斷端（brain2）— Hybrid AI 中繼站

接收視覺端（brain1）傳來的駕駛疲勞偵測結果，判斷急迫程度，生成警示文字，提供 HMI App 查詢。

## 啟動服務

```bash
python -m brain2.app
```

預設監聽 `5001` 埠號。決賽現場請用**這台電腦在區域網路裡的實際 IP**（不是 `localhost`），並確認跟其他裝置在同一個 Wi-Fi 下：

```bash
python -m brain2.app   # 啟動後畫面會顯示 Running on http://<你的IP>:5001
```

## API 1：視覺隊友 → 送偵測資料

```
POST http://<AI Box IP>:5001/detect
Content-Type: application/json
```

**請求內容：**

```json
{
  "signal_type": "drowsiness",
  "detected": true,
  "duration_sec": 4
}
```

| 欄位 | 型別 | 說明 |
|---|---|---|
| `signal_type` | string | 只能是 `drowsiness`（閉眼）／`yawning`（打哈欠）／`inattention`（分心未看路）三選一 |
| `detected` | boolean | 是否偵測到該訊號 |
| `duration_sec` | number | 持續秒數 |
| `confidence` | number（選填） | 模型信心 0–1，不帶視為 0 |
| `fatigue_index` | integer（選填） | 疲勞指數 0–100，不帶視為 0 |

缺欄位會回傳 `400`，並附上缺了哪些欄位的說明。

> 產品行為（頻率規則）：60 秒內閉眼（drowsiness）事件累積 ≥20 次後，即使 `detected=false` 也判 `urgent`。**2026-10-03：頻率只算「新事件」**——同一次事件在持續期間的重送（例如閉眼每整數秒重送一次）只算一次；事件之間收到 `detected=false`、`duration_sec` 倒退、或超過 5 秒沒回報，才算新的一次。

## API 2：HMI App → 查詢最新狀態

```
GET http://<AI Box IP>:5001/status
```

**回應內容：**

```json
{
  "has_alert": true,
  "message": "⚠️ 偵測到駕駛疲勞閉眼，請立即注意行車安全",
  "priority": "urgent",
  "source": "local",
  "reference": "駕駛出現疲勞閉眼徵兆時，應立即尋找安全地點停靠休息，避免繼續行駛。",
  "enhancing": true,
  "weather": "多雲，氣溫約27度",
  "time_period": "afternoon",
  "episode_id": 3,
  "signal_type": "drowsiness",
  "confidence": 0.87,
  "fatigue_index": 72,
  "cloud_available": true,
  "local_llm_available": true,
  "brain1_last_seen_sec": 1.4,
  "last_cloud_check_at": "2026-10-02T09:30:15",
  "poi_fallback_active": false
}
```

| 欄位 | 型別 | 說明 |
|---|---|---|
| `has_alert` | boolean | 是否需要顯示警示 |
| `message` | string | 顯示給使用者看的警示文字。**乾淨文字，不含來源標記**（2026-10-03起不再帶 `(雲端語音)`／`(本地語音)`／`(系統提醒)`，TTS 會把它唸出來）；AI 生成的句子超過 35 字會改用範本（不裁切）。這句是哪一層生成的看 `source` 欄位；車機若想讓駕駛用耳朵分辨，由 HMI 依 `source`（`cloud`／`local`／`template`）自己加一個短提示音或短語 |
| `priority` | string | `urgent`／`normal`／`none` |
| `source` | string | 這句話的來源：`cloud`（雲端AI）／`local`（本地AI）／`template`（固定範本，AI都失敗或還沒生成完時的立即回應） |
| `reference` | string | 這次比對到的安全準則原文（展示用，`priority` 為 `none` 時為空字串） |
| `enhancing` | boolean | 背景還在跑AI潤飾中（`true`）代表現在看到的`message`可能只是先頂上去的範本，稍後輪詢會換成更完整的雲端/本地版本；`false`代表這次的文字已經是最終版本，不會再變了 |
| `weather` | string | 即時天氣描述，格式固定是 **`「天氣狀況，氣溫約N度」`**，例如 `"多雲，氣溫約27度"`、`"小雨，氣溫約22度"`。天氣狀況只會是這幾種之一：晴朗／晴時多雲／多雲／陰天／起霧／小雨／中雨／大雨／陣雨／強陣雨／雷雨／天氣狀況不明。**斷網或伺服器剛啟動、還沒查到資料時是空字串 `""`**，HMI要對空字串做防呆（例如不顯示天氣區塊），不能假設一定有值 |
| `time_period` | string | 固定只會是這三種字串之一：`"morning"`（6-12點）／`"afternoon"`（12-18點）／`"night"`（18點-隔天6點），純本地時間運算，不連網，理論上不會失敗。**只有伺服器剛啟動、還沒跑過一次背景工作時**會是空字串 `""` |
| `episode_id` | integer | 每開始一段新的警示 episode 就 +1。HMI 以「這個數字變了且 `priority` 為 `urgent`」作為唸警示、主動詢問的唯一觸發條件（只看 `priority` 會漏掉「等級沒變但訊號換了」）。HMI 只拿它來比較「有沒有變」並搭配 `priority == urgent`，數字可能一次跳 2（episode 結束，例如 urgent 維持期過後降級，也會 +1） |
| `signal_type` | string | 目前這段 episode 的訊號：`drowsiness`／`yawning`／`inattention`；沒有警示時為空字串 |
| `confidence` | number | 視覺端模型對目前判斷的信心（0–1）；舊版視覺端不帶時為 0 |
| `fatigue_index` | integer | 疲勞指數（0–100）；舊版視覺端不帶時為 0 |
| `cloud_available` | boolean | 雲端 AI 此刻連得到（由每 30 秒的連線探測、每 5 分鐘的情境更新與事件後加值結果決定） |
| `local_llm_available` | boolean | 本地 Ollama 此刻活著 |
| `brain1_last_seen_sec` | number 或 null | 視覺端最後一次回報距今秒數；從未回報為 null |
| `last_cloud_check_at` | string | 最近一次雲端探測的時間（ISO 8601），尚未探測為空字串 |
| `poi_fallback_active` | boolean | Overpass 現場查詢暫停中（斷路器開著）；詳見「POI 備援」一節，不代表每次都用到離線種子 |

尚未收到任何偵測資料時的預設回應：`has_alert: false`，其餘欄位為空/預設值（包含 `weather`、`time_period` 也都是空字串）。

## API 3：HMI App → 駕駛回話

```
POST http://<AI Box IP>:5001/respond
Content-Type: application/json
```

**請求：** `{"reply": "我清醒，沒問題", "lat": 24.148, "lon": 120.674}`
— `lat`、`lon` 選填；缺少時退回最後一次 `/location` 回報的位置，若從未回報則使用預設座標

**回應（每次都帶全部欄位）：**

```json
{
  "message": "好的，請小心駕駛。",
  "alert_sound": false,
  "conversation_over": true,
  "navigation": null,
  "intent": "acknowledge",
  "intent_confidence": 1.0,
  "intent_source": "ack_rule",
  "intent_normalized": null
}
```

| 欄位 | 型別 | 說明 |
|---|---|---|
| `message` | string | 要唸給駕駛聽的回覆 |
| `alert_sound` | boolean | 為 `true` 時 HMI 要播警示音 |
| `conversation_over` | boolean | 為 `false` 代表判斷端還要追問，HMI 應再聽一次並再送一次 |
| `intent` | string | `need_rest` / `fine` / `question` / `unclear`，這句話被判成什麼意圖；另有 `navigation`（導航規則處理，此時 `navigation` 欄位有值）、`acknowledge`（客套回應）、**`emergency`／`impaired`（2026-10-03 緊急／酒駕用藥預規則，見下）** |
| `navigation` | object／null | 導航動作，見下一節；沒有導航動作時為 `null` |
| `intent_confidence` | number | 0–1，本地分類器的把握；雲端判的為 1.0（unclear 為 0.0）；延伸模式沒分類，固定 0.0 |
| `intent_normalized` | string／null | 2026-10-02新增：語音辨識錯字糾正後的句子；沒有改動就是 null |
| `intent_source` | string | `local`（本地分類器）/ `safety`（2026-10-03：本地分類器與雲端都失敗，安全關鍵字覆蓋仍判出 `need_rest`）/ `nav_rule`（導航規則處理）/ `emergency_rule`（緊急／酒駕用藥預規則）/ `ack_rule`（客套回應規則處理）/ `local+safety`／`cloud+safety`（本地或雲端判 fine/unclear，但被安全關鍵字覆蓋成 need_rest）/ `cloud`（Gemini）/ `template`（兩層都失敗的保底）/ `extended`（延伸模式，沒分類） |

`reply` 為必填，缺少時回 `400`。延伸模式（本地分類器判出 `question` 即進入；回答者雲端可用為 Gemini、否則 Ollama）下 `conversation_over` 固定為 `false`，直到出現新的 urgent 事件才會重置。

`intent`／`intent_confidence`／`intent_source`／`intent_normalized` 四個欄位已上線，每次 `/respond` 都會回傳。

**緊急／酒駕用藥預規則（2026-10-03，最終體檢 M1）：** 在**所有**意圖邏輯之前、不管對話在哪個狀態（剛警示完、等導航確認、延伸模式）都先檢查。命中緊急詞（叫救護車、救命、119、撞車、車禍、胸口痛、喘不過氣、昏倒、快不行了、心臟…）→ `message`＝「請立即靠邊安全停車，必要時撥打 119。」、`intent=emergency`；命中第一人稱喝酒／用藥說法（喝了兩罐啤酒、我有喝一點點酒、吃了安眠藥…；單說「酒駕新聞」不算，感冒藥算疲勞）→「酒後或用藥請勿駕駛，請立即找安全地點停車休息。」、`intent=impaired`。兩者都是 `alert_sound=true`、`conversation_over=true`、`navigation=null`、`intent_source=emergency_rule`，並清掉導航／延伸模式狀態；不查地圖、不問任何 AI（零延遲）。有否定處理：「我沒有喝酒」「不是車禍」不會觸發。詞表在 `brain2/fatigue_words.py` 的 `EMERGENCY`／`IMPAIRED`。

**互動時間預算（2026-10-03，最終體檢 M2）：** `/respond` 單次等雲端／Ollama 最多 **2.5 秒**，整個請求「等 AI＋等地圖」的總預算約 **3.4 秒**（用完就走固定句），所以即使 AI 全部卡住也在約 4 秒內回話。語助詞（「嗯…」「好」、空字串）直接判 `unclear`、用固定追問句，不問雲端；離線或雲端逾時時追問一律用固定句「真的還好嗎？要不要考慮先靠邊找地方休息一下？」（不再叫 Ollama）；開放問答查不到時回固定句「我現在查不到，請用車上導航。」。

**決策 log（2026-10-03，最終體檢 M5）：** 每個 `/respond` 在 server 終端機印一行 `[respond] elapsed=… intent=…/來源 conf=… safety=… emergency=… nav=… poi=live|cache|fallback|none over=… sound=…`；開機印 `[config]`（鏡像順序、斷路器、金鑰「present／MISSING」——只報有沒有，不印值、Ollama 狀態）與 `[prewarm]`；Overpass 斷路器開／關各印一行 `[poi] …`。

**客套回應（2026-10-03）：** 本 episode 已經回過 `need_rest` 或 `fine`、現在沒有待答的問題（沒在等導航確認）時，駕駛單說「好／嗯好／知道了／OK／了解」，回「好的，請小心駕駛。」，`conversation_over=true`、不配警示音、不追問（`intent=acknowledge`、`intent_source=ack_rule`）。新的 urgent 事件會重置。

**地圖等待上限（2026-10-03）：** `/respond` 為了查最近的休息站／換類型而「等地圖」的總時間上限為 **3 秒**（Gemini 的逾時另計）。順序：先用統一快取（背景每 5 分鐘預抓的 rest_area／convenience／fuel／toilets，key＝類型＋四捨五入座標，字串版、結構化版、預抓三條路徑共用，所以「最近的超商」前後一定是同一家）→ 沒有才現場查（同一時間只打 1 個 Overpass 請求，鏡像站預設 overpass-api.de → maps.mail.ru → overpass.kumi.systems 輪替，每站 5 秒；空結果也快取 300 秒）。失敗或逾時會開 **斷路器**：120 秒內不再現場查，直接用快取；**3 秒逾時當下會立刻再試一次（斷路器已開，走快取／離線備援，毫秒級）**，鏡像站回 200 但不是 JSON（例如場地 Wi-Fi 登入頁）也視為鏡像站失敗；備援也沒有才退回「通用建議、一句話結束」。任何失敗都不會讓 `/respond` 卡在地圖上。

### POI 備援（2026-10-03新增）

Overpass 鏡像站從現場網路常不穩（實測 maps.mail.ru、overpass.kumi.systems 逾時；overpass-api.de 對沒帶標頭的請求回 406，帶 `User-Agent: amsc-cabin-ai/1.0 (hackathon; contact in README)` 與 `Accept: application/json` 後回 200，但仍偶發逾時）。因此：

- 每個 Overpass 請求都帶上述標頭；鏡像順序預設 overpass-api.de → maps.mail.ru → overpass.kumi.systems，可用環境變數 `OVERPASS_MIRRORS`（逗號分隔網址）覆寫；每站逾時 5 秒、斷路器 120 秒不變。
- 所有鏡像站失敗或斷路器開著時，改用離線種子 `brain2/data/poi_fallback.json`（key＝四捨五入 3 位的 `"lat,lon"`；涵蓋 23.697,120.522 與 24.148,120.674 周邊 3 公里的 rest_area／convenience／fuel／toilets；rest_area 在這兩處 3 公里內 OSM 本來就沒有資料，所以仍會退到超商）。回傳最近的一筆，結構化結果多一個 `"source": "fallback"`（真資料為 `"overpass"`）；口說句子與 `navigation.destination.poi_type` 與平常一致。駕駛位置離任何種子點超過 5 公里就不用備援（誠實失敗）。備援結果不進快取，網路恢復立刻用真資料。
- `/status` 多一個 `poi_fallback_active`：`true`＝**Overpass 現場查詢暫停中**（斷路器開著，120 秒內不現場查）。它只代表「現場查詢被擋」，不保證每次都真的用到種子：駕駛位置離種子點超過 5 公里時是誠實失敗；另外「別的請求正在查」而臨時用備援時，這個旗標仍是 `false`。要看每次實際用的來源，看 `/respond` 決策 log 的 `poi=live|cache|fallback`。
- 重新產生種子：`python -m brain2.tools.poi_probe --seed`（在網路好的地方跑；會自動過濾雜訊——取件櫃（蝦皮店到店）、LPG 站、被誤標成加油站的超商、沒名字的廁所改叫「附近公廁」）。沒網路時可用 `python -m brain2.tools.poi_probe --clean` 只清理現有檔案。

### 導航提議／換目的地（2026-10-02新增）

`/respond` 回應多一個 `navigation` 欄位（沒有導航動作時為 `null`）：

```json
{"action": "propose" | "start" | "cancel" | "ask_destination",
 "destination": {"name": "全家斗六店", "lat": 23.70, "lon": 120.52, "query": null,
                 "distance_m": 800, "poi_type": "convenience"}}
```

| `action` | 意義 | HMI 要做的事 |
|---|---|---|
| `propose` | 判斷端提議（或換點後重新提議），**等駕駛回答**，`conversation_over=false` | 唸 `message`、再聽一次、把回話送回 `/respond`（不要開導航） |
| `start` | 駕駛確認 | 開地圖：有 `lat`/`lon` 用 `google.navigation:q=lat,lon`；沒有座標（駕駛指定地名）用 `google.navigation:q=<query>`；畫面留「取消導航」按鈕 |
| `cancel` | 駕駛明確拒絕（唸「好的，請注意行車安全。」）；或規則聽不懂的（非疲勞）回話超過上限（唸保底安全訊息並 `alert_sound=true`） | 不導航，唸 `message`，`alert_sound` 為 `true` 時播警示音 |
| `ask_destination` | 駕駛只說「換個目的地」沒說去哪，`destination` 為 `null`，`conversation_over=false` | 唸「好的，要改去哪裡？」再聽一次，下一句會被解析成類型或地名 |

`destination` 欄位全部都會出現，沒有的值是 `null`。`start` 一定有 `name`，且有（`lat`＋`lon`）或 `query`。指定地名時 `lat`/`lon` 為 `null`、`query`＝地名（`name` 同值），由地圖 App 自己搜尋。`intent` 為 `navigation`、`intent_source` 為 `nav_rule` 代表這句由導航規則處理（不經意圖分類器，`intent_confidence` 固定 1.0）。

補充規則（2026-10-02 fix round 2）：
- **疲勞／不適的回話（累、睏、想睡、眼皮重、不舒服、頭暈、眼睛痠…）永遠不計入輪數上限，也不被導航規則吞掉**，一律交回意圖／安全流程（need_rest 會重提同一個目的地；重提議超過 2 次就收尾成保底安全訊息＋警示音，絕不唸「請注意行車安全」）。
- 拒絕必須是整句拒絕（「不用了」「算了」「先不要導航」）；「不用擔心我有點睏」「不要緊」「要不要」不算拒絕，走原本意圖／安全流程。
- 問過「要改去哪裡？」之後，含不適／疲勞字詞的回話（不舒服、頭暈、眼睛痠、撐不住…）絕不當地名，直接走意圖／安全流程；不像地名的回話回「抱歉，沒聽清楚地點，請再說一次」（`ask_destination`，計一輪）。
- 提議或追問超過 90 秒沒回應會被靜默放掉（之後說「好」不會啟動導航）。
- 結構化休息站查詢只在判出 `need_rest` 後才送，先用統一快取（有結果 5 分鐘、空結果 30 秒過期），沒有才現場查；整個 `/respond` 等地圖的總上限 3 秒，逾時或失敗就退回「通用建議、一句話結束」（休息站查不到時仍會試已快取的超商）。
- 等提議時，第一個小句就是確認詞的「同意＋說累」（「好，我好累」「好啊我想休息」）會立刻開始導航並配警示音（`alert_sound=true`，message 帶「請小心駕駛」）；重提議超過 2 次時也收尾成 `start`（帶駕駛去休息站＋警示音），不會 `cancel`。
- 安全覆蓋在延伸模式與 question 判決之前先看：延伸模式中說「我好睏」，或「好累，附近有廁所嗎」，都會判成 `need_rest`（`intent_source=safety`）、解除延伸模式並走休息站提議。

**狀態圖：**

```
 need_rest 且查到最近休息站（先查 rest_area，沒有再退超商；話術依實際類型）
        │  「建議您先找地方休息。最近的休息站是○○，距離約 △ 公里，要導航過去嗎？」
        ▼
 ┌─────────────── 等待導航確認（確認／拒絕／換點任何一輪都有效；聽不懂的回話最多 2 輪）───────────────┐
 │ 確認詞（好/可以/走/要/OK/導航/帶我去…） ──► start  ──► 結束            │
 │ 拒絕詞（不要/不用/算了/取消/先不要…）  ──► cancel ──► 結束            │
 │ 含類型關鍵字（加油站/超商/廁所…）       ──► 重查 ──► propose（再等）   │
 │ 去/到/改去/換到/導航到＋地名            ──► propose(query)（再等）     │
 │ 只說「換個目的地」沒說去哪              ──► ask_destination（再等；下一句 │
 │                                             當類型／地名解析，確認詞無效） │
 │ 疲勞／不適（又說「我很累」）            ──► 走意圖／安全流程，不計輪數 │
 │ 其他聽不懂的回話                        ──► 走原本意圖流程，輪數 +1    │
 │ 聽不懂（非疲勞）超過 2 輪               ──► cancel（保底安全訊息＋警示音）│
 │ 說累造成重提議超過 2 次                 ──► start（帶去休息站＋警示音）  │
 │ 第一小句是確認詞＋後面說累              ──► start（警示音）              │
 │ 單獨的「嗯／喔／是喔／欸」              ──► 再問一次（維持等待、不計輪數）│
 │ 「好，不用了…」等含拒絕詞的疲勞句       ──► 走意圖／安全流程            │
 └────────────────────────────────────────────────────────────────────┘
 不在等待狀態時，需（去／到／換／改／帶我去）＋（POI 關鍵字或地點字尾／導航／目的地／地方）
 且句中沒有疲勞／不適詞，才會觸發換點（含延伸模式），流程同上。查不到休息站時退回原本「通用建議、
 一句話結束」。新的 urgent 事件（/detect）會重置等待狀態。
```

### 意圖分類器（ML 元件二）

三種「智慧」各一句話：
- **本地分類器**：用 `brain2/ml/data/` 的語料訓練出來的小模型，離線、快，先判一次。
- **雲端 Gemini**：本地沒把握（判成 `unclear`）且雲端可用時才問它。
- **追問**：兩層都判不出來，就回一句追問請駕駛再說清楚。

順序是「本地先 → 不確定且雲端可用才問 Gemini → 都不行 → 追問」。判成 `question` 直接進延伸模式，不再走休息／沒事流程。極短句（去掉標點後 ≤1 字）或純語助詞（嗯、喔、啊…）直接視為 `unclear`，不經分類器。
延伸模式回答「附近有什麼」時會查 Overpass；廁所類（「廁所」「洗手間」「化妝室」「尿尿」「上個廁所」）已加入關鍵字，問「附近有廁所嗎」會真的去查附近廁所。

- 訓練：`.venv/bin/python -m brain2.ml.train_intent`
- 比較（本地模型 vs 其他方案）：`.venv/bin/python -m brain2.ml.compare_intent`
- 語料：`brain2/ml/data/intent_{need_rest,fine,question}.txt`，一行一句（`intent_unclear.txt` 預留給之後的第四類，目前訓練不載入）；另有 held-out 測試集 `intent_heldout.tsv`（每行「句子⇥標籤」）。
- 模型檔 `brain2/models/intent_clf.joblib` 已隨 repo 提供，不必重訓。

**標籤規則（2026-10-02，安全優先）**：漏判一個快睡著的駕駛的代價是車禍，多判一個沒事的人只是多問一句，所以偏向 `need_rest`。
1. 句子裡只要明確提到累／睏／想睡／撐不住／眼皮重／想停車休息，就算同時說「還好」「沒事」，一律標 `need_rest`（「我沒事，只是有點累」「本來還好，現在有點撐不住」）。
2. 純否定（「不累」「不用休息」「我很清醒」）標 `fine`；反問（「我哪有累」「累什麼」）標 `fine`。
3. 問句優先：只要是在問資訊（「附近有…嗎」「還要多久」，含「休息站」這種地名）標 `question`；但同句明講自己累，仍照規則 1。
4. 含糊但偏累（「嗯…有點恍神」）標 `need_rest`；沒事只是提到別的事（「剛剛只是在看導航」）標 `fine`。
規則寫成可執行的 `brain2/ml/dataset.py: label_hint()`（粗略關鍵字啟發式，給測試與語料稽核用，不是分類器）。語料每類檔尾「# 2026-10-02 由 Claude 補充（邊界句）」區塊是依此規則補的邊界句。

**語音辨識錯字測試（STT typo）**：駕駛的話經語音轉文字會有同音錯字（休息→修習、累→壘）。`brain2/ml/augment_stt.py` 以同音／近音替換表（80+ 組，固定 seed）把 held-out 每句換 1～2 個詞，產生 `intent_heldout_stt.tsv`；
`.venv/bin/python -m brain2.ml.train_intent --eval-stt` 同時報乾淨與錯字兩個準確率並試訓增強版；錯字版比乾淨版低 ≥3 分時加 `--augment-stt`（訓練集每句 50% 機率多一個錯字版，只加訓練、不碰測試）。目前已啟用增強，C 由訓練集 5 折交叉驗證選出（報告有 C 與 LinearSVC 對照表）。held-out 名單固定，不參與訓練。
**推論端兩道保險（2026-10-02，不重訓模型）**：
1. 糾錯字典 `brain2/stt_normalize.py`：`normalize_stt()` 在送 embedding 前把語音辨識常見錯字換回正字（步累→不累、修習→休息、很壘→很累…，約 80 組，最長匹配、後接字守衛避免改壞「不勇敢」「想誰會來」這類正常詞、確定性；雲端 fallback 也收糾錯後的句子）。
2. 安全關鍵字覆蓋 `brain2/intent_safety.py`：模型判 `fine`／`unclear`，但句子含強疲勞詞（想睡、好睏、撐不住、快睡著…）且詞前 2 字內沒有否定（不、沒、哪有），就改判 `need_rest`（信心至少 0.6）；`question` 不覆蓋；本地與雲端的最終判決都會過這道（雲端被覆蓋時 source 為 `cloud+safety`）。
評估：`.venv/bin/python -m brain2.ml.train_intent --eval-stt --with-normalize`（只重算推論、不重訓，結果寫進報告「推論端保險」一節）。
- 報告：`brain2/ml/reports/intent_train_report.md`（訓練結果）、`brain2/ml/reports/intent_comparison.md`（方案比較）。

## API 4：HMI App → 回報駕駛位置

```
POST http://<AI Box IP>:5001/location
Content-Type: application/json
```

**請求內容：** `{"lat": 24.148, "lon": 120.674}`（兩者皆為數字，缺少或非數字回 `400`）

**回應：** `{"ok": true}`

HMI 每 10 秒回報一次。判斷端用最後一筆位置查天氣、預抓附近休息站/超商/加油站；`/respond` 沒夾帶座標時也退回這個位置。從未回報時，所有查詢退回寫死的預設座標。

## Demo 當天檢查表

1. 跑 `python -m brain2.tools.poi_probe`：列出每個 Overpass 鏡像站的可達性與延遲（OK/FAIL、HTTP 狀態、秒數），以及預設座標的離線備援筆數（convenience／fuel／toilets 應大於 0）。
2. 若預設第一順位鏡像站 FAIL，用 `OVERPASS_MIRRORS="https://好的鏡像/api/interpreter,..." python -m brain2.app` 把可用的排前面。
3. 全部 FAIL 也沒關係：會自動用離線備援；`/status` 的 `poi_fallback_active` 會變 `true`。
4. 場地不在預設座標附近時，先在有網路處跑 `python -m brain2.tools.poi_probe --seed`，或改 `DEMO_LOCATIONS` 後重產。

## 環境需求

- Python 3 + `pip install -r requirements.txt`
- 本地推論：[Ollama](https://ollama.com/)，需先 `ollama pull gemma4:e2b` 與 `ollama pull bge-m3`
- 雲端加值（非必要）：`.env` 設定 `GEMINI_API_KEY`（複製 `.env.example`）

## 跑測試

```
.venv/bin/python -m pytest tests/ -q                      # 標準指令：預設跳過會連真實網路（Gemini）的測試
.venv/bin/python -m pytest tests/ -q -m network           # 只跑會連真實 Gemini 的測試（需要 GEMINI_API_KEY）
.venv/bin/python -m pytest tests/ -q -m "network or not network"   # 全部都跑
```

`tests/conftest.py` 會把 app 測試裡的雲端／Ollama 生成／天氣查詢換成「立刻失敗」的假函式，所以標準指令不依賴網路、不會因為雲端或 Ollama 變慢而卡住。
