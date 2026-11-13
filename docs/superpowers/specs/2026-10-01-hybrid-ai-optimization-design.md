# Hybrid AI 全面優化設計文件

- 日期：2026-10-01
- 狀態：設計已與負責人逐節確認，待最終過目後進入實作規劃
- 負責人：大腦①、大腦②、HMI 現在全部由同一人負責（原隊友的程式碼已取回本機）
- 時程：優化目標兩天內完成；決賽 2026-10-20；報名交付物（簡報/報名表/揭露表/影片）**不在本次範圍**
- 程式碼位置：
  - 大腦②：`brain2/`（主 repo）
  - 大腦①：`brain1/`（獨立 git repo，遠端 `Yu3632/driver-monitoring-system`；本機有未 commit 的 Tasks API 相容修正，**本次不合併遠端 0924 版**）
  - HMI：`hmi/`（獨立 git repo，遠端 `Annie-57/android`，分支 `feature/weather-voice-chat`）

---

## 0. 目標

1. 回應指導教授兩點意見：「一開始偵測要有機器學習」、「本地/雲端要分清楚、送雲端太慢」。
2. 把企劃書已承諾、但 HMI 尚未實作的「主動關懷對話」真正做出來。
3. 讓決賽的「斷網 ↔ 恢復連網」展示（Hybrid AI 加權 30% 的硬性要求）清楚可見。
4. 修掉讀程式碼時確認的整合 bug（門檻耦合、顏色、urgent 不過期、天氣查錯地方）。

---

## 1. 整體藍圖：本地即時層 ＋ 雲端後台支援層

控制系統的比喻：本地＝內迴路（高頻、永遠在跑、毫秒級）；雲端＝外迴路（慢、監督性質、持續餵更好的修正值，內迴路**從不等它**）。現有的 fast-path / background 架構已是這個結構；本次升級＝內迴路改用 ML、外迴路改成主動。

### 1.1 本地即時層（全部離線、全部毫秒級）

| 環節 | 現在 | 改成 |
|---|---|---|
| 駕駛狀態 | 幾何門檻＋計時 → 是/否 | 大腦①時序模型 → 四類＋信心分數（連續疲勞指數），每 0.25 秒更新 |
| 急迫程度 | if-else ＋ 問 Ollama 要不要升級（慢） | 規則直接用；**不再問 LLM** |
| 駕駛那句話的意圖 | Gemini → 失敗才 Ollama（20 秒） | 自訓練分類器（bge-m3 向量＋小分類器），實測 0.02 秒 |
| 要說什麼 | 範本秒回 | 範本秒回，或直接用雲端**預先生成**的快取 |

### 1.2 雲端後台支援層（一直在跑，本地永遠不等它；四件事都做）

1. **開機預熱**：啟動時用 Gemini 把所有可能的警示/問候句（2 等級 × 3 訊號 ＋ 4 種環境句 ≈ 10 句）生成好塞進現有 `_message_cache` / `_environmental_message_cache`。背景執行緒，不擋伺服器啟動。
2. **週期性情境更新**：每 5 分鐘一次，用 HMI 回報的真實位置更新天氣、預抓沿路 POI（休息站/超商/加油站各最近一筆）存快取；**成功/失敗同時當作雲端連線探測**（→ `cloud_available`）。
3. **事件後加值**（現有）：事件發生後背景換上更貼心的句子。
4. **自由問答**（現有延伸模式，進入條件改變，見 §3.4）。

額度預算：預熱 ≈10 次/啟動、週期更新 ≈12 次/小時、事件加值依事件數；一天遠低於免費額度 500 次。**禁止**每秒輪詢雲端。

### 1.3 Ollama 的角色

只保留「**斷網時生成文字**」的保底（警示句潤飾、追問句、自由問答），排在預熱快取之後。**不再負責任何判斷**（狀態、意圖、升級）。`ollama ps` 已確認模型跑在 100% GPU（Metal），之前的慢來自逐字生成與機器資源被搶，不是沒用 GPU。

---

## 2. A 偵測 → 警示

### 2.1 ML 元件一：大腦① 駕駛狀態時序分類器（方案 (b)）

**輸入**：每幀由現有偵測器算好的數字，不新增影像處理：
`left_ear, right_ear, mar, pitch, yaw, roll`（校正後相對角度）＋ `eye_available, mouth_available, pose_available` 三個旗標（手遮臉/極端角度時模型要知道該值不可信）。

**正規化**：沿用現有開機校正——EAR 除以該駕駛的睜眼 EAR、MAR 除以閉嘴 MAR。校正機制變成模型的前處理，不被取代。

**視窗**：30 fps（`config/settings.py` 已確認），取最近 3 秒 = 90 幀，每 0.25 秒重算一次（stride 約 8 幀）。張量形狀 `90 × 9`。

**模型**：小型 1D-CNN（兩層卷積＋全域池化＋全連接，參數量級數萬），GRU 當變體比較。PyTorch，CPU 訓練即可（M2 幾分鐘）。

**輸出**：四類機率 `normal / drowsiness / yawning / inattention`；`confidence = max(prob)`；`fatigue_index = round(100 × (1 − P(normal)))`（權重之後可調，先做做看）。

**訓練資料**：
1. **自己錄（主力）**：在真正的 demo 攝影機與光線下，每人每種狀態各錄數分鐘；**一段影片只演一種狀態，整段一個標籤**，不逐幀標。1 分鐘影片 ≈ 240 個重疊視窗。
2. **UTA-RLDD 子集（公開、免申請）**：Kaggle 可直接下載（folds 1–4 ＋ 另一份 fold 5），60 位受試者，三級疲勞標籤；取一小部分跑過大腦①的 pipeline 抽特徵，證明不只用自己的資料。
3. ~~**NTHU-DDD**：需與清大 CV Lab 簽署同意書，流程以天/週計~~ **2026-10-01 負責人決定不申請**（等回覆太慢）。改以 UTA-RLDD（Kaggle 直接下載、60 人、三級清醒度）＋ 自錄影片為全部訓練資料；NTHU-DDD 只在簡報/文獻列為「業界常用基準」。

**切分規則（教授必查）**：訓練/驗證/測試**照人或錄影段切**，絕不照視窗隨機切（重疊視窗高度相關，隨機切會洩漏）。

**評估**：同一批測試視窗上，現有「門檻＋計時」當 baseline，比較各類 precision / recall / F1 與混淆矩陣。此表為對教授的主要成果。

**整合**：
- 新增 `brain1/src/detectors/fatigue_classifier.py`：載入模型檔（`brain1/models/fatigue_cnn.pt`）、維護滑動視窗、每 stride 輸出類別＋機率。
- `driver_monitor.py`：每幀把特徵餵進去；用分類器輸出組 `/detect` payload（`signal_type` 取最高機率的非 normal 類別，`detected = (類別 != normal)`）。
- **安全網**：模型檔讀不到、推論例外、或輸出 NaN 時，退回現有門檻路徑；日誌標明目前走哪條。
- 訓練腳本放 `brain1/ml/train_fatigue.py`，資料整理腳本 `brain1/ml/extract_features.py`（影片 → 每幀特徵 CSV）。

### 2.2 `/detect` 契約變更

新增欄位：`confidence: float (0–1)`、`fatigue_index: int (0–100)`。大腦②原樣存進 `latest_result` 並透過 `/status` 轉給 HMI。缺欄位時視為 0（向後相容）。

### 2.3 底層整理（必修；A-1、A-2 的具體機制於實作規劃時確認）

| 編號 | 問題（已從程式碼確認） | 處理方向 |
|---|---|---|
| A-1 | 大腦① `ai_agent_client._payload_signature` 寫死 `> 3.0` 秒才重送；大腦② `judge()` 是 2 秒升 urgent → 晚 1 秒 | 大腦①不得內含大腦②的門檻。建議：`duration_sec` 每跨一個整數秒重報一次（替代：改成 2.0）。實作時定案 |
| A-2 | 警示文字沒有人唸：大腦① pygame 嗶、HMI 只顯示 | HMI 成為車內唯一聲音來源；大腦①嗶聲預設關（`--no-audio`）。唸的時機（新 episode 立刻唸範本 / 等 AI 版）實作時定案 |
| A-3 | `/status` 無 `signal_type`、無 episode 編號，HMI 無法可靠判斷新事件 | `/status` 新增 `episode_id`（＝現有 `_alert_episode_version`）與 `signal_type` |
| A-4 | HMI 顏色判斷用 `high/critical/medium`，實際值是 `urgent/normal/none` → 永不變紅 | 改成 `urgent`→紅、`normal`→黃、`none`→綠 |
| A-5 | **實測確認**：送 urgent → 送恢復 → 等 17 秒只 GET `/status` → 仍 `urgent`。維持期過期只在 `/detect` 內檢查 | `/status` 自己檢查 `_urgent_hold_until`，不依賴大腦①再送 |
| A-6 | 哈欠重複邏輯兩套（大腦① FatigueFusion 90 秒 2 次只管本機嗶；大腦② 15 分鐘 3 次） | 不動大腦①；升級政策單一來源＝大腦② |
| A-7 | 敘事 | 對教授講法：「已有開機個人化門檻校正；缺的是學時序模式」 |
| A-8 | `local_agent.decide_escalation` 以提示詞問 Ollama「要不要升級」，慢且不穩 | 依藍圖 §1.1：急迫程度完全由 `judge()` 規則決定，**移除此 LLM 第二意見呼叫**；`confidence` 可作為規則的額外輸入（實作時定案） |

---

## 3. B 主動詢問 ＋ 意圖判定

### 3.1 主控權

**大腦②是對話腦，HMI 只負責唸和聽。** 輪數、追問、延伸模式、結束與否全由大腦② `/respond` 回傳的 `conversation_over` / `alert_sound` 決定；HMI **不自行管理對話狀態**（現有 `isVoiceConversationActive` 自動續聽邏輯改為服從後端）。

### 3.2 HMI 自動流程（搬自已驗證的瀏覽器測試頁）

```
/status 的 episode_id 變了 且 priority == urgent
  → TTS 唸 message
  → TTS 問「請問您還好嗎？」
  → STT 聽一次
  → POST /respond {reply, lat, lon}
  → TTS 唸回覆
  → conversation_over == true → 停；false → 再聽一次 → 再 POST
  → alert_sound == true → 播警示音效
```
聽不到聲音時的規則（分兩段，避免無限重試）：
- **第一次「還好嗎」**：安全攸關，episode 內持續重試直到成功聽到一次（沿用測試頁的 `urgentNeedsAsk` 旗標做法）。
- **後續輪次（含延伸模式）**：只聽一次；沒聲音或辨識失敗就**本地結束這輪對話**、不再重試（大腦②的對話狀態等下一個 urgent 事件自然重置）。駕駛仍可隨時按🎤手動重啟。

新 episode 會重置上述流程（與大腦②在新 urgent 事件重置 `_conversation_turn` 一致）。

### 3.3 ML 元件二：大腦② 意圖分類器（方案 (b)）

**輸入**：STT 文字 → `bge-m3` 句向量（Ollama `/api/embeddings`，實測不同句子 0.016–0.038 秒）→ 小分類器（邏輯迴歸或小 MLP，scikit-learn）。

**類別**：訓練三個實質類別 `need_rest / fine / question`；**`unclear` 不當類別訓練**，而是最高機率低於門檻（初值 0.6，依驗證集調）時判定。對外仍是四種結果。

**訓練資料（無公開資料集，必須自建）**：每人每類寫 50 句以上自然口語（含「還好啦」「沒代誌」「我要去尿尿」「附近有廁所嗎」等），目標每類 150–200 句；可請 Gemini 每類改寫 100 句，**逐句人工審核後**才納入；去除近重複句後分層切分。

**順序（反轉現狀）**：本地分類器**先答**（毫秒）；信心不足且 `cloud_available` 才問 Gemini；雲端也不可用 → `unclear` → 追問。**不再呼叫 Ollama 做意圖判斷。**

**評估**：同一批測試句比較「本地分類器 vs Gemini vs Ollama」準確率與混淆矩陣，證明改本地未犧牲準確率。

**整合**：新增 `brain2/intent_classifier.py`（載入 `brain2/models/intent_clf.joblib`，`classify(text) -> (label, confidence)`）；`reply_intent.classify_reply()` 改為呼叫它；`classify_reply_racing` 的候選順序改為「本地分類器 → 雲端」。`/respond` 回應新增 `intent`、`intent_confidence`。訓練腳本 `brain2/ml/train_intent.py`，資料 `brain2/ml/data/intent_*.tsv`。

### 3.4 延伸模式（自由問答）

**進入條件**：本地分類器判出 `question` 即進入（不再要求雲端確認）。回答者：`cloud_available` → Gemini；否則 → Ollama（品質較弱但不啞巴）。離開條件不變（新 urgent 事件重置）。

---

## 4. E 連線狀態與離線展示

### 4.1 連線面板（HMI 最上方橫跨三區；負責人要求「很完全地呈現現在連到什麼」）

| 項目 | 來源 | 顯示 |
|---|---|---|
| 大腦②（AI Box） | HMI 自己的 `/status` 輪詢成功與否 | 綠/紅 |
| 大腦①（視覺偵測） | `/status.brain1_last_seen_sec`（大腦②記錄最後一次 `/detect` 距今秒數） | >5 秒變黃、>15 秒變紅 |
| 雲端 AI | `/status.cloud_available` | ☁ 雲端連線中 / ⚡ 離線模式（本地 AI） |
| 本地 AI | `/status.local_llm_available`（大腦②每次週期更新順便 ping `localhost:11434`） | 綠/紅 |
| GPS | HMI 自身定位狀態 | 已定位 / 定位中 / 無權限 |
| 網路 | HMI 自身連線狀態 | 有/無 |

切換時顯示一次性提示：「已切換至離線模式，核心功能持續運作」／「雲端連線已恢復」。訊息旁的來源標籤（雲端語音/本地語音/系統提醒）放大上色。

### 4.2 `/status` 新增欄位

`cloud_available: bool`、`local_llm_available: bool`、`brain1_last_seen_sec: float | null`、`last_cloud_check_at: ISO 時間字串`。

### 4.3 demo 斷網程序

Mac 關閉 WiFi：HMI→大腦②（模擬器 `10.0.2.2`，主機 loopback）、大腦①→大腦②（`127.0.0.1`）、Ollama（本機）**皆不受影響**；只有 Gemini / Open-Meteo / Overpass 中斷——正是要展示的情境。恢復 WiFi 後，下一次週期更新把 `cloud_available` 翻回 true。實作後需實測一次完整流程。

---

## 5. C 位置與地圖

- **位置持續回報**：HMI 改為每 10 秒更新一次定位，並 `POST /location {lat, lon}` 給大腦②（新端點）；`/respond` 仍夾帶 lat/lon。大腦②保存最後位置供週期更新與 POI 查詢使用；無位置時退回寫死座標（現行行為）。
- **地圖：Google Maps SDK for Android**（負責人選擇）。中控屏顯示車位＋POI 圖釘（週期更新預抓的，以及對話中查到的）。
- **前置（負責人自行處理）**：GCP 專案啟用 Maps SDK for Android、建立 API 金鑰、**綁定帳單帳戶**（Google 要求有卡；Android SDK 用量本身無上限免費，2025-03 後為各 SKU 免費額度制）。金鑰放 `local.properties` / `secrets`，**不進 git**。

---

## 6. D 天氣 / 時段

- `brain2/weather_client.get_weather_context(lat, lon)` 改吃真實座標，由週期更新驅動；無位置時退回寫死座標。
- HMI：`enhancing == true` 顯示「AI 潤飾中…」；`time_period` 顯示日/夜 icon。

---

## 7. F 螢幕

- 副駕/後座「緊急通知」紅屏**只在 `priority == urgent`**（現為 `has_alert`，打哈欠也會觸發）。
- 駕駛屏新增疲勞指數儀表（0–100，資料來自 `/status.fatigue_index`）。
- 連線面板置頂橫跨三區。
- 車速/電量維持寫死（100 km/h、78%），demo 可接受。
- 企劃書「三螢幕」措辭之後改為「模擬三個螢幕區域」（報名資料本次不動，列入待辦）。

---

## 8. 契約總表

### `POST /detect`（大腦① → 大腦②）
現有：`signal_type, detected, duration_sec`
新增：`confidence: float`、`fatigue_index: int`（缺省 0）

### `GET /status`（HMI 輪詢）
現有：`has_alert, message, priority, source, reference, enhancing, weather, time_period`
新增：`episode_id: int`、`signal_type: str`、`confidence: float`、`fatigue_index: int`、`cloud_available: bool`、`local_llm_available: bool`、`brain1_last_seen_sec: float|null`、`last_cloud_check_at: str`

### `POST /respond`（HMI → 大腦②）
請求現有：`reply, lat, lon`
回應現有：`message, alert_sound, conversation_over`
回應新增：`intent: str`、`intent_confidence: float`

### `POST /location`（HMI → 大腦②，新）
請求：`{lat: float, lon: float}` → 回應 `{"ok": true}`

README 需同步更新全部欄位。

---

## 9. 依賴與前置

| 項目 | 現況（已查） | 處理 |
|---|---|---|
| 大腦① PyTorch | 未裝；Python 3.13.9；硬碟 27 GB | `pip install torch`（CPU/MPS） |
| 大腦② scikit-learn、numpy、joblib | 皆未裝 | 加進 `requirements.txt` |
| 大腦① scikit-learn | 未裝（評估/切分用） | 加進 `requirements.txt` |
| 揭露表 | — | Framework 欄補 PyTorch、scikit-learn、Google Maps SDK；AI Model 欄補自訓練的兩個模型 |
| Android Studio | **已自本機移除** | HMI 改動在學校桌機進行，或重裝 |
| Google Maps 金鑰＋帳單 | 無 | 負責人自行申請 |
| Kaggle 帳號（UTA-RLDD） | 未確認 | 負責人自行註冊下載 |

---

## 10. 不做 / 延後

- 方向②（大腦②急迫程度也用學習模型、信心分數往下餵）：延後。
- 元件一方案 (a)（視窗統計＋隨機森林）：不做；若 (b) 資料不足時可作為備援。
- OSMdroid：不採用（選 Google Maps）。
- 大腦①遠端 0924 版合併：延後（會與本機 Tasks API 修正衝突）。
- 兩個順序相依的 flaky 測試（`test_app.py`）：列入階段 1 待修，不擋本設計。

---

## 11. 風險

1. **元件一資料量**：方案 (b) 需數千視窗；自錄不足時先縮小模型或退回方案 (a)。
2. **兩天時程**：元件二 ≈ 半天（含寫資料）；元件一 ≈ 1 天以上（含錄影與訓練）；HMI 改動受限於開發機可用性。實作規劃時需排優先序。
3. **Google Maps 設定**：帳單綁定與金鑰流程可能卡住；若卡住，中控屏先退回「靜態圖＋POI 清單」。
4. **雲端額度**：週期更新頻率固定 5 分鐘，不得縮短；預熱只在啟動時執行一次。
5. **demo 機器資源**：決賽前重開機、關閉無關程式（本輪已多次確認資源被搶會拖垮本地層）。

---

## 12. 測試策略

- 單元測試（現有 137 個須維持通過）：
  - `/detect`、`/status`、`/respond`、`/location` 新欄位存在與型別。
  - A-5：送 urgent → 送恢復 → 時間推進 >15 秒 → `/status` 應為非 urgent（以可注入時鐘測）。
  - 意圖分類器：驗證集準確率門檻（例如 ≥ 0.85）作為 CI 門檻；低信心 → `unclear`。
  - 狀態分類器：測試集 F1 不低於 baseline；安全網在模型缺檔時觸發。
  - `cloud_available` 在雲端呼叫失敗後翻 false、成功後翻 true。
- 整合測試（手動）：完整斷網 demo 流程（§4.3）；HMI 自動詢問流程（§3.2）在模擬器上走一遍。

---

## 13. 產出清單（與負責人確認過）

### 元件一：大腦①駕駛狀態分類器

| 類別 | 產出 |
|---|---|
| 檔案 | `brain1/models/fatigue_cnn.pt`；`brain1/ml/train_fatigue.py`；`brain1/ml/extract_features.py`（影片→每幀特徵）；`brain1/src/detectors/fatigue_classifier.py`；資料集（自錄影片特徵 ＋ UTA-RLDD 子集特徵） |
| 證據 | ① 測試集混淆矩陣＋每類 precision/recall/F1；② 與「門檻＋計時」baseline 的同批測試視窗對照表；③ 訓練曲線圖；④ 一段真實影片的 EAR 曲線與模型信心分數隨時間疊圖（顯示門檻誤判、模型未誤判的區段） |
| demo 可見 | 儀表板 0–100 疲勞指數儀表連續變化；`/detect` 帶 `confidence` |
| 敘事 | 「門檻原本是人訂的；模型從 N 位受試者、M 個視窗學出判斷規則，測試集 F1 從 X 提升到 Y」 |

### 元件二：大腦②意圖分類器

| 類別 | 產出 |
|---|---|
| 檔案 | `brain2/models/intent_clf.joblib`；`brain2/ml/train_intent.py`；自建語料 `brain2/ml/data/intent_*.tsv`（約 500–600 句，本身即成果）；`brain2/intent_classifier.py` |
| 證據 | ① 測試句準確率＋混淆矩陣；② 三方對照表：本地分類器 vs Gemini vs Ollama 的準確率與延遲（毫秒 vs 秒 vs 數十秒） |
| demo 可見 | 駕駛講話後毫秒級顯示「判定：在問問題，信心 0.91」；斷網時對話不再等 20 秒；問地點直接進自由問答 |
| 敘事 | 「本地意圖辨識從依賴 LLM 改為自訓練模型，離線體驗反而更好」 |

### 共同產出

- 一頁「ML 方法論」投影片素材：資料來源、照人切分（不照視窗）、評估方式、baseline 對照。
- 揭露表更新：兩個自訓練模型、PyTorch、scikit-learn、Google Maps SDK。
- **明確不在兩天內產出**：方向②的學習式升級判斷、大規模資料集、論文等級模型。
