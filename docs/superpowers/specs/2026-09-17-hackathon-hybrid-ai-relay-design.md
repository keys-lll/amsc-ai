# AI 座艙 Hackathon — Hybrid AI 中繼站（大腦②）設計

日期：2026-09-17（2026-09-17 更新：主題從兒少留車偵測改為駕駛疲勞偵測，本地模型定案 gemma4:e2b）
負責人：使用者本人（團隊 4 人之一）
範圍：**只涵蓋大腦②（本地/雲端 Hybrid AI 推理層）**，不含大腦①（視覺偵測，隊友負責）與 HMI App（隊友負責）

## 1. 背景與目的

團隊參加「AI 座艙感知與視覺化 Hackathon」（實作組），主題為**駕駛疲勞偵測（DMS，Driver Monitoring System）**。
視覺隊友採用開源專案 `UbaidurRahman777/driver-monitoring-system`（MediaPipe FaceMesh），偵測三種訊號：閉眼（drowsiness）、打哈欠（yawning）、分心未看路（inattention）。
競賽規則要求 AI Engine 採 Hybrid AI 架構（本地優先、連網加值），可拿技術完成度 +30% 加權，**且官方明確規定：僅提案文件描述、未完成可操作 Demo 者不適用加權**，決賽須現場展示斷網/恢復連網。

本文件只設計**負責人自己那一塊**：接收視覺隊友的偵測結果，判斷急迫程度，生成人看得懂的警示訊息，交給 HMI 隊友顯示。
輸入/輸出介面尚未與隊友正式對齊，本文件先提出草案，作為對齊依據。

## 2. 範圍界定

**這份設計負責**：
- 接收大腦①（視覺偵測）傳來的結構化偵測資料
- 判斷急迫程度（規則式，非正式 Agent）
- 生成警示文字（本地 Ollama+gemma4:e2b 範本 / 雲端 Gemini API 潤飾，依網路狀況自動切換）
- 提供 HMI 隊友查詢最新狀態的介面

**明確不做**（stretch goal，先擱置，順序依「自己能控制、風險低」優先）：
1. ✅ **取得即時資訊**（2026-09-21 完成）：`weather_client.py`（Open-Meteo 即時天氣，雲端路徑）＋ `time_context.py`（凌晨2-6點高風險時段判斷，純本地邏輯，接在雲端 `cloud_client.py` 的 `build_prompt`）
2. ✅ **Local RAG**（2026-09-21 完成，本地路徑 `local_client.py`）——**實際做法比原規劃更完整**：一開始規劃是簡化的 `signal_type` 查表，後來改用真正的語意相似度搜尋（embedding + cosine similarity）。原因：查表沒辦法應付自由文字，而語意搜尋可以，之後 Local Agent／自由文字輸入都能直接重用同一套。技術細節：`brain2/semantic_search.py`（`get_embedding` 用 Ollama `bge-m3` 模型轉向量，`@lru_cache` 快取避免重複呼叫；`cosine_similarity` 算相似度；`find_most_relevant` 組合兩者）＋ `brain2/knowledge_base.py`（5 條駕駛疲勞安全準則）。⚠️ 曾試過 `nomic-embed-text`，中文語意分辨力太差（相似度全擠在 0.68~0.74、排序不合理），換成 `bge-m3`（多語言/中文優化）後分數才合理（0.47~0.60，排序符合直覺）
3. ✅ **Local Agent**（2026-09-21 完成，`brain2/local_agent.py`）：`decide_escalation()` 只在規則算出 `normal` 時介入（`urgent`/`none` 直接短路放行，避免過度警示——這是刻意的安全邊界，經跟使用者討論確認：context 只能「放大」已存在的疑慮，不能在完全沒偵測到訊號時憑空製造警示），綜合天氣＋時段風險，問本地 `gemma4:e2b` 是否要升級成 `urgent`。重用 `find_most_relevant()` 當工具（透過 `weather_client`/`time_context` 收集線索），驗證用 pytest 內建的 `monkeypatch` 確定性測試整合是否接上
4. 本地意圖辨識、多輪對話（依賴 HMI 隊友先做出語音/文字輸入介面，不是本負責人能獨立完成）——**語意搜尋已經做好了，這項可以直接沿用**：因為第2項已經是真正的語意搜尋（不是查表），一旦有自由文字輸入，直接把使用者輸入的句子丟進 `find_most_relevant` 就能查知識庫，不用再另外加一層
- MQTT 或其他訊息佇列——先用 HTTP，穩定做出來優先於協議好聽
- 大腦①的偵測邏輯、模型選型（隊友負責）
- HMI App 畫面設計、Android 開發（隊友負責）

## 3. 架構與元件

四個元件，各自單一職責，透過本地 HTTP 服務（Flask）串接，對應官方架構圖裡「AI Box」內部：

| 元件 | 職責 | 觸發方式 |
|---|---|---|
| ① 接收器 | `POST /detect`，接收視覺隊友的偵測資料並存起來 | 視覺隊友的程式呼叫 |
| ② 判斷邏輯 | 依訊號類型、是否偵測到、持續時間，判斷急迫程度（urgent/normal/none） | ①收到資料後自動觸發 |
| ③ 語言產生器 | 依急迫程度＋網路狀況，生成警示文字（三層保底，見第 5 節） | ②判斷完自動觸發 |
| ④ 狀態提供 | `GET /status`，回傳③目前算好的最新結果 | HMI 隊友的 App 定期輪詢 |

各元件可獨立測試（見第 6 節），互不阻塞彼此開發進度。

**② 判斷邏輯的具體規則**：
- `signal_type` 是 `drowsiness`（閉眼）或 `inattention`（分心）且 `duration_sec > 3` → `urgent`（工程判斷：眼睛沒看路是直接危險）
- `signal_type` 是 `yawning`（打哈欠）→ 一律 `normal`（只是疲勞前兆，人還在看路）
- `detected == false` → `none`

## 4. 資料格式

**輸入**（視覺隊友 → `POST /detect`）：
```json
{
  "signal_type": "drowsiness",
  "detected": true,
  "duration_sec": 4
}
```
`signal_type` 只會是 `drowsiness` / `yawning` / `inattention` 三選一，對應視覺隊友的三個獨立偵測器（EAR 眼睛寬高比 / MAR 嘴巴寬高比 / 頭部姿態 pitch-yaw-roll）。

**輸出**（`GET /status` 回傳給 HMI）：
```json
{
  "has_alert": true,
  "message": "⚠️ 偵測到駕駛疲勞閉眼，請立即注意行車安全",
  "priority": "urgent",
  "source": "offline",
  "reference": "駕駛出現疲勞閉眼徵兆時，應立即尋找安全地點停靠休息，避免繼續行駛。"
}
```
`source` 標示這句話是本地範本/Ollama生成（`offline`）還是雲端潤飾過（`cloud`），供 Pitch 展示斷網/連網切換時使用。

`reference`（2026-09-21 新增）：這次 Local RAG 語意搜尋查到、拿去餵給模型參考的安全準則原文，純粹是給展示用的欄位，證明生成的訊息背後真的有查過知識庫，不是模型憑空編的。`priority` 是 `"none"` 時固定是空字串。**這是新增欄位，不影響既有欄位，HMI 隊友的舊程式碼不用改，但要告知有這個新欄位可用**。

無警示時的預設回應：`{"has_alert": false, "message": "", "priority": "none", "source": "offline", "reference": ""}`。

## 5. 錯誤處理：三層保底

1. **雲端優先**：依序嘗試 `CLOUD_MODELS`（`gemini-3.6-flash` → `gemini-3.7-flash` → `gemini-3.8-flash`），每個模型 timeout 20秒，前一個失敗（常見原因：免費額度用完）就換下一個，全部失敗才退到本地層。⚠️ **2026-09-21 更正**：先前記錄「`gemini-3.8-flash` 是不存在的模型名稱」**是錯誤結論**——後來用 `client.models.list()` 查證，`gemini-3.8-flash` 是真實存在的模型；真正原因是 Google 免費額度**按模型各自獨立計算**（每模型每天20次），當時剛好 `gemini-3.8-flash` 額度用完，換到 `gemini-3.6-flash` 只是換到當時還有額度的模型，不是名稱本身有問題。錯誤類型是 `RateLimitError`（HTTP 429），SDK 內部有自動重試（`tenacity`套件），若不設自己的 timeout，最長觀察到需等116秒才會吐出真正的錯誤——這也是為什麼過去「卡住不回應」跟「額度用完被拒絕」表面上看起來很像的原因。多模型依序嘗試的作法，正是利用「每模型獨立額度」把每日總可用次數疊加起來
2. **本地 Ollama 次之**：雲端失敗或本來就斷網，改用本地 Ollama＋`gemma4:e2b` 生成句子
3. **固定範本兜底**：連本地 Ollama 都連不上（未啟動/當機），使用寫死的固定句子，保證系統永遠至少能發出基本警示

其他情境：
- 視覺隊友尚未傳過任何資料 → `/status` 回傳乾淨的無警示預設值，不報錯
- 收到的偵測資料格式錯誤（缺欄位等）→ 記錄錯誤、回傳明確錯誤訊息給呼叫方，不讓服務中斷

## 6. 測試方式

負責人可用 `curl` 獨立測試，不需等待隊友程式完成：

```bash
# 模擬視覺隊友送資料
curl -X POST http://localhost:5001/detect \
  -d '{"signal_type":"drowsiness","detected":true,"duration_sec":4}'

# 模擬 HMI 隊友查詢結果
curl http://localhost:5001/status
```

## 7. 硬體與環境

- AI Box：使用者自己的 MacBook（Apple M2, 16GB 統一記憶體）
- 本地生成模型：`gemma4:e2b`（實測單次含冷啟動約12秒，熱機後更快；曾嘗試 `qwen3:4b`/`qwen3:8b`，
  因 Qwen3 系列預設有無法穩定關閉的「思考模式」，回應動輒60-165秒，經實測後改用 Gemma4，
  問題不在模型大小，是 Qwen3 的推理架構跟即時警示情境不合）
- 本地 embedding 模型：`bge-m3`（Local RAG 語意搜尋用，把文字轉成向量；曾嘗試 `nomic-embed-text`，
  中文語意分辨力不足，換成多語言/中文優化的 `bge-m3` 後才準確）
- 推論服務：Ollama（版本0.34.1）
- 雲端 AI：Google Gemini API，依序嘗試 `gemini-3.6-flash` / `gemini-3.7-flash` / `gemini-3.8-flash`（每模型免費額度各自獨立，約每天20次，套件 `google-genai` 2.24.0，用 Interactions API）
- 不需要研究室 GPU 主機（該限制僅適用於訓練，不適用於推論）

## 8. 待確認事項（帶去跟隊友對齊）

- 第 4 節的 JSON 欄位名稱是否與視覺隊友、HMI 隊友的實作習慣一致
- 第四位組員的分工角色
- HMI 隊友的 App 要用什麼方式取得 AI Box 的區網位址（開發階段先用 `localhost`，決賽現場才需要真的切成兩台裝置）
- ~~報名截止日~~ → 已確認 10/7 12:00（見專案 `AI座艙感知與視覺化Hackathon_紀錄.md`）

## 9. Out of Scope（明確排除，避免範圍蔓延）

- MQTT / 訊息佇列
- 大腦①的模型訓練或微調
- HMI App 的視覺設計
- 第 2 節列的四項 stretch goal，核心（Task 1-7）完成前不動工

## 10. 2026-09-22～23 夜間工作記錄（使用者入睡後，AI自主完成，隔天需review）

**背景**：使用者晚上跟視覺隊友的repo（`Yu3632/driver-monitoring-system`）實際串接測試，發現真實使用情境下（攝影機連續偵測）系統反應太慢，交代「讓雲端跟本地都能快速顯示功能」後去休息，授權AI自主完成優化並在早上報告。

**A. 跟視覺隊友repo的整合（`brain1/`，clone進來、已加進.gitignore不會被git追蹤）**
- `mediapipe==0.10.14`（隊友原本釘的版本）在這台電腦（Python 3.13）裝不到對應安裝檔，改裝 `0.10.30`
- 但新版mediapipe已經把舊版 `mp.solutions.face_mesh`／`mp.solutions.hands` API整個移除，只剩新版Tasks API
- 解法：只改 `brain1/src/monitoring/driver_monitor.py` 一個檔案，換成 `FaceLandmarker`／`HandLandmarker`（新版Tasks API），並寫一個 `_LegacyLandmarkList` 轉接器，把新版資料包裝成舊版格式，讓其他偵測器檔案（eye/mouth/head_pose_detector.py）完全不用改一行
- 需另外下載兩個模型檔案到 `brain1/models/`（`face_landmarker.task`、`hand_landmarker.task`）
- 實測跑通：145.5秒、1100幀、7.6fps，真實偵測到4次疲勞閉眼、6次打哈欠、4次分心，資料有正確送到大腦②

**B. 效能優化（使用者入睡前交代「讓雲端跟本地都能快很多」，之後AI自主完成）**

1. `brain2/cloud_client.py`：`call_cloud_api` 從「依序嘗試模型清單」改成「同時發送給全部模型，誰先成功用誰的」（平行race），timeout從每模型各20秒，改成整個race總預算25秒。原本最壞情況要等100秒，現在最壞情況約25秒
2. `brain2/responder.py`：`generate_message` 從「雲端完全失敗才試本地」改成「雲端跟本地同時開始跑，誰先成功用誰的」，一樣是平行race，總預算30秒。新增測試 `test_uses_whichever_source_finishes_first_even_if_cloud_is_slower` 專門驗證這件事
3. `brain2/app.py` 的 `/respond`：意圖分類（本地AI）跟休息站查詢（可能要連網）改成同時開始跑，不用排隊

**C. 意外發現並修正的問題**
- `brain2/app.py` 原本在 `/detect` 收到偵測資料後，會替**每一次**請求都各自開一個新的背景執行緒去做AI加值；但真實情況是攝影機送資料的速度比AI處理完的速度快很多，導致每個背景結果一比對版本號都發現「已經有更新的請求進來了」，永遠被丟棄、寫不進 `/status`，實測用 `brain1` 跑很久也看不到RAG準則、AI潤飾文字出現在 `/status`
- 修正：加一個「背景忙碌中」旗標，已經有一個背景加值在跑時，新請求不再多開一個，跑完才輪下一個——確保「跑完的結果一定寫得進去」

**D. 一個要跟你說清楚的地方：commit歷史有點亂**
今晚有好幾次請你自己執行 `git commit` 指令，但你後來都轉去問別的問題（AI Studio額度畫面、雲端額度等），指令實際上沒有被執行，累積了很多沒commit的工作。AI自主接手後，已經把這些**全部commit進去、也push上去了**，commit內容本身都經過測試驗證是對的，只是拆分成幾筆commit時，時間點是「今晚事後補commit」，不是「原本寫程式當下就commit」，commit的時間戳記跟實際開發時間會有落差，這點如果之後要看commit歷史找特定時間點的變動，要注意這個因素。

**E. 目前已知、還沒解決的問題**
- Google Gemini API 今晚因為測試次數過多、整體回應異常慢（單次成功曾觀察到要49.6秒），造成 `test_call_cloud_api_returns_nonempty_string` 這個測試偶爾會失敗（逾時）。這是Google服務端today的暫時狀況，不是程式碼bug，預期明天額度重置、使用量降低後會恢復正常
- `brain1/` 用的Overpass地圖鏡像站（`maps.mail.ru`）本身穩定性不算高（實測約67%成功率），已經用重試+快取緩解，但沒辦法徹底解決，這是免費第三方服務的限制

**F. 獨立審查代理（general-purpose agent）的稽核結果，以及後續修正**

依照交代的「開另一個幫我監督」，另外開了一個獨立的審查代理，不看我自己下的結論，直接重讀 `cloud_client.py`／`responder.py`／`app.py`／`nearby_stops_client.py` 等檔案的實際內容、自己重跑一次全套測試、檢查 git 歷史。結論：三層平行race的架構本身是對的（沒有死結、`_background_busy` 旗標不會卡死、沒有重新引入閉包bug），但抓到兩個真的問題，已經修正並重新驗證：

1. **`genai.Client` 沒有設定真正的網路層 timeout**——外層 `wait(pending, timeout=remaining)` 只能限制「呼叫端的執行緒」要等多久，不能真的取消還在背景跑的 HTTP 連線；平行race裡「輸掉」的那些模型請求，理論上可能永遠掛著收不掉。修正：明確傳入 `http_options=genai.types.HttpOptions(timeout=timeout*1000)`，讓每個模型的連線自己也有網路層上限（單位是毫秒）
2. **`tests/test_app.py` 的 `client` fixture 只在測試開始前等上一個測試的背景執行緒跑完，測試結束後沒等**——如果某個測試自己的 `/detect` 觸發了真的背景加值（真的呼叫Gemini/Ollama），測試函式一結束就直接進下一個測試檔案，那個還沒跑完的背景執行緒會跟後面的測試（`test_cloud_client.py`、`test_local_client.py`...）搶同一份 Ollama（單併發）跟 Gemini 配額，造成互相污染、隨機失敗。審查代理實測時就是踩到這個問題，同時觀察到本地 Ollama 是 `-np 1`（單併發）。修正：`client` fixture 改成 `yield`，測試結束後也 `join()` 一次背景執行緒

修正後重跑全套測試：**70/71 通過**，唯一失敗是 `test_find_nearest_convenience_store_returns_nonempty_string`——已知的 Overpass 鏡像站（`maps.mail.ru`）逾時，跟這兩個修正無關（第 E 節已記錄的既有限制）。修正已 commit（`a7c3595`）並push。

審查代理也指出一個「不算bug、但值得知道」的小地方：`/respond` 裡的 `find_nearest_convenience_store()` 現在每次呼叫都會先送出去（即使最後意圖是「fine」用不到），因為 `@lru_cache` 不會快取例外，所以在鏡像站第一次成功回應之前，每次 `/respond` 都要付出最多到90秒（3次重試×30秒）的背景HTTP成本，只是這個成本會被 `shutdown(wait=False)` 悄悄丟掉、不影響回應速度。評估後決定不修——正確性沒有問題，改動範圍/風險不值得在demo前夕再動這段。
