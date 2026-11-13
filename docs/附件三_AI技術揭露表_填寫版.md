# 附件三 AI 技術／第三方元件揭露表（填寫版）

> 直接對應簡章附件三的欄位，每格可整段貼進表格。完整版本（版本號、授權連結、資料流向）在 `third-party-disclosure.md`。日期 2026-10-06。

| 附件三欄位 | 填寫內容 |
|---|---|
| 團隊名稱 | （隊長填） |
| 提案名稱 | 疲勞駕駛感知智慧座艙 AI Agent（疲勞偵測 × Hybrid AI Agent × 休息引導的智慧座艙） |
| 參賽組別 | 實作組 |
| AI 架構 | Hybrid AI（Offline-Ready、Cloud-Enhanced）。離線核心：MediaPipe 感知、規則警示分級、3 秒事件模型、60 秒閉眼比例儀表、bge-m3＋邏輯迴歸意圖分類、Ollama gemma4 本地回答、內建休息站清單。連網增強：Gemini 回答、Google Places 即時店家、Open-Meteo 天氣、畫面內導航。 |
| 使用之 AI 模型（名稱／提供者／版本） | 1. MediaPipe Face Landmarker、Hand Landmarker（Google，套件 0.10.30，Apache-2.0，未微調）2. 3 秒事件模型 fatigue_stats_lr（團隊自訓，scikit-learn 1.9.1 邏輯迴歸）3. 意圖分類器 intent_clf（團隊自訓，scikit-learn 邏輯迴歸，輸入為 bge-m3 向量）4. BGE-M3（BAAI，經 Ollama 執行，MIT）5. Gemma 4 E2B（Google DeepMind，經 Ollama 執行，Apache-2.0＋Gemma 使用條款）6. Gemini gemini-3.5-flash-lite，備援 gemini-3.1-flash-lite（Google 雲端，商用服務條款）7. Android 系統語音辨識與文字轉語音（裝置供應商） |
| Framework／Library／Agent 工具 | Python 3.11、Flask 3.0.3、requests、python-dotenv、google-genai、scikit-learn 1.9.1、OpenCV、MediaPipe 0.10.30、NumPy、Ollama；Android：Kotlin 2.2.10、Jetpack Compose（BOM 2026.02.01）、AndroidX、Retrofit 2.11／OkHttp 4.12、Google Maps SDK for Android 19.0.0／maps-compose 6.4.1、secrets-gradle-plugin。未使用 LangChain、向量資料庫或外部 Agent 框架；對話與決策流程為團隊自寫。 |
| 第三方 API／服務 | Google Gemini API（文字回答）、Google Places API (New)（附近店家）、Google Maps SDK for Android（地圖顯示與畫面內導航）、OpenStreetMap Overpass（店家備援）、OSRM 公開路徑伺服器（路線預覽）、Open-Meteo（天氣）、Android 系統語音辨識（可能經 Google 雲端）。金鑰存放於本機環境變數與 gitignored 設定檔，不放入 App 原始碼或版控。 |
| 傳送至第三方的資料 | 雲端僅接收文字：警示訊號名稱與等級、駕駛說的話、天氣一句、最近店家名稱與距離、座標。攝影機影像、臉部特徵點、原始音訊不離開本機。 |
| 資料集與素材 | 訓練／評估使用公開研究資料集 DMD（Vicomtech）、NITYMED／FL3D、UTA-RLDD（研究用途授權），僅使用抽出的特徵數值，原始影片與受試者影像不收錄於專案、不公開展示。意圖分類訓練句、警示範本、規則詞表為團隊自寫。示範影片由團隊成員本人出鏡。UI 圖示為 AndroidX 內建與程式繪製。 |
| 既有技術／元件 | 視覺端沿用 MIT 授權開源 Driver Monitoring System（Copyright 2026 UbaidurRahman777）之攝影機與三偵測器骨架；MediaPipe、Ollama、Gemma、bge-m3、Gemini、Google Maps SDK、AndroidX／Compose 皆為第三方既有元件。 |
| 本次競賽新增開發 | 視覺端：個人校正統計、3 秒事件模型與留一受試者評估、60 秒 PERCLOS 疲勞儀表、資料驗證閘門、誤報率評估、換人重新校正。判斷端：警示分級與緊急保持、安全預規則、意圖分類器訓練與評估、雲端優先／本地熱備援競速、連線探測與自動切換、三層休息站查詢、導航狀態機、情境資訊餵給 AI。車機介面：對話狀態機、三級誠實儀表、連線面板、AI 狀態列、決策紀錄、路線預覽與畫面內導航（轉彎提示、剩餘距離）、喚醒詞「小安」待命聆聽、語音取消導航、離線優先語音。 |
| 是否允許競賽公開展示 | 是（展示內容為團隊自製畫面與成員本人影像；資料集影像不展示） |
| 是否允許公開展會（CES／Touch Taiwan／COMPUTEX 等） | （隊長勾選；建議「是」，但 Gemini、Google Places、Maps SDK 為商用服務條款，展會前需確認配額與條款） |
| 是否允許 PoC／商用 | （隊長勾選；建議「需另行取得授權」：Open-Meteo 免費端點限非商業、公開資料集限研究用途、Google 服務需付費方案） |
| 誠實聲明 | 未經實車與醫療驗證；車速、電量為示意值；平板未安裝離線中文語音包時語音辨識經 Google 雲端；路線與畫面內導航使用公開 OSRM 伺服器無服務保證，導航為示範等級（無即時路況、不自動重算路線）。 |
| 團隊聲明／隊長簽名／日期 | （隊長簽署） |
