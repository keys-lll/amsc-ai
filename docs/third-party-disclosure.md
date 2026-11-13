# AI 技術與第三方元件揭露稿（附件三預填）

依正式簡章附件三欄位整理。日期：2026-10-05。對象：本 repo（視覺端 `brain1/`、判斷端 `brain2/`、車機介面 `hmi/`）在分支 `plan1-brain2-foundation` 的實際程式碼與 `requirements.txt`／`gradle/libs.versions.toml`。

這是**預填稿**，不是已簽署或已提交的附件三。團隊名稱、分工、展示權利勾選與簽名由隊長確認後填入。文件骨架借自隊友版本（`driver_project/amsc-hackathon-cabin-ai-main/docs/third-party-disclosure.md`，2026-10-03），內容已依本 repo 逐項改寫，兩版元件不同處（Vosk、Trip Agent、RAG 知識庫）已移除。

## 附件三基本欄位

| 欄位 | 據實填寫內容 |
|---|---|
| 團隊名稱 | 待隊長填入 |
| 提案名稱 | 疲勞駕駛感知智慧座艙 AI Agent（疲勞偵測 × Hybrid AI Agent × 休息引導的智慧座艙）；專案描述：AI 座艙疲勞偵測與休息協助（攝影機看臉 → 分級警示 → 開口問、聽懂回答 → 帶駕駛去休息；斷網也能用） |
| 參賽組別 | 實作組 |
| AI 架構 | Offline-Ready、Cloud-Enhanced Hybrid AI。離線核心：MediaPipe 感知、規則分級、3 秒事件模型、60 秒 PERCLOS 儀表、bge-m3＋邏輯迴歸意圖分類、Ollama gemma4 本地回答、內建休息站清單。連網增強：Gemini 回答開放問題、Google Places 即時店家、Open-Meteo 天氣、Google 地圖導航 |
| 命題 | 主命題 AI Cabin Perception Visualization（DMS 感知結果視覺化：疲勞儀表、警示分級、副駕紅屏）；延伸 Context-Aware Smart Cockpit UX（依疲勞、天氣、位置、連線狀態改變對話與提議）；互動 Next Generation AI Agent Interface（語音對話、主動追問、來源標示） |
| 模型／提供者／版本 | 見下方「模型清單」 |
| Framework／Library／Agent 工具 | 見下方「軟體清單」；沒有使用 LangChain、向量資料庫或外部 Agent 框架，判斷端是自寫的 Python／Flask 流程 |
| 第三方 API | 見下方「服務清單」 |
| 資料集及素材 | 見下方「資料集」；團隊**有**用公開資料集訓練兩個小模型（3 秒事件模型、意圖分類器），原始影片不在 repo，資料集再散布條款由團隊核對 |
| 既有技術／元件 | 視覺端沿用 MIT 授權的開源 Driver Monitoring System（`brain1/LICENSE`，Copyright 2026 UbaidurRahman777），再經隊友版本（0924 加強版：校正、遮擋判斷、蜂鳴）；MediaPipe、Ollama、Gemma、bge-m3、Gemini、Google Maps SDK、AndroidX／Compose 皆為第三方既有元件 |
| 本次競賽新增開發（團隊自寫） | 視覺端：啟動校正統計、3 秒事件模型（特徵工程、訓練、留一受試者評估）、60 秒 PERCLOS 疲勞儀表、視線特徵、十項資料驗證閘門、規則命中率／誤報率評估；判斷端：警示分級與 15 秒緊急保持、安全預規則（緊急／酒駕／微睡眠／否定詞）、意圖分類器訓練與評估、雲端優先本地熱備援競速、連線探測與斷路器、休息站三層查詢、導航狀態機、環境情境餵給 AI；車機介面：對話狀態機、誠實儀表（未偵測／計算中／三級）、連線面板、Google 地圖內嵌與導航交接、離線優先語音辨識 |
| 是否允許競賽公開展示 | 待隊長確認；資料集影像**不**公開展示（repo 已停止追蹤含受試者臉部的驗證圖），demo 影片只用團隊成員本人影像 |
| 是否允許公開展會／PoC／商用 | 待隊長確認。注意：Gemini、Google Places、Google Maps SDK 是商用服務條款，Open-Meteo 免費端點限非商業，公開資料集多為研究用途；不能一概勾「可商用」 |
| 團隊聲明／隊長簽名／日期 | 由隊長簽署 |

## 模型清單

| 名稱與版本 | 提供者／執行位置 | 本作品用途 | 授權與證據 |
|---|---|---|---|
| MediaPipe Tasks Face Landmarker、Hand Landmarker（套件 `mediapipe==0.10.30`，模型檔 `brain1/models/face_landmarker.task`、`hand_landmarker.task`） | Google；視覺端本機 Python | 478 個臉部特徵點（含虹膜 468–477）→ 眼睛張開比 EAR、嘴巴張開比 MAR、頭部姿態、視線；手部用於遮擋判斷 | 套件與模型 Apache-2.0；預訓練資產隨套件，**未微調**。分發時保留 MediaPipe 的 LICENSE／NOTICE |
| 3 秒事件模型 `brain1/models/fatigue_stats_lr.json`（scikit-learn 邏輯迴歸，團隊自行訓練） | 團隊；視覺端本機 | 把 3 秒視窗的 EAR／MAR／姿態統計分成 閉眼／哈欠／分心／正常，輸出機率，供判斷端做第二意見 | 訓練資料見「資料集」。評估：GroupKFold（以受試者分組）與 FL3D 官方跨駕駛 holdout，數字與考法在 `brain1/ml/reports/stats_lr_model.md`。不是醫療判定 |
| 60 秒 PERCLOS 疲勞儀表（規則，不是模型；`brain1/src/detectors/fatigue_gauge.py`） | 團隊 | 60 秒閉眼比例趨勢 ＋ 事件峰值 → 0–100 儀表、清醒／有點累／很睏三級 | 以 UTA-RLDD 的 KSS 標籤評估區分力（`brain1/ml/reports/fatigue_gauge_eval.md`）。KSS 11 特徵候選模型 `fatigue_stats_lr.candidate.json` **未部署** |
| 意圖分類器 `brain2/models/intent_clf.joblib`（scikit-learn 邏輯迴歸，團隊自行訓練） | 團隊；判斷端本機 | 駕駛的話 → bge-m3 向量 → need_rest／fine／question／unclear | 訓練句由團隊自寫（繁中口語），held-out 準確率 91.1%、平均 0.047 秒（`.superpowers/sdd/2026-10-01-plan2-intent-classifier/final-branch-review.md`）。信心低於 0.6 視為不確定再追問 |
| BGE-M3 `bge-m3`（Ollama 分發） | BAAI；Ollama，判斷端本機 localhost:11434 | 1024 維句向量，只用 dense 向量 | MIT（[模型卡](https://huggingface.co/BAAI/bge-m3)）。tag 未鎖版，現場以 `ollama list` 紀錄為準 |
| Gemma 4 `gemma4:e2b`（Ollama 分發） | Google DeepMind；Ollama，判斷端本機 | 斷網或雲端慢時的本地回答（警示句、追問、開放問題）；呼叫時 `think=False` 關閉思考、`keep_alive=30m` 常駐 | Apache-2.0 加 Gemma 使用條款（[模型卡](https://huggingface.co/google/gemma-4-E2B-it)）。E2B 是有效參數標籤 |
| Google Gemini `gemini-3.5-flash-lite`，備援 `gemini-3.1-flash-lite`（`brain2/cloud_client.py` CLOUD_MODELS） | Google；雲端，SDK `google-genai` 在判斷端 | 連網時優先回答開放問題與潤飾警示句；`generate_content`、thinking_level=minimal、max_output_tokens=120；只送文字 | 商用服務條款（[Gemini API Terms](https://ai.google.dev/gemini-api/terms)），不是開源授權。2026-10-05 已實際呼叫成功（回覆 0.8–2.3 秒），紀錄在 `.superpowers/sdd/2026-10-05-answer-race/` |
| Android 系統 SpeechRecognizer／TextToSpeech | 裝置供應商（Google 語音服務） | 聽駕駛說話、唸警示與回答；`EXTRA_PREFER_OFFLINE=true` | 依裝置條款。**誠實聲明：PREFER_OFFLINE 只是偏好；平板沒有安裝離線中文語言包時，語音會送到 Google 雲端辨識。** 現場平板需先裝離線中文包 |

## 軟體清單（直接依賴）

版本來源：根目錄 `requirements.txt`、`brain1/requirements.txt`、`hmi/gradle/libs.versions.toml`、`hmi/app/build.gradle.kts`。`>=` 不是鎖定版本；傳遞依賴與 wheel 內的原生庫不在此表。

| 元件 | 版本 | 用途／位置 | 授權 |
|---|---|---|---|
| Python | 3.11（兩個 `.venv`：根目錄判斷端、`brain1/.venv` 視覺端） | 判斷端與視覺端 | PSF |
| Flask／requests／python-dotenv | 3.0.3／2.32.3／1.0.1 | 判斷端 API（5001 埠）、HTTP、`.env` 讀取 | BSD-3／Apache-2.0／BSD-3 |
| google-genai | 未鎖版（requirements） | Gemini SDK | Apache-2.0；SDK 授權不等於 Gemini 服務條款 |
| scikit-learn | 1.9.1 | 意圖分類器、3 秒事件模型的訓練與推論 | BSD-3 |
| OpenCV（opencv-python） | >=4.9.0 | 攝影機擷取、繪圖 | Apache-2.0；wheel 內含 FFmpeg 等其他 notices |
| MediaPipe | 0.10.30 | 感知 | Apache-2.0 |
| NumPy | >=1.26.0 | 數值 | BSD-3 |
| pygame-ce | >=2.4.0（選用） | 視覺端蜂鳴（預設關閉） | LGPL-2.1 |
| torch | 2.14.1 | 僅供實驗（`fatigue_classifier.py` 的 CNN 候選）；**部署模型不用 torch**，模型檔 `fatigue_cnn.pt` 不在 repo | BSD-3 |
| pytest | 8.3.3 | 測試 | MIT |
| Ollama | 本機安裝版本以 `ollama --version` 為準 | 本地模型推論 | MIT |
| Android Gradle Plugin／Gradle／Kotlin | 9.3.2／9.5.0／2.2.10 | 車機介面建置 | Apache-2.0 |
| Jetpack Compose BOM／Material3／AndroidX Core／Lifecycle／Activity | 2026.02.01／1.10.1／2.6.1／1.8.0 | 車機介面 UI | Apache-2.0 |
| Google Maps SDK for Android（play-services-maps）／maps-compose | 19.0.0／6.4.1 | 中控內嵌真地圖、車輛位置 | Google Play Services 條款／Apache-2.0 |
| secrets-gradle-plugin | 2.0.1 | 把 `local.properties` 的金鑰注入 Manifest 與 BuildConfig，金鑰不進程式碼 | Apache-2.0 |
| Retrofit／converter-gson／OkHttp | 2.11.0／2.11.0／4.12.0 | 車機介面 ↔ 判斷端 HTTP／JSON | Apache-2.0 |
| JUnit／AndroidX Test／Espresso | 4.13.2／1.1.5／3.5.1 | 測試 | EPL-1.0／Apache-2.0 |

## 服務清單（第三方 API 與送出的資料）

| 服務 | 啟用方式 | 送出什麼 | 不送什麼 | 條款與實測 |
|---|---|---|---|---|
| Google Gemini | 根目錄 `.env` 的 `GEMINI_API_KEY`（不進 git） | 警示訊號名稱與等級、駕駛說的話（文字）、天氣一句、最近店家名稱與距離、時段 | 影像、特徵點、音訊、金鑰 | 商用服務條款；免費方案資料可能被用於改善服務。2026-10-05 實際呼叫成功 |
| Google Places API (New) `places:searchNearby` | `.env` 的 `GOOGLE_PLACES_API_KEY`；金鑰放 `X-Goog-Api-Key` 標頭 | 駕駛座標、半徑、店家類別 | 影像、語音、駕駛原話 | [Maps Platform 條款](https://cloud.google.com/maps-platform/terms)；120 秒斷路器、快取；失敗退 Overpass 再退內建清單 |
| OpenStreetMap Overpass 鏡像 | 無金鑰，`OVERPASS_URLS` 可設 | 四捨五入三位的座標、類別 | 同上 | 資料 ODbL，畫面應署名 © OpenStreetMap contributors；多鏡像與斷路器 |
| OSRM 公開路徑伺服器（router.project-osrm.org） | 無金鑰；車機介面在判斷端提議／開始導航時呼叫（含 steps=true 取轉彎點供畫面內導航） | 起點與目的地座標 | 影像、語音、駕駛原話 | OpenStreetMap 資料 ODbL；公開示範伺服器無服務保證，拿不到路線只標目的地圖釘；只做預覽，實際導航交給 Google 地圖 App |
| 內建休息站清單 `brain2/data/poi_fallback.json` | 離線 | 不出本機 | | 由 Google Places 預先產生（`tools/build_poi_fallback.py`），受 Maps Platform 快取條款限制，只作斷網備援 |
| Open-Meteo | 無金鑰 | 駕駛目前座標 | | [條款](https://open-meteo.com/en/terms)：免費端點限非商業；資料 CC-BY-4.0 |
| Google Maps SDK for Android | `hmi/local.properties` 的 `MAPS_API_KEY`（限制為本 App 套件名＋SHA-1） | 地圖圖資請求、車輛位置 | | Google Play Services 條款。金鑰會編進 APK（已在 Cloud Console 綁定套件名） |
| （已停用）Google 地圖 App | — | — | — | 2026-10-06 起導航改在車機畫面內進行（OSRM 路線＋Maps SDK 顯示），不再呼叫外部 App |
| Android SpeechRecognizer／TTS | 系統 | 音訊（**可能**經 Google 雲端，見模型清單） | | 依裝置條款 |

視覺端只把數值（事件種類、持續秒數、EAR／MAR、疲勞指數、是否校正完成）POST 到判斷端 `/detect`；**攝影機畫面不離開本機，也不存檔**。判斷端與車機介面之間是區網明文 HTTP（5001 埠），沒有驗證機制，只適用於展示區網。

## 資料集與素材

| 項目 | 來源與用法 | 授權與注意 |
|---|---|---|
| DMD（Driver Monitoring Dataset，Vicomtech） | 抽逐幀特徵（EAR／MAR／姿態）做 3 秒事件模型訓練與評估；用 drowsiness 與 distraction 兩子集 | 研究用途授權，需同意條款；**原始影片與抽出的臉部驗證圖不在 repo**（已停止追蹤） |
| NITYMED／FL3D | 同上；FL3D 官方 train／holdout 切法作跨駕駛考試 | 研究用途；再散布條款由團隊核對 |
| UTA-RLDD（UT Arlington Real-Life Drowsiness Dataset） | 24 位受試者的 KSS 0／5／10 標籤，評估 60 秒 PERCLOS 儀表區分力；KSS 候選模型未部署 | 研究用途；影片抽完特徵後已刪除，只留特徵 CSV（另一個私人 repo） |
| 意圖分類訓練句 | 團隊自寫的繁中口語句（need_rest／fine／question／unclear） | 團隊原創 |
| 警示範本句、安全規則詞表 | 團隊自寫（`brain2/templates.py`、`fatigue_words.py`、`intent_safety.py`） | 團隊原創 |
| 示範影片與截圖 | 團隊成員本人出鏡，自行錄製 | 需取得出鏡成員同意；不使用資料集影像 |
| UI 圖示 | AndroidX 內建素材、程式繪圖 | Apache-2.0 |

## 隊長簽署前要確認的事

1. 三個資料集的使用條款：是否允許用衍生特徵訓練模型並在競賽展示、是否允許把評估數字公開。
2. 現場平板安裝離線中文語音包，否則語音辨識會走雲端，要在簡報誠實標示。
3. Gemini 與 Google Places 的每日配額上限已在 Cloud Console 設定，避免現場被打爆。
4. 展示權利三個勾選欄（競賽／展會／PoC）依上面條款逐項判斷後填入。
