# Driver Monitoring System

> Real-time detection of driver drowsiness, yawning and head-pose inattention using MediaPipe FaceMesh and OpenCV.

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-4.9%2B-green)
![MediaPipe](https://img.shields.io/badge/MediaPipe-0.10.14-orange)
![Tests](https://img.shields.io/badge/tests-pytest-brightgreen)

![Demo](docs/demo.png)

---

## Overview

A CPU-only driver monitoring system that analyses a live camera feed and raises an alert when the driver shows signs of fatigue or inattention. Three independent detectors run in parallel, each debounced by elapsed monotonic time so that behaviour stays consistent when camera FPS changes.

At every launch, a two-second calibration asks the driver to look at the road ahead with eyes naturally open and mouth closed. It derives driver-specific EAR/MAR thresholds and a robust neutral head rotation, compensating for individual facial geometry and fixed camera-mount angle without manual tuning. Each signal must independently provide enough valid samples; otherwise its safe default is retained. Losing the face restarts calibration so incomplete samples are never applied.

| Event | Detection method | Alert |
|-------|-----------------|-------|
| **Drowsiness** | Eye Aspect Ratio remains below threshold for ≥ 0.5 s | Visual banner; 880 Hz beep only with `--audio` (default: silent) |
| **Yawning evidence** | Mouth Aspect Ratio remains above threshold for ≥ 1.2 s | Visual banner; audio after repeated/corroborated yawns |
| **Inattention** | Head pitch, yaw or roll remains beyond threshold for ≥ 1.0 s | Visual banner; 440 Hz beep only with `--audio` (default: silent) |

## Performance

Measured on a standard laptop CPU with no GPU acceleration and no dedicated inference hardware.

| Metric | Result |
|--------|--------|
| Sustained throughput | **23.3 fps** |
| Face detection rate | **88.8%** |
| Facial landmarks tracked | 478 |
| Default detection duration | 0.5 s both-eye, 0.75 s single-eye, 1.2 s mouth, 1.0 s head |
| Model files to download | None |

Running above 20 fps on commodity CPU hardware is the design constraint that matters here: it means the system is deployable on the low-cost embedded hardware realistically found in a vehicle, rather than requiring a discrete GPU.

## Technology Stack

| Component | Library | Version |
|-----------|---------|---------|
| Face mesh and landmarks | `mediapipe` | 0.10.14 |
| Image capture and processing | `opencv-python` | ≥ 4.9.0 |
| Numerical computation | `numpy` | ≥ 1.26.0 |
| Audio alerts | `pygame-ce` | ≥ 2.4.0 |
| Testing | `pytest` | ≥ 8.1.0 |

MediaPipe bundles its own FaceMesh model, so there are no `.dat` weights to download. `dlib`, `imutils` and `scipy` are not required.

## Quick Start

```bash
git clone https://github.com/UbaidurRahman777/Driver-Drowsiness-.git
cd Driver-Drowsiness-

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

pip install -r requirements.txt
python main.py
```

Press `q` to quit. A session summary is printed to the console on exit.

### Intel RealSense RGB and dim-room enhancement

The default `auto` camera backend prefers an attached Intel RealSense device
and uses its RGB sensor only. Infrared, depth and the dot projector are not
started. The RGB sensor uses automatic exposure priority, and dim visible-light
frames receive edge-preserving luminance enhancement plus chroma-noise
reduction before MediaPipe and the obstruction checks process them.

```powershell
.\.venv\Scripts\python.exe main.py --camera-backend realsense
```

The HUD shows `RGB Low-light` while enhancement is active. The default trigger
is median brightness `70` with target brightness `88`. They can be adjusted
without enabling a night or infrared mode:

```powershell
.\.venv\Scripts\python.exe main.py --camera-backend realsense `
  --low-light-threshold 70 --low-light-target 88
```

Use `--no-low-light-enhancement` to compare the unprocessed RGB stream.

### Hybrid AI Agent integration

The monitor sends detection changes to the Agent's `POST /detect` endpoint in
the background, so a slow AI response does not reduce camera FPS. Start the AI
Agent on port 5001 first, then run:

```bash
python main.py --agent-url http://127.0.0.1:5001/detect
```

If the Agent runs on another computer, replace `127.0.0.1` with that computer's
LAN IP. Use `--no-agent` to run vision detection without the integration.

Each request uses this schema:

```json
{
  "signal_type": "drowsiness",
  "detected": true,
  "duration_sec": 4.0
}
```

When multiple detections are active, the reported priority is drowsiness,
inattention, then yawning. A `detected: false` request clears the latest alert.

### Common options

```bash
python main.py --source 1                      # different camera index
python main.py --width 1920 --height 1080      # change resolution
python main.py --ear-thresh 0.22 --mar-thresh 0.55   # adjust sensitivity
python main.py --ear-duration 0.7 --mar-duration 1.0 # adjust alert durations
python main.py --head-pose-duration 1.0              # head deviation duration
python main.py --audio                         # enable local beeps (default: off; the HMI is the voice)
python main.py --no-ml                         # disable the ML classifier, thresholds only
python main.py --log-level DEBUG               # verbose logging
```

## ML 駕駛狀態分類器（2026-10-02）

### 一句話版本（2026-10-02 路二更新）

**模型＝疲勞指數儀表，規則＝警示。** 比喻：門檻規則是車上的「警報器」（EAR／MAR／頭姿加計時，決定要不要響、`signal_type`、`detected`、`duration_sec`），ML 模型是儀表板上的「指針」（只給 0～100 的 `fatigue_index` 與 `confidence`，不決定警報）。

模型是**視窗統計量 + 每人清醒基準 + 邏輯迴歸（logistic regression）**：把最近 90 幀（約 3 秒，每 8 幀重算）壓成 10 個統計量（PERCLOS、閉眼事件數／分鐘、平均／最長閉眼秒數、EAR 平均／標準差、嘴張大比例、pitch／yaw／roll 標準差），標準化後做線性組合再過 sigmoid，`fatigue_index = round(100 × P(drowsiness))`，`confidence = max(P)`。上車端只用 numpy（係數存在純 JSON `models/fatigue_stats_lr.json`），不需要 sklearn／torch。特徵程式在 `src/detectors/window_stats.py`，訓練與上車共用同一份。

**目前即時系統會載入 `models/fatigue_stats_lr.json`**（若存在）。找不到時退回原本的 1D-CNN bundle（`models/fatigue_cnn.pt`＋`.json`，目前沒有）；兩個都沒有就只剩規則，儀表兩鍵不送。啟動 log 會寫 `ML gauge: on` 或 `ML gauge: off（原因）`。

### 路二訓練結果（如實記錄，沒有調參）

- 資料：`ml/data/features_full`（UTA-RLDD 全長，8 人 × normal／drowsiness，30013 個可信視窗）。每人基準取該人 normal 段 CSV 的 `open_eye_ear`／`closed_mouth_mar`（就是上車 StartupCalibrator 的 80／20 百分位輸出），**兩段影片都用 normal 段那組值**，與上車一致。
- 準確率數字：見 `ml/reports/stats_lr_model.md`（部署時自動重產；舊的 10/02 數字已移除，不要再引用）。
- 解讀：它是「參考用的儀表」，不是可獨立決定警報的判決器，所以警報仍由規則負責。完整報告（每人表、混淆矩陣、係數；訓練時自動產生）：`ml/reports/stats_lr_model.md`。
- 重訓指令（路三起已改成多資料集，見下節）：`python -m ml.train_stats_lr --sources uta --out models/`（只用 UTA）

### 路三：多資料集、三類（normal／drowsiness／yawning）、乾淨標籤（2026-10-02）

**為什麼做**：UTA 一段 10 分鐘只有一個標籤（答案卷跟畫面對不上），這是準確率停在 0.70 附近的天花板；所以加入「標籤跟畫面對得上」的資料。上車模型仍是 LR 的純 JSON，只是類別擴成三類（N 類 softmax；`fatigue_index = round(100 × (P(drowsiness) + 0.5 × P(yawning)))`，`confidence = max P`，`label = argmax`）。舊的兩類模型檔仍可載入（sigmoid 路徑）。

資料來源與標籤規則（程式：`ml/multi_dataset.py`、`ml/dmd_annotations.py`）：

| 來源 | 資料夾（`ml/data/`） | 標籤 | 基準（校正值） |
|---|---|---|---|
| UTA-RLDD | `features_full/<人>/{0,10}` | 整段：0→normal、10→drowsiness | 該人 normal 段 |
| NITYMED（舊，`nitymed`，不預設） | `features_nitymed/n_<片>/` | 整片（有 FL3D 逐幀標籤就不用整片標籤，後者雜訊大；與 `nitymed_fl3d` 互斥，同時指定會報錯）：檔名前綴 drowsiness／yawning，一支片＝一個 group；yawning 片只保留「視窗內 `mar_norm` >= 2.5 累計 >= 15 幀」的視窗，其餘丟棄（不改標 normal） | 該片自己的；仍是預設 0.30／0.24 就跳過 |
| NITYMED＋FL3D（`nitymed_fl3d`，**預設**） | 同上 `features_nitymed/n_<片>/` 的 CSV＋`~/Downloads/FL3D/classification_frames/annotations_all.json`（`--fl3d-annotations` 可改） | 逐幀（2026-10-02 路五）：視窗內 yawning 幀 >= 15 → yawning；否則 microsleep 最長連續 >= 15 → drowsiness；否則有標籤幀中 alert >= 50% 且無 microsleep／yawning → normal；其餘（標籤太少或混雜）跳過並計數。眨眼幀 FL3D 已移除＝無標籤。FL3D 幀號 >= CSV 列數的忽略；最大幀號 > 列數+10（標籤跑到影片外）警告並跳過該片；標籤提早結束沒關係（尾段無標籤）。另有資料驅動的對齊檢查：>= 30 個 microsleep 幀（eye_available==1）時，其左右眼平均 EAR 中位數 / alert 幀的 <= 0.6，否則 >= 30 個 yawning 幀時 MAR 中位數 / max(alert 的 MAR 中位數, 0.02) >= 2.0；不符就跳過並列在報告，兩者幀數都不足則保留並註記「未驗證」。group＝`nitymed_fl3d:<片>`（駕駛身分未公開，同一人可能跨影片，分組 CV 偏樂觀） | 該片自己的 |
| YawDD | `features_yawdd/y_<號>/` | 整片：檔名前綴 normal／yawning | 該人第一支有校正的 normal 片；沒有就用該片自己的 |
| DMD | `features_dmd/<受試者>/` + `~/Downloads/staged/dmd/<受試者>/<stem>.json`（OpenLABEL 逐幀標註） | 逐幀 -> 視窗：視窗內 yawning 幀 >= 15 → yawning；否則 `eyes_state/close` 最長連續 >= 15 幀 → drowsiness；否則 normal | 該片自己的 |

- 視窗 90 幀／stride 8、30 fps、跳前 65 幀、濾不可信視窗（與路二相同）。DMD 標註用原始幀號，視窗化時走重取樣的時間軸對回去。
- 抽特徵還在補資料時，缺的資料夾、沒有 `.json` sidecar（還在寫入）的檔案會自動跳過並記在報告裡；**訓練指令可隨時重跑**：
  `python -m ml.train_stats_lr --sources uta,nitymed_fl3d,dmd,dmd_distraction --out models/`（預設就是這四個；舊整片標籤 nitymed、yawdd 要明確指定；約 2～4 分鐘）。**預設只寫暫存檔 `models/fatigue_stats_lr.candidate.json`，不會動線上載入的 `fatigue_stats_lr.json`；確定要上車才加 `--deploy`。**
- 資料集不平衡（UTA 佔 96% 視窗）：每個視窗的樣本權重＝類別權重（等價 balanced）× (1/該資料集視窗數)^p，平均縮放為 1；`--dataset-weight-power p`（預設 0.5＝開根號，1＝各資料集總權重相等，0＝關閉），每折訓練與最終擬合都套用（LR、GBT 相同；各資料集的視窗數與有效權重寫在報告）。
- 評估：GroupKFold（group＝人／片，不會同一人同時在訓練與測試），LR（multinomial）與 HistGradientBoosting（depth 3、lr 0.05、200 iter）都跑；報告另有「DMD-only evaluation」（最終模型在 DMD 視窗上的訓練內成績）；報全部、每個資料集、DMD 乾淨標籤子集、UTA 專用 LOSO 的 balanced accuracy／macro-F1。2026-10-02（路五）另報：FL3D holdout（只用 FL3D 官方 train 片訓練、測官方 holdout 片，跨駕駛；實際支數從資料算）與「乾淨標籤合併子集」dmd＋nitymed_fl3d 的分組 CV（LR／GBT，簡報主數字）；FL3D 標註檔路徑用 `--fl3d-annotations` 指定（預設 `~/Downloads/FL3D/classification_frames/annotations_all.json`，holdout 名單讀同資料夾的 `annotations_holdout.json`）。**部署仍是 LR JSON**；只有 DMD 子集 >= 3 位受試者、>= 2 類、且 GBT 贏 >= 5 分才另存 `models/fatigue_stats_gbt.joblib` 並在報告建議（上車載入順序不改）。
- 數字：見 `ml/reports/stats_lr_model.md`（部署時自動重產）。
- 列出 DMD 標註裡所有 action type：`python -m ml.dmd_annotations ~/Downloads/staged/dmd`

下面「訓練結果」是更早的 1D-CNN 實驗，保留作歷史紀錄。

### 路四：第四類「分心 inattention」（2026-10-02新增）

**為什麼做**：疲勞之外，駕駛視線離開路面也要有指示。類別變成 `normal／drowsiness／yawning／inattention`（程式一律由 classes 清單驅動）。資料來自 DMD distraction 子集：`ml/data/features_dmd_distraction/<受試者>/normal_<stem>.csv`（`normal_` 只是抽特徵工具的佔位前綴，不是標籤）＋ `~/Downloads/staged/dmd_distraction/<受試者>/<stem>.json` 的逐幀標註。

- 視窗標籤（`window_label(..., mode="distraction")`，由 loader 明確指定模式）：視窗內 `gaze_on_road/not_looking_road` 幀數 >= 15 -> `inattention`，否則 `normal`。這個子集沒有閉眼／哈欠標註、受試者清醒；視線在路上的 phonecall／drinking 也算 normal（特徵只看臉，看不到手機）。drowsiness 子集永遠不產生 inattention（低頭＝打瞌睡）。
- 來源名 `dmd_distraction`（`--sources` 預設含它，資料夾不存在就跳過）；group＝受試者（s1／s2／s3 同組，不會分進不同折）；基準＝該 session 自己的校正值，沒校正就跳過並列在報告。
- 上車：`fatigue_index = round(100 × (P(drowsiness) + 0.5 × P(yawning)))` 不變（inattention 不算疲勞）；`confidence = max P`、`label = argmax`。舊的兩類／三類模型檔仍可載入。
- 報告新增：`dmd_distraction` 子集數字、inattention 的 precision／recall、每個 `driver_action` 被分到哪一類的幀數表；DMD-only 評估涵蓋 drowsiness 與 distraction 兩個 DMD 子集。樣本權重規則不變，`dmd_distraction` 算獨立資料集。
- 標註根目錄可用 `--distraction-annotations` 指定。

### 訓練結果（如實記錄；2026-10-02 最終審查修正後重訓）

- 資料：UTA-RLDD 8 位受試者，只有 normal／drowsiness 兩類；**照人切分**（train 4 人、val 2 人、test 2 人。這就像考試不能用看過的考古題：測試集的人，模型訓練時完全沒見過）。訓練前濾掉「不可信視窗」（即時路徑遇到這種視窗會退回門檻路徑），剩 7527 個視窗。
- **標題數字只算資料裡有的類別**（normal、drowsiness 兩類 macro-F1；舊版「四類平均」會把沒資料的 yawning／inattention 算 0 分，且兩類與四類不能互比，所以只當附註）。v1 測試集（受試者 53、54）：模型 **0.358** vs baseline（門檻＋計時，已改成與即時路徑一致）**0.372**。
- 只看可信視窗：balanced accuracy 模型 0.441 vs baseline 0.473（隨機猜約 0.5）；drowsy recall 模型 0.708 vs baseline 0.000。模型的 drowsy recall 高是因為它幾乎都猜 drowsiness（normal recall 僅 0.174）。
- 結論：模型沒有贏過 baseline，**不上線**。主因是只有 4 人訓練而過擬合（overfitting），且「每段影片一個標籤＋每段影片各自校正」讓模型記住的是「這段影片的校正偏移」而不是疲勞本身。要上線至少需要：自錄影片（含哈欠／分心）、更多受試者、或改用視窗統計特徵加簡單分類器重做。
- 第一版（v0）舊算法數字：模型準確率 35.1%、macro-F1 0.348；baseline 準確率 66.8%、macro-F1 0.337（四類平均、缺類算 0，僅供對照）。
- 完整報告：`ml/reports/fatigue_eval.md`；模型與說明：`models/experiments/`（內有 `README.md`，v0、v1 兩列）。

### 安全網（safety net）

ML 路徑已完整接線，但有硬性保底：下列任何情況都**自動退回門檻路徑**，並且同一原因 60 秒內不重印 log，不會洗版：

1. 模型檔缺失或無法載入；
2. 模型 meta（`.json`）與程式常數不符（欄位、類別、視窗長度）；
3. 目前視窗不可信（臉遺失、品質閘門未通過等）；
4. 視窗的真實時間跨度不在 2.4～3.9 秒（相機 fps 與訓練的 30 fps 差太多）；
5. 推論（inference）過程發生錯誤。

這就像控制器的 fail-safe：感測器或模型有問題，就切回已驗證過的老控制器。

### 試用 1D-CNN 模型（只有沒有 `fatigue_stats_lr.json` 時才會被載入）

把模型複製成 `models/fatigue_cnn.pt` 與 `models/fatigue_cnn.json`（兩個檔要成對），重新啟動即可。meta 不符時安全網會自動退回門檻路徑。想強制只用門檻路徑，加 `--no-ml`。

### 資料流程：錄影 → 抽特徵 → 訓練 → 報告

在 `brain1/` 目錄、啟用 `.venv` 後，一步一步執行：

```bash
# 1. 錄影：自己錄一段 60 秒，--label 是這段影片的標籤
python -m ml.record_clip --person <名> --label <normal|drowsiness|yawning|inattention> --seconds 60

# 2. 抽特徵：把影片轉成逐幀特徵（--label-from filename 用檔名當標籤，uta 用 UTA-RLDD 的命名規則）
python -m ml.extract_features --input <dir> --output ml/data/features --label-from filename|uta [--max-seconds 150]

# 3.（上線用）統計量+LR：python -m ml.train_stats_lr --sources uta,nitymed,yawdd,dmd --out models/
#    （CNN 實驗用）訓練：照人切分、訓練 1D-CNN，並與門檻 baseline 比較，產出報告
python -m ml.train_fatigue --features ml/data/features --epochs 30 --out models/experiments   # 先放實驗區，贏過 baseline 才複製到 models/
```

2026-10-03修正（路六A fix1）：特徵 CSV 現在是 18 欄，比原本多 `blink_left`／`blink_right`（MediaPipe blendshape 的 eyeBlinkLeft／Right，0=睜 1=閉）。這兩欄只寫進 CSV 供離線驗證，**不在上車的 9 欄特徵契約裡**（`FEATURE_COLUMNS` 沒變）；舊的 16 欄 CSV 讀取時自動補 NaN。若環境的 mediapipe 太舊不支援 blendshape 輸出，即時系統會記警告並照常運作，blink 欄就全是 NaN。驗證實驗腳本：`python -m ml.experiment_blendshape`，用與訓練完全相同的視窗比較「原 EAR／只用 blink／兩者並用」的留一人交叉驗證，報告寫到 `ml/reports/blendshape_experiment.md`。

第 4 步是看報告：`ml/reports/fatigue_eval.md`（混淆矩陣與 baseline 對照）。訓練出來的模型要自己判斷是否贏過 baseline，贏了才依上一節複製到 `models/fatigue_cnn.*`。

### 訓練前驗證（2026-10-03新增（路八））

比喻：進料檢驗站。訓練前先把每筆錄影逐項檢查一遍，全部通過才准訓練；起因是 DMD 同一人 s5 有兩段錄影，json 與 mp4 被 staging 配錯，卻被誤判成「感測器問題」。

```bash
# 1. 驗證（含 contact sheet；--no-sheets 只跑檢查，快很多）
python -m ml.validate_dataset --sources dmd,dmd_distraction,nitymed_fl3d,uta --out ml/reports/dataset_validation.md
# 輸出：dataset_validation.md（總表＋FAIL／WARN 清單＋統計）、dataset_validation.json（訓練閘門讀它）、ml/reports/validation_sheets/<來源>/<錄影>.png

# 2. 訓練：自動讀 dataset_validation.json
python -m ml.train_stats_lr --out models/
```

每筆錄影十項，每項 PASS／WARN／FAIL（附理由）：pairing（CSV sidecar、staged mp4、標註三者是同一段錄影；DMD 用標註自己的 `uri` 對 mp4 實體檔名，並檢查原始資料夾一對一）、frames（標註幀數 vs CSV 列數差 <=10；cv2 影片幀數）、frame_alignment（FL3D：`frame<N>.jpg` 對影片第 N±30 幀，0 位移相似度 >=0.95 且最佳位移在 ±1 內）、source_identity（用同一條 MediaPipe 路徑重算 EAR／MAR 與 CSV 比對，容差 1e-3）、label_vs_measure（標示閉眼／哈欠的幀量測是否吻合）、reference（整片基準合理、開頭 2 秒校正有沒有「開頭即事件」）、availability（可用率、fps、長度）、labels（各類視窗數、標籤變化點附近比例）、integrity（sidecar、group key、holdout 洩漏、CSV 內容 sha256 與 mp4 重複、欄數混用）、visual（contact sheet，頂端印影片／標註／幀數來源）。

**label_vs_measure 與 availability 最差只到 WARN**（量測品質不是結構錯誤；自動排除會把難樣本事後剔掉），需要排除請寫進人工裁定檔 `ml/reports/validation_review.json`（`[{file, decision: keep|exclude, reason, who, date}]`；keep 不能覆蓋結構性 FAIL）。

訓練閘門的行為（`ml/validation_gate.py`）：
- 找不到驗證 json、訓練來源下的 CSV 內容（以 sha256 計）與驗證時不同（新增／刪除／改內容；改名不影響）、驗證沒涵蓋訓練的來源、或任一輸入（標註、mp4 連結、sidecar、FL3D 影像資料夾、`train_stats_lr.py`／`windowing.py`／`multi_dataset.py`／驗證相關程式碼）比驗證結果新 -> **拒絕訓練**並提示先跑驗證；
- `ml.extract_features` 還在寫入訓練來源資料夾時，驗證與訓練都拒絕；
- 排除只來自「驗證的結構性 FAIL」與「人工裁定 exclude」（以 sha256 為鍵），並列在 `stats_lr_model.md`；其餘 WARN 照常訓練並列出。模型 JSON 的 `meta` 記錄驗證檔 sha256、是否跳過驗證、人工裁定檔 sha256、排除清單；
- FL3D 官方 holdout 5 支全部評估並附以影片為單位的 group bootstrap 90% 區間；
- `--validation <路徑>` 指定別份驗證結果；`--skip-validation` 強制訓練（報告標「未驗證」，且不能與 `--deploy` 同用）。

新的特徵抽取會在 sidecar 寫入影片實體路徑、大小、sha256 與抽取器指紋（`extractor_fingerprint`）。

### 基準（個人清醒值）模式 `--reference`（2026-10-03，路九）

| 模式 | 做法 | 上車可得 |
|---|---|---|
| `awake2s`（**預設、主評估**） | 用逐幀標註往後找第一段「連續 >= 2 秒清醒、且該 2 秒內眼／嘴可信幀各 >= 15」的區間，取其前 2 秒可信幀的 EAR 第 80／MAR 第 20 百分位（算法同 StartupCalibrator） | 是（假設校正時駕駛清醒） |
| `whole` | 整片可信幀的 80／20 百分位 | **否**（用到整片含事件段的資訊，只當資料清理後的上限對照） |
| `first2s` | CSV 開頭 2 秒校正值（舊行為；短片從事件中間開始時基準會被污染） | 是 |

- 清醒的定義：DMD＝`eyes_state/open` 且沒有 close、沒有任何 `yawning/*`；FL3D＝`alert`（眨眼幀被移除造成的 <= 15 幀未標縫隙補成清醒）；UTA／整片標籤的 normal 片＝開頭 2 秒；distraction 子集＝全部幀。標註幀號與 CSV 列的對應和逐幀標籤是同一套（列號＋暖機 5 幀）。2 秒以時間計（FL3D 25 fps＝50 幀）。
- 整支找不到合格清醒段的片：**排除並列在報告**（理由「無清醒校正段」）。主數字只涵蓋這個「可校正集」，報告有選擇偏差說明與「全部組（first2s 後備，僅評估）」敏感度列。
- 訓練預設跑 `awake2s` 並自動並列三種模式；`--no-compare` 關閉並列與附錄（guard-band、事件級、上車路徑檢查）。

### 訓練／部署流程（驗證閘門）

```bash
# 1. 驗證：產生 ml/reports/dataset_validation.json（程式或資料有改就必須重跑）
python -m ml.validate_dataset --sources dmd,dmd_distraction,nitymed_fl3d,uta
# 2. 訓練（先過閘門；預設只寫候選檔 models/fatigue_stats_lr.candidate.json 與候選報告）
python -m ml.train_stats_lr --sources nitymed_fl3d,dmd --dataset-weight-power 1.0 --reference awake2s --out models --report ml/reports/stats_lr_model.candidate.md
# 3. 獨立審查候選模型與報告（review）
# 4. commit 程式碼、重新驗證、在乾淨工作樹重訓並部署：
python -m ml.train_stats_lr --sources nitymed_fl3d,dmd --dataset-weight-power 1.0 --reference awake2s --out models --deploy
```

- 模型 JSON 的 `meta`：驗證檔 sha256、人工裁定檔 sha256、reference 模式、來源、排除清單（含無清醒段排除）、`git_head`、`git_dirty`、`code_diff_sha256`（`git diff HEAD -- ml src` 的 hash）、`training_files_sha256`（實際訓練 CSV 的「相對路徑:sha256」清單 hash）。
- `--deploy` 在 `git_dirty`（ml／src 有未 commit 修改或未追蹤新檔）時拒絕；不能與 `--skip-validation` 同用；部署時會用這次訓練重產正式報告 `ml/reports/stats_lr_model.md`（不是候選報告）。
- **回退指令格式**（部署前先備份，並把指令寫進 ledger）：
  ```bash
  cp models/fatigue_stats_lr.json models/fatigue_stats_lr.backup-<日期>.json     # 部署前備份
  git checkout <上一個部署 commit> -- models/fatigue_stats_lr.json ml/reports/stats_lr_model.md   # 回退（或把備份 cp 回去）
  ```

換了資料、重抽特徵或修了 staging 之後，一定要重跑驗證，再訓練。

### 與 AI Agent 的 `/detect` 介面變化

- 儀表模型有有效預測時，`POST /detect` 除了原本由規則決定的 `signal_type`、`detected`、`duration_sec`，還會多送 `confidence` 與 `fatigue_index`；模型不可用／暖機中時只有原本三個鍵。
- 重送規則（A-1，2026-10-02 最終審查 C-1 修正）：drowsiness／inattention 持續偵測中每經過一個整數秒重送一次；**yawning 一次哈欠只送一次**（大腦② 的哈欠嚴重度是「15 分鐘內幾次」，重送會被算成多次）。
- 本機嗶聲預設關閉（A-2），聲音由 HMI 負責；要開用 `--audio`。

### 旗標整理

| 旗標 | 作用 |
|------|------|
| `--audio` | 開啟本機嗶聲（預設關閉） |
| `--no-ml` | 停用 ML 分類器，只走門檻路徑 |
| `--no-agent` | 不送資料給 AI Agent |

## How It Works

### Eye Aspect Ratio (EAR)

```
       p2    p3
p1  •——•——•——•  • p4
       p6    p5

EAR = (‖p2−p6‖ + ‖p3−p5‖) / (2 × ‖p1−p4‖)
```

EAR approaches 0 as the eye closes, ranging roughly from 0.20 (closed) to 0.40 (open). The 0.25 threshold sits below the resting open-eye value for most subjects, while a time-based duration gate distinguishes sustained closure from an ordinary blink independently of camera FPS.

### Mouth Aspect Ratio (MAR)

```
MAR = ‖top−bottom‖ / ‖left−right‖
```

A MAR above 0.60 indicates a mouth opening consistent with a yawn. It must persist for 1.2 seconds, and an isolated yawn is treated as supporting evidence rather than an audible fatigue verdict. Audio is emitted when a yawn coincides with eye-closure fatigue or repeats within the evidence window.

### Head Pose Estimation

Six stable facial landmarks are matched against a canonical 3-D face model using `cv2.solvePnP` (Perspective-n-Point). The resulting rotation vector is decomposed into pitch (nod), yaw (turn) and roll (tilt) in degrees. The yaw threshold is set wider than pitch and roll at ±30° because normal mirror and shoulder checks involve lateral head movement that should not be flagged.

OpenCV can represent a frontal face with pitch near ±180° because the canonical face model and image Y axes point in opposite directions. The detector normalizes this equivalent representation back near 0° before applying alert thresholds.

## Configuration

All defaults live in [`config/settings.py`](config/settings.py) as typed dataclasses. Edit that file to change behaviour permanently without touching detection logic.

| Setting | Default | Description |
|---------|---------|-------------|
| `ear_threshold` | `0.25` | EAR below this counts as eye closed |
| `ear_duration_seconds` | `0.5` | Seconds of eye closure before alert |
| `max_ear_pitch_deviation` | `25.0°` | Pause EAR when steep head pitch distorts the eyelids |
| `mar_threshold` | `0.60` | MAR above this counts as mouth open |
| `mar_duration_seconds` | `1.2` | Seconds of mouth opening before yawn evidence |
| `pitch_threshold` | `20.0°` | Head nod limit |
| `yaw_threshold` | `30.0°` | Head turn limit |
| `roll_threshold` | `20.0°` | Head tilt limit |
| `head_pose_duration_seconds` | `1.0` | Continuous seconds outside head-pose limits before alert |
| `head_pose_recovery_seconds` | `0.5` | Continuous normal time before clearing a head alert |
| `head_pose_hysteresis_degrees` | `5.0°` | Extra margin that prevents threshold flicker |
| `min_face_width_ratio` | `0.08` | Minimum face width for dashboard-camera framing |
| `min_face_height_ratio` | `0.13` | Minimum face height for reliable landmarks |
| `min_hand_face_area_ratio` | `0.04` | Reject implausibly small hand detections near glasses/eyes |
| `cooldown_seconds` | `2.0` | Minimum gap between same-type audio alerts |

Startup calibration defaults live in `CalibrationConfig`: 2 seconds and at least 15 independently valid samples per calibrated signal. Left and right eyes receive separate thresholds. The open-eye baseline uses the 80th EAR percentile to reject ordinary blinks; the closed-mouth baseline uses the 20th MAR percentile to reject brief mouth movement. The neutral camera rotation uses a geodesic medoid and MAD outlier rejection before averaging. Safe bounds prevent implausible thresholds. A short quality gap is tolerated, while a sustained gap clears stale evidence. If a hand covers the mouth, yawning is paused and the independently calibrated upper-face pose estimator is used; its smoothing and alert timer are isolated from full-face pose state.

## Project Structure

```
├── main.py                        # CLI entry point
├── requirements.txt
├── config/
│   └── settings.py                # All thresholds and app config (dataclasses)
├── src/
│   ├── detectors/
│   │   ├── duration_gate.py       # FPS-independent temporal debounce
│   │   ├── smoothing.py           # Scalar and wrapped-angle EMA filters
│   │   ├── eye_detector.py        # EAR-based drowsiness detection
│   │   ├── mouth_detector.py      # MAR-based yawn detection
│   │   ├── head_pose_detector.py  # 3-DOF head pose via solvePnP
│   │   ├── fatigue_features.py    # Per-frame feature definition (shared by training and live)
│   │   ├── fatigue_model.py       # 1D-CNN definition, save/load
│   │   └── fatigue_classifier.py  # Live sliding-window inference + safety net
│   ├── alerts/
│   │   └── alert_manager.py       # Audio beep and cooldown management
│   ├── monitoring/
│   │   ├── startup_calibrator.py  # Driver and camera-mount calibration
│   │   ├── driver_face_tracker.py # Locking and driver-change detection
│   │   ├── fatigue_fusion.py      # Repeated/corroborated yawn evidence
│   │   ├── detection_quality.py   # Visibility, lighting, blur and size checks
│   │   ├── hand_occlusion.py       # Hand/face overlap and regional degradation
│   │   ├── eye_visibility.py       # RGB sunglasses/glare confidence gating
│   │   └── driver_monitor.py      # Orchestrator and session statistics
│   ├── utils/
│   │   ├── camera.py              # cv2.VideoCapture abstraction
│   │   └── drawing.py             # HUD and overlay rendering
├── ml/                            # Fatigue classifier data pipeline
│   ├── record_clip.py             # Record one-label training clips
│   ├── extract_features.py        # Video -> per-frame feature CSV
│   ├── windowing.py               # Resampling, windows, threshold baseline
│   ├── dataset.py                 # CSV -> windows, split by person
│   ├── train_stats_lr.py          # Train stats+LR gauge model -> models/fatigue_stats_lr.json
│   ├── train_fatigue.py           # Train 1D-CNN, compare with baseline, write report
│   ├── data/                      # Feature CSVs (raw videos not tracked)
│   └── reports/                   # Evaluation reports
├── models/
│   ├── face_landmarker.task ...   # MediaPipe models
│   └── experiments/               # Trained fatigue models that are NOT loaded live
├── logs/                          # Auto-generated rotating log files
└── tests/
    └── test_detectors.py          # Unit tests for EAR and MAR geometry
```

## Tests

```bash
python -m pytest tests/ -v
```

160 unit tests (the original suite plus tests added by the fatigue-classifier and stats-LR gauge work) cover EAR/MAR geometry, FPS-independent timing, stale-state reset, per-eye thresholds, driver locking, fatigue fusion, smoothing, hysteresis, eye visibility, hand occlusion, full/upper-face pose, calibration and AI Agent payload delivery.

## Design Notes

The system was developed as an MSc dissertation project. It replaces the widely-copied `dlib` + `imutils` pipeline from around 2017 with a MediaPipe-based architecture:

- **478 landmarks instead of 68**, giving finer eye and mouth contours and better behaviour under head rotation and partial occlusion.
- **No external model files**, removing the `shape_predictor_68_face_landmarks.dat` download and the `dlib` build step that makes the original difficult to install.
- **FPS-independent duration debounce**, so alert timing remains stable across different cameras and processing loads.
- **EMA smoothing and asymmetric hysteresis**, so one noisy measurement cannot flicker an alert on and off.
- **Detection-quality gating**, which pauses event timers for a missing, clipped, dark, blurred, too-small or geometrically unstable face instead of calling it driver distraction.
- **Regional hand-occlusion degradation**: a covered eye outline is hidden, one visible eye can continue EAR detection, while covered mouth and head-pose functions pause independently. Large palms remain valid even when the detected wrist lies inside a Face Mesh box distorted by the obstruction.
- **Occlusion-tolerant upper-face head direction** uses calibrated forehead, eyebrow, eye-corner, temple and nose-bridge geometry; temporary mouth/chin coverage pauses yawning without removing the direction arrow.
- **Conservative sunglasses/glare handling** pauses EAR when an RGB image contains insufficient eye evidence, while keeping trustworthy head-pose and mouth functions active.
- **Unknown face-obstruction gating** compares lower-face chroma with an adaptive forehead reference, excludes confirmed hand pixels, and prevents masks or other non-hand coverings from being calibrated as a visible nose and mouth.
- **Modular, type-annotated codebase** with detection logic separated from rendering, alerting and capture, so thresholds and detectors can be unit-tested without a camera.

### Limitations and further work

Honest scope, since this is a prototype rather than a production system:

- Threshold calibration is automatic, but strong reflections, sunglasses and changing illumination can still reduce landmark accuracy.
- Evaluation was carried out under indoor lighting on a limited set of subjects. Performance under low light, direct sunlight and infrared illumination is untested.
- Missing or unreliable face frames intentionally pause classification. They are shown as an observation-quality state and are not silently interpreted as normal or distracted behaviour.
- No integration with vehicle CAN data, which in a real deployment would provide corroborating signals such as steering variance and lane position.

Assessed informally against the driver monitoring expectations set out in ISO 21448 (SOTIF) and the Euro NCAP assessment protocols.

## Author

**Syed Muhammad Ubaid ur Rahman**
MSc Computing, University of Roehampton, 2026
[github.com/UbaidurRahman777](https://github.com/UbaidurRahman777)

## Licence

MIT — see [LICENSE](LICENSE).
