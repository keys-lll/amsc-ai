# 計畫 3／4：大腦① 駕駛狀態時序分類器（ML 元件一）實作計畫

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 讓大腦①從「單一門檻＋計時」升級為「自訓練的時序分類器（1D-CNN）看最近 3 秒的特徵曲線，輸出四類機率、信心、疲勞指數」，並保留門檻路徑當安全網；同時修 A-1（重送門檻寫死 3 秒）與 A-2（嗶聲預設關）。

**Architecture:** 不新增影像處理。每幀把現有偵測器算好的 6 個數字（左右 EAR、MAR、pitch/yaw/roll）加 3 個「可信旗標」組成 `FrameFeatures`，一條路給新模組 `FatigueClassifier`（滑動視窗 90 幀、每 8 幀推論一次），另一條路（離線）寫成 CSV 當訓練資料。離線抽特徵**重用 `DriverMonitor` 本體**：加 `headless`（不開視窗、影片讀完就停）、`clock`（用影片時間而不是牆鐘，讓校正與計時在離線時一致）、`feature_sink`（每幀回呼）三個注入點，不另寫一套管線。訓練用 PyTorch（CPU），切分**照人**，和「門檻＋計時」baseline 在同一批視窗上比較。

**Tech Stack:** 大腦①獨立 venv `brain1/.venv`（Python、numpy 2.5.3、opencv 5.0.0、mediapipe 0.10.30、pytest）。**本計畫新增 `torch`（CPU）與 `scikit-learn`（只用於評估指標與切分）。** 大腦① 是**獨立 git repo**（`brain1/`，遠端 `Yu3632/driver-monitoring-system`），commit 在它自己的分支上。

**Spec:** `docs/superpowers/specs/2026-10-01-hybrid-ai-optimization-design.md` §2.1（元件一）、§2.2（`/detect` 新欄位）、§2.3 A-1／A-2、§12、§13 元件一產出清單。

**資料前置（負責人負責，計畫可以先做到 T5，T6 等資料）：**
- UTA-RLDD fold 5（Kaggle `mathiasviborg/uta-rldd-fold5`）先下載 6 位受試者到 `~/Downloads/UTA-RLDD/<受試者編號>/` 內，每位三支影片，檔名開頭 `0`＝清醒、`5`＝微睏、`10`＝很睏（原資料集慣例；T2 的標籤函式會以檔名第一段數字對應）。
- 自錄影片：用 T2 的 `record_clip.py`，每人每種狀態（normal／drowsiness／yawning／inattention）各 1～2 分鐘，存 `brain1/ml/data/raw/<人名>/<狀態>_<序號>.mp4`。
- 硬碟只剩 23 GB：影片抽完特徵（CSV 很小）就可以 `trash` 掉。

## Global Constraints

- 大腦①工作目錄：`/Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1`；測試指令：`.venv/bin/python -m pytest tests/ -q`（在 brain1 內執行，`PYTHONPATH` 不用設，既有測試已用 `from src...`）。
- 既有測試基線：執行計畫前先跑一次並記錄數量；判準「沒有新的失敗、新測試全綠」。
- **git 在 `brain1/` 這個 repo 操作，不是外層 repo。** 開工前控制者建立分支 `plan3-fatigue-classifier`，並把**既有未 commit 的 Tasks API 轉接器修改**（`requirements.txt`、`src/monitoring/driver_monitor.py`、`models/*.task`）先 commit 成一個「基線」commit（訊息 `chore: MediaPipe Tasks API adapter (pre-existing local change)`），之後各任務的審查包才會乾淨。**`models/*.task`（11 MB）要 commit**，不然別台機器跑不起來；之後產生的 `models/fatigue_cnn.pt`（預期 < 1 MB）也 commit。
- 實作者不 stage、不 commit；控制者審查通過後 commit（分支上、不 push、不碰 main）。commit 訊息結尾固定加：
  ```
  Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01PxHmZhmhgKpjuSHwnS6vFw
  ```
- 刪檔一律 `trash`。
- 新增程式碼註解用繁體中文、寫「為什麼」，並標「2026-10-02新增（設計文件§2.1）」等；既有英文註解不必翻譯。
- 特徵欄位順序**固定且唯一定義在 `src/detectors/fatigue_features.py` 的 `FEATURE_COLUMNS`**，訓練與推論都 import 它，不得各寫一份。
- 視窗 `WINDOW_FRAMES = 90`、`STRIDE_FRAMES = 8`、`TARGET_FPS = 30`、類別順序 `CLASSES = ("normal", "drowsiness", "yawning", "inattention")`，同樣只定義在 `fatigue_features.py`。
- 模型路徑 `brain1/models/fatigue_cnn.pt`（state_dict）＋ `brain1/models/fatigue_cnn.json`（meta：欄位、類別、正規化均值/標準差、視窗、訓練時間、驗證成績）。
- **安全網是硬規則**：模型檔缺、載入或推論例外、輸出含 NaN、或視窗內任一可信旗標為 0 的幀超過 30% → 該視窗退回門檻路徑；日誌在「切換路徑」時各印一次（不是每幀印）。
- 不改大腦②（`/detect` 已在計畫 1 接受 `confidence`、`fatigue_index`）。
- 編輯錨點用引用原文，不用行號。

## 檔案結構

| 動作 | 檔案 | 責任 |
|---|---|---|
| 修改 | `requirements.txt` | 加 torch、scikit-learn |
| 新增 | `src/detectors/fatigue_features.py` | `FrameFeatures`、`FEATURE_COLUMNS`、常數、`features_from_results()` |
| 新增 | `src/detectors/fatigue_model.py` | PyTorch 1D-CNN 定義（訓練與推論共用） |
| 新增 | `src/detectors/fatigue_classifier.py` | 滑動視窗推論＋安全網 |
| 修改 | `src/monitoring/driver_monitor.py` | 注入 `headless/clock/feature_sink`；每幀產生 `FrameFeatures`；用分類器組 payload |
| 修改 | `src/integrations/ai_agent_client.py` | A-1 重送規則；payload 多兩欄；`build_detection_payload_from_prediction` |
| 修改 | `config/settings.py`、`main.py` | `--no-ml`、`--audio`（A-2 預設關音） |
| 新增 | `ml/__init__.py`、`ml/windowing.py` | 重取樣到 30 fps、切視窗、baseline 規則（純函式） |
| 新增 | `ml/extract_features.py` | 影片 → 每幀特徵 CSV（headless DriverMonitor） |
| 新增 | `ml/record_clip.py` | 自錄影片小工具 |
| 新增 | `ml/dataset.py` | CSV → 視窗張量＋標籤＋人別；照人切分 |
| 新增 | `ml/train_fatigue.py` | 訓練、評估 vs baseline、存模型與報告 |
| 新增 | `tests/test_fatigue_features.py`、`tests/test_windowing.py`、`tests/test_fatigue_classifier.py`、`tests/test_fatigue_dataset.py`、`tests/test_train_smoke.py`、`tests/test_ai_agent_client.py`（修改） | |
| 修改 | `README.md`（brain1） | 新流程、指令、報告位置 |

任務順序：T1 特徵契約 → T2 DriverMonitor 注入點＋抽特徵腳本 → T3 視窗／baseline／資料集 → T4 模型與訓練腳本（合成資料煙霧測試）→ T5 推論模組＋整合＋A-1/A-2 → T6 真資料訓練與報告（**等資料**）→ T7 README 與總驗證。

---

### Task 1: 特徵契約 `fatigue_features.py`

**Files:**
- Modify: `requirements.txt`
- Create: `src/detectors/fatigue_features.py`
- Test: `tests/test_fatigue_features.py`

**Interfaces:**
- Produces:
  ```python
  CLASSES = ("normal", "drowsiness", "yawning", "inattention")
  WINDOW_FRAMES = 90; STRIDE_FRAMES = 8; TARGET_FPS = 30
  FEATURE_COLUMNS = ("left_ear_norm", "right_ear_norm", "mar_norm", "pitch", "yaw", "roll",
                     "eye_available", "mouth_available", "pose_available")
  CSV_COLUMNS = ("t",) + FEATURE_COLUMNS + ("left_ear", "right_ear", "mar", "open_eye_ear", "closed_mouth_mar", "face_found")

  @dataclass(frozen=True)
  class FrameFeatures:  # 欄位同 CSV_COLUMNS，型別 float（旗標 0.0/1.0）
      def vector(self) -> list[float]  # 依 FEATURE_COLUMNS 順序
      def row(self) -> list[float]     # 依 CSV_COLUMNS 順序

  def features_from_results(t, eye_res, mouth_res, pose_res, *, eye_available, mouth_available,
                            pose_available, face_found, open_eye_ear, closed_mouth_mar) -> FrameFeatures
  ```
  正規化：`left_ear_norm = left_ear / open_eye_ear`（`open_eye_ear <= 0` 時用 0.30 代替並視為未校正）；`mar_norm = mar / closed_mouth_mar`（`<= 0` 時用 0.24）。pitch/yaw/roll 直接用偵測器回的校正後相對角度（度）。

- [ ] **Step 1: 安裝套件**

```bash
cd /Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1
.venv/bin/pip install torch "scikit-learn>=1.6,<2"
.venv/bin/python -c "import torch, sklearn; print(torch.__version__, sklearn.__version__)"
```
把印出的版本寫進 `requirements.txt`（新區塊 `# Fatigue classifier (2026-10-02)`：`torch==<版本>`、`scikit-learn==<版本>`）。

- [ ] **Step 2: 寫失敗測試 `tests/test_fatigue_features.py`**

```python
import math

from src.detectors.fatigue_features import (
    CLASSES, CSV_COLUMNS, FEATURE_COLUMNS, FrameFeatures, features_from_results,
)


def test_feature_columns_are_nine_and_csv_starts_with_time():
    assert len(FEATURE_COLUMNS) == 9
    assert CSV_COLUMNS[0] == "t"
    assert CLASSES[0] == "normal"


def test_features_from_results_normalises_by_calibration():
    f = features_from_results(
        1.5,
        {"left_ear": 0.15, "right_ear": 0.30, "is_drowsy": False},
        {"mar": 0.48, "is_yawning": False},
        {"pitch": 5.0, "yaw": -3.0, "roll": 1.0, "is_distracted": False},
        eye_available=True, mouth_available=False, pose_available=True,
        face_found=True, open_eye_ear=0.30, closed_mouth_mar=0.24,
    )
    assert f.left_ear_norm == 0.5 and f.right_ear_norm == 1.0
    assert f.mar_norm == 2.0
    assert f.vector() == [0.5, 1.0, 2.0, 5.0, -3.0, 1.0, 1.0, 0.0, 1.0]
    assert len(f.row()) == len(CSV_COLUMNS)
    assert f.t == 1.5


def test_features_from_results_uses_defaults_when_uncalibrated():
    f = features_from_results(
        0.0, {"left_ear": 0.30, "right_ear": 0.30}, {"mar": 0.24}, {"pitch": 0, "yaw": 0, "roll": 0},
        eye_available=True, mouth_available=True, pose_available=True,
        face_found=True, open_eye_ear=0.0, closed_mouth_mar=0.0,
    )
    assert f.left_ear_norm == 1.0 and f.mar_norm == 1.0
    assert not any(math.isnan(v) for v in f.vector())


def test_features_when_no_face_are_all_zero_with_flags_down():
    f = features_from_results(
        2.0, {}, {}, {}, eye_available=False, mouth_available=False, pose_available=False,
        face_found=False, open_eye_ear=0.3, closed_mouth_mar=0.24,
    )
    assert f.vector() == [0.0] * 9
    assert f.face_found == 0.0
```

- [ ] **Step 3: 跑測試確認失敗**

Run: `.venv/bin/python -m pytest tests/test_fatigue_features.py -q`
Expected: FAIL（ModuleNotFoundError）

- [ ] **Step 4: 實作 `src/detectors/fatigue_features.py`**

```python
"""每幀特徵的唯一定義：訓練腳本與即時推論都從這裡 import，欄位順序不會兩邊各寫一份。"""

from dataclasses import dataclass, fields

# 2026-10-02新增（設計文件§2.1）：ML 元件一的輸入契約。
# 四類輸出順序固定——模型最後一層的第 i 個輸出就是 CLASSES[i]
CLASSES = ("normal", "drowsiness", "yawning", "inattention")

# 30 fps 下看最近 3 秒（90 幀），每 0.25 秒（8 幀）重算一次
WINDOW_FRAMES = 90
STRIDE_FRAMES = 8
TARGET_FPS = 30

# 模型真正吃的 9 個數字（順序即張量的第二維）
FEATURE_COLUMNS = (
    "left_ear_norm", "right_ear_norm", "mar_norm",
    "pitch", "yaw", "roll",
    "eye_available", "mouth_available", "pose_available",
)
# CSV 多存原始值與校正常數，之後想換正規化方式不用重抽影片
CSV_COLUMNS = ("t",) + FEATURE_COLUMNS + (
    "left_ear", "right_ear", "mar", "open_eye_ear", "closed_mouth_mar", "face_found",
)

# 校正失敗時的替代值：一般人睜眼 EAR 約 0.30、閉嘴 MAR 約 0.24（settings.py 預設門檻反推：0.25/0.72、0.60/2.5）
DEFAULT_OPEN_EYE_EAR = 0.30
DEFAULT_CLOSED_MOUTH_MAR = 0.24


@dataclass(frozen=True)
class FrameFeatures:
    t: float
    left_ear_norm: float
    right_ear_norm: float
    mar_norm: float
    pitch: float
    yaw: float
    roll: float
    eye_available: float
    mouth_available: float
    pose_available: float
    left_ear: float
    right_ear: float
    mar: float
    open_eye_ear: float
    closed_mouth_mar: float
    face_found: float

    def vector(self) -> list[float]:
        return [float(getattr(self, name)) for name in FEATURE_COLUMNS]

    def row(self) -> list[float]:
        return [float(getattr(self, name)) for name in CSV_COLUMNS]


def features_from_results(
    t: float, eye_res: dict, mouth_res: dict, pose_res: dict, *,
    eye_available: bool, mouth_available: bool, pose_available: bool,
    face_found: bool, open_eye_ear: float, closed_mouth_mar: float,
) -> FrameFeatures:
    # 正規化＝「除以這位駕駛自己的基準」：校正機制變成模型的前處理（§2.1），
    # 眼睛天生小的人 EAR 0.2 可能是睜眼，除以他的睜眼基準後就跟別人可比
    open_ref = open_eye_ear if open_eye_ear > 0 else DEFAULT_OPEN_EYE_EAR
    mouth_ref = closed_mouth_mar if closed_mouth_mar > 0 else DEFAULT_CLOSED_MOUTH_MAR
    if not face_found:
        # 沒臉：全部填 0、旗標全 0，模型（與安全網）會知道這段不可信
        return FrameFeatures(t, *([0.0] * 9), 0.0, 0.0, 0.0, open_ref, mouth_ref, 0.0)
    left_ear = float(eye_res.get("left_ear", 0.0)) if eye_available else 0.0
    right_ear = float(eye_res.get("right_ear", 0.0)) if eye_available else 0.0
    mar = float(mouth_res.get("mar", 0.0)) if mouth_available else 0.0
    pitch = float(pose_res.get("pitch", 0.0)) if pose_available else 0.0
    yaw = float(pose_res.get("yaw", 0.0)) if pose_available else 0.0
    roll = float(pose_res.get("roll", 0.0)) if pose_available else 0.0
    return FrameFeatures(
        t=float(t),
        left_ear_norm=left_ear / open_ref, right_ear_norm=right_ear / open_ref, mar_norm=mar / mouth_ref,
        pitch=pitch, yaw=yaw, roll=roll,
        eye_available=1.0 if eye_available else 0.0,
        mouth_available=1.0 if mouth_available else 0.0,
        pose_available=1.0 if pose_available else 0.0,
        left_ear=left_ear, right_ear=right_ear, mar=mar,
        open_eye_ear=open_ref, closed_mouth_mar=mouth_ref, face_found=1.0,
    )
```

- [ ] **Step 5: 跑測試確認通過**

Run: `.venv/bin/python -m pytest tests/test_fatigue_features.py -q`
Expected: 4 passed

---

### Task 2: `DriverMonitor` 注入點＋影片抽特徵腳本＋錄影小工具

**Files:**
- Modify: `src/monitoring/driver_monitor.py`
- Create: `ml/__init__.py`、`ml/extract_features.py`、`ml/record_clip.py`
- Test: `tests/test_driver_monitor_feature_sink.py`

**Interfaces:**
- Consumes: T1 `features_from_results`、`CSV_COLUMNS`。
- Produces:
  - `DriverMonitor(config, *, headless: bool = False, clock=time.monotonic, feature_sink=None)`。`clock` 傳給 EyeDetector／MouthDetector／HeadPoseDetector／StartupCalibrator／ContinuousDetectionTimer／FatigueFusion／SessionStats（有 `clock` 參數的都傳）。`feature_sink(FrameFeatures)` 每處理一幀呼叫一次（含沒臉的幀）。`headless=True` 時：不呼叫任何 `drawing.*`、不 `cv2.imshow/waitKey`、不觸發 `AlertManager`、**讀不到幀就 `break`**（影片播完）而不是 `continue`。
  - `DriverMonitor.run()` 在 headless 下回傳處理的幀數（int）。
  - `ml/extract_features.py`：`python -m ml.extract_features --input <影片或資料夾> --output ml/data/features --label-from {filename,uta} [--max-seconds 180] [--person <名字>]`。每支影片輸出 `<output>/<person>/<影片檔名>.csv`（表頭 `CSV_COLUMNS`）＋同名 `.json`（`{"person","label","source_fps","frames","seconds"}`）。`label_from_path(path, mode) -> str | None`：`filename` 模式取檔名第一段（底線前）必須 ∈ CLASSES；`uta` 模式檔名第一段數字 `0→normal`、`10→drowsiness`、`5→None`（跳過）；person 在 `uta` 模式＝上一層資料夾名。
  - `ml/record_clip.py`：`python -m ml.record_clip --person gary --label drowsiness --seconds 60 [--source 0]`，存 `ml/data/raw/<person>/<label>_<n>.mp4`（n 自動遞增），畫面顯示倒數與目前狀態名；30 fps、1280×720。

- [ ] **Step 1: 寫失敗測試 `tests/test_driver_monitor_feature_sink.py`**

這個測試不開攝影機、不跑 MediaPipe：用 monkeypatch 把 `CameraManager.read_frame` 換成「回 3 張全黑幀然後失敗」、把 FaceLandmarker/HandLandmarker 的 `detect` 換成「沒偵測到」，驗證 headless 的迴圈行為與 sink 契約。

```python
import numpy as np

from config.settings import AppConfig
from src.detectors.fatigue_features import FrameFeatures
from src.monitoring import driver_monitor as dm


class _NoFaces:
    face_landmarks = []
    hand_landmarks = []


def _make_monitor(monkeypatch, frames: int, sink):
    config = AppConfig()
    config.ai_agent.enabled = False
    config.alerts.enable_audio = False
    monitor = dm.DriverMonitor(config, headless=True, clock=lambda: 0.0, feature_sink=sink)

    remaining = {"n": frames}

    def fake_read():
        if remaining["n"] <= 0:
            return False, None
        remaining["n"] -= 1
        return True, np.zeros((720, 1280, 3), dtype=np.uint8)

    monkeypatch.setattr(monitor._camera, "initialize", lambda: True)
    monkeypatch.setattr(monitor._camera, "read_frame", fake_read)
    monkeypatch.setattr(monitor._camera, "release", lambda: None)
    monkeypatch.setattr(monitor._face_landmarker, "detect", lambda image: _NoFaces())
    monkeypatch.setattr(monitor._hand_landmarker, "detect", lambda image: _NoFaces())
    return monitor


def test_headless_run_stops_at_end_of_video_and_calls_sink_per_frame(monkeypatch):
    seen = []
    monitor = _make_monitor(monkeypatch, frames=3, sink=seen.append)
    processed = monitor.run()
    assert processed == 3
    assert len(seen) == 3
    assert all(isinstance(f, FrameFeatures) for f in seen)
    assert seen[0].face_found == 0.0 and seen[0].vector() == [0.0] * 9


def test_headless_run_never_touches_the_display(monkeypatch):
    import cv2

    def boom(*args, **kwargs):
        raise AssertionError("headless 不該呼叫 cv2.imshow")

    monkeypatch.setattr(cv2, "imshow", boom)
    monitor = _make_monitor(monkeypatch, frames=1, sink=lambda f: None)
    assert monitor.run() == 1
```

`tests/test_extract_features.py`：
```python
from pathlib import Path

from ml.extract_features import label_from_path, person_from_path


def test_label_from_filename_mode():
    assert label_from_path(Path("raw/gary/drowsiness_01.mp4"), "filename") == "drowsiness"
    assert label_from_path(Path("raw/gary/normal_2.mp4"), "filename") == "normal"
    assert label_from_path(Path("raw/gary/sleepy_1.mp4"), "filename") is None


def test_label_from_uta_mode_maps_0_and_10_and_skips_5():
    assert label_from_path(Path("UTA-RLDD/48/0.mp4"), "uta") == "normal"
    assert label_from_path(Path("UTA-RLDD/48/10.mov"), "uta") == "drowsiness"
    assert label_from_path(Path("UTA-RLDD/48/5.mp4"), "uta") is None


def test_person_from_path_is_parent_folder():
    assert person_from_path(Path("UTA-RLDD/48/0.mp4")) == "48"
    assert person_from_path(Path("raw/gary/normal_1.mp4")) == "gary"
```

- [ ] **Step 2: 跑測試確認失敗**

Run: `.venv/bin/python -m pytest tests/test_driver_monitor_feature_sink.py tests/test_extract_features.py -q`
Expected: FAIL（`DriverMonitor.__init__() got an unexpected keyword argument 'headless'`；ModuleNotFoundError `ml`）

- [ ] **Step 3: 改 `DriverMonitor`**

1. `__init__(self, config: AppConfig) -> None:` 改成 `__init__(self, config: AppConfig, *, headless: bool = False, clock=time.monotonic, feature_sink=None) -> None:`；開頭存 `self._headless = headless`、`self._clock = clock`、`self._feature_sink = feature_sink`，註解：
   `# 2026-10-02新增（設計文件§2.1）：三個注入點讓同一套管線能離線跑影片抽特徵——headless 不開視窗、clock 用影片時間（校正與計時才跟即時一致）、feature_sink 每幀把特徵交出去`
2. 建構 `EyeDetector(...)`、`MouthDetector(...)`、`HeadPoseDetector(...)`、`FatigueFusion()`、`ContinuousDetectionTimer({...})` 時加 `clock=clock`；`SessionStats()` 改 `SessionStats(start_time=clock())`；`_create_calibrator()` 內 `StartupCalibrator(...)` 加 `clock=self._clock`。
3. `run()`：headless 時回傳 `self._stats.total_frames`（既有 `run` 若無回傳就加 `return self._loop()`，`_loop` 結尾 `return self._stats.total_frames`）。
4. `_loop()` 的 `if not ret or frame is None:` 分支最後 `continue` 前加：
   ```python
                if self._headless:
                    # 離線跑影片：讀不到幀＝影片結束，正常收工，不是攝影機故障
                    break
   ```
5. 在 `agent_payload = build_detection_payload(` 之前（仍在 `else:` 非校正分支內）**和**校正分支都要產生特徵，所以把特徵產生放在 `if calibrating:` / `else:` 這組 if 之後、`else:`（`quality.is_reliable` 為假）之前——簡單做法：在 `if not quality.is_reliable and calibrating:` 這行之前插入：
   ```python
                # 2026-10-02新增（§2.1）：不管在校正中、可信或不可信，每幀都交出一份特徵，
                # 讓離線抽特徵與即時分類器拿到的是同一條資料流
                self._emit_features(
                    face_found, eye_res, mouth_res, pose_res, availability, quality.is_reliable
                )
   ```
   並在「沒臉」的 `else:` 分支（`self._eye_visibility.pause()` 之後）也呼叫 `self._emit_features(False, eye_res, mouth_res, pose_res, availability, False)`。
6. 新增方法：
   ```python
       def _emit_features(self, face_found, eye_res, mouth_res, pose_res, availability, reliable) -> None:
           if self._feature_sink is None and not hasattr(self, "_fatigue_classifier"):
               return
           result = self._calibrator.result
           open_eye_ear = result.open_eye_ear if (result is not None and result.ear_calibrated) else 0.0
           closed_mouth_mar = result.closed_mouth_mar if (result is not None and result.mar_calibrated) else 0.0
           features = features_from_results(
               self._clock(), eye_res, mouth_res, pose_res,
               eye_available=bool(face_found and reliable and availability.eye),
               mouth_available=bool(face_found and reliable and availability.mouth),
               pose_available=bool(face_found and reliable and availability.head_pose),
               face_found=bool(face_found), open_eye_ear=open_eye_ear, closed_mouth_mar=closed_mouth_mar,
           )
           self._last_features = features
           if self._feature_sink is not None:
               self._feature_sink(features)
   ```
   （`_fatigue_classifier` 是 T5 才會加的屬性；`hasattr` 讓 T2 先能動。`_last_features` 給 T5 用。）
7. 把從 `if quality.is_reliable and self.config.display.show_landmarks:` 開始到 `break`（`cv2.waitKey` 那段）之間**所有 `drawing.*`、`cv2.imshow`、`cv2.waitKey`** 用 `if not self._headless:` 包住（`self._stats.update(...)` 不包，headless 也要統計）。`self._alert_mgr.trigger(...)` 三處加條件 `and not self._headless`。
8. import 加 `from src.detectors.fatigue_features import features_from_results`。

- [ ] **Step 4: 實作 `ml/__init__.py`、`ml/extract_features.py`、`ml/record_clip.py`**

`ml/__init__.py`：`# 2026-10-02新增（設計文件§2.1）：大腦①的訓練／資料腳本，從 brain1/ 用 python -m ml.<名字> 執行`

`ml/extract_features.py`：
```python
"""影片 → 每幀特徵 CSV。重用 DriverMonitor（headless、影片時鐘、feature_sink），不另寫管線。"""

import argparse
import csv
import json
import logging
from pathlib import Path

import cv2

from config.settings import AppConfig
from src.detectors.fatigue_features import CLASSES, CSV_COLUMNS
from src.monitoring.driver_monitor import DriverMonitor

VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
UTA_LABELS = {"0": "normal", "10": "drowsiness"}  # 5（微睏）太模糊，不用


def label_from_path(path: Path, mode: str) -> str | None:
    head = path.stem.split("_")[0].split(".")[0]
    if mode == "filename":
        return head if head in CLASSES else None
    if mode == "uta":
        return UTA_LABELS.get(head)
    raise ValueError(f"未知的 label 模式：{mode}")


def person_from_path(path: Path) -> str:
    return path.parent.name


class _VideoClock:
    # 用影片自己的時間軸當時鐘：抽特徵跑多快都不影響校正的 2 秒、計時閘的秒數
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def extract_one(video: Path, out_dir: Path, label: str, person: str, max_seconds: float | None) -> int:
    cap = cv2.VideoCapture(str(video))
    source_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.release()

    config = AppConfig()
    config.camera.source = str(video)  # cv2.VideoCapture 接受檔案路徑
    config.ai_agent.enabled = False
    config.alerts.enable_audio = False

    clock = _VideoClock()
    rows = []

    def sink(features):
        rows.append(features.row())

    monitor = DriverMonitor(config, headless=True, clock=clock, feature_sink=sink)
    # 每讀一幀把時鐘往前推 1/fps：DriverMonitor 在 read_frame 之後才算特徵，所以包一層 read_frame
    original_read = monitor._camera.read_frame

    def timed_read():
        ret, frame = original_read()
        if ret:
            clock.now += 1.0 / source_fps
            if max_seconds is not None and clock.now > max_seconds:
                return False, None
        return ret, frame

    monitor._camera.read_frame = timed_read
    frames = monitor.run()

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"{video.stem}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(CSV_COLUMNS)
        writer.writerows(rows)
    (out_dir / f"{video.stem}.json").write_text(
        json.dumps({"person": person, "label": label, "source_fps": source_fps, "frames": frames,
                    "seconds": clock.now, "video": str(video)}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return frames


def main() -> None:
    parser = argparse.ArgumentParser(description="影片 → 每幀特徵 CSV")
    parser.add_argument("--input", required=True, help="影片檔或資料夾（遞迴）")
    parser.add_argument("--output", default="ml/data/features")
    parser.add_argument("--label-from", choices=["filename", "uta"], required=True)
    parser.add_argument("--max-seconds", type=float, default=None, help="每支影片最多抽幾秒")
    parser.add_argument("--person", default=None, help="覆蓋人名（預設取上一層資料夾名）")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    root = Path(args.input)
    videos = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.suffix.lower() in VIDEO_SUFFIXES)
    done = skipped = 0
    for video in videos:
        label = label_from_path(video, args.label_from)
        if label is None:
            print(f"跳過（無法對應標籤）：{video}")
            skipped += 1
            continue
        person = args.person or person_from_path(video)
        print(f"抽特徵：{video}（{person} / {label}）…", flush=True)
        frames = extract_one(video, Path(args.output) / person, label, person, args.max_seconds)
        print(f"  完成 {frames} 幀")
        done += 1
    print(f"完成 {done} 支，跳過 {skipped} 支")


if __name__ == "__main__":
    main()
```
（若 `DriverMonitor` 在 headless 下仍需要 `config.camera.source` 為 int——`CameraManager` 直接把 source 丟給 `cv2.VideoCapture`，字串路徑可用；`CameraConfig.source` 型別註記改 `int | str`。）

`ml/record_clip.py`：
```python
"""自錄訓練影片：一段只演一種狀態，整段一個標籤（設計文件§2.1）。"""

import argparse
import time
from pathlib import Path

import cv2

from src.detectors.fatigue_features import CLASSES


def next_path(person: str, label: str) -> Path:
    folder = Path("ml/data/raw") / person
    folder.mkdir(parents=True, exist_ok=True)
    n = 1
    while (folder / f"{label}_{n:02d}.mp4").exists():
        n += 1
    return folder / f"{label}_{n:02d}.mp4"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--person", required=True)
    parser.add_argument("--label", required=True, choices=CLASSES)
    parser.add_argument("--seconds", type=int, default=60)
    parser.add_argument("--source", type=int, default=0)
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.source)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    out_path = next_path(args.person, args.label)
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720))

    # 先倒數 3 秒讓人就位，倒數期間不錄
    start = time.monotonic()
    while time.monotonic() - start < 3:
        ret, frame = cap.read()
        if not ret:
            continue
        cv2.putText(frame, f"{args.label}  ready in {3 - int(time.monotonic() - start)}", (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 3)
        cv2.imshow("record", frame)
        cv2.waitKey(1)

    start = time.monotonic()
    frames = 0
    while time.monotonic() - start < args.seconds:
        ret, frame = cap.read()
        if not ret:
            continue
        writer.write(frame)
        frames += 1
        shown = frame.copy()
        cv2.putText(shown, f"REC {args.label}  {args.seconds - int(time.monotonic() - start)}s", (30, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        cv2.imshow("record", shown)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
    writer.release()
    cap.release()
    cv2.destroyAllWindows()
    print(f"已存 {out_path}（{frames} 幀，約 {frames / 30:.1f} 秒）")


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: 跑測試確認通過**

Run: `.venv/bin/python -m pytest tests/test_driver_monitor_feature_sink.py tests/test_extract_features.py -q`
Expected: 5 passed

- [ ] **Step 6: 煙霧測試（有影片才做）**

```bash
ls ~/Downloads/UTA-RLDD 2>/dev/null | head -3; ls ml/data/raw 2>/dev/null | head -3
```
若任一有影片：對**一支**影片跑 `.venv/bin/python -m ml.extract_features --input <那支影片> --output /tmp/feat_smoke --label-from <對應模式> --max-seconds 20`，確認 CSV 約 600 行（20 秒×30 fps）、`face_found` 大多為 1、`left_ear_norm` 在 0.3–1.3 之間。把前 3 行貼進報告。沒有影片 → 報告寫「煙霧測試略過：尚無影片」，不算失敗。

- [ ] **Step 7: 整套回歸**

Run: `.venv/bin/python -m pytest tests/ -q`
Expected: 沒有新的失敗。

---

### Task 3: 視窗化、baseline 規則、資料集與照人切分

**Files:**
- Create: `ml/windowing.py`、`ml/dataset.py`
- Test: `tests/test_windowing.py`、`tests/test_fatigue_dataset.py`

**Interfaces:**
- Produces（`ml/windowing.py`，純 numpy）：
  - `resample_to_target_fps(t: np.ndarray, X: np.ndarray, target_fps=TARGET_FPS) -> np.ndarray`：以 `t` 為時間軸線性內插到等間隔 `1/target_fps`（旗標欄位內插後 `>= 0.5` 取 1）。
  - `make_windows(X: np.ndarray, window=WINDOW_FRAMES, stride=STRIDE_FRAMES) -> np.ndarray`：shape `(n_windows, window, 9)`；不足一個視窗回 shape `(0, window, 9)`。
  - `window_is_trustworthy(window: np.ndarray, max_unavailable_ratio=0.3) -> bool`：任一旗標欄位為 0 的幀比例 > 0.3 → False。
  - `baseline_label(window: np.ndarray, *, ear_ratio=0.72, mar_ratio=2.5, pitch_deg=20.0, yaw_deg=30.0, roll_deg=20.0, ear_seconds=0.5, mar_seconds=1.2, pose_seconds=1.0, fps=TARGET_FPS) -> str`：重現現有「門檻＋計時」：連續 ≥ `ear_seconds*fps` 幀 `min(left_norm,right_norm) < ear_ratio` → drowsiness；否則連續 ≥ `pose_seconds*fps` 幀 `|pitch|>pitch_deg or |yaw|>yaw_deg or |roll|>roll_deg` → inattention；否則連續 ≥ `mar_seconds*fps` 幀 `mar_norm > mar_ratio` → yawning；否則 normal。（優先序同 `build_detection_payload`：drowsiness > inattention > yawning。）
- Produces（`ml/dataset.py`）：
  - `load_recordings(features_dir: Path) -> list[Recording]`，`Recording = (person: str, label: str, X: np.ndarray[n,9], t: np.ndarray[n])` 讀每對 `.csv/.json`。
  - `build_window_dataset(recordings, window, stride) -> tuple[np.ndarray, np.ndarray, np.ndarray]`：`X (N,90,9)`、`y (N,)` 類別索引（依 CLASSES）、`groups (N,)` 人名；內部先 `resample_to_target_fps`。
  - `split_by_person(groups, test_ratio=0.2, val_ratio=0.2, seed=42) -> tuple[np.ndarray, np.ndarray, np.ndarray]`：回傳 train/val/test 的索引陣列；**同一個人只會出現在一邊**；人數少於 3 時：val 與 test 共用同一人（報告要註明）。

- [ ] **Step 1: 寫失敗測試**

`tests/test_windowing.py`：
```python
import numpy as np

from ml.windowing import baseline_label, make_windows, resample_to_target_fps, window_is_trustworthy


def _frames(n, **override):
    X = np.zeros((n, 9))
    X[:, 0] = X[:, 1] = 1.0   # 睜眼
    X[:, 2] = 1.0             # 閉嘴
    X[:, 6:9] = 1.0           # 三旗標都可信
    for col, value in override.items():
        X[:, col] = value
    return X


def test_resample_interpolates_10fps_to_30fps_and_keeps_flags_binary():
    t = np.arange(0, 1.0, 0.1)           # 10 fps、1 秒
    X = _frames(10)
    X[:, 0] = np.linspace(1.0, 0.0, 10)
    X[5:, 6] = 0.0
    out = resample_to_target_fps(t, X, target_fps=30)
    assert out.shape[0] in (27, 28)      # 0.9 秒 × 30 ≈ 27 幀
    assert 0.0 <= out[:, 0].min() and out[:, 0].max() <= 1.0
    assert set(np.unique(out[:, 6])) <= {0.0, 1.0}


def test_make_windows_shapes():
    X = _frames(200)
    windows = make_windows(X, window=90, stride=8)
    assert windows.shape == ((200 - 90) // 8 + 1, 90, 9)
    assert make_windows(_frames(50), window=90, stride=8).shape == (0, 90, 9)


def test_window_is_trustworthy_rejects_mostly_unavailable():
    good = _frames(90)
    assert window_is_trustworthy(good)
    bad = _frames(90)
    bad[:40, 6] = 0.0        # 44% 的幀眼睛不可信
    assert not window_is_trustworthy(bad)


def test_baseline_label_detects_each_class_with_duration():
    normal = _frames(90)
    assert baseline_label(normal) == "normal"

    drowsy = _frames(90)
    drowsy[30:50, 0] = drowsy[30:50, 1] = 0.5   # 20 幀 ≈ 0.67 秒閉眼
    assert baseline_label(drowsy) == "drowsiness"

    blink = _frames(90)
    blink[30:38, 0] = blink[30:38, 1] = 0.5     # 8 幀 ≈ 0.27 秒只是眨眼
    assert baseline_label(blink) == "normal"

    yawn = _frames(90)
    yawn[10:50, 2] = 3.0                        # 40 幀 ≈ 1.33 秒張嘴
    assert baseline_label(yawn) == "yawning"

    turned = _frames(90)
    turned[0:40, 4] = 45.0                      # yaw 45 度 1.33 秒
    assert baseline_label(turned) == "inattention"

    both = _frames(90)
    both[0:40, 4] = 45.0
    both[30:50, 0] = both[30:50, 1] = 0.5
    assert baseline_label(both) == "drowsiness"  # 優先序同 build_detection_payload
```

`tests/test_fatigue_dataset.py`：
```python
import json

import numpy as np

from ml.dataset import build_window_dataset, load_recordings, split_by_person
from src.detectors.fatigue_features import CLASSES, CSV_COLUMNS


def _write_recording(folder, person, label, seconds=5, fps=30):
    folder = folder / person
    folder.mkdir(parents=True, exist_ok=True)
    n = seconds * fps
    rows = np.zeros((n, len(CSV_COLUMNS)))
    rows[:, 0] = np.arange(n) / fps
    rows[:, 1:4] = 1.0
    rows[:, 7:10] = 1.0
    header = ",".join(CSV_COLUMNS)
    np.savetxt(folder / f"{label}_01.csv", rows, delimiter=",", header=header, comments="")
    (folder / f"{label}_01.json").write_text(json.dumps({"person": person, "label": label, "source_fps": fps}))


def test_load_and_window_dataset(tmp_path):
    _write_recording(tmp_path, "a", "normal")
    _write_recording(tmp_path, "a", "drowsiness")
    recordings = load_recordings(tmp_path)
    assert {(r.person, r.label) for r in recordings} == {("a", "normal"), ("a", "drowsiness")}

    X, y, groups = build_window_dataset(recordings, window=90, stride=8)
    assert X.shape[1:] == (90, 9)
    assert X.shape[0] == 2 * ((150 - 90) // 8 + 1)
    assert set(y.tolist()) == {CLASSES.index("normal"), CLASSES.index("drowsiness")}
    assert set(groups.tolist()) == {"a"}


def test_split_by_person_never_mixes_a_person_across_splits():
    groups = np.array(["a"] * 10 + ["b"] * 10 + ["c"] * 10 + ["d"] * 10 + ["e"] * 10)
    train, val, test = split_by_person(groups, test_ratio=0.2, val_ratio=0.2, seed=0)
    assert len(train) + len(val) + len(test) == 50
    people = lambda idx: set(groups[idx].tolist())
    assert people(train).isdisjoint(people(test))
    assert people(train).isdisjoint(people(val))
    assert people(test) and people(val)
```

- [ ] **Step 2: 跑測試確認失敗**

Run: `.venv/bin/python -m pytest tests/test_windowing.py tests/test_fatigue_dataset.py -q`
Expected: FAIL（ModuleNotFoundError）

- [ ] **Step 3: 實作 `ml/windowing.py`**

```python
"""視窗化與 baseline 規則：全部是純 numpy 函式，訓練與評估共用。"""

import numpy as np

from src.detectors.fatigue_features import FEATURE_COLUMNS, STRIDE_FRAMES, TARGET_FPS, WINDOW_FRAMES

FLAG_COLUMNS = [FEATURE_COLUMNS.index(n) for n in ("eye_available", "mouth_available", "pose_available")]
LEFT, RIGHT, MAR, PITCH, YAW, ROLL = (FEATURE_COLUMNS.index(n) for n in
                                      ("left_ear_norm", "right_ear_norm", "mar_norm", "pitch", "yaw", "roll"))


def resample_to_target_fps(t: np.ndarray, X: np.ndarray, target_fps: int = TARGET_FPS) -> np.ndarray:
    # 2026-10-02新增（設計文件§2.1）：訓練影片的 fps 不一定是 30（手機影片常見 24/29.97），
    # 模型視窗是「90 幀＝3 秒」這個假設，所以先把每一欄用時間軸線性內插到 30 fps
    t = np.asarray(t, dtype=float)
    X = np.asarray(X, dtype=float)
    if len(t) < 2:
        return X.copy()
    grid = np.arange(t[0], t[-1], 1.0 / target_fps)
    out = np.column_stack([np.interp(grid, t, X[:, col]) for col in range(X.shape[1])])
    for col in FLAG_COLUMNS:
        out[:, col] = (out[:, col] >= 0.5).astype(float)  # 旗標內插後變小數，拉回 0/1
    return out


def make_windows(X: np.ndarray, window: int = WINDOW_FRAMES, stride: int = STRIDE_FRAMES) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if len(X) < window:
        return np.zeros((0, window, X.shape[1]))
    starts = range(0, len(X) - window + 1, stride)
    return np.stack([X[s:s + window] for s in starts])


def window_is_trustworthy(window: np.ndarray, max_unavailable_ratio: float = 0.3) -> bool:
    # 安全網的一條：有太多幀「某個訊號不可信」，模型沒學過這種輸入，寧可退回門檻路徑
    unavailable = (window[:, FLAG_COLUMNS] == 0).any(axis=1)
    return float(unavailable.mean()) <= max_unavailable_ratio


def _longest_run(mask: np.ndarray) -> int:
    best = run = 0
    for value in mask:
        run = run + 1 if value else 0
        best = max(best, run)
    return best


def baseline_label(window: np.ndarray, *, ear_ratio=0.72, mar_ratio=2.5, pitch_deg=20.0, yaw_deg=30.0,
                   roll_deg=20.0, ear_seconds=0.5, mar_seconds=1.2, pose_seconds=1.0, fps=TARGET_FPS) -> str:
    # 把現有「門檻＋計時」（settings.py 預設值）重現成純函式，當作模型要打敗的 baseline。
    # 優先序同 ai_agent_client.build_detection_payload：drowsiness > inattention > yawning
    eyes_closed = np.minimum(window[:, LEFT], window[:, RIGHT]) < ear_ratio
    if _longest_run(eyes_closed) >= int(round(ear_seconds * fps)):
        return "drowsiness"
    turned = (np.abs(window[:, PITCH]) > pitch_deg) | (np.abs(window[:, YAW]) > yaw_deg) | (np.abs(window[:, ROLL]) > roll_deg)
    if _longest_run(turned) >= int(round(pose_seconds * fps)):
        return "inattention"
    mouth_open = window[:, MAR] > mar_ratio
    if _longest_run(mouth_open) >= int(round(mar_seconds * fps)):
        return "yawning"
    return "normal"
```

- [ ] **Step 4: 實作 `ml/dataset.py`**

```python
"""CSV → 視窗資料集；切分一律照人。"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ml.windowing import make_windows, resample_to_target_fps
from src.detectors.fatigue_features import CLASSES, CSV_COLUMNS, FEATURE_COLUMNS, STRIDE_FRAMES, WINDOW_FRAMES

FEATURE_INDEX = [CSV_COLUMNS.index(name) for name in FEATURE_COLUMNS]
TIME_INDEX = CSV_COLUMNS.index("t")


@dataclass
class Recording:
    person: str
    label: str
    X: np.ndarray  # (n, 9)
    t: np.ndarray  # (n,)


def load_recordings(features_dir: Path) -> list[Recording]:
    recordings = []
    for meta_path in sorted(Path(features_dir).rglob("*.json")):
        csv_path = meta_path.with_suffix(".csv")
        if not csv_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("label") not in CLASSES:
            continue
        table = np.loadtxt(csv_path, delimiter=",", skiprows=1, ndmin=2)
        if table.shape[0] == 0:
            continue
        recordings.append(Recording(meta["person"], meta["label"], table[:, FEATURE_INDEX], table[:, TIME_INDEX]))
    return recordings


def build_window_dataset(recordings, window: int = WINDOW_FRAMES, stride: int = STRIDE_FRAMES):
    xs, ys, gs = [], [], []
    for rec in recordings:
        X = resample_to_target_fps(rec.t, rec.X)
        windows = make_windows(X, window, stride)
        if len(windows) == 0:
            continue
        xs.append(windows)
        # 一段影片只演一種狀態，整段一個標籤（§2.1）：每個視窗都繼承這個標籤
        ys.append(np.full(len(windows), CLASSES.index(rec.label)))
        gs.append(np.full(len(windows), rec.person))
    if not xs:
        return np.zeros((0, window, len(FEATURE_COLUMNS))), np.zeros(0, dtype=int), np.zeros(0, dtype=str)
    return np.concatenate(xs), np.concatenate(ys).astype(int), np.concatenate(gs)


def split_by_person(groups: np.ndarray, test_ratio=0.2, val_ratio=0.2, seed=42):
    # 教授必查：重疊視窗高度相關，隨機切會讓同一個人的相鄰視窗同時出現在訓練與測試（洩漏）。
    # 所以先把「人」洗牌切成三份，再把每個人的視窗整批分過去
    people = np.array(sorted(set(groups.tolist())))
    rng = np.random.default_rng(seed)
    rng.shuffle(people)
    n = len(people)
    n_test = max(1, int(round(n * test_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    if n < 3:
        test_people = val_people = people[:1]
        train_people = people[1:] if n > 1 else people
    else:
        test_people = people[:n_test]
        val_people = people[n_test:n_test + n_val]
        train_people = people[n_test + n_val:]
    idx = np.arange(len(groups))
    return (idx[np.isin(groups, train_people)], idx[np.isin(groups, val_people)], idx[np.isin(groups, test_people)])
```

- [ ] **Step 5: 跑測試確認通過**

Run: `.venv/bin/python -m pytest tests/test_windowing.py tests/test_fatigue_dataset.py -q`
Expected: 6 passed

---

### Task 4: 模型定義與訓練腳本（合成資料煙霧測試）

**Files:**
- Create: `src/detectors/fatigue_model.py`、`ml/train_fatigue.py`
- Test: `tests/test_train_smoke.py`

**Interfaces:**
- Produces（`fatigue_model.py`）：
  ```python
  class FatigueCNN(torch.nn.Module):
      def __init__(self, n_features=9, n_classes=4, hidden=32): ...
      def forward(self, x):  # x: (batch, 90, 9) → logits (batch, 4)
  def save_bundle(model, meta: dict, model_path: Path, meta_path: Path) -> None
  def load_bundle(model_path: Path, meta_path: Path) -> tuple[FatigueCNN, dict]   # eval 模式、CPU
  ```
  meta 必含：`feature_columns`、`classes`、`window_frames`、`stride_frames`、`norm_mean`（9）、`norm_std`（9）、`trained_at`、`val_macro_f1`、`test_macro_f1`、`n_windows_train`。
- Produces（`train_fatigue.py`）：`python -m ml.train_fatigue --features ml/data/features --epochs 30 --out models/`；`train(X, y, groups, *, epochs, seed, out_dir, report_path) -> dict`（可被測試直接呼叫）。訓練：Adam lr 1e-3、batch 64、class-weighted CrossEntropy、每 epoch 看 val macro-F1、保留最佳權重；正規化用訓練集均值/標準差（旗標欄位不正規化：mean 0、std 1）。評估：test 集上模型 vs `baseline_label` 的 precision/recall/F1（每類）＋兩個混淆矩陣 → `ml/reports/fatigue_eval.md`。

- [ ] **Step 1: 寫失敗測試 `tests/test_train_smoke.py`**

```python
import json

import numpy as np
import torch

from ml.train_fatigue import train
from src.detectors.fatigue_features import CLASSES
from src.detectors.fatigue_model import FatigueCNN, load_bundle


def _synthetic(n_per_class=40, people=("a", "b", "c", "d", "e")):
    # 用簡單可分的假曲線：每類把某一欄拉開，模型幾個 epoch 就該學得到
    rng = np.random.default_rng(0)
    X, y, g = [], [], []
    for ci, _ in enumerate(CLASSES):
        for k in range(n_per_class):
            w = rng.normal(0, 0.05, size=(90, 9))
            w[:, 0:2] += 1.0; w[:, 2] += 1.0; w[:, 6:9] = 1.0
            if ci == 1: w[:, 0:2] -= 0.7
            if ci == 2: w[:, 2] += 2.0
            if ci == 3: w[:, 4] += 40.0
            X.append(w); y.append(ci); g.append(people[k % len(people)])
    return np.stack(X), np.array(y), np.array(g)


def test_forward_shape():
    model = FatigueCNN()
    out = model(torch.zeros(5, 90, 9))
    assert out.shape == (5, 4)
    assert sum(p.numel() for p in model.parameters()) < 100_000


def test_train_writes_bundle_and_report_and_beats_chance(tmp_path):
    X, y, g = _synthetic()
    result = train(X, y, g, epochs=5, seed=0, out_dir=tmp_path, report_path=tmp_path / "eval.md")
    assert (tmp_path / "fatigue_cnn.pt").exists() and (tmp_path / "fatigue_cnn.json").exists()
    meta = json.loads((tmp_path / "fatigue_cnn.json").read_text())
    assert meta["classes"] == list(CLASSES) and len(meta["norm_mean"]) == 9
    assert result["test_macro_f1"] > 0.5
    model, loaded_meta = load_bundle(tmp_path / "fatigue_cnn.pt", tmp_path / "fatigue_cnn.json")
    assert loaded_meta["val_macro_f1"] == meta["val_macro_f1"]
    report = (tmp_path / "eval.md").read_text(encoding="utf-8")
    assert "baseline" in report.lower() and "混淆矩陣" in report
```

- [ ] **Step 2: 跑測試確認失敗**

Run: `.venv/bin/python -m pytest tests/test_train_smoke.py -q`
Expected: FAIL（ModuleNotFoundError）

- [ ] **Step 3: 實作 `src/detectors/fatigue_model.py`**

```python
"""1D-CNN 定義與存／讀：訓練（ml/train_fatigue.py）與推論（fatigue_classifier.py）共用。"""

import json
from pathlib import Path

import torch
from torch import nn


class FatigueCNN(nn.Module):
    # 2026-10-02新增（設計文件§2.1）：把 3 秒的特徵曲線當成一段「訊號」，
    # 用一維卷積找局部模式（例如 EAR 連續下墜、MAR 隆起），全域平均池化後分四類。
    # 刻意很小（約 2 萬參數），CPU 幾分鐘訓練完、推論不到 1 ms
    def __init__(self, n_features: int = 9, n_classes: int = 4, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(n_features, hidden, kernel_size=5, padding=2), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Conv1d(hidden, hidden * 2, kernel_size=5, padding=2), nn.BatchNorm1d(hidden * 2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
            nn.Dropout(0.2), nn.Linear(hidden * 2, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 進來是 (batch, 時間, 特徵)，Conv1d 要 (batch, 特徵, 時間)
        return self.net(x.transpose(1, 2))


def save_bundle(model: FatigueCNN, meta: dict, model_path: Path, meta_path: Path) -> None:
    model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_path)
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")


def load_bundle(model_path: Path, meta_path: Path) -> tuple[FatigueCNN, dict]:
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    model = FatigueCNN(n_features=len(meta["feature_columns"]), n_classes=len(meta["classes"]))
    model.load_state_dict(torch.load(model_path, map_location="cpu"))
    model.eval()
    return model, meta
```

- [ ] **Step 4: 實作 `ml/train_fatigue.py`**

```python
"""訓練 1D-CNN、跟 baseline 比、存模型與報告。執行：.venv/bin/python -m ml.train_fatigue"""

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from torch import nn

from ml.dataset import build_window_dataset, load_recordings, split_by_person
from ml.windowing import baseline_label
from src.detectors.fatigue_features import CLASSES, FEATURE_COLUMNS, STRIDE_FRAMES, WINDOW_FRAMES
from src.detectors.fatigue_model import FatigueCNN, save_bundle

FLAG_COLUMNS = [FEATURE_COLUMNS.index(n) for n in ("eye_available", "mouth_available", "pose_available")]


def _normalisation(X_train: np.ndarray):
    mean = X_train.reshape(-1, X_train.shape[-1]).mean(axis=0)
    std = X_train.reshape(-1, X_train.shape[-1]).std(axis=0) + 1e-6
    mean[FLAG_COLUMNS] = 0.0   # 旗標本來就是 0/1，不正規化
    std[FLAG_COLUMNS] = 1.0
    return mean, std


def _predict(model, X: np.ndarray, mean, std) -> np.ndarray:
    with torch.no_grad():
        logits = model(torch.tensor((X - mean) / std, dtype=torch.float32))
    return logits.argmax(dim=1).numpy()


def _matrix_md(matrix) -> list[str]:
    lines = ["| 真實＼預測 | " + " | ".join(CLASSES) + " |", "|---|" + "---|" * len(CLASSES)]
    for label, row in zip(CLASSES, matrix):
        lines.append(f"| {label} | " + " | ".join(str(v) for v in row) + " |")
    return lines


def train(X, y, groups, *, epochs=30, seed=42, out_dir=Path("models"), report_path=Path("ml/reports/fatigue_eval.md"),
          batch_size=64, lr=1e-3) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    train_idx, val_idx, test_idx = split_by_person(groups, seed=seed)
    mean, std = _normalisation(X[train_idx])

    def tensor(idx):
        return (torch.tensor((X[idx] - mean) / std, dtype=torch.float32), torch.tensor(y[idx], dtype=torch.long))

    x_tr, y_tr = tensor(train_idx)
    x_va, y_va = tensor(val_idx)

    # 類別權重：某一類視窗少（例如打哈欠只有幾分鐘）時，不讓模型靠「全猜 normal」混過去
    counts = np.bincount(y[train_idx], minlength=len(CLASSES)).astype(float)
    weights = torch.tensor((counts.sum() / np.maximum(counts, 1)) / len(CLASSES), dtype=torch.float32)

    model = FatigueCNN(n_features=X.shape[-1], n_classes=len(CLASSES))
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.CrossEntropyLoss(weight=weights)
    best_f1, best_state = -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(x_tr))
        for start in range(0, len(perm), batch_size):
            batch = perm[start:start + batch_size]
            optimiser.zero_grad()
            loss = loss_fn(model(x_tr[batch]), y_tr[batch])
            loss.backward()
            optimiser.step()
        model.eval()
        with torch.no_grad():
            val_pred = model(x_va).argmax(dim=1).numpy()
        val_f1 = f1_score(y[val_idx], val_pred, average="macro", zero_division=0)
        print(f"epoch {epoch:3d}  loss {loss.item():.3f}  val macro-F1 {val_f1:.3f}")
        if val_f1 > best_f1:
            best_f1, best_state = val_f1, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()

    # 測試集：模型 vs baseline（同一批視窗）
    y_test = y[test_idx]
    model_pred = _predict(model, X[test_idx], mean, std)
    baseline_pred = np.array([CLASSES.index(baseline_label(w)) for w in X[test_idx]])
    test_f1 = f1_score(y_test, model_pred, average="macro", zero_division=0)
    baseline_f1 = f1_score(y_test, baseline_pred, average="macro", zero_division=0)
    labels = list(range(len(CLASSES)))
    model_report = classification_report(y_test, model_pred, labels=labels, target_names=CLASSES, digits=3, zero_division=0)
    baseline_report = classification_report(y_test, baseline_pred, labels=labels, target_names=CLASSES, digits=3, zero_division=0)

    meta = {
        "feature_columns": list(FEATURE_COLUMNS), "classes": list(CLASSES),
        "window_frames": WINDOW_FRAMES, "stride_frames": STRIDE_FRAMES,
        "norm_mean": mean.tolist(), "norm_std": std.tolist(),
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "val_macro_f1": float(best_f1), "test_macro_f1": float(test_f1), "baseline_test_macro_f1": float(baseline_f1),
        "n_windows_train": int(len(train_idx)), "n_windows_val": int(len(val_idx)), "n_windows_test": int(len(test_idx)),
        "people_train": sorted(set(groups[train_idx].tolist())), "people_val": sorted(set(groups[val_idx].tolist())),
        "people_test": sorted(set(groups[test_idx].tolist())), "epochs": epochs, "seed": seed,
    }
    out_dir = Path(out_dir)
    save_bundle(model, meta, out_dir / "fatigue_cnn.pt", out_dir / "fatigue_cnn.json")

    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join([
        "# 大腦① 駕駛狀態分類器評估（模型 vs baseline）", "",
        f"- 訓練時間：{meta['trained_at']}；視窗 {WINDOW_FRAMES} 幀／stride {STRIDE_FRAMES}；epochs {epochs}",
        f"- 視窗數：train {len(train_idx)}／val {len(val_idx)}／test {len(test_idx)}（**照人切分**）",
        f"- 人：train {meta['people_train']}；val {meta['people_val']}；test {meta['people_test']}",
        f"- **測試集 macro-F1：模型 {test_f1:.3f} vs baseline（門檻＋計時）{baseline_f1:.3f}**", "",
        "## 模型（1D-CNN）", "```", model_report, "```", "### 混淆矩陣", *_matrix_md(confusion_matrix(y_test, model_pred, labels=labels)), "",
        "## Baseline（現有門檻＋計時規則）", "```", baseline_report, "```", "### 混淆矩陣", *_matrix_md(confusion_matrix(y_test, baseline_pred, labels=labels)), "",
    ]), encoding="utf-8")
    return meta


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--features", default="ml/data/features")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--out", default="models")
    parser.add_argument("--report", default="ml/reports/fatigue_eval.md")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    recordings = load_recordings(Path(args.features))
    X, y, groups = build_window_dataset(recordings)
    print(f"錄影段 {len(recordings)}；視窗 {len(X)}；人 {sorted(set(groups.tolist()))}")
    for ci, name in enumerate(CLASSES):
        print(f"  {name}: {(y == ci).sum()} 個視窗")
    meta = train(X, y, groups, epochs=args.epochs, seed=args.seed, out_dir=Path(args.out), report_path=Path(args.report))
    print(f"test macro-F1 模型 {meta['test_macro_f1']:.3f} vs baseline {meta['baseline_test_macro_f1']:.3f}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: 跑測試確認通過**

Run: `.venv/bin/python -m pytest tests/test_train_smoke.py -q`
Expected: 2 passed（合成資料 5 個 epoch 應遠高於 0.5）

---

### Task 5: 推論模組、`driver_monitor` 整合、A-1／A-2

**Files:**
- Create: `src/detectors/fatigue_classifier.py`
- Modify: `src/monitoring/driver_monitor.py`、`src/integrations/ai_agent_client.py`、`config/settings.py`、`main.py`
- Test: `tests/test_fatigue_classifier.py`、`tests/test_ai_agent_client.py`（修改＋新增）

**Interfaces:**
- Produces（`fatigue_classifier.py`）：
  ```python
  @dataclass(frozen=True)
  class Prediction:
      label: str; probabilities: dict[str, float]; confidence: float; fatigue_index: int
  class FatigueClassifier:
      def __init__(self, model_path=MODEL_PATH, meta_path=META_PATH, *, enabled=True): ...
      available: bool            # 模型載入成功且 enabled
      fallback_reason: str       # 最近一次不可用／退回的原因（空字串＝正常）
      def push(self, features: FrameFeatures) -> Prediction | None
          # 存進 deque(90)；每 STRIDE_FRAMES 幀推論一次；不足 90 幀、視窗不可信、推論例外或 NaN → None 並設 fallback_reason
      def reset(self) -> None
  ```
  `fatigue_index = round(100 * (1 - P(normal)))`；`confidence = max(prob)`。
- Produces（`ai_agent_client.py`）：
  - `_payload_signature`：改為 `(signal_type, True, int(duration_sec))`——**每跨一個整數秒重送一次**（A-1，§2.3 建議方案），拿掉寫死的 `> 3.0`。
  - `_validate`：必要鍵仍是三個；**允許**額外的 `confidence`（0–1 數字）與 `fatigue_index`（0–100 整數）。
  - `build_detection_payload_from_prediction(prediction: Prediction) -> dict`：`label == "normal"` → `{"signal_type": "drowsiness", "detected": False, "duration_sec": 0.0, "confidence": p.confidence, "fatigue_index": p.fatigue_index}`；否則 `signal_type = label`、`detected True`、`duration_sec 0.0`（由 `ContinuousDetectionTimer.update` 補成連續秒數）。
- Produces（settings/main）：`AiAgentConfig` 不變；新增 `FatigueModelConfig(enabled: bool = True)` 掛在 `AppConfig.fatigue_model`；`AlertConfig.enable_audio` 預設改 `False`（A-2）；`main.py` 把 `--no-audio` 改成 `--audio`（開啟嗶聲）並新增 `--no-ml`。
- `driver_monitor.py`：`__init__` 建 `self._fatigue_classifier = FatigueClassifier(enabled=config.fatigue_model.enabled)` 並在啟動 log 印「ML 路徑：啟用／停用（原因）」；在 `_emit_features` 之後（非校正、可信的分支裡，`agent_payload = build_detection_payload(` 之前）：
  ```python
                        prediction = self._fatigue_classifier.push(self._last_features)
                        if prediction is not None:
                            agent_payload = build_detection_payload_from_prediction(prediction)
                            self._note_path("ml")
                        else:
                            agent_payload = build_detection_payload(...既有參數...)
                            self._note_path(f"threshold ({self._fatigue_classifier.fallback_reason or 'warming up'})")
  ```
  `_note_path(name)` 只在 name 跟上一次不同時 `logger.info("Detection path -> %s", name)`。校正完成（`_apply_calibration`）與 `_reset_for_new_driver` 時呼叫 `self._fatigue_classifier.reset()`。

- [ ] **Step 1: 寫失敗測試**

`tests/test_fatigue_classifier.py`：
```python
import json
from pathlib import Path

import numpy as np
import torch

from src.detectors.fatigue_classifier import FatigueClassifier, Prediction
from src.detectors.fatigue_features import CLASSES, FEATURE_COLUMNS, FrameFeatures, STRIDE_FRAMES, WINDOW_FRAMES
from src.detectors.fatigue_model import FatigueCNN, save_bundle


def _bundle(tmp_path: Path):
    model = FatigueCNN()
    meta = {"feature_columns": list(FEATURE_COLUMNS), "classes": list(CLASSES), "window_frames": WINDOW_FRAMES,
            "stride_frames": STRIDE_FRAMES, "norm_mean": [0.0] * 9, "norm_std": [1.0] * 9}
    save_bundle(model, meta, tmp_path / "m.pt", tmp_path / "m.json")
    return tmp_path / "m.pt", tmp_path / "m.json"


def _frame(t, flags=(1.0, 1.0, 1.0)):
    return FrameFeatures(t, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, *flags, 0.3, 0.3, 0.24, 0.3, 0.24, 1.0)


def test_unavailable_when_model_file_missing(tmp_path):
    clf = FatigueClassifier(tmp_path / "nope.pt", tmp_path / "nope.json")
    assert clf.available is False
    assert "nope.pt" in clf.fallback_reason
    assert clf.push(_frame(0.0)) is None


def test_predicts_every_stride_after_window_fills(tmp_path):
    clf = FatigueClassifier(*_bundle(tmp_path))
    assert clf.available
    outputs = [clf.push(_frame(i / 30)) for i in range(WINDOW_FRAMES + 2 * STRIDE_FRAMES)]
    assert all(o is None for o in outputs[:WINDOW_FRAMES - 1])
    predictions = [o for o in outputs if o is not None]
    assert len(predictions) == 3                      # 第 90 幀、第 98、第 106
    p = predictions[0]
    assert isinstance(p, Prediction) and p.label in CLASSES
    assert abs(sum(p.probabilities.values()) - 1.0) < 1e-5
    assert 0 <= p.fatigue_index <= 100 and 0.0 <= p.confidence <= 1.0


def test_untrustworthy_window_falls_back(tmp_path):
    clf = FatigueClassifier(*_bundle(tmp_path))
    for i in range(WINDOW_FRAMES):
        flags = (0.0, 1.0, 1.0) if i < 40 else (1.0, 1.0, 1.0)
        out = clf.push(_frame(i / 30, flags))
    assert out is None
    assert "unavailable" in clf.fallback_reason or "不可信" in clf.fallback_reason


def test_inference_exception_falls_back_and_keeps_running(tmp_path, monkeypatch):
    clf = FatigueClassifier(*_bundle(tmp_path))

    def boom(x):
        raise RuntimeError("tensor exploded")

    monkeypatch.setattr(clf, "_model", boom)
    out = None
    for i in range(WINDOW_FRAMES):
        out = clf.push(_frame(i / 30))
    assert out is None
    assert "tensor exploded" in clf.fallback_reason
```

`tests/test_ai_agent_client.py` 新增（既有測試若斷言 `> 3.0` 的行為要改成新規則）：
```python
def test_signature_changes_at_every_whole_second():
    from src.integrations.ai_agent_client import _payload_signature
    a = _payload_signature({"signal_type": "drowsiness", "detected": True, "duration_sec": 1.2})
    b = _payload_signature({"signal_type": "drowsiness", "detected": True, "duration_sec": 1.9})
    c = _payload_signature({"signal_type": "drowsiness", "detected": True, "duration_sec": 2.1})
    assert a == b and b != c


def test_validate_accepts_optional_confidence_and_fatigue_index():
    from src.integrations.ai_agent_client import AiAgentClient
    AiAgentClient._validate({"signal_type": "yawning", "detected": True, "duration_sec": 1.0,
                             "confidence": 0.8, "fatigue_index": 42})


def test_build_payload_from_prediction():
    from src.detectors.fatigue_classifier import Prediction
    from src.integrations.ai_agent_client import build_detection_payload_from_prediction
    p = Prediction("drowsiness", {"normal": 0.1, "drowsiness": 0.8, "yawning": 0.05, "inattention": 0.05}, 0.8, 90)
    payload = build_detection_payload_from_prediction(p)
    assert payload == {"signal_type": "drowsiness", "detected": True, "duration_sec": 0.0, "confidence": 0.8, "fatigue_index": 90}
    n = Prediction("normal", {"normal": 0.9, "drowsiness": 0.1, "yawning": 0.0, "inattention": 0.0}, 0.9, 10)
    assert build_detection_payload_from_prediction(n)["detected"] is False
```

- [ ] **Step 2: 跑測試確認失敗**

Run: `.venv/bin/python -m pytest tests/test_fatigue_classifier.py tests/test_ai_agent_client.py -q`
Expected: 新測試 FAIL（ImportError）

- [ ] **Step 3: 實作 `src/detectors/fatigue_classifier.py`**

```python
"""即時推論：滑動視窗餵 1D-CNN，任何不對勁都退回門檻路徑（安全網是硬規則）。"""

import logging
import math
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from ml.windowing import window_is_trustworthy
from src.detectors.fatigue_features import CLASSES, STRIDE_FRAMES, WINDOW_FRAMES, FrameFeatures
from src.detectors.fatigue_model import load_bundle

logger = logging.getLogger(__name__)
MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"
MODEL_PATH = MODELS_DIR / "fatigue_cnn.pt"
META_PATH = MODELS_DIR / "fatigue_cnn.json"


@dataclass(frozen=True)
class Prediction:
    label: str
    probabilities: dict
    confidence: float
    fatigue_index: int


class FatigueClassifier:
    def __init__(self, model_path: Path = MODEL_PATH, meta_path: Path = META_PATH, *, enabled: bool = True):
        self._window = deque(maxlen=WINDOW_FRAMES)
        self._since_last = 0
        self.fallback_reason = ""
        self._model = None
        self._meta = None
        if not enabled:
            self.fallback_reason = "disabled by --no-ml"
            return
        try:
            self._model, self._meta = load_bundle(Path(model_path), Path(meta_path))
            self._mean = np.array(self._meta["norm_mean"], dtype=np.float32)
            self._std = np.array(self._meta["norm_std"], dtype=np.float32)
            logger.info("Fatigue classifier loaded (%s)", model_path)
        except Exception as error:  # 模型檔缺、格式錯、torch 版本不合……全部當「不可用」
            self._model = None
            self.fallback_reason = f"model unavailable: {type(error).__name__}: {error}"
            logger.warning("Fatigue classifier unavailable, threshold path only: %s", self.fallback_reason)

    @property
    def available(self) -> bool:
        return self._model is not None

    def reset(self) -> None:
        self._window.clear()
        self._since_last = 0

    def push(self, features: FrameFeatures) -> Prediction | None:
        if not self.available:
            return None
        self._window.append(features.vector())
        self._since_last += 1
        if len(self._window) < WINDOW_FRAMES:
            self.fallback_reason = "warming up"
            return None
        if self._since_last < STRIDE_FRAMES and self._since_last != len(self._window):
            return None  # 還沒到下一個 stride；沿用上一次的判斷（呼叫端拿 None 時不改 payload）
        self._since_last = 0
        window = np.array(self._window, dtype=np.float32)
        if not window_is_trustworthy(window):
            self.fallback_reason = "too many unavailable frames in window（視窗內不可信的幀太多）"
            return None
        try:
            with torch.no_grad():
                logits = self._model(torch.tensor(((window - self._mean) / self._std)[None]))
                probs = torch.softmax(logits, dim=1)[0].numpy()
        except Exception as error:
            self.fallback_reason = f"inference error: {type(error).__name__}: {error}"
            logger.warning("Fatigue classifier inference failed: %s", self.fallback_reason)
            return None
        if not np.all(np.isfinite(probs)):
            self.fallback_reason = "inference produced NaN"
            return None
        classes = self._meta["classes"]
        best = int(probs.argmax())
        p_normal = float(probs[classes.index("normal")])
        self.fallback_reason = ""
        return Prediction(
            label=str(classes[best]),
            probabilities={name: float(p) for name, p in zip(classes, probs)},
            confidence=float(probs[best]),
            fatigue_index=int(round(100 * (1 - p_normal))),
        )
```
注意 stride 邏輯：第 90 幀（視窗剛滿）要推論一次，之後每 8 幀一次——測試 `test_predicts_every_stride_after_window_fills` 預期第 90、98、106 幀各一次。實作時若上面那行條件寫得不順，改成「視窗滿的那一幀必推論，之後 `_since_last >= STRIDE_FRAMES` 才推論」並讓測試通過即可。

**呼叫端對 None 的處理（driver_monitor）**：`push` 回 None 分兩種——(a) 分類器可用但這幀不是 stride 點：**沿用上一次的 ML payload**（存 `self._last_ml_payload`）；(b) 不可用／不可信／例外（`fallback_reason` 非空）：走門檻路徑。判斷方式：`prediction is None and self._fatigue_classifier.fallback_reason == "" and self._last_ml_payload is not None` → 沿用；否則門檻路徑。

- [ ] **Step 4: 改 `ai_agent_client.py`**

1. `_payload_signature` 的 `if signal_type in ("drowsiness", "inattention"):` 整段換成：
   ```python
    # 2026-10-02改寫（設計文件§2.3 A-1）：原本寫死「> 3.0 秒才重送」是把大腦②的升級門檻
    # 偷藏在大腦①（大腦②其實 2 秒就升 urgent，晚了 1 秒）。改成每跨一個整數秒重送一次，
    # 大腦①不再知道任何門檻，大腦②要幾秒升級都拿得到即時的 duration
    return (signal_type, True, int(float(payload["duration_sec"])))
   ```
2. `_validate`：`if set(payload) != required:` 改成
   ```python
        optional = {"confidence", "fatigue_index"}
        if not required.issubset(payload) or not set(payload).issubset(required | optional):
            raise ValueError(f"AI agent payload must contain {sorted(required)} (+ optional {sorted(optional)})")
   ```
   並加型別檢查：`confidence` 為 0–1 的數字、`fatigue_index` 為 0–100 的整數（bool 不算）。
3. 新增：
   ```python
   def build_detection_payload_from_prediction(prediction) -> Dict[str, Any]:
       # 2026-10-02新增（§2.1）：ML 路徑的 payload。duration_sec 先給 0，交給 ContinuousDetectionTimer
       # 累積「模型連續說非 normal 多久」，跟門檻路徑的語意一致
       base = {"confidence": float(prediction.confidence), "fatigue_index": int(prediction.fatigue_index)}
       if prediction.label == "normal":
           return {"signal_type": "drowsiness", "detected": False, "duration_sec": 0.0, **base}
       return {"signal_type": prediction.label, "detected": True, "duration_sec": 0.0, **base}
   ```
4. `ContinuousDetectionTimer.update` 回傳的 dict 要保留 `confidence`／`fatigue_index`（它做 `dict(payload)` 複製，已保留；確認即可）。

- [ ] **Step 5: 改 `settings.py`、`main.py`、`driver_monitor.py`**

- `settings.py`：`AlertConfig.enable_audio: bool = False`（註解：`# 2026-10-02改（A-2）：HMI 是車內唯一聲音來源，大腦①嗶聲預設關`）；新增
  ```python
  @dataclass
  class FatigueModelConfig:
      """ML fatigue classifier (2026-10-02, design §2.1)."""
      enabled: bool = True
  ```
  並在 `AppConfig` 加 `fatigue_model: FatigueModelConfig = field(default_factory=FatigueModelConfig)`。
- `main.py`：`--no-audio` 改成 `--audio`（`action="store_true"`, help "Enable local beep alerts (default off; the HMI is the voice)"），`config.alerts = AlertConfig(enable_audio=args.audio)`；新增 `--no-ml`（help "Disable the ML fatigue classifier and use thresholds only"），`config.fatigue_model.enabled = not args.no_ml`。
- `driver_monitor.py`：照 Interfaces 段落整合（import `FatigueClassifier`、`build_detection_payload_from_prediction`；`__init__` 建分類器、`self._last_ml_payload = None`、`self._current_path = ""`；`_note_path`；payload 選擇邏輯；`_apply_calibration` 與 `_reset_for_new_driver` 內 `self._fatigue_classifier.reset()`、`self._last_ml_payload = None`）。`_emit_features` 裡的 `hasattr(self, "_fatigue_classifier")` 條件現在可拿掉（屬性一定存在）。

- [ ] **Step 6: 跑測試確認通過**

Run: `.venv/bin/python -m pytest tests/ -q`
Expected: 全綠；`tests/test_ai_agent_client.py` 若有舊測試斷言 3 秒規則，改成新規則並在報告說明。

- [ ] **Step 7: 無模型檔時的啟動煙霧**

```bash
ls models/fatigue_cnn.pt 2>/dev/null || echo "尚無模型（預期）"
.venv/bin/python -c "
from config.settings import AppConfig
from src.monitoring.driver_monitor import DriverMonitor
c = AppConfig(); c.ai_agent.enabled = False
m = DriverMonitor(c, headless=True)
print('available =', m._fatigue_classifier.available, '| reason =', m._fatigue_classifier.fallback_reason)
"
```
Expected: `available = False | reason = model unavailable: ...`（沒有模型檔也能建構，走門檻路徑）。

---

### Task 6: 真資料抽特徵、訓練、報告（**等負責人資料到位**）

**Files:**
- Create（執行產物）: `ml/data/features/**`（CSV/JSON，commit）、`models/fatigue_cnn.pt`、`models/fatigue_cnn.json`、`ml/reports/fatigue_eval.md`（都 commit）

- [ ] **Step 1: 確認資料**

```bash
find ~/Downloads/UTA-RLDD -maxdepth 2 -type f | head; find ml/data/raw -type f 2>/dev/null | head
```
UTA 至少 4 位受試者、自錄至少 2 人×4 狀態才開跑；否則回報 BLOCKED 並列出缺什麼。

- [ ] **Step 2: 抽特徵（每支影片最多 180 秒，省時間）**

```bash
.venv/bin/python -m ml.extract_features --input ~/Downloads/UTA-RLDD --output ml/data/features --label-from uta --max-seconds 180
.venv/bin/python -m ml.extract_features --input ml/data/raw --output ml/data/features --label-from filename
```
記錄每支的幀數與 `face_found` 比例（`awk` 或 python 一行）；`face_found` < 50% 的影片列進報告（可能角度太偏，考慮剔除）。

- [ ] **Step 3: 訓練**

```bash
.venv/bin/python -m ml.train_fatigue --features ml/data/features --epochs 30
```
把印出的每類視窗數、test macro-F1（模型 vs baseline）、`ml/reports/fatigue_eval.md` 的兩個混淆矩陣抄進任務報告。**模型若輸給 baseline**：不要調到贏為止——先檢查資料量與標籤是否合理，報告如實寫，交由負責人決定（§2.1「先做做看」）。

- [ ] **Step 4: 即時煙霧（需要攝影機與人，交給負責人；實作者只準備指令）**

```bash
.venv/bin/python main.py --no-agent --log-level INFO
```
預期 log：`Fatigue classifier loaded`、校正完成後 `Detection path -> ml`；閉眼 2 秒以上畫面應出現 drowsiness。

- [ ] **Step 5: 影片回放端到端（實作者可做）**

挑一支 test 集受試者的 `10.*`（很睏）影片，用 headless 跑並把 payload 印出：
```bash
.venv/bin/python - <<'EOF'
from pathlib import Path
from ml.extract_features import extract_one  # 只為了借 headless 流程
EOF
```
（若 extract_one 不方便印 payload，寫一支 10 行的臨時腳本放 `/tmp`，用 `feature_sink` 直接餵 `FatigueClassifier` 並印每秒的 label／fatigue_index；把 20 行輸出貼進報告。）

---

### Task 7: README 與總驗證

**Files:**
- Modify: `brain1/README.md`

- [ ] **Step 1: README 新增章節「ML 駕駛狀態分類器（2026-10-02）」**
  1. 一段話：門檻路徑 vs ML 路徑、安全網規則、`--no-ml`、`--audio`（預設關音）。
  2. 資料流程：錄影 → 抽特徵 → 訓練 → 報告，四條指令照本計畫 T2/T4/T6。
  3. `/detect` 多送 `confidence`、`fatigue_index`；重送規則改每整數秒（A-1）。
  4. 報告位置 `ml/reports/fatigue_eval.md`；模型檔位置；不重訓也能跑（模型已隨 repo）。

- [ ] **Step 2: 總驗證**

```bash
.venv/bin/python -m pytest tests/ -q
grep -n "3\.0" src/integrations/ai_agent_client.py   # 預期無「> 3.0」規則
git -C /Users/garylin/Downloads/amsc-hackathon-cabin-ai/brain1 status --short
```

---

## 自我檢查

- 規格覆蓋：§2.1 輸入 9 欄（T1）、正規化沿用校正（T1）、視窗 90/stride 8（T1/T3）、1D-CNN（T4）、四類＋confidence＋fatigue_index（T4/T5）、訓練資料三來源→兩來源（T2/T6，NTHU 已取消）、照人切分（T3）、baseline 比較（T3/T4）、整合與安全網（T5）、訓練／抽特徵腳本（T2/T4）；§2.2 新欄位（T5）；A-1（T5）；A-2（T5）。
- 型別一致：`FrameFeatures.vector()` 9 欄順序＝`FEATURE_COLUMNS`＝`FatigueCNN` 輸入；`Prediction` 欄位在 T5 定義、`build_detection_payload_from_prediction` 讀同名欄位；`train()` 存的 meta 鍵與 `FatigueClassifier` 讀的鍵（`norm_mean/norm_std/classes/feature_columns`）一致；`load_bundle` 簽名 T4/T5 一致。
- 待定裁定（執行時）：GRU 變體（§2.1「當變體比較」）**不做**，記為延後——先把 CNN 跑通；要比較時再加 `--arch gru`。
