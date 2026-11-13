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
    # 2026-10-03新增（路六A）：MediaPipe blendshape 眨眼係數（0=睜 1=閉），只進 CSV 供離線驗證，
    # 不進 FEATURE_COLUMNS（9 欄即時契約不變）；舊 CSV 沒這兩欄，讀取端補 NaN
    "blink_left", "blink_right",
) + (
    # 2026-10-05新增（視線規則）：虹膜視線比例與相對開機基準的偏移，只進 CSV 供離線評估，不進 FEATURE_COLUMNS；
    # 一律接在最後面，既有欄位位置不變。舊 CSV（16／18 欄）沒這五欄，讀取端補 NaN（gaze_available 補 0 語意＝不可用）
    "gaze_h", "gaze_v", "gaze_dx", "gaze_dy", "gaze_available",
)
GAZE_COLUMNS = CSV_COLUMNS[-5:]
# 歷代 CSV 欄數：16（原始）、18（+blink）、23（+gaze）；讀舊檔時用它判斷要補哪些欄
LEGACY_CSV_WIDTHS = (len(CSV_COLUMNS) - 7, len(CSV_COLUMNS) - 5, len(CSV_COLUMNS))

# 校正失敗時的替代值：一般人睜眼 EAR 約 0.30、閉嘴 MAR 約 0.24（settings.py 預設門檻反推：0.25/0.72、0.60/2.5）
DEFAULT_OPEN_EYE_EAR = 0.30
DEFAULT_CLOSED_MOUTH_MAR = 0.24
# 2026-10-02修正（計畫 3 最終審查 I-3）：實測 16 段中 12 段的校正閉嘴 MAR 只有 0.001~0.015，
# 拿來當分母 mar_norm 會放大幾十倍、訊號被分母雜訊淹沒；設下限 0.05（像除法前先給分母一個 deadband）
MIN_CLOSED_MOUTH_MAR = 0.05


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
    # 2026-10-03新增（路六A）：額外欄位、預設 NaN（沒臉／沒輸出 blendshape／舊流程都是 NaN），vector() 不含它
    blink_left: float = float("nan")
    blink_right: float = float("nan")
    # 2026-10-05新增（視線規則）：沒臉／眼睛不可用／沒校正基準時是 NaN；gaze_available＝這幀有算出視線比例（1/0）
    gaze_h: float = float("nan")
    gaze_v: float = float("nan")
    gaze_dx: float = float("nan")
    gaze_dy: float = float("nan")
    gaze_available: float = 0.0

    def vector(self) -> list[float]:
        return [float(getattr(self, name)) for name in FEATURE_COLUMNS]

    def row(self) -> list[float]:
        return [float(getattr(self, name)) for name in CSV_COLUMNS]


def features_from_results(
    t: float, eye_res: dict, mouth_res: dict, pose_res: dict, *,
    eye_available: bool, mouth_available: bool, pose_available: bool,
    face_found: bool, open_eye_ear: float, closed_mouth_mar: float,
    blink_left: float = float("nan"), blink_right: float = float("nan"),   # 2026-10-03新增（路六A）
    gaze: tuple | None = None,   # 2026-10-05新增：(gaze_h, gaze_v, gaze_dx, gaze_dy)；None＝這幀沒有視線
) -> FrameFeatures:
    # 正規化＝「除以這位駕駛自己的基準」：校正機制變成模型的前處理（§2.1），
    # 眼睛天生小的人 EAR 0.2 可能是睜眼，除以他的睜眼基準後就跟別人可比
    open_ref = open_eye_ear if open_eye_ear > 0 else DEFAULT_OPEN_EYE_EAR
    # 2026-10-02修正（I-3）：沒校正用預設 0.24；有校正但太小則夾到下限 0.05
    mouth_ref = max(closed_mouth_mar, MIN_CLOSED_MOUTH_MAR) if closed_mouth_mar > 0 else DEFAULT_CLOSED_MOUTH_MAR
    if not face_found:
        # 沒臉：全部填 0、旗標全 0，模型（與安全網）會知道這段不可信
        return FrameFeatures(t, *([0.0] * 9), 0.0, 0.0, 0.0, open_ref, mouth_ref, 0.0)   # 視線欄維持預設 NaN／0
    # 臉存在時：總是抽取原始值，available 旗標只標示感測器可靠性（不用它來決定是否讀值）
    left_ear = float(eye_res.get("left_ear", 0.0))
    right_ear = float(eye_res.get("right_ear", 0.0))
    mar = float(mouth_res.get("mar", 0.0))
    pitch = float(pose_res.get("pitch", 0.0))
    yaw = float(pose_res.get("yaw", 0.0))
    roll = float(pose_res.get("roll", 0.0))
    return FrameFeatures(
        t=float(t),
        left_ear_norm=left_ear / open_ref, right_ear_norm=right_ear / open_ref, mar_norm=mar / mouth_ref,
        pitch=pitch, yaw=yaw, roll=roll,
        eye_available=1.0 if eye_available else 0.0,
        mouth_available=1.0 if mouth_available else 0.0,
        pose_available=1.0 if pose_available else 0.0,
        left_ear=left_ear, right_ear=right_ear, mar=mar,
        open_eye_ear=open_ref, closed_mouth_mar=mouth_ref, face_found=1.0,
        blink_left=float(blink_left), blink_right=float(blink_right),
        **_gaze_fields(gaze),
    )


def _gaze_fields(gaze) -> dict:
    """2026-10-05新增：視線四個數字 → FrameFeatures 的五個欄位。h／v 有值才算 available；dx／dy 可為 NaN（還沒校正基準）。"""
    if gaze is None:
        return {}
    h, v, dx, dy = (float(x) for x in gaze)
    ok = h == h and v == v   # NaN != NaN
    return {"gaze_h": h, "gaze_v": v, "gaze_dx": dx, "gaze_dy": dy, "gaze_available": 1.0 if ok else 0.0}
