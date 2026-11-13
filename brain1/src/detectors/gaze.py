"""視線方向（虹膜位置）特徵與「視線離開路面」分心規則。2026-10-05 新增。

比喻：頭轉規則像看「車頭朝哪」，視線規則像看「方向盤上的手往哪打」——低頭看手機時頭幾乎不動，
但眼球往下轉，只量頭會漏掉。這裡量的是虹膜在眼眶裡的相對位置（0～1 的比例），
再減掉開機 2 秒校正時的「看路基準」，得到偏移量 gaze_dx／gaze_dy。

索引說明（查證過，見 tests/test_gaze.py 與 impl-report.md）：
- 專案的 LEFT_EYE_IDX＝[362, 385, 387, 263, 373, 380]（受試者左眼，影像右側），
  RIGHT_EYE_IDX＝[33, 160, 158, 133, 153, 144]（受試者右眼，影像左側），
  順序都是 [眼角 p1, 上眼皮 p2, 上眼皮 p3, 眼角 p4, 下眼皮 p5, 下眼皮 p6]。
- MediaPipe 478 點的虹膜：468–472 一組、473–477 一組（中心 468／473）。
  實際位置上 468 落在 33–133 之間（＝專案的 RIGHT_EYE），473 落在 362–263 之間（＝專案的 LEFT_EYE）。
  brief 寫「左虹膜 468–472」是另一種左右命名（影像左側），所以這裡**依幾何配對**，不依名稱：
  LEFT_EYE_IDX ↔ 473，RIGHT_EYE_IDX ↔ 468。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Optional, Sequence, Tuple

from src.detectors.eye_detector import LEFT_EYE_IDX, RIGHT_EYE_IDX

Point = Tuple[float, float]

# 依幾何配對的虹膜中心點（見檔頭說明）
LEFT_IRIS_CENTER = 473    # 落在 LEFT_EYE_IDX（362…263）眼眶內
RIGHT_IRIS_CENTER = 468   # 落在 RIGHT_EYE_IDX（33…133）眼眶內
MIN_LANDMARKS_WITH_IRIS = 478  # 少於 478 點＝模型沒輸出虹膜 → 視線不可用


@dataclass(frozen=True)
class GazeSample:
    """一幀的視線比例：h＝水平比（0＝影像左側眼角、1＝影像右側眼角，正視約 0.5），
    v＝垂直比（0＝上眼皮中點、1＝下眼皮中點；往下看會變大）。eyes＝用了幾隻眼（1 或 2）。"""
    h: float
    v: float
    eyes: int


def _project_ratio(p: Point, a: Point, b: Point) -> Optional[float]:
    """把點 p 投影到線段 a→b 上，回傳比例（0＝在 a、1＝在 b）。線段長度太短（退化）回 None。
    為什麼用投影而不是只比 x：頭稍微歪（roll）時眼角連線是斜的，投影才是「沿著眼睛方向」的位置。"""
    dx, dy = b[0] - a[0], b[1] - a[1]
    length_sq = dx * dx + dy * dy
    if length_sq < 1e-9:
        return None
    return ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / length_sq


def _mid(p: Point, q: Point) -> Point:
    return ((p[0] + q[0]) / 2.0, (p[1] + q[1]) / 2.0)


def eye_gaze_ratio(eye_pts: Sequence[Point], iris: Point) -> Optional[Tuple[float, float]]:
    """單眼的（水平比, 垂直比）。eye_pts 依 EAR 順序 [p1, p2, p3, p4, p5, p6]（像素座標）。

    水平：眼角連線上「影像左側那個眼角」當 0、右側當 1——兩眼用同一個方向，左右平均才有意義。
    垂直：上眼皮中點 (p2+p3)/2 當 0、下眼皮中點 (p5+p6)/2 當 1，等於用眼高正規化。
    任一方向退化（眼角重疊、眼高為 0）→ None（這隻眼不可用）。"""
    c1, c4 = eye_pts[0], eye_pts[3]
    start, end = (c1, c4) if c1[0] <= c4[0] else (c4, c1)   # 固定由影像左到右
    h = _project_ratio(iris, start, end)
    upper = _mid(eye_pts[1], eye_pts[2])
    lower = _mid(eye_pts[4], eye_pts[5])
    v = _project_ratio(iris, upper, lower)
    if h is None or v is None or not (math.isfinite(h) and math.isfinite(v)):
        return None
    return h, v


def compute_gaze(
    face_landmarks: Any,
    frame_shape: Tuple[int, ...],
    use_left_eye: bool = True,
    use_right_eye: bool = True,
) -> Optional[GazeSample]:
    """從一張臉的 478 點算視線比例。存取方式同 EyeDetector：face_landmarks.landmark[idx].x/.y × 寬高。
    任一眼不可用（呼叫端旗標為 False 或幾何退化）就只用另一眼；兩眼都不可用 → None。"""
    points = face_landmarks.landmark
    if len(points) < MIN_LANDMARKS_WITH_IRIS:
        return None
    h_px, w_px = frame_shape[:2]

    def px(idx: int) -> Point:
        lm = points[idx]
        return lm.x * w_px, lm.y * h_px   # 轉像素：寬高不等時直接用正規化座標會讓比例變形

    ratios = []
    for enabled, eye_idx, iris_idx in (
        (use_left_eye, LEFT_EYE_IDX, LEFT_IRIS_CENTER),
        (use_right_eye, RIGHT_EYE_IDX, RIGHT_IRIS_CENTER),
    ):
        if not enabled:
            continue
        r = eye_gaze_ratio([px(i) for i in eye_idx], px(iris_idx))
        if r is not None:
            ratios.append(r)
    if not ratios:
        return None
    return GazeSample(
        h=sum(r[0] for r in ratios) / len(ratios),
        v=sum(r[1] for r in ratios) / len(ratios),
        eyes=len(ratios),
    )


class GazeDistractionRule:
    """視線離開路面規則：|gaze_dx| > dx_threshold 或 gaze_dy > dy_threshold（往下看）連續 ≥ duration 秒。

    計時用時鐘（不數幀），所以 23 fps 與 30 fps 結果一致。
    - 條件不成立的幀：計時歸零、立刻解除（同離線評估的「連續」定義）。
    - 看不到視線的幀（兩眼不可用、沒校正基準、頭轉太大 |yaw| > max_head_yaw 交給頭轉規則）：
      這幀輸出 False，計時「暫停」不歸零；暫停超過 gap_reset_seconds 才歸零（同 EyeDetector 的缺幀處理）。
    """

    def __init__(
        self,
        dx_threshold: float = 0.12,
        dy_threshold: float = 0.10,
        duration_seconds: float = 1.0,
        max_head_yaw: float = 30.0,
        gap_reset_seconds: float = 0.40,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if duration_seconds <= 0:
            raise ValueError("duration_seconds must be greater than zero")
        self.dx_threshold = float(dx_threshold)
        self.dy_threshold = float(dy_threshold)
        self.duration_seconds = float(duration_seconds)
        self.max_head_yaw = float(max_head_yaw)
        self.gap_reset_seconds = float(gap_reset_seconds)
        self._clock = clock
        self._baseline: Optional[Tuple[float, float]] = None
        self._elapsed = 0.0
        self._last_obs: Optional[float] = None    # 上一個「看得到視線」的時間
        self._missing_since: Optional[float] = None

    # 校正基準
    @property
    def baseline(self) -> Optional[Tuple[float, float]]:
        return self._baseline

    def set_baseline(self, h: float, v: float) -> None:
        self._baseline = (float(h), float(v))
        self.reset_timer()

    def clear_baseline(self) -> None:
        self._baseline = None
        self.reset_timer()

    def offsets(self, gaze: Optional[GazeSample]) -> Tuple[float, float]:
        """(gaze_dx, gaze_dy)＝目前值 − 基準；沒視線或沒基準回 (NaN, NaN)。"""
        if gaze is None or self._baseline is None:
            return float("nan"), float("nan")
        return gaze.h - self._baseline[0], gaze.v - self._baseline[1]

    def condition(self, dx: float, dy: float) -> bool:
        """單幀條件（不含計時）。NaN 一律 False。"""
        return (abs(dx) > self.dx_threshold) or (dy > self.dy_threshold)

    # 計時
    @property
    def elapsed_seconds(self) -> float:
        return self._elapsed

    def reset_timer(self) -> None:
        self._elapsed = 0.0
        self._last_obs = None
        self._missing_since = None

    def _pause(self, now: float) -> None:
        if self._missing_since is None:
            self._missing_since = now
        if now - self._missing_since >= self.gap_reset_seconds:
            self.reset_timer()
        else:
            self._last_obs = now   # 暫停期間不累計：下一個可見幀從這裡重新量 dt

    def update(
        self,
        gaze: Optional[GazeSample],
        yaw: float = 0.0,
        pose_available: bool = True,
    ) -> dict:
        """餵一幀，回傳 {gaze_dx, gaze_dy, condition, is_distracted, elapsed_seconds, observable}。"""
        now = self._clock()
        dx, dy = self.offsets(gaze)
        head_too_far = pose_available and math.isfinite(yaw) and abs(yaw) > self.max_head_yaw
        observable = math.isfinite(dx) and math.isfinite(dy) and not head_too_far
        if not observable:
            self._pause(now)
            return {"gaze_dx": dx, "gaze_dy": dy, "condition": False, "is_distracted": False,
                    "elapsed_seconds": self._elapsed, "observable": False,
                    "trigger_seconds": self.duration_seconds}
        self._missing_since = None
        cond = self.condition(dx, dy)
        if cond:
            if self._last_obs is not None:
                self._elapsed += max(0.0, now - self._last_obs)
        else:
            self._elapsed = 0.0
        self._last_obs = now
        active = cond and self._elapsed >= self.duration_seconds - 1e-6   # 1e-6：浮點累加 30×(1/30) 可能是 0.99999
        return {"gaze_dx": dx, "gaze_dy": dy, "condition": cond, "is_distracted": active,
                "elapsed_seconds": self._elapsed, "observable": True,
                "trigger_seconds": self.duration_seconds}


def merge_gaze_into_pose(
    pose_result: dict, pose_available: bool, gaze_state: Optional[dict]
) -> Tuple[dict, bool]:
    """把視線規則與頭轉規則 OR 起來，輸出同一個 inattention（沿用 build_detection_payload 的頭姿欄位，不改判斷端契約）。
    頭轉已成立 → 原樣回傳（頭轉優先，duration 用頭轉的）；只有視線成立 → 回傳一份 is_distracted=True 的副本，
    duration 用視線計時，pose_available 視為 True（視線是另一顆感測器，頭姿不可用不代表沒分心）。"""
    head_on = pose_available and bool(pose_result.get("is_distracted", False))
    if head_on or not gaze_state or not gaze_state.get("is_distracted", False):
        return pose_result, pose_available
    merged = dict(pose_result)
    merged["is_distracted"] = True
    merged["distraction_source"] = "gaze"
    merged["distracted_duration_seconds"] = float(gaze_state.get("elapsed_seconds", 0.0))
    merged["distraction_trigger_seconds"] = float(gaze_state.get("trigger_seconds", 0.0))
    return merged, True
