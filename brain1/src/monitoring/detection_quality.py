"""Frame and face-geometry checks used before safety-event classification."""

from dataclasses import dataclass
from enum import Enum
from typing import Any

import cv2
import numpy as np


class DetectionQualityState(str, Enum):
    GOOD = "good"
    NO_DRIVER = "no_driver"
    FACE_OCCLUDED = "face_occluded"
    LOW_QUALITY = "low_quality"


@dataclass(frozen=True)
class DetectionQualityResult:
    state: DetectionQualityState
    reason: str = ""
    brightness: float = 0.0
    blur_variance: float = 0.0

    @property
    def is_reliable(self) -> bool:
        return self.state is DetectionQualityState.GOOD


class DetectionQualityEvaluator:
    """Reject frames that cannot safely support an alert decision.

    These are deliberately explainable checks. They do not claim to identify
    every possible face obstruction; unstable geometry is additionally
    rejected by the head-pose reprojection check.
    """

    def __init__(
        self,
        min_face_width_ratio: float = 0.08,
        min_face_height_ratio: float = 0.13,
        edge_margin_ratio: float = 0.005,
        min_brightness: float = 15.0,
        max_brightness: float = 250.0,
        min_blur_variance: float = 20.0,
    ) -> None:
        self.min_face_width_ratio = min_face_width_ratio
        self.min_face_height_ratio = min_face_height_ratio
        self.edge_margin_ratio = edge_margin_ratio
        self.min_brightness = min_brightness
        self.max_brightness = max_brightness
        self.min_blur_variance = min_blur_variance

    def no_driver(self) -> DetectionQualityResult:
        return DetectionQualityResult(
            DetectionQualityState.NO_DRIVER, "No driver face detected"
        )

    def evaluate(
        self, frame: np.ndarray, face_landmarks: Any
    ) -> DetectionQualityResult:
        h, w = frame.shape[:2]
        points = np.array(
            [(lm.x, lm.y) for lm in face_landmarks.landmark], dtype=np.float64
        )
        if points.size == 0 or not np.isfinite(points).all():
            return DetectionQualityResult(
                DetectionQualityState.LOW_QUALITY, "Face landmarks are unstable"
            )

        min_x, min_y = points.min(axis=0)
        max_x, max_y = points.max(axis=0)
        face_w, face_h = max_x - min_x, max_y - min_y

        margin = self.edge_margin_ratio
        if min_x <= margin or min_y <= margin or max_x >= 1 - margin or max_y >= 1 - margin:
            return DetectionQualityResult(
                DetectionQualityState.FACE_OCCLUDED,
                "Full face is not visible inside the frame",
            )
        if face_w < self.min_face_width_ratio or face_h < self.min_face_height_ratio:
            return DetectionQualityResult(
                DetectionQualityState.LOW_QUALITY,
                "Face is too small for reliable eye and mouth analysis",
            )

        x1 = max(0, int(min_x * w))
        y1 = max(0, int(min_y * h))
        x2 = min(w, int(max_x * w) + 1)
        y2 = min(h, int(max_y * h) + 1)
        roi = frame[y1:y2, x1:x2]
        if roi.size == 0:
            return DetectionQualityResult(
                DetectionQualityState.LOW_QUALITY, "Face region is unavailable"
            )

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        if brightness < self.min_brightness:
            reason = "Face is too dark"
        elif brightness > self.max_brightness:
            reason = "Face is overexposed"
        elif blur_variance < self.min_blur_variance:
            reason = "Face image is blurred or lacks detail"
        else:
            return DetectionQualityResult(
                DetectionQualityState.GOOD, brightness=brightness,
                blur_variance=blur_variance
            )
        return DetectionQualityResult(
            DetectionQualityState.LOW_QUALITY, reason, brightness, blur_variance
        )
