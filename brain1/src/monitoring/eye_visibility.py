"""Conservative RGB-camera eye visibility checks for dark lenses and glare."""

import time
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Sequence, Tuple

import cv2
import numpy as np

from src.detectors.duration_gate import TemporalHysteresisGate
from src.detectors.eye_detector import LEFT_EYE_IDX, RIGHT_EYE_IDX


class EyeVisibilityState(str, Enum):
    VISIBLE = "visible"
    PARTIALLY_VISIBLE = "partially_visible"
    SUNGLASSES_OR_GLARE = "sunglasses_or_glare"


@dataclass(frozen=True)
class EyeVisibilityResult:
    left_visible: bool
    right_visible: bool
    state: EyeVisibilityState
    reason: str
    left_brightness_ratio: float
    right_brightness_ratio: float
    left_reliable_now: bool
    right_reliable_now: bool


class EyeVisibilityEvaluator:
    """Pause EAR when an RGB image contains insufficient eye evidence.

    This deliberately reports ``sunglasses or glare`` rather than claiming a
    semantic sunglasses classification. An opaque lens cannot reveal eye
    state to a normal RGB camera.
    """

    def __init__(
        self,
        min_brightness_ratio: float = 0.50,
        max_dark_pixel_ratio: float = 0.70,
        max_glare_pixel_ratio: float = 0.30,
        trigger_seconds: float = 0.30,
        recovery_seconds: float = 0.50,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.min_brightness_ratio = min_brightness_ratio
        self.max_dark_pixel_ratio = max_dark_pixel_ratio
        self.max_glare_pixel_ratio = max_glare_pixel_ratio
        self._left_gate = TemporalHysteresisGate(
            trigger_seconds, recovery_seconds, clock
        )
        self._right_gate = TemporalHysteresisGate(
            trigger_seconds, recovery_seconds, clock
        )

    @staticmethod
    def _pixel_points(
        face_landmarks: Any, indices: Sequence[int], shape: Tuple[int, ...]
    ) -> np.ndarray:
        h, w = shape[:2]
        return np.array(
            [(face_landmarks.landmark[i].x * w,
              face_landmarks.landmark[i].y * h) for i in indices],
            dtype=np.float64,
        )

    @classmethod
    def _eye_roi(
        cls, gray: np.ndarray, face_landmarks: Any, indices: Sequence[int]
    ) -> np.ndarray:
        points = cls._pixel_points(face_landmarks, indices, gray.shape)
        lo, hi = points.min(axis=0), points.max(axis=0)
        size = np.maximum(hi - lo, (4.0, 3.0))
        # Include the full lens area, not only the narrow eyelid contour.
        lo -= size * np.array((0.35, 1.8))
        hi += size * np.array((0.35, 1.8))
        h, w = gray.shape[:2]
        x1, y1 = np.maximum(lo.astype(int), (0, 0))
        x2, y2 = np.minimum(np.ceil(hi).astype(int), (w, h))
        return gray[y1:y2, x1:x2]

    @staticmethod
    def _face_reference(gray: np.ndarray, face_landmarks: Any) -> float:
        h, w = gray.shape[:2]
        points = np.array(
            [(lm.x * w, lm.y * h) for lm in face_landmarks.landmark],
            dtype=np.float64,
        )
        lo = np.maximum(points.min(axis=0).astype(int), (0, 0))
        hi = np.minimum(np.ceil(points.max(axis=0)).astype(int), (w, h))
        roi = gray[lo[1]:hi[1], lo[0]:hi[0]]
        return max(1.0, float(np.median(roi))) if roi.size else 1.0

    def _metrics(self, roi: np.ndarray, reference: float):
        if roi.size == 0:
            return 0.0, 1.0, 0.0
        ratio = float(np.mean(roi)) / reference
        dark_limit = max(25.0, reference * 0.45)
        dark_fraction = float(np.mean(roi < dark_limit))
        glare_fraction = float(np.mean(roi > 245))
        return ratio, dark_fraction, glare_fraction

    def evaluate(
        self, frame: np.ndarray, face_landmarks: Any
    ) -> EyeVisibilityResult:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        reference = self._face_reference(gray, face_landmarks)
        left = self._metrics(
            self._eye_roi(gray, face_landmarks, LEFT_EYE_IDX), reference
        )
        right = self._metrics(
            self._eye_roi(gray, face_landmarks, RIGHT_EYE_IDX), reference
        )

        def unavailable(metrics) -> bool:
            ratio, dark_fraction, glare_fraction = metrics
            return (
                ratio < self.min_brightness_ratio
                or dark_fraction > self.max_dark_pixel_ratio
                or glare_fraction > self.max_glare_pixel_ratio
            )

        left_bad = unavailable(left)
        right_bad = unavailable(right)
        left_blocked = self._left_gate.update(left_bad, not left_bad)
        right_blocked = self._right_gate.update(right_bad, not right_bad)
        left_visible, right_visible = not left_blocked, not right_blocked

        if left_visible and right_visible:
            state = EyeVisibilityState.VISIBLE
            reason = ""
        elif left_visible or right_visible:
            state = EyeVisibilityState.PARTIALLY_VISIBLE
            reason = "One eye is obscured by dark lenses or glare"
        else:
            state = EyeVisibilityState.SUNGLASSES_OR_GLARE
            reason = "Eye status unavailable: sunglasses or strong glare"

        return EyeVisibilityResult(
            left_visible, right_visible, state, reason, left[0], right[0],
            not left_bad, not right_bad,
        )

    def pause(self) -> None:
        self._left_gate.pause()
        self._right_gate.pause()

    def reset(self) -> None:
        self._left_gate.reset()
        self._right_gate.reset()
