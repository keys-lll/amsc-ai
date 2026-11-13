"""Training-free appearance check for non-hand facial obstructions.

Face Mesh can place plausible landmarks on top of a mask.  Geometry alone
therefore cannot prove that the pixels around those landmarks are visible
skin.  This module compares the chroma of the lower face with an adaptive
reference taken from the driver's forehead and ignores pixels covered by a
MediaPipe hand hull.  It deliberately reports an *unknown obstruction or
image-quality problem* rather than claiming to recognise an object class.
"""

import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Sequence

import cv2
import numpy as np

from src.detectors.duration_gate import TemporalHysteresisGate
# Stable forehead/temple points, kept away from the eyes and eyebrows.
SKIN_REFERENCE_IDX = [21, 54, 103, 67, 109, 10, 338, 297, 332, 284, 251]

# Convex lower-face area containing the nose, cheeks, mouth surround and chin.
LOWER_FACE_IDX = [50, 101, 205, 172, 152, 397, 425, 330, 280, 1]


@dataclass(frozen=True)
class FaceOcclusionResult:
    is_occluded: bool
    candidate: bool = False
    reason: str = ""
    skin_match_ratio: float = 1.0
    cool_chroma_fraction: float = 0.0
    usable_pixel_count: int = 0


class FaceOcclusionEvaluator:
    """Detect a sustained non-skin appearance over the lower face."""

    def __init__(
        self,
        min_skin_match_ratio: float = 0.48,
        chroma_distance_threshold: float = 24.0,
        min_usable_pixels: int = 80,
        max_cool_chroma_fraction: float = 0.38,
        cool_chroma_delta: float = 12.0,
        trigger_seconds: float = 0.30,
        recovery_seconds: float = 0.45,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.min_skin_match_ratio = float(min_skin_match_ratio)
        self.chroma_distance_threshold = float(chroma_distance_threshold)
        self.min_usable_pixels = int(min_usable_pixels)
        self.max_cool_chroma_fraction = float(max_cool_chroma_fraction)
        self.cool_chroma_delta = float(cool_chroma_delta)
        self._gate = TemporalHysteresisGate(
            trigger_seconds, recovery_seconds, clock
        )

    @staticmethod
    def _pixel_points(
        face_landmarks: Any, indices: Sequence[int], width: int, height: int
    ) -> np.ndarray:
        points = [
            (face_landmarks.landmark[i].x * width,
             face_landmarks.landmark[i].y * height)
            for i in indices
        ]
        return np.asarray(points, dtype=np.float32)

    @staticmethod
    def _fill_hull(mask: np.ndarray, points: np.ndarray, value: int) -> None:
        if len(points) < 3 or not np.isfinite(points).all():
            return
        hull = cv2.convexHull(np.rint(points).astype(np.int32))
        cv2.fillConvexPoly(mask, hull, value)

    def evaluate(
        self,
        frame: np.ndarray,
        face_landmarks: Any,
        hand_hulls: Iterable[np.ndarray] = (),
    ) -> FaceOcclusionResult:
        height, width = frame.shape[:2]
        reference_mask = np.zeros((height, width), dtype=np.uint8)
        target_mask = np.zeros((height, width), dtype=np.uint8)

        self._fill_hull(
            reference_mask,
            self._pixel_points(
                face_landmarks, SKIN_REFERENCE_IDX, width, height
            ),
            255,
        )
        self._fill_hull(
            target_mask,
            self._pixel_points(face_landmarks, LOWER_FACE_IDX, width, height),
            255,
        )

        face_width = float(np.ptp(
            [lm.x * width for lm in face_landmarks.landmark]
        ))
        dilation = max(3, int(round(face_width * 0.025)))
        if dilation % 2 == 0:
            dilation += 1
        # A detected hand is known rather than unknown.  Remove a slightly
        # expanded hand area from both appearance regions before measuring.
        for normalized_hull in hand_hulls:
            hull = np.asarray(normalized_hull, dtype=np.float32).reshape(-1, 2)
            pixel_hull = hull * np.array((width, height), dtype=np.float32)
            hand_mask = np.zeros_like(target_mask)
            self._fill_hull(hand_mask, pixel_hull, 255)
            hand_mask = cv2.dilate(
                hand_mask, np.ones((dilation, dilation), dtype=np.uint8)
            )
            target_mask[hand_mask > 0] = 0
            reference_mask[hand_mask > 0] = 0

        reference_count = int(np.count_nonzero(reference_mask))
        usable_count = int(np.count_nonzero(target_mask))
        if (
            reference_count < self.min_usable_pixels
            or usable_count < self.min_usable_pixels
        ):
            self._gate.pause()
            return FaceOcclusionResult(
                False,
                reason="Not enough visible face pixels for obstruction check",
                usable_pixel_count=usable_count,
            )

        # Cr/Cb is substantially less sensitive to shadows than raw BGR or Y.
        chroma = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)[:, :, 1:3].astype(
            np.float32
        )
        reference = chroma[reference_mask > 0]
        target = chroma[target_mask > 0]
        centre = np.median(reference, axis=0)
        mad = np.median(np.abs(reference - centre), axis=0)
        # Permit natural within-face colour variation while still separating
        # coloured fabric, paper, phones and other common obstructions.
        tolerance = np.maximum(
            self.chroma_distance_threshold, 4.0 * mad + 8.0
        )
        normalized_distance = np.sqrt(np.sum(
            ((target - centre) / tolerance) ** 2, axis=1
        ))
        skin_match_ratio = float(np.mean(normalized_distance <= 1.0))
        # Surgical masks are commonly blue/green.  In YCrCb that produces a
        # strong Cb-over-Cr signal which human skin does not.  This fallback is
        # independent of the adaptive forehead reference and catches cases in
        # which Face Mesh distorts the reference polygon around glasses/hair.
        cool_chroma_fraction = float(np.mean(
            (target[:, 1] - target[:, 0]) > self.cool_chroma_delta
        ))
        candidate = (
            skin_match_ratio < self.min_skin_match_ratio
            or cool_chroma_fraction > self.max_cool_chroma_fraction
        )
        blocked = self._gate.update(candidate, not candidate)
        reason = (
            "Unknown object or image-quality problem is covering the face"
            if blocked
            else (
                "Possible unknown object is covering the face"
                if candidate else ""
            )
        )
        return FaceOcclusionResult(
            blocked,
            candidate,
            reason,
            skin_match_ratio,
            cool_chroma_fraction,
            usable_count,
        )

    def pause(self) -> None:
        self._gate.pause()

    def reset(self) -> None:
        self._gate.reset()
