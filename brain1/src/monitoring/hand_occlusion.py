"""Region-level hand/face overlap assessment for graceful degradation."""

from dataclasses import dataclass
from typing import Any, Iterable, List, Sequence, Tuple

import cv2
import numpy as np

from src.detectors.eye_detector import LEFT_EYE_IDX, RIGHT_EYE_IDX
from src.detectors.head_pose_detector import HEAD_POSE_IDX, UPPER_FACE_IDX
from src.detectors.mouth_detector import MOUTH_HULL_IDX


@dataclass(frozen=True)
class DetectionAvailability:
    left_eye: bool = True
    right_eye: bool = True
    mouth: bool = True
    head_pose: bool = True
    nose: bool = True
    hand_over_face: bool = False

    @property
    def eye(self) -> bool:
        return self.left_eye or self.right_eye

    @property
    def fully_available(self) -> bool:
        return (
            self.left_eye and self.right_eye and self.mouth
            and self.head_pose and not self.hand_over_face
        )

    @property
    def paused_functions(self) -> List[str]:
        paused = []
        if not self.eye:
            paused.append("eye closure")
        elif not (self.left_eye and self.right_eye):
            paused.append("one eye (using visible eye)")
        if not self.mouth:
            paused.append("yawn")
        if not self.head_pose:
            paused.append("head pose")
        return paused


class HandOcclusionEvaluator:
    """Determine which face-dependent detectors remain trustworthy."""

    def __init__(
        self,
        region_overlap_threshold: float = 0.12,
        min_hand_face_area_ratio: float = 0.04,
    ) -> None:
        self.region_overlap_threshold = region_overlap_threshold
        self.min_hand_face_area_ratio = min_hand_face_area_ratio

    @staticmethod
    def _points(face_landmarks: Any, indices: Sequence[int]) -> np.ndarray:
        return np.array(
            [(face_landmarks.landmark[i].x, face_landmarks.landmark[i].y)
             for i in indices],
            dtype=np.float32,
        )

    @staticmethod
    def _expanded_rect(points: np.ndarray, padding: float) -> np.ndarray:
        lo = points.min(axis=0)
        hi = points.max(axis=0)
        size = np.maximum(hi - lo, 0.005)
        lo = np.clip(lo - size * padding, 0.0, 1.0)
        hi = np.clip(hi + size * padding, 0.0, 1.0)
        return np.array(
            [[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]],
            dtype=np.float32,
        )

    @staticmethod
    def _intersection_ratio(hand_hull: np.ndarray, region: np.ndarray) -> float:
        region_area = abs(float(cv2.contourArea(region)))
        if region_area <= 1e-9:
            return 0.0
        area, _ = cv2.intersectConvexConvex(hand_hull, region)
        return max(0.0, float(area)) / region_area

    @staticmethod
    def hand_hulls(multi_hand_landmarks: Iterable[Any]) -> List[np.ndarray]:
        hulls = []
        for hand in multi_hand_landmarks:
            points = np.array(
                [(lm.x, lm.y) for lm in hand.landmark], dtype=np.float32
            )
            if len(points) >= 3:
                hulls.append(cv2.convexHull(points))
        return hulls

    def evaluate(
        self, face_landmarks: Any, multi_hand_landmarks: Iterable[Any]
    ) -> DetectionAvailability:
        hands = list(multi_hand_landmarks)
        hulls = self.usable_hand_hulls(face_landmarks, hands)
        if not hulls:
            return DetectionAvailability()

        left_region = self._expanded_rect(
            self._points(face_landmarks, LEFT_EYE_IDX), 0.55
        )
        right_region = self._expanded_rect(
            self._points(face_landmarks, RIGHT_EYE_IDX), 0.55
        )
        mouth_region = self._expanded_rect(
            self._points(face_landmarks, MOUTH_HULL_IDX), 0.30
        )
        nose_region = self._expanded_rect(
            self._points(face_landmarks, [1, 2, 98, 327]), 0.35
        )
        face_region = self._expanded_rect(
            self._points(face_landmarks, HEAD_POSE_IDX), 0.12
        )
        all_face_points = np.array(
            [(lm.x, lm.y) for lm in face_landmarks.landmark], dtype=np.float32
        )
        full_face_hull = cv2.convexHull(all_face_points)
        upper_face_region = self._expanded_rect(
            self._points(face_landmarks, UPPER_FACE_IDX), 0.08
        )

        def covered(region: np.ndarray) -> bool:
            return any(
                self._intersection_ratio(hull, region)
                >= self.region_overlap_threshold
                for hull in hulls
            )

        left_covered = covered(left_region)
        right_covered = covered(right_region)
        mouth_covered = covered(mouth_region)
        nose_covered = covered(nose_region)
        # Calibration requires a completely clear face.  A hand touching the
        # cheek or forehead may not cover one of the small detector regions,
        # so also measure overlap against the complete Face Mesh silhouette.
        full_face_area = max(abs(float(cv2.contourArea(full_face_hull))), 1e-9)
        hand_over_face = covered(face_region)
        for hull in hulls:
            overlap_area, _ = cv2.intersectConvexConvex(hull, full_face_hull)
            hand_area = max(abs(float(cv2.contourArea(hull))), 1e-9)
            if (
                float(overlap_area) / full_face_area >= 0.02
                or float(overlap_area) / hand_area >= 0.15
            ):
                hand_over_face = True
                break

        # Mouth/chin coverage must not disable the upper-face pose fallback.
        # Head direction pauses only when the hand reaches required upper-face
        # landmarks (forehead, eyebrows, eyes, temples or nose bridge).
        head_available = not covered(upper_face_region)
        return DetectionAvailability(
            left_eye=not left_covered,
            right_eye=not right_covered,
            mouth=not mouth_covered,
            head_pose=head_available,
            nose=not nose_covered,
            hand_over_face=hand_over_face,
        )

    def usable_hand_hulls(
        self, face_landmarks: Any, multi_hand_landmarks: Iterable[Any]
    ) -> List[np.ndarray]:
        """Return genuine hand hulls after rejecting eye/glasses false hits."""
        hands = list(multi_hand_landmarks)
        hulls = self.hand_hulls(hands)
        if not hulls:
            return []

        # MediaPipe Hands can occasionally interpret a small eye/glasses
        # contour as a hand when the head is tilted upward.  Area is the safe
        # discriminator here.  Do not require the wrist to be outside the face
        # box: with a palm laid horizontally over both eyes, the detected wrist
        # can legitimately fall inside the (sometimes distorted) Face Mesh box.
        all_face_points = np.array(
            [(lm.x, lm.y) for lm in face_landmarks.landmark], dtype=np.float32
        )
        face_size = np.maximum(
            all_face_points.max(axis=0) - all_face_points.min(axis=0), 0.0
        )
        face_area = float(face_size[0] * face_size[1])
        min_hand_area = face_area * self.min_hand_face_area_ratio
        hulls = [
            hull for hull in hulls
            if abs(float(cv2.contourArea(hull))) >= min_hand_area
        ]
        return hulls
