"""Per-driver and per-camera startup calibration."""

import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional

import numpy as np


@dataclass(frozen=True)
class CalibrationResult:
    """Adaptive thresholds and neutral camera-relative head orientation."""

    open_eye_ear: float
    ear_threshold: float
    closed_mouth_mar: float
    mar_threshold: float
    neutral_rotation: np.ndarray
    sample_count: int
    ear_calibrated: bool = True
    mar_calibrated: bool = True
    neutral_upper_face: Optional[np.ndarray] = None
    pose_calibrated: bool = True
    ear_sample_count: int = 0
    mar_sample_count: int = 0
    pose_sample_count: int = 0
    upper_face_sample_count: int = 0
    left_open_eye_ear: float = 0.0
    right_open_eye_ear: float = 0.0
    left_ear_threshold: float = 0.0
    right_ear_threshold: float = 0.0
    # 2026-10-05新增（視線規則）：開機 2 秒視線水平／垂直比的中位數＝「看路基準」；樣本不足時 gaze_calibrated=False
    gaze_h_baseline: float = float("nan")
    gaze_v_baseline: float = float("nan")
    gaze_calibrated: bool = False
    gaze_sample_count: int = 0


class StartupCalibrator:
    """Collect continuous valid face samples and derive adaptive parameters."""

    def __init__(
        self,
        duration_seconds: float = 2.0,
        min_samples: int = 15,
        missing_grace_seconds: float = 0.35,
        ear_threshold_ratio: float = 0.72,
        ear_threshold_min: float = 0.10,
        ear_threshold_max: float = 0.35,
        mar_threshold_ratio: float = 2.5,
        mar_threshold_min: float = 0.35,
        mar_threshold_max: float = 0.80,
        fallback_ear_threshold: float = 0.25,
        fallback_mar_threshold: float = 0.60,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if duration_seconds <= 0:
            raise ValueError("duration_seconds must be greater than zero")
        if min_samples <= 0:
            raise ValueError("min_samples must be greater than zero")
        if missing_grace_seconds < 0:
            raise ValueError("missing_grace_seconds cannot be negative")

        self.duration_seconds = float(duration_seconds)
        self.min_samples = int(min_samples)
        self.missing_grace_seconds = float(missing_grace_seconds)
        self.ear_threshold_ratio = ear_threshold_ratio
        self.ear_threshold_min = ear_threshold_min
        self.ear_threshold_max = ear_threshold_max
        self.mar_threshold_ratio = mar_threshold_ratio
        self.mar_threshold_min = mar_threshold_min
        self.mar_threshold_max = mar_threshold_max
        self.fallback_ear_threshold = fallback_ear_threshold
        self.fallback_mar_threshold = fallback_mar_threshold
        self._clock = clock

        self._started_at: Optional[float] = None
        self._missing_since: Optional[float] = None
        self._ear_samples: List[float] = []
        self._left_ear_samples: List[float] = []
        self._right_ear_samples: List[float] = []
        self._mar_samples: List[float] = []
        self._rotation_samples: List[np.ndarray] = []
        self._upper_face_samples: List[np.ndarray] = []
        self._gaze_samples: List[tuple] = []   # 2026-10-05新增：(h, v)
        self._result: Optional[CalibrationResult] = None

    @property
    def is_complete(self) -> bool:
        return self._result is not None

    @property
    def has_started(self) -> bool:
        return self._started_at is not None

    @property
    def sample_count(self) -> int:
        return max(len(self._rotation_samples), len(self._upper_face_samples))

    @property
    def result(self) -> Optional[CalibrationResult]:
        return self._result

    @property
    def elapsed_seconds(self) -> float:
        if self._started_at is None:
            return 0.0
        return min(self.duration_seconds, self._clock() - self._started_at)

    @property
    def remaining_seconds(self) -> float:
        return max(0.0, self.duration_seconds - self.elapsed_seconds)

    @property
    def progress(self) -> float:
        return min(1.0, self.elapsed_seconds / self.duration_seconds)

    def observe(
        self,
        eye_result: Dict[str, Any],
        mouth_result: Dict[str, Any],
        pose_result: Dict[str, Any],
        use_eye: bool = True,
        use_mouth: bool = True,
        use_pose: bool = True,
        gaze: Optional[tuple] = None,
    ) -> bool:
        """Add one valid observation and finish when time/sample goals are met."""
        if self.is_complete:
            return True

        rotation = pose_result.get("rotation_matrix")
        upper_face = pose_result.get("upper_face_points")
        pose_usable = use_pose and pose_result.get("success") and rotation is not None
        upper_usable = upper_face is not None
        if not pose_usable and not upper_usable:
            self.handle_missing_face()
            return False

        now = self._clock()
        self._missing_since = None
        if self._started_at is None:
            self._started_at = now

        if use_eye:
            average_ear = float(eye_result["avg_ear"])
            self._ear_samples.append(average_ear)
            self._left_ear_samples.append(
                float(eye_result.get("left_ear", average_ear))
            )
            self._right_ear_samples.append(
                float(eye_result.get("right_ear", average_ear))
            )
        if use_mouth:
            self._mar_samples.append(float(mouth_result["mar"]))
        # 2026-10-05新增：gaze＝(h, v)；None（這幀沒算出視線）就不收，不影響其他校正
        if gaze is not None and all(np.isfinite(gaze[:2])):
            self._gaze_samples.append((float(gaze[0]), float(gaze[1])))
        if pose_usable:
            self._rotation_samples.append(
                np.asarray(rotation, dtype=np.float64).copy()
            )
        if upper_usable:
            self._upper_face_samples.append(
                np.asarray(upper_face, dtype=np.float64).copy()
            )

        elapsed = now - self._started_at
        if elapsed >= self.duration_seconds and self.sample_count >= self.min_samples:
            self._result = self._build_result()
            return True
        return False

    def handle_missing_face(self) -> None:
        """Reset only after a sustained gap, ignoring isolated bad frames."""
        if self.is_complete or self._started_at is None:
            return
        now = self._clock()
        if self._missing_since is None:
            self._missing_since = now
        if now - self._missing_since < self.missing_grace_seconds:
            return
        self._started_at = None
        self._ear_samples.clear()
        self._left_ear_samples.clear()
        self._right_ear_samples.clear()
        self._mar_samples.clear()
        self._rotation_samples.clear()
        self._upper_face_samples.clear()
        self._gaze_samples.clear()

    def reject_obstructed_face(self) -> None:
        """Immediately discard calibration data captured around an obstruction.

        Unlike an isolated dropped frame, an obstruction can make Face Mesh
        return stable but invented landmarks.  None of the surrounding samples
        are safe to retain, and the progress bar must visibly restart.
        """
        if self.is_complete:
            return
        self._started_at = None
        self._missing_since = None
        self._ear_samples.clear()
        self._left_ear_samples.clear()
        self._right_ear_samples.clear()
        self._mar_samples.clear()
        self._rotation_samples.clear()
        self._upper_face_samples.clear()
        self._gaze_samples.clear()

    def _build_result(self) -> CalibrationResult:
        # An upper percentile ignores ordinary blinks and estimates naturally
        # open eyes. A lower percentile avoids brief mouth movements.
        ear_calibrated = len(self._ear_samples) >= self.min_samples
        mar_calibrated = len(self._mar_samples) >= self.min_samples
        open_eye_ear = (
            float(np.percentile(self._ear_samples, 80))
            if ear_calibrated else 0.0
        )
        left_open_eye_ear = (
            float(np.percentile(self._left_ear_samples, 80))
            if ear_calibrated else 0.0
        )
        right_open_eye_ear = (
            float(np.percentile(self._right_ear_samples, 80))
            if ear_calibrated else 0.0
        )
        closed_mouth_mar = (
            float(np.percentile(self._mar_samples, 20))
            if mar_calibrated else 0.0
        )

        ear_threshold = float(np.clip(
            (open_eye_ear * self.ear_threshold_ratio
             if ear_calibrated else self.fallback_ear_threshold),
            self.ear_threshold_min,
            self.ear_threshold_max,
        ))
        mar_threshold = float(np.clip(
            (closed_mouth_mar * self.mar_threshold_ratio
             if mar_calibrated else self.fallback_mar_threshold),
            self.mar_threshold_min,
            self.mar_threshold_max,
        ))
        left_ear_threshold = float(np.clip(
            left_open_eye_ear * self.ear_threshold_ratio
            if ear_calibrated else self.fallback_ear_threshold,
            self.ear_threshold_min,
            self.ear_threshold_max,
        ))
        right_ear_threshold = float(np.clip(
            right_open_eye_ear * self.ear_threshold_ratio
            if ear_calibrated else self.fallback_ear_threshold,
            self.ear_threshold_min,
            self.ear_threshold_max,
        ))

        # Use a geodesic medoid to identify a stable cluster, reject rotations
        # outside a robust MAD envelope, then project the inlier mean to SO(3).
        # This retains coupled 3-D rotation math while ignoring brief glances.
        neutral_rotation = self._robust_rotation(self._rotation_samples)
        pose_calibrated = neutral_rotation is not None
        if neutral_rotation is None:
            neutral_rotation = np.eye(3)

        neutral_upper_face = None
        upper_face_inliers = self._robust_array_inliers(self._upper_face_samples)
        if len(upper_face_inliers) >= self.min_samples:
            neutral_upper_face = np.mean(upper_face_inliers, axis=0)
            neutral_upper_face -= neutral_upper_face.mean(axis=0, keepdims=True)
            scale = float(np.sqrt(np.mean(np.sum(neutral_upper_face ** 2, axis=1))))
            if scale > 1e-9:
                neutral_upper_face /= scale

        # 2026-10-05新增：中位數不怕開機時偶爾瞄一下後照鏡（少數離群值拉不動它）
        gaze_calibrated = len(self._gaze_samples) >= self.min_samples
        gaze_arr = np.asarray(self._gaze_samples, dtype=np.float64).reshape(-1, 2)
        gaze_h_baseline = float(np.median(gaze_arr[:, 0])) if gaze_calibrated else float("nan")
        gaze_v_baseline = float(np.median(gaze_arr[:, 1])) if gaze_calibrated else float("nan")

        return CalibrationResult(
            open_eye_ear=open_eye_ear,
            ear_threshold=ear_threshold,
            closed_mouth_mar=closed_mouth_mar,
            mar_threshold=mar_threshold,
            neutral_rotation=neutral_rotation,
            sample_count=self.sample_count,
            ear_calibrated=ear_calibrated,
            mar_calibrated=mar_calibrated,
            neutral_upper_face=neutral_upper_face,
            pose_calibrated=pose_calibrated,
            ear_sample_count=len(self._ear_samples),
            mar_sample_count=len(self._mar_samples),
            pose_sample_count=len(self._rotation_samples),
            upper_face_sample_count=len(self._upper_face_samples),
            left_open_eye_ear=left_open_eye_ear,
            right_open_eye_ear=right_open_eye_ear,
            left_ear_threshold=left_ear_threshold,
            right_ear_threshold=right_ear_threshold,
            gaze_h_baseline=gaze_h_baseline,
            gaze_v_baseline=gaze_v_baseline,
            gaze_calibrated=gaze_calibrated,
            gaze_sample_count=len(self._gaze_samples),
        )

    @staticmethod
    def _mad_inlier_mask(distances: np.ndarray) -> np.ndarray:
        """Return a conservative median-absolute-deviation inlier mask."""
        median = float(np.median(distances))
        mad = float(np.median(np.abs(distances - median)))
        spread = 1.4826 * mad
        cutoff = median + max(3.0 * spread, 1e-9)
        return distances <= cutoff

    def _robust_rotation(self, samples: List[np.ndarray]) -> Optional[np.ndarray]:
        if len(samples) < self.min_samples:
            return None

        rotations = np.asarray(samples, dtype=np.float64)
        count = len(rotations)
        distances = np.zeros((count, count), dtype=np.float64)
        for i in range(count):
            for j in range(i + 1, count):
                relative = rotations[i].T @ rotations[j]
                cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
                angle = float(np.arccos(cosine))
                distances[i, j] = distances[j, i] = angle

        medoid_index = int(np.argmin(np.median(distances, axis=1)))
        inlier_mask = self._mad_inlier_mask(distances[medoid_index])
        if int(np.count_nonzero(inlier_mask)) < self.min_samples:
            return None

        mean_rotation = np.mean(rotations[inlier_mask], axis=0)
        u, _, vt = np.linalg.svd(mean_rotation)
        rotation = u @ vt
        if np.linalg.det(rotation) < 0:
            u[:, -1] *= -1
            rotation = u @ vt
        return rotation

    def _robust_array_inliers(self, samples: List[np.ndarray]) -> np.ndarray:
        if len(samples) < self.min_samples:
            return np.empty((0,), dtype=np.float64)
        arrays = np.asarray(samples, dtype=np.float64)
        flattened = arrays.reshape(len(arrays), -1)
        pairwise = np.linalg.norm(
            flattened[:, None, :] - flattened[None, :, :], axis=2
        )
        medoid_index = int(np.argmin(np.median(pairwise, axis=1)))
        return arrays[self._mad_inlier_mask(pairwise[medoid_index])]
