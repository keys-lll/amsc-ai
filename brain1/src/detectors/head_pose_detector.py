"""
src/detectors/head_pose_detector.py
=====================================
3-DOF head pose estimation (pitch, yaw, roll) using the
Perspective-n-Point (PnP) algorithm with six MediaPipe
facial anchor points and a canonical 3-D face model.

Outputs pitch / yaw / roll in degrees and a distraction flag
when any angle exceeds its configured threshold.
"""

import logging
import math
import time
from typing import Any, Callable, Dict, Tuple

import cv2
import numpy as np

from src.detectors.duration_gate import TemporalHysteresisGate
from src.detectors.smoothing import AngleEMA

logger = logging.getLogger(__name__)

# Six stable MediaPipe FaceMesh landmark indices for PnP
HEAD_POSE_IDX = [
    1,    # Nose tip
    152,  # Chin
    226,  # Left eye — outer corner
    446,  # Right eye — outer corner
    57,   # Left mouth corner
    287,  # Right mouth corner
]

# Stable upper-face landmarks that remain usable when the lower face is blocked.
UPPER_FACE_IDX = [
    10, 67, 297,       # forehead
    70, 105, 334, 300, # eyebrows
    33, 133, 362, 263, # eye corners
    127, 356,          # temples
    168, 6,            # upper nose bridge
]

# Corresponding canonical 3-D face model points (millimetres, origin = nose tip)
FACE_3D_MODEL = np.array(
    [
        (0.0,    0.0,    0.0),       # Nose tip
        (0.0,  -330.0,  -65.0),      # Chin
        (-225.0, 170.0, -135.0),     # Left eye outer corner
        (225.0,  170.0, -135.0),     # Right eye outer corner
        (-150.0, -150.0, -125.0),    # Left mouth corner
        (150.0,  -150.0, -125.0),    # Right mouth corner
    ],
    dtype=np.float64,
)


class HeadPoseDetector:
    """
    Estimates head pose (pitch, yaw, roll) from MediaPipe face landmarks.

    Uses ``cv2.solvePnP`` (ITERATIVE) with an approximate camera matrix
    derived from the frame dimensions.  While not as accurate as a
    calibrated camera, this approach is hardware-agnostic and sufficient
    for driver monitoring purposes.

    Args:
        pitch_threshold: Alert if |pitch| exceeds this value (degrees).
        yaw_threshold:   Alert if |yaw|   exceeds this value (degrees).
        roll_threshold:  Alert if |roll|  exceeds this value (degrees).
        distraction_duration_seconds: Time above threshold before alert fires.
    """

    def __init__(
        self,
        pitch_threshold: float = 20.0,
        yaw_threshold: float = 30.0,
        roll_threshold: float = 20.0,
        distraction_duration_seconds: float = 0.5,
        recovery_duration_seconds: float = 0.5,
        hysteresis_degrees: float = 5.0,
        smoothing_alpha: float = 0.30,
        max_reprojection_error_ratio: float = 0.15,
        observation_gap_reset_seconds: float = 0.4,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.pitch_threshold = pitch_threshold
        self.yaw_threshold = yaw_threshold
        self.roll_threshold = roll_threshold
        self.distraction_duration_seconds = distraction_duration_seconds
        self.recovery_duration_seconds = recovery_duration_seconds
        self.hysteresis_degrees = hysteresis_degrees
        self.max_reprojection_error_ratio = max_reprojection_error_ratio
        self.observation_gap_reset_seconds = observation_gap_reset_seconds
        self._duration_gate = TemporalHysteresisGate(
            distraction_duration_seconds, recovery_duration_seconds, clock
        )
        self._pitch_filter = AngleEMA(smoothing_alpha)
        self._yaw_filter = AngleEMA(smoothing_alpha)
        self._roll_filter = AngleEMA(smoothing_alpha)
        self._neutral_rotation = None
        self._neutral_upper_face = None
        self._last_pose_mode = None

    # Private helpers

    @staticmethod
    def _camera_matrix(frame_shape: Tuple[int, ...]) -> np.ndarray:
        """Build an approximate pinhole camera matrix from frame dimensions."""
        h, w = frame_shape[:2]
        f = w  # Approximate focal length = image width
        cx, cy = w / 2.0, h / 2.0
        return np.array(
            [[f, 0, cx], [0, f, cy], [0, 0, 1]], dtype=np.float64
        )

    @staticmethod
    def _rotation_to_euler(R: np.ndarray) -> Tuple[float, float, float]:
        """
        Convert a 3×3 rotation matrix to Euler angles (pitch, yaw, roll)
        in degrees.

        Returns:
            (pitch, yaw, roll) in degrees.
        """
        sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
        singular = sy < 1e-6

        if not singular:
            x = math.atan2(R[2, 1], R[2, 2])
            y = math.atan2(-R[2, 0], sy)
            z = math.atan2(R[1, 0], R[0, 0])
        else:
            x = math.atan2(-R[1, 2], R[1, 1])
            y = math.atan2(-R[2, 0], sy)
            z = 0.0

        pitch = HeadPoseDetector._normalize_frontal_pitch(math.degrees(x))
        yaw = HeadPoseDetector._wrap_angle(math.degrees(y))
        roll = HeadPoseDetector._wrap_angle(math.degrees(z))
        return pitch, yaw, roll

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        """Wrap an angle to the half-open range [-180, 180)."""
        return (angle + 180.0) % 360.0 - 180.0

    @staticmethod
    def _normalize_frontal_pitch(pitch: float) -> float:
        """Map solvePnP's frontal ±180° pitch representation near zero.

        The canonical face model uses an upward-positive Y axis while OpenCV
        image coordinates point downward.  As a result, a frontal face can be
        represented as a rotation close to ±180° around X.  Folding that
        representation around the ±180° boundary produces the intuitive
        signed deviation from a frontal pose.
        """
        wrapped = HeadPoseDetector._wrap_angle(pitch)
        if wrapped > 90.0:
            return 180.0 - wrapped
        if wrapped < -90.0:
            return -180.0 - wrapped
        return wrapped

    # Main processing

    def _prepare_pose_mode(self, pose_mode: str) -> None:
        """Prevent filters and alert evidence crossing estimator boundaries."""
        if self._last_pose_mode is not None and self._last_pose_mode != pose_mode:
            self._duration_gate.reset()
            self._pitch_filter.reset()
            self._yaw_filter.reset()
            self._roll_filter.reset()
        self._last_pose_mode = pose_mode

    @staticmethod
    def extract_upper_face_points(
        face_landmarks: Any, frame_shape: Tuple[int, ...]
    ) -> np.ndarray:
        """Return centered, scale-normalized 3-D upper-face landmarks."""
        h, w = frame_shape[:2]
        points = np.array(
            [(face_landmarks.landmark[i].x * w,
              face_landmarks.landmark[i].y * h,
              face_landmarks.landmark[i].z * w)
             for i in UPPER_FACE_IDX],
            dtype=np.float64,
        )
        points -= points.mean(axis=0, keepdims=True)
        scale = float(np.sqrt(np.mean(np.sum(points ** 2, axis=1))))
        if scale <= 1e-9:
            raise ValueError("Upper-face landmarks have zero scale")
        return points / scale

    def process_upper_face(
        self,
        face_landmarks: Any,
        frame_shape: Tuple[int, ...],
        ignore_eye_landmarks: bool = False,
        arrow_origin: str = "eyes",
    ) -> Dict[str, Any]:
        """Estimate relative head rotation without nose tip, mouth or chin."""
        if self._neutral_upper_face is None:
            self._duration_gate.pause()
            return {
                "success": False, "quality_valid": False,
                "quality_reason": "Upper-face pose has not been calibrated",
                "pose_mode": "unavailable", "pitch": 0.0, "yaw": 0.0,
                "roll": 0.0, "is_distracted": self._duration_gate.is_active,
                "distracted_duration_seconds": self._duration_gate.elapsed_seconds,
                "distraction_trigger_seconds": self._duration_gate.target_seconds,
                "timer_phase": self._duration_gate.phase,
            }

        try:
            current = self.extract_upper_face_points(face_landmarks, frame_shape)
        except ValueError:
            self._duration_gate.pause()
            return {
                "success": False, "quality_valid": False,
                "quality_reason": "Upper-face landmarks are unstable",
                "pose_mode": "unavailable", "pitch": 0.0, "yaw": 0.0,
                "roll": 0.0, "is_distracted": self._duration_gate.is_active,
                "distracted_duration_seconds": self._duration_gate.elapsed_seconds,
                "distraction_trigger_seconds": self._duration_gate.target_seconds,
                "timer_phase": self._duration_gate.phase,
            }

        neutral = self._neutral_upper_face
        if ignore_eye_landmarks:
            keep = np.array(
                [idx not in {33, 133, 362, 263} for idx in UPPER_FACE_IDX]
            )
            neutral = neutral[keep]
            current = current[keep]

        covariance = neutral.T @ current
        u, _, vt = np.linalg.svd(covariance)
        rotation = vt.T @ u.T
        if np.linalg.det(rotation) < 0:
            vt[-1, :] *= -1
            rotation = vt.T @ u.T
        aligned = neutral @ rotation.T
        residual = float(np.sqrt(np.mean(np.sum((aligned - current) ** 2, axis=1))))
        if residual > 0.35:
            self._duration_gate.pause()
            return {
                "success": False, "quality_valid": False,
                "quality_reason": "Upper-face geometry is unstable",
                "pose_mode": "unavailable", "pitch": 0.0, "yaw": 0.0,
                "roll": 0.0, "upper_face_residual": residual,
                "is_distracted": self._duration_gate.is_active,
                "distracted_duration_seconds": self._duration_gate.elapsed_seconds,
                "distraction_trigger_seconds": self._duration_gate.target_seconds,
                "timer_phase": self._duration_gate.phase,
            }

        self._prepare_pose_mode("upper_face")
        raw_pitch, raw_yaw, raw_roll = self._rotation_to_euler(rotation)
        pitch = self._pitch_filter.update(raw_pitch)
        yaw = self._yaw_filter.update(raw_yaw)
        roll = self._roll_filter.update(raw_roll)
        above_threshold = (
            abs(pitch) > self.pitch_threshold
            or abs(yaw) > self.yaw_threshold
            or abs(roll) > self.roll_threshold
        )
        recovery = (
            abs(pitch) < max(0.0, self.pitch_threshold - self.hysteresis_degrees)
            and abs(yaw) < max(0.0, self.yaw_threshold - self.hysteresis_degrees)
            and abs(roll) < max(0.0, self.roll_threshold - self.hysteresis_degrees)
        )
        is_distracted = self._duration_gate.update(above_threshold, recovery)

        h, w = frame_shape[:2]
        left = face_landmarks.landmark[33]
        right = face_landmarks.landmark[263]
        if arrow_origin == "nose":
            origin = face_landmarks.landmark[1]
            start = np.array([[origin.x * w, origin.y * h]])
        elif arrow_origin == "nose_bridge":
            origin = face_landmarks.landmark[168]
            start = np.array([[origin.x * w, origin.y * h]])
        else:
            start = np.array([[(left.x + right.x) * w / 2.0,
                               (left.y + right.y) * h / 2.0]])
        if ignore_eye_landmarks:
            width_left = face_landmarks.landmark[127]
            width_right = face_landmarks.landmark[356]
            face_width = abs(width_right.x - width_left.x) * w
        else:
            face_width = abs(right.x - left.x) * w
        end = np.array([[[
            # Positive yaw in the calibrated 3-D coordinate system points
            # toward decreasing image X, so invert it for screen drawing.
            start[0, 0] - yaw / 45.0 * face_width,
            start[0, 1] + pitch / 35.0 * face_width * 0.7,
        ]]], dtype=np.float64)

        return {
            "success": True, "quality_valid": True, "quality_reason": "",
            "pose_mode": "upper_face", "pitch": pitch, "yaw": yaw,
            "roll": roll, "raw_pitch": raw_pitch, "raw_yaw": raw_yaw,
            "raw_roll": raw_roll, "upper_face_residual": residual,
            "arrow_start_2d": start, "nose_end_2d": end,
            "arrow_origin": arrow_origin,
            "ignores_eye_landmarks": ignore_eye_landmarks,
            "is_calibrated": True,
            "distracted_duration_seconds": self._duration_gate.elapsed_seconds,
            "distraction_trigger_seconds": self._duration_gate.target_seconds,
            "timer_phase": self._duration_gate.phase,
            "is_distracted": is_distracted,
        }

    def process(
        self,
        face_landmarks: Any,
        frame_shape: Tuple[int, ...],
    ) -> Dict[str, Any]:
        """
        Estimate head pose for one frame.

        Args:
            face_landmarks: A single MediaPipe NormalizedLandmarkList.
            frame_shape: (H, W, C) shape tuple.

        Returns:
            Dictionary with pitch/yaw/roll, solvePnP outputs, and flags.
            ``success`` key is False if solvePnP fails.
        """
        h, w = frame_shape[:2]

        image_pts = np.array(
            [
                (face_landmarks.landmark[i].x * w,
                 face_landmarks.landmark[i].y * h)
                for i in HEAD_POSE_IDX
            ],
            dtype=np.float64,
        )

        cam_matrix = self._camera_matrix(frame_shape)
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        ok, rvec, tvec = cv2.solvePnP(
            FACE_3D_MODEL,
            image_pts,
            cam_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not ok:
            self._duration_gate.pause()
            return {
                "success": False,
                "quality_valid": False,
                "quality_reason": "Head pose could not be estimated",
                "pitch": 0.0,
                "yaw": 0.0,
                "roll": 0.0,
                "distracted_duration_seconds": self._duration_gate.elapsed_seconds,
                "distraction_trigger_seconds": self._duration_gate.target_seconds,
                "timer_phase": self._duration_gate.phase,
                "is_distracted": self._duration_gate.is_active,
            }

        rot_matrix, _ = cv2.Rodrigues(rvec)
        analysis_rotation = rot_matrix
        if self._neutral_rotation is not None:
            analysis_rotation = self._neutral_rotation.T @ rot_matrix
        raw_pitch, raw_yaw, raw_roll = self._rotation_to_euler(analysis_rotation)

        projected, _ = cv2.projectPoints(
            FACE_3D_MODEL, rvec, tvec, cam_matrix, dist_coeffs
        )
        projected = projected.reshape(-1, 2)
        reprojection_rmse = float(
            np.sqrt(np.mean(np.sum((projected - image_pts) ** 2, axis=1)))
        )
        face_width = float(np.linalg.norm(image_pts[2] - image_pts[3]))
        reprojection_error_ratio = (
            reprojection_rmse / face_width if face_width > 1.0 else float("inf")
        )
        quality_valid = (
            math.isinf(self.max_reprojection_error_ratio)
            or (
                np.isfinite(reprojection_error_ratio)
                and reprojection_error_ratio <= self.max_reprojection_error_ratio
            )
        )
        if not quality_valid:
            self._duration_gate.pause()
            return {
                "success": True,
                "quality_valid": False,
                "quality_reason": "Head landmarks are unstable",
                "pitch": raw_pitch,
                "yaw": raw_yaw,
                "roll": raw_roll,
                "raw_pitch": raw_pitch,
                "raw_yaw": raw_yaw,
                "raw_roll": raw_roll,
                "rotation_matrix": rot_matrix,
                "is_calibrated": self._neutral_rotation is not None,
                "reprojection_error_ratio": reprojection_error_ratio,
                "distracted_duration_seconds": self._duration_gate.elapsed_seconds,
                "distraction_trigger_seconds": self._duration_gate.target_seconds,
                "timer_phase": self._duration_gate.phase,
                "is_distracted": self._duration_gate.is_active,
            }

        self._prepare_pose_mode("full_face")
        pitch = self._pitch_filter.update(raw_pitch)
        yaw = self._yaw_filter.update(raw_yaw)
        roll = self._roll_filter.update(raw_roll)

        # Project nose direction arrow
        nose_end, _ = cv2.projectPoints(
            np.array([(0.0, 0.0, 500.0)]),
            rvec, tvec, cam_matrix, dist_coeffs,
        )

        # Distraction check
        above_threshold = (
            abs(pitch) > self.pitch_threshold
            or abs(yaw) > self.yaw_threshold
            or abs(roll) > self.roll_threshold
        )
        recovery = (
            abs(pitch) < max(0.0, self.pitch_threshold - self.hysteresis_degrees)
            and abs(yaw) < max(0.0, self.yaw_threshold - self.hysteresis_degrees)
            and abs(roll) < max(0.0, self.roll_threshold - self.hysteresis_degrees)
        )
        is_distracted = self._duration_gate.update(above_threshold, recovery)

        return {
            "success": True,
            "quality_valid": True,
            "quality_reason": "",
            "pose_mode": "full_face",
            "pitch": pitch,
            "yaw": yaw,
            "roll": roll,
            "raw_pitch": raw_pitch,
            "raw_yaw": raw_yaw,
            "raw_roll": raw_roll,
            "rvec": rvec,
            "tvec": tvec,
            "camera_matrix": cam_matrix,
            "dist_coeffs": dist_coeffs,
            "nose_end_2d": nose_end,
            "image_points": image_pts,
            "rotation_matrix": rot_matrix,
            "is_calibrated": self._neutral_rotation is not None,
            "reprojection_error_ratio": reprojection_error_ratio,
            "distracted_duration_seconds": self._duration_gate.elapsed_seconds,
            "distraction_trigger_seconds": self._duration_gate.target_seconds,
            "timer_phase": self._duration_gate.phase,
            "is_distracted": is_distracted,
        }

    def reset(self) -> None:
        """Reset internal state."""
        self._duration_gate.reset()
        self._pitch_filter.reset()
        self._yaw_filter.reset()
        self._roll_filter.reset()
        self._last_pose_mode = None

    def set_neutral_rotation(self, rotation: np.ndarray) -> None:
        """Set the forward-looking head orientation for mount compensation."""
        rotation = np.asarray(rotation, dtype=np.float64)
        if rotation.shape != (3, 3):
            raise ValueError("neutral rotation must be a 3x3 matrix")
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5):
            raise ValueError("neutral rotation must be orthonormal")
        if not np.isclose(np.linalg.det(rotation), 1.0, atol=1e-5):
            raise ValueError("neutral rotation determinant must equal 1")
        self._neutral_rotation = rotation.copy()
        self.reset()

    def set_neutral_upper_face(self, points: np.ndarray) -> None:
        """Set the calibrated upper-face reference used during lower-face occlusion."""
        points = np.asarray(points, dtype=np.float64)
        if points.shape != (len(UPPER_FACE_IDX), 3):
            raise ValueError("upper-face reference has an invalid shape")
        self._neutral_upper_face = points.copy()
        self.reset()

    def clear_calibration(self) -> None:
        """Remove person/camera-specific pose references."""
        self._neutral_rotation = None
        self._neutral_upper_face = None
        self.reset()

    @property
    def has_upper_face_calibration(self) -> bool:
        return self._neutral_upper_face is not None

    def handle_missing_observation(self) -> None:
        """Pause timers: an unavailable observation is not proof of recovery."""
        if self._duration_gate.pause(self.observation_gap_reset_seconds):
            self._pitch_filter.reset()
            self._yaw_filter.reset()
            self._roll_filter.reset()
            self._last_pose_mode = None
