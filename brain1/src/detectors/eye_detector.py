"""
src/detectors/eye_detector.py
==============================
Eye Aspect Ratio (EAR) based drowsiness detection using
MediaPipe FaceMesh 478-landmark model.

Reference:
    Soukupová & Čech, "Real-Time Eye Blink Detection using
    Facial Landmarks", CVWW 2016.
"""

import logging
import time
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

from src.detectors.duration_gate import TemporalHysteresisGate
from src.detectors.smoothing import ScalarEMA

logger = logging.getLogger(__name__)

# MediaPipe FaceMesh landmark indices — eyes
# Each list follows the EAR convention: [p1, p2, p3, p4, p5, p6]
# where p1/p4 are the horizontal corners and p2,p3,p5,p6 are vertical pairs.
LEFT_EYE_IDX: List[int] = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_IDX: List[int] = [33, 160, 158, 133, 153, 144]


class EyeDetector:
    """
    Detects driver drowsiness via Eye Aspect Ratio (EAR).

    A sustained drop below ``ear_threshold`` for at least
    ``closure_duration_seconds`` triggers the drowsy flag. A separate reopen
    threshold and recovery duration prevent one noisy sample from flickering
    the alert, without making the timing dependent on camera FPS.

    Args:
        ear_threshold: EAR value below which an eye is considered closed.
        closure_duration_seconds: Minimum eye-closure duration before alert.
    """

    def __init__(
        self,
        ear_threshold: float = 0.25,
        closure_duration_seconds: float = 0.5,
        recovery_duration_seconds: float = 0.3,
        reopen_margin: float = 0.03,
        smoothing_alpha: float = 0.35,
        single_eye_duration_multiplier: float = 1.5,
        observation_gap_reset_seconds: float = 0.4,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.ear_threshold = ear_threshold
        self.closure_duration_seconds = closure_duration_seconds
        self.recovery_duration_seconds = recovery_duration_seconds
        self.reopen_margin = reopen_margin
        self.left_ear_threshold = float(ear_threshold)
        self.right_ear_threshold = float(ear_threshold)
        self.observation_gap_reset_seconds = observation_gap_reset_seconds
        self._both_eye_gate = TemporalHysteresisGate(
            closure_duration_seconds, recovery_duration_seconds, clock
        )
        self._single_eye_gate = TemporalHysteresisGate(
            closure_duration_seconds * single_eye_duration_multiplier,
            recovery_duration_seconds,
            clock,
        )
        # Backward-compatible alias for callers that inspect the normal mode.
        self._duration_gate = self._both_eye_gate
        self._left_smoother = ScalarEMA(smoothing_alpha)
        self._right_smoother = ScalarEMA(smoothing_alpha)
        self._last_eye_mode = None

    # Static geometry helpers

    @staticmethod
    def _euclidean(a: Tuple[float, float], b: Tuple[float, float]) -> float:
        return float(np.linalg.norm(np.array(a) - np.array(b)))

    @staticmethod
    def compute_ear(coords: List[Tuple[float, float]]) -> float:
        """
        Compute the Eye Aspect Ratio for one eye.

        Args:
            coords: Six (x, y) landmark points in EAR order.

        Returns:
            EAR scalar (float); 0.0 if the horizontal distance is zero.
        """
        A = EyeDetector._euclidean(coords[1], coords[5])
        B = EyeDetector._euclidean(coords[2], coords[4])
        C = EyeDetector._euclidean(coords[0], coords[3])
        return (A + B) / (2.0 * C) if C > 0 else 0.0

    # Main processing

    def process(
        self,
        face_landmarks: Any,
        frame_shape: Tuple[int, int, int],
        use_left_eye: bool = True,
        use_right_eye: bool = True,
    ) -> Dict[str, Any]:
        """
        Process one frame's face landmarks and update drowsiness state.

        Args:
            face_landmarks: A single MediaPipe NormalizedLandmarkList.
            frame_shape: (H, W, C) shape of the current frame.

        Returns:
            Dictionary containing EAR values, pixel coords, and flags.
        """
        h, w = frame_shape[:2]

        def px(idx: int) -> Tuple[float, float]:
            lm = face_landmarks.landmark[idx]
            return lm.x * w, lm.y * h

        left_coords = [px(i) for i in LEFT_EYE_IDX]
        right_coords = [px(i) for i in RIGHT_EYE_IDX]

        raw_left_ear = self.compute_ear(left_coords)
        raw_right_ear = self.compute_ear(right_coords)
        left_ear = self._left_smoother.update(raw_left_ear)
        right_ear = self._right_smoother.update(raw_right_ear)
        usable_ears = []
        if use_left_eye:
            usable_ears.append(left_ear)
        if use_right_eye:
            usable_ears.append(right_ear)
        if not usable_ears:
            raise ValueError("At least one visible eye is required")
        eye_mode = "both" if len(usable_ears) == 2 else (
            "left" if use_left_eye else "right"
        )
        if self._last_eye_mode is not None and self._last_eye_mode != eye_mode:
            self._both_eye_gate.reset()
            self._single_eye_gate.reset()
        self._last_eye_mode = eye_mode

        if eye_mode == "both":
            active_gate = self._both_eye_gate
            trigger = (
                left_ear < self.left_ear_threshold
                and right_ear < self.right_ear_threshold
            )
            recovery = (
                left_ear > self.left_ear_threshold + self.reopen_margin
                and right_ear > self.right_ear_threshold + self.reopen_margin
            )
        else:
            active_gate = self._single_eye_gate
            threshold = (
                self.left_ear_threshold if use_left_eye
                else self.right_ear_threshold
            )
            selected_ear = left_ear if use_left_eye else right_ear
            trigger = selected_ear < threshold
            recovery = selected_ear > threshold + self.reopen_margin
        is_drowsy = active_gate.update(trigger, recovery)
        avg_ear = float(np.mean(usable_ears))

        return {
            "left_ear": left_ear,
            "right_ear": right_ear,
            "raw_avg_ear": float(np.mean([
                ear for ear, enabled in (
                    (raw_left_ear, use_left_eye),
                    (raw_right_ear, use_right_eye),
                ) if enabled
            ])),
            "avg_ear": avg_ear,
            "eyes_used": len(usable_ears),
            "left_eye_visible": use_left_eye,
            "right_eye_visible": use_right_eye,
            "closed_duration_seconds": active_gate.elapsed_seconds,
            "closure_trigger_seconds": active_gate.target_seconds,
            "timer_phase": active_gate.phase,
            "is_drowsy": is_drowsy,
            "left_eye_coords": left_coords,
            "right_eye_coords": right_coords,
        }

    def reset(self) -> None:
        """Reset internal state (call between sessions)."""
        self._duration_gate.reset()
        self._single_eye_gate.reset()
        self._left_smoother.reset()
        self._right_smoother.reset()
        self._last_eye_mode = None

    def set_ear_threshold(self, threshold: float) -> None:
        """Apply a calibrated per-driver EAR threshold."""
        if threshold <= 0:
            raise ValueError("EAR threshold must be greater than zero")
        self.ear_threshold = float(threshold)
        self.left_ear_threshold = float(threshold)
        self.right_ear_threshold = float(threshold)
        self.reset()

    def set_eye_thresholds(self, left: float, right: float) -> None:
        """Apply independently calibrated thresholds for both eyes."""
        if left <= 0 or right <= 0:
            raise ValueError("Eye thresholds must be greater than zero")
        self.left_ear_threshold = float(left)
        self.right_ear_threshold = float(right)
        self.ear_threshold = float((left + right) / 2.0)
        self.reset()

    def handle_missing_observation(self) -> None:
        """Pause timers: an unavailable observation is not proof of recovery."""
        reset = self._both_eye_gate.pause(self.observation_gap_reset_seconds)
        reset = (
            self._single_eye_gate.pause(self.observation_gap_reset_seconds)
            or reset
        )
        if reset:
            self._left_smoother.reset()
            self._right_smoother.reset()
            self._last_eye_mode = None
