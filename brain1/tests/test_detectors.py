"""
tests/test_detectors.py
========================
Unit tests for detector geometry and time-based alert state.

Run with:
    python -m pytest tests/ -v
"""

import pytest
import numpy as np
import cv2
from src.detectors.eye_detector import EyeDetector
from src.detectors.head_pose_detector import HeadPoseDetector
from src.detectors.mouth_detector import MouthDetector
from src.detectors.duration_gate import DurationGate, TemporalHysteresisGate
from src.detectors.smoothing import AngleEMA, ScalarEMA


class FakeClock:
    """Controllable monotonic clock for deterministic duration tests."""

    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds

class TestEyeAspectRatio:

    def test_open_eye_returns_high_ear(self):
        """A wide-open eye should produce an EAR well above the typical threshold."""
        coords = [
            (0.0, 0.0),    # p1 left
            (1.0, -2.0),   # p2 top-left
            (3.0, -2.0),   # p3 top-right
            (4.0, 0.0),    # p4 right
            (3.0, 2.0),    # p5 bottom-right
            (1.0, 2.0),    # p6 bottom-left
        ]
        ear = EyeDetector.compute_ear(coords)
        assert ear > 0.25, f"Expected EAR > 0.25 for open eye, got {ear:.4f}"

    def test_closed_eye_returns_low_ear(self):
        """Nearly-closed eye (top and bottom landmarks almost touching)."""
        coords = [
            (0.0, 0.0),
            (1.0, -0.05),
            (3.0, -0.05),
            (4.0, 0.0),
            (3.0, 0.05),
            (1.0, 0.05),
        ]
        ear = EyeDetector.compute_ear(coords)
        assert ear < 0.25, f"Expected EAR < 0.25 for closed eye, got {ear:.4f}"

    def test_zero_horizontal_distance_returns_zero(self):
        """If all points overlap horizontally, EAR must return 0 (no div-by-zero)."""
        coords = [(0.0, 0.0)] * 6
        ear = EyeDetector.compute_ear(coords)
        assert ear == 0.0

    def test_ear_non_negative(self):
        """EAR should never be negative."""
        rng = np.random.default_rng(42)
        for _ in range(50):
            pts = [(float(x), float(y)) for x, y in rng.uniform(-5, 5, (6, 2))]
            ear = EyeDetector.compute_ear(pts)
            assert ear >= 0.0

class TestEyeDetectorStateMachine:

    def _make_closed_landmarks(self, frame_h=100, frame_w=100):
        """Return a mock face_landmarks object with closed-eye coords."""
        class FakeLM:
            def __init__(self, x, y):
                self.x = x / frame_w
                self.y = y / frame_h

        class FakeLandmarks:
            def __init__(self):
                self.landmark = {i: FakeLM(50, 50) for i in range(478)}

        return FakeLandmarks()

    def test_not_drowsy_below_duration_threshold(self):
        clock = FakeClock()
        det = EyeDetector(
            ear_threshold=0.99,
            closure_duration_seconds=0.5,
            clock=clock,
        )
        lm = self._make_closed_landmarks()
        det.process(lm, (100, 100, 3))
        clock.advance(0.49)
        result = det.process(lm, (100, 100, 3))
        assert not result["is_drowsy"]
        assert result["closed_duration_seconds"] == pytest.approx(0.49)

    def test_drowsy_after_duration_threshold(self):
        clock = FakeClock()
        det = EyeDetector(
            ear_threshold=0.99,
            closure_duration_seconds=0.5,
            clock=clock,
        )
        lm = self._make_closed_landmarks()
        det.process(lm, (100, 100, 3))
        clock.advance(0.5)
        result = det.process(lm, (100, 100, 3))
        assert result["is_drowsy"]

    def test_reset_clears_state(self):
        clock = FakeClock()
        det = EyeDetector(
            ear_threshold=0.99,
            closure_duration_seconds=0.3,
            clock=clock,
        )
        lm = self._make_closed_landmarks()
        det.process(lm, (100, 100, 3))
        clock.advance(0.3)
        det.process(lm, (100, 100, 3))
        det.reset()
        assert not det._duration_gate.is_active
        assert det._duration_gate.evidence_seconds == 0.0

    def test_both_eyes_must_be_closed_when_both_are_visible(self, monkeypatch):
        clock = FakeClock()
        detector = EyeDetector(
            ear_threshold=0.2,
            closure_duration_seconds=0.5,
            smoothing_alpha=1.0,
            clock=clock,
        )
        detector.set_eye_thresholds(0.20, 0.30)
        ears = iter([0.10, 0.40, 0.10, 0.40])
        monkeypatch.setattr(detector, "compute_ear", lambda _: next(ears))
        landmarks = self._make_closed_landmarks()

        detector.process(landmarks, (100, 100, 3))
        clock.advance(0.6)
        result = detector.process(landmarks, (100, 100, 3))

        assert not result["is_drowsy"]

    def test_single_eye_mode_uses_longer_trigger(self, monkeypatch):
        clock = FakeClock()
        detector = EyeDetector(
            ear_threshold=0.2,
            closure_duration_seconds=0.5,
            single_eye_duration_multiplier=1.5,
            smoothing_alpha=1.0,
            clock=clock,
        )
        monkeypatch.setattr(detector, "compute_ear", lambda _: 0.1)
        landmarks = self._make_closed_landmarks()

        detector.process(
            landmarks, (100, 100, 3), use_right_eye=False
        )
        clock.advance(0.5)
        result = detector.process(
            landmarks, (100, 100, 3), use_right_eye=False
        )

        assert not result["is_drowsy"]
        assert result["closure_trigger_seconds"] == pytest.approx(0.75)

    def test_long_missing_gap_resets_stale_ear_smoothing(self, monkeypatch):
        clock = FakeClock()
        detector = EyeDetector(
            ear_threshold=0.2,
            closure_duration_seconds=0.5,
            smoothing_alpha=0.25,
            observation_gap_reset_seconds=0.3,
            clock=clock,
        )
        current_ear = {"value": 0.1}
        monkeypatch.setattr(
            detector, "compute_ear", lambda _: current_ear["value"]
        )
        landmarks = self._make_closed_landmarks()
        detector.process(landmarks, (100, 100, 3))
        detector.handle_missing_observation()
        clock.advance(0.31)
        detector.handle_missing_observation()

        current_ear["value"] = 0.4
        result = detector.process(landmarks, (100, 100, 3))

        assert result["avg_ear"] == pytest.approx(0.4)
        assert result["closed_duration_seconds"] == 0.0


class TestDurationGate:

    @staticmethod
    def _trigger_with_interval(interval):
        clock = FakeClock()
        gate = DurationGate(1.0, clock)
        gate.update(True)
        while clock.now < 1.0:
            clock.advance(min(interval, 1.0 - clock.now))
            gate.update(True)
        return gate

    def test_trigger_time_is_independent_of_update_rate(self):
        fast = self._trigger_with_interval(1.0 / 60.0)
        slow = self._trigger_with_interval(1.0 / 10.0)

        assert fast.is_active
        assert slow.is_active
        assert fast.evidence_seconds == pytest.approx(1.0)
        assert slow.evidence_seconds == pytest.approx(1.0)

    def test_false_condition_decays_evidence_by_elapsed_time(self):
        clock = FakeClock()
        gate = DurationGate(0.5, clock)
        gate.update(True)
        clock.advance(0.5)
        gate.update(True)
        assert gate.is_active

        clock.advance(0.25)
        gate.update(False)
        assert gate.is_active
        assert gate.evidence_seconds == pytest.approx(0.25)

        clock.advance(0.25)
        gate.update(False)
        assert not gate.is_active
        assert gate.evidence_seconds == 0.0

    def test_duration_must_be_positive(self):
        with pytest.raises(ValueError):
            DurationGate(0.0)

class TestMouthAspectRatio:

    def test_open_mouth_high_mar(self):
        mar = MouthDetector.compute_mar(
            left=(0.0, 0.0),
            right=(10.0, 0.0),
            top=(5.0, -4.0),
            bottom=(5.0, 4.0),
        )
        assert mar > 0.6, f"Expected MAR > 0.6 for open mouth, got {mar:.4f}"

    def test_closed_mouth_low_mar(self):
        mar = MouthDetector.compute_mar(
            left=(0.0, 0.0),
            right=(10.0, 0.0),
            top=(5.0, -0.1),
            bottom=(5.0, 0.1),
        )
        assert mar < 0.1, f"Expected MAR < 0.1 for closed mouth, got {mar:.4f}"

    def test_zero_horizontal_returns_zero(self):
        mar = MouthDetector.compute_mar(
            left=(5.0, 0.0),
            right=(5.0, 0.0),
            top=(5.0, -2.0),
            bottom=(5.0, 2.0),
        )
        assert mar == 0.0

    def test_yawn_uses_elapsed_duration(self):
        class FakeLM:
            def __init__(self, x, y):
                self.x = x / 100
                self.y = y / 100

        class FakeLandmarks:
            def __init__(self):
                self.landmark = {i: FakeLM(50, 50) for i in range(478)}
                self.landmark[78] = FakeLM(20, 50)
                self.landmark[308] = FakeLM(80, 50)
                self.landmark[13] = FakeLM(50, 20)
                self.landmark[14] = FakeLM(50, 80)

        clock = FakeClock()
        detector = MouthDetector(
            mar_threshold=0.6,
            yawn_duration_seconds=0.7,
            clock=clock,
        )
        landmarks = FakeLandmarks()

        detector.process(landmarks, (100, 100, 3))
        clock.advance(0.69)
        assert not detector.process(landmarks, (100, 100, 3))["is_yawning"]
        clock.advance(0.01)
        result = detector.process(landmarks, (100, 100, 3))

        assert result["is_yawning"]
        assert result["timer_phase"] == "recovery"
        assert result["yawn_trigger_seconds"] == pytest.approx(0.4)


class TestHeadPoseDuration:

    @pytest.mark.parametrize(
        ("raw_pitch", "expected"),
        [
            (-177.9, -2.1),
            (177.9, 2.1),
            (-180.0, 0.0),
            (10.0, 10.0),
            (-10.0, -10.0),
        ],
    )
    def test_frontal_pitch_is_normalized_around_180(self, raw_pitch, expected):
        normalized = HeadPoseDetector._normalize_frontal_pitch(raw_pitch)
        assert normalized == pytest.approx(expected)

    def test_distraction_uses_elapsed_duration(self, monkeypatch):
        class FakeLM:
            x = 0.5
            y = 0.5

        class FakeLandmarks:
            landmark = {i: FakeLM() for i in range(478)}

        def fake_solve_pnp(*args, **kwargs):
            rvec = np.array([[np.deg2rad(30.0)], [0.0], [0.0]])
            tvec = np.array([[0.0], [0.0], [1000.0]])
            return True, rvec, tvec

        monkeypatch.setattr(
            "src.detectors.head_pose_detector.cv2.solvePnP",
            fake_solve_pnp,
        )

        clock = FakeClock()
        detector = HeadPoseDetector(
            pitch_threshold=20.0,
            distraction_duration_seconds=0.5,
            max_reprojection_error_ratio=float("inf"),
            clock=clock,
        )
        landmarks = FakeLandmarks()

        detector.process(landmarks, (720, 1280, 3))
        clock.advance(0.49)
        assert not detector.process(landmarks, (720, 1280, 3))["is_distracted"]
        clock.advance(0.01)
        result = detector.process(landmarks, (720, 1280, 3))

        assert result["is_distracted"]
        assert result["timer_phase"] == "recovery"

    def test_neutral_rotation_compensates_camera_mount_angle(self, monkeypatch):
        class FakeLM:
            x = 0.5
            y = 0.5

        class FakeLandmarks:
            landmark = {i: FakeLM() for i in range(478)}

        mount_rvec = np.array([
            [np.deg2rad(12.0)],
            [np.deg2rad(-18.0)],
            [np.deg2rad(7.0)],
        ])
        neutral_rotation, _ = cv2.Rodrigues(mount_rvec)

        def fake_solve_pnp(*args, **kwargs):
            tvec = np.array([[0.0], [0.0], [1000.0]])
            return True, mount_rvec.copy(), tvec

        monkeypatch.setattr(
            "src.detectors.head_pose_detector.cv2.solvePnP",
            fake_solve_pnp,
        )

        detector = HeadPoseDetector(max_reprojection_error_ratio=float("inf"))
        detector.set_neutral_rotation(neutral_rotation)
        result = detector.process(FakeLandmarks(), (720, 1280, 3))

        assert result["is_calibrated"]
        assert result["pitch"] == pytest.approx(0.0, abs=1e-7)
        assert result["yaw"] == pytest.approx(0.0, abs=1e-7)
        assert result["roll"] == pytest.approx(0.0, abs=1e-7)
        assert not result["is_distracted"]

    def test_clear_calibration_removes_person_specific_pose(self):
        from src.detectors.head_pose_detector import UPPER_FACE_IDX

        detector = HeadPoseDetector()
        detector.set_neutral_rotation(np.eye(3))
        detector.set_neutral_upper_face(
            np.zeros((len(UPPER_FACE_IDX), 3), dtype=np.float64)
        )

        detector.clear_calibration()

        assert detector._neutral_rotation is None
        assert not detector.has_upper_face_calibration

    def test_upper_face_pose_does_not_require_mouth_or_nose_tip(self, monkeypatch):
        from src.detectors.head_pose_detector import UPPER_FACE_IDX

        rng = np.random.default_rng(7)
        neutral = rng.normal(size=(len(UPPER_FACE_IDX), 3))
        neutral -= neutral.mean(axis=0, keepdims=True)
        neutral /= np.sqrt(np.mean(np.sum(neutral ** 2, axis=1)))
        rotation, _ = cv2.Rodrigues(
            np.array([[0.0], [np.deg2rad(18.0)], [0.0]])
        )
        current = neutral @ rotation.T

        class FakeLM:
            x = 0.5
            y = 0.5
            z = 0.0

        class FakeLandmarks:
            landmark = [FakeLM() for _ in range(478)]

        landmarks = FakeLandmarks()
        landmarks.landmark[33].x = 0.4
        landmarks.landmark[263].x = 0.6

        detector = HeadPoseDetector(
            pitch_threshold=90.0, yaw_threshold=90.0, roll_threshold=90.0
        )
        detector.set_neutral_upper_face(neutral)
        monkeypatch.setattr(
            detector, "extract_upper_face_points",
            lambda landmarks, shape: current,
        )
        result = detector.process_upper_face(
            landmarks, (720, 1280, 3)
        )

        assert result["success"]
        assert result["quality_valid"]
        assert result["pose_mode"] == "upper_face"
        assert result["yaw"] == pytest.approx(18.0, abs=1e-6)
        assert result["arrow_start_2d"] is not None
        assert (
            result["nose_end_2d"][0][0][0]
            < result["arrow_start_2d"][0][0]
        )

    def test_upper_face_mode_can_ignore_unreliable_eye_corners(self, monkeypatch):
        from src.detectors.head_pose_detector import UPPER_FACE_IDX

        rng = np.random.default_rng(9)
        neutral = rng.normal(size=(len(UPPER_FACE_IDX), 3))
        neutral -= neutral.mean(axis=0, keepdims=True)
        neutral /= np.sqrt(np.mean(np.sum(neutral ** 2, axis=1)))
        rotation, _ = cv2.Rodrigues(
            np.array([[0.0], [np.deg2rad(-12.0)], [0.0]])
        )
        current = neutral @ rotation.T
        for landmark_idx in (33, 133, 362, 263):
            current[UPPER_FACE_IDX.index(landmark_idx)] += (4.0, -3.0, 2.0)

        class FakeLM:
            x = 0.5
            y = 0.5
            z = 0.0

        class FakeLandmarks:
            landmark = [FakeLM() for _ in range(478)]

        landmarks = FakeLandmarks()
        landmarks.landmark[127].x = 0.35
        landmarks.landmark[356].x = 0.65
        landmarks.landmark[168].x = 0.52
        landmarks.landmark[168].y = 0.42

        detector = HeadPoseDetector(
            pitch_threshold=90.0, yaw_threshold=90.0, roll_threshold=90.0
        )
        detector.set_neutral_upper_face(neutral)
        monkeypatch.setattr(
            detector, "extract_upper_face_points",
            lambda face, shape: current,
        )
        result = detector.process_upper_face(
            landmarks, (720, 1280, 3),
            ignore_eye_landmarks=True,
            arrow_origin="nose_bridge",
        )

        assert result["success"]
        assert result["yaw"] == pytest.approx(-12.0, abs=1e-6)
        assert result["ignores_eye_landmarks"]
        assert result["arrow_origin"] == "nose_bridge"
        assert result["arrow_start_2d"][0][0] == pytest.approx(0.52 * 1280)

    def test_switching_pose_estimators_resets_filter_and_timer(self):
        detector = HeadPoseDetector()
        detector._pitch_filter.update(25.0)
        detector._yaw_filter.update(30.0)
        detector._roll_filter.update(15.0)
        detector._duration_gate.update(True, False)
        detector._last_pose_mode = "full_face"

        detector._prepare_pose_mode("upper_face")

        assert detector._pitch_filter._value is None
        assert detector._yaw_filter._value is None
        assert detector._roll_filter._value is None
        assert detector._duration_gate.elapsed_seconds == 0.0
        assert not detector._duration_gate.is_active
        assert detector._last_pose_mode == "upper_face"


class TestTemporalHysteresisGate:

    def test_fragmented_abnormal_time_does_not_trigger(self):
        clock = FakeClock()
        gate = TemporalHysteresisGate(0.5, 0.3, clock)
        gate.update(True, False)
        clock.advance(0.4)
        gate.update(True, False)
        clock.advance(0.01)
        gate.update(False, True)
        clock.advance(0.2)
        gate.update(True, False)
        assert not gate.is_active
        assert gate.elapsed_seconds == pytest.approx(0.2)

    def test_alert_requires_continuous_recovery_to_clear(self):
        clock = FakeClock()
        gate = TemporalHysteresisGate(0.5, 0.3, clock)
        gate.update(True, False)
        clock.advance(0.5)
        assert gate.update(True, False)
        clock.advance(0.2)
        assert gate.update(False, True)
        clock.advance(0.01)
        assert gate.update(False, False)
        clock.advance(0.3)
        assert not gate.update(False, True)

    def test_pause_does_not_count_unobservable_time(self):
        clock = FakeClock()
        gate = TemporalHysteresisGate(0.5, 0.3, clock)
        gate.update(True, False)
        clock.advance(0.2)
        gate.update(True, False)
        clock.advance(10.0)
        gate.pause()
        clock.advance(0.29)
        gate.update(True, False)
        assert not gate.is_active

    def test_long_unobservable_gap_discards_stale_evidence(self):
        clock = FakeClock()
        gate = TemporalHysteresisGate(0.5, 0.3, clock)
        gate.update(True, False)
        clock.advance(0.4)
        gate.update(True, False)
        gate.pause(reset_after_seconds=0.3)
        clock.advance(0.31)

        assert gate.pause(reset_after_seconds=0.3)
        assert gate.elapsed_seconds == 0.0
        assert not gate.is_active


class TestSmoothing:

    def test_scalar_ema_reduces_single_sample_jump(self):
        ema = ScalarEMA(0.25)
        assert ema.update(0.2) == pytest.approx(0.2)
        assert ema.update(1.0) == pytest.approx(0.4)

    def test_angle_ema_uses_short_path_across_wrap(self):
        ema = AngleEMA(0.5)
        ema.update(179.0)
        result = ema.update(-179.0)
        assert abs(abs(result) - 180.0) < 1e-7
