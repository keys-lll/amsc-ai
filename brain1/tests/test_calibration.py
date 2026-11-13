"""Tests for automatic per-driver and camera-mount calibration."""

import numpy as np
import pytest
from types import SimpleNamespace

from src.monitoring.driver_monitor import calibration_frame_status
from src.monitoring.hand_occlusion import DetectionAvailability
from src.monitoring.startup_calibrator import StartupCalibrator


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


def _results(ear, mar, rotation=None):
    if rotation is None:
        rotation = np.eye(3)
    return (
        {"avg_ear": ear},
        {"mar": mar},
        {"success": True, "rotation_matrix": rotation},
    )


def test_calibration_builds_adaptive_thresholds():
    clock = FakeClock()
    calibrator = StartupCalibrator(
        duration_seconds=3.0,
        min_samples=3,
        clock=clock,
    )

    assert not calibrator.observe(*_results(0.20, 0.04))
    clock.advance(1.5)
    assert not calibrator.observe(*_results(0.22, 0.05))
    clock.advance(1.5)
    assert calibrator.observe(*_results(0.24, 0.06))

    result = calibrator.result
    assert result is not None
    assert result.open_eye_ear == pytest.approx(0.232)
    assert result.ear_threshold == pytest.approx(0.232 * 0.72)
    assert result.mar_threshold == pytest.approx(0.35)
    assert result.sample_count == 3
    assert np.allclose(result.neutral_rotation, np.eye(3))


def test_face_loss_restarts_continuous_calibration_window():
    clock = FakeClock()
    calibrator = StartupCalibrator(
        duration_seconds=3.0,
        min_samples=2,
        clock=clock,
    )

    calibrator.observe(*_results(0.20, 0.04))
    clock.advance(2.0)
    calibrator.handle_missing_face()
    clock.advance(0.35)
    calibrator.handle_missing_face()

    assert not calibrator.has_started
    assert calibrator.sample_count == 0
    assert calibrator.remaining_seconds == pytest.approx(3.0)

    calibrator.observe(*_results(0.21, 0.05))
    clock.advance(2.9)
    assert not calibrator.observe(*_results(0.22, 0.05))
    clock.advance(0.11)
    assert calibrator.observe(*_results(0.23, 0.05))


def test_brief_low_quality_gap_does_not_restart_calibration():
    clock = FakeClock()
    calibrator = StartupCalibrator(
        duration_seconds=1.0,
        min_samples=2,
        missing_grace_seconds=0.35,
        clock=clock,
    )

    calibrator.observe(*_results(0.22, 0.05))
    clock.advance(0.2)
    calibrator.handle_missing_face()
    clock.advance(0.2)
    assert not calibrator.observe(*_results(0.23, 0.05))
    clock.advance(0.6)
    assert calibrator.observe(*_results(0.23, 0.05))


def test_obstruction_immediately_resets_samples_and_progress():
    clock = FakeClock()
    calibrator = StartupCalibrator(
        duration_seconds=2.0, min_samples=2, clock=clock
    )
    calibrator.observe(*_results(0.22, 0.05))
    clock.advance(1.0)

    calibrator.reject_obstructed_face()

    assert not calibrator.has_started
    assert calibrator.sample_count == 0
    assert calibrator.progress == 0.0
    assert calibrator.remaining_seconds == pytest.approx(2.0)


@pytest.mark.parametrize(
    "availability,eyes,occlusion",
    [
        (
            DetectionAvailability(mouth=False, hand_over_face=True),
            SimpleNamespace(left_reliable_now=True, right_reliable_now=True),
            SimpleNamespace(candidate=False),
        ),
        (
            DetectionAvailability(),
            SimpleNamespace(left_reliable_now=True, right_reliable_now=True),
            SimpleNamespace(candidate=True),
        ),
        (
            DetectionAvailability(left_eye=False, right_eye=False),
            SimpleNamespace(left_reliable_now=False, right_reliable_now=False),
            SimpleNamespace(candidate=False),
        ),
    ],
    ids=["hand-over-face", "mask-or-object", "sunglasses"],
)
def test_strict_calibration_rejects_every_face_obstruction(
    availability, eyes, occlusion
):
    ready, obstructed = calibration_frame_status(
        availability,
        eyes,
        occlusion,
        {"quality_valid": True},
        np.ones((3, 2)),
    )

    assert obstructed
    assert not ready


def test_strict_calibration_accepts_only_a_clear_full_face():
    ready, obstructed = calibration_frame_status(
        DetectionAvailability(),
        SimpleNamespace(left_reliable_now=True, right_reliable_now=True),
        SimpleNamespace(candidate=False),
        {"quality_valid": True},
        np.ones((3, 2)),
    )

    assert ready
    assert not obstructed


def test_rotation_average_is_a_valid_rotation_matrix():
    clock = FakeClock()
    calibrator = StartupCalibrator(
        duration_seconds=1.0,
        min_samples=2,
        clock=clock,
    )
    angle = np.deg2rad(5.0)
    left = np.array([
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ])
    right = left.T

    calibrator.observe(*_results(0.22, 0.05, left))
    clock.advance(1.0)
    calibrator.observe(*_results(0.22, 0.05, right))

    rotation = calibrator.result.neutral_rotation
    assert np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-7)
    assert np.linalg.det(rotation) == pytest.approx(1.0)


def test_calibration_can_finish_when_eyes_are_unavailable():
    clock = FakeClock()
    calibrator = StartupCalibrator(
        duration_seconds=1.0,
        min_samples=2,
        fallback_ear_threshold=0.25,
        clock=clock,
    )
    eye, mouth, pose = _results(0.01, 0.05)
    calibrator.observe(eye, mouth, pose, use_eye=False)
    clock.advance(1.0)
    assert calibrator.observe(eye, mouth, pose, use_eye=False)

    result = calibrator.result
    assert not result.ear_calibrated
    assert result.ear_threshold == pytest.approx(0.25)
    assert result.mar_calibrated


def test_each_channel_requires_its_own_minimum_sample_count():
    clock = FakeClock()
    calibrator = StartupCalibrator(
        duration_seconds=1.0,
        min_samples=3,
        fallback_ear_threshold=0.24,
        clock=clock,
    )

    eye, mouth, pose = _results(0.30, 0.05)
    calibrator.observe(eye, mouth, pose, use_eye=True)
    clock.advance(0.5)
    calibrator.observe(eye, mouth, pose, use_eye=False)
    clock.advance(0.5)
    assert calibrator.observe(eye, mouth, pose, use_eye=False)

    result = calibrator.result
    assert result.ear_sample_count == 1
    assert not result.ear_calibrated
    assert result.ear_threshold == pytest.approx(0.24)
    assert result.mar_sample_count == 3
    assert result.mar_calibrated
    assert result.pose_sample_count == 3
    assert result.pose_calibrated


def test_rotation_outlier_is_rejected_from_neutral_pose():
    clock = FakeClock()
    calibrator = StartupCalibrator(
        duration_seconds=1.0,
        min_samples=3,
        clock=clock,
    )
    identity = np.eye(3)
    angle = np.deg2rad(70.0)
    outlier = np.array([
        [np.cos(angle), -np.sin(angle), 0.0],
        [np.sin(angle), np.cos(angle), 0.0],
        [0.0, 0.0, 1.0],
    ])

    for _ in range(3):
        calibrator.observe(*_results(0.25, 0.05, identity))
    calibrator.observe(*_results(0.25, 0.05, outlier))
    clock.advance(1.0)
    assert calibrator.observe(*_results(0.25, 0.05, identity))

    assert calibrator.result.pose_calibrated
    assert np.allclose(calibrator.result.neutral_rotation, identity, atol=1e-7)


def test_left_and_right_eyes_receive_independent_thresholds():
    clock = FakeClock()
    calibrator = StartupCalibrator(
        duration_seconds=1.0, min_samples=2, clock=clock
    )
    eye = {"avg_ear": 0.30, "left_ear": 0.25, "right_ear": 0.35}
    mouth = {"mar": 0.05}
    pose = {"success": True, "rotation_matrix": np.eye(3)}
    calibrator.observe(eye, mouth, pose)
    clock.advance(1.0)
    assert calibrator.observe(eye, mouth, pose)

    result = calibrator.result
    assert result.left_ear_threshold == pytest.approx(0.25 * 0.72)
    assert result.right_ear_threshold == pytest.approx(0.35 * 0.72)
