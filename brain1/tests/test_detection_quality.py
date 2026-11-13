"""Tests for observation-quality states that suppress unsafe classifications."""

import numpy as np

from src.monitoring.detection_quality import (
    DetectionQualityEvaluator,
    DetectionQualityState,
)


class FakeLandmark:
    def __init__(self, x, y):
        self.x = x
        self.y = y


class FakeFace:
    def __init__(self, min_x=0.3, min_y=0.25, max_x=0.7, max_y=0.75):
        xs = np.linspace(min_x, max_x, 24)
        ys = np.linspace(min_y, max_y, 20)
        self.landmark = [FakeLandmark(x, y) for y in ys for x in xs]


def textured_frame():
    rng = np.random.default_rng(123)
    return rng.integers(60, 200, (240, 320, 3), dtype=np.uint8)


def test_no_driver_is_a_separate_state():
    result = DetectionQualityEvaluator().no_driver()
    assert result.state is DetectionQualityState.NO_DRIVER
    assert not result.is_reliable


def test_clear_centered_face_is_reliable():
    result = DetectionQualityEvaluator().evaluate(textured_frame(), FakeFace())
    assert result.state is DetectionQualityState.GOOD
    assert result.is_reliable


def test_face_touching_edge_is_reported_as_not_fully_visible():
    result = DetectionQualityEvaluator().evaluate(
        textured_frame(), FakeFace(min_x=0.0)
    )
    assert result.state is DetectionQualityState.FACE_OCCLUDED


def test_tiny_face_is_low_quality():
    result = DetectionQualityEvaluator().evaluate(
        textured_frame(), FakeFace(0.46, 0.44, 0.54, 0.56)
    )
    assert result.state is DetectionQualityState.LOW_QUALITY


def test_realistic_dashboard_camera_face_size_is_accepted():
    result = DetectionQualityEvaluator().evaluate(
        textured_frame(), FakeFace(0.44, 0.37, 0.56, 0.55)
    )
    assert result.state is DetectionQualityState.GOOD
    assert result.is_reliable


def test_dark_face_is_low_quality():
    dark = np.zeros((240, 320, 3), dtype=np.uint8)
    result = DetectionQualityEvaluator().evaluate(dark, FakeFace())
    assert result.state is DetectionQualityState.LOW_QUALITY
    assert "dark" in result.reason.lower()
