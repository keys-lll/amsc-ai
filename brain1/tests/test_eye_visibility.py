"""Tests for conservative RGB eye-visibility degradation."""

import numpy as np

from src.detectors.eye_detector import LEFT_EYE_IDX, RIGHT_EYE_IDX
from src.monitoring.eye_visibility import (
    EyeVisibilityEvaluator,
    EyeVisibilityState,
)


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class Landmark:
    def __init__(self, x=0.5, y=0.5):
        self.x = x
        self.y = y


class Face:
    def __init__(self):
        self.landmark = [Landmark() for _ in range(478)]
        self.landmark[10] = Landmark(0.5, 0.2)
        self.landmark[152] = Landmark(0.5, 0.8)
        self.landmark[234] = Landmark(0.2, 0.5)
        self.landmark[454] = Landmark(0.8, 0.5)
        self._eye(LEFT_EYE_IDX, 0.35)
        self._eye(RIGHT_EYE_IDX, 0.65)

    def _eye(self, indices, cx):
        angles = np.linspace(0, 2 * np.pi, len(indices), endpoint=False)
        for idx, angle in zip(indices, angles):
            self.landmark[idx] = Landmark(
                cx + np.cos(angle) * 0.03,
                0.4 + np.sin(angle) * 0.01,
            )


def _paint_eye_regions(frame, evaluator, face, value, sides=("left", "right")):
    gray = np.zeros(frame.shape[:2], dtype=np.uint8)
    for side, indices in (("left", LEFT_EYE_IDX), ("right", RIGHT_EYE_IDX)):
        if side not in sides:
            continue
        roi_points = evaluator._pixel_points(face, indices, gray.shape)
        lo, hi = roi_points.min(axis=0), roi_points.max(axis=0)
        size = np.maximum(hi - lo, (4.0, 3.0))
        lo -= size * np.array((0.35, 1.8))
        hi += size * np.array((0.35, 1.8))
        x1, y1 = np.maximum(lo.astype(int), (0, 0))
        x2, y2 = np.minimum(np.ceil(hi).astype(int), (frame.shape[1], frame.shape[0]))
        frame[y1:y2, x1:x2] = value


def test_clear_eyes_remain_visible():
    frame = np.full((240, 320, 3), 180, dtype=np.uint8)
    result = EyeVisibilityEvaluator().evaluate(frame, Face())
    assert result.state is EyeVisibilityState.VISIBLE
    assert result.left_visible and result.right_visible


def test_dark_lenses_pause_eye_status_after_continuous_interval():
    clock = FakeClock()
    evaluator = EyeVisibilityEvaluator(clock=clock)
    face = Face()
    frame = np.full((240, 320, 3), 180, dtype=np.uint8)
    _paint_eye_regions(frame, evaluator, face, 15)

    first = evaluator.evaluate(frame, face)
    assert first.left_reliable_now is False
    assert first.left_visible  # temporal debounce has not elapsed yet
    clock.advance(0.3)
    result = evaluator.evaluate(frame, face)

    assert result.state is EyeVisibilityState.SUNGLASSES_OR_GLARE
    assert not result.left_visible and not result.right_visible


def test_one_dark_lens_keeps_other_eye_available():
    clock = FakeClock()
    evaluator = EyeVisibilityEvaluator(clock=clock)
    face = Face()
    frame = np.full((240, 320, 3), 180, dtype=np.uint8)
    _paint_eye_regions(frame, evaluator, face, 15, sides=("left",))
    evaluator.evaluate(frame, face)
    clock.advance(0.3)
    result = evaluator.evaluate(frame, face)

    assert result.state is EyeVisibilityState.PARTIALLY_VISIBLE
    assert result.left_visible != result.right_visible


def test_dark_brown_lenses_pause_eye_status_without_colour_label():
    clock = FakeClock()
    evaluator = EyeVisibilityEvaluator(clock=clock)
    face = Face()
    frame = np.full((240, 320, 3), (150, 170, 190), dtype=np.uint8)
    # BGR brown: the logic checks whether eye detail remains observable, not
    # whether a hard-coded sunglasses colour is present.
    _paint_eye_regions(frame, evaluator, face, (35, 60, 100))
    evaluator.evaluate(frame, face)
    clock.advance(0.3)
    result = evaluator.evaluate(frame, face)

    assert result.state is EyeVisibilityState.SUNGLASSES_OR_GLARE
    assert not result.left_visible and not result.right_visible
