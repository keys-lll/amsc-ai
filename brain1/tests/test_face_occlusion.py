"""Tests for training-free unknown facial-obstruction gating."""

import cv2
import numpy as np

from src.monitoring.face_occlusion import (
    FaceOcclusionEvaluator,
    LOWER_FACE_IDX,
    SKIN_REFERENCE_IDX,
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
        reference = [
            (0.34, 0.31), (0.39, 0.25), (0.45, 0.22),
            (0.50, 0.20), (0.55, 0.22), (0.61, 0.25),
            (0.66, 0.31), (0.62, 0.35), (0.38, 0.35),
            (0.42, 0.27), (0.58, 0.27),
        ]
        lower = [
            (0.35, 0.45), (0.33, 0.55), (0.36, 0.68),
            (0.42, 0.78), (0.50, 0.82), (0.58, 0.78),
            (0.64, 0.68), (0.67, 0.55), (0.65, 0.45),
            (0.50, 0.43),
        ]
        for idx, point in zip(SKIN_REFERENCE_IDX, reference):
            self.landmark[idx] = Landmark(*point)
        for idx, point in zip(LOWER_FACE_IDX, lower):
            self.landmark[idx] = Landmark(*point)


def _evaluator(clock):
    return FaceOcclusionEvaluator(
        min_skin_match_ratio=0.55,
        min_usable_pixels=30,
        max_cool_chroma_fraction=0.38,
        cool_chroma_delta=12.0,
        trigger_seconds=0.2,
        recovery_seconds=0.2,
        clock=clock,
    )


def test_clear_skin_is_not_reported_as_unknown_object():
    clock = FakeClock()
    frame = np.full((240, 320, 3), (90, 145, 185), dtype=np.uint8)
    result = _evaluator(clock).evaluate(frame, Face())
    assert not result.candidate
    assert not result.is_occluded
    assert result.skin_match_ratio > 0.95


def test_coloured_mask_stops_being_treated_as_a_visible_mouth():
    clock = FakeClock()
    face = Face()
    frame = np.full((240, 320, 3), (90, 145, 185), dtype=np.uint8)
    points = np.array([
        (face.landmark[i].x * 320, face.landmark[i].y * 240)
        for i in LOWER_FACE_IDX
    ], dtype=np.int32)
    cv2.fillConvexPoly(frame, cv2.convexHull(points), (180, 110, 40))
    # Keep the forehead reference visible.
    first = _evaluator(clock)
    assert first.evaluate(frame, face).candidate
    clock.advance(0.21)
    result = first.evaluate(frame, face)
    assert result.is_occluded
    assert "Unknown object" in result.reason


def test_blue_green_mask_is_an_immediate_calibration_candidate():
    clock = FakeClock()
    face = Face()
    frame = np.full((240, 320, 3), (90, 145, 185), dtype=np.uint8)
    points = np.array([
        (face.landmark[i].x * 320, face.landmark[i].y * 240)
        for i in LOWER_FACE_IDX
    ], dtype=np.int32)
    cv2.fillConvexPoly(frame, cv2.convexHull(points), (95, 95, 45))

    result = _evaluator(clock).evaluate(frame, face)

    assert result.candidate
    assert not result.is_occluded  # display debounce is still active
    assert result.cool_chroma_fraction > 0.38
    assert "Possible unknown object" in result.reason


def test_detected_hand_pixels_are_excluded_from_unknown_object_check():
    clock = FakeClock()
    face = Face()
    frame = np.full((240, 320, 3), (90, 145, 185), dtype=np.uint8)
    hand_hull = np.array(
        [[[0.34, 0.44]], [[0.66, 0.44]], [[0.66, 0.78]], [[0.34, 0.78]]],
        dtype=np.float32,
    )
    # Even an artificial colour must not be classified as an *unknown* object
    # when MediaPipe Hands already identified that entire region as a hand.
    cv2.rectangle(frame, (108, 106), (212, 188), (180, 110, 40), -1)
    result = _evaluator(clock).evaluate(frame, face, [hand_hull])
    assert not result.is_occluded
    assert not result.candidate
