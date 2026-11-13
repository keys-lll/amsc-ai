"""Tests for hand-over-face regional degradation."""

import numpy as np

from src.detectors.eye_detector import LEFT_EYE_IDX, RIGHT_EYE_IDX
from src.detectors.head_pose_detector import HEAD_POSE_IDX
from src.detectors.mouth_detector import MOUTH_HULL_IDX
from src.monitoring.hand_occlusion import HandOcclusionEvaluator
from src.utils import drawing


class Landmark:
    def __init__(self, x=0.5, y=0.5):
        self.x = x
        self.y = y


class Face:
    def __init__(self):
        self.landmark = [Landmark() for _ in range(478)]
        self._place(LEFT_EYE_IDX, 0.38, 0.40, 0.08, 0.035)
        self._place(RIGHT_EYE_IDX, 0.62, 0.40, 0.08, 0.035)
        self._place(MOUTH_HULL_IDX, 0.50, 0.64, 0.18, 0.07)
        anchors = [
            (0.50, 0.50), (0.50, 0.76), (0.34, 0.40),
            (0.66, 0.40), (0.42, 0.64), (0.58, 0.64),
        ]
        for idx, (x, y) in zip(HEAD_POSE_IDX, anchors):
            self.landmark[idx] = Landmark(x, y)

    def _place(self, indices, cx, cy, width, height):
        angles = np.linspace(0, 2 * np.pi, len(indices), endpoint=False)
        for idx, angle in zip(indices, angles):
            self.landmark[idx] = Landmark(
                cx + np.cos(angle) * width / 2,
                cy + np.sin(angle) * height / 2,
            )


class Hand:
    def __init__(self, x1, y1, x2, y2, wrist=None):
        corners = [(x1, y1), (x2, y1), (x2, y2), (x1, y2)]
        self.landmark = [Landmark(*corners[i % 4]) for i in range(21)]
        if wrist is not None:
            self.landmark[0] = Landmark(*wrist)


def test_no_hand_keeps_every_detector_available():
    result = HandOcclusionEvaluator().evaluate(Face(), [])
    assert result.fully_available
    assert result.eye and result.mouth and result.head_pose


def test_hand_over_half_face_disables_covered_regions_only():
    # Covers one eye, half the mouth and central PnP anchors.
    hand = Hand(0.50, 0.30, 0.73, 0.74)
    result = HandOcclusionEvaluator().evaluate(Face(), [hand])

    assert result.left_eye != result.right_eye
    assert result.eye  # the visible eye remains usable
    assert not result.mouth
    assert not result.head_pose
    assert not result.fully_available


def test_hand_over_one_eye_keeps_other_eye_available():
    hand = Hand(0.56, 0.36, 0.69, 0.44)
    result = HandOcclusionEvaluator().evaluate(Face(), [hand])

    assert result.left_eye != result.right_eye
    assert result.eye
    assert "one eye (using visible eye)" in result.paused_functions


def test_large_hand_over_both_eyes_is_kept_when_wrist_is_inside_face_box():
    # Regression: a horizontal palm can put the detected wrist over the face.
    # The previous wrist-position filter discarded this genuine hand and let
    # Face Mesh's hallucinated eye landmarks trigger a drowsiness warning.
    hand = Hand(0.32, 0.31, 0.68, 0.49, wrist=(0.42, 0.46))
    result = HandOcclusionEvaluator().evaluate(Face(), [hand])

    assert not result.left_eye
    assert not result.right_eye
    assert not result.eye
    assert "eye closure" in result.paused_functions


def test_hand_over_mouth_keeps_upper_face_head_pose_available():
    hand = Hand(0.40, 0.58, 0.60, 0.72, wrist=(0.50, 0.82))
    result = HandOcclusionEvaluator().evaluate(Face(), [hand])

    assert not result.mouth
    assert result.head_pose
    assert result.nose
    assert result.hand_over_face


def test_hand_touching_cheek_blocks_clear_face_calibration():
    hand = Hand(0.30, 0.48, 0.40, 0.62, wrist=(0.25, 0.66))
    result = HandOcclusionEvaluator().evaluate(Face(), [hand])

    assert result.hand_over_face
    assert not result.fully_available


def test_tiny_false_hand_near_glasses_does_not_disable_head_pose():
    # A small contour over one eye resembles the false positive observed when
    # the driver tilts their head upward while wearing glasses.
    false_hand = Hand(0.58, 0.375, 0.63, 0.46)
    filtered = HandOcclusionEvaluator().evaluate(Face(), [false_hand])

    assert filtered.head_pose
    assert filtered.fully_available


def test_hidden_eye_outline_is_not_drawn(monkeypatch):
    drawn = []
    monkeypatch.setattr(
        drawing, "_draw_eye_hull",
        lambda frame, coords, colour: drawn.append(coords),
    )
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    drawing.draw_eye_landmarks(frame, {
        "left_eye_coords": [(1, 1)] * 6,
        "right_eye_coords": [(2, 2)] * 6,
        "left_eye_visible": True,
        "right_eye_visible": False,
        "is_drowsy": False,
    })
    assert drawn == [[(1, 1)] * 6]
