"""Tests for locking monitoring to one driver's face."""

import numpy as np

from src.monitoring.driver_face_tracker import DriverFaceTracker


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class Landmark:
    def __init__(self, x, y):
        self.x = x
        self.y = y


class Face:
    def __init__(self, cx, cy, width, height):
        angles = np.linspace(0, 2 * np.pi, 32, endpoint=False)
        self.landmark = [
            Landmark(
                cx + np.cos(angle) * width / 2,
                cy + np.sin(angle) * height / 2,
            )
            for angle in angles
        ]


def test_tracker_stays_with_driver_when_passenger_appears():
    tracker = DriverFaceTracker()
    driver = Face(0.42, 0.48, 0.24, 0.35)
    passenger = Face(0.76, 0.46, 0.20, 0.30)
    assert tracker.select([driver]).face is driver

    moved_driver = Face(0.44, 0.49, 0.23, 0.34)
    selection = tracker.select([passenger, moved_driver])

    assert selection.face is moved_driver
    assert not selection.identity_changed


def test_tracker_rejects_abrupt_switch_then_requests_recalibration():
    clock = FakeClock()
    tracker = DriverFaceTracker(reacquire_timeout_seconds=1.0, clock=clock)
    driver = Face(0.30, 0.48, 0.24, 0.35)
    other_person = Face(0.76, 0.48, 0.24, 0.35)
    tracker.select([driver])

    assert tracker.select([other_person]).face is None
    clock.advance(1.0)
    selection = tracker.select([other_person])

    assert selection.face is other_person
    assert selection.identity_changed


def test_long_face_loss_recalibrates_even_at_the_same_position():
    clock = FakeClock()
    tracker = DriverFaceTracker(reacquire_timeout_seconds=1.0, clock=clock)
    original = Face(0.42, 0.48, 0.24, 0.35)
    tracker.select([original])
    tracker.select([])
    clock.advance(1.0)

    returned = Face(0.42, 0.48, 0.24, 0.35)
    selection = tracker.select([returned])

    assert selection.face is returned
    assert selection.identity_changed
