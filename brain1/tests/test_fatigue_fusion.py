"""Tests for combining repeated weak fatigue evidence."""

from src.monitoring.fatigue_fusion import FatigueFusion


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def test_one_yawn_is_not_an_audible_fatigue_verdict():
    fusion = FatigueFusion(clock=FakeClock())
    assert not fusion.observe(yawning=True, drowsy=False)
    assert not fusion.observe(yawning=True, drowsy=False)


def test_repeated_yawn_or_eye_closure_corroborates_fatigue():
    fusion = FatigueFusion(clock=FakeClock())
    assert not fusion.observe(yawning=True, drowsy=False)
    fusion.observe(yawning=False, drowsy=False)
    assert fusion.observe(yawning=True, drowsy=False)

    fusion.reset()
    assert fusion.observe(yawning=True, drowsy=True)
