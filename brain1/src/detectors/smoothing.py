"""Small temporal filters used by the detector measurements."""

from typing import Optional


class ScalarEMA:
    """Exponential moving average for a scalar measurement."""

    def __init__(self, alpha: float) -> None:
        if not 0.0 < alpha <= 1.0:
            raise ValueError("alpha must be in the range (0, 1]")
        self.alpha = float(alpha)
        self._value: Optional[float] = None

    def update(self, value: float) -> float:
        value = float(value)
        if self._value is None:
            self._value = value
        else:
            self._value = self.alpha * value + (1.0 - self.alpha) * self._value
        return self._value

    def reset(self) -> None:
        self._value = None


class AngleEMA(ScalarEMA):
    """EMA that follows the shortest path across the ±180° boundary."""

    @staticmethod
    def _wrap(angle: float) -> float:
        return (angle + 180.0) % 360.0 - 180.0

    def update(self, value: float) -> float:
        value = self._wrap(float(value))
        if self._value is None:
            self._value = value
        else:
            delta = self._wrap(value - self._value)
            self._value = self._wrap(self._value + self.alpha * delta)
        return self._value
