"""Combine weaker fatigue cues before emitting an audible fatigue warning."""

import time
from collections import deque
from typing import Callable, Deque


class FatigueFusion:
    """Treat an isolated yawn as evidence, not a standalone fatigue verdict."""

    def __init__(
        self,
        repeated_yawn_count: int = 2,
        repeated_yawn_window_seconds: float = 90.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.repeated_yawn_count = repeated_yawn_count
        self.repeated_yawn_window_seconds = repeated_yawn_window_seconds
        self._clock = clock
        self._yawn_onsets: Deque[float] = deque()
        self._previous_yawning = False

    def observe(self, yawning: bool, drowsy: bool) -> bool:
        """Return true only for a corroborated or repeatedly observed yawn."""
        now = self._clock()
        cutoff = now - self.repeated_yawn_window_seconds
        while self._yawn_onsets and self._yawn_onsets[0] < cutoff:
            self._yawn_onsets.popleft()

        rising_edge = yawning and not self._previous_yawning
        self._previous_yawning = yawning
        if not rising_edge:
            return False

        self._yawn_onsets.append(now)
        return drowsy or len(self._yawn_onsets) >= self.repeated_yawn_count

    def reset(self) -> None:
        self._yawn_onsets.clear()
        self._previous_yawning = False
