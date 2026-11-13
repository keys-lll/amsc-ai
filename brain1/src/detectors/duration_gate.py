"""Time-based debounce state shared by the detector modules."""

import time
from typing import Callable, Optional


class DurationGate:
    """Activate after a condition persists for a configured duration.

    Evidence accumulates while the condition is true and decays at the same
    rate while it is false.  This preserves the original detectors' tolerance
    for an occasional noisy frame without tying behaviour to camera FPS.
    """

    def __init__(
        self,
        trigger_duration_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if trigger_duration_seconds <= 0:
            raise ValueError("trigger_duration_seconds must be greater than zero")

        self.trigger_duration_seconds = float(trigger_duration_seconds)
        self._clock = clock
        self._evidence_seconds = 0.0
        self._is_active = False
        self._last_update_time: Optional[float] = None

    @property
    def evidence_seconds(self) -> float:
        """Current accumulated duration evidence in seconds."""
        return self._evidence_seconds

    @property
    def is_active(self) -> bool:
        """Whether accumulated evidence has triggered the gate."""
        return self._is_active

    def update(self, condition: bool) -> bool:
        """Update the gate using elapsed monotonic time and return its state."""
        now = self._clock()
        elapsed = 0.0
        if self._last_update_time is not None:
            elapsed = max(0.0, now - self._last_update_time)
        self._last_update_time = now

        if condition:
            self._evidence_seconds = min(
                self.trigger_duration_seconds,
                self._evidence_seconds + elapsed,
            )
            if self._evidence_seconds >= self.trigger_duration_seconds:
                self._is_active = True
        else:
            self._evidence_seconds = max(0.0, self._evidence_seconds - elapsed)
            if self._evidence_seconds == 0.0:
                self._is_active = False

        return self._is_active

    def reset(self) -> None:
        """Clear accumulated duration, active state and timing history."""
        self._evidence_seconds = 0.0
        self._is_active = False
        self._last_update_time = None


class TemporalHysteresisGate:
    """Strict continuous trigger and recovery timers with separate criteria."""

    def __init__(
        self,
        trigger_duration_seconds: float,
        recovery_duration_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if trigger_duration_seconds <= 0:
            raise ValueError("trigger_duration_seconds must be greater than zero")
        if recovery_duration_seconds <= 0:
            raise ValueError("recovery_duration_seconds must be greater than zero")

        self.trigger_duration_seconds = float(trigger_duration_seconds)
        self.recovery_duration_seconds = float(recovery_duration_seconds)
        self._clock = clock
        self._is_active = False
        self._trigger_elapsed = 0.0
        self._recovery_elapsed = 0.0
        self._last_update_time: Optional[float] = None
        self._missing_since: Optional[float] = None

    @property
    def is_active(self) -> bool:
        return self._is_active

    @property
    def phase(self) -> str:
        return "recovery" if self._is_active else "trigger"

    @property
    def elapsed_seconds(self) -> float:
        return self._recovery_elapsed if self._is_active else self._trigger_elapsed

    @property
    def evidence_seconds(self) -> float:
        """Backward-compatible alias for the currently displayed timer."""
        return self.elapsed_seconds

    @property
    def target_seconds(self) -> float:
        return (
            self.recovery_duration_seconds
            if self._is_active
            else self.trigger_duration_seconds
        )

    def update(self, trigger_condition: bool, recovery_condition: bool) -> bool:
        """Advance the appropriate continuous timer for the current state."""
        now = self._clock()
        self._missing_since = None
        elapsed = 0.0
        if self._last_update_time is not None:
            elapsed = max(0.0, now - self._last_update_time)
        self._last_update_time = now

        if not self._is_active:
            self._recovery_elapsed = 0.0
            if trigger_condition:
                self._trigger_elapsed = min(
                    self.trigger_duration_seconds,
                    self._trigger_elapsed + elapsed,
                )
                if self._trigger_elapsed >= self.trigger_duration_seconds:
                    self._is_active = True
                    self._recovery_elapsed = 0.0
            else:
                # Trigger time must be genuinely continuous.
                self._trigger_elapsed = 0.0
        else:
            self._trigger_elapsed = self.trigger_duration_seconds
            if recovery_condition:
                self._recovery_elapsed = min(
                    self.recovery_duration_seconds,
                    self._recovery_elapsed + elapsed,
                )
                if self._recovery_elapsed >= self.recovery_duration_seconds:
                    self._is_active = False
                    self._trigger_elapsed = 0.0
                    self._recovery_elapsed = 0.0
            else:
                # Values in the hysteresis band keep the alert latched.
                self._recovery_elapsed = 0.0

        return self._is_active

    def pause(self, reset_after_seconds: Optional[float] = None) -> bool:
        """Pause for a gap and optionally reset stale evidence after a limit."""
        now = self._clock()
        if self._missing_since is None:
            self._missing_since = now
        self._last_update_time = now
        if (
            reset_after_seconds is not None
            and now - self._missing_since >= reset_after_seconds
        ):
            self.reset()
            return True
        return False

    def reset(self) -> None:
        self._is_active = False
        self._trigger_elapsed = 0.0
        self._recovery_elapsed = 0.0
        self._last_update_time = None
        self._missing_since = None
