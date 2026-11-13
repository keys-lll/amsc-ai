"""Select and continuously track the driver's face among multiple faces."""

import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Optional, Tuple

import numpy as np


@dataclass(frozen=True)
class DriverFaceSelection:
    face: Optional[Any]
    identity_changed: bool = False


class DriverFaceTracker:
    """Keep a spatial lock and reject abrupt switches to another person."""

    def __init__(
        self,
        max_center_jump_ratio: float = 0.22,
        min_area_ratio_change: float = 0.45,
        max_area_ratio_change: float = 2.20,
        reacquire_timeout_seconds: float = 1.25,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.max_center_jump_ratio = max_center_jump_ratio
        self.min_area_ratio_change = min_area_ratio_change
        self.max_area_ratio_change = max_area_ratio_change
        self.reacquire_timeout_seconds = reacquire_timeout_seconds
        self._clock = clock
        self._center: Optional[np.ndarray] = None
        self._area: Optional[float] = None
        self._last_seen_at: Optional[float] = None
        self._has_locked_once = False

    @staticmethod
    def _geometry(face: Any) -> Tuple[np.ndarray, float]:
        points = np.array(
            [(lm.x, lm.y) for lm in face.landmark], dtype=np.float64
        )
        lo, hi = points.min(axis=0), points.max(axis=0)
        size = np.maximum(hi - lo, 1e-6)
        return (lo + hi) / 2.0, float(size[0] * size[1])

    @staticmethod
    def _initial_score(center: np.ndarray, area: float) -> float:
        distance_from_camera_center = float(np.linalg.norm(center - 0.5))
        return area / (1.0 + distance_from_camera_center)

    def select(self, faces: Iterable[Any]) -> DriverFaceSelection:
        faces = list(faces)
        now = self._clock()
        if not faces:
            return DriverFaceSelection(None)

        candidates = [(face, *self._geometry(face)) for face in faces]
        lock_expired = (
            self._last_seen_at is not None
            and now - self._last_seen_at >= self.reacquire_timeout_seconds
        )
        if self._center is not None and self._area is not None and not lock_expired:
            matches = []
            for face, center, area in candidates:
                center_jump = float(np.linalg.norm(center - self._center))
                area_ratio = area / max(self._area, 1e-9)
                if (
                    center_jump <= self.max_center_jump_ratio
                    and self.min_area_ratio_change <= area_ratio
                    <= self.max_area_ratio_change
                ):
                    matches.append((center_jump, face, center, area))
            if matches:
                _, face, center, area = min(matches, key=lambda item: item[0])
                self._update_lock(center, area, now)
                return DriverFaceSelection(face)

            return DriverFaceSelection(None)

        face, center, area = max(
            candidates,
            key=lambda item: self._initial_score(item[1], item[2]),
        )
        identity_changed = self._has_locked_once
        self._has_locked_once = True
        self._update_lock(center, area, now)
        return DriverFaceSelection(face, identity_changed)

    def _update_lock(self, center: np.ndarray, area: float, now: float) -> None:
        self._center = center
        self._area = area
        self._last_seen_at = now

    def reset(self) -> None:
        self._center = None
        self._area = None
        self._last_seen_at = None
