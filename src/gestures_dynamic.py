"""Dynamic gesture detector (horizontal swipes) using wrist trajectory."""

from __future__ import annotations

import time
from collections import deque
from typing import Deque, Optional, Tuple

import numpy as np


class DynamicGestureDetector:
    """Detects swipe_left and swipe_right from wrist motion over a sliding window."""

    def __init__(
        self,
        window_size: int = 10,
        min_displacement: float = 0.18,
        min_velocity: float = 0.8,
        max_vertical_ratio: float = 0.5,
        cooldown_seconds: float = 0.8,
    ) -> None:
        self.window_size = window_size
        self.min_displacement = min_displacement
        self.min_velocity = min_velocity
        self.max_vertical_ratio = max_vertical_ratio
        self.cooldown_seconds = cooldown_seconds

        self._history: Deque[Tuple[float, float, float]] = deque(maxlen=window_size)
        self._last_trigger_time: float = 0.0

    def update(self, wrist_xy: Optional[np.ndarray]) -> Optional[str]:
        """Update with normalized wrist (x, y) in [0, 1] or None if no hand.

        Returns 'swipe_left', 'swipe_right', or None.
        """
        now = time.perf_counter()
        if wrist_xy is None:
            self._history.clear()
            return None

        self._history.append((float(wrist_xy[0]), float(wrist_xy[1]), now))
        if len(self._history) < self.window_size:
            return None

        if now - self._last_trigger_time < self.cooldown_seconds:
            return None

        x0, y0, t0 = self._history[0]
        x1, y1, t1 = self._history[-1]
        dt = t1 - t0
        if dt <= 1e-4:
            return None

        dx = x1 - x0
        dy = y1 - y0
        abs_dx = abs(dx)
        if abs_dx < self.min_displacement:
            return None

        if abs(dy) / abs_dx > self.max_vertical_ratio:
            return None

        vx = abs_dx / dt
        if vx < self.min_velocity:
            return None

        self._last_trigger_time = now
        self._history.clear()
        return "swipe_right" if dx > 0 else "swipe_left"

    def reset(self) -> None:
        """Clear trajectory history."""
        self._history.clear()
