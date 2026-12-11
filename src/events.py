"""Lightweight callback/event bus for gesture triggers."""

from __future__ import annotations

import logging
from collections import defaultdict
from typing import Callable, DefaultDict, List

logger = logging.getLogger(__name__)

GestureCallback = Callable[[str, float], None]


class GestureEventBus:
    """Dispatches gesture events to registered callbacks on state transitions."""

    def __init__(self) -> None:
        self._handlers: DefaultDict[str, List[GestureCallback]] = defaultdict(list)
        self._any_handlers: List[GestureCallback] = []
        self._last_emitted: str = "none"

    def on_gesture(self, gesture: str, callback: GestureCallback) -> None:
        """Register a callback for a specific gesture name."""
        self._handlers[gesture].append(callback)

    def on_any(self, callback: GestureCallback) -> None:
        """Register a callback invoked on any gesture transition."""
        self._any_handlers.append(callback)

    def emit(self, gesture: str, confidence: float, force: bool = False) -> None:
        """Emit gesture event if it changed (or if force=True for dynamic swipes)."""
        if not force and gesture == self._last_emitted:
            return
        self._last_emitted = gesture

        for cb in self._any_handlers:
            try:
                cb(gesture, confidence)
            except Exception:
                logger.exception("Error in on_any gesture callback")

        for cb in self._handlers.get(gesture, ()):
            try:
                cb(gesture, confidence)
            except Exception:
                logger.exception("Error in callback for gesture '%s'", gesture)
