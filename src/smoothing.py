"""Temporal smoothing (EMA) and hysteresis to eliminate prediction flicker."""

from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np


class TemporalSmoother:
    """Smooths per-frame class probabilities with EMA and applies hysteresis."""

    def __init__(
        self,
        classes: List[str],
        confidence_threshold: float = 0.80,
        unknown_label: str = "none",
        ema_alpha: float = 0.4,
        hysteresis_hold_frames: int = 4,
        decay_on_no_hand_frames: int = 5,
    ) -> None:
        self.classes = classes
        self.confidence_threshold = confidence_threshold
        self.unknown_label = unknown_label
        self.ema_alpha = ema_alpha
        self.hysteresis_hold_frames = max(1, hysteresis_hold_frames)
        self.decay_on_no_hand_frames = max(1, decay_on_no_hand_frames)

        self._ema_probs: Optional[np.ndarray] = None
        self._active_label: str = unknown_label
        self._candidate_label: str = unknown_label
        self._candidate_count: int = 0
        self._no_hand_frames: int = 0

    def update(self, probs: Optional[np.ndarray]) -> Tuple[str, float]:
        """Update smoother with new frame probabilities (or None if no hand).

        Returns (smoothed_label, smoothed_confidence).
        """
        if probs is None:
            self._no_hand_frames += 1
            if self._no_hand_frames >= self.decay_on_no_hand_frames:
                self.reset()
            return self._active_label, 0.0

        self._no_hand_frames = 0

        if self._ema_probs is None:
            self._ema_probs = probs.copy()
        else:
            self._ema_probs = (
                self.ema_alpha * probs + (1.0 - self.ema_alpha) * self._ema_probs
            )

        best_idx = int(np.argmax(self._ema_probs))
        best_prob = float(self._ema_probs[best_idx])
        raw_label = (
            self.classes[best_idx]
            if best_prob >= self.confidence_threshold
            else self.unknown_label
        )

        if raw_label == self._active_label:
            self._candidate_label = raw_label
            self._candidate_count = 0
        else:
            if raw_label == self._candidate_label:
                self._candidate_count += 1
            else:
                self._candidate_label = raw_label
                self._candidate_count = 1

            if self._candidate_count >= self.hysteresis_hold_frames:
                self._active_label = self._candidate_label
                self._candidate_count = 0

        return self._active_label, best_prob

    def reset(self) -> None:
        """Reset smoother state."""
        self._ema_probs = None
        self._active_label = self.unknown_label
        self._candidate_label = self.unknown_label
        self._candidate_count = 0
        self._no_hand_frames = 0
