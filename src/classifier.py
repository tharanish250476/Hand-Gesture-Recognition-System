"""Lightweight MLP gesture classifier with confidence thresholding."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Dict, List, Tuple

import joblib
import numpy as np

logger = logging.getLogger(__name__)


class GestureClassifier:
    """Wraps a scikit-learn Pipeline (StandardScaler + MLPClassifier)."""

    def __init__(
        self,
        model_path: str | Path,
        confidence_threshold: float = 0.80,
        unknown_label: str = "none",
    ) -> None:
        self.model_path = Path(model_path)
        self.confidence_threshold = confidence_threshold
        self.unknown_label = unknown_label

        if not self.model_path.exists():
            raise FileNotFoundError(
                f"Model file not found at '{self.model_path}'. "
                "Run 'python train.py --bootstrap' for a starter model or "
                "'python train.py' after collecting data with 'python collect.py'."
            )

        bundle = joblib.load(self.model_path)
        self.pipeline = bundle["pipeline"]
        self.classes: List[str] = list(bundle["classes"])
        logger.info(
            "Loaded gesture classifier from %s (%d classes)",
            self.model_path,
            len(self.classes),
        )

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        """Return class probability vector of shape (num_classes,)."""
        probs = self.pipeline.predict_proba(features.reshape(1, -1))[0]
        return probs.astype(np.float32)

    def predict(self, features: np.ndarray) -> Tuple[str, float, Dict[str, float]]:
        """Predict gesture label and confidence, rejecting below threshold."""
        probs = self.predict_proba(features)
        best_idx = int(np.argmax(probs))
        best_prob = float(probs[best_idx])
        label = (
            self.classes[best_idx]
            if best_prob >= self.confidence_threshold
            else self.unknown_label
        )
        prob_map = {cls: float(p) for cls, p in zip(self.classes, probs)}
        return label, best_prob, prob_map
