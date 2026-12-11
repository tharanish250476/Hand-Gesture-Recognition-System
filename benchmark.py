"""Benchmark script for FPS, latency, and optional video-based accuracy."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

from src.classifier import GestureClassifier
from src.features import extract_features
from src.landmarks import HandLandmarkerWrapper


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark gesture recognition FPS & latency")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--video", default=None, help="Optional path to recorded video")
    parser.add_argument("--frames", type=int, default=200, help="Frames to benchmark")
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    landmarker = HandLandmarkerWrapper(
        model_path=cfg["mediapipe"]["model_path"],
        num_hands=cfg["mediapipe"]["num_hands"],
        use_gpu_delegate=cfg["mediapipe"]["use_gpu_delegate"],
    )
    classifier = GestureClassifier(
        model_path=cfg["classifier"]["model_path"],
        confidence_threshold=cfg["classifier"]["confidence_threshold"],
        unknown_label=cfg["classifier"]["unknown_label"],
    )

    cap = cv2.VideoCapture(args.video) if args.video else None
    dummy_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    latencies_ms = []

    for i in range(args.frames):
        if cap is not None:
            ok, frame = cap.read()
            if not ok:
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.resize(frame, (cfg["camera"]["width"], cfg["camera"]["height"]))
        else:
            frame = dummy_frame

        t0 = time.perf_counter()
        det = landmarker.detect(frame, int(time.perf_counter() * 1000))
        if det is not None:
            feats = extract_features(
                det.landmarks,
                handedness=det.handedness,
                canonical_rotation=cfg["features"]["canonical_rotation"],
            )
            classifier.predict_proba(feats)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    if cap is not None:
        cap.release()
    landmarker.close()

    arr = np.array(latencies_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    p95_ms = float(np.percentile(arr, 95))
    fps = 1000.0 / max(mean_ms, 1e-6)
    print(
        f"Benchmarked {len(arr)} frames | "
        f"Mean latency: {mean_ms:.2f} ms | P95: {p95_ms:.2f} ms | Est. FPS: {fps:.1f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
