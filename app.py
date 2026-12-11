"""Real-time Hand Gesture Recognition application."""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict

import cv2
import yaml

from src.camera import CameraError, ThreadedCamera
from src.classifier import GestureClassifier
from src.events import GestureEventBus
from src.features import extract_features
from src.gestures_dynamic import DynamicGestureDetector
from src.landmarks import HandLandmarkerWrapper, draw_landmarks
from src.smoothing import TemporalSmoother

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("app")


def load_config(path: str | Path = "config.yaml") -> Dict[str, Any]:
    """Load YAML configuration."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main() -> int:
    parser = argparse.ArgumentParser(description="Real-time Hand Gesture Recognition")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--no-debug", action="store_true", help="Disable landmark/overlay drawing"
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    cam_cfg = cfg["camera"]
    mp_cfg = cfg["mediapipe"]
    cls_cfg = cfg["classifier"]
    feat_cfg = cfg["features"]
    sm_cfg = cfg["smoothing"]
    dyn_cfg = cfg["dynamic_gestures"]
    app_cfg = cfg["app"]

    debug_overlay = app_cfg["debug_overlay"] and not args.no_debug
    show_fps = app_cfg["show_fps"]
    window_name = app_cfg["window_name"]

    # Event bus with example callbacks
    bus = GestureEventBus()
    bus.on_gesture(
        "thumbs_up", lambda g, c: logger.info("EVENT: %s (conf=%.2f)", g, c)
    )
    bus.on_gesture(
        "swipe_left", lambda g, c: logger.info("EVENT: %s (dynamic)", g)
    )
    bus.on_gesture(
        "swipe_right", lambda g, c: logger.info("EVENT: %s (dynamic)", g)
    )

    try:
        classifier = GestureClassifier(
            model_path=cls_cfg["model_path"],
            confidence_threshold=cls_cfg["confidence_threshold"],
            unknown_label=cls_cfg["unknown_label"],
        )
    except FileNotFoundError as exc:
        logger.error("%s", exc)
        return 1

    landmarker = HandLandmarkerWrapper(
        model_path=mp_cfg["model_path"],
        num_hands=mp_cfg["num_hands"],
        min_hand_detection_confidence=mp_cfg["min_hand_detection_confidence"],
        min_hand_presence_confidence=mp_cfg["min_hand_presence_confidence"],
        min_tracking_confidence=mp_cfg["min_tracking_confidence"],
        use_gpu_delegate=mp_cfg["use_gpu_delegate"],
        hand_selection_strategy=mp_cfg["hand_selection_strategy"],
    )

    smoother = TemporalSmoother(
        classes=classifier.classes,
        confidence_threshold=cls_cfg["confidence_threshold"],
        unknown_label=cls_cfg["unknown_label"],
        ema_alpha=sm_cfg["ema_alpha"],
        hysteresis_hold_frames=sm_cfg["hysteresis_hold_frames"],
        decay_on_no_hand_frames=sm_cfg["decay_on_no_hand_frames"],
    )

    dynamic_detector = (
        DynamicGestureDetector(
            window_size=dyn_cfg["window_size"],
            min_displacement=dyn_cfg["min_displacement"],
            min_velocity=dyn_cfg["min_velocity"],
            max_vertical_ratio=dyn_cfg["max_vertical_ratio"],
            cooldown_seconds=dyn_cfg["cooldown_seconds"],
        )
        if dyn_cfg["enabled"]
        else None
    )

    camera = ThreadedCamera(
        device_id=cam_cfg["device_id"],
        width=cam_cfg["width"],
        height=cam_cfg["height"],
        fps=cam_cfg["fps"],
        flip_horizontal=cam_cfg["flip_horizontal"],
        use_clahe=cam_cfg["use_clahe"],
        clahe_clip_limit=cam_cfg["clahe_clip_limit"],
        clahe_tile_grid_size=cam_cfg["clahe_tile_grid_size"],
    )

    try:
        camera.start()
    except CameraError as exc:
        logger.error("%s", exc)
        landmarker.close()
        return 1

    last_seq = -1
    ema_fps = 0.0
    prev_frame_t = time.perf_counter()

    logger.info("Running. Press 'q' or ESC to quit, 'd' to toggle debug overlay.")
    try:
        while True:
            frame, ts_ms, seq = camera.read_latest(last_seq)
            if frame is None:
                time.sleep(0.001)
                continue
            last_seq = seq

            t_start = time.perf_counter()
            detection = landmarker.detect(frame, ts_ms)

            if detection is not None:
                feats = extract_features(
                    detection.landmarks,
                    handedness=detection.handedness,
                    canonical_rotation=feat_cfg["canonical_rotation"],
                )
                probs = classifier.predict_proba(feats)
                label, conf = smoother.update(probs)

                if dynamic_detector is not None:
                    swipe = dynamic_detector.update(detection.landmarks[0, :2])
                    if swipe is not None:
                        bus.emit(swipe, 1.0, force=True)
                        label = swipe
                        conf = 1.0
            else:
                label, conf = smoother.update(None)
                if dynamic_detector is not None:
                    dynamic_detector.update(None)

            bus.emit(label, conf)
            latency_ms = (time.perf_counter() - t_start) * 1000.0

            now = time.perf_counter()
            inst_fps = 1.0 / max(now - prev_frame_t, 1e-6)
            prev_frame_t = now
            ema_fps = inst_fps if ema_fps == 0.0 else 0.9 * ema_fps + 0.1 * inst_fps

            if debug_overlay:
                if detection is not None:
                    draw_landmarks(frame, detection)
                cv2.putText(
                    frame,
                    f"Gesture: {label} ({conf:.2f})",
                    (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    (0, 255, 0) if label != cls_cfg["unknown_label"] else (0, 200, 255),
                    2,
                    cv2.LINE_AA,
                )

            if show_fps:
                cv2.putText(
                    frame,
                    f"FPS: {ema_fps:.1f} | Latency: {latency_ms:.1f} ms",
                    (12, frame.shape[0] - 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (255, 255, 255),
                    2,
                    cv2.LINE_AA,
                )

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("d"):
                debug_overlay = not debug_overlay

    except CameraError as exc:
        logger.error("Camera error: %s", exc)
        return 1
    finally:
        camera.stop()
        landmarker.close()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    sys.exit(main())
