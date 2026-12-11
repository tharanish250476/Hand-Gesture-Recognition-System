"""Interactive landmark data collection tool for training custom gestures."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import cv2
import yaml

from src.camera import CameraError, ThreadedCamera
from src.landmarks import HandLandmarkerWrapper, draw_landmarks

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("collect")


def load_config(path: str | Path = "config.yaml") -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_header() -> List[str]:
    cols = ["session_id", "person_id", "handedness", "label"]
    for i in range(21):
        cols.extend([f"x{i}", f"y{i}", f"z{i}"])
    return cols


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect hand landmark samples")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument("--session", default="session_1", help="Session ID")
    parser.add_argument("--person", default="person_1", help="Person ID")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cam_cfg = cfg["camera"]
    mp_cfg = cfg["mediapipe"]
    labels: List[str] = cfg["classifier"]["labels"]
    dc_cfg = cfg["data_collection"]

    out_csv = Path(dc_cfg["output_csv"])
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out_csv.exists()

    landmarker = HandLandmarkerWrapper(
        model_path=mp_cfg["model_path"],
        num_hands=1,
        min_hand_detection_confidence=mp_cfg["min_hand_detection_confidence"],
        min_hand_presence_confidence=mp_cfg["min_hand_presence_confidence"],
        min_tracking_confidence=mp_cfg["min_tracking_confidence"],
        use_gpu_delegate=mp_cfg["use_gpu_delegate"],
    )

    camera = ThreadedCamera(
        device_id=cam_cfg["device_id"],
        width=cam_cfg["width"],
        height=cam_cfg["height"],
        fps=cam_cfg["fps"],
        flip_horizontal=cam_cfg["flip_horizontal"],
        use_clahe=cam_cfg["use_clahe"],
    )

    try:
        camera.start()
    except CameraError as exc:
        logger.error("%s", exc)
        landmarker.close()
        return 1

    active_label: str | None = None
    last_capture_t = 0.0
    interval_s = dc_cfg["capture_interval_ms"] / 1000.0
    counts: Dict[str, int] = {lbl: 0 for lbl in labels}
    last_seq = -1

    print("\n=== Data Collection Controls ===")
    for idx, lbl in enumerate(labels[:10]):
        print(f"  Press '{idx}' to toggle recording: {lbl}")
    print("  Press 'SPACE' to pause recording")
    print("  Press 'q' or ESC to quit\n")

    with open(out_csv, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(build_header())

        try:
            while True:
                frame, ts_ms, seq = camera.read_latest(last_seq)
                if frame is None:
                    time.sleep(0.001)
                    continue
                last_seq = seq

                detection = landmarker.detect(frame, ts_ms)
                now = time.perf_counter()

                if detection is not None:
                    draw_landmarks(frame, detection)
                    if active_label is not None and (now - last_capture_t) >= interval_s:
                        row = [
                            args.session,
                            args.person,
                            detection.handedness,
                            active_label,
                        ] + detection.landmarks.reshape(-1).tolist()
                        writer.writerow(row)
                        counts[active_label] += 1
                        last_capture_t = now

                status = f"REC: {active_label}" if active_label else "PAUSED"
                color = (0, 0, 255) if active_label else (200, 200, 200)
                cv2.putText(
                    frame,
                    f"{status} | Total: {sum(counts.values())}",
                    (12, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    color,
                    2,
                    cv2.LINE_AA,
                )
                cv2.imshow("Gesture Data Collector", frame)

                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                elif key == ord(" "):
                    active_label = None
                elif ord("0") <= key <= ord("9"):
                    idx = key - ord("0")
                    if idx < len(labels):
                        chosen = labels[idx]
                        active_label = None if active_label == chosen else chosen
        finally:
            camera.stop()
            landmarker.close()
            cv2.destroyAllWindows()

    logger.info("Saved samples to %s. Counts: %s", out_csv, counts)
    return 0


if __name__ == "__main__":
    sys.exit(main())
