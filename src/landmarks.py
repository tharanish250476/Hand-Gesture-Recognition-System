"""MediaPipe Hand Landmarker wrapper using the Tasks API (VIDEO mode)."""

from __future__ import annotations

import logging
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

logger = logging.getLogger(__name__)

HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"
)

# Connections for lightweight debug drawing (avoids importing heavy drawing_utils)
HAND_CONNECTIONS: Tuple[Tuple[int, int], ...] = (
    (0, 1), (1, 2), (2, 3), (3, 4),        # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),        # Index
    (0, 9), (9, 10), (10, 11), (11, 12),   # Middle
    (0, 13), (13, 14), (14, 15), (15, 16), # Ring
    (0, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (5, 9), (9, 13), (13, 17),             # Palm
)


@dataclass
class HandDetection:
    """Single detected hand with 21 3D landmarks."""

    landmarks: np.ndarray  # shape (21, 3), float32, normalized [0, 1] image coords
    handedness: str        # "Left" or "Right"
    score: float
    bbox_area: float
    center_dist: float


def ensure_landmarker_model(model_path: str | Path) -> Path:
    """Download the official MediaPipe hand_landmarker.task if missing."""
    path = Path(model_path)
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading hand_landmarker.task to %s ...", path)
    urllib.request.urlretrieve(HAND_LANDMARKER_URL, str(path))
    logger.info("Download complete.")
    return path


class HandLandmarkerWrapper:
    """Fast VIDEO-mode MediaPipe HandLandmarker with GPU->CPU fallback."""

    def __init__(
        self,
        model_path: str = "models/hand_landmarker.task",
        num_hands: int = 2,
        min_hand_detection_confidence: float = 0.6,
        min_hand_presence_confidence: float = 0.6,
        min_tracking_confidence: float = 0.6,
        use_gpu_delegate: bool = True,
        hand_selection_strategy: str = "largest",
    ) -> None:
        resolved_path = ensure_landmarker_model(model_path)
        self.hand_selection_strategy = hand_selection_strategy
        self._last_timestamp_ms = -1
        self._rgb_buffer: Optional[np.ndarray] = None

        self._landmarker = self._create_landmarker(
            model_path=str(resolved_path),
            num_hands=num_hands,
            min_det=min_hand_detection_confidence,
            min_pres=min_hand_presence_confidence,
            min_track=min_tracking_confidence,
            use_gpu=use_gpu_delegate,
        )

    def _create_landmarker(
        self,
        model_path: str,
        num_hands: int,
        min_det: float,
        min_pres: float,
        min_track: float,
        use_gpu: bool,
    ) -> vision.HandLandmarker:
        delegates = (
            [mp_python.BaseOptions.Delegate.GPU, mp_python.BaseOptions.Delegate.CPU]
            if use_gpu
            else [mp_python.BaseOptions.Delegate.CPU]
        )
        last_err: Optional[Exception] = None
        for delegate in delegates:
            try:
                base_opts = mp_python.BaseOptions(
                    model_asset_path=model_path,
                    delegate=delegate,
                )
                options = vision.HandLandmarkerOptions(
                    base_options=base_opts,
                    running_mode=vision.RunningMode.VIDEO,
                    num_hands=num_hands,
                    min_hand_detection_confidence=min_det,
                    min_hand_presence_confidence=min_pres,
                    min_tracking_confidence=min_track,
                )
                lm = vision.HandLandmarker.create_from_options(options)
                logger.info("HandLandmarker initialized with %s delegate.", delegate.name)
                return lm
            except Exception as exc:
                last_err = exc
                logger.warning(
                    "Failed to initialize HandLandmarker with %s delegate: %s",
                    delegate.name,
                    exc,
                )
        raise RuntimeError(f"Could not initialize HandLandmarker: {last_err}")

    def detect(self, bgr_frame: np.ndarray, timestamp_ms: int) -> Optional[HandDetection]:
        """Run landmark detection/tracking on a BGR frame and return the primary hand."""
        # MediaPipe VIDEO mode requires strictly increasing timestamps.
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        if self._rgb_buffer is None or self._rgb_buffer.shape != bgr_frame.shape:
            self._rgb_buffer = np.empty_like(bgr_frame)
        cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB, dst=self._rgb_buffer)

        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=self._rgb_buffer)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.hand_landmarks:
            return None

        detections: List[HandDetection] = []
        for idx, lm_list in enumerate(result.hand_landmarks):
            coords = np.array(
                [[lm.x, lm.y, lm.z] for lm in lm_list], dtype=np.float32
            )
            xs = coords[:, 0]
            ys = coords[:, 1]
            bbox_area = float((xs.max() - xs.min()) * (ys.max() - ys.min()))
            cx = float(xs.mean()) - 0.5
            cy = float(ys.mean()) - 0.5
            center_dist = float(np.hypot(cx, cy))

            handedness = "Right"
            score = 1.0
            if result.handedness and idx < len(result.handedness):
                cat = result.handedness[idx][0]
                handedness = cat.category_name or "Right"
                score = float(cat.score)

            detections.append(
                HandDetection(
                    landmarks=coords,
                    handedness=handedness,
                    score=score,
                    bbox_area=bbox_area,
                    center_dist=center_dist,
                )
            )

        if len(detections) == 1:
            return detections[0]

        if self.hand_selection_strategy == "center":
            return min(detections, key=lambda d: d.center_dist)
        return max(detections, key=lambda d: d.bbox_area)

    def close(self) -> None:
        """Release MediaPipe resources."""
        self._landmarker.close()


def draw_landmarks(frame: np.ndarray, detection: HandDetection) -> None:
    """Draw 21 hand landmarks and skeleton connections in-place."""
    h, w = frame.shape[:2]
    pts = (detection.landmarks[:, :2] * np.array([w, h], dtype=np.float32)).astype(
        np.int32
    )
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, tuple(pts[a]), tuple(pts[b]), (0, 255, 128), 2, cv2.LINE_AA)
    for x, y in pts:
        cv2.circle(frame, (int(x), int(y)), 3, (255, 255, 255), -1, cv2.LINE_AA)
