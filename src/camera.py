"""Threaded webcam capture with latest-frame-only semantics and optional CLAHE."""

from __future__ import annotations

import logging
import threading
import time
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class CameraError(RuntimeError):
    """Raised when the camera cannot be opened or read."""


class ThreadedCamera:
    """Captures frames in a background thread, keeping only the latest frame.

    Old frames are overwritten rather than buffered so end-to-end latency
    stays bounded even if inference temporarily slows down.
    """

    def __init__(
        self,
        device_id: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        flip_horizontal: bool = True,
        use_clahe: bool = False,
        clahe_clip_limit: float = 2.0,
        clahe_tile_grid_size: int = 8,
    ) -> None:
        self.device_id = device_id
        self.width = width
        self.height = height
        self.fps = fps
        self.flip_horizontal = flip_horizontal
        self.use_clahe = use_clahe

        self._clahe = (
            cv2.createCLAHE(
                clipLimit=clahe_clip_limit,
                tileGridSize=(clahe_tile_grid_size, clahe_tile_grid_size),
            )
            if use_clahe
            else None
        )

        self._cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_timestamp_ms: int = 0
        self._frame_seq: int = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._last_error: Optional[str] = None

    def start(self) -> "ThreadedCamera":
        """Open the camera and start the background capture thread."""
        self._cap = cv2.VideoCapture(self.device_id, cv2.CAP_DSHOW)
        if not self._cap.isOpened():
            # Fallback to default backend if CAP_DSHOW fails (e.g., Linux/macOS)
            self._cap = cv2.VideoCapture(self.device_id)

        if not self._cap.isOpened():
            raise CameraError(
                f"Unable to open camera device {self.device_id}. "
                "Check that a webcam is connected, not in use by another app, "
                "and camera permissions are granted."
            )

        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)
        self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._running = True
        self._thread = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        logger.info(
            "Camera %d started (%dx%d @ %d FPS)",
            self.device_id,
            self.width,
            self.height,
            self.fps,
        )
        return self

    def _capture_loop(self) -> None:
        """Continuously read frames and store only the most recent one."""
        assert self._cap is not None
        consecutive_failures = 0
        while self._running:
            ok, frame = self._cap.read()
            if not ok or frame is None:
                consecutive_failures += 1
                if consecutive_failures >= 30:
                    self._last_error = (
                        "Camera stream lost: failed to read 30 consecutive frames."
                    )
                    logger.error(self._last_error)
                    self._running = False
                    break
                time.sleep(0.005)
                continue

            consecutive_failures = 0
            if self.flip_horizontal:
                frame = cv2.flip(frame, 1)

            if self._clahe is not None:
                ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
                ycrcb[:, :, 0] = self._clahe.apply(ycrcb[:, :, 0])
                frame = cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)

            ts_ms = int(time.perf_counter() * 1000)
            with self._lock:
                self._latest_frame = frame
                self._latest_timestamp_ms = ts_ms
                self._frame_seq += 1

    def read_latest(
        self, last_seq: int = -1
    ) -> Tuple[Optional[np.ndarray], int, int]:
        """Return (frame, timestamp_ms, seq) if a newer frame is available.

        Returns (None, 0, last_seq) if no new frame has arrived yet.
        """
        if self._last_error is not None:
            raise CameraError(self._last_error)

        with self._lock:
            if self._latest_frame is None or self._frame_seq == last_seq:
                return None, 0, last_seq
            return self._latest_frame, self._latest_timestamp_ms, self._frame_seq

    def stop(self) -> None:
        """Stop the capture thread and release the camera."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None
        logger.info("Camera %d stopped.", self.device_id)
