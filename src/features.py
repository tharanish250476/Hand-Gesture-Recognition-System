"""Landmark normalization and engineered geometric feature extraction."""

from __future__ import annotations

import numpy as np

# MediaPipe hand landmark indices
WRIST = 0
THUMB_CMC, THUMB_MCP, THUMB_IP, THUMB_TIP = 1, 2, 3, 4
INDEX_MCP, INDEX_PIP, INDEX_DIP, INDEX_TIP = 5, 6, 7, 8
MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP = 9, 10, 11, 12
RING_MCP, RING_PIP, RING_DIP, RING_TIP = 13, 14, 15, 16
PINKY_MCP, PINKY_PIP, PINKY_DIP, PINKY_TIP = 17, 18, 19, 20

FINGERTIPS = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
FINGER_MCPS = (THUMB_MCP, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)
JOINT_TRIPLETS = (
    (THUMB_CMC, THUMB_MCP, THUMB_IP),
    (THUMB_MCP, THUMB_IP, THUMB_TIP),
    (INDEX_MCP, INDEX_PIP, INDEX_DIP),
    (INDEX_PIP, INDEX_DIP, INDEX_TIP),
    (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_DIP),
    (MIDDLE_PIP, MIDDLE_DIP, MIDDLE_TIP),
    (RING_MCP, RING_PIP, RING_DIP),
    (RING_PIP, RING_DIP, RING_TIP),
    (PINKY_MCP, PINKY_PIP, PINKY_DIP),
    (PINKY_PIP, PINKY_DIP, PINKY_TIP),
)

FEATURE_DIM = 88


def normalize_landmarks(
    landmarks: np.ndarray,
    handedness: str = "Right",
    canonical_rotation: bool = True,
) -> np.ndarray:
    """Normalize 21x3 landmarks for position, scale, handedness, and rotation.

    1. Mirror left hand to right hand so both share canonical geometry.
    2. Translate wrist (0) to origin.
    3. Scale by palm size (distance from wrist 0 to middle_mcp 9).
    4. Optionally rotate in XY plane so wrist->middle_mcp aligns with -Y.
    """
    pts = landmarks.astype(np.float32, copy=True)

    if handedness.lower() == "left":
        pts[:, 0] = -pts[:, 0]

    pts -= pts[WRIST]

    palm_size = float(np.linalg.norm(pts[MIDDLE_MCP]))
    if palm_size < 1e-6:
        palm_size = 1.0
    pts /= palm_size

    if canonical_rotation:
        vx, vy = float(pts[MIDDLE_MCP, 0]), float(pts[MIDDLE_MCP, 1])
        # Target direction is (0, -1) in image coordinates (upwards)
        angle = np.arctan2(vx, -vy)
        cos_a = float(np.cos(angle))
        sin_a = float(np.sin(angle))
        x_new = pts[:, 0] * cos_a - pts[:, 1] * sin_a
        y_new = pts[:, 0] * sin_a + pts[:, 1] * cos_a
        pts[:, 0] = x_new
        pts[:, 1] = y_new

    return pts


def _joint_angle(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
    """Compute angle (in radians, normalized to [0, 1] via /pi) at vertex b."""
    v1 = a - b
    v2 = c - b
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 0.0
    cos_theta = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return float(np.arccos(cos_theta) / np.pi)


def extract_features(
    landmarks: np.ndarray,
    handedness: str = "Right",
    canonical_rotation: bool = True,
) -> np.ndarray:
    """Extract an 88-dim float32 feature vector from raw 21x3 landmarks."""
    norm = normalize_landmarks(
        landmarks, handedness=handedness, canonical_rotation=canonical_rotation
    )

    # 1. 63 normalized landmark coordinates
    flat_coords = norm.reshape(-1)

    # 2. 5 finger extension ratios: dist(wrist, tip) / (dist(wrist, mcp) + eps)
    ext_ratios = np.empty(5, dtype=np.float32)
    for i, (tip, mcp) in enumerate(zip(FINGERTIPS, FINGER_MCPS)):
        tip_dist = float(np.linalg.norm(norm[tip]))
        mcp_dist = float(np.linalg.norm(norm[mcp])) + 1e-4
        ext_ratios[i] = tip_dist / mcp_dist

    # 3. 10 joint angles (normalized [0, 1])
    angles = np.empty(len(JOINT_TRIPLETS), dtype=np.float32)
    for i, (a, b, c) in enumerate(JOINT_TRIPLETS):
        angles[i] = _joint_angle(norm[a], norm[b], norm[c])

    # 4. 10 key distances: 5 fingertip-to-wrist + 4 adjacent tips + thumb-index pinch
    dists = np.empty(10, dtype=np.float32)
    for i, tip in enumerate(FINGERTIPS):
        dists[i] = float(np.linalg.norm(norm[tip]))
    for i in range(4):
        dists[5 + i] = float(np.linalg.norm(norm[FINGERTIPS[i]] - norm[FINGERTIPS[i + 1]]))
    dists[9] = float(np.linalg.norm(norm[THUMB_TIP] - norm[INDEX_TIP]))

    return np.concatenate([flat_coords, ext_ratios, angles, dists]).astype(np.float32)
