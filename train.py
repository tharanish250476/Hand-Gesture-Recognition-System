"""Training pipeline with session/person-grouped splits, augmentation, and evaluation."""

from __future__ import annotations

import argparse
import csv
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import yaml
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import extract_features

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("train")


def load_config(path: str | Path = "config.yaml") -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def augment_landmarks(
    landmarks: np.ndarray,
    rng: np.random.Generator,
    rotation_deg: float = 15.0,
    scale_range: Tuple[float, float] = (0.9, 1.1),
    jitter_std: float = 0.015,
) -> np.ndarray:
    """Apply small rotation, scaling, jitter, and optional mirror to 21x3 landmarks."""
    pts = landmarks.copy()
    theta = np.deg2rad(rng.uniform(-rotation_deg, rotation_deg))
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    pts[:, :2] = pts[:, :2] @ rot.T
    pts *= rng.uniform(scale_range[0], scale_range[1])
    pts += rng.normal(0.0, jitter_std, size=pts.shape).astype(np.float32)
    return pts


def _canonical_pose(label: str) -> np.ndarray:
    """Generate a canonical 21x3 hand pose for bootstrap/starter model training."""
    pts = np.zeros((21, 3), dtype=np.float32)
    # Wrist at (0, 0), palm base
    pts[0] = [0.0, 0.0, 0.0]
    mcp_x = [-0.35, -0.22, 0.0, 0.22, 0.38]
    mcp_y = [-0.25, -0.85, -1.0, -0.85, -0.65]

    # Finger extension state: (thumb, index, middle, ring, pinky) in [0..1]
    states = {
        "open_palm": (1.0, 1.0, 1.0, 1.0, 1.0),
        "fist": (0.2, 0.1, 0.1, 0.1, 0.1),
        "thumbs_up": (1.0, 0.1, 0.1, 0.1, 0.1),
        "thumbs_down": (1.0, 0.1, 0.1, 0.1, 0.1),
        "peace": (0.2, 1.0, 1.0, 0.1, 0.1),
        "pointing": (0.2, 1.0, 0.1, 0.1, 0.1),
        "ok_sign": (0.5, 0.45, 1.0, 1.0, 1.0),
        "none": (0.5, 0.5, 0.5, 0.5, 0.5),
    }[label]

    finger_bases = [(1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]
    for f_idx, (j0, j1, j2, j3) in enumerate(finger_bases):
        ext = states[f_idx]
        bx, by = mcp_x[f_idx], mcp_y[f_idx]
        pts[j0] = [bx, by, 0.0]
        step = 0.25 * ext
        pts[j1] = [bx, by - step, 0.0]
        pts[j2] = [bx, by - 2 * step, 0.0]
        pts[j3] = [bx, by - 3 * step, 0.0]

    if label == "thumbs_down":
        pts[:, 1] = -pts[:, 1]
    elif label == "ok_sign":
        # Bring thumb tip (4) and index tip (8) together
        mid = (pts[4] + pts[8]) * 0.5
        pts[4] = mid
        pts[8] = mid
    return pts


def bootstrap_dataset(
    labels: List[str], samples_per_class: int = 80, seed: int = 42
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Create a synthetic starter dataset with multiple simulated sessions."""
    rng = np.random.default_rng(seed)
    X_list, y_list, groups = [], [], []
    for lbl in labels:
        base = _canonical_pose(lbl)
        for i in range(samples_per_class):
            aug = augment_landmarks(base, rng, rotation_deg=18.0, jitter_std=0.03)
            feats = extract_features(aug, handedness="Right", canonical_rotation=True)
            X_list.append(feats)
            y_list.append(lbl)
            groups.append(f"synth_session_{i % 5}")
    return np.array(X_list, dtype=np.float32), np.array(y_list), np.array(groups)


def load_csv_dataset(
    csv_path: Path,
    cfg: Dict[str, Any],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[np.ndarray], List[str]]:
    """Load landmarks CSV and return raw landmarks, labels, groups, handedness."""
    raw_lms: List[np.ndarray] = []
    labels: List[str] = []
    groups: List[str] = []
    handedness_list: List[str] = []

    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            coords = np.array(
                [float(row[f"{axis}{i}"]) for i in range(21) for axis in ("x", "y", "z")],
                dtype=np.float32,
            ).reshape(21, 3)
            raw_lms.append(coords)
            labels.append(row["label"])
            groups.append(f"{row['person_id']}_{row['session_id']}")
            handedness_list.append(row["handedness"])

    feats = np.array(
        [
            extract_features(
                lm,
                handedness=h,
                canonical_rotation=cfg["features"]["canonical_rotation"],
            )
            for lm, h in zip(raw_lms, handedness_list)
        ],
        dtype=np.float32,
    )
    return feats, np.array(labels), np.array(groups), raw_lms, handedness_list


def main() -> int:
    parser = argparse.ArgumentParser(description="Train gesture MLP classifier")
    parser.add_argument("--config", default="config.yaml", help="Path to config.yaml")
    parser.add_argument(
        "--bootstrap",
        action="store_true",
        help="Train a synthetic starter model without collected CSV data",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    cfg = load_config(args.config)
    tr_cfg = cfg["training"]
    cls_cfg = cfg["classifier"]
    csv_path = Path(cfg["data_collection"]["output_csv"])
    model_path = Path(cls_cfg["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)

    if args.bootstrap or not csv_path.exists():
        logger.info("Using synthetic bootstrap dataset (pass collected CSV to train on real data).")
        X, y, groups = bootstrap_dataset(cls_cfg["labels"], seed=tr_cfg["random_state"])
        raw_lms, handedness_list = None, None
    else:
        X, y, groups, raw_lms, handedness_list = load_csv_dataset(csv_path, cfg)
        logger.info("Loaded %d samples from %s", len(y), csv_path)

    # Group-based train/test split by session/person
    gss = GroupShuffleSplit(
        n_splits=1, test_size=tr_cfg["test_size"], random_state=tr_cfg["random_state"]
    )
    train_idx, test_idx = next(gss.split(X, y, groups))
    X_train, y_train = X[train_idx], y[train_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    # Augment training split only
    if raw_lms is not None and tr_cfg["augmentation_factor"] > 0:
        rng = np.random.default_rng(tr_cfg["random_state"])
        aug_X, aug_y = [X_train], [y_train]
        for idx in train_idx:
            for _ in range(tr_cfg["augmentation_factor"]):
                aug_lm = augment_landmarks(
                    raw_lms[idx],
                    rng,
                    rotation_deg=tr_cfg["rotation_deg"],
                    scale_range=tuple(tr_cfg["scale_range"]),
                    jitter_std=tr_cfg["jitter_std"],
                )
                aug_X.append(
                    extract_features(
                        aug_lm,
                        handedness=handedness_list[idx],
                        canonical_rotation=cfg["features"]["canonical_rotation"],
                    ).reshape(1, -1)
                )
                aug_y.append(np.array([y[idx]]))
        X_train = np.vstack(aug_X)
        y_train = np.concatenate(aug_y)

    pipeline = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "mlp",
                MLPClassifier(
                    hidden_layer_sizes=(128, 64),
                    activation="relu",
                    max_iter=300,
                    early_stopping=True,
                    random_state=tr_cfg["random_state"],
                ),
            ),
        ]
    )
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    classes = list(pipeline.named_steps["mlp"].classes_)
    report = classification_report(y_test, y_pred, zero_division=0)
    cm = confusion_matrix(y_test, y_pred, labels=classes)

    eval_text = (
        f"=== Evaluation Report (Grouped by Session/Person) ===\n"
        f"Train samples: {len(y_train)} | Test samples: {len(y_test)}\n\n"
        f"{report}\n"
        f"Confusion Matrix (labels={classes}):\n{cm}\n"
    )
    print(eval_text)

    report_path = model_path.with_name("eval_report.txt")
    report_path.write_text(eval_text, encoding="utf-8")

    joblib.dump({"pipeline": pipeline, "classes": classes}, model_path)
    elapsed = time.perf_counter() - t0
    logger.info("Saved model to %s in %.2fs", model_path, elapsed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
