# Real-Time Hand Gesture Recognition System

A fast, accurate, modular hand gesture recognition system built with **MediaPipe Hand Landmarker (Tasks API)**, **OpenCV**, **NumPy**, and **scikit-learn**.

## Folder Structure

```text
Hand Gesture Recognition System/
├── app.py                  # Real-time webcam application + event callbacks
├── collect.py              # Interactive landmark data collection tool
├── train.py                # Session/person-grouped training + evaluation
├── benchmark.py            # FPS & latency benchmark script
├── config.yaml             # All tunable thresholds and settings
├── requirements.txt        # Python dependencies
├── models/                 # hand_landmarker.task & gesture_mlp.joblib
├── data/                   # Collected landmarks.csv
└── src/
    ├── camera.py           # Threaded latest-frame-only capture + optional CLAHE
    ├── landmarks.py        # MediaPipe VIDEO-mode HandLandmarker (GPU->CPU fallback)
    ├── features.py         # Handedness mirroring, normalization, 88-dim features
    ├── classifier.py       # MLP classifier with confidence rejection
    ├── smoothing.py        # EMA probability smoothing + hysteresis
    ├── gestures_dynamic.py # Sliding-window wrist trajectory swipe detector
    └── events.py           # Callback/event bus (on_gesture)
```

## Quick Start

1. **Install dependencies** (Python 3.10+):
   ```bash
   pip install -r requirements.txt
   ```
2. **Generate the starter model** (or train on your own data):
   ```bash
   python train.py --bootstrap
   ```
   *(The MediaPipe `hand_landmarker.task` model is downloaded automatically on first run.)*
3. **Run the real-time app**:
   ```bash
   python app.py
   ```
   - Press `d` to toggle the debug overlay (landmarks + label).
   - Press `q` or `ESC` to quit.

## Collecting Custom Data & Retraining (< 1 minute)

1. Collect samples across multiple sessions/lighting/hands:
   ```bash
   python collect.py --session s1 --person p1
   ```
   Press `0`–`7` to toggle recording for each gesture, `SPACE` to pause, `q` to quit.
2. Train and evaluate (grouped by `person_id` + `session_id`):
   ```bash
   python train.py
   ```
   This saves `models/gesture_mlp.joblib` and `models/eval_report.txt`.

## Supported Gestures

- **Static**: `open_palm`, `fist`, `thumbs_up`, `thumbs_down`, `peace`, `pointing`, `ok_sign`, `none`
- **Dynamic**: `swipe_left`, `swipe_right`

## Tuning Tips (`config.yaml`)

- **Too jumpy / flickering**: Increase `smoothing.hysteresis_hold_frames` (e.g., `4 -> 6`) or lower `smoothing.ema_alpha` (e.g., `0.4 -> 0.25`).
- **Too slow to respond**: Decrease `smoothing.hysteresis_hold_frames` (e.g., `4 -> 2`) or raise `smoothing.ema_alpha`.
- **Too many false positives**: Increase `classifier.confidence_threshold` (e.g., `0.80 -> 0.88`).
- **Swipes not triggering / triggering too easily**: Adjust `dynamic_gestures.min_displacement` and `dynamic_gestures.min_velocity`.
- **Low-light webcam**: Set `camera.use_clahe: true`.

## Benchmark

```bash
python benchmark.py --frames 200
```
Pass `--video path/to/video.mp4` to benchmark on a recorded video.
