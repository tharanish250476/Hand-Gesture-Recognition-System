import {
  FilesetResolver,
  HandLandmarker,
} from "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/vision_bundle.mjs";

const HAND_CONNECTIONS = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [0, 9], [9, 10], [10, 11], [11, 12],
  [0, 13], [13, 14], [14, 15], [15, 16],
  [0, 17], [17, 18], [18, 19], [19, 20],
  [5, 9], [9, 13], [13, 17],
];

const video = document.getElementById("webcam");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");
const gestureBadge = document.getElementById("gestureBadge");
const perfBadge = document.getElementById("perfBadge");
const startBtn = document.getElementById("startBtn");
const debugBtn = document.getElementById("debugBtn");
const statusText = document.getElementById("statusText");

let handLandmarker = null;
let running = false;
let debugOverlay = true;
let lastVideoTime = -1;
let emaFps = 0;
let prevFrameT = performance.now();

// Temporal smoothing & hysteresis state
let activeLabel = "none";
let candidateLabel = "none";
let candidateCount = 0;
const HOLD_FRAMES = 4;

// Dynamic swipe state
const wristHistory = [];
const SWIPE_WINDOW = 10;
let lastSwipeT = 0;

debugBtn.addEventListener("click", () => {
  debugOverlay = !debugOverlay;
  debugBtn.textContent = `Debug Overlay: ${debugOverlay ? "ON" : "OFF"}`;
  if (!debugOverlay) ctx.clearRect(0, 0, canvas.width, canvas.height);
});

startBtn.addEventListener("click", async () => {
  startBtn.disabled = true;
  statusText.textContent = "Loading MediaPipe Hand Landmarker...";
  try {
    await initLandmarker();
    await startCamera();
    running = true;
    statusText.textContent = "Running. Show your hand to the camera.";
    requestAnimationFrame(loop);
  } catch (err) {
    statusText.textContent = `Error: ${err.message}`;
    startBtn.disabled = false;
  }
});

async function initLandmarker() {
  if (handLandmarker) return;
  const vision = await FilesetResolver.forVisionTasks(
    "https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.14/wasm"
  );
  for (const delegate of ["GPU", "CPU"]) {
    try {
      handLandmarker = await HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath:
            "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task",
          delegate,
        },
        runningMode: "VIDEO",
        numHands: 1,
        minHandDetectionConfidence: 0.6,
        minHandPresenceConfidence: 0.6,
        minTrackingConfidence: 0.6,
      });
      return;
    } catch {
      // Fall back to CPU if GPU delegate fails
    }
  }
  throw new Error("Failed to initialize MediaPipe HandLandmarker.");
}

async function startCamera() {
  const stream = await navigator.mediaDevices.getUserMedia({
    video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" },
    audio: false,
  });
  video.srcObject = stream;
  await new Promise((resolve) => {
    video.onloadedmetadata = () => {
      canvas.width = video.videoWidth;
      canvas.height = video.videoHeight;
      resolve();
    };
  });
}

function dist(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y, (a.z || 0) - (b.z || 0));
}

function classifyLandmarks(lm) {
  const wrist = lm[0];
  const palm = Math.max(dist(wrist, lm[9]), 1e-5);

  const thumbExt = dist(wrist, lm[4]) / dist(wrist, lm[2]) > 1.25;
  const indexExt = dist(wrist, lm[8]) / dist(wrist, lm[5]) > 1.35;
  const middleExt = dist(wrist, lm[12]) / dist(wrist, lm[9]) > 1.35;
  const ringExt = dist(wrist, lm[16]) / dist(wrist, lm[13]) > 1.35;
  const pinkyExt = dist(wrist, lm[20]) / dist(wrist, lm[17]) > 1.35;

  const pinchDist = dist(lm[4], lm[8]) / palm;

  if (pinchDist < 0.35 && middleExt && ringExt && pinkyExt) return ["ok_sign", 0.92];
  if (indexExt && middleExt && ringExt && pinkyExt && thumbExt) return ["open_palm", 0.95];
  if (!indexExt && !middleExt && !ringExt && !pinkyExt) {
    if (thumbExt) {
      return lm[4].y < lm[2].y ? ["thumbs_up", 0.92] : ["thumbs_down", 0.92];
    }
    return ["fist", 0.9];
  }
  if (indexExt && middleExt && !ringExt && !pinkyExt) return ["peace", 0.93];
  if (indexExt && !middleExt && !ringExt && !pinkyExt) return ["pointing", 0.93];
  return ["none", 0.5];
}

function smoothGesture(rawLabel) {
  if (rawLabel === activeLabel) {
    candidateLabel = rawLabel;
    candidateCount = 0;
  } else {
    if (rawLabel === candidateLabel) {
      candidateCount++;
    } else {
      candidateLabel = rawLabel;
      candidateCount = 1;
    }
    if (candidateCount >= HOLD_FRAMES) {
      activeLabel = candidateLabel;
      candidateCount = 0;
    }
  }
  return activeLabel;
}

function detectSwipe(wrist) {
  const now = performance.now() / 1000;
  wristHistory.push({ x: wrist.x, y: wrist.y, t: now });
  if (wristHistory.length > SWIPE_WINDOW) wristHistory.shift();
  if (wristHistory.length < SWIPE_WINDOW || now - lastSwipeT < 0.8) return null;

  const first = wristHistory[0];
  const last = wristHistory[wristHistory.length - 1];
  const dt = last.t - first.t;
  if (dt <= 1e-4) return null;

  const dx = last.x - first.x;
  const dy = last.y - first.y;
  if (Math.abs(dx) < 0.18) return null;
  if (Math.abs(dy) / Math.abs(dx) > 0.5) return null;
  if (Math.abs(dx) / dt < 0.8) return null;

  lastSwipeT = now;
  wristHistory.length = 0;
  // Video is mirrored in CSS, so invert dx for natural screen direction
  return dx < 0 ? "swipe_right" : "swipe_left";
}

function drawHand(lm) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = "#10b981";
  ctx.lineWidth = 2;
  for (const [a, b] of HAND_CONNECTIONS) {
    ctx.beginPath();
    ctx.moveTo(lm[a].x * canvas.width, lm[a].y * canvas.height);
    ctx.lineTo(lm[b].x * canvas.width, lm[b].y * canvas.height);
    ctx.stroke();
  }
  ctx.fillStyle = "#ffffff";
  for (const pt of lm) {
    ctx.beginPath();
    ctx.arc(pt.x * canvas.width, pt.y * canvas.height, 3, 0, Math.PI * 2);
    ctx.fill();
  }
}

function loop() {
  if (!running) return;

  if (video.currentTime !== lastVideoTime) {
    lastVideoTime = video.currentTime;
    const t0 = performance.now();
    const res = handLandmarker.detectForVideo(video, t0);

    let label = "none";
    let conf = 0;

    if (res.landmarks && res.landmarks.length > 0) {
      const lm = res.landmarks[0];
      if (debugOverlay) drawHand(lm);
      const [rawLabel, rawConf] = classifyLandmarks(lm);
      label = smoothGesture(rawLabel);
      conf = rawConf;

      const swipe = detectSwipe(lm[0]);
      if (swipe) {
        label = swipe;
        conf = 1.0;
      }
    } else {
      if (debugOverlay) ctx.clearRect(0, 0, canvas.width, canvas.height);
      wristHistory.length = 0;
      label = smoothGesture("none");
    }

    const latencyMs = performance.now() - t0;
    const now = performance.now();
    const instFps = 1000 / Math.max(now - prevFrameT, 1e-3);
    prevFrameT = now;
    emaFps = emaFps === 0 ? instFps : 0.9 * emaFps + 0.1 * instFps;

    gestureBadge.textContent = `Gesture: ${label} (${conf.toFixed(2)})`;
    gestureBadge.classList.toggle("active", label !== "none");
    perfBadge.textContent = `FPS: ${emaFps.toFixed(1)} | Latency: ${latencyMs.toFixed(1)} ms`;
  }

  requestAnimationFrame(loop);
}
