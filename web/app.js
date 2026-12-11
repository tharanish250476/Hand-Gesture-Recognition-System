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

const GESTURE_META = {
  open_palm: "🖐️",
  fist: "✊",
  thumbs_up: "👍",
  thumbs_down: "👎",
  peace: "✌️",
  pointing: "☝️",
  ok_sign: "👌",
  pinch: "🤏",
  three: "3️⃣",
  four: "4️⃣",
  rock: "🤘",
  ily: "🤟",
  call_me: "🤙",
  gun: "👉",
  vulcan: "🖖",
  swipe_left: "⬅️",
  swipe_right: "➡️",
  swipe_up: "⬆️",
  swipe_down: "⬇️",
};

const video = document.getElementById("webcam");
const canvas = document.getElementById("overlay");
const ctx = canvas.getContext("2d");
const gestureBadge = document.getElementById("gestureBadge");
const perfBadge = document.getElementById("perfBadge");
const reactionEl = document.getElementById("reaction");
const startBtn = document.getElementById("startBtn");
const debugBtn = document.getElementById("debugBtn");
const soundBtn = document.getElementById("soundBtn");
const statusText = document.getElementById("statusText");
const gestureGrid = document.getElementById("gestureGrid");

// Build interactive gesture reference cards
const cardMap = new Map();
for (const [name, emoji] of Object.entries(GESTURE_META)) {
  const card = document.createElement("div");
  card.className = "gesture-card";
  card.innerHTML = `<span class="emoji">${emoji}</span>${name}`;
  gestureGrid.appendChild(card);
  cardMap.set(name, card);
}

let handLandmarker = null;
let running = false;
let debugOverlay = true;
let soundEnabled = false;
let audioCtx = null;
let lastVideoTime = -1;
let emaFps = 0;
let prevFrameT = performance.now();
let lastRenderedGesture = "";
let lastActiveCard = null;
let lastPerfUpdateT = 0;
let reactionTimer = null;

// Temporal smoothing (majority vote + hysteresis)
const voteWindow = [];
const VOTE_SIZE = 5;
let activeLabel = "none";
let candidateLabel = "none";
let candidateCount = 0;
const HOLD_FRAMES = 3;

// Dynamic swipe state
const wristHistory = [];
const SWIPE_WINDOW = 8;
let lastSwipeT = 0;

debugBtn.addEventListener("click", () => {
  debugOverlay = !debugOverlay;
  debugBtn.textContent = `Debug Overlay: ${debugOverlay ? "ON" : "OFF"}`;
  if (!debugOverlay) ctx.clearRect(0, 0, canvas.width, canvas.height);
});

soundBtn.addEventListener("click", () => {
  soundEnabled = !soundEnabled;
  soundBtn.textContent = `Sound FX: ${soundEnabled ? "ON" : "OFF"}`;
  if (soundEnabled && !audioCtx) {
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  }
});

function playBeep() {
  if (!soundEnabled || !audioCtx) return;
  const osc = audioCtx.createOscillator();
  const gain = audioCtx.createGain();
  osc.type = "sine";
  osc.frequency.value = 520;
  gain.gain.setValueAtTime(0.08, audioCtx.currentTime);
  gain.gain.exponentialRampToValueAtTime(0.001, audioCtx.currentTime + 0.12);
  osc.connect(gain);
  gain.connect(audioCtx.destination);
  osc.start();
  osc.stop(audioCtx.currentTime + 0.12);
}

function triggerReaction(label) {
  const emoji = GESTURE_META[label];
  if (!emoji) return;
  reactionEl.textContent = emoji;
  reactionEl.classList.add("show");
  clearTimeout(reactionTimer);
  reactionTimer = setTimeout(() => reactionEl.classList.remove("show"), 450);
  playBeep();
}

startBtn.addEventListener("click", async () => {
  startBtn.disabled = true;
  statusText.textContent = "Loading MediaPipe Hand Landmarker...";
  try {
    await initLandmarker();
    await startCamera();
    running = true;
    statusText.textContent = "Running! Show any hand gesture or swipe.";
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
        minHandDetectionConfidence: 0.55,
        minHandPresenceConfidence: 0.55,
        minTrackingConfidence: 0.55,
      });
      return;
    } catch {
      // Fall back to CPU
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

function dist2D(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

function isFingerExtended(lm, tipIdx, pipIdx, mcpIdx) {
  const wrist = lm[0];
  return (
    dist2D(wrist, lm[tipIdx]) > dist2D(wrist, lm[pipIdx]) * 1.08 &&
    dist2D(wrist, lm[tipIdx]) > dist2D(wrist, lm[mcpIdx]) * 1.15
  );
}

function isThumbExtended(lm) {
  const palm = Math.max(dist2D(lm[0], lm[9]), 1e-5);
  return (
    dist2D(lm[4], lm[17]) > dist2D(lm[3], lm[17]) * 1.05 &&
    dist2D(lm[4], lm[5]) > palm * 0.45
  );
}

function classifyLandmarks(lm) {
  const palm = Math.max(dist2D(lm[0], lm[9]), 1e-5);
  const thumb = isThumbExtended(lm);
  const index = isFingerExtended(lm, 8, 6, 5);
  const middle = isFingerExtended(lm, 12, 10, 9);
  const ring = isFingerExtended(lm, 16, 14, 13);
  const pinky = isFingerExtended(lm, 20, 18, 17);
  const pinchDist = dist2D(lm[4], lm[8]) / palm;

  if (pinchDist < 0.35) {
    if (middle && ring && pinky) return ["ok_sign", 0.94];
    if (!middle && !ring && !pinky) return ["pinch", 0.90];
  }

  if (!index && !middle && !ring && !pinky) {
    const thumbDy = lm[4].y - lm[2].y;
    const thumbDx = Math.abs(lm[4].x - lm[2].x);
    if (thumb && Math.abs(thumbDy) > thumbDx * 0.8) {
      return thumbDy < 0 ? ["thumbs_up", 0.94] : ["thumbs_down", 0.94];
    }
    if (!thumb) return ["fist", 0.93];
  }

  if (thumb && !index && !middle && !ring && pinky) return ["call_me", 0.92];
  if (thumb && index && !middle && !ring && !pinky) return ["gun", 0.91];
  if (index && !middle && !ring && pinky) {
    return thumb ? ["ily", 0.93] : ["rock", 0.92];
  }

  if (index && middle && ring && pinky) {
    const midRingGap = dist2D(lm[12], lm[16]) / palm;
    if (midRingGap > 0.35) return ["vulcan", 0.90];
    return thumb ? ["open_palm", 0.96] : ["four", 0.92];
  }

  if (index && middle && ring && !pinky) return ["three", 0.92];
  if (index && middle && !ring && !pinky) return ["peace", 0.94];
  if (index && !middle && !ring && !pinky) return ["pointing", 0.94];

  return ["none", 0.50];
}

function smoothGesture(rawLabel) {
  voteWindow.push(rawLabel);
  if (voteWindow.length > VOTE_SIZE) voteWindow.shift();

  const counts = {};
  let topLabel = rawLabel;
  let topCount = 0;
  for (const lbl of voteWindow) {
    counts[lbl] = (counts[lbl] || 0) + 1;
    if (counts[lbl] > topCount) {
      topCount = counts[lbl];
      topLabel = lbl;
    }
  }

  if (topLabel === activeLabel) {
    candidateLabel = topLabel;
    candidateCount = 0;
  } else {
    if (topLabel === candidateLabel) {
      candidateCount++;
    } else {
      candidateLabel = topLabel;
      candidateCount = 1;
    }
    if (candidateCount >= HOLD_FRAMES) {
      activeLabel = candidateLabel;
      candidateCount = 0;
      if (activeLabel !== "none") triggerReaction(activeLabel);
    }
  }
  return activeLabel;
}

function detectSwipe(wrist) {
  const now = performance.now() / 1000;
  wristHistory.push({ x: wrist.x, y: wrist.y, t: now });
  if (wristHistory.length > SWIPE_WINDOW) wristHistory.shift();
  if (wristHistory.length < SWIPE_WINDOW || now - lastSwipeT < 0.7) return null;

  const first = wristHistory[0];
  const last = wristHistory[wristHistory.length - 1];
  const dt = last.t - first.t;
  if (dt <= 1e-4) return null;

  const dx = last.x - first.x;
  const dy = last.y - first.y;
  const absDx = Math.abs(dx);
  const absDy = Math.abs(dy);

  if (absDx > 0.16 && absDy / absDx < 0.55 && absDx / dt > 0.7) {
    lastSwipeT = now;
    wristHistory.length = 0;
    const dir = dx < 0 ? "swipe_right" : "swipe_left";
    triggerReaction(dir);
    return dir;
  }

  if (absDy > 0.16 && absDx / absDy < 0.55 && absDy / dt > 0.7) {
    lastSwipeT = now;
    wristHistory.length = 0;
    const dir = dy < 0 ? "swipe_up" : "swipe_down";
    triggerReaction(dir);
    return dir;
  }

  return null;
}

function drawHand(lm) {
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = "#10b981";
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (const [a, b] of HAND_CONNECTIONS) {
    ctx.moveTo(lm[a].x * canvas.width, lm[a].y * canvas.height);
    ctx.lineTo(lm[b].x * canvas.width, lm[b].y * canvas.height);
  }
  ctx.stroke();

  ctx.fillStyle = "#ffffff";
  ctx.beginPath();
  for (const pt of lm) {
    const x = pt.x * canvas.width;
    const y = pt.y * canvas.height;
    ctx.moveTo(x + 3, y);
    ctx.arc(x, y, 3, 0, Math.PI * 2);
  }
  ctx.fill();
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

    const badgeText = `Gesture: ${label} (${conf.toFixed(2)})`;
    if (badgeText !== lastRenderedGesture) {
      lastRenderedGesture = badgeText;
      gestureBadge.textContent = badgeText;
      gestureBadge.classList.toggle("active", label !== "none");

      if (lastActiveCard) lastActiveCard.classList.remove("active");
      const nextCard = cardMap.get(label);
      if (nextCard) {
        nextCard.classList.add("active");
        lastActiveCard = nextCard;
      } else {
        lastActiveCard = null;
      }
    }

    if (now - lastPerfUpdateT > 200) {
      lastPerfUpdateT = now;
      perfBadge.textContent = `FPS: ${emaFps.toFixed(1)} | Latency: ${latencyMs.toFixed(1)} ms`;
    }
  }

  requestAnimationFrame(loop);
}
