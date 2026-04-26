/**
 * EmotiScan — Frontend Logic
 * ─────────────────────────────────────────────────────────────────────────────
 * Captures webcam frames → sends to Flask /api/detect →
 * renders face bounding boxes + emotion bars + history chips
 */

const API = "http://127.0.0.1:5050";

// ── Config ───────────────────────────────────────────────────────────────────
const DETECT_INTERVAL_MS = 200;   // detection frequency
const HISTORY_MAX        = 20;    // max chips in history
const SMOOTHING          = 0.8;   // 80% old frame, 20% new frame (reduces jitter)

// ── State ────────────────────────────────────────────────────────────────────
let stream        = null;
let isRunning     = false;
let lastFrameTime = performance.now();
let frameCount    = 0;
let emotionMeta   = {};
let emotions      = [];
let history       = [];
let currentUploadedImage = null;
let smoothedProbs = null;

// E-Learning Tracking
let totalChecks = 0;
let focusedChecks = 0;

// ── DOM Refs ─────────────────────────────────────────────────────────────────
const video          = document.getElementById("video");
const overlayCanvas  = document.getElementById("overlay-canvas");
const captureCanvas  = document.getElementById("capture-canvas");
const ctx            = overlayCanvas.getContext("2d");
const startBtn       = document.getElementById("start-btn");
const stopBtn        = document.getElementById("stop-btn");
const detectBtn      = document.getElementById("detect-btn");
const uploadBtn      = document.getElementById("upload-btn");
const uploadInput    = document.getElementById("upload-input");
const faceCountText  = document.getElementById("face-count-text");
const faceCountPill  = document.getElementById("face-count-pill");
const dominantEmoji  = document.getElementById("dominant-emoji");
const dominantEmotion= document.getElementById("dominant-emotion");
const dominantConf   = document.getElementById("dominant-confidence");
const dominantPulse  = document.getElementById("dominant-pulse");
const barsList       = document.getElementById("bars-list");
const historyChips   = document.getElementById("history-chips");
const statusBadge    = document.getElementById("status-badge");
const modelBadge     = document.getElementById("model-badge");
const fpsCounter     = document.getElementById("fps-counter");
const camPlaceholder = document.getElementById("cam-placeholder");
const videoContainer = document.getElementById("video-container");

// Engagement DOM
const attentionBadge = document.getElementById("attention-badge");
const engagementCard = document.getElementById("engagement-card");
const engagementScore= document.getElementById("engagement-score");
const engagementBar  = document.getElementById("engagement-bar");
const grayToggle     = document.getElementById("gray-toggle");

// ── Boot: fetch API status ────────────────────────────────────────────────────
async function init() {
  try {
    const res  = await fetch(`${API}/api/status`);
    const data = await res.json();
    emotions    = data.emotions   || [];
    emotionMeta = data.emotion_meta || {};

    modelBadge.textContent = data.model_loaded
      ? "✓ Model Loaded"
      : "⚠ Demo Mode";
    modelBadge.style.color = data.model_loaded ? "#22c55e" : "#f97316";

    buildBars();
  } catch (e) {
    modelBadge.textContent = "✗ Backend Offline";
    modelBadge.style.color = "#ef4444";
    console.warn("Backend not reachable:", e);
  }
}

// ── Build Emotion Bars ────────────────────────────────────────────────────────
function buildBars() {
  barsList.innerHTML = "";
  emotions.forEach(em => {
    const meta = emotionMeta[em] || { emoji: "😐", color: "#64748b" };
    const row  = document.createElement("div");
    row.className = "bar-row";
    row.id = `bar-row-${em}`;
    row.innerHTML = `
      <span class="bar-emoji">${meta.emoji}</span>
      <span class="bar-label">${em}</span>
      <div class="bar-track">
        <div class="bar-fill" id="bar-fill-${em}" style="background:${meta.color}; width:0%"></div>
      </div>
      <span class="bar-pct" id="bar-pct-${em}">0%</span>
    `;
    barsList.appendChild(row);
  });
}

// ── Start Camera ──────────────────────────────────────────────────────────────
startBtn.addEventListener("click", async () => {
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" },
    });
    video.srcObject = stream;
    await video.play();

    camPlaceholder.classList.add("hidden");
    video.style.display = "block";
    overlayCanvas.style.transform = "scaleX(-1)";
    currentUploadedImage = null;
    isRunning = true;

    startBtn.disabled    = true;
    stopBtn.disabled     = false;
    detectBtn.disabled   = false;

    statusBadge.textContent = "● LIVE";
    statusBadge.classList.add("active");

    requestAnimationFrame(fpsLoop);
  } catch (e) {
    alert("Camera access denied or unavailable:\n" + e.message);
  }
});

// ── Stop Camera ───────────────────────────────────────────────────────────────
stopBtn.addEventListener("click", stopCamera);
function stopCamera() {
  if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; }
  isRunning = false;

  startBtn.disabled    = false;
  stopBtn.disabled     = true;
  detectBtn.disabled   = true;

  statusBadge.textContent = "● OFFLINE";
  statusBadge.classList.remove("active");

  if (!currentUploadedImage) {
    camPlaceholder.classList.remove("hidden");
    ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    resetUI();
  }
}

// ── FPS Counter Loop ──────────────────────────────────────────────────────────
function fpsLoop(now) {
  frameCount++;
  if (now - lastFrameTime >= 1000) {
    fpsCounter.textContent = `${frameCount} FPS`;
    frameCount    = 0;
    lastFrameTime = now;
  }
  if (isRunning) requestAnimationFrame(fpsLoop);
}

// ── Detect Frame (Manual Trigger) ─────────────────────────────────────────────
async function detectFrame() {
  if (!isRunning || video.readyState < 2) return;

  // Set button to loading state
  detectBtn.disabled = true;
  detectBtn.textContent = "⏳ Detecting...";

  // Sync canvas size to video element
  overlayCanvas.width  = video.videoWidth;
  overlayCanvas.height = video.videoHeight;
  captureCanvas.width  = video.videoWidth;
  captureCanvas.height = video.videoHeight;

  // Draw mirrored frame to capture canvas
  const cctx = captureCanvas.getContext("2d");
  cctx.save();
  cctx.translate(captureCanvas.width, 0);
  cctx.scale(-1, 1);
  cctx.drawImage(video, 0, 0, captureCanvas.width, captureCanvas.height);
  cctx.restore();

  const base64 = captureCanvas.toDataURL("image/jpeg", 0.75);

  try {
    const res  = await fetch(`${API}/api/detect`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ image: base64 }),
    });
    if (res.ok) {
      const data = await res.json();
      renderResults(data);
    }
  } catch (e) {
    console.error("Detection failed:", e);
  } finally {
    // Reset button
    detectBtn.disabled = false;
    detectBtn.textContent = "🔍 Detect";
  }
}

// Bind detection button
detectBtn.addEventListener("click", detectFrame);

// ── Render Detection Results ──────────────────────────────────────────────────
function renderResults(data) {
  const { faces = [] } = data;

  // Face count pill
  if (faces.length === 0) {
    faceCountText.textContent = "No faces detected";
    faceCountPill.style.borderColor = "var(--border)";
    resetDominant();
    attentionBadge.textContent = "👁️ No Face";
    attentionBadge.className = "badge";
  } else {
    const n = faces.length;
    faceCountText.textContent = `${n} face${n > 1 ? "s" : ""} detected`;
    faceCountPill.style.borderColor = "rgba(99,102,241,0.5)";

    // Update E-Learning Monitor
    totalChecks++;
    if (faces[0].focused) focusedChecks++;
    
    engagementCard.style.display = "block";
    const scorePct = Math.round((focusedChecks / totalChecks) * 100);
    engagementScore.textContent = `${scorePct}%`;
    engagementBar.style.width = `${scorePct}%`;
    
    if (scorePct < 60) {
      engagementScore.style.color = "var(--red)";
      engagementBar.style.background = "var(--red)";
    } else {
      engagementScore.style.color = "var(--green)";
      engagementBar.style.background = "var(--green)";
    }

    if (!faces[0].focused) {
      attentionBadge.textContent = "⚠️ Distracted";
      attentionBadge.className = "badge badge-distracted";
      videoContainer.classList.add("distracted-vignette");
    } else {
      attentionBadge.textContent = "👁️ Focused";
      attentionBadge.className = "badge badge-focused";
      videoContainer.classList.remove("distracted-vignette");
    }

    // In manual mode, we don't need EMA smoothing since each click is an independent event
    let bestEm = faces[0].emotion;
    let bestVal = faces[0].confidence;
    
    // Fallback logic for safety
    if (!bestVal || bestVal < 0) {
      bestVal = -1;
      emotions.forEach(em => {
        if ((faces[0].probabilities[em] || 0) > bestVal) {
          bestVal = faces[0].probabilities[em];
          bestEm = em;
        }
      });
      faces[0].emotion = bestEm;
      faces[0].confidence = bestVal.toFixed(1);
    }

    // Override emotion if completely distracted
    if (!faces[0].focused) {
      faces[0].emotion = "Distracted";
      faces[0].confidence = 100;
      emotionMeta["Distracted"] = { emoji: "⚠️", color: "#ef4444", bg: "rgba(239,68,68,0.15)" };
    }

    // Update dominant from face[0]
    updateDominant(faces[0]);
    updateBars(faces[0].probabilities || {});
    addHistory(faces[0].emotion);
  }

  // Draw bounding boxes
  drawBoxes(faces);
}

// ── Draw Face Boxes on Overlay Canvas ────────────────────────────────────────
function drawBoxes(faces) {
  ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);

  if (currentUploadedImage) {
    ctx.drawImage(currentUploadedImage, 0, 0, overlayCanvas.width, overlayCanvas.height);
  }

  faces.forEach(face => {
    const [x, y, w, h] = face.box;
    const meta = emotionMeta[face.emotion] || { color: "#6366f1", emoji: "😐" };
    const color = meta.color;

    // Outer glow
    ctx.shadowColor = color;
    ctx.shadowBlur  = 12;
    ctx.strokeStyle = color;
    ctx.lineWidth   = 2.5;
    ctx.strokeRect(x, y, w, h);
    ctx.shadowBlur = 0;

    // Corner brackets
    const cLen = Math.min(w, h) * 0.2;
    ctx.lineWidth = 3.5;
    drawCorner(ctx, x, y, cLen, cLen, color);
    drawCorner(ctx, x + w, y, -cLen, cLen, color);
    drawCorner(ctx, x, y + h, cLen, -cLen, color);
    drawCorner(ctx, x + w, y + h, -cLen, -cLen, color);
    
    // Draw Eyes
    if (face.eyes) {
      face.eyes.forEach(eye => {
        const [ex, ey, ew, eh] = eye;
        ctx.strokeStyle = "rgba(34,197,94,0.8)";
        ctx.lineWidth = 2;
        ctx.strokeRect(ex, ey, ew, eh);
      });
    }

    // Label pill above face
    const label = `${meta.emoji} ${face.emotion} ${face.confidence}%`;
    ctx.font = "bold 14px Inter, sans-serif";
    const tw = ctx.measureText(label).width;
    const px = 10, py = 5;
    const bx = x, by = y - 34;
    const bw = tw + px * 2, bh = 26;

    ctx.fillStyle = `${color}cc`;
    roundRect(ctx, bx, by, bw, bh, 6);
    ctx.fill();

    ctx.fillStyle = "#fff";
    ctx.fillText(label, bx + px, by + bh - 7);
  });
}

function drawCorner(ctx, x, y, dx, dy, color) {
  ctx.strokeStyle = color;
  ctx.beginPath();
  ctx.moveTo(x + dx, y);
  ctx.lineTo(x, y);
  ctx.lineTo(x, y + dy);
  ctx.stroke();
}

function roundRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.lineTo(x + w - r, y);
  ctx.quadraticCurveTo(x + w, y, x + w, y + r);
  ctx.lineTo(x + w, y + h - r);
  ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
  ctx.lineTo(x + r, y + h);
  ctx.quadraticCurveTo(x, y + h, x, y + h - r);
  ctx.lineTo(x, y + r);
  ctx.quadraticCurveTo(x, y, x + r, y);
  ctx.closePath();
}

// ── Update Dominant Emotion Card ──────────────────────────────────────────────
function updateDominant(face) {
  const meta = emotionMeta[face.emotion] || { emoji: "😐", color: "#6366f1" };
  dominantEmoji.textContent    = meta.emoji;
  dominantEmotion.textContent  = face.emotion;
  dominantConf.textContent     = `${face.confidence}% confidence`;
  dominantEmotion.style.color  = meta.color;
  dominantPulse.style.setProperty("--pulse-color", meta.color + "44");
  dominantPulse.classList.add("active");

  // Subtle card background tint
  document.querySelector(".dominant-card").style.background =
    `linear-gradient(135deg, ${meta.color}0a 0%, rgba(255,255,255,0.03) 100%)`;
}

function resetDominant() {
  dominantEmoji.textContent   = "🎭";
  dominantEmotion.textContent = "No Face";
  dominantConf.textContent    = "Point camera at your face";
  dominantEmotion.style.color = "var(--text)";
  dominantPulse.classList.remove("active");
  document.querySelector(".dominant-card").style.background = "";
}

// ── Update Emotion Bars ───────────────────────────────────────────────────────
function updateBars(probs) {
  emotions.forEach(em => {
    const pct  = probs[em] ?? 0;
    const fill = document.getElementById(`bar-fill-${em}`);
    const pctEl= document.getElementById(`bar-pct-${em}`);
    if (fill)  fill.style.width = `${pct}%`;
    if (pctEl) pctEl.textContent = `${pct.toFixed(1)}%`;
  });
}

// ── History Chips ─────────────────────────────────────────────────────────────
function addHistory(emotion) {
  if (history.length > 0 && history[history.length - 1] === emotion) return;
  history.push(emotion);
  if (history.length > HISTORY_MAX) history.shift();
  renderHistory();
}

function renderHistory() {
  historyChips.innerHTML = "";
  if (history.length === 0) {
    historyChips.innerHTML = `<span class="history-empty">History will appear here...</span>`;
    return;
  }
  history.slice().reverse().forEach(em => {
    const meta = emotionMeta[em] || { emoji: "😐", color: "#64748b" };
    const chip = document.createElement("span");
    chip.className = "chip";
    chip.textContent = `${meta.emoji} ${em}`;
    chip.style.color       = meta.color;
    chip.style.borderColor = meta.color + "55";
    chip.style.background  = meta.color + "11";
    historyChips.appendChild(chip);
  });
}

// ── Reset UI ──────────────────────────────────────────────────────────────────
function resetUI() {
  resetDominant();
  faceCountText.textContent = "No faces detected";
  smoothedProbs = null;
  emotions.forEach(em => {
    const f = document.getElementById(`bar-fill-${em}`);
    const p = document.getElementById(`bar-pct-${em}`);
    if (f) f.style.width = "0%";
    if (p) p.textContent = "0%";
  });
}

// ── Upload Image ──────────────────────────────────────────────────────────────
uploadBtn.addEventListener("click", () => uploadInput.click());

uploadInput.addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;

  const reader = new FileReader();
  reader.onload = (event) => {
    const img = new Image();
    img.onload = async () => {
      stopCamera();
      
      camPlaceholder.classList.add("hidden");
      video.style.display = "none";
      overlayCanvas.style.transform = "scaleX(1)"; // Un-mirror for static images
      
      overlayCanvas.width = img.width;
      overlayCanvas.height = img.height;
      currentUploadedImage = img;
      
      // Draw image immediately
      ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
      ctx.drawImage(img, 0, 0, img.width, img.height);
      
      // Analyze
      uploadBtn.disabled = true;
      uploadBtn.textContent = "⏳ Analyzing...";
      try {
        const res = await fetch(`${API}/api/detect`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image: event.target.result }),
        });
        if (res.ok) {
          const data = await res.json();
          renderResults(data);
        }
      } catch (err) {
        console.error("Upload detection failed:", err);
      } finally {
        uploadBtn.disabled = false;
        uploadBtn.textContent = "📁 Upload";
        uploadInput.value = ""; // Reset input
      }
    };
    img.src = event.target.result;
  };
  reader.readAsDataURL(file);
});

// Note: Snapshot modal logic was removed in favor of manual detect button

// ── Grayscale Toggle ─────────────────────────────────────────────────────────
grayToggle.addEventListener("change", () => {
  if (grayToggle.checked) {
    videoContainer.classList.add("grayscale-mode");
  } else {
    videoContainer.classList.remove("grayscale-mode");
  }
});

// ── Boot ──────────────────────────────────────────────────────────────────────
init();
