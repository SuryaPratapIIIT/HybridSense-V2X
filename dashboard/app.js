/**
 * app.js — HybridSense-V2X Real-Time Dashboard
 *
 * Connects to MEC WebSocket (ws://localhost:8765), renders live vehicle
 * positions on an HTML5 Canvas, animates between updates, and keeps the
 * side-panel in sync.
 */

"use strict";

// ── Constants ────────────────────────────────────────────────────────────────
const WS_URL          = "ws://127.0.0.1:8765";
const NEARBY_THRESHOLD = 50;        // metres
const CANVAS_W        = 800;
const CANVAS_H        = 560;
const SCALE           = 4.5;        // metres → pixels on canvas
const ORIGIN_X        = CANVAS_W / 2;
const ORIGIN_Y        = CANVAS_H / 2;
const INTERP_SPEED    = 0.18;      // lerp factor per animation frame
const HISTORY_LEN     = 60;        // chart history points

// Vehicle colours by source
const COLORS = {
  fused:    "#60a5fa",
  roadside: "#60a5fa",
  onboard:  "#22c55e",
};

// ── State ────────────────────────────────────────────────────────────────────
let ws             = null;
let wsConnected    = false;
let vehicles       = {};      // vehicle_id → target VehicleState
let displayed      = {};      // vehicle_id → interpolated position {x,y}
let packetCount    = 0;
let updateCount    = 0;
let lastRateTime   = performance.now();
let mecStatus      = "UNKNOWN";
let countHistory   = new Array(HISTORY_LEN).fill(0);

// ── DOM refs ─────────────────────────────────────────────────────────────────
const canvas        = document.getElementById("traffic-canvas");
const ctx           = canvas.getContext("2d");
const histCtx       = document.getElementById("history-chart").getContext("2d");
const overlay       = document.getElementById("no-data-msg");
const wsDot         = document.getElementById("ws-dot");
const wsLabel       = document.getElementById("ws-label");
const mecPill       = document.getElementById("mec-pill");
const modeBadge     = document.getElementById("mode-badge");
const totalVeh      = document.getElementById("total-vehicles");
const nearbyVeh     = document.getElementById("nearby-vehicles");
const avgSpeed      = document.getElementById("avg-speed");
const updateRate    = document.getElementById("update-rate");
const vehicleList   = document.getElementById("vehicle-list");
const vehCountBadge = document.getElementById("veh-count-badge");
const emptyMsg      = document.getElementById("empty-list-msg");
const banner        = document.getElementById("mec-warning-banner");
const packetEl      = document.getElementById("packet-count");
const clockEl       = document.getElementById("clock");
const btnReset      = document.getElementById("btn-reset-view");
const zoomInd       = document.getElementById("zoom-indicator");

// ── Clock ────────────────────────────────────────────────────────────────────
function updateClock() {
  const now = new Date();
  clockEl.textContent = now.toLocaleTimeString("en-US", { hour12: false });
}
setInterval(updateClock, 1000);
updateClock();

// ── WebSocket ────────────────────────────────────────────────────────────────
function setWsStatus(state) {
  wsDot.className = "status-dot " + state;
  if (state === "up")          wsLabel.textContent = "MEC Connected";
  else if (state === "down")   wsLabel.textContent = "Disconnected";
  else                         wsLabel.textContent = "Connecting…";
}

function connect() {
  setWsStatus("connecting");
  ws = new WebSocket(WS_URL);

  ws.onopen = () => {
    wsConnected = true;
    setWsStatus("up");
    // MEC is up — hide loading overlay, show YOLO warmup notice
    overlay.classList.add("hidden");
    mecPill.textContent  = "● UP";
    mecPill.className    = "mec-pill up";
    mecStatus            = "UP";
    modeBadge.textContent = "YOLO Warming Up…";
    modeBadge.className  = "mode-badge";
    banner.classList.add("hidden");
    // Update the overlay text for any brief re-show
    const omsg = document.getElementById("overlay-msg");
    const osub = document.getElementById("overlay-sub");
    if (omsg) omsg.textContent = "MEC Connected — YOLO Loading…";
    if (osub) osub.textContent = "First detections appear in ~30 seconds";
    console.info("[WS] Connected to MEC server");
  };

  ws.onmessage = (evt) => {
    try {
      const data = JSON.parse(evt.data);
      handleVehicleData(data);
      packetCount++;
      packetEl.textContent = `Packets received: ${packetCount}`;
    } catch (e) {
      console.warn("[WS] JSON parse error:", e);
    }
  };

  ws.onerror = (e) => {
    console.warn("[WS] Error:", e);
  };

  ws.onclose = () => {
    wsConnected = false;
    setWsStatus("down");
    console.info("[WS] Closed — reconnecting in 2 s");
    setTimeout(connect, 2000);
  };
}

// ── Data handler ─────────────────────────────────────────────────────────────
function handleVehicleData(states) {
  if (!Array.isArray(states)) return;

  // Hide loading overlay once we have data
  // Overlay already hidden on connect; ensure it stays hidden
  overlay.classList.add("hidden");

  // Update mode badge once real data flows
  if (states.length > 0) {
    modeBadge.textContent = states.some(s => s.source === 'onboard') ? "Onboard Fallback" : "Roadside Sensors";
  } else if (wsConnected && packetCount > 5) {
    modeBadge.textContent = "Roadside Sensors (loading…)";
  }

  // Detect MEC / fallback mode
  const hasOnboard  = states.some(s => s.source === "onboard");
  const hasRoadside = states.some(s => s.source !== "onboard");
  mecStatus = (wsConnected && !hasOnboard) ? "UP" : (hasOnboard ? "DOWN" : "UP");

  // Update banner & pill
  if (mecStatus === "DOWN" || (hasOnboard && !hasRoadside)) {
    banner.classList.remove("hidden");
    mecPill.textContent  = "● DOWN";
    mecPill.className    = "mec-pill down";
    modeBadge.textContent = "Onboard Fallback";
    modeBadge.className  = "mode-badge fallback";
  } else {
    banner.classList.add("hidden");
    mecPill.textContent  = "● UP";
    mecPill.className    = "mec-pill up";
    modeBadge.textContent = "Roadside Sensors";
    modeBadge.className  = "mode-badge";
  }

  // Update vehicle targets
  const seen = new Set();
  states.forEach(s => {
    const id = s.vehicle_id;
    seen.add(id);
    vehicles[id] = s;
    // Initialise display position if new
    if (!displayed[id]) {
      displayed[id] = { x: s.position_x, y: s.position_y };
    }
  });

  // Remove stale vehicles
  Object.keys(vehicles).forEach(id => {
    if (!seen.has(id)) {
      delete vehicles[id];
      delete displayed[id];
    }
  });

  // Update rate tracker
  updateCount++;
  const now = performance.now();
  if (now - lastRateTime >= 1000) {
    updateRate.textContent = updateCount.toFixed(0) + " /s";
    updateCount = 0;
    lastRateTime = now;
  }

  // Chart history
  countHistory.push(states.length);
  if (countHistory.length > HISTORY_LEN) countHistory.shift();

  // Side panel stats
  const nearby  = states.filter(s => s.distance_to_ego_m < NEARBY_THRESHOLD);
  const speeds  = states.map(s => s.speed_kmh).filter(v => v > 0);
  const avgSpd  = speeds.length ? (speeds.reduce((a,b)=>a+b,0)/speeds.length) : 0;

  totalVeh.textContent    = states.length;
  nearbyVeh.textContent   = nearby.length;
  avgSpeed.textContent    = avgSpd.toFixed(1) + " km/h";
  vehCountBadge.textContent = states.length;

  // Vehicle list
  updateVehicleList(states);
}

// ── Vehicle List panel ───────────────────────────────────────────────────────
function updateVehicleList(states) {
  if (states.length === 0) {
    emptyMsg.style.display = "block";
    // Remove rows but keep empty msg
    Array.from(vehicleList.querySelectorAll(".vehicle-row")).forEach(el => el.remove());
    return;
  }
  emptyMsg.style.display = "none";

  const sorted = [...states].sort((a,b) => a.distance_to_ego_m - b.distance_to_ego_m);

  // Reuse existing rows where possible
  const existingRows = {};
  vehicleList.querySelectorAll(".vehicle-row").forEach(el => {
    existingRows[el.dataset.id] = el;
  });

  sorted.forEach(s => {
    const id    = s.vehicle_id;
    const color = COLORS[s.source] || COLORS.fused;
    const speedPct = Math.min(s.speed_kmh / 120 * 100, 100);

    let row = existingRows[id];
    if (!row) {
      row = document.createElement("div");
      row.className    = "vehicle-row";
      row.dataset.id   = id;
      row.setAttribute("role", "listitem");
      row.innerHTML = `
        <span class="veh-id ${s.source === 'onboard' ? 'onboard' : ''}">V#${id}</span>
        <div class="veh-bar-wrap"><div class="veh-bar" style="width:${speedPct}%;background:${color}"></div></div>
        <span class="veh-speed">${s.speed_kmh.toFixed(1)} km/h</span>
        <span class="veh-dist">${s.distance_to_ego_m.toFixed(0)} m</span>
      `;
      vehicleList.appendChild(row);
      delete existingRows[id];
    } else {
      row.querySelector(".veh-bar").style.width      = speedPct + "%";
      row.querySelector(".veh-bar").style.background = color;
      row.querySelector(".veh-speed").textContent    = s.speed_kmh.toFixed(1) + " km/h";
      row.querySelector(".veh-dist").textContent     = s.distance_to_ego_m.toFixed(0) + " m";
      delete existingRows[id];
    }
  });

  // Remove stale rows
  Object.values(existingRows).forEach(el => el.remove());
}

// ── Canvas helpers ────────────────────────────────────────────────────────────
/** Convert metric world coords to canvas pixel coords */
function worldToCanvas(x, y) {
  return {
    px: ORIGIN_X + x * SCALE,
    py: ORIGIN_Y - y * SCALE,   // Y-axis flipped (canvas Y increases down)
  };
}

function lerp(a, b, t) { return a + (b - a) * t; }

// ── Road drawing ─────────────────────────────────────────────────────────────
function drawRoad() {
  const W = CANVAS_W, H = CANVAS_H;

  // Base road background
  ctx.fillStyle = "#0d1117";
  ctx.fillRect(0, 0, W, H);

  // Grid — faint metric grid
  ctx.strokeStyle = "rgba(255,255,255,0.03)";
  ctx.lineWidth   = 1;
  const gridSpacing = 10 * SCALE;  // 10 m grid
  for (let x = ORIGIN_X % gridSpacing; x < W; x += gridSpacing) {
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, H); ctx.stroke();
  }
  for (let y = ORIGIN_Y % gridSpacing; y < H; y += gridSpacing) {
    ctx.beginPath(); ctx.moveTo(0, y); ctx.lineTo(W, y); ctx.stroke();
  }

  // Main horizontal road (ego road)
  const roadY = ORIGIN_Y;
  const laneW = 4 * SCALE;    // 4 m lane
  const roadH = laneW * 3;    // 3 lanes

  ctx.fillStyle = "#1a1e2e";
  ctx.fillRect(0, roadY - roadH / 2, W, roadH);

  // Road border lines
  ctx.strokeStyle = "#f59e0b";
  ctx.lineWidth = 2;
  ctx.beginPath();
  ctx.moveTo(0, roadY - roadH / 2);
  ctx.lineTo(W, roadY - roadH / 2);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(0, roadY + roadH / 2);
  ctx.lineTo(W, roadY + roadH / 2);
  ctx.stroke();

  // Dashed lane dividers
  ctx.strokeStyle = "rgba(255,255,255,0.15)";
  ctx.lineWidth   = 1.5;
  ctx.setLineDash([20, 18]);
  for (let lane = 1; lane <= 2; lane++) {
    const ly = roadY - roadH / 2 + laneW * lane;
    ctx.beginPath();
    ctx.moveTo(0, ly);
    ctx.lineTo(W, ly);
    ctx.stroke();
  }
  ctx.setLineDash([]);

  // Cross-road (vertical)
  const roadX = ORIGIN_X;
  ctx.fillStyle = "#1a1e2e";
  ctx.fillRect(roadX - roadH / 2, 0, roadH, H);

  // Cross-road border
  ctx.strokeStyle = "#f59e0b";
  ctx.lineWidth = 2;
  ctx.beginPath(); ctx.moveTo(roadX - roadH / 2, 0); ctx.lineTo(roadX - roadH / 2, H); ctx.stroke();
  ctx.beginPath(); ctx.moveTo(roadX + roadH / 2, 0); ctx.lineTo(roadX + roadH / 2, H); ctx.stroke();

  // Intersection box (no lane markings)
  ctx.fillStyle = "#222840";
  ctx.fillRect(roadX - roadH / 2, roadY - roadH / 2, roadH, roadH);

  // Origin dot (ego vehicle reference)
  ctx.save();
  ctx.beginPath();
  ctx.arc(ORIGIN_X, ORIGIN_Y, 6, 0, Math.PI * 2);
  ctx.fillStyle   = "#7c3aed";
  ctx.fill();
  ctx.strokeStyle = "#a78bfa";
  ctx.lineWidth   = 2;
  ctx.stroke();
  ctx.restore();

  // Origin label
  ctx.fillStyle   = "rgba(167,139,250,0.8)";
  ctx.font        = "10px 'JetBrains Mono', monospace";
  ctx.textAlign   = "center";
  ctx.fillText("EGO", ORIGIN_X, ORIGIN_Y - 12);
}

// ── Vehicle drawing ───────────────────────────────────────────────────────────
function drawVehicle(s, dispX, dispY) {
  const { px, py } = worldToCanvas(dispX, dispY);
  const color       = COLORS[s.source] || COLORS.fused;
  const angleRad    = (s.direction_deg * Math.PI) / 180;
  const vw = 14, vh = 22;   // vehicle rect half-dims in pixels

  ctx.save();
  ctx.translate(px, py);
  ctx.rotate(angleRad);

  // Glow
  ctx.shadowColor   = color;
  ctx.shadowBlur    = 12;

  // Body
  ctx.beginPath();
  ctx.roundRect(-vw / 2, -vh / 2, vw, vh, 3);
  ctx.fillStyle = color + "cc";
  ctx.fill();
  ctx.strokeStyle = color;
  ctx.lineWidth   = 1.5;
  ctx.stroke();
  ctx.shadowBlur = 0;

  // Windshield stripe
  ctx.fillStyle = "rgba(255,255,255,0.25)";
  ctx.fillRect(-vw / 2 + 2, -vh / 2 + 3, vw - 4, 5);

  // Direction arrow
  ctx.strokeStyle = "rgba(255,255,255,0.7)";
  ctx.lineWidth   = 2;
  ctx.beginPath();
  ctx.moveTo(0, -vh / 2 - 2);
  ctx.lineTo(0, -vh / 2 - 10);
  ctx.stroke();
  ctx.beginPath();
  ctx.moveTo(-4, -vh / 2 - 6);
  ctx.lineTo(0, -vh / 2 - 10);
  ctx.lineTo(4, -vh / 2 - 6);
  ctx.stroke();

  ctx.restore();

  // ── Labels (not rotated) ─────────────────────────────────────────────────
  ctx.textAlign = "center";
  ctx.font      = "bold 9px 'JetBrains Mono', monospace";
  ctx.fillStyle = color;
  ctx.fillText(`V#${s.vehicle_id}`, px, py - 18);

  ctx.font      = "8px 'Inter', sans-serif";
  ctx.fillStyle = "rgba(255,255,255,0.75)";
  ctx.fillText(`${s.speed_kmh.toFixed(0)} km/h`, px, py + 20);
}

function drawPredicted(s) {
  const { px: sx, py: sy } = worldToCanvas(s.position_x, s.position_y);
  const { px: ex, py: ey } = worldToCanvas(s.predicted_x, s.predicted_y);

  // Dotted line to predicted position
  ctx.save();
  ctx.setLineDash([4, 4]);
  ctx.strokeStyle = "rgba(167,139,250,0.5)";
  ctx.lineWidth   = 1;
  ctx.beginPath();
  ctx.moveTo(sx, sy);
  ctx.lineTo(ex, ey);
  ctx.stroke();
  ctx.setLineDash([]);

  // Predicted outline box
  const vw = 14, vh = 22;
  const angleRad = (s.direction_deg * Math.PI) / 180;
  ctx.translate(ex, ey);
  ctx.rotate(angleRad);
  ctx.strokeStyle = "rgba(167,139,250,0.55)";
  ctx.lineWidth   = 1;
  ctx.setLineDash([3, 3]);
  ctx.beginPath();
  ctx.roundRect(-vw / 2, -vh / 2, vw, vh, 3);
  ctx.stroke();
  ctx.setLineDash([]);
  ctx.restore();
}

// ── Mini history chart ─────────────────────────────────────────────────────
function drawHistoryChart() {
  const W = 280, H = 80;
  histCtx.clearRect(0, 0, W, H);

  const max = Math.max(...countHistory, 1);
  const pts = countHistory.map((v, i) => ({
    x: (i / (HISTORY_LEN - 1)) * (W - 4) + 2,
    y: H - 4 - ((v / max) * (H - 12)),
  }));

  // Fill
  const grad = histCtx.createLinearGradient(0, 0, 0, H);
  grad.addColorStop(0,   "rgba(124,58,237,0.5)");
  grad.addColorStop(1,   "rgba(0,245,212,0.05)");

  histCtx.beginPath();
  histCtx.moveTo(pts[0].x, H);
  pts.forEach(p => histCtx.lineTo(p.x, p.y));
  histCtx.lineTo(pts[pts.length - 1].x, H);
  histCtx.closePath();
  histCtx.fillStyle = grad;
  histCtx.fill();

  // Line
  histCtx.beginPath();
  pts.forEach((p, i) => i === 0 ? histCtx.moveTo(p.x, p.y) : histCtx.lineTo(p.x, p.y));
  histCtx.strokeStyle = "#7c3aed";
  histCtx.lineWidth   = 2;
  histCtx.stroke();

  // Current value label
  const last = countHistory[countHistory.length - 1];
  histCtx.fillStyle = "#a78bfa";
  histCtx.font      = "10px 'JetBrains Mono', monospace";
  histCtx.textAlign = "right";
  histCtx.fillText(`${last} veh`, W - 4, 12);

  // Y-axis max
  histCtx.fillStyle = "rgba(255,255,255,0.3)";
  histCtx.textAlign = "left";
  histCtx.fillText(`max ${max}`, 4, 12);
}

// ── Main animation loop ───────────────────────────────────────────────────────
function animationLoop() {
  // Interpolate displayed positions toward targets
  Object.keys(vehicles).forEach(id => {
    const target = vehicles[id];
    const disp   = displayed[id] || { x: target.position_x, y: target.position_y };
    disp.x = lerp(disp.x, target.position_x, INTERP_SPEED);
    disp.y = lerp(disp.y, target.position_y, INTERP_SPEED);
    displayed[id] = disp;
  });

  // Draw road
  ctx.clearRect(0, 0, CANVAS_W, CANVAS_H);
  drawRoad();

  // Draw predicted outlines first (under vehicles)
  Object.values(vehicles).forEach(s => {
    if (Math.abs(s.predicted_x - s.position_x) > 0.01 ||
        Math.abs(s.predicted_y - s.position_y) > 0.01) {
      drawPredicted(s);
    }
  });

  // Draw vehicles
  Object.entries(vehicles).forEach(([id, s]) => {
    const disp = displayed[id];
    if (disp) drawVehicle(s, disp.x, disp.y);
  });

  // Update chart
  drawHistoryChart();

  requestAnimationFrame(animationLoop);
}

// ── Reset view ───────────────────────────────────────────────────────────────
btnReset.addEventListener("click", () => {
  // Clear interpolated positions so vehicles snap to latest target
  Object.keys(displayed).forEach(id => {
    if (vehicles[id]) {
      displayed[id] = { x: vehicles[id].position_x, y: vehicles[id].position_y };
    }
  });
});

// ── Init ──────────────────────────────────────────────────────────────────────
// Show overlay until WS connects
overlay.classList.remove("hidden");
connect();
animationLoop();
