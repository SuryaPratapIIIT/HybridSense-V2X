"""
mec/mec_server.py — Asyncio WebSocket server + HTTP health endpoint.

Runs the full pipeline: YOLOv8 → DeepSORT → DataFusion → Kalman → Trajectory
Broadcasts VehicleState JSON every 100 ms to all connected WebSocket clients.
"""

from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import asyncio
import json
import time
import threading
from typing import Set, Any

from shared.config import MEC_HOST, MEC_WS_PORT, MEC_HEALTH_PORT, MEC_PUBLISH_INTERVAL_S
from shared.logger import get_logger
from shared.models import VehicleState

from roadside.camera_detection import detection_generator
from roadside.vehicle_tracker import VehicleTracker
from mec.data_fusion import DataFusion
from mec.noise_filter import NoiseFilter
from mec.trajectory import TrajectoryPredictor

log = get_logger("mec_server")

# ── Shared state (accessed from async loop + executor thread) ─────────────────
_clients: Set[Any] = set()
_clients_lock = asyncio.Lock()           # created inside event loop
_latest_states: list[VehicleState] = []

_frame_gen   = None
_tracker: VehicleTracker | None   = None
_fusion: DataFusion | None        = None
_kf: NoiseFilter | None           = None
_traj: TrajectoryPredictor | None = None


# ── Pipeline (synchronous — runs in thread pool) ──────────────────────────────
def _init_pipeline() -> None:
    global _frame_gen, _tracker, _fusion, _kf, _traj
    log.info("Initialising detection pipeline …")
    _frame_gen = detection_generator()
    _tracker   = VehicleTracker()
    _fusion    = DataFusion()
    _kf        = NoiseFilter()
    _traj      = TrajectoryPredictor()
    log.info("Pipeline ready")


def _process_one_frame() -> list[VehicleState]:
    """Synchronous pipeline tick — safe to call from executor thread."""
    try:
        frame, detections = next(_frame_gen)
    except StopIteration:
        return []
    except Exception as exc:
        log.error(f"Frame error: {exc}")
        return []

    if frame is None or frame.size == 0:
        return []

    h, w = frame.shape[0], frame.shape[1]
    tracks     = _tracker.update(frame, detections)
    raw_states = _fusion.fuse(tracks, frame_width=w, frame_height=h)

    smoothed: list[VehicleState] = []
    for s in raw_states:
        s2 = _kf.update(s)
        vx, vy = _kf.get_velocity(s2.vehicle_id)
        s3 = _traj.predict(s2, vx, vy)
        smoothed.append(s3)
    return smoothed


# ── WebSocket handler ─────────────────────────────────────────────────────────
async def _ws_handler(websocket: Any) -> None:
    """Handle one WebSocket client connection."""
    _clients.add(websocket)
    addr = getattr(websocket, "remote_address", "unknown")
    log.info(f"Dashboard connected: {addr}  (total clients: {len(_clients)})")
    try:
        if _latest_states:
            await websocket.send(json.dumps([s.to_dict() for s in _latest_states]))
        async for _ in websocket:
            pass
    except Exception:
        pass
    finally:
        _clients.discard(websocket)
        log.info(f"Dashboard disconnected: {addr}")


# ── Publish loop ──────────────────────────────────────────────────────────────
async def _publish_loop() -> None:
    global _latest_states
    loop = asyncio.get_running_loop()
    last_log  = time.time()
    frame_cnt = 0

    while True:
        t0 = time.time()

        states = await loop.run_in_executor(None, _process_one_frame)
        _latest_states = states

        if _clients:
            payload = json.dumps([s.to_dict() for s in states])
            dead: Set[Any] = set()
            for ws in list(_clients):
                try:
                    await ws.send(payload)
                except Exception:
                    dead.add(ws)
            _clients.difference_update(dead)

        frame_cnt += 1
        now = time.time()
        if now - last_log >= 2.0:
            log.info(f"▶ {len(states)} vehicles | {frame_cnt} frames/2s | {len(_clients)} client(s)")
            frame_cnt = 0
            last_log  = now

        elapsed = time.time() - t0
        await asyncio.sleep(max(0.0, MEC_PUBLISH_INTERVAL_S - elapsed))


# ── Health HTTP (pure stdlib — no aiohttp dependency issues) ──────────────────
def _run_health_server() -> None:
    """Minimal HTTP server for /health — runs in its own daemon thread."""
    from http.server import BaseHTTPRequestHandler, HTTPServer

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):   # silence access log
            pass

        def do_GET(self):
            if self.path == "/health":
                body = json.dumps({"status": "ok", "vehicles": len(_latest_states)}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", len(body))
                self.send_header("Access-Control-Allow-Origin", "*")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

    srv = HTTPServer((MEC_HOST, MEC_HEALTH_PORT), Handler)
    log.info(f"Health endpoint: http://{MEC_HOST}:{MEC_HEALTH_PORT}/health")
    srv.serve_forever()


# ── Entry point ───────────────────────────────────────────────────────────────
async def _main() -> None:
    # 1. Start pipeline (synchronous import + first-frame warmup)
    _init_pipeline()

    # 2. Health server in background thread
    t = threading.Thread(target=_run_health_server, daemon=True)
    t.start()

    # 3. WebSocket server — use low-level serve() compatible with websockets 10–16
    import websockets

    log.info(f"MEC WebSocket listening on ws://{MEC_HOST}:{MEC_WS_PORT}")

    # websockets >= 14 uses websockets.serve as an async context manager
    # This form works for v10, v11, v12, v13, v14, v15, v16
    stop = asyncio.get_running_loop().create_future()

    server = await websockets.serve(_ws_handler, MEC_HOST, MEC_WS_PORT)
    log.info(f"✅ WebSocket server ready — clients can now connect")

    # Run publish loop alongside the server
    await _publish_loop()

    server.close()
    await server.wait_closed()


if __name__ == "__main__":
    try:
        asyncio.run(_main())
    except KeyboardInterrupt:
        log.info("MEC server stopped")
