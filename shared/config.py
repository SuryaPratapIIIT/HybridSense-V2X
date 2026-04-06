"""
shared/config.py — Loads environment variables and exposes all system constants.
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Load .env file from project root (two levels up from shared/)
_root = Path(__file__).resolve().parent.parent
_env_path = _root / ".env"
if _env_path.exists():
    load_dotenv(_env_path)
else:
    # Fall back to .env.example so development works without copying
    load_dotenv(_root / ".env.example")


def _get(key: str, default: str) -> str:
    """Return environment variable or default value."""
    return os.environ.get(key, default)


# ── Video / Detection ─────────────────────────────────────────────────────────
VIDEO_PATH: str = _get("VIDEO_PATH", "assets/sample_traffic.mp4")
YOLO_MODEL: str = _get("YOLO_MODEL", "yolov8n.pt")
YOLO_CONFIDENCE: float = float(_get("YOLO_CONFIDENCE", "0.4"))

# YOLO class ids for vehicles
VEHICLE_CLASS_IDS: tuple = (2, 3, 5, 7)   # car, motorcycle, bus, truck

# ── Calibration ───────────────────────────────────────────────────────────────
PIXELS_PER_METER: float = float(_get("PIXELS_PER_METER", "8.0"))

# ── MEC Server ────────────────────────────────────────────────────────────────
MEC_HOST: str = _get("MEC_HOST", "127.0.0.1")
MEC_WS_PORT: int = int(_get("MEC_WS_PORT", "8765"))
MEC_HEALTH_PORT: int = int(_get("MEC_HEALTH_PORT", "8766"))
MEC_PUBLISH_INTERVAL_S: float = 0.1          # 100 ms

# ── RSU / V2X ─────────────────────────────────────────────────────────────────
RSU_MULTICAST_IP: str = _get("RSU_MULTICAST_IP", "239.0.0.1")
RSU_MULTICAST_PORT: int = int(_get("RSU_MULTICAST_PORT", "5005"))

# ── Heartbeat / Fallback ──────────────────────────────────────────────────────
MEC_HEARTBEAT_TIMEOUT_MS: int = int(_get("MEC_HEARTBEAT_TIMEOUT_MS", "500"))

# ── Cloud / SQLite ────────────────────────────────────────────────────────────
CLOUD_UPLOAD_INTERVAL_SEC: int = int(_get("CLOUD_UPLOAD_INTERVAL_SEC", "5"))
CLOUD_DB_PATH: str = str(_root / "cloud" / "traffic_data.db")

# ── Logging ───────────────────────────────────────────────────────────────────
LOG_LEVEL: str = _get("LOG_LEVEL", "INFO")

# ── Speed estimator ───────────────────────────────────────────────────────────
SPEED_SMOOTH_WINDOW: int = 5    # rolling average over N frames

# ── Trajectory prediction ─────────────────────────────────────────────────────
PREDICTION_HORIZON_S: float = 3.0  # seconds ahead to predict

# ── MEC WebSocket URL (convenience) ──────────────────────────────────────────
MEC_WS_URL: str = f"ws://{MEC_HOST}:{MEC_WS_PORT}"
MEC_HEALTH_URL: str = f"http://{MEC_HOST}:{MEC_HEALTH_PORT}/health"
