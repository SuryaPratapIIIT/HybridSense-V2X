"""
rsu/health_monitor.py — Periodically pings MEC /health and updates MEC_STATUS.

Publishes status changes via a threading.Event (MEC_DOWN_EVENT).
"""

from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import threading
import time
from typing import Optional

import urllib.request
import urllib.error

from shared.config import MEC_HEALTH_URL, MEC_HEARTBEAT_TIMEOUT_MS
from shared.logger import get_logger

log = get_logger("health_monitor")

# Shared state — read by vehicle_client.py, dashboard, cloud uploader
MEC_STATUS: str = "UNKNOWN"          # "UP", "DOWN", "UNKNOWN"
MEC_DOWN_EVENT = threading.Event()   # set when MEC is DOWN, cleared when UP
_lock = threading.Lock()


def _ping_mec() -> bool:
    """Fire HTTP GET to MEC /health; return True if 200 OK within timeout."""
    timeout_s = MEC_HEARTBEAT_TIMEOUT_MS / 1000.0
    try:
        with urllib.request.urlopen(MEC_HEALTH_URL, timeout=timeout_s) as resp:
            return resp.status == 200
    except Exception:
        return False


def _monitor_loop(interval_s: float = 0.1) -> None:
    """Poll MEC /health every interval_s seconds and update MEC_STATUS."""
    global MEC_STATUS
    consecutive_failures = 0
    failure_threshold = max(1, int(MEC_HEARTBEAT_TIMEOUT_MS / (interval_s * 1000)))

    while True:
        ok = _ping_mec()
        with _lock:
            if ok:
                consecutive_failures = 0
                if MEC_STATUS != "UP":
                    log.info("MEC status → UP")
                    MEC_STATUS = "UP"
                    MEC_DOWN_EVENT.clear()
            else:
                consecutive_failures += 1
                if consecutive_failures >= failure_threshold and MEC_STATUS != "DOWN":
                    log.warning("MEC status → DOWN (heartbeat timeout)")
                    MEC_STATUS = "DOWN"
                    MEC_DOWN_EVENT.set()
        time.sleep(interval_s)


def start_monitoring() -> threading.Thread:
    """Start health monitor in a daemon thread and return it."""
    t = threading.Thread(target=_monitor_loop, daemon=True, name="health_monitor")
    t.start()
    log.info(f"Health monitor started (polling {MEC_HEALTH_URL} every 100 ms)")
    return t


if __name__ == "__main__":
    start_monitoring()
    while True:
        log.info(f"Current MEC_STATUS = {MEC_STATUS}")
        time.sleep(1)
