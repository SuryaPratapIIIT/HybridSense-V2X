"""
cloud/uploader.py — Periodically saves VehicleState list to SQLite when MEC is UP.

Simulates cloud storage; table: vehicle_states with full VehicleState fields.
"""

from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import socket
import struct
import sqlite3
import threading
import time
from datetime import datetime
from typing import List

from shared.config import (
    RSU_MULTICAST_IP,
    RSU_MULTICAST_PORT,
    CLOUD_UPLOAD_INTERVAL_SEC,
    CLOUD_DB_PATH,
)
from shared.models import VehicleState
from shared.logger import get_logger
from rsu.health_monitor import MEC_STATUS, start_monitoring

log = get_logger("cloud_uploader")

_CREATE_TABLE_SQL = """
CREATE TABLE IF NOT EXISTS vehicle_states (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    vehicle_id      TEXT    NOT NULL,
    timestamp       REAL    NOT NULL,
    position_x      REAL    NOT NULL,
    position_y      REAL    NOT NULL,
    speed_kmh       REAL    NOT NULL,
    direction_deg   REAL    NOT NULL,
    distance_to_ego_m REAL  NOT NULL,
    predicted_x     REAL    NOT NULL,
    predicted_y     REAL    NOT NULL,
    confidence      REAL    NOT NULL,
    source          TEXT    NOT NULL,
    inserted_at     TEXT    NOT NULL
);
"""

_INSERT_SQL = """
INSERT INTO vehicle_states (
    vehicle_id, timestamp, position_x, position_y, speed_kmh,
    direction_deg, distance_to_ego_m, predicted_x, predicted_y,
    confidence, source, inserted_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
"""


def _init_db(path: str) -> sqlite3.Connection:
    """Open (or create) the SQLite database and ensure schema exists."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.execute(_CREATE_TABLE_SQL)
    conn.commit()
    log.info(f"Cloud DB initialised: {path}")
    return conn


def _make_multicast_socket() -> socket.socket:
    """Join the RSU multicast group to receive VehicleState payloads."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("", RSU_MULTICAST_PORT))
    mreq = struct.pack("4sL", socket.inet_aton(RSU_MULTICAST_IP), socket.INADDR_ANY)
    sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
    sock.settimeout(1.0)
    return sock


class CloudUploader:
    """Listens to RSU multicast and batches VehicleState rows to SQLite."""

    def __init__(self) -> None:
        """Initialise DB connection and multicast socket."""
        self._conn = _init_db(CLOUD_DB_PATH)
        self._sock = _make_multicast_socket()
        self._buffer: List[VehicleState] = []
        self._buffer_lock = threading.Lock()
        self._last_upload = time.time()

    def _receive_loop(self) -> None:
        """Receive RSU packets and buffer VehicleState objects."""
        while True:
            try:
                raw, _ = self._sock.recvfrom(65536)
                data = json.loads(raw.decode("utf-8"))
                states = [VehicleState.from_dict(d) for d in data
                          if d.get("source") != "onboard"]   # skip onboard data
                with self._buffer_lock:
                    self._buffer = states   # keep latest snapshot
            except socket.timeout:
                pass
            except json.JSONDecodeError:
                pass
            except Exception as exc:
                log.error(f"Receive error: {exc}")

    def _upload_loop(self) -> None:
        """Every CLOUD_UPLOAD_INTERVAL_SEC seconds, flush buffer to SQLite."""
        while True:
            time.sleep(CLOUD_UPLOAD_INTERVAL_SEC)
            if MEC_STATUS != "UP":
                log.debug("MEC not UP — skipping cloud upload")
                continue
            with self._buffer_lock:
                batch = list(self._buffer)
            if not batch:
                continue
            now_str = datetime.utcnow().isoformat()
            rows = [
                (
                    s.vehicle_id, s.timestamp, s.position_x, s.position_y,
                    s.speed_kmh, s.direction_deg, s.distance_to_ego_m,
                    s.predicted_x, s.predicted_y, s.confidence, s.source, now_str,
                )
                for s in batch
            ]
            try:
                self._conn.executemany(_INSERT_SQL, rows)
                self._conn.commit()
                log.info(f"☁  Uploaded {len(rows)} rows to cloud DB")
            except sqlite3.Error as exc:
                log.error(f"SQLite upload error: {exc}")

    def run(self) -> None:
        """Start receive + upload threads."""
        start_monitoring()
        t_recv = threading.Thread(target=self._receive_loop, daemon=True, name="cloud_recv")
        t_recv.start()
        log.info(
            f"Cloud uploader running — upload every {CLOUD_UPLOAD_INTERVAL_SEC}s, "
            f"DB: {CLOUD_DB_PATH}"
        )
        self._upload_loop()   # blocks main thread


def run() -> None:
    """Entry point."""
    try:
        CloudUploader().run()
    except KeyboardInterrupt:
        log.info("Cloud uploader stopped")


if __name__ == "__main__":
    run()
