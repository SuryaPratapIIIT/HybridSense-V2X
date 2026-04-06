"""
vehicle/vehicle_client.py — Receives RSU UDP multicast, displays nearby vehicles.

Falls back to onboard_sensor.py when RSU/MEC heartbeat times out (>500 ms).
"""

from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import json
import socket
import struct
import threading
import time
from typing import List

from shared.config import (
    RSU_MULTICAST_IP,
    RSU_MULTICAST_PORT,
    MEC_HEARTBEAT_TIMEOUT_MS,
)
from shared.models import VehicleState
from shared.logger import get_logger
from rsu.health_monitor import MEC_STATUS, MEC_DOWN_EVENT, start_monitoring
from vehicle.onboard_sensor import OnboardSensor

log = get_logger("vehicle_client")

# Maximum distance for "nearby" vehicles
NEARBY_THRESHOLD_M: float = 50.0


def _make_multicast_socket() -> socket.socket:
    """Create a UDP socket joined to the RSU multicast group."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM, socket.IPPROTO_UDP)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind(("", RSU_MULTICAST_PORT))
    mreq = struct.pack("4sL", socket.inet_aton(RSU_MULTICAST_IP), socket.INADDR_ANY)
    sock.setsockopt(socket.IPPROTO_IP, socket.IP_ADD_MEMBERSHIP, mreq)
    sock.settimeout(0.6)   # 600 ms — slightly above the 500 ms fallback threshold
    return sock


class VehicleClient:
    """Manages V2X reception and automatic fallback to onboard sensors."""

    def __init__(self) -> None:
        """Initialise client and onboard sensor."""
        self._onboard = OnboardSensor()
        self._using_fallback = False
        self._last_rsu_time: float = 0.0

    def _switch_to_fallback(self) -> None:
        """Log and set fallback flag."""
        if not self._using_fallback:
            log.warning("⚠  RSU/MEC timeout — switching to ONBOARD FALLBACK")
            self._using_fallback = True

    def _switch_to_roadside(self) -> None:
        """Log and clear fallback flag."""
        if self._using_fallback:
            log.info("✓  RSU restored — switching back to ROADSIDE mode")
            self._using_fallback = False

    def _display(self, states: List[VehicleState], mode: str) -> None:
        """Print nearby vehicles to console."""
        nearby = [s for s in states if s.distance_to_ego_m < NEARBY_THRESHOLD_M]
        log.info(
            f"[{mode}] {len(nearby)} nearby / {len(states)} total | "
            + " | ".join(
                f"V#{s.vehicle_id} {s.speed_kmh:.1f}km/h @{s.distance_to_ego_m:.1f}m"
                for s in nearby[:5]
            )
        )

    def run(self) -> None:
        """Main loop: receive RSU multicast or use onboard fallback."""
        start_monitoring()
        sock = _make_multicast_socket()
        log.info(f"Listening on UDP multicast {RSU_MULTICAST_IP}:{RSU_MULTICAST_PORT}")
        timeout_s = MEC_HEARTBEAT_TIMEOUT_MS / 1000.0

        while True:
            try:
                raw, _ = sock.recvfrom(65536)
                self._last_rsu_time = time.time()
                self._switch_to_roadside()

                data = json.loads(raw.decode("utf-8"))
                states = [VehicleState.from_dict(d) for d in data]
                self._display(states, "ROADSIDE")

            except socket.timeout:
                elapsed = time.time() - self._last_rsu_time
                if elapsed > timeout_s or self._last_rsu_time == 0.0:
                    self._switch_to_fallback()
                    states = self._onboard.get_states()
                    self._display(states, "ONBOARD  ")

            except json.JSONDecodeError as exc:
                log.warning(f"JSON decode error: {exc}")

            except KeyboardInterrupt:
                log.info("Vehicle client stopped")
                break

            except Exception as exc:
                log.error(f"Unexpected error: {exc}")
                time.sleep(0.5)


def run() -> None:
    """Entry point."""
    client = VehicleClient()
    client.run()


if __name__ == "__main__":
    run()
