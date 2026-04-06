"""
vehicle/onboard_sensor.py — Simulates 2-4 nearby vehicles when MEC/RSU is down.

Updates every 200 ms; labels all readings as source="onboard".
"""

from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import math
import random
import threading
import time
from typing import List

from shared.models import VehicleState
from shared.logger import get_logger

log = get_logger("onboard_sensor")

NEARBY_RANGE_M: float = 50.0          # vehicles within this radius
SPEED_MIN_KMH: float = 20.0
SPEED_MAX_KMH: float = 80.0
UPDATE_INTERVAL_S: float = 0.2        # 200 ms


class _SimVehicle:
    """Internal state of one simulated nearby vehicle."""

    def __init__(self, vid: str) -> None:
        """Randomly initialise position and motion."""
        self.vid = vid
        self.x = random.uniform(-NEARBY_RANGE_M, NEARBY_RANGE_M)
        self.y = random.uniform(-NEARBY_RANGE_M, NEARBY_RANGE_M)
        self.speed_kmh = random.uniform(SPEED_MIN_KMH, SPEED_MAX_KMH)
        self.direction_deg = random.uniform(0, 360)

    def step(self, dt: float) -> None:
        """Advance position by one time step."""
        speed_ms = self.speed_kmh / 3.6
        angle_rad = math.radians(self.direction_deg)
        self.x += speed_ms * math.cos(angle_rad) * dt
        self.y += speed_ms * math.sin(angle_rad) * dt

        # Small random heading drift to look realistic
        self.direction_deg = (self.direction_deg + random.gauss(0, 2)) % 360

        # Wrap position if out of range (keep vehicles nearby)
        dist = math.hypot(self.x, self.y)
        if dist > NEARBY_RANGE_M:
            self.x = random.uniform(-NEARBY_RANGE_M * 0.8, NEARBY_RANGE_M * 0.8)
            self.y = random.uniform(-NEARBY_RANGE_M * 0.8, NEARBY_RANGE_M * 0.8)

    def to_state(self, now: float) -> VehicleState:
        """Convert to VehicleState."""
        dist = math.hypot(self.x, self.y)
        speed_ms = self.speed_kmh / 3.6
        angle_rad = math.radians(self.direction_deg)
        pred_x = self.x + speed_ms * math.cos(angle_rad) * 3.0
        pred_y = self.y + speed_ms * math.sin(angle_rad) * 3.0

        return VehicleState(
            vehicle_id=f"OB-{self.vid}",
            timestamp=now,
            position_x=round(self.x, 2),
            position_y=round(self.y, 2),
            speed_kmh=round(self.speed_kmh, 1),
            direction_deg=round(self.direction_deg, 1),
            distance_to_ego_m=round(dist, 2),
            predicted_x=round(pred_x, 2),
            predicted_y=round(pred_y, 2),
            confidence=0.6,
            source="onboard",
        )


class OnboardSensor:
    """Simulates a small fleet of nearby vehicles; updates in a background thread."""

    def __init__(self) -> None:
        """Initialise 2–4 simulated vehicles and start update loop."""
        count = random.randint(2, 4)
        self._vehicles = [_SimVehicle(str(i + 1)) for i in range(count)]
        self._states: List[VehicleState] = []
        self._lock = threading.Lock()
        self._running = True

        # Start background update thread
        t = threading.Thread(target=self._update_loop, daemon=True, name="onboard_sensor")
        t.start()
        log.info(f"Onboard sensor simulating {count} nearby vehicles")

    def _update_loop(self) -> None:
        """Advance all simulated vehicles every UPDATE_INTERVAL_S."""
        last = time.time()
        while self._running:
            now = time.time()
            dt = now - last
            last = now
            new_states: List[VehicleState] = []
            for v in self._vehicles:
                v.step(dt)
                new_states.append(v.to_state(now))
            with self._lock:
                self._states = new_states
            time.sleep(UPDATE_INTERVAL_S)

    def get_states(self) -> List[VehicleState]:
        """Return the latest simulated vehicle states (thread-safe)."""
        with self._lock:
            return list(self._states)

    def stop(self) -> None:
        """Stop the background update thread."""
        self._running = False
