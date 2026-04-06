"""
mec/noise_filter.py — Per-vehicle Kalman filter for position/velocity smoothing.

State vector: [x, y, vx, vy]
Implemented with pure NumPy — no filterpy/scipy dependency (both hang on Python 3.13).
"""

from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from typing import Dict, Tuple

import numpy as np

from shared.models import VehicleState
from shared.logger import get_logger

log = get_logger("noise_filter")

DT = 0.1   # assumed time step (100 ms publish interval)


class _KF:
    """
    4-state constant-velocity Kalman filter using pure NumPy.

    State:  x = [px, py, vx, vy]^T
    Measurement: z = [px, py]^T
    """

    def __init__(self, px: float, py: float) -> None:
        # State transition (constant-velocity)
        self.F = np.array([
            [1, 0, DT, 0 ],
            [0, 1, 0,  DT],
            [0, 0, 1,  0 ],
            [0, 0, 0,  1 ],
        ], dtype=float)

        # Measurement matrix
        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=float)

        self.R = np.eye(2) * 0.5          # measurement noise
        self.Q = np.eye(4) * 0.01         # process noise
        self.P = np.eye(4) * 10.0         # initial uncertainty
        self.x = np.array([[px], [py], [0.0], [0.0]])   # initial state

    def predict(self) -> None:
        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q

    def update(self, z: np.ndarray) -> None:
        """z is a 2×1 column vector [px, py]."""
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)        # Kalman gain
        self.x = self.x + K @ (z - self.H @ self.x)
        self.P = (np.eye(4) - K @ self.H) @ self.P


class NoiseFilter:
    """Maintains one Kalman filter per vehicle; smooths position and velocity."""

    def __init__(self) -> None:
        self._filters: Dict[str, _KF] = {}

    def update(self, state: VehicleState) -> VehicleState:
        """Run one predict-update cycle; return position/velocity-smoothed state."""
        vid = state.vehicle_id

        if vid not in self._filters:
            self._filters[vid] = _KF(state.position_x, state.position_y)

        kf = self._filters[vid]
        kf.predict()
        kf.update(np.array([[state.position_x], [state.position_y]]))

        px, py, vx, vy = float(kf.x[0]), float(kf.x[1]), float(kf.x[2]), float(kf.x[3])

        # m/s → km/h
        speed_kmh = float(np.hypot(vx, vy) * 3.6)

        return VehicleState(
            vehicle_id=state.vehicle_id,
            timestamp=state.timestamp,
            position_x=px,
            position_y=py,
            speed_kmh=speed_kmh if speed_kmh > 0.5 else state.speed_kmh,
            direction_deg=state.direction_deg,
            distance_to_ego_m=state.distance_to_ego_m,
            predicted_x=state.predicted_x,
            predicted_y=state.predicted_y,
            confidence=state.confidence,
            source=state.source,
        )

    def get_velocity(self, vehicle_id: str) -> Tuple[float, float]:
        """Return filtered (vx, vy) in m/s, or (0, 0) if no filter yet."""
        kf = self._filters.get(vehicle_id)
        if kf is None:
            return 0.0, 0.0
        return float(kf.x[2]), float(kf.x[3])
