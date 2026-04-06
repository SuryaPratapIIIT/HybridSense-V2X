"""
mec/trajectory.py — Linear trajectory prediction (position 3 seconds ahead).

Uses Kalman-filtered velocity to extrapolate future position.
"""

from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import math
from typing import Tuple

from shared.models import VehicleState
from shared.config import PREDICTION_HORIZON_S
from shared.logger import get_logger

log = get_logger("trajectory")


class TrajectoryPredictor:
    """Updates VehicleState with linear trajectory prediction."""

    def __init__(self, horizon_s: float = PREDICTION_HORIZON_S) -> None:
        """Initialise prediction horizon (default 3 seconds)."""
        self._horizon = horizon_s

    def predict(
        self,
        state: VehicleState,
        vx: float,
        vy: float,
    ) -> VehicleState:
        """Return a new VehicleState with predicted_x/y filled in.

        Args:
            state: Smoothed VehicleState from NoiseFilter.
            vx: Filtered velocity x-component (m/s).
            vy: Filtered velocity y-component (m/s).

        Returns:
            Updated VehicleState with predicted future coordinates.
        """
        pred_x = state.position_x + vx * self._horizon
        pred_y = state.position_y + vy * self._horizon

        return VehicleState(
            vehicle_id=state.vehicle_id,
            timestamp=state.timestamp,
            position_x=state.position_x,
            position_y=state.position_y,
            speed_kmh=state.speed_kmh,
            direction_deg=state.direction_deg,
            distance_to_ego_m=state.distance_to_ego_m,
            predicted_x=float(pred_x),
            predicted_y=float(pred_y),
            confidence=state.confidence,
            source=state.source,
        )


def predict_from_speed(
    state: VehicleState,
    horizon_s: float = PREDICTION_HORIZON_S,
) -> Tuple[float, float]:
    """Predict future position using speed + heading (fallback when no KF velocity).

    Returns:
        (predicted_x, predicted_y) in metres.
    """
    speed_ms = state.speed_kmh / 3.6
    angle_rad = math.radians(state.direction_deg)
    vx = speed_ms * math.cos(angle_rad)
    vy = speed_ms * math.sin(angle_rad)
    return (
        state.position_x + vx * horizon_s,
        state.position_y + vy * horizon_s,
    )
