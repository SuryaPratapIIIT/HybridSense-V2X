"""
roadside/speed_estimator.py — Estimates vehicle speed from pixel displacement.

Applies rolling-average smoothing over the last N frames.
"""

from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import math
from collections import defaultdict, deque
from typing import Dict, List, Tuple, Deque

from shared.config import PIXELS_PER_METER, SPEED_SMOOTH_WINDOW
from shared.logger import get_logger

log = get_logger("speed_estimator")

# (cx, cy, timestamp) triple
HistoryEntry = Tuple[float, float, float]


class SpeedEstimator:
    """Computes smoothed speed (km/h) from track history."""

    def __init__(
        self,
        pixels_per_meter: float = PIXELS_PER_METER,
        smooth_window: int = SPEED_SMOOTH_WINDOW,
    ) -> None:
        """Initialise calibration parameters."""
        self._ppm = pixels_per_meter
        self._window = smooth_window
        self._speed_history: Dict[str, Deque[float]] = defaultdict(
            lambda: deque(maxlen=smooth_window)
        )

    def estimate(
        self,
        track_id: str,
        history: List[HistoryEntry],
    ) -> float:
        """Return smoothed speed in km/h for the given track history.

        Uses pixel displacement between the last two recorded positions
        divided by elapsed time, then converts to km/h.
        """
        if len(history) < 2:
            return 0.0

        (x1, y1, t1) = history[-2]
        (x2, y2, t2) = history[-1]

        dt = t2 - t1
        if dt <= 0:
            return self._get_smoothed(track_id)

        pixel_dist = math.hypot(x2 - x1, y2 - y1)
        meter_dist = pixel_dist / self._ppm
        speed_ms = meter_dist / dt          # m/s
        speed_kmh = speed_ms * 3.6         # km/h

        self._speed_history[track_id].append(speed_kmh)
        return self._get_smoothed(track_id)

    def _get_smoothed(self, track_id: str) -> float:
        """Return rolling average speed for a track."""
        hist = self._speed_history.get(track_id)
        if not hist:
            return 0.0
        return sum(hist) / len(hist)

    def direction_degrees(self, history: List[HistoryEntry]) -> float:
        """Compute heading direction in degrees (0=right, 90=down).

        Returns 0.0 if insufficient history.
        """
        if len(history) < 2:
            return 0.0
        x1, y1, _ = history[-2]
        x2, y2, _ = history[-1]
        angle_rad = math.atan2(y2 - y1, x2 - x1)
        return math.degrees(angle_rad) % 360
