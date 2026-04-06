"""
mec/data_fusion.py — Merges camera tracking output with radar readings into VehicleState.

Converts pixel coordinates to metric coordinates using calibration constant.
"""

from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import math
import time
from typing import Dict, List, Any

from shared.models import SensorReading, VehicleState
from shared.config import PIXELS_PER_METER
from shared.logger import get_logger
from roadside.speed_estimator import SpeedEstimator
from roadside.radar_simulator import RadarSimulator

log = get_logger("data_fusion")


class DataFusion:
    """Fuses camera tracks and radar readings into VehicleState objects."""

    def __init__(self) -> None:
        """Initialise child processors."""
        self._speed_est = SpeedEstimator()
        self._radar = RadarSimulator()
        self._ppm = PIXELS_PER_METER

    def fuse(
        self,
        tracks: List[Dict[str, Any]],
        frame_width: int = 1280,
        frame_height: int = 720,
    ) -> List[VehicleState]:
        """Produce a list of VehicleState from active tracker output.

        Args:
            tracks: Active track dicts from VehicleTracker.update().
            frame_width: Frame pixel width for radar calibration.
            frame_height: Frame pixel height for radar calibration.

        Returns:
            List of fused VehicleState objects (without Kalman smoothing yet).
        """
        now = time.time()
        states: List[VehicleState] = []

        for track in tracks:
            tid: str = track["track_id"]
            x1, y1, x2, y2 = track["bbox"]
            history = track.get("history", [])

            cx_px = (x1 + x2) / 2.0
            cy_px = (y1 + y2) / 2.0
            bw = x2 - x1
            bh = y2 - y1

            # Pixel → metric position
            x_m = cx_px / self._ppm
            y_m = cy_px / self._ppm

            # Speed and direction
            speed_kmh = self._speed_est.estimate(tid, history)
            direction = self._speed_est.direction_degrees(history)

            # Radar distance
            radar_dist = self._radar.measure(cx_px, cy_px, bw, bh,
                                             frame_width, frame_height)

            # Confidence based on detection history depth
            confidence = min(len(history) / 10.0, 1.0)

            # Build SensorReading (for audit/logging)
            reading = SensorReading(
                vehicle_id=tid,
                timestamp=now,
                pixel_x=cx_px,
                pixel_y=cy_px,
                bbox_width=bw,
                bbox_height=bh,
                radar_distance_m=radar_dist,
                source="roadside",
            )

            # Initial VehicleState (predicted_x/y filled by trajectory module)
            state = VehicleState(
                vehicle_id=tid,
                timestamp=now,
                position_x=x_m,
                position_y=y_m,
                speed_kmh=speed_kmh,
                direction_deg=direction,
                distance_to_ego_m=radar_dist,
                predicted_x=x_m,   # placeholder; trajectory.py will overwrite
                predicted_y=y_m,
                confidence=confidence,
                source="fused",
            )
            states.append(state)

        return states
