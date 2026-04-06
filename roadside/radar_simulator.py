"""
roadside/radar_simulator.py — Simulates radar distance readings based on bbox size.

Larger bounding boxes imply closer vehicles; adds Gaussian noise.
"""

from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from shared.logger import get_logger

log = get_logger("radar_simulator")

# Reference: a vehicle exactly at the calibration distance fills this pixel area
_REFERENCE_AREA_PX: float = 6400.0   # ~80×80 px corresponds to ~10 m
_REFERENCE_DISTANCE_M: float = 10.0


class RadarSimulator:
    """Generates simulated radar distance for a vehicle from its bounding box."""

    def __init__(self, noise_std: float = 0.5) -> None:
        """Initialise with Gaussian noise standard deviation (metres)."""
        self._noise_std = noise_std

    def measure(
        self,
        cx: float,
        cy: float,
        bbox_width: float,
        bbox_height: float,
        frame_width: int = 1280,
        frame_height: int = 720,
    ) -> float:
        """Return simulated radar distance in metres.

        Distance inversely proportional to bbox area (clamped to plausible range).
        Gaussian noise added to simulate sensor imperfection.
        """
        area = max(bbox_width * bbox_height, 1.0)

        # Inverse-square model: bigger bbox → closer
        distance_m = _REFERENCE_DISTANCE_M * (_REFERENCE_AREA_PX / area) ** 0.5

        # Clamp to plausible radar range [1 m, 150 m]
        distance_m = float(np.clip(distance_m, 1.0, 150.0))

        # Add Gaussian noise
        noise = float(np.random.normal(0.0, self._noise_std))
        distance_m = max(0.5, distance_m + noise)

        return round(distance_m, 2)
