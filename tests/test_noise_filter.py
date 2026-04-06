"""
tests/test_noise_filter.py — Unit tests for mec/noise_filter.py
"""

import sys
import os
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mec.noise_filter import NoiseFilter
from shared.models import VehicleState


def _make_state(vid: str, x: float, y: float, speed: float = 30.0) -> VehicleState:
    """Helper: build a minimal VehicleState for testing."""
    return VehicleState(
        vehicle_id=vid,
        timestamp=time.time(),
        position_x=x,
        position_y=y,
        speed_kmh=speed,
        direction_deg=0.0,
        distance_to_ego_m=10.0,
        predicted_x=x + 1.0,
        predicted_y=y,
        confidence=0.9,
        source="fused",
    )


class TestNoiseFilter(unittest.TestCase):

    def setUp(self):
        """Fresh NoiseFilter for every test."""
        self.kf = NoiseFilter()

    # ── Test 1: Output is a VehicleState ─────────────────────────────────────
    def test_update_returns_vehicle_state(self):
        """NoiseFilter.update() must return a VehicleState instance."""
        s = _make_state("1", 10.0, 20.0)
        result = self.kf.update(s)
        self.assertIsInstance(result, VehicleState)

    # ── Test 2: Vehicle ID preserved ─────────────────────────────────────────
    def test_vehicle_id_preserved(self):
        """Filtered state must retain the original vehicle_id."""
        s = _make_state("ABC", 5.0, 5.0)
        result = self.kf.update(s)
        self.assertEqual(result.vehicle_id, "ABC")

    # ── Test 3: Filter smooths noisy position ────────────────────────────────
    def test_filter_smooths_position(self):
        """After N updates, filtered position should be closer to mean than raw noise."""
        true_x, true_y = 100.0, 50.0
        import random
        random.seed(42)
        kf = NoiseFilter()

        # Feed 20 noisy measurements
        raw_errors = []
        filtered_errors = []
        last = None
        for _ in range(20):
            noisy_x = true_x + random.gauss(0, 5)
            noisy_y = true_y + random.gauss(0, 5)
            s = _make_state("X", noisy_x, noisy_y)
            result = kf.update(s)
            raw_errors.append(((noisy_x - true_x)**2 + (noisy_y - true_y)**2) ** 0.5)
            filtered_errors.append(
                ((result.position_x - true_x)**2 + (result.position_y - true_y)**2) ** 0.5
            )
            last = result

        avg_raw      = sum(raw_errors)      / len(raw_errors)
        avg_filtered = sum(filtered_errors) / len(filtered_errors)
        self.assertLess(avg_filtered, avg_raw,
            "Kalman filter should reduce error compared to raw noisy readings")

    # ── Test 4: Separate KF per vehicle ──────────────────────────────────────
    def test_separate_filter_per_vehicle(self):
        """Each vehicle_id must use an independent Kalman filter."""
        s1 = _make_state("V1", 10.0, 10.0)
        s2 = _make_state("V2", 100.0, 100.0)
        r1 = self.kf.update(s1)
        r2 = self.kf.update(s2)
        # Positions must remain distinct
        self.assertNotAlmostEqual(r1.position_x, r2.position_x, places=0)
        self.assertNotAlmostEqual(r1.position_y, r2.position_y, places=0)

    # ── Test 5: get_velocity returns tuple of two floats ─────────────────────
    def test_get_velocity_returns_two_floats(self):
        """get_velocity must return (float, float)."""
        s = _make_state("9", 0.0, 0.0)
        self.kf.update(s)
        vx, vy = self.kf.get_velocity("9")
        self.assertIsInstance(vx, float)
        self.assertIsInstance(vy, float)

    # ── Test 6: Unknown vehicle returns (0, 0) ────────────────────────────────
    def test_get_velocity_unknown_vehicle(self):
        """get_velocity for unknown ID must return (0.0, 0.0)."""
        vx, vy = self.kf.get_velocity("does_not_exist")
        self.assertEqual(vx, 0.0)
        self.assertEqual(vy, 0.0)


if __name__ == "__main__":
    unittest.main()
