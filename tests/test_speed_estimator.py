"""
tests/test_speed_estimator.py — Unit tests for roadside/speed_estimator.py
"""

import sys
import os
import math
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from roadside.speed_estimator import SpeedEstimator


class TestSpeedEstimator(unittest.TestCase):

    def setUp(self):
        """Fresh SpeedEstimator with known calibration."""
        self.est = SpeedEstimator(pixels_per_meter=8.0, smooth_window=3)

    # ── Test 1: Zero speed for single-point history ───────────────────────────
    def test_single_point_history_returns_zero(self):
        """A history with only one point has no displacement → speed = 0."""
        history = [(100.0, 200.0, 1000.0)]
        speed = self.est.estimate("v1", history)
        self.assertEqual(speed, 0.0)

    # ── Test 2: Stationary vehicle returns zero ───────────────────────────────
    def test_stationary_vehicle_returns_zero(self):
        """Same position at two different times → speed = 0 km/h."""
        history = [
            (100.0, 200.0, 1000.0),
            (100.0, 200.0, 1000.1),
        ]
        speed = self.est.estimate("v_stat", history)
        self.assertAlmostEqual(speed, 0.0, places=2)

    # ── Test 3: Known displacement yields correct speed ───────────────────────
    def test_known_displacement_speed(self):
        """Vehicle moves 8 px (= 1 m) in 0.1 s → 36 km/h."""
        # 8 px / 0.1 s = 80 px/s → 10 m/s → 36 km/h
        history = [
            (0.0, 0.0, 0.0),
            (8.0, 0.0, 0.1),    # 8 px = 1 m in 0.1 s → 10 m/s → 36 km/h
        ]
        speed = self.est.estimate("v_known", history)
        # Only one sample, so smoothed = single sample
        self.assertAlmostEqual(speed, 36.0, delta=1.0)

    # ── Test 4: Smoothing reduces spike ──────────────────────────────────────
    def test_smoothing_reduces_spike(self):
        """A sudden spike should be dampened by the rolling average."""
        est = SpeedEstimator(pixels_per_meter=8.0, smooth_window=5)
        normal = [
            (0.0*8, 0.0, float(i) * 0.1) for i in range(4)
        ] + [(4.0 * 8, 0.0, 0.4)]   # 4 m in 0.1 s = 144 km/h (spike)

        # Feed a series of normal frames (0 speed)
        for i in range(1, 4):
            est.estimate("vs", normal[:i + 1])

        # Spike frame
        spike = est.estimate("vs", normal)
        # Next frame: same position (back to 0 speed)
        after = [(4.0 * 8, 0.0, 0.5)]
        smoothed = est.estimate("vs", normal + after)
        self.assertLess(smoothed, spike,
            "Smoothed speed after spike should be lower than spike itself")

    # ── Test 5: direction_degrees for rightward motion ────────────────────────
    def test_direction_rightward(self):
        """Vehicle moving right (increasing X) → ~0 degrees."""
        history = [(0.0, 0.0, 0.0), (10.0, 0.0, 1.0)]
        direction = self.est.direction_degrees(history)
        self.assertAlmostEqual(direction, 0.0, delta=1.0)

    # ── Test 6: direction_degrees for downward motion ─────────────────────────
    def test_direction_downward(self):
        """Vehicle moving downward (increasing Y in screen coords) → ~90 degrees."""
        history = [(0.0, 0.0, 0.0), (0.0, 10.0, 1.0)]
        direction = self.est.direction_degrees(history)
        self.assertAlmostEqual(direction, 90.0, delta=1.0)

    # ── Test 7: Empty history returns 0 direction ─────────────────────────────
    def test_direction_empty_history(self):
        """direction_degrees with less than 2 entries must return 0.0."""
        self.assertEqual(self.est.direction_degrees([]), 0.0)
        self.assertEqual(self.est.direction_degrees([(1.0, 2.0, 0.0)]), 0.0)


if __name__ == "__main__":
    unittest.main()
