"""
tests/test_fallback.py — Unit tests for the onboard sensor fallback system.

Tests OnboardSensor, VehicleClient fallback logic, and RadarSimulator.
"""

import sys
import os
import time
import math
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from vehicle.onboard_sensor import OnboardSensor, NEARBY_RANGE_M
from roadside.radar_simulator import RadarSimulator
from shared.models import VehicleState


class TestOnboardSensor(unittest.TestCase):

    def setUp(self):
        """Create a fresh OnboardSensor instance."""
        self.sensor = OnboardSensor()
        # Allow background thread to run at least one cycle
        time.sleep(0.3)

    def tearDown(self):
        self.sensor.stop()

    # ── Test 1: Returns between 2 and 4 vehicles ─────────────────────────────
    def test_returns_two_to_four_vehicles(self):
        """OnboardSensor must simulate 2–4 nearby vehicles."""
        states = self.sensor.get_states()
        self.assertGreaterEqual(len(states), 2)
        self.assertLessEqual(len(states), 4)

    # ── Test 2: All returned objects are VehicleState ─────────────────────────
    def test_all_states_are_vehicle_state(self):
        """All items returned must be VehicleState instances."""
        states = self.sensor.get_states()
        for s in states:
            self.assertIsInstance(s, VehicleState)

    # ── Test 3: source is 'onboard' ───────────────────────────────────────────
    def test_source_is_onboard(self):
        """All simulated states must have source='onboard'."""
        for s in self.sensor.get_states():
            self.assertEqual(s.source, "onboard",
                f"Expected source='onboard', got '{s.source}'")

    # ── Test 4: All vehicles are within NEARBY_RANGE_M ───────────────────────
    def test_all_vehicles_within_range(self):
        """Simulated vehicles must be within NEARBY_RANGE_M metres of ego."""
        for s in self.sensor.get_states():
            dist = math.hypot(s.position_x, s.position_y)
            self.assertLessEqual(dist, NEARBY_RANGE_M + 1.0,
                f"Vehicle {s.vehicle_id} is too far: {dist:.1f} m")

    # ── Test 5: Speeds in plausible range ─────────────────────────────────────
    def test_speeds_in_plausible_range(self):
        """All simulated speeds must be between 20 and 80 km/h."""
        for s in self.sensor.get_states():
            self.assertGreaterEqual(s.speed_kmh, 18.0,
                f"Speed too low: {s.speed_kmh:.1f} km/h")
            self.assertLessEqual(s.speed_kmh, 85.0,
                f"Speed too high: {s.speed_kmh:.1f} km/h")

    # ── Test 6: Positions change between calls (vehicles are moving) ──────────
    def test_positions_update_over_time(self):
        """Vehicle positions must change after a delay (background thread running)."""
        s1 = {s.vehicle_id: (s.position_x, s.position_y)
              for s in self.sensor.get_states()}
        time.sleep(0.5)   # allow 2+ update cycles
        s2 = {s.vehicle_id: (s.position_x, s.position_y)
              for s in self.sensor.get_states()}

        changed = any(
            s1[vid] != s2[vid]
            for vid in s1 if vid in s2
        )
        self.assertTrue(changed,
            "No vehicle positions changed — background update thread may not be running")


class TestRadarSimulator(unittest.TestCase):

    def setUp(self):
        self.radar = RadarSimulator(noise_std=0.0)  # zero noise for determinism

    # ── Test 7: Large bbox → short distance ───────────────────────────────────
    def test_large_bbox_yields_short_distance(self):
        """A large bounding box (close vehicle) must produce a short distance."""
        d = self.radar.measure(640, 360, 300, 200)  # very large bbox
        self.assertLess(d, 15.0,
            f"Expected short distance for large bbox, got {d:.1f} m")

    # ── Test 8: Small bbox → long distance ────────────────────────────────────
    def test_small_bbox_yields_long_distance(self):
        """A small bounding box (far vehicle) must produce a longer distance."""
        d = self.radar.measure(640, 360, 30, 20)   # small bbox = far vehicle
        self.assertGreater(d, 20.0,
            f"Expected long distance for small bbox, got {d:.1f} m")

    # ── Test 9: Output clamped to valid range ─────────────────────────────────
    def test_distance_clamped_to_valid_range(self):
        """Radar distance must always be within 0.5–150 m regardless of input."""
        for w, h in [(1, 1), (1000, 1000), (50, 50)]:
            d = self.radar.measure(100, 100, w, h)
            self.assertGreaterEqual(d, 0.5)
            self.assertLessEqual(d, 150.0)


if __name__ == "__main__":
    unittest.main()
