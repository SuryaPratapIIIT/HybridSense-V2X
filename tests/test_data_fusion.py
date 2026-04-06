"""
tests/test_data_fusion.py — Unit tests for mec/data_fusion.py
"""

import sys
import os
import time
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mec.data_fusion import DataFusion
from shared.models import VehicleState


def _make_track(track_id: str, x1=100, y1=200, x2=140, y2=260):
    """Helper: build a realistic track dict."""
    cx = (x1 + x2) / 2
    cy = (y1 + y2) / 2
    now = time.time()
    return {
        "track_id": track_id,
        "bbox": [x1, y1, x2, y2],
        "class_name": "car",
        "history": [
            (cx - 5, cy - 3, now - 0.2),
            (cx - 2, cy - 1, now - 0.1),
            (cx,     cy,     now),
        ],
    }


class TestDataFusion(unittest.TestCase):

    def setUp(self):
        """Create a fresh DataFusion instance for each test."""
        self.fusion = DataFusion()

    # ── Test 1: Basic fusion produces correct number of states ───────────────
    def test_fuse_returns_one_state_per_track(self):
        """DataFusion must return exactly one VehicleState per track."""
        tracks = [_make_track("1"), _make_track("2"), _make_track("3")]
        states = self.fusion.fuse(tracks, frame_width=1280, frame_height=720)
        self.assertEqual(len(states), 3,
            "Expected 3 VehicleState objects, one per input track")

    # ── Test 2: All output objects are VehicleState with correct IDs ─────────
    def test_fuse_vehicle_ids_match_track_ids(self):
        """Each VehicleState.vehicle_id must match the input track_id."""
        tracks = [_make_track("42"), _make_track("99")]
        states = self.fusion.fuse(tracks)
        ids = {s.vehicle_id for s in states}
        self.assertIn("42", ids)
        self.assertIn("99", ids)

    # ── Test 3: Pixel → metric conversion uses PIXELS_PER_METER calibration ──
    def test_pixel_to_metric_conversion(self):
        """Position in metres must be pixel-coord / PIXELS_PER_METER."""
        from shared.config import PIXELS_PER_METER
        cx_px = 120.0
        cy_px = 230.0
        track = {
            "track_id": "5",
            "bbox": [100, 200, 140, 260],  # cx=120, cy=230
            "class_name": "car",
            "history": [(cx_px, cy_px, time.time())],
        }
        states = self.fusion.fuse([track])
        self.assertAlmostEqual(states[0].position_x, cx_px / PIXELS_PER_METER, places=2)
        self.assertAlmostEqual(states[0].position_y, cy_px / PIXELS_PER_METER, places=2)

    # ── Test 4: Empty tracks → empty list ────────────────────────────────────
    def test_fuse_empty_tracks_returns_empty_list(self):
        """Fusing an empty track list must return an empty list."""
        states = self.fusion.fuse([])
        self.assertEqual(len(states), 0)

    # ── Test 5: source field is set correctly ─────────────────────────────────
    def test_fuse_source_is_fused(self):
        """VehicleState.source must be 'fused' for roadside camera tracks."""
        tracks = [_make_track("7")]
        states = self.fusion.fuse(tracks)
        self.assertEqual(states[0].source, "fused")

    # ── Test 6: confidence grows with history length ──────────────────────────
    def test_confidence_increases_with_history(self):
        """A track with longer history must have higher confidence."""
        now = time.time()
        short_track = {
            "track_id": "A",
            "bbox": [100, 100, 130, 140],
            "class_name": "car",
            "history": [(115, 120, now)],   # 1 entry → confidence = 0.1
        }
        long_track = {
            "track_id": "B",
            "bbox": [200, 200, 230, 240],
            "class_name": "car",
            "history": [(i*1.0, i*1.0, now - (9-i)*0.1) for i in range(10)],  # 10 entries
        }
        states = self.fusion.fuse([short_track, long_track])
        by_id = {s.vehicle_id: s for s in states}
        self.assertLess(by_id["A"].confidence, by_id["B"].confidence)


if __name__ == "__main__":
    unittest.main()
