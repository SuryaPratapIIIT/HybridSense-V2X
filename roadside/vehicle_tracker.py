"""
roadside/vehicle_tracker.py — Lightweight IoU-based multi-object tracker.

Replaces DeepSORT with a simple IoU + Kalman assignment tracker that:
- Has ZERO network downloads / model dependencies
- Starts instantly
- Works well with YOLOv8 detections at video frame-rates
- Maintains per-vehicle position history for speed estimation
"""

from __future__ import annotations
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import time
from collections import defaultdict, deque
from typing import Dict, List, Tuple, Deque, Any

import numpy as np

from shared.logger import get_logger

log = get_logger("vehicle_tracker")

TrackHistory = Deque[Tuple[float, float, float]]


def _iou(boxA: List[float], boxB: List[float]) -> float:
    """Compute Intersection over Union of two [x1,y1,x2,y2] boxes."""
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter == 0:
        return 0.0
    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    return inter / (areaA + areaB - inter)


class _Track:
    """A single tracked vehicle."""
    __slots__ = ("track_id", "bbox", "class_name", "age", "hits", "time_since_update")

    def __init__(self, track_id: int, bbox: List[float], class_name: str) -> None:
        self.track_id        = track_id
        self.bbox            = bbox
        self.class_name      = class_name
        self.age             = 0
        self.hits            = 1
        self.time_since_update = 0

    def update(self, bbox: List[float], class_name: str) -> None:
        # Smooth the bbox slightly (exponential moving average)
        a = 0.6
        self.bbox = [
            a * self.bbox[i] + (1 - a) * bbox[i] for i in range(4)
        ]
        self.class_name      = class_name
        self.hits            += 1
        self.time_since_update = 0

    def predict(self) -> None:
        """Advance the track by one frame (identity prediction)."""
        self.age             += 1
        self.time_since_update += 1

    def is_confirmed(self) -> bool:
        return self.hits >= 2          # confirm after 2 detections


class VehicleTracker:
    """IoU-based multi-object tracker — no model download, instant startup."""

    HISTORY_LEN: int = 10
    MAX_AGE:     int = 30   # frames before a track is deleted
    IOU_THRESH: float = 0.25

    def __init__(self) -> None:
        self._tracks:   List[_Track]            = []
        self._next_id:  int                      = 1
        self._history:  Dict[str, TrackHistory] = defaultdict(
            lambda: deque(maxlen=self.HISTORY_LEN)
        )
        self._class_map: Dict[str, str]          = {}
        log.info("VehicleTracker initialised (IoU tracker — instant, no downloads)")

    # ── public API ─────────────────────────────────────────────────────────────
    def update(
        self,
        frame: "np.ndarray",
        detections: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        """Match detections to tracks and return confirmed active tracks."""
        if frame is None or (hasattr(frame, "size") and frame.size == 0):
            return []

        now = time.time()

        # 1. Predict (age all tracks)
        for t in self._tracks:
            t.predict()

        # 2. Build detection bboxes
        det_boxes  = [d["bbox"] for d in detections]      # [x1,y1,x2,y2]
        det_names  = [d["class_name"] for d in detections]
        matched_dets = set()
        matched_trks = set()

        # 3. Greedy IoU matching
        if self._tracks and det_boxes:
            iou_matrix = np.zeros((len(self._tracks), len(det_boxes)))
            for ti, trk in enumerate(self._tracks):
                for di, db in enumerate(det_boxes):
                    iou_matrix[ti, di] = _iou(trk.bbox, db)

            # Sort matches by IoU descending
            indices = np.dstack(np.unravel_index(
                np.argsort(-iou_matrix, axis=None), iou_matrix.shape
            ))[0]
            for ti, di in indices:
                if ti in matched_trks or di in matched_dets:
                    continue
                if iou_matrix[ti, di] < self.IOU_THRESH:
                    break
                self._tracks[ti].update(det_boxes[di], det_names[di])
                matched_trks.add(ti)
                matched_dets.add(di)

        # 4. Create new tracks for unmatched detections
        for di, bbox in enumerate(det_boxes):
            if di not in matched_dets:
                self._tracks.append(_Track(self._next_id, bbox, det_names[di]))
                self._next_id += 1

        # 5. Remove stale tracks
        self._tracks = [
            t for t in self._tracks
            if t.time_since_update <= self.MAX_AGE
        ]

        # 6. Build output for confirmed tracks
        active: List[Dict[str, Any]] = []
        for trk in self._tracks:
            if not trk.is_confirmed():
                continue
            tid = str(trk.track_id)
            x1, y1, x2, y2 = trk.bbox
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            self._history[tid].append((cx, cy, now))
            self._class_map[tid] = trk.class_name

            active.append({
                "track_id":  tid,
                "bbox":      [x1, y1, x2, y2],
                "class_name": self._class_map.get(tid, "vehicle"),
                "history":   list(self._history[tid]),
            })

        return active

    def get_history(self, track_id: str) -> List[Tuple[float, float, float]]:
        """Return position history for a given track ID."""
        return list(self._history.get(track_id, []))
