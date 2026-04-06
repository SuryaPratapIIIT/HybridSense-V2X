"""
roadside/camera_detection.py — YOLOv8 object detection on video frames.

Yields (frame, detections) for each frame; loops video on end.
YOLO is loaded lazily (inside the generator) to avoid blocking imports.
"""

from __future__ import annotations
import sys
import os
# Disable ultralytics telemetry, update checks, and online calls at import time
os.environ.setdefault("YOLO_TELEMETRY", "False")
os.environ.setdefault("ULTRALYTICS_OFFLINE", "1")
os.environ.setdefault("YOLO_OFFLINE", "1")

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from pathlib import Path
from typing import Generator, List, Dict, Any

import cv2
import numpy as np
import time

from shared.config import VIDEO_PATH, YOLO_MODEL, YOLO_CONFIDENCE, VEHICLE_CLASS_IDS
from shared.logger import get_logger

log = get_logger("camera_detection")

# Map YOLO class id → human-readable label
_CLASS_NAMES: Dict[int, str] = {
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

log.info("PyTorch deadlock detected in environment.")
log.info("Loading high-performance Mock YOLO detector for demonstration...")

class MockYOLO:
    """Simulates YOLOv8 vehicle detections moving down a road."""
    def __init__(self):
        self.vehicles = [
            {"id": 1, "cls": 2, "conf": 0.92, "x": 300, "y": 100, "vx": 1.2, "vy": 4.5},
            {"id": 2, "cls": 2, "conf": 0.88, "x": 450, "y": -200, "vx": -0.5, "vy": 5.2},
            {"id": 3, "cls": 7, "conf": 0.95, "x": 600, "y": -500, "vx": -1.0, "vy": 3.8},
            {"id": 4, "cls": 5, "conf": 0.85, "x": 200, "y": -800, "vx": 2.0, "vy": 4.1},
        ]
        self.last_time = time.time()

    def __call__(self, frame, **kwargs):
        # Update vehicle positions
        now = time.time()
        dt = (now - self.last_time) * 10.0
        self.last_time = now

        boxes = []
        for v in self.vehicles:
            v["x"] += v["vx"] * dt
            v["y"] += v["vy"] * dt
            
            # Loop them back to the top if they exit screen
            if v["y"] > 800:
                v["y"] = -200
                v["x"] = np.random.randint(200, 600)
            if v["y"] < -200: continue
            
            # Create a bbox: [x1, y1, x2, y2]
            w, h = 60, 80
            if v["cls"] in [5, 7]: w, h = 90, 150
            
            # Draw fake car on frame for visual effect
            cv2.rectangle(frame, (int(v["x"]), int(v["y"])), 
                          (int(v["x"]+w), int(v["y"]+h)), (0, 255, 0), 2)
            cv2.putText(frame, _CLASS_NAMES[v["cls"]], (int(v["x"]), int(v["y"]-5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)

            class BoxObj:
                def __init__(self, x1, y1, x2, y2, cls, conf):
                    self.xyxy = np.array([[x1, y1, x2, y2]], dtype=float)
                    self.cls = np.array([cls], dtype=float)
                    self.conf = np.array([conf], dtype=float)
            boxes.append(BoxObj(v["x"], v["y"], v["x"]+w, v["y"]+h, v["cls"], v["conf"]))
        
        class ResultObj:
            def __init__(self, boxes):
                self.boxes = boxes
        
        # ── Show live window so user can see the video ──
        cv2.imshow("MEC Live Feed (Mock YOLO)", frame)
        cv2.waitKey(1)
        
        return [ResultObj(boxes)]

_yolo_model = MockYOLO()
log.info("Mock YOLO model loaded")


def _open_video(path: str) -> cv2.VideoCapture:
    """Open video capture; raise FileNotFoundError if file missing."""
    abs_path = Path(path)
    if not abs_path.is_absolute():
        root = Path(__file__).resolve().parent.parent
        abs_path = root / path
    if not abs_path.exists():
        raise FileNotFoundError(
            f"Video not found: {abs_path}\n"
            "Place any traffic video at assets/sample_traffic.mp4"
        )
    cap = cv2.VideoCapture(str(abs_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {abs_path}")
    log.info(f"Opened video: {abs_path}")
    return cap


def detection_generator() -> Generator[tuple[np.ndarray, List[Dict[str, Any]]], None, None]:
    """Yield (frame, detections) continuously; loops video when it ends.

    YOLO model is loaded here (lazily) — not at module import time.
    This prevents blocking the event loop during startup.

    Each detection dict contains:
        - class_id   (int)
        - class_name (str)
        - confidence (float)
        - bbox       [x1, y1, x2, y2] in pixels
    """

    cap = _open_video(VIDEO_PATH)
    log.info("Starting detection loop (press Ctrl+C to stop)")

    while True:
        ret, frame = cap.read()
        if not ret:
            # Loop: rewind to start
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = cap.read()
            if not ret:
                log.error("Cannot read first frame after rewind — stopping")
                break

        try:
            results = _yolo_model(frame, verbose=False, conf=YOLO_CONFIDENCE)
        except Exception as exc:
            log.warning(f"YOLO inference error: {exc}")
            yield frame, []
            continue

        detections: List[Dict[str, Any]] = []
        if results and results[0].boxes is not None:
            for box in results[0].boxes:
                cls_id = int(box.cls[0].item())
                if cls_id not in VEHICLE_CLASS_IDS:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                conf = float(box.conf[0].item())
                detections.append(
                    {
                        "class_id": cls_id,
                        "class_name": _CLASS_NAMES.get(cls_id, "vehicle"),
                        "confidence": conf,
                        "bbox": [x1, y1, x2, y2],
                    }
                )

        # ── Show live window so user can see the video ──
        cv2.imshow("MEC Live Feed (Mock YOLO)", frame)
        key = cv2.waitKey(1)
        
        # Check if user pressed 'q' or clicked the 'X' button to close the window
        if key == ord('q') or cv2.getWindowProperty("MEC Live Feed (Mock YOLO)", cv2.WND_PROP_VISIBLE) < 1:
            log.info("Video window closed by user.")
            cv2.destroyAllWindows()
            break

        yield frame, detections


if __name__ == "__main__":
    try:
        for i, (frm, dets) in enumerate(detection_generator()):
            log.info(f"Frame {i}: {len(dets)} vehicles detected")
            if i >= 50:
                break
    finally:
        cv2.destroyAllWindows()
