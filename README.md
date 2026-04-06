# HybridSense-V2X

> **Hybrid Road and Vehicle Sensor System for Smart Traffic Management**  
> Computer Vision · MEC Edge Processing · V2X Communication · Real-Time Dashboard

---

## Architecture

```
traffic_video.mp4
      │
      ▼
┌─────────────────────────────────────────────────────────────────┐
│  ROADSIDE LAYER  (roadside/)                                    │
│                                                                 │
│  [1] camera_detection.py  ── YOLOv8n detection on every frame  │
│             │  bounding boxes + class IDs                       │
│  [2] vehicle_tracker.py   ── DeepSORT tracking, assigns IDs    │
│             │  track_id, bbox, position history                 │
│  [3] speed_estimator.py   ── pixel-displacement → km/h         │
│             │  smoothed speed per vehicle                       │
│  [4] radar_simulator.py   ── bbox-size → radar distance (m)    │
└─────────────────────────────────────────────────────────────────┘
      │ SensorReading objects
      ▼
┌─────────────────────────────────────────────────────────────────┐
│  MEC EDGE LAYER  (mec/)                                         │
│                                                                 │
│  [5] data_fusion.py       ── merges camera + radar → VehicleState│
│  [6] noise_filter.py      ── Kalman filter (x,y,vx,vy)         │
│  [7] trajectory.py        ── linear prediction 3 sec ahead     │
│  [8] mec_server.py        ── asyncio WebSocket @ ws://localhost:8765│
│                              HTTP /health  @ http://localhost:8766│
└─────────────────────────────────────────────────────────────────┘
      │ WebSocket JSON broadcast (100 ms interval)
      ▼
┌─────────────────────────────────────────────────────────────────┐
│  RSU V2X LAYER  (rsu/)                                          │
│                                                                 │
│  [9]  rsu_broadcaster.py  ── receives WS, re-broadcasts UDP    │
│                              multicast → 239.0.0.1:5005        │
│  [10] health_monitor.py   ── pings /health every 100 ms        │
│                              sets MEC_STATUS = "UP" / "DOWN"   │
└─────────────────────────────────────────────────────────────────┘
      │ UDP multicast packets
      ▼
┌─────────────────────────────────────────────────────────────────┐
│  VEHICLE (OBU) LAYER  (vehicle/)                                │
│                                                                 │
│  [11] vehicle_client.py   ── joins multicast, receives states  │
│                              auto-falls back if RSU silent >500ms│
│  [12] onboard_sensor.py   ── simulates 2-4 nearby vehicles     │
│                              source="onboard", 20-80 km/h      │
└─────────────────────────────────────────────────────────────────┘
      │                              │
      ▼                              ▼
┌──────────────────┐    ┌────────────────────────────────────────┐
│  DASHBOARD       │    │  CLOUD LAYER  (cloud/)                 │
│  (dashboard/)    │    │                                        │
│                  │    │  [13] uploader.py ── SQLite every 5s   │
│  index.html      │    │    Only uploads when MEC is UP         │
│  app.js          │    │    DB: cloud/traffic_data.db           │
│  styles.css      │    │    Table: vehicle_states               │
│                  │    └────────────────────────────────────────┘
│  WebSocket →   │
│  Canvas draw   │
│  Interpolation │
└──────────────────┘
```

---

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure Environment

```bash
cp .env.example .env
```

Edit `.env` if you need to change ports, confidence threshold, or calibration.

### 3. Add a Traffic Video

Place any traffic video at:

```
assets/sample_traffic.mp4
```

Any dashcam footage or highway CCTV clip works. The system loops the video
automatically when it ends, so a short clip is fine.

### 4. Run the System

```bash
python run_all.py
```

This starts all four backend components in order with proper delays:

```
▶ MEC Server      (ws://localhost:8765, http://localhost:8766/health)
▶ RSU Broadcaster (UDP multicast → 239.0.0.1:5005)
▶ Vehicle Client  (prints nearby vehicles to console)
▶ Cloud Uploader  (SQLite → cloud/traffic_data.db)
```

### 5. Open the Dashboard

Open [`dashboard/index.html`](dashboard/index.html) in any modern browser.
No server needed — it connects directly to the MEC WebSocket.

---

## How Fallback Works

```
Normal operation:
  MEC Server → (WebSocket) → RSU Broadcaster → (UDP multicast) → Vehicle Client
                                                                      ↓
                                                              Shows roadside data

MEC failure scenario:
  1. health_monitor.py detects no /health response for > 500 ms
  2. MEC_STATUS is set to "DOWN", MEC_DOWN_EVENT is set
  3. vehicle_client.py socket timeout triggers (600 ms UDP receive timeout)
  4. Vehicle Client switches to onboard_sensor.py
  5. OnboardSensor generates 2-4 simulated nearby vehicles (20–80 km/h)
  6. Dashboard shows RED warning banner + "Onboard Fallback" mode badge
  7. Cloud uploader stops uploading (skips onboard data)

Recovery:
  1. MEC comes back online → health_monitor clears MEC_DOWN_EVENT
  2. RSU starts receiving packets again → UDP socket gets data
  3. vehicle_client.py logs "Switching back to ROADSIDE mode"
  4. Dashboard banner disappears, mode badge returns to "Roadside Sensors"
```

---

## How CV Works

### YOLOv8 Detection (`roadside/camera_detection.py`)

- Uses **YOLOv8n** (nano) model from `ultralytics`
- Processes each video frame in real time
- Filters only vehicle classes: `car(2)`, `motorcycle(3)`, `bus(5)`, `truck(7)`
- Outputs per-frame: `[{class_id, class_name, confidence, bbox:[x1,y1,x2,y2]}]`
- Loops the video automatically on end (`cv2.CAP_PROP_POS_FRAMES = 0`)

### DeepSORT Tracking (`roadside/vehicle_tracker.py`)

- Wraps `deep_sort_realtime` library
- Maintains consistent **vehicle IDs** across frames using appearance features + IoU
- Keeps a **10-frame position history** per track: `(cx, cy, timestamp)`
- History is passed downstream for speed estimation

### Speed Estimation (`roadside/speed_estimator.py`)

- Computes Euclidean pixel displacement between last 2 history points
- Converts: `pixels ÷ PIXELS_PER_METER = metres`, then `metres ÷ dt × 3.6 = km/h`
- Applies **rolling average** over last 5 frames to suppress jitter

### Kalman Filter (`mec/noise_filter.py`)

- 4D state: `[x, y, vx, vy]` (position + velocity in metres)
- Constant-velocity motion model (`dt = 0.1 s`)
- One independent filter instance per `vehicle_id`
- Smoothed velocity fed into trajectory predictor

### Trajectory Prediction (`mec/trajectory.py`)

- Linear extrapolation: `pred = position + velocity × 3 seconds`
- Dashboard draws a **dotted outline** at the predicted future position
- Also provides `predict_from_speed()` fallback using heading angle

---

## Cloud Role

`cloud/uploader.py` simulates a cloud database (SQLite at `cloud/traffic_data.db`):

- **Listens** to the same RSU UDP multicast as vehicle clients
- **Batches** the latest `VehicleState` snapshot every **5 seconds**
- **Only uploads when MEC is UP** — onboard fallback data is never persisted
- Filters out `source="onboard"` rows before insert
- Schema: `vehicle_states(id, vehicle_id, timestamp, position_x, position_y,`
  `speed_kmh, direction_deg, distance_to_ego_m, predicted_x, predicted_y,`
  `confidence, source, inserted_at)`

The collected data can be used for:
- **LLM training** — driving pattern datasets
- **Traffic analytics** — speed profiles, congestion detection
- **Simulation replay** — recreate historical traffic scenarios

---

## Running Tests

```bash
# From the HybridSense-V2X directory:
python -m pytest tests/ -v

# Or with unittest directly:
python -m unittest discover tests/
```

| Test File | What It Covers |
|---|---|
| `test_data_fusion.py` | Fusion output count, ID mapping, pixel↔metre, confidence |
| `test_noise_filter.py` | Kalman smoothing, per-vehicle isolation, velocity API |
| `test_speed_estimator.py` | Zero speed, known displacement, smoothing, direction |
| `test_fallback.py` | OnboardSensor count/source/range, RadarSimulator model |

---

## Project Structure

```
HybridSense-V2X/
├── run_all.py                 ← starts everything, Ctrl+C to stop
├── requirements.txt
├── .env.example               ← copy to .env
├── assets/
│   └── sample_traffic.mp4    ← place your video here
├── shared/                   ← models, config, logger
├── roadside/                 ← YOLOv8 + DeepSORT + speed + radar
├── mec/                      ← fusion + Kalman + trajectory + WS server
├── rsu/                      ← V2X broadcaster + health monitor
├── vehicle/                  ← UDP client + onboard fallback
├── cloud/                    ← SQLite uploader
├── dashboard/                ← index.html + app.js + styles.css
└── tests/                    ← 4 test modules, 22 assertions
```

---

## Ports & Protocols

| Service | Protocol | Address |
|---|---|---|
| MEC WebSocket | WS | `ws://localhost:8765` |
| MEC Health | HTTP | `http://localhost:8766/health` |
| RSU Broadcast | UDP Multicast | `239.0.0.1:5005` |
| Cloud DB | SQLite | `cloud/traffic_data.db` |

---

## Configuration (`.env`)

| Variable | Default | Description |
|---|---|---|
| `VIDEO_PATH` | `assets/sample_traffic.mp4` | Input video |
| `YOLO_MODEL` | `yolov8n.pt` | YOLO model file |
| `YOLO_CONFIDENCE` | `0.4` | Detection threshold |
| `PIXELS_PER_METER` | `8.0` | Calibration constant |
| `MEC_WS_PORT` | `8765` | WebSocket port |
| `MEC_HEALTH_PORT` | `8766` | HTTP health port |
| `RSU_MULTICAST_IP` | `239.0.0.1` | UDP multicast group |
| `RSU_MULTICAST_PORT` | `5005` | UDP multicast port |
| `MEC_HEARTBEAT_TIMEOUT_MS` | `500` | Fallback trigger (ms) |
| `CLOUD_UPLOAD_INTERVAL_SEC` | `5` | SQLite upload interval |
| `LOG_LEVEL` | `INFO` | Logging verbosity |
