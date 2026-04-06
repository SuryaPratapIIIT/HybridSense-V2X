"""
shared/models.py — Core dataclasses shared across all HybridSense-V2X modules.
"""

from __future__ import annotations
from dataclasses import dataclass, asdict, field
from typing import Dict, Any


@dataclass
class SensorReading:
    """Raw sensor reading from either roadside camera+radar or onboard sensors."""
    vehicle_id: str
    timestamp: float
    pixel_x: float
    pixel_y: float
    bbox_width: float
    bbox_height: float
    radar_distance_m: float       # from radar simulator
    source: str                   # "roadside" or "onboard"

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to plain dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "SensorReading":
        """Deserialize from plain dictionary."""
        return cls(**d)


@dataclass
class VehicleState:
    """Fused, filtered, enriched vehicle state published by MEC server."""
    vehicle_id: str
    timestamp: float
    position_x: float             # real-world estimated X in meters
    position_y: float             # real-world estimated Y in meters
    speed_kmh: float              # smoothed speed
    direction_deg: float          # heading in degrees
    distance_to_ego_m: float      # distance from reference point
    predicted_x: float            # 3 sec ahead predicted X
    predicted_y: float            # 3 sec ahead predicted Y
    confidence: float             # 0.0 to 1.0
    source: str                   # "roadside", "onboard", or "fused"

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to plain dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "VehicleState":
        """Deserialize from plain dictionary."""
        return cls(**d)
