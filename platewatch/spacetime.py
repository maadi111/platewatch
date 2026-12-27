"""Same plate, two places, not enough time to travel between them."""
from __future__ import annotations

from dataclasses import dataclass
from math import asin, cos, radians, sin, sqrt

from .schemas import Config, Sighting


@dataclass
class Conflict:
    other: Sighting
    distance_km: float
    minutes: float
    required_kmh: float


def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(radians, (*a, *b))
    h = sin((lat2 - lat1) / 2) ** 2 + cos(lat1) * cos(lat2) * sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * asin(sqrt(h))


def check(new: Sighting, history: list[Sighting], cameras: dict[str, tuple[float, float]],
          cfg: Config | None = None) -> Conflict | None:
    """Return the worst conflict between `new` and earlier sightings of the same plate.

    Straight-line distance is used, which is the shortest any route could be, so
    the speed computed here is a lower bound: a flag means even a direct flight
    at max_speed_kmh would not have made it.
    """
    cfg = cfg or Config()
    if new.camera_id not in cameras:
        return None
    worst: Conflict | None = None
    for old in history:
        if old.plate != new.plate or old.camera_id == new.camera_id:
            continue
        if old.camera_id not in cameras:
            continue
        hours = abs((new.timestamp - old.timestamp).total_seconds()) / 3600
        if hours > cfg.window_hours:
            continue
        dist = haversine_km(cameras[new.camera_id], cameras[old.camera_id])
        if dist < cfg.min_distance_km:
            continue
        required = dist / hours if hours > 0 else float("inf")
        if required > cfg.max_speed_kmh and (worst is None or required > worst.required_kmh):
            worst = Conflict(old, dist, hours * 60, required)
    return worst
