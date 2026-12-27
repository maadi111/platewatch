from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum


class Outcome(str, Enum):
    ISSUE = "issue"    # nothing found against the challan
    REVIEW = "review"  # a person must look before anything is sent
    HOLD = "hold"      # evidence the plate does not belong to this vehicle


@dataclass
class Config:
    # plate reading
    min_plate_confidence: float = 0.80
    fix_penalty: float = 0.90          # confidence multiplier per corrected character
    # vehicle attribute check
    top_k: int = 3                     # registered model inside top-k counts as consistent
    consistent_prob: float = 0.15      # ...or this much probability on the registered model
    confident_top1: float = 0.60       # classifier must be at least this sure to contradict
    max_registered_prob: float = 0.05  # and give the registered model no more than this
    max_body_prob: float = 0.10        # strong mismatch: body type also disagrees
    min_colour_confidence: float = 0.70
    # space-time check
    max_speed_kmh: float = 120.0
    window_hours: float = 6.0
    min_distance_km: float = 0.3       # ignore cameras closer than this to each other


@dataclass
class PlateRead:
    text: str            # canonical form, e.g. "LEA-1234"
    confidence: float
    frames: int = 1


@dataclass
class VehicleObservation:
    model_probs: dict[str, float]      # class name -> probability
    colour: str | None = None
    colour_confidence: float = 0.0

    def top(self, k: int = 1) -> list[tuple[str, float]]:
        return sorted(self.model_probs.items(), key=lambda kv: -kv[1])[:k]


@dataclass
class RegistryRecord:
    plate: str
    make: str
    model: str
    colour: str
    body_type: str
    year: int | None = None


@dataclass
class Sighting:
    plate: str
    camera_id: str
    timestamp: datetime
    top_model: str | None = None


@dataclass
class Reason:
    code: str
    detail: str


@dataclass
class Decision:
    outcome: Outcome
    plate: str | None
    reasons: list[Reason] = field(default_factory=list)
    candidate_plates: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["outcome"] = self.outcome.value
        return d
