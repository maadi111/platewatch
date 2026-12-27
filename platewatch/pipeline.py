"""Image(s) in, decision out."""
from __future__ import annotations

from datetime import datetime

import numpy as np

from .colour import dominant_colour
from .decision import decide
from .ocr_gate import vote
from .registry import Registry
from .schemas import Config, Decision, Sighting, VehicleObservation


class Pipeline:
    def __init__(self, detector, ocr, classifier, registry: Registry,
                 cameras: dict[str, tuple[float, float]] | None = None,
                 cfg: Config | None = None):
        self.detector, self.ocr, self.classifier = detector, ocr, classifier
        self.registry, self.cameras, self.cfg = registry, cameras or {}, cfg or Config()
        self.history: list[Sighting] = []

    def process(self, frames: list[np.ndarray], camera_id: str | None = None,
                timestamp: datetime | None = None) -> Decision:
        """frames: RGB images of the same vehicle (one is enough, more is better)."""
        reads, probs_sum, colours = [], {}, []
        for frame in frames:
            vehicle, plate = self.detector(frame)
            if vehicle is None:
                continue
            if plate is not None and (r := self.ocr(plate)) is not None:
                reads.append(r)
            for cls, p in self.classifier(vehicle).items():
                probs_sum[cls] = probs_sum.get(cls, 0.0) + p
            colours.append(dominant_colour(vehicle))

        n = max(len(colours), 1)
        colour, colour_conf = max(colours, key=lambda c: c[1]) if colours else (None, 0.0)
        obs = VehicleObservation({c: p / n for c, p in probs_sum.items()}, colour, colour_conf)
        plate_read = vote(reads, self.cfg)

        decision = decide(plate_read, obs, self.registry, camera_id, timestamp,
                          self.history, self.cameras, self.cfg)
        if plate_read and camera_id and timestamp:
            self.history.append(Sighting(plate_read.text, camera_id, timestamp,
                                         obs.top()[0][0] if obs.model_probs else None))
        return decision
