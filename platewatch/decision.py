"""Combine every check into one outcome with reasons a reviewer can read."""
from __future__ import annotations

from datetime import datetime

from . import mismatch as mm
from . import spacetime
from .registry import Registry
from .schemas import (Config, Decision, Outcome, PlateRead, Reason, Sighting,
                      VehicleObservation)


def _candidates(plate: str, obs: VehicleObservation, registry: Registry, cfg: Config) -> list[str]:
    """Registered plates one character away whose vehicle DOES match the image."""
    out = []
    for rec, _lookalike in registry.neighbours(plate):
        if mm.attribute_match(obs, rec, cfg).verdict == mm.CONSISTENT:
            out.append(rec.plate)
    return out


def decide(plate_read: PlateRead | None, obs: VehicleObservation, registry: Registry,
           camera_id: str | None = None, timestamp: datetime | None = None,
           history: list[Sighting] | None = None,
           cameras: dict[str, tuple[float, float]] | None = None,
           cfg: Config | None = None) -> Decision:
    cfg = cfg or Config()

    # 1. Can the plate be trusted at all?
    if plate_read is None:
        return Decision(Outcome.REVIEW, None, [Reason("PLATE_UNREADABLE", "no valid plate could be read")])
    plate = plate_read.text
    if plate_read.confidence < cfg.min_plate_confidence:
        return Decision(Outcome.REVIEW, plate, [Reason(
            "PLATE_LOW_CONFIDENCE",
            f"plate read confidence {plate_read.confidence:.2f} is below {cfg.min_plate_confidence:.2f}")],
            _candidates(plate, obs, registry, cfg))

    # 2. Is the plate registered?
    rec = registry.get(plate)
    if rec is None:
        cands = _candidates(plate, obs, registry, cfg)
        detail = "plate is not in the registry"
        if cands:
            detail += f"; similar registered plate(s) matching this vehicle: {', '.join(cands)}"
        return Decision(Outcome.REVIEW, plate, [Reason("PLATE_NOT_REGISTERED", detail)], cands)

    reasons: list[Reason] = []
    outcome = Outcome.ISSUE
    cands: list[str] = []

    # 3. Was this plate just seen somewhere it could not have come from?
    if camera_id and timestamp and history and cameras:
        new = Sighting(plate, camera_id, timestamp, obs.top()[0][0] if obs.model_probs else None)
        conflict = spacetime.check(new, history, cameras, cfg)
        if conflict:
            outcome = Outcome.HOLD
            reasons.append(Reason(
                "IMPOSSIBLE_TRAVEL",
                f"same plate seen at camera {conflict.other.camera_id} {conflict.minutes:.0f} min apart, "
                f"{conflict.distance_km:.1f} km away (needs {conflict.required_kmh:.0f} km/h)"))

    # 4. Does the vehicle match the registration?
    match = mm.attribute_match(obs, rec, cfg)
    if match.verdict in (mm.MISMATCH, mm.STRONG_MISMATCH):
        cands = _candidates(plate, obs, registry, cfg)
        if cands and outcome is not Outcome.HOLD:
            outcome = Outcome.REVIEW
            reasons.append(Reason(
                "LIKELY_MISREAD",
                f"{match.detail}; a one-character-different plate matches this vehicle: {', '.join(cands)}"))
        elif match.verdict == mm.STRONG_MISMATCH or outcome is Outcome.HOLD:
            outcome = Outcome.HOLD
            reasons.append(Reason("VEHICLE_MISMATCH", match.detail))
        else:
            # Same kind of vehicle, different model: the classifier's most common
            # mistake, so a person confirms before anything is held.
            outcome = Outcome.REVIEW
            reasons.append(Reason("VEHICLE_MODEL_DIFFERS", match.detail))
    elif match.verdict == mm.UNCERTAIN:
        reasons.append(Reason("VEHICLE_CHECK_INCONCLUSIVE", match.detail))
    else:
        reasons.append(Reason("VEHICLE_CONSISTENT", match.detail))

    return Decision(outcome, plate, reasons, cands)
