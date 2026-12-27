"""Does the vehicle in the image look like the vehicle the plate is registered to?"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from .schemas import Config, RegistryRecord, VehicleObservation
from .taxonomy import (colours_compatible, confusable, family_of, group_of_family,
                       make_of_family)

CONSISTENT = "consistent"
UNCERTAIN = "uncertain"
MISMATCH = "mismatch"                # different model, same kind of vehicle
STRONG_MISMATCH = "strong_mismatch"  # different kind of vehicle altogether


@dataclass
class MatchResult:
    verdict: str
    detail: str
    colour_conflict: bool = False


def family_probs(obs: VehicleObservation) -> dict[str, float]:
    """Sum class probabilities into model families (all Corolla generations -> Toyota Corolla)."""
    out: dict[str, float] = defaultdict(float)
    for cls, p in obs.model_probs.items():
        out[family_of(cls)] += p
    return dict(out)


def attribute_match(obs: VehicleObservation, rec: RegistryRecord,
                    cfg: Config | None = None) -> MatchResult:
    """Compare classifier output to a registration record at model-family level.

    The classifier may only contradict the registry when it is confident, gives the
    registered family almost no probability, AND the family it sees is not one it is
    known to confuse with the registered one. Anything else is "uncertain", which
    never blocks a challan on its own.
    """
    cfg = cfg or Config()
    probs = family_probs(obs)
    if not probs:
        return MatchResult(UNCERTAIN, "no vehicle classification available")

    reg_group = group_of_family(rec.model)
    p_model = probs.get(rec.model, 0.0)
    p_group = sum(p for f, p in probs.items() if group_of_family(f) == reg_group)
    p_make = sum(p for f, p in probs.items() if make_of_family(f) == rec.make)
    top = sorted(probs.items(), key=lambda kv: -kv[1])[:cfg.top_k]
    top1, top1_p = top[0]

    colour_conflict = bool(
        obs.colour and obs.colour_confidence >= cfg.min_colour_confidence
        and not colours_compatible(obs.colour, rec.colour)
    )
    note = f"; colour seen {obs.colour}, registered {rec.colour}" if colour_conflict else ""

    in_top_k = rec.model in [f for f, _ in top] and p_model > cfg.max_registered_prob
    if in_top_k or p_model >= cfg.consistent_prob:
        return MatchResult(CONSISTENT, f"registered {rec.model} is plausible (p={p_model:.2f}){note}",
                           colour_conflict)

    if top1_p >= cfg.confident_top1 and p_model <= cfg.max_registered_prob:
        if confusable(rec.model, top1):
            return MatchResult(UNCERTAIN,
                               f"image looks like {top1} (p={top1_p:.2f}), which the classifier is known "
                               f"to confuse with the registered {rec.model}{note}", colour_conflict)
        if reg_group is not None and group_of_family(top1) != reg_group and p_group <= cfg.max_body_prob:
            return MatchResult(STRONG_MISMATCH,
                               f"image shows {top1} (p={top1_p:.2f}), a different kind of vehicle from the "
                               f"registered {rec.model}{note}", colour_conflict)
        return MatchResult(MISMATCH,
                           f"image shows {top1} (p={top1_p:.2f}) but plate is registered to {rec.model} "
                           f"(same make p={p_make:.2f}){note}", colour_conflict)

    return MatchResult(UNCERTAIN,
                       f"classifier unsure (top {top1} p={top1_p:.2f}, registered {rec.model} "
                       f"p={p_model:.2f}){note}", colour_conflict)
