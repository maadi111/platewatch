"""Turn raw OCR output from one or more frames into a single gated plate read."""
from __future__ import annotations

from collections import defaultdict

from .plates import normalise
from .schemas import Config, PlateRead


def vote(reads: list[tuple[str, float]], cfg: Config | None = None) -> PlateRead | None:
    """Combine (text, confidence) reads of the same vehicle across frames.

    Confidence of the winner = its mean OCR confidence x its share of all votes.
    Disagreement between frames therefore lowers confidence, and so does every
    character that had to be corrected during normalisation.
    """
    cfg = cfg or Config()
    groups: dict[str, list[float]] = defaultdict(list)
    for text, conf in reads:
        norm = normalise(text)
        if norm is None:
            continue
        plate, fixes = norm
        groups[plate].append(conf * (cfg.fix_penalty ** fixes))
    if not groups:
        return None
    total = sum(sum(v) for v in groups.values())
    plate, confs = max(groups.items(), key=lambda kv: sum(kv[1]))
    share = sum(confs) / total if total else 0.0
    return PlateRead(plate, (sum(confs) / len(confs)) * share, frames=len(confs))
