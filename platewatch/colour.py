"""Rough vehicle colour from an RGB crop. No training needed.

Colour is weak evidence (lighting, repaints), so the decision layer only ever
uses it as a supporting note, never as the reason to hold a challan.
"""
from __future__ import annotations

import numpy as np


def dominant_colour(rgb: np.ndarray) -> tuple[str, float]:
    """rgb: HxWx3 uint8. Returns (colour name, share of pixels that agree)."""
    h, w = rgb.shape[:2]
    crop = rgb[int(h * 0.25):int(h * 0.75) or 1, int(w * 0.2):int(w * 0.8) or 1]
    px = crop.reshape(-1, 3).astype(np.float32) / 255.0
    mx, mn = px.max(1), px.min(1)
    v, delta = mx, mx - mn
    s = np.where(mx > 0, delta / np.maximum(mx, 1e-6), 0)
    r, g, b = px[:, 0], px[:, 1], px[:, 2]
    safe = np.maximum(delta, 1e-6)
    hue = np.where(mx == r, ((g - b) / safe) % 6,
                   np.where(mx == g, (b - r) / safe + 2, (r - g) / safe + 4)) * 60

    names = np.full(len(px), "grey", dtype=object)
    chroma = s >= 0.25
    names[(~chroma) & (v >= 0.80)] = "white"
    names[(~chroma) & (v >= 0.55) & (v < 0.80)] = "silver"
    names[v < 0.20] = "black"
    col = chroma & (v >= 0.20)
    names[col & ((hue < 15) | (hue >= 345))] = "red"
    names[col & (hue >= 15) & (hue < 70)] = "yellow"
    names[col & (hue >= 70) & (hue < 170)] = "green"
    names[col & (hue >= 170) & (hue < 270)] = "blue"
    names[col & (hue >= 270) & (hue < 345)] = "maroon"

    values, counts = np.unique(names, return_counts=True)
    i = int(counts.argmax())
    return str(values[i]), float(counts[i] / counts.sum())
