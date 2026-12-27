"""Pakistani number plate normalisation.

Canonical form is LETTERS-DIGITS (1-4 letters, 1-6 digits), e.g. "LEA-1234",
"ABC-123", "LEB-191234" (older Punjab plates carry a 2-digit year, kept as digits).
"""
from __future__ import annotations

import re
import string
from typing import Iterator

_TO_LETTER = {"0": "O", "1": "I", "5": "S", "8": "B", "2": "Z", "6": "G", "4": "A"}
_TO_DIGIT = {"O": "0", "Q": "0", "D": "0", "I": "1", "L": "1", "S": "5",
             "B": "8", "Z": "2", "G": "6", "A": "4", "T": "7"}

_CONFUSABLE = {frozenset(p) for p in [
    "OQ", "OD", "DQ", "BR", "PR", "BP", "EF", "CG", "MN", "UV", "IL", "IT", "VY", "HN", "KX",
    "08", "17", "38", "56", "68", "89", "39", "35", "27",
]}


def normalise(raw: str) -> tuple[str, int] | None:
    """Return (canonical plate, number of characters corrected) or None if unreadable.

    OCR often swaps look-alike letters and digits (O/0, S/5, B/8). Letters can only
    appear in the prefix and digits in the suffix, so each split point is tried and
    the one needing the fewest corrections wins.
    """
    s = re.sub(r"[^A-Z0-9]", "", raw.upper())
    if not 2 <= len(s) <= 10:
        return None
    if not (any(c.isalpha() for c in s) and any(c.isdigit() for c in s)):
        return None  # a real plate has both; do not invent one out of look-alikes
    best: tuple[str, int] | None = None
    for i in range(1, min(4, len(s) - 1) + 1):
        if len(s) - i > 6:
            continue
        out, fixes, ok = [], 0, True
        for j, ch in enumerate(s):
            if j < i:
                if ch.isalpha():
                    out.append(ch)
                elif ch in _TO_LETTER:
                    out.append(_TO_LETTER[ch]); fixes += 1
                else:
                    ok = False; break
            else:
                if ch.isdigit():
                    out.append(ch)
                elif ch in _TO_DIGIT:
                    out.append(_TO_DIGIT[ch]); fixes += 1
                else:
                    ok = False; break
        if ok and (best is None or fixes < best[1]):
            best = ("".join(out[:i]) + "-" + "".join(out[i:]), fixes)
    return best


def is_confusable(a: str, b: str) -> bool:
    return frozenset((a, b)) in _CONFUSABLE


def variants(plate: str) -> Iterator[tuple[str, bool]]:
    """Every plate one character away from `plate`, with a flag for look-alike swaps."""
    letters, digits = plate.split("-")
    for i, ch in enumerate(letters):
        for c in string.ascii_uppercase:
            if c != ch:
                yield letters[:i] + c + letters[i + 1:] + "-" + digits, is_confusable(c, ch)
    for i, ch in enumerate(digits):
        for c in string.digits:
            if c != ch:
                yield letters + "-" + digits[:i] + c + digits[i + 1:], is_confusable(c, ch)
