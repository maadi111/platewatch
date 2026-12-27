"""Vehicle registration lookup.

The real source is the provincial Excise database, which is not public. This
class reads a CSV so the pipeline can be demonstrated on a mock registry; a
production version would implement the same two methods against the real one.
"""
from __future__ import annotations

import csv
from pathlib import Path

from .plates import normalise, variants
from .schemas import RegistryRecord


class Registry:
    def __init__(self, records: list[RegistryRecord] | None = None):
        self._by_plate: dict[str, RegistryRecord] = {r.plate: r for r in records or []}

    @classmethod
    def from_csv(cls, path: str | Path) -> "Registry":
        records = []
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                norm = normalise(row["plate"])
                if norm is None:
                    continue
                records.append(RegistryRecord(
                    plate=norm[0], make=row["make"], model=row["model"],
                    colour=row["colour"], body_type=row["body_type"],
                    year=int(row["year"]) if row.get("year") else None,
                ))
        return cls(records)

    def add(self, record: RegistryRecord) -> None:
        self._by_plate[record.plate] = record

    def get(self, plate: str) -> RegistryRecord | None:
        return self._by_plate.get(plate)

    def neighbours(self, plate: str) -> list[tuple[RegistryRecord, bool]]:
        """Registered plates one character away, look-alike swaps first."""
        hits = [(self._by_plate[p], conf) for p, conf in variants(plate) if p in self._by_plate]
        return sorted(hits, key=lambda h: not h[1])

    def __len__(self) -> int:
        return len(self._by_plate)
