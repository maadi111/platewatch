"""Stress-test the decision layer on synthetic events, with the classifier's
mistakes drawn from its real test confusion matrix (data/confusion.csv).

What is real:      which class the classifier predicts for each true class.
What is assumed:   its confidence values, OCR confidence, the mix of event types,
                   and that every plate is detected. Real camera footage will be
                   harder than the dataset's test split.

Usage: python scripts/simulate.py --events 20000
Writes data/registry.csv, data/cameras.csv, data/decisions.jsonl
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import string
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

from platewatch import (Config, Outcome, PlateRead, Registry, RegistryRecord, Sighting,
                        VehicleObservation, decide)
from platewatch.plates import variants
from platewatch.taxonomy import CLASSES, UNREGISTERED_BODIES, family_of

COLOURS = ["white", "silver", "grey", "black", "red", "blue", "green"]
DATA = Path(__file__).resolve().parent.parent / "data"
TRUE_IN_TOP3_WHEN_WRONG = 0.76   # from the run: top-1 92.1%, top-3 98.1%


def load_confusion():
    rows = list(csv.reader(open(DATA / "confusion.csv")))
    classes = rows[0][1:]
    return classes, {r[0]: [int(x) for x in r[1:]] for r in rows[1:]}


def random_plate(rng):
    return ("".join(rng.choices(string.ascii_uppercase, k=3)) + "-"
            + "".join(rng.choices(string.digits, k=rng.choice([3, 4]))))


def classify(rng, true_cls, classes, conf):
    pred = rng.choices(classes, weights=conf[true_cls])[0]
    others = [c for c in classes if c not in (pred, true_cls)]
    if pred == true_cls:
        p = rng.uniform(0.60, 0.99)
        a, b = rng.sample(others, 2)
        return {pred: p, a: (1 - p) * 0.7, b: (1 - p) * 0.3}
    p = rng.uniform(0.40, 0.92)
    share = 0.6 if rng.random() < TRUE_IN_TOP3_WHEN_WRONG else 0.03
    return {pred: p, true_cls: (1 - p) * share, rng.choice(others): (1 - p) * (1 - share)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vehicles", type=int, default=5000)
    ap.add_argument("--events", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    cfg = Config()
    classes, conf = load_confusion()

    # vehicles on the road follow the class mix of the test set (Mehran-heavy)
    road = [c for c in classes if CLASSES[c][2] not in UNREGISTERED_BODIES]
    weights = [sum(conf[c]) for c in road]

    def new_record(plate, cls):
        make, fam, body = CLASSES[cls]
        return RegistryRecord(plate, make, fam, rng.choice(COLOURS), body, rng.randint(1995, 2026))

    records, true_class = {}, {}
    while len(records) < a.vehicles:
        p = random_plate(rng)
        c = rng.choices(road, weights=weights)[0]
        records[p], true_class[p] = new_record(p, c), c
    registry = Registry(list(records.values()))
    plates = list(records)

    cameras = {f"CAM{i:02d}": (31.40 + rng.random() * 0.27, 74.20 + rng.random() * 0.30) for i in range(40)}
    cam_ids = list(cameras)
    t0 = datetime(2026, 12, 1, 8, 0)

    kinds = ["genuine"] * 90 + ["clone_diff"] * 3 + ["clone_same"] * 2 + ["misread"] * 5
    stats = {k: Counter() for k in set(kinds)}
    sample = []

    def other_class(family):
        while True:
            c = rng.choices(road, weights=weights)[0]
            if family_of(c) != family:
                return c

    for i in range(a.events):
        kind = rng.choice(kinds)
        plate = rng.choice(plates)
        rec = records[plate]
        ts = t0 + timedelta(seconds=i * 20)
        cam = rng.choice(cam_ids)
        history, read_plate, seen_cls = [], plate, true_class[plate]

        if kind == "clone_diff":
            seen_cls = other_class(rec.model)
        elif kind == "clone_same":
            if rng.random() < 0.5:   # the genuine owner is on the road elsewhere half the time
                history = [Sighting(plate, rng.choice([c for c in cam_ids if c != cam]),
                                    ts - timedelta(minutes=rng.uniform(0.5, 4)))]
        elif kind == "misread":
            neighbour = next(v for v, _ in variants(plate) if v not in records)
            registry.add(new_record(neighbour, other_class(rec.model)))
            read_plate = neighbour

        obs = VehicleObservation(classify(rng, seen_cls, classes, conf))
        d = decide(PlateRead(read_plate, rng.uniform(0.85, 0.99)), obs, registry, cam, ts, history, cameras, cfg)
        stats[kind][d.outcome] += 1
        if kind == "misread" and plate in d.candidate_plates:
            stats[kind]["right_plate_suggested"] += 1
        if len(sample) < 400 and (d.outcome is not Outcome.ISSUE or rng.random() < 0.02):
            sample.append({"event": i, "kind": kind, "camera": cam, "time": ts.isoformat(),
                           "seen": family_of(obs.top()[0][0]), **d.to_dict()})

    with open(DATA / "registry.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["plate", "make", "model", "colour", "body_type", "year"])
        for r in records.values():
            w.writerow([r.plate, r.make, r.model, r.colour, r.body_type, r.year])
    with open(DATA / "cameras.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["camera_id", "lat", "lon"])
        for k, (la, lo) in cameras.items():
            w.writerow([k, round(la, 5), round(lo, 5)])
    with open(DATA / "decisions.jsonl", "w") as f:
        for s in sample:
            f.write(json.dumps(s) + "\n")

    print(f"events={a.events}  classifier errors drawn from the real confusion matrix\n")
    print(f"{'case':<12}{'n':>7}{'issued':>9}{'review':>9}{'held':>8}")
    for k in ["genuine", "clone_diff", "clone_same", "misread"]:
        c = stats[k]; n = sum(c[o] for o in Outcome) or 1
        print(f"{k:<12}{n:>7}{c[Outcome.ISSUE]/n:>9.1%}{c[Outcome.REVIEW]/n:>9.1%}{c[Outcome.HOLD]/n:>8.1%}")
    mis = stats["misread"]; n = sum(mis[o] for o in Outcome) or 1
    print(f"\nmisreads where the correct plate was suggested: {mis['right_plate_suggested']/n:.1%}")
    bad_kinds = ["clone_diff", "clone_same", "misread"]
    bad = sum(sum(stats[k][o] for o in Outcome) for k in bad_kinds)
    bad_issued = sum(stats[k][Outcome.ISSUE] for k in bad_kinds)
    print(f"wrongful challans: {bad} without this layer -> {bad_issued} with it ({1 - bad_issued/bad:.1%} stopped)")


if __name__ == "__main__":
    main()
