"""Run detector + OCR + classifier on real images and report what happens. Kaggle, GPU on.

Inputs: a plate dataset with test/images, and plate.pt + vmmr.pt from the training notebook.
There is no ground-truth plate text or make/model for these images, so this reports rates
(how often each stage produces a usable result) and writes contact sheets for checking by eye.
"""
import json
import random
import sys
from collections import Counter
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/kaggle/working")
from platewatch.models import Detector, PlateOCR, VehicleClassifier
from platewatch.ocr_gate import vote
from platewatch.schemas import Config

IN, OUT = Path("/kaggle/input"), Path("/kaggle/working")
cfg = Config()
plate_w = next(IN.glob("**/plate.pt"))
vmmr_w = next(IN.glob("**/vmmr.pt"))
imgs = sorted(p for p in IN.glob("**/test/images/*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
random.Random(0).shuffle(imgs)
print("images:", len(imgs), "| weights:", plate_w, vmmr_w, flush=True)

det = Detector(str(plate_w))
ocr = PlateOCR(gpu=True)
clf = VehicleClassifier(str(vmmr_w), device="cuda")

rows, tiles = [], []
font = ImageFont.load_default(size=18)
for p in imgs:
    rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    vehicle, plate = det(rgb)
    r = {"image": p.name, "vehicle": det.last_vehicle_found, "plate": plate is not None and plate.size > 0}
    probs = clf(vehicle)
    top = max(probs, key=probs.get)
    r.update(top=top, top_p=round(probs[top], 3))
    if r["plate"]:
        raw = ocr(plate)
        if raw:
            pr = vote([raw], cfg)
            r.update(raw=raw[0], raw_conf=round(raw[1], 3))
            if pr:
                r.update(text=pr.text, conf=round(pr.confidence, 3))
    rows.append(r)
    if r["plate"] and len(tiles) < 36:
        tile = Image.new("RGB", (480, 330), "white")
        tile.paste(Image.fromarray(vehicle).resize((240, 180)), (0, 0))
        tile.paste(Image.fromarray(plate).resize((240, 100)), (240, 40))
        d = ImageDraw.Draw(tile)
        d.text((6, 190), "OCR raw: %s (%.2f)" % (r.get("raw"), r.get("raw_conf", 0)), fill="black", font=font)
        d.text((6, 220), "plate: %s (%.2f)" % (r.get("text"), r.get("conf", 0)), fill="black", font=font)
        d.text((6, 250), "model: %s (%.2f)" % (r["top"], r["top_p"]), fill="black", font=font)
        d.text((6, 290), "#%d %s" % (len(tiles) + 1, "PASS" if r.get("conf", 0) >= cfg.min_plate_confidence else "review"), fill="black", font=font)
        tiles.append(tile)

for k in range(0, len(tiles), 9):
    sheet = Image.new("RGB", (1440, 990), "grey")
    for i, t in enumerate(tiles[k:k + 9]):
        sheet.paste(t, ((i % 3) * 480, (i // 3) * 330))
    sheet.save(OUT / ("sheet_%d.jpg" % (k // 9)), quality=90)

n = len(rows)
withp = [r for r in rows if r["plate"]]
valid = [r for r in withp if r.get("text")]
passed = [r for r in valid if r["conf"] >= cfg.min_plate_confidence]
sure = [r for r in rows if r["top_p"] >= cfg.confident_top1]
print("PIPE RESULT images=%d vehicle_found=%.3f plate_found=%.3f" % (n, sum(r["vehicle"] for r in rows) / n, len(withp) / n))
print("PIPE RESULT of plates found: ocr_valid_format=%.3f ocr_passes_gate=%.3f" % (len(valid) / max(len(withp), 1), len(passed) / max(len(withp), 1)))
print("PIPE RESULT classifier confident (p>=%.2f) on %.3f of images" % (cfg.confident_top1, len(sure) / n))
print("PIPE RESULT top predicted classes:", Counter(r["top"] for r in rows).most_common(8))
(OUT / "pipeline_eval.json").write_text(json.dumps(rows, indent=1))
