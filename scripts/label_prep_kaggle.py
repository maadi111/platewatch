"""Cut plate crops out of the YOLO-labelled plate datasets and build contact sheets for labelling.

Uses the datasets' own plate boxes (not our detector), one crop per original image, in a fixed
order so that crop number N is the same on every run. Roboflow exports contain mirrored copies,
so each copy is tried both ways round and the one whose OCR guess looks like a plate is kept.
Writes crops/NNNN.png, crops/index.json, and lab_KKK.jpg sheets (16 crops each, with the OCR
guess under each crop).
"""
import json
import random
import re
from pathlib import Path

import cv2
import yaml
from PIL import Image, ImageDraw, ImageFont
from fast_plate_ocr import LicensePlateRecognizer

IN, OUT = Path("/kaggle/input"), Path("/kaggle/working")
(OUT / "crops").mkdir(exist_ok=True)
PAT = re.compile("^[A-Z]{1,4}[0-9]{2,6}$")
found = {}
for y in sorted(IN.glob("**/data.yaml")):
    names = yaml.safe_load(y.read_text())["names"]
    names = names if isinstance(names, dict) else dict(enumerate(names))
    pid = [i for i, n in names.items() if "plate" in str(n).lower()]
    for img in sorted(y.parent.glob("*/images/*")):
        stem = img.name.split(".rf.")[0]
        lab = img.parent.parent / "labels" / (img.stem + ".txt")
        if not lab.exists():
            continue
        best = None
        for line in lab.read_text().splitlines():
            v = line.split()
            if len(v) < 5 or int(v[0]) not in pid:
                continue
            c = [float(a) for a in v[1:]]
            if len(c) == 4:
                x1, y1, x2, y2 = c[0] - c[2] / 2, c[1] - c[3] / 2, c[0] + c[2] / 2, c[1] + c[3] / 2
            else:
                x1, y1, x2, y2 = min(c[0::2]), min(c[1::2]), max(c[0::2]), max(c[1::2])
            if best is None or (x2 - x1) * (y2 - y1) > (best[2] - best[0]) * (best[3] - best[1]):
                best = (x1, y1, x2, y2)
        if best:
            found.setdefault(stem, []).append((str(img), best))
keys = sorted(found)
random.Random(0).shuffle(keys)
fpo = LicensePlateRecognizer("cct-s-v2-global-model")
font = ImageFont.load_default(size=20)
tmp = str(OUT / "tmp.png")


def guess(bgr):
    cv2.imwrite(tmp, bgr)
    res = fpo.run(tmp)
    q = res[0] if isinstance(res, (list, tuple)) else res
    return str(getattr(q, "plate", q)).replace("_", "")


index, tiles = [], []
for stem in keys:
    pick = None
    for path, (x1, y1, x2, y2) in found[stem][:4]:
        im = cv2.imread(path)
        h, w = im.shape[:2]
        px, py = 0.06 * (x2 - x1) * w, 0.06 * (y2 - y1) * h
        a, b = max(int(x1 * w - px), 0), max(int(y1 * h - py), 0)
        c, d = min(int(x2 * w + px), w), min(int(y2 * h + py), h)
        if c - a < 70 or d - b < 24:
            continue
        for flip in (0, 1):
            cr = cv2.flip(im[b:d, a:c], 1) if flip else im[b:d, a:c].copy()
            g = guess(cr)
            if pick is None or PAT.match(g):
                pick = (cr, g, path, flip)
            if PAT.match(g):
                break
        if PAT.match(pick[1]):
            break
    if pick is None:
        continue
    cr, g, path, flip = pick
    k = len(index)
    cv2.imwrite(str(OUT / "crops" / ("%04d.png" % k)), cr)
    index.append({"n": k, "stem": stem, "src": path, "flip": flip, "guess": g})
    tile = Image.new("RGB", (360, 190), "white")
    tile.paste(Image.fromarray(cv2.cvtColor(cr, cv2.COLOR_BGR2RGB)).resize((350, 140)), (5, 3))
    ImageDraw.Draw(tile).text((6, 150), "%d  %s" % (k, g), fill="black", font=font)
    tiles.append(tile)
(OUT / "crops" / "index.json").write_text(json.dumps(index))
for s in range(0, len(tiles), 16):
    sheet = Image.new("RGB", (1440, 760), "grey")
    for i, t in enumerate(tiles[s:s + 16]):
        sheet.paste(t, (i % 4 * 360, i // 4 * 190))
    sheet.save(OUT / ("lab_%03d.jpg" % (s // 16)), quality=92)
ok = sum(1 for r in index if PAT.match(r["guess"]))
print("PREP images=%d crops=%d plate-like guesses=%d sheets=%d" % (len(found), len(index), ok, (len(tiles) + 15) // 16))
