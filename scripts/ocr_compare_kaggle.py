"""Compare two OCR engines on the same detected plate crops. Kaggle, Internet on.

Prints one line per plate and writes contact sheets (cmp_N.jpg) with large plate crops
so the reads can be checked by eye. Needs: pip install fast-plate-ocr[onnx] easyocr ultralytics
"""
import random
import sys
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, "/kaggle/working")
from fast_plate_ocr import LicensePlateRecognizer
from platewatch.models import Detector, PlateOCR
from platewatch.ocr_gate import vote

IN, OUT = Path("/kaggle/input"), Path("/kaggle/working")
imgs = sorted(p for p in IN.glob("**/test/images/*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
random.Random(0).shuffle(imgs)
det = Detector(str(next(IN.glob("**/plate.pt"))))
easy = PlateOCR(gpu=True)
fpo = LicensePlateRecognizer("cct-s-v2-global-model")
font = ImageFont.load_default(size=22)
tiles = []
for p in imgs:
    rgb = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    vehicle, plate = det(rgb)
    if plate is None or plate.size == 0:
        continue
    k = len(tiles) + 1
    f = OUT / ("crop_%02d.png" % k)
    cv2.imwrite(str(f), cv2.cvtColor(plate, cv2.COLOR_RGB2BGR))
    raw = easy(plate)
    pr = vote([raw]) if raw else None
    e = pr.text if pr else ("raw:" + raw[0] if raw else "none")
    res = fpo.run(str(f))
    q = res[0] if isinstance(res, (list, tuple)) else res
    g = str(getattr(q, "plate", q)).replace("_", "")
    print("CMP #%02d easy=%s fpo=%s" % (k, e, g), flush=True)
    tile = Image.new("RGB", (480, 250), "white")
    tile.paste(Image.fromarray(plate).resize((460, 170)), (10, 5))
    d = ImageDraw.Draw(tile)
    d.text((10, 180), "#%d easy: %s" % (k, e), fill="black", font=font)
    d.text((10, 212), "fpo: %s" % g, fill="black", font=font)
    tiles.append(tile)
for s in range(0, len(tiles), 9):
    sheet = Image.new("RGB", (1440, 750), "grey")
    for i, t in enumerate(tiles[s:s + 9]):
        sheet.paste(t, (i % 3 * 480, i // 3 * 250))
    sheet.save(OUT / ("cmp_%d.jpg" % (s // 9)), quality=92)
