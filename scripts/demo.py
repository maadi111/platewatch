"""Run the detector, the fine-tuned plate reader and the make/model classifier on a folder of
photos, and save an annotated copy of each plus results.json.

    python scripts/demo.py PHOTOS_DIR OUT_DIR --plate plate.pt --vmmr vmmr.pt

plate.pt and vmmr.pt come from kaggle/train_plate_detector.py and kaggle/train_vmmr.py.
The plate reader is weights/platewatch_ocr.onnx (unpacked from the .gz on first run). No registry is used here: this shows what the
models see, not the issue / review / hold decision.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from platewatch.models import VEHICLE_COCO_CLASSES, Detector, FastPlateOCR, VehicleClassifier  # noqa: E402
from platewatch.schemas import Config  # noqa: E402

GREEN, AMBER, WHITE, INK = (60, 170, 60), (0, 150, 240), (255, 255, 255), (25, 25, 25)


def label(img, text, x, y, colour, scale):
    (w, h), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 2)
    x = int(min(max(x, 0), img.shape[1] - w - 8))
    y = int(max(y, h + 8))
    cv2.rectangle(img, (x, y - h - 8), (x + w + 8, y + base), colour, -1)
    cv2.putText(img, text, (x + 4, y - 3), cv2.FONT_HERSHEY_SIMPLEX, scale, WHITE, 2, cv2.LINE_AA)


def boxes(det, rgb):
    """Same search as Detector.__call__, but keeps the box coordinates for drawing."""
    res = det.vehicles(rgb, classes=VEHICLE_COCO_CLASSES, verbose=False)[0]
    vbox = (0, 0, rgb.shape[1], rgb.shape[0])
    found = len(res.boxes) > 0
    if found:
        b = res.boxes.xyxy.cpu().numpy()
        vbox = tuple(int(v) for v in b[((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).argmax()])
    vehicle = rgb[vbox[1]:vbox[3], vbox[0]:vbox[2]]
    pres = det.plates(vehicle, verbose=False)[0]
    ids = [i for i, n in pres.names.items() if "plate" in n.lower()]
    keep = [i for i, c in enumerate(pres.boxes.cls.tolist()) if int(c) in ids]
    if not keep:
        return found, vbox, None
    best = max(keep, key=lambda i: float(pres.boxes.conf[i]))
    p = pres.boxes.xyxy[best].cpu().numpy().astype(int)
    return found, vbox, (vbox[0] + p[0], vbox[1] + p[1], vbox[0] + p[2], vbox[1] + p[3])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photos")
    ap.add_argument("out")
    ap.add_argument("--plate", required=True)
    ap.add_argument("--vmmr", required=True)
    a = ap.parse_args()
    cfg = Config()
    onnx = ROOT / "weights/platewatch_ocr.onnx"
    if not onnx.exists():  # the repository stores it gzipped
        import gzip
        onnx.write_bytes(gzip.decompress((ROOT / "weights/platewatch_ocr.onnx.gz").read_bytes()))
    det = Detector(a.plate)
    ocr = FastPlateOCR(onnx_path=str(ROOT / "weights/platewatch_ocr.onnx"),
                       plate_config_path=str(ROOT / "weights/platewatch_ocr_plate_config.yaml"))
    clf = VehicleClassifier(a.vmmr)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for path in sorted(Path(a.photos).glob("*")):
        bgr = cv2.imread(str(path))
        if bgr is None:
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        found, vb, pb = boxes(det, rgb)
        probs = clf(rgb[vb[1]:vb[3], vb[0]:vb[2]])
        top = max(probs, key=probs.get)
        row = {"image": path.name, "vehicle_found": found, "vehicle_box": vb, "plate_box": pb,
               "model": top, "model_p": round(probs[top], 3)}
        s = max(rgb.shape[1] / 900, 0.55)
        if found:
            cv2.rectangle(bgr, vb[:2], vb[2:], WHITE, 2)
        label(bgr, "%s  %.2f" % (top.replace("_", " "), probs[top]), vb[0], vb[1] + 30 * s, INK, s)
        if pb is not None:
            pb = tuple(int(v) for v in pb)
            row["plate_box"] = pb
            read = ocr(np.ascontiguousarray(rgb[pb[1]:pb[3], pb[0]:pb[2]]))
            if read:
                passed = read[1] >= cfg.min_plate_confidence
                row.update(plate=read[0], plate_conf=round(read[1], 3), gate="pass" if passed else "review")
                colour = GREEN if passed else AMBER
                cv2.rectangle(bgr, pb[:2], pb[2:], colour, 3)
                label(bgr, "%s  %.2f" % (read[0], read[1]), pb[0], pb[1] - 6, colour, s)
        cv2.imwrite(str(out / path.name), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])
        rows.append(row)
    (out / "results.json").write_text(json.dumps(rows, indent=1))
    n = len(rows)
    print("images %d | vehicle found %d | plate found %d | read passes gate %d" % (
        n, sum(r["vehicle_found"] for r in rows), sum(r["plate_box"] is not None for r in rows),
        sum(r.get("gate") == "pass" for r in rows)))


if __name__ == "__main__":
    main()
