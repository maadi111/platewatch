"""Full pipeline on one real photo: models, registry lookup and the issue / review / hold decision.

    python scripts/demo_decision.py PHOTO --plate plate.pt --vmmr vmmr.pt \\
        --registered "LZW-8870,Honda,Honda Civic,black,sedan"

--registered is the mock registry row for the plate in the photo (plate, make, model, colour,
body type). Run it twice with different rows to see the same photo issued and held.
"""
import argparse
import gzip
import sys
from datetime import datetime
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from platewatch import Registry  # noqa: E402
from platewatch.models import Detector, FastPlateOCR, VehicleClassifier  # noqa: E402
from platewatch.pipeline import Pipeline  # noqa: E402
from platewatch.plates import normalise  # noqa: E402
from platewatch.schemas import RegistryRecord  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo")
    ap.add_argument("--plate", required=True)
    ap.add_argument("--vmmr", required=True)
    ap.add_argument("--registered", action="append", default=[])
    a = ap.parse_args()
    onnx = ROOT / "weights/platewatch_ocr.onnx"
    if not onnx.exists():
        onnx.write_bytes(gzip.decompress((ROOT / "weights/platewatch_ocr.onnx.gz").read_bytes()))
    pipe = Pipeline(Detector(a.plate),
                    FastPlateOCR(onnx_path=str(onnx),
                                 plate_config_path=str(ROOT / "weights/platewatch_ocr_plate_config.yaml")),
                    VehicleClassifier(a.vmmr), Registry())
    rgb = cv2.cvtColor(cv2.imread(a.photo), cv2.COLOR_BGR2RGB)
    for row in a.registered:
        plate, make, model, colour, body = [v.strip() for v in row.split(",")]
        pipe.registry = Registry([RegistryRecord(plate=normalise(plate)[0], make=make, model=model,
                                                 colour=colour, body_type=body, year=None)])
        d = pipe.process([rgb], camera_id="CAM01", timestamp=datetime(2026, 12, 27, 9, 0))
        print("registered as %s -> %s" % (model, d.outcome.upper() if isinstance(d.outcome, str) else d.outcome))
        for r in d.reasons:
            print("   %s: %s" % (r.code, r.detail))


if __name__ == "__main__":
    main()
