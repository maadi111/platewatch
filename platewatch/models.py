"""Model wrappers. Heavy imports are lazy so the decision layer runs without them.

They need the weights produced by the scripts in kaggle/ (plate.pt, vmmr.pt) and the plate
reader in weights/. scripts/demo.py runs them end to end. Install with: pip install -e ".[models]"
"""
from __future__ import annotations

import numpy as np

VEHICLE_COCO_CLASSES = [2, 3, 5, 7]  # car, motorcycle, bus, truck


class Detector:
    """Finds the main vehicle (COCO-pretrained YOLO) and its plate (fine-tuned YOLO)."""

    def __init__(self, plate_weights: str, vehicle_weights: str = "yolo11n.pt"):
        from ultralytics import YOLO
        self.vehicles = YOLO(vehicle_weights)
        self.plates = YOLO(plate_weights)

    def __call__(self, rgb: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Returns (vehicle crop, plate crop); the plate may be None."""
        res = self.vehicles(rgb, classes=VEHICLE_COCO_CLASSES, verbose=False)[0]
        self.last_vehicle_found = len(res.boxes) > 0
        if self.last_vehicle_found:
            boxes = res.boxes.xyxy.cpu().numpy()
            areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
            x1, y1, x2, y2 = boxes[areas.argmax()].astype(int)
            vehicle = rgb[y1:y2, x1:x2]
        else:
            vehicle = rgb  # close-up shots: the vehicle fills the frame
        pres = self.plates(vehicle, verbose=False)[0]
        if len(pres.boxes) == 0:
            return vehicle, None
        # the plate dataset has two classes (car, license plate): keep plate boxes only
        plate_ids = [i for i, n in pres.names.items() if "plate" in n.lower()]
        keep = [i for i, c in enumerate(pres.boxes.cls.tolist()) if int(c) in plate_ids]
        if not keep:
            return vehicle, None
        best = max(keep, key=lambda i: float(pres.boxes.conf[i]))
        px1, py1, px2, py2 = pres.boxes.xyxy[best].cpu().numpy().astype(int)
        return vehicle, vehicle[py1:py2, px1:px2]


class PlateOCR:
    def __init__(self, gpu: bool = False):
        import easyocr
        self.reader = easyocr.Reader(["en"], gpu=gpu)

    def __call__(self, plate_rgb: np.ndarray) -> tuple[str, float] | None:
        out = self.reader.readtext(plate_rgb, allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-")
        if not out:
            return None
        out = sorted(out, key=lambda r: (r[0][0][1], r[0][0][0]))  # top-to-bottom, left-to-right
        text = "".join(r[1] for r in out)
        conf = float(np.mean([r[2] for r in out]))
        return text, conf


class VehicleClassifier:
    """Loads the checkpoint written by kaggle/train_vmmr.py."""

    def __init__(self, checkpoint: str, device: str = "cpu"):
        import timm
        import torch
        ckpt = torch.load(checkpoint, map_location=device)
        self.classes: list[str] = ckpt["classes"]
        self.model = timm.create_model(ckpt["arch"], num_classes=len(self.classes))
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.eval().to(device)
        cfg = timm.data.resolve_data_config({}, model=self.model)
        self.transform = timm.data.create_transform(**cfg)
        self.device, self.torch = device, torch

    def __call__(self, vehicle_rgb: np.ndarray) -> dict[str, float]:
        from PIL import Image
        x = self.transform(Image.fromarray(vehicle_rgb)).unsqueeze(0).to(self.device)
        with self.torch.no_grad():
            probs = self.model(x).softmax(1)[0].cpu().numpy()
        return {c: float(p) for c, p in zip(self.classes, probs)}


class FastPlateOCR:
    """Plate-specific OCR (fast-plate-ocr).

    With no arguments it loads the off-the-shelf global model, which reads letters and serial but
    not the small year digits. Pass onnx_path and plate_config_path to use the model fine-tuned on
    Pakistani plates (weights/platewatch_ocr.onnx), which also reads the year, as
    LETTERS + YEAR + SERIAL with no separator.

    The confidence returned is the probability of the least certain character, so one doubtful
    character is enough to send the read to review. Install with: pip install "fast-plate-ocr[onnx]"
    """

    def __init__(self, model: str = "cct-s-v2-global-model", onnx_path: str | None = None,
                 plate_config_path: str | None = None):
        from fast_plate_ocr import LicensePlateRecognizer
        if onnx_path:
            self.model = LicensePlateRecognizer(onnx_model_path=onnx_path,
                                                plate_config_path=plate_config_path)
        else:
            self.model = LicensePlateRecognizer(model)

    def __call__(self, plate_rgb: np.ndarray) -> tuple[str, float] | None:
        pred = self.model.run(np.ascontiguousarray(plate_rgb), return_confidence=True)[0]
        text = str(pred.plate).replace("_", "")
        if not text:
            return None
        probs = np.asarray(pred.char_probs, dtype=float).ravel()[:len(text)]
        return text, float(probs.min()) if probs.size else 0.0
