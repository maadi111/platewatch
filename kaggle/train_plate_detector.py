"""Fine-tune a YOLO plate detector on a Pakistani plate dataset. Run on Kaggle (GPU + Internet on).

Input dataset: awaisbhatti2811/pakistani-number-plate1 (Roboflow YOLOv8 export, CC BY-SA 3.0).
Output: /kaggle/working/plate.pt
"""
import shutil
from pathlib import Path

import yaml
from ultralytics import YOLO

src = next(p for p in Path("/kaggle/input").glob("**/data.yaml") if (p.parent / "train" / "images").exists())
cfg = yaml.safe_load(src.read_text())
cfg.update(path=str(src.parent), train="train/images", val="valid/images")
if (src.parent / "test" / "images").exists():
    cfg["test"] = "test/images"
else:
    cfg.pop("test", None)
data_yaml = Path("/kaggle/working/plates.yaml")
data_yaml.write_text(yaml.safe_dump(cfg))
print("dataset:", src.parent, "| classes:", cfg.get("names"), flush=True)

model = YOLO("yolo11s.pt")
model.train(data=str(data_yaml), epochs=60, imgsz=640, batch=16, patience=15, workers=4,
            project="/kaggle/working/plates", name="train", exist_ok=True, plots=False,
            degrees=8, shear=4, perspective=0.0005, hsv_v=0.5, fliplr=0.0)
best = Path("/kaggle/working/plates/train/weights/best.pt")
shutil.copy(best, "/kaggle/working/plate.pt")
for split in ["val"] + (["test"] if "test" in cfg else []):
    m = YOLO(str(best)).val(data=str(data_yaml), split=split, plots=False, verbose=False)
    print(f"PLATE RESULT {split}: mAP50={m.box.map50:.4f} mAP50-95={m.box.map:.4f} "
          f"precision={m.box.mp:.4f} recall={m.box.mr:.4f}", flush=True)
