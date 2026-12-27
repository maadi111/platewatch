# platewatch

**A check that runs between the traffic camera and the e-challan: does this plate really belong to this vehicle?**

![Six real photos with the vehicle model, the plate box and the plate text found by platewatch](assets/hero.jpg)

<sub>Real output of `scripts/demo.py`: vehicle model with the classifier's probability, plate box, plate text with the reader's confidence. Green reads pass the confidence gate; amber reads go to a person. Photos: "Number Platers and Charaters" on Roboflow Universe, CC BY 4.0. They are examples, not a test: photos like these were used to train the detector.</sub>

## The problem

Pakistan's e-challan systems send a fine to whoever the number plate is registered to. When the
plate is fake, cloned from another car, or misread by the camera's OCR, the fine reaches a person
who was never there. That person then has to prove it.

platewatch does not replace the camera's plate reader. It looks at the same image a second time
and compares the vehicle in it with the vehicle the plate is registered to. When they do not
match, the fine is stopped and a reviewer is told why. It never declares a plate fake by itself.

## How it works

```mermaid
flowchart LR
    A[Camera frame] --> B[Find the vehicle<br/>and its plate]
    B --> C[Read the plate<br/>with a confidence]
    B --> D[Recognise make<br/>and model]
    C --> E[Registry lookup]
    D --> F{Does the vehicle match<br/>the registration?}
    E --> F
    F -->|yes| G([Issue])
    F -->|unsure, or likely misread| H([Review])
    F -->|different kind of vehicle,<br/>or impossible travel| I([Hold])
```

| Check | Catches | Outcome |
|---|---|---|
| Plate read confidence, voting across frames | Blurry or misread plates | Review |
| Plate exists in the registry | Made-up plates, misreads | Review |
| Make, model and body type against the registration | A plate on a different vehicle | Hold (different kind of vehicle) or Review (same kind, different model) |
| A plate one character away that does match the vehicle | OCR misreads, with the likely correct plate suggested | Review |
| The same plate at two cameras too far apart in time | Clones on an identical make and model | Hold |

The whole pipeline on one real photo, against mock registry rows (`scripts/demo_decision.py`).
The photo is the black Honda Civic in the picture above, plate read as LZW-8870:

| If LZW-8870 were registered as | Decision | Reason given to the reviewer |
|---|---|---|
| Honda Civic | **Issue** | registered Honda Civic is plausible (p=0.86) |
| Toyota Hiace | **Hold** | image shows Honda Civic, a different kind of vehicle from the registered Toyota Hiace |
| Suzuki Mehran | **Review** | image shows Honda Civic but plate is registered to Suzuki Mehran |
| not registered, but LZW-8878 is a Honda Civic | **Review** | plate is not in the registry; similar registered plate matching this vehicle: LZW-8878 |

## What is measured

| Part | Result | Measured on |
|---|---|---|
| Plate detector (YOLO11s) | mAP50 0.965 | the dataset's small test split |
| Make/model classifier (ConvNeXt-Tiny, 94 classes) | 92.1% top-1, 98.1% top-3 | 94-class Pakistani cars test split |
| Plate reader (fast-plate-ocr, fine-tuned) | 59% to 82% of plates fully right, depending on the source | three held-out sets, below |
| Decision rules | 30 unit tests; 83% of wrongful challans stopped | a simulation with assumed inputs, below |

### Reading the plate

![Bar chart: share of plates read fully right, off-the-shelf reader against the fine-tuned one, on three held-out sets](assets/plate_reader_accuracy.png)

The off-the-shelf reader could not read the small two-digit year on Punjab plates (`LEB-17-2700`),
which is part of the registration number. Fine-tuning on 942 crops, 406 of them labelled by hand
for this project, fixed most of that on plates like the training data: 39% to 81% on hand-labelled
crops, 57% to 82% on Karachi traffic-camera crops.

It did not carry over to a third source. On 187 small, noisy crops from Roboflow, with 85 plates
the reader had never seen, it scores 59% against 63% for the off-the-shelf reader, and reads the
year on 4 of 30 plates. The reader needs more varied data before the year can be trusted.

What does hold up on that new source is the confidence gate. Of the reads the system accepts, 93%
are right (96 of 103); the doubtful ones go to a person:

![Twenty real plate crops with the text read, whether it was right, and whether the read was accepted](assets/plate_reads.jpg)

<sub>20 of the 187 crops, chosen at random within right and wrong reads (12 right, 8 wrong, close to the real rate). Two of the wrong reads here passed the gate.</sub>

### Stopping the wrong challans

![Stacked bars: share of genuine, mismatched, cloned and misread challans that are issued, reviewed or held](assets/simulation_outcomes.png)

20,000 simulated events. The classifier's mistakes are drawn from its real test confusion matrix;
its confidence values, the plate reader's confidence and the mix of cases are assumed. Under those
assumptions 83.4% of wrongful challans are stopped, 99.5% of genuine ones go out untouched, and
for misreads the correct plate is suggested 90.8% of the time. Real footage will be harder, so
read this as an upper bound. A clone on an identical model is only caught when the genuine vehicle
is also seen somewhere else at nearly the same time.

### The reviewer's view

![Review queue listing held and flagged challans with the reason for each](assets/review_queue.png)

<sub>`app/dashboard.py` on the simulated events.</sub>

Every number, including four rounds of plate-reader training and what did not work, is in
[docs/RESULTS.md](docs/RESULTS.md).

## Limits

- This is a working prototype. It has not been run on live camera feeds, on video, at night, or
  against a real registry (Excise data is not public; a CSV mock is used).
- The plate reader's year is unreliable on new sources, and its accuracy drops on small or noisy
  crops. Public Pakistani plate data with text labels is nearly used up; better accuracy needs
  footage from the roads the system would run on.
- The classifier is trained on a dataset licensed for non-commercial use only (CC BY-NC 4.0), so
  its weights are not in this repository and cannot be used in a product without retraining.
- A clone on the same make, model and colour passes the vehicle check. Only the space-time check
  can catch it, and that needs sightings from more than one camera.
- The decision step has been run on single real photos, not measured on a labelled set.

## Run it

```bash
pip install -e ".[dev]"
pytest -q                              # 30 tests, no model weights needed
python scripts/simulate.py             # writes data/registry.csv, cameras.csv, decisions.jsonl
pip install -e ".[app]" && streamlit run app/dashboard.py
```

With the models (`plate.pt` and `vmmr.pt` come from the two training scripts below; the plate
reader ships in `weights/`):

```bash
pip install -e ".[models]"
python scripts/demo.py PHOTOS_DIR out --plate plate.pt --vmmr vmmr.pt
python scripts/demo_decision.py photo.jpg --plate plate.pt --vmmr vmmr.pt \
    --registered "LZW-8870,Honda,Honda Civic,black,sedan"
```

```python
from platewatch import Registry
from platewatch.models import Detector, FastPlateOCR, VehicleClassifier
from platewatch.pipeline import Pipeline

pipe = Pipeline(Detector("plate.pt"),
                FastPlateOCR(onnx_path="weights/platewatch_ocr.onnx",   # gunzip the .gz first
                             plate_config_path="weights/platewatch_ocr_plate_config.yaml"),
                VehicleClassifier("vmmr.pt"),
                Registry.from_csv("data/registry.csv"))
decision = pipe.process([frame_rgb], camera_id="CAM01", timestamp=when)
print(decision.outcome, [r.detail for r in decision.reasons])
```

## Train the models

All training ran on Kaggle GPUs. Each script finds its dataset under `/kaggle/input`.

| Model | Script | Data |
|---|---|---|
| Plate detector | `kaggle/train_plate_detector.py` | `awaisbhatti2811/pakistani-number-plate1` (CC BY-SA 3.0) |
| Make/model classifier | `kaggle/train_vmmr.py` | `fhsabf/pakistani-cars-dataset`, 127,500 images, 94 classes (CC BY-NC 4.0) |
| Plate reader | `kaggle/ocr_build_dataset.py`, then `fast-plate-ocr train` | 852 crops labelled by hand (`data/plate_labels/labels.txt`), `uzairahmad1434/pakistani-number-plate` (Apache 2.0), and for the last check "Number Platers and Charaters" on Roboflow Universe (CC BY 4.0, cleaned labels in `data/roboflow_clean/labels.tsv`) |

After retraining the classifier, run `scripts/calibrate.py` on its new `confusion.csv` to refresh
the look-alike list the mismatch rules use.

## Repository

```
platewatch/   decision engine, plate normalisation, registry, space-time check, model wrappers
scripts/      demo, simulation, calibration, evaluation
kaggle/       training and dataset-building scripts
app/          review queue (Streamlit)
weights/      fine-tuned plate reader (ONNX, gzipped) and its config
data/         hand labels, cleaned Roboflow labels, classifier confusion matrix, simulated events
docs/         full results
tests/        30 unit tests
```

## Roadmap

1. Plate crops from the roads the system would run on, especially older Punjab plates and
   Islamabad footage, then retrain the reader.
2. Match plates year-tolerantly: look up every registration with the same letters and serial and
   let the vehicle check pick between them.
3. Measure the decision step on a labelled set of real images, and on video with several frames
   per vehicle.
4. Retrain the classifier on data that allows commercial use.

## Licence

Code: MIT. Datasets keep their own licences, listed above. The plate reader in `weights/` is a
fine-tune of [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) (MIT).

Built by [Muhammad Hammad Latif](https://github.com/maadi111).
