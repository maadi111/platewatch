# Results in detail

Everything measured so far, including what did not work. The short version is in the README.

## How the classifier is used

The classifier predicts 94 generation-level classes (for example `Honda_City_5`). A registration
record only says "Honda City", so classes are grouped into 79 model families and compared at that
level. On the test set:

| Level | Accuracy |
|---|---|
| Exact class (generation) | 92.1% |
| Model family | 92.6% |
| Coarse vehicle group (car / light commercial / heavy / two-three wheeler) | 98.7% |

`scripts/calibrate.py` also lists look-alike families (Mehran and FX, Corolla and Axio, 2-axle and
3-axle trucks, and so on). Seeing a look-alike of the registered model is treated as inconclusive,
not as evidence of a false plate.

### Simulation results

20,000 synthetic events. The classifier's mistakes are drawn from its real test confusion matrix;
its confidence values, OCR confidence and the mix of event types are assumed. Real camera footage
will be harder than the dataset's test split, so read these as an upper bound.

| Case | Issued | Sent to review | Held |
|---|---|---|---|
| Genuine challan | 99.5% | 0.4% | 0.1% |
| Plate on a different model | 8.2% | 45.3% | 46.5% |
| Plate cloned onto the same model | 51.2% | 0.0% | 48.8% |
| OCR misread | 8.4% | 91.3% | 0.3% |

Wrongful challans stopped: 83.4%. For misreads, the correct plate was suggested 90.8% of the time.
Clones on an identical model are only caught when the genuine vehicle is also seen elsewhere at
nearly the same time (half of such cases in the simulation).

## First run on real images

`scripts/eval_pipeline_kaggle.py` ran the detector, OCR and classifier on the 31 test images of the
plate dataset. These images have no ground-truth plate text or make/model, so the numbers are
rates, and correctness was checked by eye on 15 of them.

| Stage | Result |
|---|---|
| Vehicle found | 90.3% of images (the rest are close-ups, where the whole frame is used) |
| Plate found | 93.5% of images |
| OCR gives a valid plate format | 89.7% of plates found |
| OCR passes the confidence gate (0.80) | 41.4% of plates found |
| Classifier confident (p >= 0.60) | 90.3% of images |

Checked by eye against all 29 detected plates (large crops, `scripts/ocr_compare_kaggle.py`):

| OCR engine | Letters and serial right | Small year digits read |
|---|---|---|
| EasyOCR (general purpose) | about 10 of 29 | 1 |
| fast-plate-ocr `cct-s-v2-global-model` (plate-specific) | 25 of 29 | 0 |

- About 18 of the 29 plates carry a small two-digit year (LEB-10-3300 style). The year is part of
  the registration number, and neither engine reads it reliably.
- EasyOCR's confidence gate is not trustworthy: at least one read that passed it was wrong
  (3306 for 3300).
- fast-plate-ocr's 3 clear misses: junk characters appended twice, and the year merged into the
  serial once. One more plate could not be judged.
- The predicted vehicle model looked right or plausible on most images; it was unsure on a rear
  close-up.

Conclusion: the plate detector and classifier are usable. fast-plate-ocr replaces EasyOCR for
letters and serial. 29 plates is a small sample.

## Plate OCR fine-tuned to read the year

No public Pakistani dataset has labelled plate text, so all 852 plate crops (from the two plate
detection datasets) were labelled by hand: 629 fully labelled (411 with a year), 83 with an
unreadable year and 140 unusable. Labels are in `data/plate_labels/labels.txt`. They cover 255
different plates, and the split is by plate so the same vehicle is never in both training and test:
406 crops to train, 96 to tune, 127 held out (52 plates, 75 crops with a year). Each labelled crop
was also read as-is and mirrored; none read better mirrored.

`cct-s-v2-global-model` was fine-tuned for 40 epochs (`kaggle/ocr_finetune_prep.py`,
`kaggle/ocr_finetune_eval.py`), once on the first 230 labelled crops and once on all 406.
On the 127 held-out crops:

| | Off the shelf | Tuned on 230 crops | Tuned on 406 crops |
|---|---|---|---|
| Full text right (letters, year, serial) | 50 (39%) | 103 (81%) | 103 (81%) |
| Letters and serial right, year ignored | 97 (76%) | 117 (92%) | 118 (93%) |
| Full text right, plates with a year (75) | 0 | 56 (75%) | 55 (73%) |
| Full text right, plates without a year (52) | 50 | 47 | 48 |

## Round 3: adding real traffic-camera crops

A search of Kaggle, Roboflow Universe, Hugging Face and GitHub found one usable dataset with plate
text: `uzairahmad1434/pakistani-number-plate` on Kaggle (Apache 2.0), 1,298 plate crops from Karachi
traffic cameras, of which 674 have a usable label (173 different plates, Sindh style, no year).
`musakhanalabazy/pakistan-car-number-plate` (12,322 images with character boxes) was rejected: its
crops are zoomed-in fragments of plates and many are foreign plates.

Trained on 942 crops (406 hand-labelled + 536 camera), 80 epochs on a T4
(`kaggle/ocr_build_dataset.py`, `kaggle/ocr_finetune_eval.py`). Same 127 hand-labelled test crops
as above, plus 74 camera crops of 18 plates that are not in training:

| | Off the shelf | Round 2 | Round 3 |
|---|---|---|---|
| Hand-labelled: full text right (127) | 50 (39%) | 103 (81%) | 105 (83%), 103 on a rerun |
| Hand-labelled: letters and serial right | 97 (76%) | 118 (93%) | 115 (91%) |
| Hand-labelled: full text right, plates with a year (75) | 0 | 55 (73%) | 59 (79%) |
| Camera crops: full text right (74) | 42 (57%) | not tested | 61 (82%) |

- A second identical training run gave 103 of 127 (58 of 75 with a year) and again 61 of 74 on the
  camera crops, so run-to-run noise is about two crops. The gain over round 2 on hand-labelled
  plates is within that noise; the gain on camera crops is not.
- Counted per plate instead of per crop, every crop is read right for 39 of the 52 hand-labelled
  test plates and for 8 of the 18 camera test plates.
- The camera test is small (18 plates) and its labels come from the dataset, spot-checked on 12.
- Year errors remain the main failure on Punjab plates (07/08 read as 11, 15, 17, 18).

## Round 4: adding Roboflow crops (no gain, weights unchanged)

Source: "Number Platers and Charaters" v1 on Roboflow Universe (CC BY 4.0), which has plate and
character boxes. The zip holds 3,968 images, but they are augmented copies of 1,790 photos, about
1,200 have no character labels, and many plates are cut off at the image edge or have the year
left unlabelled. Plate text was rebuilt from the character boxes, giving 288 candidate crops; all
were checked by eye, 101 were dropped and 19 labels corrected. That left 187 crops of 85 plates,
30 with a year (`data/roboflow_clean/labels.tsv`). "Pk Number Plates" was not used: it marks the
plate only, with no characters.

Same training as round 3 plus these crops (1,100 train, 189 val), same test set:

| | Round 3 (two runs) | Round 4 |
|---|---|---|
| Hand-labelled: full text right (127) | 105, 103 | 100 |
| Hand-labelled: letters and serial right | 115, 115 | 114 |
| Hand-labelled: full text right, plates with a year (75) | 59, 58 | 54 |
| Camera crops: full text right (74) | 61, 61 | 61 |

Per plate: 37 of 52 hand-labelled and 8 of 18 camera plates have every crop right. Round 4 is not
better, and a few crops worse on years, which is at the edge of run-to-run noise (one run only).
The shipped weights are still the round-3 model. The remaining errors are the same ones (07/08
Punjab years, single letters on blurry camera crops), and this data has little of either.

Notes on rounds 1 and 2:

- Nearly doubling the training crops did not move the result. The extra crops are mostly repeat
  photos of plates already in training, so they add little that is new.
- Of the 24 misses of the 406-crop model, 15 have the right letters and serial but the wrong year.
  Eleven of those are three 2007/2008 plates photographed several times (08 read as 00, 02 or 09).
- The labels were made by one person with the old model's guess visible under each crop, and were
  not double-checked. Many held-out crops are repeat photos of the same plate, so the 127 crops
  are really 52 independent plates.
- The year is written without a separator (`LEB133766`), so a short number such as `MNA1754` can
  be read as year 17 serial 54 or as serial 1754. The registry lookup has to try both.
- All crops come from two datasets of mostly Punjab plates.


## Check on a source the reader has never seen

The 187 Roboflow crops (85 plates, none of them in the hand-labelled set) were never used to train
the shipped reader, so they are a test on a new source. They are small (about 190 x 96 pixels),
taken from images stretched to 640 x 640, and many carry Roboflow's rotation, blur and
salt-and-pepper noise.

| | Off the shelf | Fine-tuned (shipped) |
|---|---|---|
| Full text right (187) | 118 (63%) | 111 (59%) |
| Letters and serial right | 135 (72%) | 121 (65%) |
| Full text right, plates with a year (30) | 0 | 4 |

- On this source the fine-tuned reader is no better than the off-the-shelf one, and the year is
  almost never read. The gains on the other two test sets come from plates that look like the
  training data; they do not carry over to low-resolution, noisy crops from elsewhere.
- The confidence gate does its job: of the 103 reads that pass it (weakest character at 0.80 or
  more), 96 are right (93%). At 0.95, 76 of 79 are right.

## End-to-end run

`scripts/demo.py` ran the three models on 70 photos from the Roboflow set's validation and test
folders: a vehicle box on 39 (the rest are plate close-ups), a plate on 47, and 30 plate reads
passed the confidence gate. These photos are the same kind as the detector's training data and
some may be in it, so this is a demonstration, not a test.

`scripts/demo_decision.py` ran the whole pipeline, including the registry lookup and the decision,
on one of those photos (a black Honda Civic, plate read as LZW-8870 at 1.00) against mock
registry rows:

| Mock registration for LZW-8870 | Decision | Reason given |
|---|---|---|
| Honda Civic | Issue | registered Honda Civic is plausible (p=0.86) |
| Toyota Hiace | Hold | image shows Honda Civic, a different kind of vehicle from the registered Toyota Hiace |
| Suzuki Mehran | Review | image shows Honda Civic but plate is registered to Suzuki Mehran |
| Toyota Corolla | Issue | Civic and Corolla are a known look-alike pair for the classifier, so the check is inconclusive |
| No such plate, but LZW-8878 is a Honda Civic | Review | plate is not in the registry; similar registered plate matching this vehicle: LZW-8878 |

This is one photo. The decision step has not been measured on a labelled set of real images.
