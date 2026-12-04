# ml_internship_test_task

A small vehicle detector built from four drone clips: frame extraction, model-assisted annotation, manual correction, training and held-out evaluation. The delivered architecture has **434,183 parameters**. The final result is weak; the experiments and limitations are reported below.

## Data

Training sources: Pexels [A/8968356](https://www.pexels.com/video/8968356/), [B/5382494](https://www.pexels.com/video/5382494/), [C/8457857](https://www.pexels.com/video/8457857/) and [D/3405804](https://www.pexels.com/video/3405804/). A/B/D form train (**78 images / 1,487 boxes**), C is internal validation (**20 / 535**). Splits follow videos, not random neighboring frames. No ready-made aerial dataset was used.

Main eval: [13722965](https://www.pexels.com/video/13722965/) (**26 reviewed frames / 63 boxes**). Additional eval: [14307693](https://www.pexels.com/video/14307693/) (**20 / 313**), added for estimated far-band coverage. The task specified eval 32179597: **TODO: explain the actual reason for replacement.**

Frame extraction preserves original dimensions (JPEG quality 95), at requested intervals of 0.9 s for train and 0.8 s for validation. The reviewed export retains 98 of 107 extracted images; why nine were omitted has not been established.

Reviewed Roboflow versions: [train/validation v1](https://app.roboflow.com/kalumbia-pictures-present/vehicle-aerial-detection-e3pmt/1) and [eval v2](https://app.roboflow.com/kalumbia-pictures-present/vehicle-aerial-detection-eval/2). Export train/validation as YOLOv11 ZIP without new preprocessing or augmentation. These workspace links may require Roboflow access; provide a downloadable export if the reviewer cannot access them. Large datasets are excluded from Git; small reviewed eval annotations remain in `data/eval/`.

## Annotation examples

TODO: Add my comparison of the annotation models and describe the manual review.

| YOLO11m on the same frame | YOLO26m on the same frame |
|---|---|
| TODO: insert YOLO11m example image | TODO: insert YOLO26m example image |

<!-- Replace the TODO cells with Markdown images, for example: ![YOLO11m](path/to/image.jpg). -->

## Detector and experiments

The detector retains the YOLO11n topology, with width reduced from **0.25 to 0.075**, depth 0.50 and one output class. This is architecture scaling with **random initialization**, not pruning pretrained weights. There is no quantization. The full unfused model has 434,183 parameters, below the strict 500,000 limit; this limit does not apply to the annotation model.

Full frames are letterboxed for input size **1280**. Training uses GTX 1660 Ti, FP32, batch/nbs 2, AdamW, initial LR 0.001, cosine schedule, seed 42, up to 100 epochs and early-stopping patience 20. The best checkpoint is selected by internal validation mAP@0.5:0.95.

Augmentation: horizontal flip p=0.5, rotation +/-10 degrees, HSV gains 0.01/0.2/0.2, translation 0.03 and scale gain 0.1. Vertical flip, mosaic and mixup are disabled. Transformations are generated in memory; validation and eval are not augmented.

| Trial | Train / validation sources | Epochs / best | Common-C mAP@0.5 | Common-C mAP@0.5:0.95 |
|---|---|---:|---:|---:|
| 1: no augmentation | A/B/D / C | 31 / 11 | 1.46% | 0.39% |
| **2: augmentation** | **A/B/D / C** | **46 / 26** | **12.09%** | **2.86%** |
| 3: two validation clips | B/D / A/C | 26 / 6 | 0.48% | 0.08% |

Trial 3 reuses the labels: B/D train has 58 images / 846 boxes, A/C validation 40 / 1,176. Its checkpoint was selected on A+C, then checked on common C. Training volume and checkpoint selection both change, so this does not isolate a single factor.

**Trial 2 was selected before final eval using internal validation.** Prediction confidence is fixed at 0.1 from prior internal validation. The final eval was not used to retune the checkpoint, confidence or training duration. Selection and checkpoint hashes are recorded in [the evaluation protocol](results/eval_protocol.json).

## Held-out evaluation

Evaluation uses only the **46 reviewed frames**, matched to original video frame indices. Missing frames are not treated as empty. Near sampling is irregular; the additional clip has a 14/30 s sampling step. Counts represent boxes across frames, not unique vehicles.

Distance uses original-pixel box sizes, **assumed car length 4.5 m and horizontal FOV 60 degrees**: `f_px = width/(2*tan(HFOV/2))`, depth `= f_px*4.5/longer_bbox_side`, with a box-center offset correction for slant range. Camera calibration/crop/zoom are unknown; square pixels, centered principal point and negligible distortion/foreshortening are assumed. Pose and vehicle size add uncertainty.

Bands are assigned per box, not per video: **109 GT boxes at 0-200 m, 100 at 200-400 m, 167 beyond 400 m**. Out-of-band GT participates in matching before exclusion. These are approximate distances: HFOV 45/75 degrees gives 45/144 far-band GT boxes.

| Metric: selected trial 2 | 0-200 m | 200-400 m |
|---|---:|---:|
| TP / FP / FN | 12 / 214 / 97 | 9 / 30 / 91 |
| Detection rate: TP / (TP + FN) | **11.01%** | **9.00%** |
| Precision: TP / (TP + FP) | **5.31%** | **23.08%** |
| False alarms/min, task formula | **279.13** | **39.13** |
| Time to first detection, seconds | **0.23** | **0.47** |

Matching is one-to-one at IoU >=0.5. TP/FN bands use GT geometry; unmatched FP bands use predicted-box geometry.

False alarms follow the PDF: `FP*60/N_evaluated_frames`, N=46 per band. This is per 60 inspected frames, **not per minute of continuous 30 FPS footage**.

TTFD is the median delay from first reviewed GT presence to first correct vehicle detection per clip/band, not per-object tracking. Selected-model detections cover 2/2 near and 1/1 far clip/band pairs. Sampling limits timing accuracy; never-detected pairs are reported separately in JSON.

Trial 3 found 1/109 near and 0/100 far GT boxes; see [comparison](results/eval_comparison.json). Bonus held-out mAP was not computed; validation AP is not eval AP.

Artifacts: [CSV](results/eval_metrics.csv), [full report](results/eval_metrics.json), [six examples](results/eval_samples/), [near video](results/eval_near_sampled.avi), [additional-clip video](results/eval_far_sampled.avi). GT is green/left, predictions orange/right. Examples are first/middle/last evaluated frames per clip. Videos show reviewed samples at 5 FPS with source timestamps, not continuous real-time inference.

> TODO: Insert a representative eval image with ground truth and predictions, and add my caption.

## Run

Python 3.11; dependencies pin PyTorch CUDA 12.6 and Ultralytics. Commands below run from the project root on Windows. Download source MP4s to `data/videos/`, retaining their ID-prefixed filenames.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\Activate.ps1
python -m src.utils.check_environment
```

To reproduce the selected training trial, download the exact reviewed ZIP named below to the project root. Import into a fresh `data/dataset_v1`; existing data and run outputs are not overwritten.

```powershell
python -m src.prepare_dataset --archive vehicle-aerial-detection.v1i.yolov11.zip
python -m src.model.train --name reproduced_training
python -m src.model.validate --weights runs/reproduced_training/weights/best.pt --name reproduced_validation
```

The selected checkpoint and its required metadata are included at:

```text
runs/trial_02_aug/run_info.json
runs/trial_02_aug/weights/best.pt
```

The scripts read the run metadata two directories above the checkpoint. The selected checkpoint SHA256 is `bb534c5b71b261031fe4bc95d713a4710c47f123383929e228d829991d08b235`.

Retraining uses a separate run name so the included selected checkpoint stays unchanged. Experiment records are in [results/training](results/training/), including a [summary](results/training/summary.json); other local runs are excluded from Git.

```powershell
python -m src.model.evaluate --check
python -m src.model.evaluate --weights runs/trial_02_aug/weights/best.pt --output-dir runs/reproduced_eval --save-visuals
```

The end-to-end entry point starts **after human review**: reviewed ZIP + eval GT + videos -> import, train, validate, predict main video, evaluate both clips. Default mode checks prerequisites and prints commands:

```powershell
python -m src.end_to_end_pipeline --archive vehicle-aerial-detection.v1i.yolov11.zip --name demo_01
```

Add `--run` for a one-epoch execution demo, or `--epochs 100 --run` for full training. A demo does not establish model quality.

Verified locally with `--name end_to_end_check_01 --run`: exit code 0, one training epoch, internal validation, a readable 918-frame prediction video and both-band evaluation on 46 reviewed frames. The existing reviewed dataset was validated and reused, so ZIP import was skipped in this check. Outputs are marked `demo_only`; the selected final weights and reported results are unchanged.

## Results discussion

TODO: Add my explanation of the results and observations from the experiments.

## Completed work

TODO: Summarize what I implemented and checked.

## Deferred work and possible improvements

TODO: Describe what I did not implement and what I would try next.

## AI assistance

AI assistance was used for coding, debugging, experiment setup and analysis.
