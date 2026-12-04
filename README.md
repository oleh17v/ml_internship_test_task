# ML Engineer — CV test task

A compact vehicle detector with a pipeline for frame extraction, model-assisted labelling, manual correction, training and held-out evaluation.

## Data

Training footage comes from Pexels [A/8968356](https://www.pexels.com/video/8968356/), [B/5382494](https://www.pexels.com/video/5382494/), [C/8457857](https://www.pexels.com/video/8457857/) and [D/3405804](https://www.pexels.com/video/3405804/). A/B/D are used for training and C for internal validation; neighboring frames from one video are kept in the same split. No ready-made aerial dataset was used.

Frames were extracted at requested intervals of **0.9 s for training** and **0.8 s for validation**, rounded to integer frame steps and saved at original resolution as JPEGs (quality 95). This produced **85 train and 22 validation images**; the reviewed export used in the experiments contains **78 train and 20 validation images**.

I sampled spaced frames to reduce near-duplicates of the same vehicles and backgrounds. Denser sampling can add examples, but not equivalent scene diversity. **Whole-video separation** prevents neighboring frames from leaking between train and validation.

The main eval clip from the task PDF, [32179597](https://www.pexels.com/video/32179597/), follows a car from an almost fixed altitude with a downward-looking camera, so it provides no far-range vehicles. An additional highway clip, [33679220](https://www.pexels.com/video/aerial-view-of-remote-american-highway-stretch-33679220/), was selected for distant vehicles and estimated **200-400 m** coverage under the assumptions below. Evaluation uses **26 reviewed frames from the main clip and 20 from the additional clip**.

## Labelling

COCO-pretrained **YOLO11m** missed many small, distant vehicles. **YOLO26m** handled these examples better, although I still removed false labels on buildings, wheels and other objects.

I often added roughly **10-15 boxes per image in A**, **4-8 in other training clips**, and **up to 10 on difficult far-eval frames**, especially in shadow. These are recollections; [correction estimates](results/annotation_correction_estimates.json) provide a separate initial-vs-reviewed comparison. I removed motorcycle labels because they appeared only in D; this untested simplification limits `vehicle` coverage.

Initial proposals on identical frames: **A at 0 s** and **D at 12.61 s**; both labelers use input 1280 and confidence 0.2.

| YOLO11m | YOLO26m |
|---|---|
| <img src="results/annotation_examples/train_a_yolo11m.jpg" width="360" alt="YOLO11m proposals on train A at 0 seconds"> | <img src="results/annotation_examples/train_a_yolo26m.jpg" width="360" alt="YOLO26m proposals on the same train A frame"> |
| <img src="results/annotation_examples/train_d_yolo11m.jpg" width="360" alt="YOLO11m proposals on train D at 12.61 seconds"> | <img src="results/annotation_examples/train_d_yolo26m.jpg" width="360" alt="YOLO26m proposals on the same train D frame"> |

Reviewed datasets: [Roboflow train/validation v1](https://app.roboflow.com/kalumbia-pictures-present/vehicle-aerial-detection-e3pmt/1) and [eval v2](https://app.roboflow.com/kalumbia-pictures-present/vehicle-aerial-detection-eval/2). Export training data as YOLOv11 ZIP without extra preprocessing or augmentation. Workspace access may be required. Large datasets are excluded from Git; eval annotations are in `data/eval/`.

## Detector and experiments

The detector uses YOLO11n topology with width reduced **0.25 -> 0.075**, depth 0.50 and one `vehicle` class: **434,183 parameters**. It uses random initialization, with no pretrained-weight pruning or quantization; the annotation models are outside the detector size limit.

I compared three training setups using the same reviewed labels:

1. **Baseline:** original full-frame images without random augmentation; A/B/D for training, C for validation.
2. **Augmented dataset:** the same split with horizontal flip (p=0.5), rotation (+/-10 degrees), HSV gains (0.01/0.2/0.2), translation (0.03) and scale gain (0.1). Transformations are generated during training; no additional image files are saved.
3. **Additional validation clip:** move A into validation alongside C, then train on B/D with the same augmentation as trial 2; reuse existing frames and labels.

All runs letterbox full frames to **1280**, train for up to **100 epochs with patience 20**, and select checkpoints by internal validation mAP@0.5:0.95. See [training settings](configs/train_yolo11.yaml). Validation/eval augmentation, vertical flip, mosaic and mixup are disabled.

| Trial | Train / validation sources | Epochs / best | Common-C mAP@0.5 | Common-C mAP@0.5:0.95 |
|---|---|---:|---:|---:|
| 1: no augmentation | A/B/D / C | 31 / 11 | 1.46% | 0.39% |
| **2: augmentation** | **A/B/D / C** | **46 / 26** | **12.09%** | **2.86%** |
| 3: two validation clips | B/D / A/C | 26 / 6 | 0.48% | 0.08% |

Trial 3 reuses the labels: 58 B/D train images and 40 A/C validation images, with checkpoint selection on A+C and a separate common-C check; both training volume and selection data change.

**Trial 2 and confidence 0.1 were selected using internal validation before final eval**, with no subsequent eval-based retuning. See the [selection protocol and checkpoint hashes](results/eval_protocol.json).

## Held-out evaluation

Evaluation uses **46 reviewed frames** at original frame indices. Main-clip sampling is irregular; the additional clip uses a 14/30 s step. Missing frames are excluded, not treated as empty. Counts are frame-level boxes, not unique vehicles.

Distance uses original-pixel box sizes, **assumed car length 4.5 m and horizontal FOV 60 degrees**: `f_px = width/(2*tan(HFOV/2))`, depth `= f_px*4.5/longer_bbox_side`, with a box-center offset correction for slant range. Camera calibration/crop/zoom are unknown; square pixels, centered principal point and negligible distortion/foreshortening are assumed. Pose and vehicle size add uncertainty.

Each box receives its own band: **109 GT at 0-200 m, 100 at 200-400 m; 167 beyond 400 m are excluded after matching**. Band assignments depend on the geometry assumptions.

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

Trial 3 found 1/109 near and 0/100 far GT; see [comparison](results/eval_comparison.json). Bonus eval mAP was not computed; the AP values above are validation-only.

Artifacts: [CSV](results/eval_metrics.csv), [full report](results/eval_metrics.json), [all six examples](results/eval_samples/), [main video](results/eval_near_sampled.avi), [additional video](results/eval_far_sampled.avi). Videos play reviewed samples at 5 FPS with source timestamps, not continuous real-time inference.

Examples below show GT on the left (green) and predictions on the right (orange). The additional-clip frame illustrates more visible detections; aggregate metrics use all 46 reviewed frames.

| Main clip, t = 17.000 s | Additional clip, t = 8.867 s |
|---|---|
| <img src="results/eval_samples/eval_near_middle.jpg" width="360" alt="Main eval frame: ground truth on the left and predictions on the right"> | <img src="results/eval_samples/eval_far_last.jpg" width="360" alt="Additional eval frame: ground truth on the left and predictions on the right"> |
| Fragmented boxes on cars and false detections on roadside structures. | Some cars are boxed; distant vehicles and the truck are still missed. |

## Run

Use Python 3.11. From the project root on Windows:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\Activate.ps1
```

Place the reviewed ZIP in the project root and videos in `data/videos/`, preserving filenames from `configs/eval.yaml` (Pexels page IDs differ from asset filenames). End-to-end starts **after manual review**, then imports, trains, validates, predicts video and evaluates:

```powershell
python -m src.end_to_end_pipeline --archive vehicle-aerial-detection.v1i.yolov11.zip --name demo_01 --run
```

This runs a one-epoch demo; omit `--run` for preflight, or add `--epochs 100` for full training. Existing outputs are not overwritten. The [local demo check](results/training/pipeline_check.json) passed using the existing dataset; demo outputs do not replace the final model.

To evaluate the included [checkpoint](runs/trial_02_aug/weights/best.pt) and [required metadata](runs/trial_02_aug/run_info.json) without retraining:

```powershell
python -m src.model.evaluate --weights runs/trial_02_aug/weights/best.pt --output-dir runs/reproduced_eval --save-visuals
```

Full experiment records: [results/training](results/training/).

## Why the results look like this

For me, the first priority was to build a working pipeline for dataset preparation, training and testing, then adjust it through experiments. I spaced the frames to avoid near-duplicates, but they still shared the same road layouts, backgrounds and viewpoints. In some clips, mostly the vehicle positions changed. There were only four source videos to split, and the first two runs trained on three of them.

Augmentation raised common-C validation mAP@0.5 from **1.46% to 12.09%**, but the selected model still missed most vehicles on independent eval clips. The narrowed detector was trained from scratch on just 78 images, and distant cars occupy few pixels after resizing full frames. These are plausible contributors; I did not isolate their effects or establish overfitting. Moving A into validation did not help in this experiment and reduced training coverage.

## What I would try next

Beyond this fixed four-clip setup, I would start with more independent training videos and varied viewpoints. Within the supplied data, I would test overlapping tiles during both training and inference, merging predictions back into full-frame coordinates, to give small vehicles more pixels.

I would also compare a compact pretrained candidate under 500k parameters, such as [YOLO-Fastest 1.1](https://github.com/dog-qiuqiu/YOLO-Fastest#evaluating-indicatorbenchmark), reported at 0.35M, checking the final model count after adaptation. I did not complete these comparisons: more than a third of my time went into preparing the dataset.

These experiments could help, but they would still share the same limited scene diversity. I cannot claim how much they would improve the result without testing them.

So, this is how the task turned out. Thanks for your attention. And yes, I used AI )
