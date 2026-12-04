# ML Engineer — CV test task

A small vehicle detector built from four drone clips: frame extraction, model-assisted annotation, manual correction, training and held-out evaluation. The delivered architecture has **434,183 parameters**. The final result is weak; the experiments and limitations are reported below.

## Data

Training footage comes from Pexels [A/8968356](https://www.pexels.com/video/8968356/), [B/5382494](https://www.pexels.com/video/5382494/), [C/8457857](https://www.pexels.com/video/8457857/) and [D/3405804](https://www.pexels.com/video/3405804/). A/B/D are used for training and C for internal validation; neighboring frames from one video are kept in the same split. No ready-made aerial dataset was used.

Frames were extracted at requested intervals of **0.9 s for training** and **0.8 s for validation**, rounded to integer frame steps and saved at original resolution as JPEGs (quality 95). This produced **85 train and 22 validation images**; the reviewed export used in the experiments contains **78 train and 20 validation images**.

The clips contain highly correlated frames, and in near-static views most changes come from vehicle motion. I used spaced frames to capture changes in vehicle positions while reducing near-duplicates and repeated views of the same backgrounds. Denser sampling could add useful examples, but would not provide equivalent scene diversity. **Whole-video separation** keeps neighboring frames within one split and prevents them from leaking between train and validation.

The main eval clip from the task PDF, [32179597](https://www.pexels.com/video/32179597/), follows a car from an almost fixed altitude with a downward-looking camera, so it provides no far-range vehicles. An additional highway clip, [33679220](https://www.pexels.com/video/aerial-view-of-remote-american-highway-stretch-33679220/), was selected for distant vehicles and estimated **200-400 m** coverage under the assumptions below. Evaluation uses **26 reviewed frames from the main clip and 20 from the additional clip**.

## Labelling

I first tried COCO-pretrained **YOLO11m**, but it missed many vehicles, particularly small, distant ones. **YOLO26m** handled these examples better and reduced manual work, although it sometimes labeled buildings, wheels and other non-vehicle objects, which I removed.

Manual corrections were still necessary: I often added roughly **10-15 boxes per image in A** and **4-8 in the other training clips**. These are approximate recollections, not a recorded edit total; an initial-vs-reviewed comparison is in [correction estimates](results/annotation_correction_estimates.json). Motorcycles appeared only in D, so I removed their labels out of concern about this imbalance; this was an untested simplification and limits the coverage of the `vehicle` class.

Eval proposals were also reviewed manually. On the additional clip, the model still missed distant vehicles, especially in shadow; difficult frames needed **up to about 10 added boxes**.

The two examples below show initial model proposals on the same frames: **A at 0 s** and **D at 12.61 s**, respectively. Both labelers used input size 1280 and confidence 0.2.

| YOLO11m | YOLO26m |
|---|---|
| <img src="results/annotation_examples/train_a_yolo11m.jpg" width="360" alt="YOLO11m proposals on train A at 0 seconds"> | <img src="results/annotation_examples/train_a_yolo26m.jpg" width="360" alt="YOLO26m proposals on the same train A frame"> |
| <img src="results/annotation_examples/train_d_yolo11m.jpg" width="360" alt="YOLO11m proposals on train D at 12.61 seconds"> | <img src="results/annotation_examples/train_d_yolo26m.jpg" width="360" alt="YOLO26m proposals on the same train D frame"> |

Reviewed datasets: [Roboflow train/validation v1](https://app.roboflow.com/kalumbia-pictures-present/vehicle-aerial-detection-e3pmt/1) and [Roboflow eval v2](https://app.roboflow.com/kalumbia-pictures-present/vehicle-aerial-detection-eval/2). Export train/validation as YOLOv11 ZIP without additional preprocessing or augmentation. These workspace links may require access; a downloadable export can be shared if needed. Large datasets are excluded from Git; reviewed eval annotations remain in `data/eval/`.

## Detector and experiments

The detector uses YOLO11n topology with width reduced **0.25 -> 0.075**, depth 0.50 and one `vehicle` class: **434,183 parameters**. It uses random initialization, with no pretrained-weight pruning or quantization; the annotation models are outside the detector size limit.

I compared three training setups using the same reviewed labels:

1. **Baseline:** original full-frame images without random augmentation; A/B/D for training, C for validation.
2. **Augmented dataset:** the same split with horizontal flip (p=0.5), rotation (+/-10 degrees), HSV gains (0.01/0.2/0.2), translation (0.03) and scale gain (0.1). Transformations are generated during training; no additional image files are saved.
3. **Additional validation clip:** move A into validation alongside C, then train on B/D with the same augmentation as trial 2; reuse existing frames and labels.

All runs use full frames letterboxed to **1280**, GTX 1660 Ti, FP32, batch/nbs 2, AdamW, LR 0.001 with cosine decay, seed 42, up to 100 epochs and patience 20. Best checkpoints use internal validation mAP@0.5:0.95. Validation and eval are never augmented; vertical flip, mosaic and mixup are disabled.

| Trial | Train / validation sources | Epochs / best | Common-C mAP@0.5 | Common-C mAP@0.5:0.95 |
|---|---|---:|---:|---:|
| 1: no augmentation | A/B/D / C | 31 / 11 | 1.46% | 0.39% |
| **2: augmentation** | **A/B/D / C** | **46 / 26** | **12.09%** | **2.86%** |
| 3: two validation clips | B/D / A/C | 26 / 6 | 0.48% | 0.08% |

Trial 3 reuses the labels: 58 B/D train images and 40 A/C validation images, with checkpoint selection on A+C and a separate common-C check; both training volume and selection data change.

**Trial 2 and confidence 0.1 were selected using internal validation before final eval**, with no subsequent eval-based retuning. See the [selection protocol and checkpoint hashes](results/eval_protocol.json).

## Held-out evaluation

Evaluation uses only the **46 reviewed frames**, matched to original video frame indices. Missing frames are not treated as empty. Near sampling is irregular; the additional clip has a 14/30 s sampling step. Counts represent boxes across frames, not unique vehicles.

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

Artifacts: [CSV](results/eval_metrics.csv), [full report](results/eval_metrics.json), [six examples](results/eval_samples/), [near video](results/eval_near_sampled.avi), [additional-clip video](results/eval_far_sampled.avi). GT is green/left, predictions orange/right. Examples are first/middle/last evaluated frames per clip. Videos show reviewed samples at 5 FPS with source timestamps, not continuous real-time inference.

The middle reviewed frame from each eval clip is shown below; each image contains GT on the left (green) and predictions on the right (orange).

| Main clip, t = 17.000 s | Additional clip, t = 4.667 s |
|---|---|
| <img src="results/eval_samples/eval_near_middle.jpg" width="360" alt="Main eval frame: ground truth on the left and predictions on the right"> | <img src="results/eval_samples/eval_far_middle.jpg" width="360" alt="Additional eval frame: ground truth on the left and predictions on the right"> |
| Fragmented boxes on cars and false detections on roadside structures. | Most vehicles, including the distant ones, have no corresponding prediction. |

## Run

Use Python 3.11; the requirements pin CUDA 12.6 PyTorch wheels. Run from the project root on Windows:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\Activate.ps1
python -m src.utils.check_environment
```

Place the MP4s in `data/videos/`, preserving the filenames expected by `configs/eval.yaml`, and the reviewed training ZIP in the project root. Pexels page IDs differ from the downloaded asset filenames. Import into a fresh dataset directory; existing outputs are not overwritten.

```powershell
python -m src.prepare_dataset --archive vehicle-aerial-detection.v1i.yolov11.zip
python -m src.model.train --name reproduced_training
python -m src.model.validate --weights runs/reproduced_training/weights/best.pt --name reproduced_validation
```

The selected [checkpoint](runs/trial_02_aug/weights/best.pt) and its required [run metadata](runs/trial_02_aug/run_info.json) are included. Experiment records are in [results/training](results/training/).

```powershell
python -m src.model.evaluate --check
python -m src.model.evaluate --weights runs/trial_02_aug/weights/best.pt --output-dir runs/reproduced_eval --save-visuals
```

End-to-end starts after manual review: reviewed ZIP + eval GT + videos -> import, train, validate, predict video, evaluate. The default command only checks prerequisites; add `--run` for a one-epoch demo or `--epochs 100 --run` for full training.

```powershell
python -m src.end_to_end_pipeline --archive vehicle-aerial-detection.v1i.yolov11.zip --name demo_01
```

The [local one-epoch check](results/training/pipeline_check.json) completed successfully, including video prediction and both-band eval; it reused the existing dataset and marked outputs `demo_only`, leaving the final model unchanged.
