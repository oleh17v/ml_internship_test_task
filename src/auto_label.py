"""Generate initial YOLO vehicle labels for manual review.

Uses one configured detector and a model-independent output directory.
One process per output directory. Completed TXT files are never overwritten.
Keep input images unchanged when resuming; use a new output for another dataset.
"""

import argparse
import hashlib
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
import ultralytics
import yaml
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
EXTENSIONS = {".jpg", ".jpeg", ".png"}
SPLITS = ("train", "val", "test", "eval")


def project_path(value):
    path = Path(value)
    return (path if path.is_absolute() else ROOT / path).resolve()


def load_config(path, splits=None, output_dir=None):
    """Validate settings before downloading weights or creating outputs."""
    config = yaml.safe_load(project_path(path).read_text(encoding="utf-8"))
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping")
    required = ("model", "images_dir", "output_dir", "source_classes", "imgsz",
                "confidence", "iou", "max_det")
    for key in required:
        if key not in config:
            raise ValueError(f"Missing configuration setting: {key}")
    for key in ("imgsz", "max_det"):
        if type(config[key]) is not int or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    for key in ("confidence", "iou"):
        value = config[key]
        if type(value) not in (float, int) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"{key} must be a number between 0 and 1")
    classes = config["source_classes"]
    if not isinstance(classes, list) or not classes or not all(isinstance(c, str) for c in classes):
        raise ValueError("source_classes must be a non-empty list of class names")
    config["splits"] = splits or config.get("splits", ["train", "val"])
    if not isinstance(config["splits"], list) or not config["splits"] or any(s not in SPLITS for s in config["splits"]):
        raise ValueError(f"splits must contain names from {SPLITS}")
    config["splits"] = list(dict.fromkeys(config["splits"]))
    for key in ("model", "images_dir", "output_dir"):
        value = output_dir if key == "output_dir" and output_dir else config[key]
        config[key] = project_path(value)
    for protected in (config["images_dir"], ROOT / "data/dataset", ROOT / "data/dataset_v1"):
        output = config["output_dir"]
        if output == protected or protected in output.parents:
            raise ValueError("Initial labels must be outside image/reviewed-dataset directories")
    if type(config.get("save_previews", True)) is not bool:
        raise ValueError("save_previews must be true or false")
    return config


def find_images(config, limit=None):
    """Keep the split and source name; optionally sample evenly per video."""
    if limit is not None and limit < 1:
        raise ValueError("--limit-per-video must be positive")
    selected = []
    for split in config["splits"]:
        folder = config["images_dir"] / split
        if not folder.is_dir():
            raise ValueError(f"Missing image directory: {folder}")
        images = sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS)
        if len({p.stem.casefold() for p in images}) != len(images):
            raise ValueError(f"Images would share a label filename in {folder}")
        if limit:
            groups = {}
            for path in images:
                groups.setdefault(path.stem.split("_t")[0], []).append(path)
            images = []
            for group in groups.values():
                count = min(limit, len(group))
                indices = np.linspace(0, len(group)-1, count).round().astype(int)
                if count == 1:
                    indices = [len(group)//2]
                images.extend(group[i] for i in indices)
        selected.extend((split, path) for path in images)
    if not selected:
        raise ValueError("No images found")
    return selected


def write_atomic(path, content, overwrite=False):
    """Only publish a complete file; unfinished .tmp files can be retried."""
    if path.exists() and not overwrite:
        raise FileExistsError(f"Will not overwrite: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_bytes(content)
    for attempt in range(6):
        try:
            if path.exists() and not overwrite:
                raise FileExistsError(f"Will not overwrite: {path}")
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.1 * (attempt+1))


def prepare_run(config, device):
    """Keep a small provenance record, not a second copy of every box."""
    with config["model"].open("rb") as file:
        weights_hash = hashlib.file_digest(file, "sha256").hexdigest()
    settings = {key: config[key] for key in ("source_classes", "imgsz", "confidence", "iou", "max_det")}
    settings.update(model=str(config["model"]), weights_sha256=weights_hash,
                    images_dir=str(config["images_dir"]), target_class="vehicle", precision="fp32")
    output = config["output_dir"]
    journal = output / "run_info.json"
    if (output / "manifest.json").exists():
        raise ValueError("Legacy manifest found. Preserve it and choose a new --output-dir")
    if journal.exists():
        info = json.loads(journal.read_text(encoding="utf-8"))
        if info.get("settings") != settings:
            raise ValueError("Model/data settings changed; choose a new --output-dir")
    else:
        if output.exists() and any(output.glob("*/*.txt")):
            raise ValueError("Labels exist without run_info.json; choose a new --output-dir")
        info = {"created_utc": datetime.now(timezone.utc).isoformat(), "settings": settings}
    info["runtime"] = {"device": str(device), "torch": str(torch.__version__),
                       "ultralytics": ultralytics.__version__}
    write_atomic(journal, json.dumps(info, indent=2).encode(), overwrite=True)
    return info


def count_labels(text):
    """Reject malformed completed labels instead of silently treating them as done."""
    lines = text.splitlines()
    for line in lines:
        fields = line.split()
        if len(fields) != 5:
            raise ValueError("Expected five YOLO fields per box")
        cls, x, y, w, h = map(float, fields)
        if not all(math.isfinite(v) for v in (cls, x, y, w, h)) or cls != 0 or w <= 0 or h <= 0:
            raise ValueError("Invalid vehicle box")
        if min(x-w/2, y-h/2) < -1e-6 or max(x+w/2, y+h/2) > 1+1e-6:
            raise ValueError("Box coordinates outside image")
    return len(lines)


def annotate_image(model, path, config, class_ids, device):
    frame = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"Cannot decode image: {path}")
    return model.predict(frame, imgsz=config["imgsz"], conf=config["confidence"],
                         iou=config["iou"], classes=class_ids, agnostic_nms=True,
                         max_det=config["max_det"], device=device, quantize=None,
                         batch=1, augment=False, save=False, verbose=False)[0]


def save_labels(result, path):
    rows = ["0 " + " ".join(f"{v:.8f}" for v in box) for box in result.boxes.xywhn.cpu().tolist()]
    # An empty file is a completed prediction with zero objects, not a missing label.
    text = "\n".join(rows) + ("\n" if rows else "")
    count_labels(text)
    write_atomic(path, text.encode())
    return len(rows)


def save_preview(result, path):
    boxes = result.boxes.data.clone()
    boxes[:, -1] = 0
    result.update(boxes=boxes)
    result.names = {0: "vehicle"}
    ok, encoded = cv2.imencode(".jpg", result.plot(line_width=1), [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError(f"Cannot encode preview: {path}")
    write_atomic(path, encoded.tobytes())


def annotate_images(model, images, config, class_ids, device):
    summary = {"saved": 0, "skipped": 0, "new_boxes": 0, "errors": []}
    for index, (split, image) in enumerate(images, 1):
        label = config["output_dir"] / split / f"{image.stem}.txt"
        try:
            if label.exists():
                count_labels(label.read_text(encoding="utf-8"))
                summary["skipped"] += 1
                continue
            result = annotate_image(model, image, config, class_ids, device)
        except (ValueError, OSError) as error:
            summary["errors"].append({"image": str(image), "message": str(error)})
            print(f"ERROR {image.name}: {error}", flush=True)
            continue
        # GPU and label-write failures stop the run; previous TXT files stay usable.
        count = save_labels(result, label)
        summary["saved"] += 1
        summary["new_boxes"] += count
        if config.get("save_previews", True):
            try:
                save_preview(result, config["output_dir"] / "previews" / split / f"{image.stem}.jpg")
            except (OSError, RuntimeError) as error:
                summary["errors"].append({"image": str(image), "message": f"Label saved; preview failed: {error}"})
        print(f"[{index}/{len(images)}] {split}/{image.name}: {count} boxes", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=ROOT / "configs/annotation.yaml")
    parser.add_argument("--splits", nargs="+", choices=SPLITS)
    parser.add_argument("--limit-per-video", type=int)
    parser.add_argument("--output-dir", help="Override the label output directory")
    args = parser.parse_args()
    config = load_config(args.config, args.splits, args.output_dir)
    images = find_images(config, args.limit_per_video)
    device = config.get("device", "auto")
    if device == "auto":
        device = 0 if torch.cuda.is_available() else "cpu"
    model = YOLO(str(config["model"]))
    if model.task != "detect":
        raise ValueError("A detection checkpoint is required")
    names = {name: index for index, name in model.names.items()}
    missing = set(config["source_classes"]) - names.keys()
    if missing:
        raise ValueError(f"Classes not present in checkpoint: {sorted(missing)}")
    class_ids = [names[name] for name in config["source_classes"]]
    info = prepare_run(config, device)
    summary = annotate_images(model, images, config, class_ids, device)
    info["last_run"] = summary
    write_atomic(config["output_dir"] / "run_info.json", json.dumps(info, indent=2).encode(), overwrite=True)
    print(json.dumps(summary, indent=2))
    print(f"Output: {config['output_dir']}. Review all labels manually, including empty files.")
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
