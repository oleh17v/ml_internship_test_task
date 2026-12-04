"""Measure native YOLO weights on their declared internal validation, never held-out eval."""

import argparse
import json
import os

from ultralytics import YOLO

from src.utils.common import INPUT_SIZE, ROOT, check_parameter_limit, digest, project_path
from src.utils.dataset_checks import check_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--data", default="configs/dataset.yaml")
    parser.add_argument("--name", default="yolo11_validation")
    args = parser.parse_args()
    os.chdir(ROOT)
    output = (ROOT / "runs" / args.name).resolve()
    if output.parent != ROOT / "runs" or output.exists():
        parser.error("Use a new, plain validation run name")
    _, dataset = check_dataset(args.data)
    weights = project_path(args.weights)
    info_path = weights.parent.parent / "run_info.json"
    info = json.loads(info_path.read_text(encoding="utf-8"))
    if dataset["sha256"] != info["dataset"]["sha256"]:
        raise ValueError("Dataset changed since training; use the original version for comparison")
    model = YOLO(str(weights))
    check_parameter_limit(model.model)
    metrics = model.val(data=str(project_path(args.data)), split="val",
                        imgsz=INPUT_SIZE, batch=2, workers=0,
                        conf=0.001, iou=0.5, max_det=1000, half=False,
                        project=str(ROOT / "runs"), name=args.name, exist_ok=False)
    print(json.dumps(metrics.results_dict, indent=2))
    report = {"metrics": metrics.results_dict, "demo_only": info.get("demo_only", False),
              "checkpoint_sha256": digest(weights),
              "dataset_sha256": dataset["sha256"], "split": "internal validation", "imgsz": INPUT_SIZE,
              "validation_videos": [video for video, split in dataset.get("source_splits", {}).items()
                                    if split == "val"],
              "precision_recall": "native confidence-curve operating point"}
    (output / "validation_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
