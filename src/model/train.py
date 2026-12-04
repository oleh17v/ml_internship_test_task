"""Train the narrow YOLO11 using the standard Ultralytics trainer."""

import argparse
import json
import os

import torch
import yaml
from ultralytics import YOLO

from src.utils.common import ROOT, check_parameter_limit, project_path
from src.utils.dataset_checks import check_dataset

AUGMENTATION_KEYS = ("hsv_h", "hsv_s", "hsv_v", "degrees", "translate", "scale", "shear", "perspective",
                     "fliplr", "flipud", "mosaic", "mixup", "cutmix", "copy_paste", "bgr")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/train_yolo11.yaml")
    parser.add_argument("--data", help="Override the reviewed train/validation dataset YAML")
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch", type=int)
    parser.add_argument("--imgsz", type=int)
    parser.add_argument("--name")
    parser.add_argument("--no-augment", action="store_true", help="Disable random training augmentations")
    parser.add_argument("--smoke", action="store_true", help="One epoch, 10 percent of train, configured input size")
    args = parser.parse_args()
    # The dataset YAML uses project-relative paths, including when launched elsewhere.
    os.chdir(ROOT)
    config = yaml.safe_load(project_path(args.config).read_text(encoding="utf-8"))
    for key in ("data", "epochs", "batch", "imgsz", "name"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    if args.no_augment:
        config.update({key: 0.0 for key in AUGMENTATION_KEYS})
        config["augmentations"] = []
    if args.smoke:
        config.update(epochs=1, fraction=0.1, name=config["name"] + "_smoke")
    run = (ROOT / "runs" / config["name"]).resolve()
    if run.parent != ROOT / "runs" or run.exists():
        parser.error("Use a new, plain run name; existing results are never overwritten")
    _, dataset = check_dataset(config["data"])
    model = YOLO(str(project_path(config.pop("model"))))
    count = check_parameter_limit(model.model)
    if config.get("device") == "auto":
        config["device"] = 0 if torch.cuda.is_available() else "cpu"
    config.update(data=str(project_path(config["data"])), project=str(ROOT / "runs"), exist_ok=False)

    def record_run(trainer):
        # Ultralytics rebuilds the network for the dataset; enforce the limit again.
        info = {"parameters": check_parameter_limit(trainer.model), "dataset": dataset,
                "smoke_only": args.smoke, "demo_only": args.smoke or config["epochs"] == 1,
                "initialization": "random; width 0.075, depth 0.50",
                "selection": "best internal val mAP50-95, standard Ultralytics fitness",
                "prediction_confidence": 0.1, "imgsz": config["imgsz"],
                "nominal_batch_size": config.get("nbs", 64),
                "augmentation": {key: config.get(key, 0.0) for key in AUGMENTATION_KEYS},
                "confidence_source": "fixed from previous internal validation; never held-out eval"}
        (trainer.save_dir / "run_info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    model.add_callback("on_pretrain_routine_end", record_run)
    print(f"YOLO11: {count:,} parameters; data={dataset['counts']}", flush=True)
    model.train(**config)
    if args.smoke:
        print("SMOKE TEST ONLY: this checkpoint does not establish detector quality.")


if __name__ == "__main__":
    main()
