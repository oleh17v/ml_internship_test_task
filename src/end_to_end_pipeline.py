"""Preflight or run reviewed dataset import -> training -> validation -> eval.

Frame extraction, model labeling and human corrections precede this entry point.
Default mode checks prerequisites and prints the plan. --run executes it.
"""

import argparse
import json
import subprocess
import sys
from zipfile import is_zipfile

import yaml

from src.model.evaluate import load_evaluation
from src.utils.common import ROOT, digest, project_path
from src.utils.dataset_checks import check_dataset
from src.utils.range_metrics import BANDS, distance_band


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, help="Manually reviewed training YOLO ZIP")
    parser.add_argument("--eval-config", default="configs/eval.yaml")
    parser.add_argument("--name", default="pipeline_demo")
    parser.add_argument("--epochs", type=int, default=1, help="One epoch demonstrates execution, not quality")
    parser.add_argument("--run", action="store_true", help="Execute after successful preflight")
    args = parser.parse_args()
    run = (ROOT / "runs" / args.name).resolve()
    if run.parent != ROOT / "runs" or args.epochs < 1:
        parser.error("Use a plain run name and positive epochs")
    errors, videos = [], []
    archive = project_path(args.archive)
    if not archive.is_file():
        errors.append(f"Missing reviewed export: {archive}")
    elif not is_zipfile(archive):
        errors.append(f"Not a valid ZIP: {archive}")
    config = yaml.safe_load((ROOT / "configs/dataset.yaml").read_text())
    dataset = project_path(config["path"])
    if dataset.exists():
        try:
            check_dataset("configs/dataset.yaml")
            manifest = json.loads((dataset / "dataset_manifest.json").read_text())
            if archive.is_file() and manifest["archive_sha256"] != digest(archive):
                errors.append("Existing dataset came from another ZIP; use the matching export")
        except (ValueError, KeyError, OSError) as error:
            errors.append(str(error))
    try:
        _, videos = load_evaluation(args.eval_config)
        for band in BANDS:
            if not any(distance_band(obj["distance_m"]) == band
                       for video in videos if band in video["monitored_bands"]
                       for frame in video["frames"] for obj in frame["objects"]):
                errors.append(f"No reviewed GT in {band}m")
    except (ValueError, KeyError, OSError) as error:
        errors.append(str(error))
    for name in (args.name, args.name + "_val", args.name + "_prediction", args.name + "_eval"):
        if (ROOT / "runs" / name).exists():
            errors.append(f"Output already exists: runs/{name}; choose another --name")
    commands = []
    if not dataset.exists():
        commands.append(["src.prepare_dataset", "--archive", str(archive)])
    weights = str(run / "weights/best.pt")
    commands += [["src.model.train", "--name", args.name, "--epochs", str(args.epochs)],
                 ["src.model.validate", "--weights", weights, "--name", args.name + "_val"]]
    if videos:
        commands.append(["src.model.predict_video", "--weights", weights, "--source", videos[0]["source"],
                         "--output-dir", str(ROOT / "runs" / (args.name + "_prediction"))])
    commands.append(["src.model.evaluate", "--weights", weights, "--config", args.eval_config,
                     "--output-dir", str(ROOT / "runs" / (args.name + "_eval"))])
    print(json.dumps({"ready": not errors, "errors": errors, "epochs": args.epochs,
                      "commands": commands}, indent=2))
    if errors:
        return 2
    if args.run:
        for command in commands:
            subprocess.run([sys.executable, "-m", *command], cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
