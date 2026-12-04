"""Check reviewed YOLO labels and keep source videos separated for training."""

import argparse
import hashlib
import json
import re

import cv2
import numpy as np
import yaml

from src.utils.common import digest, project_path

SPLIT_BY_VIDEO = {"8968356": "train", "5382494": "train", "3405804": "train", "8457857": "val"}


def source_splits(config):
    """Allow a declared alternate validation split using only the four training clips."""
    if "val_videos" not in config:
        return SPLIT_BY_VIDEO.copy()
    values = config["val_videos"]
    if not isinstance(values, list):
        raise ValueError("val_videos must be a list of training-video IDs")
    validation = {str(video) for video in values}
    if not validation or not validation < set(SPLIT_BY_VIDEO):
        raise ValueError("val_videos must select some, but not all, of the four training videos; eval is forbidden")
    return {video: "val" if video in validation else "train" for video in SPLIT_BY_VIDEO}


def source_name(name):
    match = re.match(r"^(\d+_t\d+)(?:_jpg\.rf\.[^.]+)?\.(?:jpg|txt)$", name)
    if not match:
        raise ValueError(f"Unrecognized frame name: {name}")
    return match.group(1)


def read_labels(path):
    if not path.is_file():
        raise FileNotFoundError(f"Missing reviewed label: {path}")
    rows = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        fields = line.split()
        if len(fields) != 5:
            raise ValueError(f"Expected YOLO class/x/y/w/h: {path}:{number}")
        row = list(map(float, fields))
        if not np.isfinite(row).all() or row[0] != 0:
            raise ValueError(f"Invalid label or class other than vehicle=0: {path}:{number}")
        _, x, y, w, h = row
        if w <= 0 or h <= 0 or min(x-w/2, y-h/2) < -1e-5 or max(x+w/2, y+h/2) > 1+1e-5:
            raise ValueError(f"Box outside image: {path}:{number}")
        rows.append(row)
    return np.asarray(rows, dtype=np.float32).reshape(-1, 5)


def check_dataset(config_path, dataset_root=None):
    config = yaml.safe_load(project_path(config_path).read_text(encoding="utf-8"))
    if config.get("names") not in (["vehicle"], {0: "vehicle"}) or config.get("nc", 1) != 1:
        raise ValueError("Dataset must have exactly one class: vehicle")
    if config.get("test"):
        raise ValueError("Training configuration must not include the held-out eval")
    splits = source_splits(config)
    root = project_path(dataset_root if dataset_root is not None else config["path"])
    records, identities, hashes = {}, set(), {}
    fingerprint = hashlib.sha256()
    counts = {}
    for split in ("train", "val"):
        directory = root / config[split]
        images = sorted(directory.glob("*.jpg"))
        if not images:
            raise ValueError(f"No JPEG images in {directory}; prepare the Roboflow export first")
        pairs = []
        count = 0
        for image in images:
            identity = source_name(image.name)
            if splits.get(identity.split("_t")[0]) != split:
                raise ValueError(f"Wrong source video in {split}: {image.name}")
            if identity in identities:
                raise ValueError(f"Duplicate source frame: {identity}")
            identities.add(identity)
            image_hash = digest(image)
            if image_hash in hashes and hashes[image_hash] != split:
                raise ValueError("Identical image content across train/val")
            hashes[image_hash] = split
            label = directory.parent.parent / "labels" / split / f"{image.stem}.txt"
            labels = read_labels(label)
            frame = cv2.imdecode(np.frombuffer(image.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if frame is None:
                raise ValueError(f"Cannot decode {image}")
            pairs.append((image, label))
            count += len(labels)
            fingerprint.update(f"{split}/{identity}:{image_hash}:{digest(label)}".encode())
        expected = {label.name for _, label in pairs}
        actual = {p.name for p in (root / "labels" / split).glob("*.txt")}
        if expected != actual:
            raise ValueError(f"Extra or missing labels in {split}")
        records[split] = pairs
        counts[split] = {"images": len(pairs), "boxes": count}
    return records, {"sha256": fingerprint.hexdigest(), "counts": counts, "source_splits": splits,
                     "source": str(project_path(config_path))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="configs/dataset.yaml")
    args = parser.parse_args()
    _, report = check_dataset(args.data)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()


