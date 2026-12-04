"""Import reviewed Roboflow YOLO ZIP into a new, canonical dataset directory."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import cv2
import numpy as np
import yaml

from src.utils.common import ROOT, digest, project_path
from src.utils.dataset_checks import SPLIT_BY_VIDEO, check_dataset, source_name, source_splits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True)
    parser.add_argument("--data", default="configs/dataset.yaml")
    args = parser.parse_args()
    archive = project_path(args.archive)
    config = yaml.safe_load(project_path(args.data).read_text(encoding="utf-8"))
    splits = source_splits(config)
    output = project_path(config["path"])
    if output.exists():
        raise FileExistsError(f"Will not overwrite reviewed data: {output}")
    # Validate archive entries in memory before creating output files.
    pending = []
    seen = set()
    with ZipFile(archive) as zipped:
        for name in zipped.namelist():
            if "/images/" not in name or not name.lower().endswith(".jpg"):
                continue
            stem = source_name(name.rsplit("/", 1)[-1])
            video_id = stem.split("_t")[0]
            split = splits.get(video_id)
            if split is None or stem in seen:
                raise ValueError(f"Unexpected/duplicate video frame: {name}")
            seen.add(stem)
            archive_split = name.split("/")[0]
            original_split = SPLIT_BY_VIDEO[video_id]
            if archive_split != ("valid" if original_split == "val" else "train"):
                raise ValueError(f"Export split differs from agreed source-video split: {name}")
            label_name = name.replace("/images/", "/labels/").rsplit(".", 1)[0]+".txt"
            image_bytes, label_bytes = zipped.read(name), zipped.read(label_name)
            exported = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
            original = ROOT / "data/dataset/images" / original_split / f"{stem}.jpg"
            if original.exists():
                frame = cv2.imdecode(np.frombuffer(original.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
                if frame is None or exported is None or frame.shape != exported.shape:
                    raise ValueError(f"Export was resized: {name}")
            # Keep the exported pixels paired with their labels; do not assume no crop/flip.
            pending.append((split, stem, image_bytes, label_bytes))
    if not pending:
        raise ValueError("No images in archive")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".dataset_import_", dir=output.parent) as temporary:
        staged = Path(temporary) / "dataset"
        for split, stem, image_bytes, label_bytes in pending:
            for kind, suffix, content in [("images", "jpg", image_bytes), ("labels", "txt", label_bytes)]:
                path = staged / kind / split / f"{stem}.{suffix}"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(content)
        _, report = check_dataset(args.data, dataset_root=staged)
        report.update(archive=str(archive), archive_sha256=digest(archive),
                      annotation_status="User-reported manual corrections; verify coverage separately")
        (staged / "dataset_manifest.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        # Publish only after every image and label passes validation. Both paths
        # are under output.parent, so this is a same-filesystem directory rename.
        staged.rename(output)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
