"""A failed reviewed-ZIP import must not leave a half-written final dataset."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np
import yaml

from src.prepare_dataset import main


class DatasetImportTests(unittest.TestCase):
    def test_alternate_split_reuses_the_same_reviewed_frames_and_labels(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            config = root / "data.yaml"
            dataset = root / "two_val"
            config.write_text(yaml.safe_dump({"path": str(dataset), "train": "images/train", "val": "images/val",
                                              "names": ["vehicle"], "val_videos": ["8457857", "8968356"]}))
            archive = root / "export.zip"
            with ZipFile(archive, "w") as zipped:
                for split, video, color in (("train", "8968356", 0), ("train", "5382494", 127),
                                             ("valid", "8457857", 255)):
                    stem = f"{video}_t000000000"
                    ok, image = cv2.imencode(".jpg", np.full((32, 64, 3), color, np.uint8))
                    self.assertTrue(ok)
                    zipped.writestr(f"{split}/images/{stem}.jpg", image.tobytes())
                    zipped.writestr(f"{split}/labels/{stem}.txt", "0 0.5 0.5 0.2 0.2\n")
            arguments = ["prepare_dataset", "--archive", str(archive), "--data", str(config)]
            with patch("src.prepare_dataset.ROOT", root), patch("sys.argv", arguments):
                main()
            with ZipFile(archive) as zipped:
                for kind, suffix in (("images", "jpg"), ("labels", "txt")):
                    filename = f"8968356_t000000000.{suffix}"
                    self.assertEqual((dataset / kind / "val" / filename).read_bytes(),
                                     zipped.read(f"train/{kind}/{filename}"))
                    self.assertFalse((dataset / kind / "train" / filename).exists())
            report = json.loads((dataset / "dataset_manifest.json").read_text())
            self.assertEqual(report["counts"]["train"]["images"], 1)
            self.assertEqual(report["counts"]["val"]["images"], 2)

    def test_invalid_import_is_retryable_and_valid_import_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            dataset = root / "reviewed"
            config = root / "data.yaml"
            config.write_text(yaml.safe_dump({"path": str(dataset), "train": "images/train",
                                              "val": "images/val", "names": ["vehicle"]}))
            archive = root / "export.zip"

            def write_archive(label):
                with ZipFile(archive, "w") as zipped:
                    for split, video, color in [("train", "8968356", 0), ("valid", "8457857", 255)]:
                        stem = f"{video}_t000000000"
                        ok, image = cv2.imencode(".jpg", np.full((32, 64, 3), color, np.uint8))
                        self.assertTrue(ok)
                        zipped.writestr(f"{split}/images/{stem}.jpg", image.tobytes())
                        zipped.writestr(f"{split}/labels/{stem}.txt", label)

            arguments = ["prepare_dataset", "--archive", str(archive), "--data", str(config)]
            write_archive("1 0.5 0.5 0.2 0.2")
            with patch("src.prepare_dataset.ROOT", root), patch("sys.argv", arguments), self.assertRaises(ValueError):
                main()
            self.assertFalse(dataset.exists())
            self.assertFalse(list(root.glob(".dataset_import_*")))
            write_archive("0 0.5 0.5 0.2 0.2")
            with patch("src.prepare_dataset.ROOT", root), patch("sys.argv", arguments):
                main()
            manifest = json.loads((dataset / "dataset_manifest.json").read_text())
            self.assertEqual(manifest["counts"]["train"]["images"], 1)
            with patch("src.prepare_dataset.ROOT", root), patch("sys.argv", arguments), self.assertRaises(FileExistsError):
                main()
