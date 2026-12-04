"""Project-specific checks: source separation, reviewed labels and strict size limit."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

from src.utils.common import ROOT, check_parameter_limit
from src.utils.dataset_checks import check_dataset, read_labels, source_name, source_splits


class TrainingTests(unittest.TestCase):
    def test_alternate_validation_still_excludes_held_out_sources(self):
        splits = source_splits({"val_videos": [8457857, 8968356]})
        self.assertEqual(splits["8968356"], "val")
        self.assertEqual(splits["5382494"], "train")
        for videos in ([], [13722965], [8457857, 8968356, 5382494, 3405804]):
            with self.assertRaises(ValueError):
                source_splits({"val_videos": videos})

    def test_no_augmentation_training_uses_the_selected_dataset(self):
        from src.model.train import AUGMENTATION_KEYS, main

        with tempfile.TemporaryDirectory() as folder:
            model = Mock()
            arguments = ["train", "--no-augment", "--data", "configs/dataset_two_val.yaml", "--name", "trial_03"]
            with patch("src.model.train.ROOT", Path(folder)), patch("src.model.train.YOLO", return_value=model), \
                    patch("src.model.train.check_parameter_limit", return_value=434183), \
                    patch("src.model.train.check_dataset", return_value=({}, {"counts": {}})), \
                    patch("os.chdir"), patch("sys.argv", arguments):
                main()
            settings = model.train.call_args.kwargs
            self.assertTrue(settings["data"].endswith("dataset_two_val.yaml"))
            self.assertEqual(settings["augmentations"], [])
            self.assertTrue(all(settings[key] == 0 for key in AUGMENTATION_KEYS))
            self.assertEqual(settings["imgsz"], 1280)

    def test_narrow_model_and_strict_parameter_limit(self):
        model = YOLO(str(ROOT / "configs/yolo11_vehicle_small.yaml"), verbose=False)
        self.assertEqual(check_parameter_limit(model.model), 434183)
        with self.assertRaises(ValueError):
            check_parameter_limit(torch.nn.Embedding(500000, 1))

    def test_invalid_label_is_rejected_and_empty_is_valid(self):
        with tempfile.TemporaryDirectory() as folder:
            label = Path(folder) / "test.txt"
            for content in ["1 0.5 0.5 0.1 0.1", "0 0.99 0.5 0.5 0.1", "0 nan 0.5 0.1 0.1"]:
                label.write_text(content)
                with self.assertRaises(ValueError):
                    read_labels(label)
            label.write_text("")
            self.assertEqual(read_labels(label).shape, (0, 5))

    def test_roboflow_identity(self):
        self.assertEqual(source_name("8457857_t000001001_jpg.rf.abcdef.jpg"), "8457857_t000001001")

    def test_dataset_guards_and_fingerprint(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            config = {"path": str(root), "train": "images/train", "val": "images/val", "names": ["vehicle"]}
            path = root / "data.yaml"
            for split, video, color in [("train", "8968356", 0), ("val", "8457857", 255)]:
                image = root / f"images/{split}/{video}_t000000000.jpg"
                label = root / f"labels/{split}/{image.stem}.txt"
                image.parent.mkdir(parents=True)
                label.parent.mkdir(parents=True)
                cv2.imwrite(str(image), np.full((32, 64, 3), color, dtype=np.uint8))
                label.write_text("0 0.5 0.5 0.2 0.2\n")
            path.write_text(yaml.safe_dump(config))
            _, original = check_dataset(path)
            label.write_text("0 0.5 0.5 0.3 0.3\n")
            _, changed = check_dataset(path)
            self.assertNotEqual(original["sha256"], changed["sha256"])
            with patch("src.utils.dataset_checks.SPLIT_BY_VIDEO", {"8968356": "val", "8457857": "val"}):
                with self.assertRaisesRegex(ValueError, "Wrong source video"):
                    check_dataset(path)
            val_image = root / "images/val/8457857_t000000000.jpg"
            saved = val_image.read_bytes()
            val_image.write_bytes((root / "images/train/8968356_t000000000.jpg").read_bytes())
            with self.assertRaisesRegex(ValueError, "Identical image"):
                check_dataset(path)
            val_image.write_bytes(saved)
            config["test"] = "held_out"
            path.write_text(yaml.safe_dump(config))
            with self.assertRaisesRegex(ValueError, "held-out"):
                check_dataset(path)


if __name__ == "__main__":
    unittest.main()
