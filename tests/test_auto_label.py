"""Checks for resumable labeling, immutable outputs and a small run journal."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import cv2
import numpy as np
import torch
import yaml
from ultralytics.engine.results import Results

from src.auto_label import (
    annotate_images, count_labels, find_images, load_config, main,
    prepare_run, save_labels, save_preview, write_atomic,
)


def prediction(empty=False):
    boxes = [] if empty else [[20, 20, 60, 60, 0.9, 2]]
    return Results(
        np.zeros((100, 200, 3), dtype=np.uint8), "frame.jpg", {2: "car"},
        boxes=torch.tensor(boxes, dtype=torch.float32).reshape(-1, 6),
    )


class AnnotationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.weights = self.root / "weights.pt"
        self.weights.write_bytes(b"test checkpoint")
        self.config = {
            "model": self.weights, "images_dir": self.root / "images",
            "output_dir": self.root / "labels", "splits": ["train"],
            "source_classes": ["car"], "imgsz": 1280, "confidence": 0.2,
            "iou": 0.5, "max_det": 1000, "save_previews": False,
        }
        (self.config["images_dir"] / "train").mkdir(parents=True)

    def image(self, name):
        path = self.config["images_dir"] / "train" / name
        cv2.imwrite(str(path), np.zeros((100, 200, 3), dtype=np.uint8))
        return path

    def test_windows_lock_retries_and_preserves_old_file_on_failure(self):
        import os
        path = self.root / "info.json"
        write_atomic(path, b"old")
        replace = os.replace
        calls = 0

        def transient_lock(source, destination):
            nonlocal calls
            calls += 1
            if calls == 1:
                raise PermissionError("Windows file lock")
            replace(source, destination)

        with patch("src.auto_label.os.replace", side_effect=transient_lock), patch("src.auto_label.time.sleep"):
            write_atomic(path, b"new", overwrite=True)
        self.assertEqual(path.read_bytes(), b"new")
        with patch("src.auto_label.os.replace", side_effect=PermissionError), patch("src.auto_label.time.sleep"):
            with self.assertRaises(PermissionError):
                write_atomic(path, b"pending", overwrite=True)
        self.assertEqual(path.read_bytes(), b"new")
        self.assertEqual(path.with_name(path.name + ".tmp").read_bytes(), b"pending")

    def test_labels_are_merged_and_empty_labels_are_completed_outputs(self):
        for empty, count in [(False, 1), (True, 0)]:
            path = self.root / f"{empty}.txt"
            self.assertEqual(save_labels(prediction(empty), path), count)
            self.assertEqual(count_labels(path.read_text()), count)
            if not empty:
                self.assertEqual(path.read_text().split()[0], "0")
            with self.assertRaises(FileExistsError):
                save_labels(prediction(), path)

    def test_interruption_resumes_from_completed_txt_without_progress_manifest(self):
        first, second = self.image("A_t000000000.jpg"), self.image("A_t000001000.jpg")
        images = [("train", first), ("train", second)]
        prepare_run(self.config, "cpu")
        with patch("src.auto_label.annotate_image", side_effect=[prediction(), RuntimeError("Interrupted")]):
            with self.assertRaises(RuntimeError):
                annotate_images(Mock(), images, self.config, [2], "cpu")
        first_label = self.config["output_dir"] / "train" / f"{first.stem}.txt"
        saved = first_label.read_bytes()
        second_label = first_label.with_name(second.stem + ".txt")
        second_label.with_name(second_label.name + ".tmp").write_bytes(b"incomplete")
        with patch("src.auto_label.annotate_image", return_value=prediction(empty=True)) as annotate:
            summary = annotate_images(Mock(), images, self.config, [2], "cpu")
        self.assertEqual((summary["saved"], summary["skipped"]), (1, 1))
        self.assertEqual(annotate.call_count, 1)
        self.assertEqual(first_label.read_bytes(), saved)
        self.assertEqual(second_label.read_bytes(), b"")
        self.assertFalse(second_label.with_name(second_label.name + ".tmp").exists())

    def test_bad_image_is_reported_and_other_images_continue(self):
        bad = self.config["images_dir"] / "train" / "bad.jpg"
        bad.write_bytes(b"not a JPEG")
        good = self.image("good.jpg")
        model = Mock()
        model.predict.return_value = [prediction()]
        result = annotate_images(model, [("train", bad), ("train", good)], self.config, [2], "cpu")
        self.assertEqual(result["saved"], 1)
        self.assertEqual(len(result["errors"]), 1)
        self.assertTrue((self.config["output_dir"] / "train/good.txt").exists())

    def test_journal_blocks_changed_settings_but_not_device_change(self):
        prepare_run(self.config, 0)
        prepare_run(self.config, "cpu")
        with self.assertRaises(ValueError):
            prepare_run({**self.config, "confidence": 0.3}, "cpu")
        journal = json.loads((self.config["output_dir"] / "run_info.json").read_text())
        self.assertNotIn("images", journal)
        self.assertNotIn("detections", journal)

    def test_legacy_output_and_untracked_labels_are_not_adopted(self):
        output = self.config["output_dir"]
        output.mkdir()
        legacy = output / "manifest.json"
        legacy.write_text("{}")
        with self.assertRaises(ValueError):
            prepare_run(self.config, "cpu")
        legacy.unlink()
        (output / "train").mkdir()
        (output / "train/existing.txt").write_text("")
        with self.assertRaises(ValueError):
            prepare_run(self.config, "cpu")

    def test_previews_support_empty_predictions(self):
        for empty in (False, True):
            path = self.root / f"preview_{empty}.jpg"
            save_preview(prediction(empty), path)
            self.assertEqual(cv2.imread(str(path)).shape, (100, 200, 3))

    def test_main_processes_then_skips_without_inference(self):
        self.image("A_t000000000.jpg")
        config_path = self.root / "config.yaml"
        config_path.write_text(yaml.safe_dump({
            k: str(v) if isinstance(v, Path) else v for k, v in self.config.items()
        }))
        model = Mock(task="detect", names={2: "car"})
        model.predict.return_value = [prediction()]
        with patch("src.auto_label.YOLO", return_value=model), patch(
            "sys.argv", ["auto_label.py", "--config", str(config_path)]
        ):
            self.assertEqual(main(), 0)
            self.assertEqual(main(), 0)
        self.assertEqual(model.predict.call_count, 1)
        info = json.loads((self.config["output_dir"] / "run_info.json").read_text())
        self.assertEqual(info["last_run"]["skipped"], 1)

    def test_sampling_duplicate_stems_and_eval_folder(self):
        for number in range(5):
            self.image(f"A_t{number:09d}.jpg")
        selected = find_images(self.config, 1)
        self.assertEqual(selected[0][1].name, "A_t000000002.jpg")
        (self.config["images_dir"] / "eval").mkdir()
        config_path = self.root / "config.yaml"
        config_path.write_text(yaml.safe_dump({
            k: str(v) if isinstance(v, Path) else v for k, v in self.config.items()
        }))
        self.assertEqual(load_config(config_path, splits=["eval"])["splits"], ["eval"])
        self.image("A_t000000000.png")
        with self.assertRaises(ValueError):
            find_images(self.config)


if __name__ == "__main__":
    unittest.main()
