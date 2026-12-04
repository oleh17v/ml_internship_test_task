"""Frame extraction keeps held-out sources separate and preserves exact frame indices."""

import csv
import io
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from src.extract_frames import main


class ExtractionTests(unittest.TestCase):
    def test_frame_limit_spans_video_and_keeps_uniform_indices(self):
        with tempfile.TemporaryDirectory() as folder:
            videos = Path(folder)
            self.make_video(videos / "300_eval.mp4")
            output = videos / "images"
            self.assertEqual(self.invoke(videos, output, {"300": "test"},
                                         "--splits", "test", "--max-frames-per-video", "5"), 0)
            with (output / "300_frames.csv").open(newline="", encoding="utf-8") as mapping:
                rows = list(csv.DictReader(mapping))
            self.assertEqual([int(row["frame_index"]) for row in rows], [0, 13, 26, 39, 52])

    def make_video(self, path, fps=25, count=61):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (48, 32))
        self.assertTrue(writer.isOpened())
        try:
            for index in range(count):
                writer.write(np.full((32, 48, 3), index, dtype=np.uint8))
        finally:
            writer.release()

    def invoke(self, videos, output, roles, *options):
        arguments = ["extract_frames", "--videos-dir", str(videos), "--output-dir", str(output), *options]
        with patch("src.extract_frames.VIDEOS", roles), patch("sys.argv", arguments), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return main()

    def test_split_intervals_and_uniform_test_mapping(self):
        with tempfile.TemporaryDirectory() as folder:
            videos = Path(folder)
            self.make_video(videos / "100-train.mp4", fps=30)
            self.make_video(videos / "200-val.mp4")
            self.make_video(videos / "300_eval.mp4")
            self.make_video(videos / "301-far.mp4", fps=30)
            # Similar prefixes must not be confused with the selected source ID.
            (videos / "1000-unrelated.mp4").write_bytes(b"not selected")
            output = videos / "images"
            roles = {"100": "train", "200": "val", "300": "test", "301": "test"}
            self.assertEqual(self.invoke(videos, output, roles), 0)
            for video_id, split, step, count in (("100", "train", 27, 3), ("200", "val", 20, 4),
                                                 ("300", "test", 5, 13), ("301", "test", 6, 11)):
                with (output / f"{video_id}_frames.csv").open(newline="", encoding="utf-8") as mapping:
                    rows = list(csv.DictReader(mapping))
                self.assertEqual([int(row["frame_index"]) for row in rows], list(range(0, 61, step)))
                self.assertEqual(len(list((output / split).glob(f"{video_id}_t*.jpg"))), count)
                for row in rows:
                    image = cv2.imread(str(output / row["image"]))
                    self.assertEqual(image.shape[:2], (32, 48))
                    self.assertEqual(int(row["frame_step"]), step)
                    self.assertAlmostEqual(float(row["timestamp_s"]), int(row["frame_index"]) / float(row["fps"]))
            self.assertFalse(any((output / "train").glob("30*_t*.jpg")))
            self.assertFalse(any((output / "val").glob("30*_t*.jpg")))

    def test_dry_run_and_selected_splits_need_no_training_sources(self):
        with tempfile.TemporaryDirectory() as folder:
            videos = Path(folder)
            self.make_video(videos / "300_eval.mp4")
            output = videos / "images"
            roles = {"100": "train", "200": "val", "300": "test"}
            self.assertEqual(self.invoke(videos, output, roles, "--splits", "test", "--dry-run"), 0)
            self.assertFalse(output.exists())
            self.assertEqual(self.invoke(videos, output, roles, "--splits", "test", "--interval", "0.4"), 0)
            with (output / "300_frames.csv").open(newline="", encoding="utf-8") as mapping:
                self.assertEqual([int(row["frame_index"]) for row in csv.DictReader(mapping)],
                                 list(range(0, 61, 10)))

    def test_existing_frames_block_all_writes_before_extraction(self):
        with tempfile.TemporaryDirectory() as folder:
            videos = Path(folder)
            self.make_video(videos / "100-train.mp4")
            self.make_video(videos / "200-val.mp4")
            output = videos / "images"
            existing = output / "val/200_t000000000.jpg"
            existing.parent.mkdir(parents=True)
            existing.write_bytes(b"existing frame")
            with self.assertRaises(SystemExit):
                self.invoke(videos, output, {"100": "train", "200": "val"}, "--splits", "train", "val")
            self.assertEqual(existing.read_bytes(), b"existing frame")
            self.assertFalse((output / "train").exists())
            self.assertEqual(list(output.glob("*.csv")), [])


if __name__ == "__main__":
    unittest.main()
