"""Regression cases for range assignment, time units, matching and multiple clips."""

import copy
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch

from src.model.evaluate import evaluate_videos, load_video
from src.utils.common import digest
from src.utils.common import INPUT_SIZE
from src.utils.range_metrics import RangeMetrics, distance_band, estimate_distance, match_boxes


def truth(track_id=1, distance=100, box=None):
    return {"track_id": str(track_id), "distance_m": distance, "xyxy": box or [10, 10, 20, 20]}


def prediction(distance=100, confidence=0.9, box=None):
    return {"distance_m": distance, "confidence": confidence, "xyxy": box or [10, 10, 20, 20]}


class RangeMetricTests(unittest.TestCase):
    def test_geometry_and_boundaries(self):
        distance = estimate_distance([495, 495, 505, 505], 1000, 1000, 90, 4.5)
        self.assertAlmostEqual(distance, 225)
        self.assertGreater(estimate_distance([0, 0, 10, 10], 1000, 1000, 90, 4.5), distance)
        self.assertEqual(distance_band(199.9), "0-200")
        self.assertEqual(distance_band(200), "200-400")
        self.assertEqual(distance_band(400), "200-400")
        self.assertIsNone(distance_band(401))
        with self.assertRaises(ValueError):
            estimate_distance([0, 0, 10, 10], 100, 100, 0, 4.5)

    def test_duplicate_predictions_and_confidence_order(self):
        matches = match_boxes([truth()], [prediction(confidence=0.2), prediction(confidence=0.9)])
        self.assertEqual(matches, {1: 0})
        metrics = RangeMetrics()
        metrics.add_video("near", ["0-200"], 30)
        metrics.update("near", 0, 0, 1, [truth()], [prediction(), prediction()])
        near = metrics.summary()["bands"]["0-200"]
        self.assertEqual((near["tp"], near["fp"], near["fn"]), (1, 1, 0))
        self.assertEqual(near["precision"], 0.5)
        self.assertEqual(near["false_alarms_per_min"], 60)

    def test_matching_uses_gt_band_and_matches_out_of_range_first(self):
        metrics = RangeMetrics()
        metrics.add_video("mixed", ["0-200", "200-400"], 1)
        metrics.update("mixed", 0, 0, 1, [truth(distance=300)], [prediction(distance=100)])
        report = metrics.summary()
        self.assertEqual(report["bands"]["200-400"]["tp"], 1)
        self.assertEqual(report["bands"]["0-200"]["fp"], 0)
        metrics.update("mixed", 1, 1, 1, [truth(distance=500)], [prediction(distance=100)])
        self.assertEqual(metrics.summary()["bands"]["0-200"]["fp"], 0)

    def test_two_clips_track_ids_and_duration_are_independent(self):
        metrics = RangeMetrics()
        metrics.add_video("near", ["0-200"], 30)
        metrics.add_video("far", ["200-400"], 15)
        metrics.update("near", 0, 0, 1, [truth()], [])
        metrics.update("near", 30, 1, 1, [truth()], [prediction(), prediction()])
        metrics.update("far", 0, 0, 0.5, [truth(distance=300)], [])
        metrics.update("far", 15, 0.5, 0.5, [truth(distance=300)], [prediction(distance=300)])
        report = metrics.summary()
        self.assertTrue(report["complete"])
        near, far = report["bands"].values()
        self.assertEqual(near["detection_rate"], 0.5)
        self.assertEqual(near["false_alarms_per_min"], 30)
        self.assertEqual(near["time_to_first_detection_s"], 1)
        self.assertEqual(far["time_to_first_detection_s"], 0.5)
        self.assertEqual((near["duration_s"], far["duration_s"]), (2, 1))

    def test_missing_band_empty_frames_and_never_detected_tracks(self):
        metrics = RangeMetrics()
        metrics.add_video("near", ["0-200"], 1)
        metrics.update("near", 0, 0, 1, [truth()], [])
        metrics.update("near", 1, 1, 1, [], [])
        report = metrics.summary()
        self.assertFalse(report["complete"])
        self.assertEqual(report["missing_bands"], ["200-400"])
        near = report["bands"]["0-200"]
        self.assertEqual(near["detection_rate"], 0)
        self.assertIsNone(near["precision"])
        self.assertIsNone(near["time_to_first_detection_s"])
        self.assertEqual(near["never_detected_episodes"], 1)
        self.assertIsNone(report["bands"]["200-400"]["detection_rate"])

    def test_first_detection_is_per_clip_band_not_per_object(self):
        metrics = RangeMetrics()
        metrics.add_video("mixed", ["0-200", "200-400"], 1)
        metrics.update("mixed", 0, 0, 1, [truth()], [])
        metrics.update("mixed", 1, 1, 1, [], [])
        metrics.update("mixed", 2, 2, 1, [truth()], [prediction()])
        metrics.update("mixed", 3, 3, 1, [truth(distance=300)], [prediction(distance=300)])
        report = metrics.summary()
        near = report["bands"]["0-200"]
        self.assertEqual(near["video_band_episodes"], 1)
        self.assertEqual(near["never_detected_episodes"], 0)
        self.assertEqual(near["time_to_first_detection_s"], 2)
        self.assertEqual(report["bands"]["200-400"]["video_band_episodes"], 1)

    def test_task_false_alarm_formula_and_irregular_timing_without_track_ids(self):
        metrics = RangeMetrics()
        metrics.add_video("irregular", ["0-200"], None)
        metrics.update("irregular", 30, 1, None, [], [prediction()])
        obj = {"xyxy": [10, 10, 20, 20], "distance_m": 100}
        metrics.update("irregular", 180, 6, None, [obj], [])
        metrics.update("irregular", 210, 7, None, [obj], [prediction()])
        near = metrics.summary()["bands"]["0-200"]
        self.assertEqual(near["false_alarms_per_min"], 20)  # 1 FP * 60 / 3 frames
        self.assertIsNone(near["false_alarms_per_sampled_min"])
        self.assertIsNone(near["duration_s"])
        self.assertEqual(near["time_to_first_detection_s"], 1)

    def test_two_real_video_files_and_gt_validation(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            videos, boxes = [], []
            for name, extent, color, band in [("near", 7.2, 0, "0-200"), ("far", 2.4, 100, "200-400")]:
                source = root / f"{name}.avi"
                writer = cv2.VideoWriter(str(source), cv2.VideoWriter_fourcc(*"MJPG"), 2, (320, 192))
                self.assertTrue(writer.isOpened())
                for _ in range(6):
                    writer.write(np.full((192, 320, 3), color, dtype=np.uint8))
                writer.release()
                box = [160 - extent / 2, 95, 160 + extent / 2, 97]
                boxes.append(box)
                gt = {"reviewed": True, "video_sha256": digest(source), "frame_step": 2,
                      "frames": [{"frame_index": index, "objects": [{"track_id": 1, "xyxy": box}]}
                                 for index in [0, 2, 4]]}
                gt_path = root / f"{name}.json"
                gt_path.write_text(json.dumps(gt))
                spec = {"id": name, "source": str(source), "ground_truth": str(gt_path),
                        "hfov_deg": 90, "reference_m": 4.5, "reference_axis": "width",
                        "monitored_bands": [band], "assumptions": "Synthetic camera and car-size fixture"}
                with patch("src.model.evaluate.ROOT", root):
                    videos.append(load_video(spec))
                invalid = copy.deepcopy(gt)
                invalid["reviewed"] = False
                gt_path.write_text(json.dumps(invalid))
                with patch("src.model.evaluate.ROOT", root), self.assertRaisesRegex(ValueError, "reviewed GT"):
                    load_video(spec)
                gt_path.write_text(json.dumps(gt))
                invalid = copy.deepcopy(gt)
                invalid["frames"][1]["frame_index"] = 3
                gt_path.write_text(json.dumps(invalid))
                with patch("src.model.evaluate.ROOT", root), self.assertRaisesRegex(ValueError, "uniformly sampled"):
                    load_video(spec)

                invalid["sampling"] = "irregular"
                for frame in invalid["frames"]:
                    for obj in frame["objects"]:
                        obj.pop("track_id")
                gt_path.write_text(json.dumps(invalid))
                with patch("src.model.evaluate.ROOT", root):
                    irregular = load_video(spec)
                self.assertIsNone(irregular["frame_step"])
                self.assertEqual(irregular["sampling"], "irregular")

            calls = iter([None, boxes[0], boxes[0], None, boxes[1], boxes[1]])

            class FakeModel:
                def predict(self, image, **kwargs):
                    assert kwargs["conf"] == 0.1 and kwargs["augment"] is False
                    assert kwargs["imgsz"] == 1280
                    box = next(calls)
                    result = SimpleNamespace(boxes=SimpleNamespace(
                        xyxy=torch.tensor([box] if box else []).reshape(-1, 4),
                        conf=torch.tensor([0.9] if box else [])))
                    return [result]

            report = evaluate_videos(FakeModel(), videos, 0.1, INPUT_SIZE, 0.5, output_dir=root / "visuals")
            self.assertTrue(report["complete"])
            for band in report["bands"].values():
                self.assertEqual((band["tp"], band["fn"], band["duration_s"]), (2, 1, 3))
                self.assertEqual(band["time_to_first_detection_s"], 1)

            for video in videos:
                self.assertEqual(len(list((root / "visuals" / video["id"] / "frames").glob("*.jpg"))), 3)
                preview = cv2.VideoCapture(str(root / "visuals" / video["id"] / "sampled_predictions.avi"))
                self.assertTrue(preview.isOpened())
                self.assertEqual(int(preview.get(cv2.CAP_PROP_FRAME_COUNT)), 3)
                preview.release()


if __name__ == "__main__":
    unittest.main()
