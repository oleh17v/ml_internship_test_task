"""Older checkpoints must not override the project's current inference size."""

import importlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import yaml

from src.utils.common import INPUT_SIZE, ROOT
from src.utils.range_metrics import RangeMetrics


class InputSizeTests(unittest.TestCase):
    def test_configured_sizes_agree(self):
        self.assertEqual(INPUT_SIZE, 1280)
        for name in ("annotation.yaml", "train_yolo11.yaml"):
            config = yaml.safe_load((ROOT / "configs" / name).read_text())
            self.assertEqual(config["imgsz"], INPUT_SIZE)

    def test_all_inference_commands_override_older_checkpoint_size(self):
        for command in ("validate", "predict_video", "evaluate"):
            with self.subTest(command=command), tempfile.TemporaryDirectory() as folder:
                root = Path(folder)
                weights = root / "checkpoint/weights/best.pt"
                weights.parent.mkdir(parents=True)
                weights.write_bytes(b"mock weights")
                (weights.parent.parent / "run_info.json").write_text(json.dumps({
                    "smoke_only": False, "prediction_confidence": 0.1, "dataset": {"sha256": "fixture"}}))
                source = root / "video.mp4"
                source.write_bytes(b"mock video")
                model = Mock(names={0: "vehicle"})
                model.model.args = {"imgsz": 1024}
                module = importlib.import_module(f"src.model.{command}")
                arguments = [command, "--weights", str(weights)]

                def native_call(**kwargs):
                    (Path(kwargs["project"]) / kwargs["name"]).mkdir(parents=True)
                    return SimpleNamespace(results_dict={}) if command == "validate" else iter([object()])

                model.val.side_effect = native_call
                model.predict.side_effect = native_call
                if command == "validate":
                    arguments += ["--name", "size_check"]
                elif command == "predict_video":
                    arguments += ["--source", str(source), "--output-dir", str(root / "prediction")]
                else:
                    arguments += ["--output-dir", str(root / "evaluation")]
                with patch.object(module, "ROOT", root), patch.object(module, "YOLO", return_value=model), \
                        patch.object(module, "check_parameter_limit", return_value=434183), \
                        patch("sys.argv", arguments), patch("os.chdir"):
                    if command == "validate":
                        with patch.object(module, "check_dataset", return_value=({}, {"sha256": "fixture"})):
                            module.main()
                        self.assertEqual(model.val.call_args.kwargs["imgsz"], INPUT_SIZE)
                    elif command == "predict_video":
                        module.main()
                        self.assertEqual(model.predict.call_args.kwargs["imgsz"], INPUT_SIZE)
                        info = json.loads((root / "prediction/prediction_info.json").read_text())
                        self.assertEqual(info["imgsz"], INPUT_SIZE)
                        arguments[-1] = str(root / "empty_prediction")
                        model.predict.side_effect = None
                        model.predict.return_value = iter([])
                        with self.assertRaisesRegex(ValueError, "No video frames"):
                            module.main()
                        self.assertFalse((root / "empty_prediction/prediction_info.json").exists())
                    else:
                        with patch.object(module, "load_evaluation", return_value=(0.5, [])), \
                                patch.object(module, "evaluate_videos", return_value=RangeMetrics().summary()) as evaluate:
                            module.main()
                        self.assertEqual(evaluate.call_args.args[3], INPUT_SIZE)


if __name__ == "__main__":
    unittest.main()
