"""The end-to-end launcher must preflight before any stage is executed."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import yaml

from src.end_to_end_pipeline import main


class PipelineTests(unittest.TestCase):
    def test_preflight_then_stage_order_and_missing_gt_blocks_run(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "configs").mkdir()
            (root / "configs/dataset.yaml").write_text(yaml.safe_dump({"path": str(root / "dataset")}))
            archive = root / "reviewed.zip"
            with ZipFile(archive, "w") as zipped:
                zipped.writestr("fixture.txt", "Container fixture; importer is tested separately")
            videos = [{"source": "near.mp4", "monitored_bands": ["0-200"],
                       "frames": [{"objects": [{"distance_m": 100}]}]},
                      {"source": "far.mp4", "monitored_bands": ["200-400"],
                       "frames": [{"objects": [{"distance_m": 300}]}]}]
            arguments = ["pipeline", "--archive", str(archive), "--name", "demo_01"]
            with patch("src.end_to_end_pipeline.ROOT", root), \
                    patch("src.end_to_end_pipeline.load_evaluation", return_value=(0.5, videos)) as load, \
                    patch("src.end_to_end_pipeline.subprocess.run") as run, patch("sys.argv", arguments):
                self.assertEqual(main(), 0)
                run.assert_not_called()
                arguments.append("--run")
                self.assertEqual(main(), 0)
                modules = [call.args[0][2] for call in run.call_args_list]
                self.assertEqual(modules, ["src.prepare_dataset", "src.model.train", "src.model.validate",
                                           "src.model.predict_video", "src.model.evaluate"])
                run.reset_mock()
                load.side_effect = ValueError("Missing reviewed eval GT")
                self.assertEqual(main(), 2)
                run.assert_not_called()
                load.side_effect = None
                load.return_value = (0.5, videos[:1])
                self.assertEqual(main(), 2)
                run.assert_not_called()
