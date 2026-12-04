"""Save video predictions with fixed settings; this does not measure distance bands."""

import argparse
import json
import os

from ultralytics import YOLO

from src.utils.common import INPUT_SIZE, ROOT, check_parameter_limit, digest, project_path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", required=True)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    output = project_path(args.output_dir).resolve()
    if output.exists():
        parser.error("Output directory exists; choose a new one")
    weights, source = project_path(args.weights), project_path(args.source)
    if not source.is_file():
        parser.error(f"Video not found: {source}")
    info = json.loads((weights.parent.parent / "run_info.json").read_text(encoding="utf-8"))
    if info["smoke_only"]:
        raise ValueError("Use a full training checkpoint for held-out predictions")
    model = YOLO(str(weights))
    count = check_parameter_limit(model.model)
    # Native preprocessing, decoding, NMS and video writer; no separate adapter.
    results = model.predict(source=str(source), stream=True, save=True, verbose=False,
                            imgsz=INPUT_SIZE,
                            conf=info["prediction_confidence"], iou=0.5, max_det=1000, half=False,
                            project=str(output.parent), name=output.name, exist_ok=False)
    frames = sum(1 for _ in results)
    if frames == 0:
        raise ValueError("No video frames processed; no successful prediction report was written")
    metadata = {"frames_processed": frames, "parameters": count, "demo_only": info.get("demo_only", False),
                "checkpoint": str(weights), "source": str(source),
                "checkpoint_sha256": digest(weights), "source_sha256": digest(source),
                "imgsz": INPUT_SIZE, "nms_iou": 0.5,
                "confidence": info["prediction_confidence"],
                "threshold_source": "fixed using internal validation, never this video",
                "distance_metrics": None}
    (output / "prediction_info.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Saved predictions: {output}; {frames} frames. Distance-band metrics require verified GT.")


if __name__ == "__main__":
    main()
