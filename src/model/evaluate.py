"""Evaluate frozen YOLO weights on reviewed GT; TTFD is per video/distance band."""

import argparse
import csv
import json
import math
import os

import cv2
import numpy as np
import yaml
from ultralytics import YOLO

from src.utils.common import INPUT_SIZE, ROOT, check_parameter_limit, digest, project_path
from src.utils.dataset_checks import SPLIT_BY_VIDEO
from src.utils.range_metrics import BANDS, RangeMetrics, distance_band, estimate_distance


def load_video(spec):
    """Validate complete sampled GT, source identity and camera assumptions."""
    source = project_path(spec["source"])
    if not source.is_file():
        raise ValueError(f"Missing eval video: {source}")
    hfov = spec.get("hfov_deg")
    assumptions = spec.get("assumptions")
    if (type(hfov) not in (int, float) or not 0 < hfov < 180 or
            not isinstance(assumptions, str) or not assumptions.strip()):
        raise ValueError(f"{spec['id']}: supply hfov_deg and document camera/size/viewpoint assumptions")
    reference = float(spec["reference_m"])
    axis = spec["reference_axis"]
    source_hash = digest(source)
    for video_id in SPLIT_BY_VIDEO:
        for training_source in (ROOT / "data/videos").glob(f"{video_id}*.mp4"):
            if source_hash == digest(training_source):
                raise ValueError("Training/validation source videos cannot be held-out eval")
    capture = cv2.VideoCapture(str(source))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot open {source}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        capture.release()
    if not math.isfinite(fps) or fps <= 0 or min(count, width, height) <= 0:
        raise ValueError(f"Invalid video metadata: {source}")
    gt_path = project_path(spec["ground_truth"])
    gt = json.loads(gt_path.read_text(encoding="utf-8"))
    if gt.get("reviewed") is not True or gt.get("video_sha256") != source_hash:
        raise ValueError(f"{spec['id']}: manually reviewed GT with the matching video_sha256 is required")
    sampling = gt.get("sampling", "uniform")
    if sampling not in ("uniform", "irregular"):
        raise ValueError("GT sampling must be uniform or irregular")
    step = gt.get("frame_step") if sampling == "uniform" else None
    frames = gt.get("frames")
    if ((sampling == "uniform" and (type(step) is not int or step <= 0)) or
            not isinstance(frames, list) or not frames):
        raise ValueError("Uniform GT needs positive frame_step; all GT needs a non-empty frames list")
    previous = None
    for frame in frames:
        index = frame["frame_index"]
        if (type(index) is not int or not 0 <= index < count or
                (previous is not None and (index <= previous or (step is not None and index != previous + step)))):
            raise ValueError("GT frames must be ordered, uniformly sampled and inside the video")
        previous = index
        if not isinstance(frame.get("objects"), list):
            raise ValueError("Each sampled frame needs an explicit objects list, including empty frames")
        for obj in frame["objects"]:
            box = np.asarray(obj["xyxy"], dtype=float)
            if (box.shape != (4,) or not np.isfinite(box).all() or
                    not 0 <= box[0] < box[2] <= width or not 0 <= box[1] < box[3] <= height):
                raise ValueError("GT xyxy must be valid original-video pixel coordinates")
            obj["distance_m"] = estimate_distance(box, width, height, hfov,
                                                  float(obj.get("reference_m", reference)), axis)
    # Validate the distance convention even when all sampled GT frames are empty.
    estimate_distance([0, 0, 1, 1], width, height, hfov, reference, axis)
    return {**spec, "source": str(source), "source_sha256": source_hash,
            "ground_truth_sha256": digest(gt_path), "fps": fps, "frame_count": count,
            "width": width, "height": height, "frame_step": step, "frames": frames,
            "evaluated_frames": len(frames), "sampling": sampling,
            "sampling_interval_s": step / fps if step is not None else None,
            "sampling_intervals_s": [(b["frame_index"] - a["frame_index"]) / fps
                                     for a, b in zip(frames, frames[1:])],
            "window_start_s": frames[0]["frame_index"] / fps,
            "window_end_s": min(frames[-1]["frame_index"] + (step or 0), count) / fps}


def load_evaluation(config_path):
    config = yaml.safe_load(project_path(config_path).read_text(encoding="utf-8"))
    iou = float(config.get("iou_threshold", 0.5))
    if not math.isfinite(iou) or not 0 < iou <= 1:
        raise ValueError("iou_threshold must be between 0 and 1")
    videos, ids, hashes = [], set(), set()
    for spec in config["videos"]:
        if spec["id"] in ids or not spec["id"]:
            raise ValueError("Video IDs must be unique and non-empty")
        ids.add(spec["id"])
        bands = spec["monitored_bands"]
        if not bands or len(set(bands)) != len(bands) or not set(bands) <= set(BANDS):
            raise ValueError("Declare monitored_bands using 0-200 and/or 200-400")
        video = load_video(spec)
        if video["source_sha256"] in hashes:
            raise ValueError("The same video cannot be counted twice")
        hashes.add(video["source_sha256"])
        videos.append(video)
    if not videos:
        raise ValueError("Configure at least one eval video")
    return iou, videos


def save_visual(image, truth, predictions, timestamp, path):
    """Write a GT/prediction pair at display size; metric coordinates stay original."""
    scale = min(1.0, 1280 / max(image.shape[:2]))
    frame = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)))
    panels = []
    for title, objects, color in (("Ground truth", truth, (0, 220, 0)),
                                  ("Prediction", predictions, (0, 170, 255))):
        panel = frame.copy()
        for obj in objects:
            x1, y1, x2, y2 = [round(value * scale) for value in obj["xyxy"]]
            cv2.rectangle(panel, (x1, y1), (x2, y2), color, 1)
        cv2.rectangle(panel, (0, 0), (panel.shape[1], 32), (0, 0, 0), -1)
        cv2.putText(panel, f"{title} | t={timestamp:.3f}s | sampled", (7, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1)
        panels.append(panel)
    canvas = np.hstack(panels)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), canvas):
        raise RuntimeError(f"Cannot save {path}")
    return canvas


def evaluate_videos(model, videos, confidence, imgsz, iou_threshold, output_dir=None):
    metrics = RangeMetrics(iou_threshold)
    for video in videos:
        metrics.add_video(video["id"], video["monitored_bands"], video["frame_step"])
        capture = cv2.VideoCapture(video["source"])
        writer = None
        try:
            for frame in video["frames"]:
                index = frame["frame_index"]
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, image = capture.read()
                if not ok:
                    raise ValueError(f"Cannot decode {video['id']} frame {index}")
                result = model.predict(image, imgsz=imgsz, conf=confidence, iou=0.5,
                                       max_det=1000, quantize=None, augment=False,
                                       save=False, verbose=False)[0]
                predictions = []
                for box, score in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf.cpu().tolist()):
                    predictions.append({"xyxy": box, "confidence": score,
                                        "distance_m": estimate_distance(
                                            box, video["width"], video["height"], video["hfov_deg"],
                                            video["reference_m"], video["reference_axis"])})
                step = video["frame_step"]
                exposure = min(step, video["frame_count"] - index) / video["fps"] if step else None
                metrics.update(video["id"], index, index / video["fps"], exposure,
                               frame["objects"], predictions)
                if output_dir is not None:
                    destination = output_dir / video["id"]
                    canvas = save_visual(image, frame["objects"], predictions, index / video["fps"],
                                         destination / "frames" / f"frame_{index:06d}.jpg")
                    if writer is None:
                        writer = cv2.VideoWriter(str(destination / "sampled_predictions.avi"),
                                                 cv2.VideoWriter_fourcc(*"MJPG"), 5,
                                                 (canvas.shape[1], canvas.shape[0]))
                        if not writer.isOpened():
                            raise RuntimeError("Cannot open sampled preview video writer")
                    writer.write(canvas)
        finally:
            capture.release()
            if writer is not None:
                writer.release()
    return metrics.summary()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/eval.yaml")
    parser.add_argument("--weights")
    parser.add_argument("--output-dir", default="runs/eval")
    parser.add_argument("--check", action="store_true", help="Validate videos, geometry and GT without inference")
    parser.add_argument("--save-visuals", action="store_true", help="Save GT/prediction frames and 5 FPS sampled previews")
    args = parser.parse_args()
    os.chdir(ROOT)
    try:
        iou, videos = load_evaluation(args.config)
    except (ValueError, KeyError, FileNotFoundError) as error:
        parser.error(str(error))
    if args.check:
        counts = {band: sum(distance_band(obj["distance_m"]) == band
                            for video in videos if band in video["monitored_bands"]
                            for frame in video["frames"] for obj in frame["objects"]) for band in BANDS}
        print(json.dumps({"gt_boxes_by_band": counts, "videos": len(videos)}, indent=2))
        return 0 if all(counts.values()) else 2
    if not args.weights:
        parser.error("--weights is required for inference")
    output = project_path(args.output_dir)
    if output.exists():
        parser.error("Choose a new output directory")
    weights = project_path(args.weights)
    info = json.loads((weights.parent.parent / "run_info.json").read_text(encoding="utf-8"))
    if info["smoke_only"]:
        parser.error("Use a full training checkpoint")
    model = YOLO(str(weights))
    parameters = check_parameter_limit(model.model)
    if model.names != {0: "vehicle"}:
        parser.error("Expected a single vehicle class")
    confidence = info["prediction_confidence"]
    imgsz = INPUT_SIZE
    report = evaluate_videos(model, videos, confidence, imgsz, iou,
                             **({"output_dir": output / "visuals"} if args.save_visuals else {}))
    report.update(parameters=parameters, demo_only=info.get("demo_only", False),
                  checkpoint_sha256=digest(weights), confidence=confidence,
                  imgsz=imgsz, iou_threshold=iou,
                  videos=[{key: value for key, value in video.items() if key != "frames"} for video in videos],
                  protocol={"distance": "bbox extent / physical-size prior + horizontal FOV; slant-range proxy",
                            "false_alarms": "FP * 60 / N_evaluated_frames, per task formula; nominal 1 Hz inspection, not wall-clock video FPS",
                            "fp_bands": "predicted-box size with the configured vehicle-size prior",
                            "ttfd": "median per-clip delay from first reviewed GT presence to first correct vehicle detection in band; no per-object tracking",
                            "never_detected": "clip/band episodes without detections excluded from median and reported separately",
                            "visuals": "annotated samples played at 5 FPS; source timestamps shown; not continuous real-time inference",
                            "boundaries": "0 < range < 200; 200 <= range <= 400"})
    output.mkdir(parents=True, exist_ok=True)
    (output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        fields = ["band", "detection_rate", "precision", "false_alarms_per_min", "time_to_first_detection_s",
                  "tp", "fp", "fn", "evaluated_frames", "duration_s", "video_band_episodes", "never_detected_episodes"]
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for band, values in report["bands"].items():
            writer.writerow({"band": band, **{key: values[key] for key in fields if key != "band"}})
    print(json.dumps(report["bands"], indent=2))
    if not report["complete"]:
        print(f"INCOMPLETE: no GT in {report['missing_bands']}; add a clip before reporting both bands.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
