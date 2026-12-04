"""Geometry, one-to-one matching and the four required range-band metrics."""

import math
import statistics

import numpy as np

BANDS = ("0-200", "200-400")


def distance_band(distance_m):
    if 0 < distance_m < 200:
        return BANDS[0]
    if 200 <= distance_m <= 400:
        return BANDS[1]
    return None


def estimate_distance(box, width, height, hfov_deg, reference_m, axis="longer"):
    """Pinhole range proxy, assuming square pixels and negligible foreshortening.

    The chosen bbox extent must represent reference_m. 'longer' is an explicit
    approximation of vehicle length, sensitive to pose and axis-aligned boxes.
    Return slant range to the box centre rather than optical-axis depth alone.
    """
    if width <= 0 or height <= 0 or not np.isfinite(box).all():
        raise ValueError("Use finite box coordinates and positive original-frame dimensions")
    x1, y1, x2, y2 = box
    extents = {"width": x2 - x1, "height": y2 - y1, "longer": max(x2 - x1, y2 - y1)}
    if axis not in extents or extents[axis] <= 0:
        raise ValueError("Use a positive box extent and axis width, height or longer")
    if not 0 < hfov_deg < 180 or not math.isfinite(reference_m) or reference_m <= 0:
        raise ValueError("A finite positive reference size and HFOV between 0 and 180 are required")
    focal_px = width / (2 * math.tan(math.radians(hfov_deg) / 2))
    depth = focal_px * reference_m / extents[axis]
    ray_x = ((x1 + x2) / 2 - width / 2) / focal_px
    ray_y = ((y1 + y2) / 2 - height / 2) / focal_px
    distance = depth * math.sqrt(1 + ray_x**2 + ray_y**2)
    if not math.isfinite(distance):
        raise ValueError("Camera/size assumptions produced a non-finite distance")
    return distance


def match_boxes(truth, predictions, iou_threshold=0.5):
    """Match all GT before range filtering. Predictions have xyxy and confidence."""
    remaining = set(range(len(truth)))
    matches = {}
    for prediction_index in sorted(range(len(predictions)), key=lambda i: -predictions[i]["confidence"]):
        box = np.asarray(predictions[prediction_index]["xyxy"], dtype=float)
        best_iou, best_index = -1, None
        for truth_index in sorted(remaining):
            target = np.asarray(truth[truth_index]["xyxy"], dtype=float)
            intersection = np.maximum(0, np.minimum(box[2:], target[2:]) - np.maximum(box[:2], target[:2])).prod()
            union = (box[2:] - box[:2]).prod() + (target[2:] - target[:2]).prod() - intersection
            iou = intersection / union if union > 0 else 0
            if iou > best_iou:
                best_iou, best_index = iou, truth_index
        if best_index is not None and best_iou >= iou_threshold:
            matches[prediction_index] = best_index
            remaining.remove(best_index)
    return matches


class RangeMetrics:
    """Frame metrics and first correct vehicle detection per video/distance band.

    FP/min follows the task's FP * 60 / N_frames convention (nominal 1 Hz).
    TTFD starts at the first reviewed GT presence, not the start of the video.
    """

    def __init__(self, iou_threshold=0.5):
        self.iou_threshold = iou_threshold
        self.videos = {}
        self.first_encounters = {}
        self.counts = {band: {"tp": 0, "fp": 0, "fn": 0, "duration_s": 0.0,
                              "evaluated_frames": 0, "episodes": []} for band in BANDS}
        self.excluded_gt = 0
        self.excluded_predictions = 0

    def add_video(self, video_id, monitored_bands, frame_step):
        if video_id in self.videos or not monitored_bands or not set(monitored_bands) <= set(BANDS):
            raise ValueError("Use unique video IDs and explicitly declare monitored distance bands")
        self.videos[video_id] = {"bands": monitored_bands, "frame_step": frame_step}

    def update(self, video_id, frame_index, timestamp_s, exposure_s, truth, predictions):
        video = self.videos[video_id]
        for band in video["bands"]:
            counts = self.counts[band]
            counts["evaluated_frames"] += 1
            if exposure_s is None:
                counts["duration_s"] = None
            elif counts["duration_s"] is not None:
                counts["duration_s"] += exposure_s
        matches = match_boxes(truth, predictions, self.iou_threshold)
        detected = set(matches.values())
        for index, obj in enumerate(truth):
            band = distance_band(obj["distance_m"])
            if band not in video["bands"]:
                self.excluded_gt += 1
                continue
            counts = self.counts[band]
            counts["tp" if index in detected else "fn"] += 1
            key = (video_id, band)
            previous = self.first_encounters.get(key)
            if previous is None:
                previous = {"band": band, "start_s": timestamp_s, "first_detection_s": None}
                counts["episodes"].append(previous)
                self.first_encounters[key] = previous
            if index in detected and previous["first_detection_s"] is None:
                previous["first_detection_s"] = timestamp_s
        for index, prediction in enumerate(predictions):
            if index in matches:
                continue
            band = distance_band(prediction["distance_m"])
            if band in video["bands"]:
                self.counts[band]["fp"] += 1
            else:
                self.excluded_predictions += 1

    def summary(self):
        report = {}
        for band, counts in self.counts.items():
            tp, fp, fn = counts["tp"], counts["fp"], counts["fn"]
            delays = [episode["first_detection_s"] - episode["start_s"]
                      for episode in counts["episodes"] if episode["first_detection_s"] is not None]
            report[band] = {
                "tp": tp, "fp": fp, "fn": fn, "gt_boxes": tp + fn,
                "evaluated_frames": counts["evaluated_frames"],
                "duration_s": counts["duration_s"],
                "detection_rate": tp / (tp + fn) if tp + fn else None,
                "precision": tp / (tp + fp) if tp + fp else None,
                "false_alarms_per_min": fp * 60 / counts["evaluated_frames"] if counts["evaluated_frames"] else None,
                "false_alarms_per_sampled_min": fp * 60 / counts["duration_s"] if counts["duration_s"] else None,
                "time_to_first_detection_s": statistics.median(delays) if delays else None,
                "video_band_episodes": len(counts["episodes"]),
                "detected_episodes": len(delays),
                "never_detected_episodes": len(counts["episodes"]) - len(delays),
            }
        missing = [band for band in BANDS if report[band]["gt_boxes"] == 0]
        return {"complete": not missing, "missing_bands": missing, "bands": report,
                "excluded_gt_boxes": self.excluded_gt,
                "excluded_unmatched_predictions": self.excluded_predictions}
