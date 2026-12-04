"""Extract full-resolution JPEGs and frame indices for train, val and held-out test."""

import argparse
import csv
from pathlib import Path

import cv2


ROOT = Path(__file__).resolve().parent.parent
VIDEOS = {"8968356": "train", "5382494": "train", "8457857": "val", "3405804": "train",
          "13722965": "test", "14307693": "test"}
INTERVALS = {"train": 0.9, "val": 0.8, "test": 0.2}


def positive_float(value):
    number = float(value)
    if not 0 < number < float("inf"):
        raise argparse.ArgumentTypeError("Interval must be a positive finite number")
    return number


def quality_value(value):
    number = int(value)
    if not 1 <= number <= 100:
        raise argparse.ArgumentTypeError("JPEG quality must be between 1 and 100")
    return number


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for split, interval in INTERVALS.items():
        parser.add_argument(f"--{split}-interval", type=positive_float, default=interval,
                            help=f"Seconds between {split} frames (default: {interval})")
    parser.add_argument("--interval", type=positive_float, help="Override the interval for all selected splits")
    parser.add_argument("--splits", nargs="+", choices=tuple(INTERVALS), default=list(INTERVALS))
    parser.add_argument("--quality", type=quality_value, default=95, help="JPEG quality 1-100 (default: 95)")
    parser.add_argument("--videos-dir", type=Path, default=ROOT / "data" / "videos")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data" / "dataset" / "images")
    parser.add_argument("--dry-run", action="store_true", help="Show sampling counts without saving frames")
    parser.add_argument("--max-frames-per-video", type=int,
                        help="Increase the uniform frame step to save at most this many frames across each video")
    args = parser.parse_args()
    if args.max_frames_per_video is not None and args.max_frames_per_video < 1:
        parser.error("--max-frames-per-video must be positive")

    # Preflight every selected input and destination before writing any images.
    plan = []
    expected = dict.fromkeys(INTERVALS, 0)
    for video_id, split in VIDEOS.items():
        if split not in args.splits:
            continue
        matches = sorted(path for path in args.videos_dir.glob("*.mp4")
                         if path.stem == video_id or path.stem.startswith((video_id + "-", video_id + "_")))
        if len(matches) != 1:
            parser.error(f"Expected one MP4 for {video_id}; found {len(matches)} in {args.videos_dir}")
        output = args.output_dir / split
        if ((args.output_dir / f"{video_id}_frames.csv").exists() or
                any(output.glob(f"{video_id}_t*.jpg"))):
            parser.error(f"Frames/CSV already exist for {video_id}; use a new --output-dir to avoid mixing samples")
        capture = cv2.VideoCapture(str(matches[0]))
        try:
            if not capture.isOpened():
                parser.error(f"Cannot open {matches[0]}")
            fps = capture.get(cv2.CAP_PROP_FPS)
            frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        finally:
            capture.release()
        if not 0 < fps < float("inf") or frame_count <= 0:
            parser.error(f"Invalid FPS/frame count: {matches[0]}")
        interval = args.interval if args.interval is not None else getattr(args, f"{split}_interval")
        # A fixed integer step also matches evaluate.py's uniformly sampled GT.
        step = max(1, round(interval * fps))
        if args.max_frames_per_video is not None:
            step = max(step, (frame_count + args.max_frames_per_video - 1) // args.max_frames_per_video)
        count = (frame_count + step - 1) // step
        expected[split] += count
        plan.append((video_id, split, matches[0], fps, frame_count, step))
        print(f"{video_id} -> {split}: every {step} frames ({step / fps:.4f}s), expected {count} images")
    print(f"Expected by split: {expected}; total {sum(expected.values())}")
    if args.dry_run:
        return 0

    total_count = total_bytes = 0
    for video_id, split, source, fps, frame_count, step in plan:
        capture = cv2.VideoCapture(str(source))
        if not capture.isOpened():
            capture.release()
            raise RuntimeError(f"Cannot open {source}")
        output = args.output_dir / split
        output.mkdir(parents=True, exist_ok=True)
        frame_index = count = size = 0
        try:
            csv_path = args.output_dir / f"{video_id}_frames.csv"
            with csv_path.open("x", newline="", encoding="utf-8") as mapping:
                writer = csv.DictWriter(mapping, fieldnames=["image", "frame_index", "timestamp_s", "fps",
                                                            "frame_step", "width", "height", "source_video"])
                writer.writeheader()
                # grab() advances sequentially; retrieve() converts only selected frames to BGR.
                while capture.grab():
                    if frame_index % step == 0:
                        ok, frame = capture.retrieve()
                        if not ok:
                            raise RuntimeError(f"Cannot decode {source} frame {frame_index}")
                        timestamp_ms = round(frame_index * 1000 / fps)
                        path = output / f"{video_id}_t{timestamp_ms:09d}.jpg"
                        success, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, args.quality])
                        if not success:
                            raise RuntimeError(f"Could not encode {path}")
                        with path.open("xb") as file:
                            file.write(encoded.tobytes())
                        writer.writerow({"image": path.relative_to(args.output_dir).as_posix(),
                                         "frame_index": frame_index, "timestamp_s": frame_index / fps,
                                         "fps": fps, "frame_step": step, "width": frame.shape[1],
                                         "height": frame.shape[0], "source_video": source.name})
                        count += 1
                        size += path.stat().st_size
                    frame_index += 1
        finally:
            capture.release()
        if frame_index != frame_count:
            raise RuntimeError(f"Incomplete video: decoded {frame_index} of {frame_count} frames from {source}")
        total_count += count
        total_bytes += size
        print(f"{video_id} -> {split}: saved {count}, {size / 1024**2:.1f} MiB; mapping: {csv_path.name}")
    print(f"Total: saved {total_count}, {total_bytes / 1024**2:.1f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
