"""Check the local Python, GPU and video decoding setup without modifying data."""

import sys

import cv2
import numpy as np
import torch
import torchvision
import ultralytics
import yaml

from src.utils.common import ROOT


def main() -> int:
    print(f"Python: {sys.version.split()[0]}")
    print(f"PyTorch: {torch.__version__}; CUDA build: {torch.version.cuda}")
    print(f"torchvision: {torchvision.__version__}; CUDA available: {torch.cuda.is_available()}")
    print(f"OpenCV: {cv2.__version__}; NumPy: {np.__version__}")
    print(f"Ultralytics: {ultralytics.__version__}; PyYAML: {yaml.__version__}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        result = torch.ones((32, 32), device='cuda') @ torch.ones((32, 32), device='cuda')
        torch.cuda.synchronize()
        print(f"CUDA matrix multiplication: {result[0, 0].item():.0f} (expected 32)")
    else:
        print('GPU not available to PyTorch; CPU execution remains available.')

    videos = sorted((ROOT / 'data' / 'videos').glob('*.mp4'))
    if not videos:
        print('No MP4 files found in data/videos.')
    for path in videos:
        capture = cv2.VideoCapture(str(path))
        ok, frame = capture.read()
        fps = capture.get(cv2.CAP_PROP_FPS)
        frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
        capture.release()
        if not ok:
            print(f'FAILED to decode: {path.name}')
            return 1
        print(f'{path.name}: {frame.shape[1]}x{frame.shape[0]}, {fps:.2f} fps, {frames / fps if fps else 0:.1f} s')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
