"""Timestamp-based, bounded frame sampling without an ffmpeg executable dependency."""

from pathlib import Path

import cv2
import numpy as np

from .config import ExtractConfig
from .io import save_image, write_json


def extract_frames(video: Path, dataset: Path, cfg: ExtractConfig) -> dict:
    image_dir = dataset / "images"
    if image_dir.exists():
        raise FileExistsError(f"Refusing to mix captures: {image_dir} already exists")
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video}")
    frames, last_gray, sampled = [], None, 0
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Video has no usable FPS metadata; transcode to constant frame rate")
        if cfg.fps > fps:
            raise ValueError(f"Sampling FPS {cfg.fps} exceeds source FPS {fps}")
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        image_dir.mkdir(parents=True)
        index = max(0, round(cfg.start_seconds * fps))
        # OpenCV's random frame seek can fail silently for long-GOP footage,
        # yielding no frames after a nonzero start time.  Decode up to the
        # requested start instead: this costs only CPU preprocessing time and
        # preserves correct frame-index/FPS timing for the dense SfM pass.
        for _ in range(index):
            if not cap.read()[0]:
                break
        next_sample = cfg.start_seconds
        while len(frames) < cfg.max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            timestamp = index / fps
            index += 1
            if cfg.duration_seconds and timestamp >= cfg.start_seconds + cfg.duration_seconds:
                break
            if timestamp + 0.5 / fps < next_sample:
                continue
            next_sample += 1 / cfg.fps
            sampled += 1
            h, w = frame.shape[:2]
            if w > cfg.max_width:
                frame = cv2.resize(
                    frame,
                    (cfg.max_width, round(h * cfg.max_width / w)),
                    interpolation=cv2.INTER_AREA,
                )
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
            difference = (
                float(np.abs(gray.astype(float) - last_gray).mean() / 255)
                if last_gray is not None
                else 1.0
            )
            if blur < cfg.min_blur_score or difference < cfg.min_frame_difference:
                continue
            name = f"frame_{len(frames):06d}.png"
            save_image(image_dir / name, frame)
            frames.append(
                {
                    "file": name,
                    "source_index": index - 1,
                    "seconds": timestamp,
                    "blur_score": blur,
                    "difference": difference,
                }
            )
            last_gray = gray.astype(float)
    finally:
        cap.release()
    if len(frames) < 3:
        raise ValueError("Fewer than three usable frames; inspect the clip and extraction settings")
    report = {
        "source": video.name,
        "source_fps": fps,
        "source_frame_count": total,
        "sampled": sampled,
        "accepted": len(frames),
        "frames": frames,
        "timing_note": "Frame-index/FPS timestamps; use constant-frame-rate footage.",
    }
    write_json(dataset / "frames.json", report)
    return report
