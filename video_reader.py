"""
Frame extraction and ffprobe-based video metadata parsing.

H.264/H.265 store video as Groups of Pictures (GOPs):
  - I-frames (keyframes): self-contained, decode without prior frames
  - P-frames: predict from previous I/P frames
  - B-frames: bidirectional prediction

Stream copy (-c copy) only cuts on packet boundaries; for video that means
keyframes. Cutting at a P/B-frame timestamp without re-encoding causes
players to show garbage until the next I-frame.
"""

from __future__ import annotations

import json
import logging
import subprocess
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from models import VideoInfo

logger = logging.getLogger(__name__)


def _run_ffprobe(args: list[str], input_path: str) -> dict:
    cmd = ["ffprobe", "-v", "quiet", "-print_format", "json", *args, input_path]
    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffprobe failed ({result.returncode}): {result.stderr or result.stdout}"
        )
    return json.loads(result.stdout)


def probe_video(path: str | Path) -> VideoInfo:
    """Parse container/stream metadata via ffprobe."""
    path = str(path)
    data = _run_ffprobe(["-show_format", "-show_streams"], path)

    video = None
    audio = None
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video" and video is None:
            video = stream
        elif stream.get("codec_type") == "audio" and audio is None:
            audio = stream

    if video is None:
        raise ValueError(f"No video stream in {path}")

    fps_parts = video.get("r_frame_rate", "30/1").split("/")
    fps = float(fps_parts[0]) / float(fps_parts[1]) if len(fps_parts) == 2 else 30.0
    tb_parts = video.get("time_base", "1/90000").split("/")
    time_base = float(tb_parts[0]) / float(tb_parts[1]) if len(tb_parts) == 2 else 1 / 90000

    duration = float(data.get("format", {}).get("duration", video.get("duration", 0)))
    nb_frames = video.get("nb_frames")
    if nb_frames is not None:
        nb_frames = int(nb_frames)

    return VideoInfo(
        path=path,
        duration=duration,
        fps=fps,
        width=int(video.get("width", 0)),
        height=int(video.get("height", 0)),
        video_codec=video.get("codec_name", "h264"),
        audio_codec=audio.get("codec_name") if audio else None,
        time_base=time_base,
        nb_frames=nb_frames,
        has_audio=audio is not None,
    )


def extract_keyframe_times(path: str | Path, verbose: bool = False) -> list[float]:
    """
    Return presentation timestamps (seconds) of every I-frame (keyframe).

    Uses ffprobe frame metadata (pict_type == I). MP4 often lacks pkt_pts_time;
    best_effort_timestamp_time is used as the reliable fallback.
    """
    path = str(path)
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "frame=best_effort_timestamp_time,pkt_pts_time,pict_type",
        "-of",
        "csv=p=0",
        path,
    ]
    if verbose:
        logger.info("Scanning keyframes via ffprobe (may take a while)...")

    result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe keyframe scan failed: {result.stderr}")

    keyframes: list[float] = []
    for line in result.stdout.strip().splitlines():
        parts = [p.strip() for p in line.split(",") if p.strip()]
        if len(parts) < 2:
            continue
        pict = parts[-1]
        if pict != "I":
            continue
        pts_candidates = parts[:-1]
        t = None
        for pts_str in pts_candidates:
            try:
                t = float(pts_str)
                break
            except ValueError:
                continue
        if t is not None and t >= 0:
            keyframes.append(t)

    if not keyframes:
        keyframes = [0.0]
    return sorted(set(keyframes))


def iter_frames(
    path: str | Path,
    *,
    start_sec: float = 0.0,
    end_sec: float | None = None,
    sample_fps: float | None = None,
    max_width: int = 320,
) -> Iterator[tuple[float, np.ndarray]]:
    """
    Yield (timestamp_sec, BGR frame) from video using OpenCV.

    If sample_fps is set, skips frames to approximate that rate (faster scan).
    Frames are downscaled to max_width for detection performance.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")

    native_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = 1
    if sample_fps and sample_fps < native_fps:
        step = max(1, int(round(native_fps / sample_fps)))

    if start_sec > 0:
        cap.set(cv2.CAP_PROP_POS_MSEC, start_sec * 1000.0)

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if end_sec is not None and ts >= end_sec:
            break

        if frame_idx % step == 0:
            h, w = frame.shape[:2]
            if w > max_width:
                scale = max_width / w
                frame = cv2.resize(
                    frame,
                    (max_width, int(h * scale)),
                    interpolation=cv2.INTER_AREA,
                )
            yield ts, frame

        frame_idx += 1

    cap.release()


def read_frame_at(path: str | Path, timestamp_sec: float, max_width: int = 320) -> np.ndarray | None:
    """Read a single frame nearest to timestamp_sec."""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_POS_MSEC, timestamp_sec * 1000.0)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return None
    h, w = frame.shape[:2]
    if w > max_width:
        scale = max_width / w
        frame = cv2.resize(frame, (max_width, int(h * scale)), interpolation=cv2.INTER_AREA)
    return frame


def bgr_to_gray(frame: np.ndarray) -> np.ndarray:
    if len(frame.shape) == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
