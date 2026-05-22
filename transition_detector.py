"""
Detect repeating transition segments via perceptual hashing and template matching.

Transitions are ~2.4s, visually identical across occurrences. We compare sampled
frames against a reference clip (--transition-sample) using dHash + normalized
cross-correlation on grayscale thumbnails.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
from tqdm import tqdm

from models import TimeRange, TransitionHit, VideoInfo
from video_reader import bgr_to_gray, iter_frames, probe_video, read_frame_at

logger = logging.getLogger(__name__)


def dhash(frame: np.ndarray, hash_size: int = 8) -> np.ndarray:
    """Difference hash: 64-bit feature robust to minor compression noise."""
    gray = bgr_to_gray(frame)
    resized = _resize_gray(gray, hash_size + 1, hash_size)
    diff = resized[:, 1:] > resized[:, :-1]
    return diff.flatten()


def hamming_similarity(a: np.ndarray, b: np.ndarray) -> float:
    if a.size != b.size:
        return 0.0
    matches = np.sum(a == b)
    return float(matches) / float(a.size)


def _resize_gray(gray: np.ndarray, w: int, h: int) -> np.ndarray:
    import cv2

    return cv2.resize(gray, (w, h), interpolation=cv2.INTER_AREA)


class TransitionDetector:
    def __init__(
        self,
        threshold: float = 0.85,
        sample_fps: float = 6.0,
        min_duration: float = 1.8,
        max_duration: float = 3.5,
        merge_gap: float = 0.5,
    ):
        self.threshold = threshold
        self.sample_fps = sample_fps
        self.min_duration = min_duration
        self.max_duration = max_duration
        self.merge_gap = merge_gap

    def load_reference_hashes(self, sample_path: str | Path) -> tuple[list[np.ndarray], float]:
        """Build per-frame dHash sequence from transition sample clip."""
        info = probe_video(sample_path)
        hashes: list[np.ndarray] = []
        for _ts, frame in iter_frames(sample_path, sample_fps=self.sample_fps):
            hashes.append(dhash(frame))
        if not hashes:
            raise ValueError(f"No frames extracted from transition sample: {sample_path}")
        duration = info.duration
        return hashes, duration

    def _window_similarity(
        self, ref_hashes: list[np.ndarray], window: list[np.ndarray]
    ) -> float:
        if len(window) < len(ref_hashes) // 2:
            return 0.0
        n = min(len(ref_hashes), len(window))
        scores = [
            hamming_similarity(ref_hashes[i], window[i])
            for i in range(n)
        ]
        return float(np.mean(scores)) if scores else 0.0

    def detect_with_template(
        self,
        video_path: str | Path,
        ref_hashes: list[np.ndarray],
        ref_duration: float,
        *,
        video_info: VideoInfo | None = None,
        verbose: bool = False,
    ) -> list[TransitionHit]:
        """
        Aligned sliding-window match: compare ref_hashes[i] to video frame i
        in a fixed-length deque. When mean similarity stays above threshold for
        roughly ref_duration, record a TransitionHit.
        """
        video_path = str(video_path)
        info = video_info or probe_video(video_path)
        ref_len = len(ref_hashes)
        window: list[tuple[float, np.ndarray]] = []
        hits: list[TransitionHit] = []
        in_match = False
        match_start = 0.0
        match_scores: list[float] = []

        frame_iter = iter_frames(
            video_path,
            sample_fps=self.sample_fps,
            end_sec=info.duration,
        )
        total_est = int(info.duration * self.sample_fps)
        iterator = tqdm(frame_iter, total=total_est, desc="Scanning frames", disable=not verbose)

        for ts, frame in iterator:
            h = dhash(frame)
            window.append((ts, h))
            if len(window) < ref_len:
                continue
            if len(window) > ref_len:
                window.pop(0)

            scores = [
                hamming_similarity(ref_hashes[i], window[i][1])
                for i in range(ref_len)
            ]
            sim = float(np.mean(scores))

            if sim >= self.threshold:
                if not in_match:
                    in_match = True
                    match_start = window[0][0]
                    match_scores = []
                match_scores.append(sim)
            elif in_match:
                match_end = window[-1][0]
                dur = match_end - match_start
                if self.min_duration <= dur <= self.max_duration + 0.5:
                    conf = float(np.mean(match_scores)) if match_scores else self.threshold
                    hits.append(
                        TransitionHit(
                            start=max(0.0, match_start - 0.15),
                            end=match_end + 0.15,
                            confidence=conf,
                            method="template_dhash",
                        )
                    )
                in_match = False
                match_scores = []

        if in_match and len(window) == ref_len:
            match_end = window[-1][0]
            dur = match_end - match_start
            if self.min_duration <= dur <= self.max_duration + 0.5:
                conf = float(np.mean(match_scores)) if match_scores else self.threshold
                hits.append(
                    TransitionHit(
                        start=max(0.0, match_start - 0.15),
                        end=match_end + 0.15,
                        confidence=conf,
                        method="template_dhash",
                    )
                )

        return self._merge_hits(hits)

    def detect_clustered(
        self,
        video_path: str | Path,
        *,
        video_info: VideoInfo | None = None,
        verbose: bool = False,
    ) -> list[TransitionHit]:
        """
        Fallback: find frames with near-identical dHash clusters repeating
        at similar intervals (no sample required).
        """
        video_path = str(video_path)
        info = video_info or probe_video(video_path)
        entries: list[tuple[float, np.ndarray]] = []
        for ts, frame in tqdm(
            iter_frames(video_path, sample_fps=self.sample_fps),
            desc="Cluster scan",
            disable=not verbose,
        ):
            entries.append((ts, dhash(frame)))

        if len(entries) < 10:
            return []

        # Group by hash bucket (exact match on 64 bits)
        buckets: dict[bytes, list[float]] = {}
        for ts, h in entries:
            key = h.tobytes()
            buckets.setdefault(key, []).append(ts)

        hits: list[TransitionHit] = []
        for _key, times in buckets.items():
            if len(times) < 3:
                continue
            times = sorted(times)
            # consecutive times in same bucket => transition interior frames
            groups: list[list[float]] = [[times[0]]]
            for t in times[1:]:
                if t - groups[-1][-1] < 0.6:
                    groups[-1].append(t)
                else:
                    groups.append([t])
            for g in groups:
                dur = g[-1] - g[0]
                if self.min_duration <= dur <= self.max_duration:
                    hits.append(
                        TransitionHit(
                            start=g[0],
                            end=g[-1],
                            confidence=0.9,
                            method="cluster_dhash",
                        )
                    )
        return self._merge_hits(hits)

    def _merge_hits(self, hits: list[TransitionHit]) -> list[TransitionHit]:
        if not hits:
            return []
        hits = sorted(hits, key=lambda h: h.start)
        merged: list[TransitionHit] = [hits[0]]
        for h in hits[1:]:
            last = merged[-1]
            if h.start <= last.end + self.merge_gap:
                merged[-1] = TransitionHit(
                    start=last.start,
                    end=max(last.end, h.end),
                    confidence=max(last.confidence, h.confidence),
                    method=last.method,
                )
            else:
                merged.append(h)
        return merged

    def export_thumbnails(
        self,
        video_path: str,
        hits: list[TransitionHit],
        output_dir: str | Path,
    ) -> list[str]:
        import cv2

        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        paths: list[str] = []
        for i, hit in enumerate(hits):
            mid = (hit.start + hit.end) / 2.0
            frame = read_frame_at(video_path, mid, max_width=640)
            if frame is None:
                continue
            out = output_dir / f"transition_{i:03d}_{mid:.2f}s.jpg"
            cv2.imwrite(str(out), frame)
            paths.append(str(out))
        return paths


def load_edl_overrides(path: str | Path) -> list[TimeRange]:
    """Load manual remove ranges from JSON EDL."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    ranges: list[TimeRange] = []
    for key in ("remove_ranges", "transitions"):
        if key not in data:
            continue
        for item in data[key]:
            ranges.append(TimeRange(float(item["start"]), float(item["end"])))
        break
    return ranges
