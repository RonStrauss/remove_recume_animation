"""
GOP (Group of Pictures) boundary analysis for hybrid editing.

A GOP begins with an I-frame (keyframe) and contains P/B frames until the next
I-frame. Stream-copy cuts must align to I-frame timestamps; otherwise ffmpeg
snaps to the prior keyframe and the timeline drifts, or shows corrupt frames.

This module classifies cut boundaries as CASE A (keyframe-aligned, stream copy
safe) or CASE B (non-keyframe, requires decode/re-encode at edges).
"""

from __future__ import annotations

import logging
from pathlib import Path

from models import (
    AlignedCut,
    BoundaryAlignment,
    GopInfo,
    TimeRange,
    TransitionHit,
    VideoInfo,
)
from video_reader import extract_keyframe_times, probe_video

logger = logging.getLogger(__name__)


class GopAnalyzer:
    def __init__(
        self,
        video_info: VideoInfo,
        keyframe_times: list[float] | None = None,
        gop_padding: int = 1,
        keyframe_tolerance: float | None = None,
    ):
        self.video_info = video_info
        self.gop_padding = max(0, gop_padding)
        self.keyframe_tolerance = keyframe_tolerance or (0.5 / max(video_info.fps, 1.0))
        self._keyframes = keyframe_times

    @classmethod
    def from_path(
        cls,
        path: str | Path,
        gop_padding: int = 1,
        verbose: bool = False,
    ) -> GopAnalyzer:
        info = probe_video(path)
        kf = extract_keyframe_times(path, verbose=verbose)
        return cls(info, kf, gop_padding=gop_padding)

    @property
    def keyframes(self) -> list[float]:
        if self._keyframes is None:
            self._keyframes = extract_keyframe_times(self.video_info.path)
        return self._keyframes

    def build_gop_info(self) -> GopInfo:
        kf = self.keyframes
        gaps = [kf[i + 1] - kf[i] for i in range(len(kf) - 1)] if len(kf) > 1 else [2.0]
        avg = sum(gaps) / len(gaps) if gaps else 2.0
        return GopInfo(
            keyframe_times=kf,
            avg_gop_duration=avg,
            max_gop_duration=max(gaps) if gaps else 10.0,
        )

    def _alignment(self, t: float, gop: GopInfo) -> BoundaryAlignment:
        if gop.is_keyframe(t, self.keyframe_tolerance):
            return BoundaryAlignment.CASE_A
        return BoundaryAlignment.CASE_B

    def expand_to_gop_boundaries(self, time_range: TimeRange) -> TimeRange:
        """
        Expand a detected transition to a keyframe-aligned REMOVE span.

        KEEP regions must end/start on I-frames for stream copy. So the removed
        gap runs from the last keyframe at/before transition start to the first
        keyframe at/after transition end, plus optional --gop-padding keyframes.
        """
        gop = self.build_gop_info()
        kf = gop.keyframe_times
        if not kf:
            return time_range

        start_idx = _index_at_or_before(kf, time_range.start)
        end_idx = _index_at_or_after(kf, time_range.end)

        # Snap only to containing keyframes (padding is for re-encode edges, not here)
        expanded_start = kf[start_idx]
        if end_idx + 1 < len(kf):
            expanded_end = kf[end_idx + 1]
        else:
            expanded_end = min(self.video_info.duration, time_range.end + gop.avg_gop_duration)
        expanded_end = min(expanded_end, self.video_info.duration)

        if expanded_end <= expanded_start:
            expanded_end = min(
                self.video_info.duration,
                expanded_start + max(time_range.duration, gop.avg_gop_duration * 0.5),
            )

        return TimeRange(expanded_start, expanded_end)

    def analyze_cut(self, time_range: TimeRange) -> AlignedCut:
        gop = self.build_gop_info()
        aligned = self.expand_to_gop_boundaries(time_range)
        return AlignedCut(
            original=time_range,
            aligned_remove=aligned,
            start_alignment=self._alignment(time_range.start, gop),
            end_alignment=self._alignment(time_range.end, gop),
            keyframe_start=gop.nearest_keyframe_before(time_range.start),
            keyframe_end=gop.nearest_keyframe_after(time_range.end),
        )

    def analyze_transitions(
        self, hits: list[TransitionHit]
    ) -> tuple[list[AlignedCut], list[TimeRange]]:
        """Return aligned cut metadata and merged remove ranges."""
        if not hits:
            return [], []

        ranges = [h.to_range() for h in hits]
        merged = _merge_ranges(ranges, gap=0.15)
        aligned_cuts = [self.analyze_cut(r) for r in merged]
        remove_ranges = _merge_ranges(
            [c.aligned_remove for c in aligned_cuts], gap=0.05
        )
        return aligned_cuts, remove_ranges

    def snap_to_keyframe(self, t: float, direction: str = "before") -> float:
        gop = self.build_gop_info()
        if direction == "before":
            return gop.nearest_keyframe_before(t)
        return gop.nearest_keyframe_after(t)


def _index_at_or_before(kf: list[float], t: float) -> int:
    idx = 0
    for i, k in enumerate(kf):
        if k <= t + 1e-6:
            idx = i
    return idx


def _index_at_or_after(kf: list[float], t: float) -> int:
    for i, k in enumerate(kf):
        if k >= t - 1e-6:
            return i
    return len(kf) - 1


def _merge_ranges(ranges: list[TimeRange], gap: float = 0.0) -> list[TimeRange]:
    if not ranges:
        return []
    sorted_ranges = sorted(ranges, key=lambda r: r.start)
    merged: list[TimeRange] = [sorted_ranges[0]]
    for r in sorted_ranges[1:]:
        last = merged[-1]
        if r.start <= last.end + gap:
            merged[-1] = TimeRange(last.start, max(last.end, r.end))
        else:
            merged.append(r)
    return merged
