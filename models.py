"""Shared data models for the transition-removal pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class SegmentKind(Enum):
    KEEP = "keep"
    REMOVE = "remove"


class EncodeStrategy(Enum):
    """How a segment will be processed in the ffmpeg pipeline."""

    STREAM_COPY = "stream_copy"  # CASE A: keyframe-aligned, no generation loss
    REENCODE_BOUNDARY = "reencode_boundary"  # CASE B hybrid: edge GOP padding only
    REENCODE_FULL = "reencode_full"  # FRAME-ACCURATE mode: entire KEEP segment


class BoundaryAlignment(Enum):
    CASE_A = "keyframe_aligned"  # safe for -c copy
    CASE_B = "non_keyframe"  # requires decode/re-encode at edges


@dataclass(frozen=True)
class TimeRange:
    """Inclusive start, exclusive end in seconds."""

    start: float
    end: float

    @property
    def duration(self) -> float:
        return max(0.0, self.end - self.start)

    def overlaps(self, other: TimeRange) -> bool:
        return self.start < other.end and other.start < self.end

    def merge_with(self, other: TimeRange, gap: float = 0.0) -> TimeRange:
        return TimeRange(
            start=min(self.start, other.start),
            end=max(self.end, other.end),
        )


@dataclass
class TransitionHit:
    """A detected repeating transition occurrence."""

    start: float
    end: float
    confidence: float
    method: str = "template"

    def to_range(self) -> TimeRange:
        return TimeRange(self.start, self.end)


@dataclass
class VideoInfo:
    path: str
    duration: float
    fps: float
    width: int
    height: int
    video_codec: str
    audio_codec: str | None
    time_base: float
    nb_frames: int | None = None
    has_audio: bool = True


@dataclass
class GopInfo:
    """GOP structure metadata for a video stream."""

    keyframe_times: list[float] = field(default_factory=list)
    avg_gop_duration: float = 2.0
    max_gop_duration: float = 10.0

    def nearest_keyframe_before(self, t: float) -> float:
        candidates = [k for k in self.keyframe_times if k <= t + 1e-6]
        return candidates[-1] if candidates else 0.0

    def nearest_keyframe_after(self, t: float) -> float:
        candidates = [k for k in self.keyframe_times if k >= t - 1e-6]
        return candidates[0] if candidates else self.keyframe_times[-1] if self.keyframe_times else t

    def is_keyframe(self, t: float, tolerance: float = 0.034) -> bool:
        return any(abs(k - t) <= tolerance for k in self.keyframe_times)

    def gop_at(self, t: float) -> tuple[float, float]:
        """Return (gop_start, gop_end) containing time t."""
        start = self.nearest_keyframe_before(t)
        idx = self.keyframe_times.index(start) if start in self.keyframe_times else -1
        if idx >= 0 and idx + 1 < len(self.keyframe_times):
            end = self.keyframe_times[idx + 1]
        else:
            end = start + self.avg_gop_duration
        return start, end


@dataclass
class AlignedCut:
    """Detection range expanded/analyzed against GOP boundaries."""

    original: TimeRange
    aligned_remove: TimeRange
    start_alignment: BoundaryAlignment
    end_alignment: BoundaryAlignment
    keyframe_start: float
    keyframe_end: float


@dataclass
class TimelineSegment:
    kind: SegmentKind
    range: TimeRange
    strategy: EncodeStrategy = EncodeStrategy.STREAM_COPY
    start_alignment: BoundaryAlignment = BoundaryAlignment.CASE_A
    end_alignment: BoundaryAlignment = BoundaryAlignment.CASE_A
    source_path: str = ""
    index: int = 0

    @property
    def duration(self) -> float:
        return self.range.duration


@dataclass
class EditPlan:
    """Full edit decision list with GOP-aware segment breakdown."""

    input_path: str
    video_info: VideoInfo
    gop: GopInfo
    transitions: list[TransitionHit]
    remove_ranges: list[TimeRange]
    keep_segments: list[TimelineSegment]
    mode: str = "fast"

    def to_edl_dict(self) -> dict[str, Any]:
        return {
            "input": self.input_path,
            "duration": self.video_info.duration,
            "fps": self.video_info.fps,
            "mode": self.mode,
            "transitions": [
                {
                    "start": t.start,
                    "end": t.end,
                    "confidence": t.confidence,
                    "method": t.method,
                }
                for t in self.transitions
            ],
            "remove_ranges": [
                {"start": r.start, "end": r.end} for r in self.remove_ranges
            ],
            "keep_segments": [
                {
                    "start": s.range.start,
                    "end": s.range.end,
                    "strategy": s.strategy.value,
                    "start_alignment": s.start_alignment.value,
                    "end_alignment": s.end_alignment.value,
                }
                for s in self.keep_segments
            ],
        }
