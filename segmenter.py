"""
Build KEEP / REMOVE timeline from detected transitions and GOP analysis.

Stage 1 decomposition: alternating KEEP segments (output) and REMOVE segments
(dropped). Stage 2 optimization assigns stream-copy vs re-encode per boundary.
"""

from __future__ import annotations

import logging

from gop_analyzer import GopAnalyzer, _merge_ranges
from models import (
    BoundaryAlignment,
    EditPlan,
    EncodeStrategy,
    GopInfo,
    SegmentKind,
    TimeRange,
    TimelineSegment,
    TransitionHit,
    VideoInfo,
)

logger = logging.getLogger(__name__)


def _dedupe_keep_segments(segments: list[TimelineSegment]) -> list[TimelineSegment]:
    if not segments:
        return []
    cleaned: list[TimelineSegment] = []
    for seg in sorted(segments, key=lambda s: s.range.start):
        if seg.range.duration < 0.05:
            continue
        if cleaned and seg.range.start < cleaned[-1].range.end - 0.02:
            prev = cleaned[-1]
            if seg.range.end <= prev.range.end:
                continue
            cleaned[-1] = TimelineSegment(
                kind=prev.kind,
                range=TimeRange(prev.range.start, seg.range.end),
                strategy=prev.strategy,
                start_alignment=prev.start_alignment,
                end_alignment=seg.end_alignment,
                source_path=prev.source_path,
                index=prev.index,
            )
        else:
            cleaned.append(seg)
    return cleaned


class Segmenter:
    def __init__(
        self,
        video_info: VideoInfo,
        gop: GopInfo,
        gop_analyzer: GopAnalyzer,
        mode: str = "fast",
    ):
        self.video_info = video_info
        self.gop = gop
        self.gop_analyzer = gop_analyzer
        self.mode = mode.lower()

    def build_remove_ranges(
        self,
        transitions: list[TransitionHit],
        *,
        use_gop_snap: bool = False,
    ) -> list[TimeRange]:
        if not transitions:
            return []
        raw = [t.to_range() for t in transitions]
        merged = _merge_ranges(raw, gap=0.2)
        if not use_gop_snap:
            return merged
        _, expanded = self.gop_analyzer.analyze_transitions(transitions)
        return expanded if expanded else merged

    def decompose(
        self,
        remove_ranges: list[TimeRange],
    ) -> list[TimelineSegment]:
        """Split timeline into KEEP and REMOVE segments in order."""
        duration = self.video_info.duration
        if not remove_ranges:
            return [
                TimelineSegment(
                    kind=SegmentKind.KEEP,
                    range=TimeRange(0.0, duration),
                    source_path=self.video_info.path,
                )
            ]

        sorted_remove = sorted(remove_ranges, key=lambda r: r.start)
        segments: list[TimelineSegment] = []
        cursor = 0.0
        idx = 0

        for rem in sorted_remove:
            rem_start = max(0.0, rem.start)
            rem_end = min(duration, rem.end)
            if rem_start > cursor + 0.01:
                segments.append(
                    TimelineSegment(
                        kind=SegmentKind.KEEP,
                        range=TimeRange(cursor, rem_start),
                        source_path=self.video_info.path,
                        index=idx,
                    )
                )
                idx += 1
            segments.append(
                TimelineSegment(
                    kind=SegmentKind.REMOVE,
                    range=TimeRange(rem_start, rem_end),
                    source_path=self.video_info.path,
                    index=idx,
                )
            )
            idx += 1
            cursor = rem_end

        if cursor < duration - 0.01:
            segments.append(
                TimelineSegment(
                    kind=SegmentKind.KEEP,
                    range=TimeRange(cursor, duration),
                    source_path=self.video_info.path,
                    index=idx,
                )
            )
        return segments

    def optimize_keep_segments(
        self, segments: list[TimelineSegment]
    ) -> list[TimelineSegment]:
        """
        Assign encode strategy per KEEP segment.

        FAST (hybrid):
          - CASE A both ends -> STREAM_COPY entire segment
          - CASE B -> split mentally into boundary re-encode + middle copy
            (implemented in ffmpeg_pipeline as sub-segments)

        FRAME-ACCURATE:
          - REENCODE_FULL for every KEEP segment (exact cut points)
        """
        tol = 0.5 / max(self.video_info.fps, 1.0)
        optimized: list[TimelineSegment] = []

        for seg in segments:
            if seg.kind != SegmentKind.KEEP:
                optimized.append(seg)
                continue

            start_al = (
                BoundaryAlignment.CASE_A
                if self.gop.is_keyframe(seg.range.start, tol)
                else BoundaryAlignment.CASE_B
            )
            end_al = (
                BoundaryAlignment.CASE_A
                if self.gop.is_keyframe(seg.range.end, tol)
                else BoundaryAlignment.CASE_B
            )

            if self.mode == "frame-accurate":
                strategy = EncodeStrategy.REENCODE_FULL
            elif start_al == BoundaryAlignment.CASE_A and end_al == BoundaryAlignment.CASE_A:
                strategy = EncodeStrategy.STREAM_COPY
            else:
                strategy = EncodeStrategy.REENCODE_BOUNDARY

            optimized.append(
                TimelineSegment(
                    kind=seg.kind,
                    range=seg.range,
                    strategy=strategy,
                    start_alignment=start_al,
                    end_alignment=end_al,
                    source_path=seg.source_path,
                    index=seg.index,
                )
            )
        return optimized

    def _gop_pad_seconds(self) -> float:
        return self.gop.avg_gop_duration * self.gop_analyzer.gop_padding

    def split_keep_for_hybrid(self, seg: TimelineSegment) -> list[TimelineSegment]:
        """
        Decompose one KEEP segment into [boundary][copy][boundary] when needed.

        Only used in FAST mode for REENCODE_BOUNDARY strategy.
        """
        if seg.strategy != EncodeStrategy.REENCODE_BOUNDARY:
            return [seg]

        r = seg.range
        gop = self.gop
        tol = 0.5 / max(self.video_info.fps, 1.0)
        duration = self.video_info.duration

        start_aligned = gop.is_keyframe(r.start, tol)
        end_aligned = gop.is_keyframe(r.end, tol) or abs(r.end - duration) < tol

        if start_aligned and end_aligned:
            return [
                TimelineSegment(
                    kind=seg.kind,
                    range=r,
                    strategy=EncodeStrategy.STREAM_COPY,
                    start_alignment=BoundaryAlignment.CASE_A,
                    end_alignment=BoundaryAlignment.CASE_A,
                    source_path=seg.source_path,
                    index=seg.index,
                )
            ]

        next_after_start = gop.nearest_keyframe_after(r.start)
        prev_before_end = gop.nearest_keyframe_before(r.end)

        parts: list[TimelineSegment] = []
        idx = seg.index
        copy_start = r.start

        pad = self._gop_pad_seconds()
        if not start_aligned and next_after_start > r.start + 0.01:
            left_end = min(next_after_start + pad, r.end)
            parts.append(
                TimelineSegment(
                    kind=SegmentKind.KEEP,
                    range=TimeRange(r.start, left_end),
                    strategy=EncodeStrategy.REENCODE_FULL,
                    start_alignment=BoundaryAlignment.CASE_B,
                    end_alignment=BoundaryAlignment.CASE_A,
                    source_path=seg.source_path,
                    index=idx,
                )
            )
            idx += 1
            copy_start = left_end

        copy_end = r.end
        if not end_aligned and prev_before_end > copy_start + 0.01:
            copy_end = prev_before_end

        if copy_end > copy_start + 0.05:
            parts.append(
                TimelineSegment(
                    kind=SegmentKind.KEEP,
                    range=TimeRange(copy_start, copy_end),
                    strategy=EncodeStrategy.STREAM_COPY,
                    start_alignment=BoundaryAlignment.CASE_A,
                    end_alignment=BoundaryAlignment.CASE_A,
                    source_path=seg.source_path,
                    index=idx,
                )
            )
            idx += 1

        if not end_aligned and prev_before_end < r.end - 0.01:
            right_start = max(r.start, prev_before_end - pad)
            parts.append(
                TimelineSegment(
                    kind=SegmentKind.KEEP,
                    range=TimeRange(right_start, r.end),
                    strategy=EncodeStrategy.REENCODE_FULL,
                    start_alignment=BoundaryAlignment.CASE_A,
                    end_alignment=BoundaryAlignment.CASE_B,
                    source_path=seg.source_path,
                    index=idx,
                )
            )

        return parts if parts else [seg]

    def build_edit_plan(
        self,
        transitions: list[TransitionHit],
        remove_ranges: list[TimeRange] | None = None,
    ) -> EditPlan:
        if remove_ranges is None:
            remove_ranges = self.build_remove_ranges(transitions)

        all_segments = self.decompose(remove_ranges)
        keep_only = [s for s in all_segments if s.kind == SegmentKind.KEEP]
        optimized = self.optimize_keep_segments(all_segments)

        # Expand hybrid boundary segments for ffmpeg stage
        final_keep: list[TimelineSegment] = []
        for seg in optimized:
            if seg.kind != SegmentKind.KEEP:
                continue
            if self.mode == "fast" and seg.strategy == EncodeStrategy.REENCODE_BOUNDARY:
                final_keep.extend(self.split_keep_for_hybrid(seg))
            else:
                final_keep.append(seg)

        # Drop zero-length or duplicate/overlapping KEEP parts
        final_keep = _dedupe_keep_segments(final_keep)

        return EditPlan(
            input_path=self.video_info.path,
            video_info=self.video_info,
            gop=self.gop,
            transitions=transitions,
            remove_ranges=remove_ranges,
            keep_segments=final_keep,
            mode=self.mode,
        )
