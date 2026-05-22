"""
ffmpeg orchestration: stream copy, selective re-encode, concat mux.

Stage 3: extract each KEEP sub-segment, then concat demuxer with copy codecs
where possible. Audio is re-cut per segment to stay in sync.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import tempfile
from pathlib import Path

from models import EditPlan, EncodeStrategy, TimelineSegment, VideoInfo
from tqdm import tqdm

logger = logging.getLogger(__name__)


class FfmpegPipeline:
    def __init__(
        self,
        *,
        crf: int = 17,
        preset: str = "slow",
        nvenc: bool = False,
        verbose: bool = False,
    ):
        self.crf = crf
        self.preset = preset
        self.nvenc = nvenc
        self.verbose = verbose
        self._check_ffmpeg()

    @staticmethod
    def _check_ffmpeg() -> None:
        if not shutil.which("ffmpeg"):
            raise RuntimeError("ffmpeg not found in PATH")
        if not shutil.which("ffprobe"):
            raise RuntimeError("ffprobe not found in PATH")

    def _video_encode_args(self, info: VideoInfo) -> list[str]:
        if self.nvenc:
            return [
                "-c:v",
                "h264_nvenc",
                "-preset",
                "p4",
                "-cq",
                str(self.crf),
            ]
        codec = info.video_codec
        vcodec = "libx265" if codec in ("hevc", "h265") else "libx264"
        return [
            "-c:v",
            vcodec,
            "-crf",
            str(self.crf),
            "-preset",
            self.preset,
        ]

    def _run(self, cmd: list[str], label: str = "") -> None:
        if self.verbose:
            logger.info("ffmpeg %s", " ".join(cmd))
        result = subprocess.run(cmd, capture_output=True, text=True)
        if result.returncode != 0:
            raise RuntimeError(
                f"ffmpeg failed ({label}): {result.stderr[-2000:] if result.stderr else result.stdout}"
            )

    def extract_segment(
        self,
        input_path: str,
        segment: TimelineSegment,
        output_path: Path,
        info: VideoInfo,
    ) -> None:
        start = segment.range.start
        end = segment.range.end
        duration = end - start
        if duration <= 0.01:
            return

        output_path.parent.mkdir(parents=True, exist_ok=True)

        if segment.strategy == EncodeStrategy.STREAM_COPY:
            cmd = [
                "ffmpeg",
                "-y",
                "-ss",
                f"{start:.6f}",
                "-to",
                f"{end:.6f}",
                "-i",
                input_path,
                "-map",
                "0:v:0",
                "-map",
                "0:a?",
                "-c",
                "copy",
                "-avoid_negative_ts",
                "make_zero",
                str(output_path),
            ]
        else:
            cmd = [
                "ffmpeg",
                "-y",
                "-ss",
                f"{start:.6f}",
                "-to",
                f"{end:.6f}",
                "-i",
                input_path,
                "-map",
                "0:v:0",
                "-map",
                "0:a?",
                *self._video_encode_args(info),
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(output_path),
            ]
        self._run(cmd, label=f"extract_{segment.index}")

    def concat_segments(self, segment_files: list[Path], output_path: str) -> None:
        if not segment_files:
            raise ValueError("No segments to concatenate")

        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".txt", delete=False, encoding="utf-8"
        ) as f:
            list_path = Path(f.name)
            for p in segment_files:
                escaped = str(p.resolve()).replace("'", "'\\''")
                f.write(f"file '{escaped}'\n")

        cmd = [
            "ffmpeg",
            "-y",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            str(list_path),
            "-c",
            "copy",
            "-movflags",
            "+faststart",
            output_path,
        ]
        try:
            self._run(cmd, label="concat")
        finally:
            list_path.unlink(missing_ok=True)

    def execute_plan(
        self,
        plan: EditPlan,
        output_path: str,
        work_dir: str | Path | None = None,
    ) -> str:
        """Run full pipeline for all KEEP segments."""
        info = plan.video_info
        segments = plan.keep_segments
        if not segments:
            raise ValueError("Edit plan has no KEEP segments")

        tmp_base = Path(work_dir) if work_dir else Path(tempfile.mkdtemp(prefix="remove_trans_"))
        tmp_base.mkdir(parents=True, exist_ok=True)

        part_files: list[Path] = []
        iterator = tqdm(segments, desc="Extracting segments", disable=False)

        for i, seg in enumerate(iterator):
            part = tmp_base / f"part_{i:04d}.mp4"
            self.extract_segment(info.path, seg, part, info)
            if part.exists() and part.stat().st_size > 0:
                part_files.append(part)

        if not part_files:
            raise RuntimeError("No valid segment files produced")

        self.concat_segments(part_files, output_path)
        logger.info("Wrote output: %s (%d segments)", output_path, len(part_files))
        return output_path

    def export_comparison(
        self,
        input_path: str,
        output_path: str,
        compare_path: str,
        duration: float = 30.0,
    ) -> None:
        """Side-by-side before/after clip (first N seconds of output timeline)."""
        cmd = [
            "ffmpeg",
            "-y",
            "-i",
            input_path,
            "-i",
            output_path,
            "-filter_complex",
            f"[0:v]trim=0:{duration},setpts=PTS-STARTPTS[left];"
            f"[1:v]trim=0:{duration},setpts=PTS-STARTPTS[right];"
            f"[left][right]hstack=inputs=2[out]",
            "-map",
            "[out]",
            "-map",
            "1:a?",
            "-c:v",
            "libx264",
            "-crf",
            "20",
            "-preset",
            "fast",
            "-c:a",
            "aac",
            "-shortest",
            compare_path,
        ]
        self._run(cmd, label="compare")
