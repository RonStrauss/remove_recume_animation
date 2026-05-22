"""
Command-line interface for GOP-aware transition removal.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from ffmpeg_pipeline import FfmpegPipeline
from gop_analyzer import GopAnalyzer
from segmenter import Segmenter
from transition_detector import TransitionDetector, load_edl_overrides
from video_reader import probe_video
from visualize import export_edl, render_timeline_ascii, render_timeline_png
from gop_analyzer import _merge_ranges as _merge_remove_for_stats

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "Remove repeating transition/watermark segments from MP4 compilations "
            "using detection + GOP-aware hybrid ffmpeg editing."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python remove_transitions.py --input video.mp4 --transition-sample transition.mp4 \\
      --dry-run --export-edl cuts.json --verbose

  python remove_transitions.py --input video.mp4 --output out.mp4 \\
      --transition-sample transition.mp4 --mode fast --gop-padding 1

  python remove_transitions.py --input video.mp4 --output out.mp4 \\
      --override-edl cuts.json --mode frame-accurate --crf 17
""",
    )
    p.add_argument("--input", "-i", required=True, help="Source MP4")
    p.add_argument("--output", "-o", help="Output MP4 path")
    p.add_argument(
        "--transition-sample",
        "-t",
        help="Reference transition clip (~2.4s) for template matching",
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=0.85,
        help="Similarity threshold for dHash matching (0-1, default 0.85)",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Detection and GOP analysis only; no ffmpeg output",
    )
    p.add_argument("--export-edl", metavar="PATH", help="Write edit decision list JSON")
    p.add_argument(
        "--override-edl",
        metavar="PATH",
        help="Use manual remove ranges from JSON (skips auto detection)",
    )
    p.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")
    p.add_argument(
        "--gop-padding",
        type=int,
        default=1,
        help="Extra GOP duration padding on hybrid re-encode boundaries (default 1)",
    )
    p.add_argument(
        "--mode",
        choices=["fast", "frame-accurate"],
        default="fast",
        help="fast=hybrid stream copy; frame-accurate=re-encode KEEP segments",
    )
    p.add_argument(
        "--sample-fps",
        type=float,
        default=6.0,
        help="Frame sampling rate for detection (default 6)",
    )
    p.add_argument("--crf", type=int, default=17, help="CRF for re-encode (16-18 recommended)")
    p.add_argument(
        "--preset",
        default="slow",
        help="x264/x265 preset for re-encode (default slow)",
    )
    p.add_argument(
        "--nvenc",
        action="store_true",
        help="Use NVIDIA NVENC for re-encode segments",
    )
    p.add_argument(
        "--visualize",
        metavar="PATH",
        help="Timeline output: .png image or print ASCII if omitted path ends with .txt",
    )
    p.add_argument(
        "--export-thumbnails",
        metavar="DIR",
        help="Save midpoint frame JPEG per detected transition",
    )
    p.add_argument(
        "--compare-export",
        metavar="PATH",
        help="Side-by-side before/after MP4 (requires --output)",
    )
    p.add_argument(
        "--gop-snap-remove",
        action="store_true",
        help="Expand REMOVE ranges to keyframe boundaries (wider cuts, safer for stream copy)",
    )
    p.add_argument(
        "--work-dir",
        metavar="DIR",
        help="Temp directory for segment files (default: system temp)",
    )
    return p


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def run(args: argparse.Namespace) -> int:
    configure_logging(args.verbose)
    input_path = Path(args.input).resolve()
    if not input_path.exists():
        logger.error("Input not found: %s", input_path)
        return 1

    info = probe_video(input_path)
    logger.info(
        "Input: %.1fs, %dx%d, %.3f fps, codec=%s",
        info.duration,
        info.width,
        info.height,
        info.fps,
        info.video_codec,
    )

    # --- Detection ---
    if args.override_edl:
        remove_ranges = load_edl_overrides(args.override_edl)
        transitions = []
        logger.info("Loaded %d manual remove ranges from %s", len(remove_ranges), args.override_edl)
    else:
        detector = TransitionDetector(
            threshold=args.threshold,
            sample_fps=args.sample_fps,
            min_duration=1.8,
            max_duration=3.5,
        )
        if args.transition_sample:
            ref_hashes, ref_dur = detector.load_reference_hashes(args.transition_sample)
            logger.info(
                "Reference transition: %.2fs, %d hash frames",
                ref_dur,
                len(ref_hashes),
            )
            transitions = detector.detect_with_template(
                input_path,
                ref_hashes,
                ref_dur,
                video_info=info,
                verbose=args.verbose,
            )
        else:
            logger.warning("No --transition-sample; using clustered dHash detection")
            transitions = detector.detect_clustered(
                input_path, video_info=info, verbose=args.verbose
            )

        logger.info("Detected %d transition occurrence(s)", len(transitions))

    if args.export_thumbnails and transitions:
        detector = TransitionDetector(threshold=args.threshold)
        paths = detector.export_thumbnails(
            str(input_path), transitions, args.export_thumbnails
        )
        logger.info("Exported %d thumbnails to %s", len(paths), args.export_thumbnails)

    # --- GOP analysis ---
    gop_analyzer = GopAnalyzer.from_path(
        input_path, gop_padding=args.gop_padding, verbose=args.verbose
    )
    gop = gop_analyzer.build_gop_info()
    logger.info(
        "GOP: %d keyframes, avg GOP %.2fs, max %.2fs",
        len(gop.keyframe_times),
        gop.avg_gop_duration,
        gop.max_gop_duration,
    )

    if not args.override_edl:
        aligned_cuts, gop_remove = gop_analyzer.analyze_transitions(transitions)
        for i, cut in enumerate(aligned_cuts):
            logger.info(
                "Cut %d: orig %.2f-%.2f | keyframe snap %.2f-%.2f | start=%s end=%s",
                i,
                cut.original.start,
                cut.original.end,
                cut.aligned_remove.start,
                cut.aligned_remove.end,
                cut.start_alignment.value,
                cut.end_alignment.value,
            )
        remove_ranges = (
            gop_remove if args.gop_snap_remove else [t.to_range() for t in transitions]
        )
    else:
        remove_ranges = (
            [gop_analyzer.expand_to_gop_boundaries(r) for r in remove_ranges]
            if args.gop_snap_remove
            else remove_ranges
        )

    segmenter = Segmenter(info, gop, gop_analyzer, mode=args.mode)
    plan = segmenter.build_edit_plan(transitions, remove_ranges=remove_ranges)
    plan.mode = args.mode

    # Report strategies
    for seg in plan.keep_segments:
        logger.info(
            "KEEP %.2f-%.2f (%s) start=%s end=%s",
            seg.range.start,
            seg.range.end,
            seg.strategy.value,
            seg.start_alignment.value,
            seg.end_alignment.value,
        )

    total_keep = sum(s.range.duration for s in plan.keep_segments)
    total_remove = sum(r.duration for r in plan.remove_ranges)
    merged_remove = sum(
        r.duration
        for r in _merge_remove_for_stats(plan.remove_ranges)
    )
    logger.info(
        "Timeline: keep %.1fs, remove %.1fs (%.1f%% removed, %d KEEP parts)",
        total_keep,
        merged_remove,
        100.0 * merged_remove / max(info.duration, 0.01),
        len(plan.keep_segments),
    )

    if args.export_edl:
        export_edl(plan, args.export_edl)
        logger.info("Wrote EDL: %s", args.export_edl)

    timeline_txt = render_timeline_ascii(
        info.duration, plan.remove_ranges, plan.transitions
    )
    print(timeline_txt)

    if args.visualize:
        viz_path = Path(args.visualize)
        if viz_path.suffix.lower() in (".png", ".jpg", ".jpeg"):
            render_timeline_png(plan, viz_path)
            logger.info("Wrote timeline PNG: %s", viz_path)
        else:
            viz_path.write_text(timeline_txt, encoding="utf-8")
            logger.info("Wrote timeline text: %s", viz_path)

    if args.dry_run:
        logger.info("Dry run complete — no output file written")
        return 0

    if not args.output:
        logger.error("--output is required unless --dry-run")
        return 1

    pipeline = FfmpegPipeline(
        crf=args.crf,
        preset=args.preset,
        nvenc=args.nvenc,
        verbose=args.verbose,
    )
    pipeline.execute_plan(plan, args.output, work_dir=args.work_dir)

    if args.compare_export:
        pipeline.export_comparison(
            str(input_path), args.output, args.compare_export, duration=30.0
        )
        logger.info("Wrote comparison: %s", args.compare_export)

    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return run(args)
    except Exception as exc:
        logger.exception("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
