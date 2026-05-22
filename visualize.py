"""Timeline visualization and EDL export helpers."""

from __future__ import annotations

import json
from pathlib import Path

from models import EditPlan, TimeRange, TransitionHit


def export_edl(plan: EditPlan, path: str | Path) -> None:
    Path(path).write_text(
        json.dumps(plan.to_edl_dict(), indent=2),
        encoding="utf-8",
    )


def render_timeline_ascii(
    duration: float,
    remove_ranges: list[TimeRange],
    transitions: list[TransitionHit],
    width: int = 80,
) -> str:
    """ASCII timeline: '=' keep, 'X' transition/remove."""
    if duration <= 0:
        return ""
    row = ["-"] * width
    for r in remove_ranges:
        s = int((r.start / duration) * width)
        e = int((r.end / duration) * width)
        s = max(0, min(width - 1, s))
        e = max(s + 1, min(width, e))
        for i in range(s, e):
            row[i] = "X"

    lines = [
        "".join(row),
        f"0s{' ' * (width - 12)}{duration:.1f}s",
        f"Transitions detected: {len(transitions)} | Remove ranges: {len(remove_ranges)}",
    ]
    for i, t in enumerate(transitions):
        lines.append(
            f"  [{i}] {t.start:8.2f}s - {t.end:8.2f}s  conf={t.confidence:.3f}  ({t.method})"
        )
    return "\n".join(lines)


def render_timeline_png(
    plan: EditPlan,
    output_path: str | Path,
    height: int = 120,
) -> None:
    """Save a simple PNG timeline (requires matplotlib)."""
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        raise RuntimeError("matplotlib required for PNG timeline (--visualize with .png)")

    duration = plan.video_info.duration
    fig, ax = plt.subplots(figsize=(12, 2))
    ax.set_xlim(0, duration)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Time (seconds)")
    ax.set_yticks([])

    for r in plan.remove_ranges:
        ax.axvspan(r.start, r.end, color="red", alpha=0.5, label="remove")

    for t in plan.transitions:
        ax.axvline(t.start, color="orange", linestyle="--", alpha=0.7)
        ax.axvline(t.end, color="orange", linestyle="--", alpha=0.7)

    for s in plan.keep_segments:
        ax.axvspan(s.range.start, s.range.end, color="green", alpha=0.2)

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), loc="upper right")

    ax.set_title(f"Edit plan ({plan.mode}) — {Path(plan.input_path).name}")
    fig.tight_layout()
    fig.savefig(output_path, dpi=100)
    plt.close(fig)
