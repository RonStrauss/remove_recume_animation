# Remove Transition Segments (GOP-Aware Hybrid Editor)

Command-line tool that **detects and removes repeating transition clips** (e.g. ~2.4s logo animations between compilation segments) from MP4 files. This is **not** inpainting or watermark removal — transitions are cut out of the timeline entirely.

The hard part is **H.264/H.265 inter-frame compression**: cuts are rarely on keyframes, so naive `ffmpeg -c copy` cannot produce frame-accurate edits. This project implements an industry-style **hybrid pipeline**: stream-copy where GOP boundaries allow, selective re-encode only at misaligned edges (or full segment re-encode in frame-accurate mode).

---

## Video compression background

### I-frames, P-frames, B-frames

| Frame type | Role |
|------------|------|
| **I-frame (Keyframe)** | Self-contained image; decode starts here |
| **P-frame** | Predicted from previous I/P frames |
| **B-frame** | Predicted from frames before and after |

Players decode forward from the nearest **preceding I-frame**. You cannot “start playback” in the middle of a GOP without decoding from that I-frame (or re-encoding).

### What is a GOP?

A **Group of Pictures (GOP)** runs from one **I-frame** to the frame before the next I-frame. Typical GOP length: 1–4 seconds (depends on encoder settings).

### Why `-c copy` fails on arbitrary timestamps

`ffmpeg -ss TIME -i file.mp4 -c copy out.mp4` **does not cut at TIME** unless TIME is on a **keyframe packet boundary**. FFmpeg snaps to the previous keyframe. Result:

- Timeline shifts (content duplicated or skipped)
- Corrupt-looking video until the next I-frame if you force a non-keyframe cut

**Stream copy is only safe when both start and end align to keyframes (CASE A).**

### When re-encoding is required

**Frame-accurate** cuts at arbitrary frame times require **decoding** and **re-encoding** at least the affected GOP regions (CASE B). Re-encoding the **entire** file is unnecessary; this tool re-encodes only:

- **FAST mode**: boundary “padding” windows (±N GOPs) around misaligned KEEP segment edges
- **FRAME-ACCURATE mode**: all KEEP segments (still skips REMOVE regions entirely)

---

## Pipeline overview

```
┌─────────────┐    ┌──────────────────┐    ┌──────────────┐    ┌─────────────────┐
│  Detection  │───▶│  GOP analysis    │───▶│  Segmenter   │───▶│ ffmpeg pipeline │
│  dHash/SSIM │    │  keyframe align  │    │ KEEP / REMOVE  │    │ copy + re-enc   │
└─────────────┘    └──────────────────┘    └──────────────┘    └─────────────────┘
```

### Stage 1 — Decomposition

Timeline split into:

- **KEEP** — content between transitions  
- **REMOVE** — transition ranges (dropped from output)

### Stage 2 — Optimization

| Boundary | Classification | FAST mode action |
|----------|----------------|------------------|
| On keyframe | **CASE A** | `ffmpeg -c copy` |
| Off keyframe | **CASE B** | Re-encode edge GOP window only |
| FRAME-ACCURATE mode | — | Re-encode entire KEEP segment (CRF 16–18, slow preset) |

### Stage 3 — Mux

KEEP parts extracted to temp files → **concat demuxer** → final MP4 (FPS/audio preserved where possible).

---

## Requirements

- **Python 3.10+**
- **ffmpeg** and **ffprobe** on `PATH`
- Dependencies: `pip install -r requirements.txt`

Optional:

- **NVIDIA GPU**: `--nvenc` for re-encode segments  
- **matplotlib**: PNG timeline (`--visualize cuts.png`)

---

## Usage

### Detect only (dry run + EDL)

```bash
python remove_transitions.py \
  --input "cielo_9_2025-12-31_20-04 (1).mp4" \
  --transition-sample transition.mp4 \
  --threshold 0.85 \
  --dry-run \
  --export-edl cuts.json \
  --verbose
```

### FAST hybrid output (recommended)

```bash
python remove_transitions.py \
  --input "cielo_9_2025-12-31_20-04 (1).mp4" \
  --output output_fast.mp4 \
  --transition-sample transition.mp4 \
  --mode fast \
  --gop-padding 1 \
  --verbose
```

### Frame-accurate output

```bash
python remove_transitions.py \
  --input "cielo_9_2025-12-31_20-04 (1).mp4" \
  --output output_exact.mp4 \
  --transition-sample transition.mp4 \
  --mode frame-accurate \
  --crf 17 \
  --preset slow
```

### Manual cut override

Edit `cuts.json` then:

```bash
python remove_transitions.py \
  --input video.mp4 \
  --output out.mp4 \
  --override-edl cuts.json \
  --mode fast
```

Example manual EDL:

```json
{
  "remove_ranges": [
    { "start": 30.0, "end": 33.0 }
  ]
}
```

### Bonus flags

| Flag | Description |
|------|-------------|
| `--visualize timeline.png` | PNG timeline of KEEP/REMOVE |
| `--export-thumbnails ./thumbs` | JPEG midpoint per hit |
| `--compare-export compare.mp4` | Side-by-side before/after (30s) |
| `--nvenc` | NVENC for re-encoded parts |
| `--gop-snap-remove` | Widen REMOVE ranges to keyframe boundaries |

---

## Project layout

| Module | Responsibility |
|--------|----------------|
| `video_reader.py` | ffprobe metadata, keyframe scan, OpenCV frame iteration |
| `transition_detector.py` | dHash template matching + clustered fallback |
| `gop_analyzer.py` | Keyframe index, CASE A/B classification, GOP expand |
| `segmenter.py` | KEEP/REMOVE timeline, hybrid strategy assignment |
| `ffmpeg_pipeline.py` | Stream copy / re-encode / concat |
| `visualize.py` | EDL export, ASCII/PNG timeline |
| `cli.py` | Argument parsing and orchestration |
| `remove_transitions.py` | CLI entry point |

---

## Tradeoffs (explicit)

| Approach | Pros | Cons |
|----------|------|------|
| **Stream copy only** | Fast, lossless | Not frame-accurate; unusable for this problem |
| **Re-encode entire file** | Simple, exact | Slow, generational loss on full runtime |
| **Hybrid (default)** | Fast + minimal loss | Slight quality change at GOP boundaries only |
| **Frame-accurate mode** | Exact cuts on KEEP parts | Slower; only KEEP regions re-encoded |

**Detection** samples at `--sample-fps` (default 6 fps). Lower threshold → more hits (risk false positives). Provide `transition.mp4` for best results.

**GOP padding** (`--gop-padding 1`) adds duration to hybrid **re-encode boundary** windows on KEEP segments. By default, REMOVE ranges use **detected transition times** (frame-accurate intent). Use `--gop-snap-remove` to widen removals to keyframe boundaries (safer for stream copy, removes extra footage at each edge).

---

## Example assets in this repo

- `transition.mp4` — reference transition (~2.37s)  
- `cielo_9_2025-12-31_20-04 (1).mp4` — sample compilation (~612s)  
- Known transition around **00:30–00:33** for validation  

---

## License

MIT — use at your own risk; always keep backups of source footage before batch processing.
