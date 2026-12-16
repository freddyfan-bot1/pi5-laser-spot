#!/usr/bin/env python3
"""Offline smoke run of the alignment detector over a recorded clip.

What this is: the deployed pipeline, driven from frame pixels instead of RTSP.
It opens the clip, samples frames in order, and pushes each sample through the
same `FrameProcessor` / `LatestStore` / `TextRenderer` objects the service uses,
then writes down what the detector said.

What this is not: an accuracy measurement. A recorded clip carries no ground
truth - nobody wrote down where the spot and the cross really were - so the
outputs report *what the detector decided*, never whether it was right.
`summary.json` says so in its own fields (`no_ground_truth`,
`accuracy_not_computed`).

Two deliberate properties:

* No wall clock. Freshness is judged against the clip's own timeline, so the
  same file always produces the same records and a slow host cannot make a
  sample look stale.
* Every sample it takes is measured. `--sample-fps` sets how often frames are
  taken from the clip; the service's separate output/analysis decimation is not
  what this script is checking.

An all-undetermined run is a legitimate result and exits 0: refusing to judge a
frame is the required behaviour, not a failure. Only a clip that cannot be
opened, or that yields no decodable frame, exits nonzero.

    python3 bin/offline_smoke.py INPUT.mp4 --out DIR [--sample-fps 5] \
        [--config PATH] [--font PATH]

`--font` overrides `overlay_font_path` for this run only. The shipped config
names the font confirmed on the deployment Pi, which a development host need
not have; the path actually used is recorded in the summary.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional

import cv2

REPO_DETECTOR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "detector")
if os.path.isdir(REPO_DETECTOR):
    sys.path.insert(0, REPO_DETECTOR)
else:
    # Preserve support for copying only this CLI onto the deployment Pi.
    sys.path.insert(0, "/opt/pi5-laser-spot/detector")

from laser_config import load_config  # noqa: E402
from laser_main import FrameProcessor, prepare_processing_frame  # noqa: E402
from laser_state import LatestStore  # noqa: E402
from laser_text_cjk import FontUnavailableError, TextRenderer  # noqa: E402

SAMPLES_NAME = "samples.jsonl"
SUMMARY_NAME = "summary.json"

# Every key a sample record always carries. An unmeasured factor is null here;
# it is never 0.0 and the key is never dropped.
SAMPLE_KEYS = (
    "sample_index",
    "frame_index",
    "video_time_s",
    "contract_version",
    "seq",
    "status",
    "status_text",
    "valid",
    "stale",
    "reason",
    "findings",
    "confidence",
    "spot_pixel",
    "intersection_pixel",
    "offset_px",
    "filtered_offset_px",
    # raw / reference / corrected together: a recorded corrected offset is only
    # readable against the reference it was corrected by.
    "raw_offset_px",
    "offset_reference_px",
    "corrected_offset_px",
    "cross_a_angle_error_deg",
    "cross_b_angle_error_deg",
    "arms",
    "exposure",
    "diagnostics",
)

NOT_AN_ACCURACY_CLAIM = (
    "Wiring and fail-closed check over recorded pixels. A recorded clip has no "
    "ground truth, so no error, tolerance pass rate or accuracy is computed. "
    "status counts describe what the detector decided, not whether it was right."
)


class VideoClock:
    """The clip's timeline, used where the service uses the wall clock.

    `LatestStore` recomputes freshness at read time against this, so a sample is
    judged against the moment in the video it came from - not against how long
    this script took to get there.
    """

    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the alignment detector over a recorded clip (no accuracy claim).")
    parser.add_argument("input", help="path to the recorded clip")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--sample-fps", type=float, default=5.0,
                        help="frames taken from the clip per second of video (default 5)")
    parser.add_argument("--config", default=None,
                        help="detector config JSON (default: LASER_SPOT_CONFIG or built-in)")
    parser.add_argument("--font", default=None,
                        help="override overlay_font_path for this run only")
    return parser


def sample_step(video_fps: float, sample_fps: float) -> int:
    """How many decoded frames to advance between samples."""
    fps = float(video_fps or 0.0)
    rate = float(sample_fps or 0.0)
    if fps <= 0.0 or rate <= 0.0:
        return 1
    return max(1, int(round(fps / rate)))


def sample_frame_indices(frame_count: int, video_fps: float, sample_fps: float) -> List[int]:
    """Ordered frame indices to sample. Sequential, never shuffled."""
    count = int(frame_count)
    if count <= 0:
        return []
    return list(range(0, count, sample_step(video_fps, sample_fps)))


def annotated_picks(sample_count: int) -> List[int]:
    """Sample indices to save as annotated JPEGs: first, middle, last."""
    count = int(sample_count)
    if count <= 0:
        return []
    return sorted({0, count // 2, count - 1})


def sample_record(sample_index: int, video_time_s: Optional[float],
                  snapshot: Dict[str, Any], frame_index: Optional[int] = None) -> Dict[str, Any]:
    """One published snapshot, flattened for the JSONL. Nulls stay null."""
    diagnostics = snapshot.get("diagnostics") or {}
    record = {
        "sample_index": int(sample_index),
        "frame_index": None if frame_index is None else int(frame_index),
        "video_time_s": None if video_time_s is None else round(float(video_time_s), 4),
        "contract_version": snapshot.get("version"),
        "seq": snapshot.get("seq"),
        "status": snapshot.get("status"),
        "status_text": snapshot.get("status_text"),
        "valid": snapshot.get("valid"),
        "stale": snapshot.get("stale"),
        # Why the detector decided what it decided; null on a clean measurement.
        "reason": diagnostics.get("reason"),
        "findings": snapshot.get("findings"),
        "confidence": snapshot.get("confidence"),
        "spot_pixel": snapshot.get("spot_pixel"),
        "intersection_pixel": snapshot.get("intersection_pixel"),
        "offset_px": snapshot.get("offset_px"),
        "filtered_offset_px": snapshot.get("filtered_offset_px"),
        "raw_offset_px": snapshot.get("raw_offset_px"),
        "offset_reference_px": snapshot.get("offset_reference_px"),
        "corrected_offset_px": snapshot.get("corrected_offset_px"),
        "cross_a_angle_error_deg": snapshot.get("cross_a_angle_error_deg"),
        "cross_b_angle_error_deg": snapshot.get("cross_b_angle_error_deg"),
        "arms": snapshot.get("arms"),
        "exposure": snapshot.get("exposure"),
        "diagnostics": diagnostics,
    }
    return {key: record[key] for key in SAMPLE_KEYS}


def summarise(records: List[Dict[str, Any]], *, input_path: str, sample_fps: float,
              video_fps: float, frame_count: int, frames_read: int,
              font_path: Optional[str], config_path: Optional[str]) -> Dict[str, Any]:
    """Counts only. Nothing here is compared against a truth value."""
    status_counts: Dict[str, int] = {}
    reason_counts: Dict[str, int] = {}
    measured = 0
    for record in records:
        status = record.get("status")
        status_counts[status] = status_counts.get(status, 0) + 1
        reason = record.get("reason")
        if reason is not None:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
        if record.get("valid"):
            measured += 1
    return {
        "input": input_path,
        "config": config_path,
        "overlay_font_path_used": font_path,
        "video_fps": None if not video_fps else round(float(video_fps), 4),
        "video_frame_count": int(frame_count),
        "frames_read": int(frames_read),
        "sample_fps": float(sample_fps),
        "sample_step_frames": sample_step(video_fps, sample_fps),
        "samples": len(records),
        "status_counts": {key: status_counts[key] for key in sorted(status_counts)},
        "reason_counts": {key: reason_counts[key] for key in sorted(reason_counts)},
        "measured_samples": measured,
        "undetermined_samples": status_counts.get("undetermined", 0),
        "any_measured": measured > 0,
        # The two facts that stop this output being read as a validation.
        "no_ground_truth": True,
        "accuracy_not_computed": True,
        "note": NOT_AN_ACCURACY_CLAIM,
    }


def _fail(message: str) -> int:
    print(f"[offline-smoke] {message}", file=sys.stderr)
    return 2


def run(args) -> int:
    overrides = {"overlay_font_path": args.font} if args.font else None
    cfg = load_config(path=args.config, overrides=overrides)

    try:
        # Same fail-fast as the service: no usable CJK font, no run.
        renderer = TextRenderer(cfg)
    except FontUnavailableError as exc:
        return _fail(f"{exc}")

    if not os.path.isfile(args.input):
        return _fail(f"input not readable: {args.input}")
    capture = cv2.VideoCapture(args.input)
    if not capture.isOpened():
        capture.release()
        return _fail(f"cannot open clip: {args.input}")

    video_fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    step = sample_step(video_fps, args.sample_fps)

    clock = VideoClock()
    store = LatestStore(cfg, clock=clock)
    processor = FrameProcessor(cfg, store, renderer)

    records: List[Dict[str, Any]] = []
    jpegs: List[Optional[bytes]] = []
    frames_read = 0
    frame_index = 0
    while True:
        ok, frame = capture.read()
        if not ok or frame is None:
            break
        frames_read += 1
        if frame_index % step == 0:
            sample_index = len(records)
            video_time_s = (frame_index / video_fps) if video_fps > 0.0 else None
            clock.now = video_time_s if video_time_s is not None else sample_index / float(args.sample_fps)
            # Force a measurement on every sample: the scheduler inside
            # FrameProcessor decimates the *service*, which is not under test here.
            tick = sample_index * processor.analysis_interval
            processor.process(prepare_processing_frame(frame, cfg), clock.now, tick)
            snapshot = store.snapshot()
            records.append(sample_record(sample_index, video_time_s, snapshot, frame_index))
            # The annotated JPEG the service would have served for this seq.
            jpegs.append(store.jpeg_for_seq(snapshot["seq"]))
        frame_index += 1
    capture.release()

    if frames_read == 0:
        return _fail(f"no decodable frames in {args.input}")

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, SAMPLES_NAME), "w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    written: List[str] = []
    for pick in annotated_picks(len(records)):
        blob = jpegs[pick]
        if blob is None:
            continue
        name = f"sample_{pick:05d}.jpg"
        with open(os.path.join(args.out, name), "wb") as handle:
            handle.write(blob)
        written.append(name)

    summary = summarise(records, input_path=args.input, sample_fps=args.sample_fps,
                        video_fps=video_fps, frame_count=frame_count, frames_read=frames_read,
                        font_path=renderer.font_path, config_path=args.config)
    summary["annotated_jpegs"] = written
    with open(os.path.join(args.out, SUMMARY_NAME), "w", encoding="utf-8") as handle:
        handle.write(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")

    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    return run(build_parser().parse_args(argv))


if __name__ == "__main__":
    raise SystemExit(main())
