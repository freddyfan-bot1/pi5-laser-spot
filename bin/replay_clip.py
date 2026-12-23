#!/usr/bin/env python3
"""Run the production detector chain over a recorded /cam clip. Diagnostics only.

Feeds every Nth frame of a clip through the same FeatureAnalyzer +
AlignmentTracker the service uses (so the ring lock, EMA and stable-frames
logic all apply), with the repository config plus optional overrides. Use it
to try a parameter change offline before proposing a deploy.

    python3 bin/replay_clip.py clip.mp4                       # shipped config
    python3 bin/replay_clip.py clip.mp4 --set '{"offset_tolerance_px": 4.0}'
    python3 bin/replay_clip.py clip.mp4 --step 6 --every 2    # 30 fps clip at 5 fps

Record a clip on the N100 (copy, no re-encode):
    ffmpeg -rtsp_transport tcp -i rtsp://192.168.1.109:8554/cam -t 32 -c copy cam.mp4

Prints a status timeline, the status / reason counts and measure() timing.
"""
import argparse
import collections
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "detector"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from laser_config import load_config  # noqa: E402
from laser_cross import CrossTracker  # noqa: E402
from laser_diagnose import AlignmentTracker  # noqa: E402
from laser_features import FeatureAnalyzer  # noqa: E402
from laser_main import prepare_processing_frame  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("clip")
    parser.add_argument("--config", default=os.path.join(ROOT, "config", "detector.json"))
    parser.add_argument("--set", default=None, help="JSON object of config overrides")
    parser.add_argument("--step", type=int, default=6, help="analyse every Nth clip frame")
    parser.add_argument("--every", type=int, default=2, help="print every Nth analysed frame")
    args = parser.parse_args()

    overrides = json.loads(args.set) if args.set else None
    cfg = load_config(args.config, overrides=overrides)
    analyzer, tracker = FeatureAnalyzer(cfg), AlignmentTracker(cfg)
    cross = CrossTracker(cfg) if cfg["cross_detection"]["enabled"] else None
    crosses = collections.Counter()
    cap = cv2.VideoCapture(args.clip)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    statuses, reasons, times = collections.Counter(), collections.Counter(), []
    index = shown = 0
    while True:
        ok, raw = cap.read()
        if not ok:
            break
        index += 1
        if index % args.step:
            continue
        frame = prepare_processing_frame(raw, cfg)
        start = time.perf_counter()
        features = analyzer.measure(frame)
        times.append((time.perf_counter() - start) * 1000.0)
        diagnosis = tracker.update(features)
        statuses[diagnosis.status] += 1
        reasons[str(features.reason)] += 1
        plus = cross.update(frame, features) if cross else None
        if plus:
            crosses[plus.status] += 1
        shown += 1
        if shown % args.every:
            continue
        corrected = diagnosis.corrected_offset_px
        text = "-" if corrected is None else f"({corrected[0]:+5.1f},{corrected[1]:+5.1f}) |{math.hypot(*corrected):4.1f}|"
        hints = ", ".join(f"{f.part} {f.direction} {f.magnitude:.1f}" for f in (diagnosis.findings or ()))
        print(f"t={index / fps:5.1f}s {diagnosis.status:<13} {str(features.reason):<15} corrected={text} "
              f"{'plus=' + plus.status if plus else ''} {hints}")
    if not times:
        print("no frames read")
        return 2
    t = np.array(times)
    print("status", dict(statuses))
    print("reason", dict(reasons))
    if cross:
        print("plus", dict(crosses))
    print(f"measure ms p50={np.percentile(t, 50):.1f} p95={np.percentile(t, 95):.1f} max={t.max():.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
