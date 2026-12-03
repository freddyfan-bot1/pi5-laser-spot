#!/usr/bin/env python3
"""Poll /api/laser/latest for a while and report the centre-hit observation.

Prints a JSON report. The cadence it reports is an observation of the detected
spot returning near the camera frame centre within a stated tolerance; it is
not a calibrated geometric measurement.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "detector"))
sys.path.insert(0, "/opt/pi5-laser-spot/detector")

from laser_analysis import analyze_center_hits  # noqa: E402


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Observe centre hits from the laser API.")
    parser.add_argument("--url", default="http://127.0.0.1:8091/api/laser/latest")
    parser.add_argument("--seconds", type=float, default=16.0)
    parser.add_argument("--interval", type=float, default=0.05)
    parser.add_argument("--tolerance", type=float, default=0.05,
                        help="normalized distance from the camera frame centre")
    parser.add_argument("--period", type=float, default=5.0)
    parser.add_argument("--out", default=None)
    args = parser.parse_args(argv)

    samples = []
    errors = 0
    t0 = time.monotonic()
    while time.monotonic() - t0 < args.seconds:
        try:
            with urllib.request.urlopen(args.url, timeout=2) as resp:
                payload = json.loads(resp.read())
            payload["t"] = round(time.monotonic() - t0, 4)
            samples.append(payload)
        except Exception:
            errors += 1
        time.sleep(args.interval)

    report = analyze_center_hits(samples, tolerance=args.tolerance, expected_period_s=args.period)
    report["poll_errors"] = errors
    report["poll_interval_s"] = args.interval
    report["source_url"] = args.url
    seqs = [s.get("seq") for s in samples if s.get("seq") is not None]
    report["seq_first"] = min(seqs) if seqs else None
    report["seq_last"] = max(seqs) if seqs else None
    ages = [s.get("age_ms") for s in samples if isinstance(s.get("age_ms"), int)]
    if ages:
        ordered = sorted(ages)
        report["age_ms_min"] = ordered[0]
        report["age_ms_p50"] = ordered[len(ordered) // 2]
        report["age_ms_max"] = ordered[-1]
    report["stale_samples"] = sum(1 for s in samples if s.get("stale"))

    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            handle.write(text + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
