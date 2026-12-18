#!/usr/bin/env python3
"""Measure the offset the live detector reads while the simulator dwells at centre.

Diagnostics / calibration only; nothing in the service imports this. Standard
library only, so it runs on the N100, the Pi or a laptop.

The kiosk simulator returns the green spot exactly onto the 米 centre for a
dwell every 10 s. During a dwell the true offset is (0, 0), so whatever the
detector reads there is the camera-pose bias that `offset_reference_px` is for.

A sample counts as dwell when its raw offset is within --still px of both
neighbours (the spot is not moving) and within --near px of zero.

    python3 bin/dwell_offset.py --api http://192.168.1.109:8091 --seconds 60

Prints the dwell medians of raw_offset_px and corrected_offset_px, and the
offset_reference_px value that would zero the raw median. It never writes
the config: applying a value is a separate, approved deploy step
(docs/DETECTOR_TUNING.md).
"""
import argparse
import json
import math
import statistics
import sys
import time
import urllib.request


def _point(value):
    if isinstance(value, dict) and value.get("x") is not None and value.get("y") is not None:
        return float(value["x"]), float(value["y"])
    return None


def sample(api, seconds, interval):
    url = api.rstrip("/") + "/api/laser/latest"
    rows, seen, end = [], set(), time.monotonic() + seconds
    while time.monotonic() < end:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                row = json.load(response)
        except Exception as error:  # noqa: BLE001 - keep sampling through blips
            print(f"warn: {error}", file=sys.stderr)
            row = None
        if row is not None and row.get("seq") not in seen:
            seen.add(row.get("seq"))
            rows.append(row)
        time.sleep(interval)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--api", default="http://192.168.1.109:8091")
    parser.add_argument("--seconds", type=float, default=60.0)
    parser.add_argument("--interval", type=float, default=0.25)
    parser.add_argument("--still", type=float, default=1.0, help="max px change to a neighbour")
    parser.add_argument("--near", type=float, default=5.0, help="max |raw offset| px")
    args = parser.parse_args()

    rows = sample(args.api, args.seconds, args.interval)
    pts = []
    for row in rows:
        raw = _point(row.get("raw_offset_px")) or _point(row.get("offset_px"))
        cor = _point(row.get("corrected_offset_px")) or raw
        if raw is not None and row.get("valid"):
            pts.append((raw, cor))
    if len(pts) < 3:
        print(f"only {len(pts)} valid samples out of {len(rows)}; is the detector locked?")
        return 2

    dwell = []
    for i in range(1, len(pts) - 1):
        (r0, _), (r1, c1), (r2, _) = pts[i - 1], pts[i], pts[i + 1]
        if (math.dist(r0, r1) < args.still and math.dist(r1, r2) < args.still
                and math.hypot(*r1) < args.near):
            dwell.append((r1, c1))
    reference = rows[-1].get("offset_reference_px")
    print(f"samples {len(rows)}  valid {len(pts)}  dwell {len(dwell)}  current reference {reference}")
    if len(dwell) < 10:
        print("too few dwell samples: sample longer (each 10 s cycle gives ~2 s of dwell)")
        return 3

    def med(values, axis):
        return statistics.median(v[axis] for v in values)

    raw = [d[0] for d in dwell]
    cor = [d[1] for d in dwell]
    raw_m = (med(raw, 0), med(raw, 1))
    cor_m = (med(cor, 0), med(cor, 1))
    spread = (statistics.pstdev(v[0] for v in raw), statistics.pstdev(v[1] for v in raw))
    print(f"dwell raw median       ({raw_m[0]:+.2f}, {raw_m[1]:+.2f})  std ({spread[0]:.2f}, {spread[1]:.2f})")
    print(f"dwell corrected median ({cor_m[0]:+.2f}, {cor_m[1]:+.2f})")
    print(f"suggested offset_reference_px [{round(raw_m[0], 1)}, {round(raw_m[1], 1)}]"
          "  (only adopt an axis whose median is stable across repeated runs)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
