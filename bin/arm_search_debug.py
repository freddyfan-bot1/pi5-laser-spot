#!/usr/bin/env python3
"""Draw what the arm search saw in one frame of a clip. Diagnostics only.

This is a development tool, not part of the service. Nothing here is imported
by `laser_main`, so the published /laser stream cannot render any of it; the
overlay the operator sees stays exactly what `laser_overlay` draws.

It renders, over the analysed region of one frame:

  * the measured spot and its centre
  * the annulus the line search was allowed to use - the disc derived from the
    spot's own size, minus the hole punched over the spot itself
  * the arm-ridge mask actually fed to Hough
  * each accepted arm, with its nominal slot and measured angle
  * the least-squares intersection, and the spot-to-intersection offset

    python3 bin/arm_search_debug.py INPUT.mp4 --frame N --out PATH [--config P]
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from typing import Any, Dict

import cv2
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "detector"))

from laser_config import load_config  # noqa: E402
from laser_exposure import assess_exposure, region_of_interest, to_gray  # noqa: E402
from laser_main import prepare_processing_frame  # noqa: E402
import laser_features as F  # noqa: E402

# BGR, one per nominal arm slot.
ARM_COLOURS = {0.0: (80, 80, 255), 45.0: (80, 220, 255),
               90.0: (120, 255, 120), 135.0: (255, 170, 80)}


def annotate(frame: np.ndarray, cfg: Dict[str, Any], scale: int = 3) -> np.ndarray:
    """Return a magnified picture of the arm search over this frame's region."""
    processing = prepare_processing_frame(frame, cfg)
    exposure = assess_exposure(processing, cfg)
    gray, (ox, oy) = region_of_interest(to_gray(processing), cfg)

    canvas = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
    spot, area, spot_reason = F.measure_spot(gray, exposure, cfg)

    mask = None
    radius = F.arm_search_radius(area, cfg)
    inner = None
    if spot is not None and radius is not None:
        inner = math.sqrt(float(area) / math.pi) + float(cfg["arm_ridge_width_px"])
        if inner < radius:
            mask = F._local_arm_mask(gray, spot, radius, inner, cfg)
            if mask is not None:
                mask = F._clean(mask, cfg)

    # The ridge mask, tinted, under everything else.
    if mask is not None:
        canvas[mask > 0] = (255, 90, 255)

    canvas = cv2.resize(canvas, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)

    def at(point):
        return (int(round(point[0] * scale)), int(round(point[1] * scale)))

    if spot is not None and radius is not None and inner is not None:
        cv2.circle(canvas, at(spot), int(round(radius * scale)), (0, 255, 255), 1)
        cv2.circle(canvas, at(spot), int(round(inner * scale)), (0, 255, 255), 1)
        cv2.drawMarker(canvas, at(spot), (255, 255, 255), cv2.MARKER_CROSS,
                       14 * scale // 3, 2)

    fits = F.measure_arms(gray, exposure, cfg, spot=spot, spot_area_px=area)
    height, width = gray.shape[:2]
    reach = float(math.hypot(width, height))
    for nominal, fit in sorted(fits.items()):
        theta = math.radians(fit.theta_deg)
        # A point on the line, then step along the line's own direction.
        base = np.array([math.cos(theta), math.sin(theta)]) * fit.rho
        along = np.array([-math.sin(theta), math.cos(theta)])
        colour = ARM_COLOURS[nominal]
        cv2.line(canvas, at(base - along * reach), at(base + along * reach), colour, 1)

    intersection = F.intersect_lines(fits)
    if intersection is not None:
        cv2.drawMarker(canvas, at(intersection), (0, 0, 255), cv2.MARKER_TILTED_CROSS,
                       16 * scale // 3, 2)
        if spot is not None:
            cv2.arrowedLine(canvas, at(intersection), at(spot), (255, 255, 255), 1,
                            tipLength=0.06)

    lines = [
        f"region origin ({ox},{oy})  exposure {exposure.verdict}",
        ("spot none: " + str(spot_reason)) if spot is None else
        f"spot ({spot[0] + ox:.1f},{spot[1] + oy:.1f}) area {area:.0f}",
        "search -" if radius is None else
        f"search r {inner:.1f}..{radius:.1f}  votes "
        f"{max(1, int(round(float(cfg['arm_min_votes_frac']) * (radius - inner))))}",
        "arms " + (", ".join(f"{int(k)}->{v.angle_deg:.1f}({v.support_px})"
                             for k, v in sorted(fits.items())) or "none"),
        "intersection -" if intersection is None else
        f"intersection ({intersection[0] + ox:.1f},{intersection[1] + oy:.1f})",
    ]
    for row, text in enumerate(lines):
        cv2.putText(canvas, text, (6, 16 + 15 * row), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(canvas, text, (6, 16 + 15 * row), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input")
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--out", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--scale", type=int, default=3)
    args = parser.parse_args(argv)

    cfg = load_config(path=args.config)
    capture = cv2.VideoCapture(args.input)
    if not capture.isOpened():
        capture.release()
        print(f"[arm-debug] cannot open {args.input}", file=sys.stderr)
        return 2
    capture.set(cv2.CAP_PROP_POS_FRAMES, int(args.frame))
    ok, frame = capture.read()
    capture.release()
    if not ok or frame is None:
        print(f"[arm-debug] no frame {args.frame} in {args.input}", file=sys.stderr)
        return 2

    cv2.imwrite(args.out, annotate(frame, cfg, scale=int(args.scale)))
    print(f"[arm-debug] wrote {args.out} (frame {args.frame})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
