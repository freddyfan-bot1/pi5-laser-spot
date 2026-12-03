"""Relative brightness / exposure assessment for one camera frame.

Why relative: the camera sees a screen through whatever auto-exposure the
sensor chose. A single fixed absolute level ("spot is anything above 200") fails
the moment the gain changes. So every level here is derived from the frame's own
percentiles:

    background      = median of the analysed region
    bright          = high percentile (the spot, if there is one)
    dark            = low percentile (the arms, if there are any)
    spot_threshold  = background + spot_rel * (bright - background)
    dark_threshold  = background - dark_rel * (background - dark)

Verdicts are a closed set: underexposed / normal / overexposed / invalid.
`invalid` means "nothing measurable here" - a flat or missing frame - and never
produces levels it did not measure.

Pure functions over one BGR (or already-gray) frame. No camera, no clock.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

EXPOSURE_VERDICTS: Tuple[str, ...] = ("underexposed", "normal", "overexposed", "invalid")

# Percentiles used for the bright/dark ends. Not the min/max: one hot pixel or
# one dead pixel must not define the exposure of the frame. The bright end has
# to sit *inside* the spot core, which is well under 1% of the region, so it is
# a far-tail percentile; the arms are several percent, so the dark end is not.
_BRIGHT_PERCENTILE = 99.9
_DARK_PERCENTILE = 1.0
# "Near saturated" for the overexposure fraction.
_SATURATED_LEVEL = 250


@dataclass(frozen=True)
class ExposureReport:
    verdict: str
    background: Optional[float]
    bright: Optional[float]
    dark: Optional[float]
    dynamic_range: Optional[float]
    saturated_fraction: Optional[float]
    spot_threshold: Optional[float]
    dark_threshold: Optional[float]

    @property
    def usable(self) -> bool:
        """Only a `normal` exposure justifies measuring geometry from it."""
        return self.verdict == "normal"

    def as_dict(self) -> Dict[str, Any]:
        def r(value: Optional[float], digits: int = 2) -> Optional[float]:
            return None if value is None else round(float(value), digits)

        return {
            "verdict": self.verdict,
            "usable": self.usable,
            "background": r(self.background),
            "bright": r(self.bright),
            "dark": r(self.dark),
            "dynamic_range": r(self.dynamic_range),
            "saturated_fraction": r(self.saturated_fraction, 4),
            "spot_threshold": r(self.spot_threshold),
            "dark_threshold": r(self.dark_threshold),
        }


def _invalid() -> ExposureReport:
    return ExposureReport(
        verdict="invalid", background=None, bright=None, dark=None,
        dynamic_range=None, saturated_fraction=None,
        spot_threshold=None, dark_threshold=None,
    )


def to_gray(frame: np.ndarray) -> np.ndarray:
    """Single-channel view of a BGR or already-gray frame."""
    if frame.ndim == 2:
        return frame
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


def region_of_interest(gray: np.ndarray, cfg: Dict[str, Any]) -> Tuple[np.ndarray, Tuple[int, int]]:
    """Crop to the configured ROI and report its origin for coordinate fixup."""
    roi = cfg.get("roi")
    if not roi:
        return gray, (0, 0)
    height, width = gray.shape[:2]
    x, y, rw, rh = (int(v) for v in roi)
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x0 + rw), min(height, y0 + rh)
    if x1 <= x0 or y1 <= y0:
        return gray, (0, 0)
    return gray[y0:y1, x0:x1], (x0, y0)


def assess_exposure(frame: Optional[np.ndarray], cfg: Dict[str, Any]) -> ExposureReport:
    """Classify the exposure of one frame and derive its relative thresholds."""
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return _invalid()

    gray, _ = region_of_interest(to_gray(frame), cfg)
    if gray.size == 0:
        return _invalid()

    flat = gray.reshape(-1)
    background = float(np.median(flat))
    bright = float(np.percentile(flat, _BRIGHT_PERCENTILE))
    dark = float(np.percentile(flat, _DARK_PERCENTILE))
    dynamic_range = bright - dark
    saturated_fraction = float(np.count_nonzero(flat >= _SATURATED_LEVEL)) / float(flat.size)

    spot_threshold = background + float(cfg["spot_rel_threshold"]) * (bright - background)
    dark_threshold = background - float(cfg["dark_rel_threshold"]) * (background - dark)

    # Order matters. A badly underexposed or blown frame *also* has a crushed
    # dynamic range, so naming the exposure problem has to come first;
    # `invalid` is reserved for a frame whose levels are fine but which simply
    # has no content.
    if bright <= float(cfg["underexposed_bright_max"]):
        verdict = "underexposed"
    elif (saturated_fraction >= float(cfg["overexposed_saturated_fraction"])
          or background >= float(cfg["overexposed_background_min"])):
        verdict = "overexposed"
    elif dynamic_range < float(cfg["min_dynamic_range"]):
        # Flat region: no spot, no arms, nothing a diagnosis could rest on.
        verdict = "invalid"
    else:
        verdict = "normal"

    return ExposureReport(
        verdict=verdict,
        background=background,
        bright=bright,
        dark=dark,
        dynamic_range=dynamic_range,
        saturated_fraction=saturated_fraction,
        spot_threshold=spot_threshold,
        dark_threshold=dark_threshold,
    )
