"""green_x reference: the X (45/135) shadow inside the green spot is the target.

Used on the real rig, where the beam carries the shadow of the crosshair onto a
plain receiver. Two things are measured from each frame, from green excess
(G - max(R, B)) only, so the neutral silver ring plays no part:

  * the X centre: each diagonal is the line of deepest relative shadow in the
    lit disc; the target is where the two lines cross;
  * the spot centre: the background-free centroid of the green light.

Both are current-frame measurements. A diagonal whose shadow is not deep enough
is not an arm, and without both arms there is no target.
"""
from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import cv2
import numpy as np

_HALF = 60                # analysis window half-size around the spot, px
_ENVELOPE_SIGMA = 9.0     # local light level the shadow is compared with
_SMOOTH_SIGMA = 1.0       # speckle
_LIT_MIN = 0.25           # fraction of the peak envelope that counts as lit
_ANGLE_SPAN_DEG = 12.0
_RHO_MAX_PX = 30.0        # how far an arm may pass from the spot centre
_RHO_STEP_PX = 1.0       # refined sub-step by _peak
_ALONG_STEP_PX = 2.0     # the shadow is already smoothed along the line
_MIN_LIT_WEIGHT = 7.5     # samples: lit length a line needs before its mean is trusted
_CENTROID_RADIUS = 58.0
_CENTROID_RING = (62.0, 75.0)   # background annulus
_CENTROID_FLOOR = 4.0
_CENTROID_PASSES = 3
_CENTROID_CROP = 100      # the passes may walk this far minus the annulus

Point = Tuple[float, float]
# nominal -> (angle_deg, rho, score); rho is along the normal (-sin, cos)
# relative to the full-region origin.
Arms = Dict[float, Tuple[float, float, float]]


def green_excess(region: np.ndarray) -> np.ndarray:
    f = region.astype(np.float32)
    return f[:, :, 1] - np.maximum(f[:, :, 0], f[:, :, 2])


def green_centroid(green: np.ndarray, seed: Point) -> Optional[Point]:
    """Centroid of the green light above the surrounding background."""
    x0, y0 = (max(0, int(v) - _CENTROID_CROP) for v in seed)
    green = green[y0:int(seed[1]) + _CENTROID_CROP + 1, x0:int(seed[0]) + _CENTROID_CROP + 1]
    seed = (seed[0] - x0, seed[1] - y0)
    smooth = cv2.GaussianBlur(green, (0, 0), 2.0)
    yy, xx = np.mgrid[:green.shape[0], :green.shape[1]].astype(np.float32)
    x, y = seed
    for _ in range(_CENTROID_PASSES):
        distance = np.hypot(xx - x, yy - y)
        ring = (distance > _CENTROID_RING[0]) & (distance < _CENTROID_RING[1])
        if not ring.any():
            return None
        weight = np.clip(smooth - float(np.median(green[ring])) - _CENTROID_FLOOR, 0.0, None)
        weight = weight * (distance < _CENTROID_RADIUS)
        total = float(weight.sum())
        if total <= 0.0:
            return None
        x, y = float((weight * xx).sum() / total), float((weight * yy).sum() / total)
    return x + x0, y + y0


def _peak(values: np.ndarray, k: int) -> float:
    """Sub-sample position of a maximum."""
    if not 0 < k < len(values) - 1:
        return float(k)
    curve = values[k - 1] - 2.0 * values[k] + values[k + 1]
    return k + (0.5 * (values[k - 1] - values[k + 1]) / curve if curve else 0.0)


def find_x_arms(green: np.ndarray, spot: Point, nominals, min_score: float) -> Arms:
    """The shadow line nearest each nominal angle, if it is deep enough."""
    x0, y0 = int(round(spot[0])) - _HALF, int(round(spot[1])) - _HALF
    x1, y1 = x0 + 2 * _HALF + 1, y0 + 2 * _HALF + 1
    if x0 < 0 or y0 < 0 or x1 > green.shape[1] or y1 > green.shape[0]:
        return {}
    patch = green[y0:y1, x0:x1]
    border = np.concatenate([patch[0], patch[-1], patch[:, 0], patch[:, -1]])
    patch = np.clip(patch - float(np.median(border)), 0.0, None)
    envelope = cv2.GaussianBlur(patch, (0, 0), _ENVELOPE_SIGMA)
    peak = float(envelope.max())
    if peak <= 0.0:
        return {}
    weight = envelope / peak
    weight[weight < _LIT_MIN] = 0.0
    shadow = np.where(weight > 0.0, 1.0 - cv2.GaussianBlur(patch, (0, 0), _SMOOTH_SIGMA)
                      / np.maximum(envelope, 1e-3), 0.0) * weight
    shadow, weight = shadow.astype(np.float32), weight.astype(np.float32)

    along = np.arange(-_HALF, _HALF + 1, _ALONG_STEP_PX)[None]
    rhos = np.arange(-_RHO_MAX_PX, _RHO_MAX_PX + 1e-6, _RHO_STEP_PX)
    out: Arms = {}
    for nominal in nominals:
        angles = np.arange(nominal - _ANGLE_SPAN_DEG, nominal + _ANGLE_SPAN_DEG + 1e-6, 1.0)
        scores = np.zeros((len(angles), len(rhos)))
        for i, angle in enumerate(angles):
            c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
            mx = (_HALF + along * c - rhos[:, None] * s).astype(np.float32)
            my = (_HALF + along * s + rhos[:, None] * c).astype(np.float32)
            lit = cv2.remap(weight, mx, my, cv2.INTER_LINEAR).sum(axis=1)
            scores[i] = (cv2.remap(shadow, mx, my, cv2.INTER_LINEAR).sum(axis=1)
                         / np.maximum(lit, _MIN_LIT_WEIGHT))
        i, j = np.unravel_index(int(scores.argmax()), scores.shape)
        # A maximum on the edge of the search is not a line that was found.
        if scores[i, j] < min_score or i in (0, len(angles) - 1) or j in (0, len(rhos) - 1):
            continue
        angle = float(angles[0] + _peak(scores[:, j], i))
        rho = float(rhos[0] + _RHO_STEP_PX * _peak(scores[i], j))
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        out[float(nominal)] = (angle, rho - (x0 + _HALF) * s + (y0 + _HALF) * c,
                               float(scores[i, j]))
    return out
