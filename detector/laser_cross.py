"""Is the removable plus (0/90 separators) installed? Presence only, never angle.

The separators are fixed at the ring centre and can only be seen where the green
return lights them, so the lit disc is fitted, per frame, with one model:

    green excess = plane + amplitude * lit * (1 - sum(contrast_i * strip_i))

with one strip for each of the four separator lines. `contrast` is ~1 where a line
blocks the light and ~0 where nothing does. Its standard error grows when a line
is barely lit, hidden or lost in noise, and that is the observability gate: a
line that cannot be seen is `undetermined`, never `removed`.

Everything is measured in units of the ring's outer radius, so the camera scale
and foreshortening come from this frame's ring fit. The centre is the ring target
plus `offset_reference_px`, the same calibrated point the offset is measured from.

Pixels only: nothing from the simulator (state, seed, timing) is used, and the
result never changes the offset diagnosis.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from laser_features import FrameFeatures

STATUS_TEXT_ZH: Dict[str, str] = {
    "installed": "校正十字已安裝",
    "removed": "校正十字未安裝",
    "undetermined": "無法辨識校正十字",
}
STATUS_TEXT_EN: Dict[str, str] = {
    "installed": "CROSS INSTALLED",
    "removed": "CROSS NOT INSTALLED",
    "undetermined": "CROSS UNKNOWN",
}

_PLUS_DEG = (0.0, 90.0)
_X_DEG = (45.0, 135.0)
# Radial brightness of the lit disc (radius fraction, relative green).
_LIT_RADIUS = (0.0, 0.30, 0.68, 0.90, 1.0)
_LIT_LEVEL = (1.0, 0.96, 0.73, 0.33, 0.0)
_BLUR_PX = 1.0            # camera blur applied to the model
_FIT_RADII = 1.5          # fit this many lit radii around the spot: disc + background
_MIN_FIT_PX = 100
_MIN_PETAL_PX = 8         # bright pixels a petal needs before it is judged


@dataclass(frozen=True)
class CrossResult:
    status: str = "undetermined"
    reason: Optional[str] = None
    # Per line, (0, 90) and (45, 135) deg. None = not measured in this frame.
    plus_contrast: Optional[Tuple[float, float]] = None
    x_contrast: Optional[Tuple[float, float]] = None
    plus_stderr: Optional[Tuple[float, float]] = None
    x_stderr: Optional[Tuple[float, float]] = None

    def as_dict(self) -> Dict[str, Any]:
        def pair(value):
            return None if value is None else [round(float(v), 3) for v in value]

        return {
            "status": self.status,
            # null while unconfirmed: "not measured" is not "absent".
            "plus_pattern_detected": {"installed": True, "removed": False}.get(self.status),
            "message": STATUS_TEXT_ZH[self.status],
            "message_en": STATUS_TEXT_EN[self.status],
            "reason": self.reason,
            "plus_contrast": pair(self.plus_contrast),
            "x_contrast": pair(self.x_contrast),
        }


def _to_ring_units(ring: Dict[str, Any]) -> np.ndarray:
    """2x2 map from px offsets to ring-radius units (ellipse -> unit circle)."""
    t = math.radians(float(ring["angle_deg"]))
    axes = np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])
    return axes.T @ np.diag([2.0 / float(ring["axes"][0]), 2.0 / float(ring["axes"][1])]) @ axes


def measure_cross(frame: np.ndarray, features: FrameFeatures, cfg: Dict[str, Any]) -> CrossResult:
    """One frame's verdict. Stateless; `CrossTracker` confirms it over frames."""
    cross = cfg["cross_detection"]
    ring = (features.reference or {}).get("ring")
    if not features.measured or features.spot is None or features.intersection is None or not ring:
        return CrossResult(reason=features.reason or "no_ring")

    to_ring = _to_ring_units(ring)
    reference = cfg["offset_reference_px"]
    centre = (features.intersection[0] + reference[0], features.intersection[1] + reference[1])
    spot = to_ring @ np.subtract(features.spot, centre)
    lit_radius = float(cross["lit_radius"])

    reach = int(math.ceil(_FIT_RADII * lit_radius * max(ring["axes"]) / 2.0)) + 4
    x0, y0 = (int(round(v)) - reach for v in features.spot)
    x1, y1 = x0 + 2 * reach + 1, y0 + 2 * reach + 1
    if x0 < 0 or y0 < 0 or x1 > frame.shape[1] or y1 > frame.shape[0]:
        return CrossResult(reason="cross_out_of_frame")
    patch = frame[y0:y1, x0:x1].astype(np.float64)
    green = patch[:, :, 1] - np.maximum(patch[:, :, 0], patch[:, :, 2])

    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float64)
    dx, dy = xx - centre[0], yy - centre[1]
    u = to_ring[0, 0] * dx + to_ring[0, 1] * dy
    v = to_ring[1, 0] * dx + to_ring[1, 1] * dy
    from_spot = np.hypot(u - spot[0], v - spot[1]) / lit_radius
    lit = cv2.GaussianBlur(np.interp(from_spot, _LIT_RADIUS, _LIT_LEVEL), (0, 0), _BLUR_PX)
    pixel = 0.5 * float(np.trace(to_ring))

    columns = [np.ones_like(u), u, v, lit]
    for angles, width in ((_PLUS_DEG, cross["plus_width"]), (_X_DEG, cross["x_width"])):
        for angle in angles:
            t = math.radians(angle)
            distance = np.abs(-math.sin(t) * u + math.cos(t) * v)
            strip = np.clip((0.5 * float(width) - distance) / pixel + 0.5, 0.0, 1.0)
            columns.append(-lit * cv2.GaussianBlur(strip, (0, 0), _BLUR_PX))
    # All four lines cross at the centre, so it says nothing about any one of them.
    use = (from_spot < _FIT_RADII) & (np.hypot(u, v) > float(cross["centre_exclusion"]))
    if int(use.sum()) < _MIN_FIT_PX:
        return CrossResult(reason="cross_not_lit")
    design = np.stack([column[use] for column in columns], axis=1)
    values = green[use]
    try:
        inverse = np.linalg.inv(design.T @ design)
    except np.linalg.LinAlgError:
        return CrossResult(reason="cross_not_lit")
    fit = inverse @ (design.T @ values)
    amplitude = float(fit[3])
    if not amplitude >= float(cross["min_amplitude"]):
        return CrossResult(reason="cross_weak_light")
    noise = float(np.std(values - design @ fit))
    contrast = fit[4:] / amplitude
    stderr = np.sqrt(np.maximum(np.diag(inverse)[4:], 0.0)) * noise / amplitude
    if not (np.all(np.isfinite(contrast)) and np.all(np.isfinite(stderr))):
        return CrossResult(reason="cross_not_lit")

    # Between the lines the light must be there: a petal much darker than the fit
    # is covered by something, and a cover can pass for a line. Only pixels the fit
    # says are bright count; a sliver that is nearly all line proves nothing.
    received = values - design[:, :3] @ fit[:3]
    expected = design[:, 3:] @ fit[3:]
    petal = (np.degrees(np.arctan2(v[use], u[use])) % 360.0 // 45.0).astype(int)
    bright = expected > 0.5 * amplitude
    judged = np.bincount(petal, bright, minlength=8) >= _MIN_PETAL_PX
    got = np.bincount(petal, received * bright, minlength=8)
    want = np.bincount(petal, expected * bright, minlength=8)
    covered = bool(np.any(got[judged] < float(cross["min_petal_light"]) * want[judged]))

    status, reason = _classify(contrast, stderr, cross)
    if covered:
        status, reason = "undetermined", "cross_covered"
    return CrossResult(
        status=status, reason=reason,
        plus_contrast=(float(contrast[0]), float(contrast[1])),
        x_contrast=(float(contrast[2]), float(contrast[3])),
        plus_stderr=(float(stderr[0]), float(stderr[1])),
        x_stderr=(float(stderr[2]), float(stderr[3])))


def _classify(contrast, stderr, cross: Dict[str, Any]) -> Tuple[str, Optional[str]]:
    seen = stderr <= float(cross["max_stderr"])
    present = contrast >= float(cross["present_min"])
    # A visible X line proves that dark lines are resolvable in this frame.
    if not np.any(seen[2:] & present[2:]):
        return "undetermined", "cross_x_not_seen"
    if not np.all(seen[:2]):
        return "undetermined", "cross_plus_not_observable"
    if np.all(present[:2]):
        return "installed", None
    if np.all(contrast[:2] <= float(cross["absent_max"])):
        return ("removed", None) if cross["removable"] else ("undetermined", "cross_ambiguous")
    return "undetermined", "cross_ambiguous"


class CrossTracker:
    """Confirms a verdict over consecutive newly analysed frames.

    Call once per analysis, never for a re-published frame. Any other verdict
    restarts the count, and nothing is claimed while counting.
    """

    def __init__(self, cfg: Dict[str, Any]):
        self._cfg = cfg
        self._confirm = int(cfg["cross_detection"]["confirm_frames"])
        self._status: Optional[str] = None
        self._run = 0

    def reset(self) -> None:
        self._status, self._run = None, 0

    def update(self, frame: np.ndarray, features: FrameFeatures) -> CrossResult:
        result = measure_cross(frame, features, self._cfg)
        if result.status == "undetermined":
            self.reset()
            return result
        self._run = min(self._confirm, self._run + 1) if result.status == self._status else 1
        self._status = result.status
        if self._run < self._confirm:
            return replace(result, status="undetermined", reason="cross_confirming")
        return result
