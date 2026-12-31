"""Annotation layer for the frames republished on /laser.

The published frame carries no burnt-in text at all: no status words, findings,
knob guidance, diagnostic numbers, RING label or banner. What it does carry:

  * a soft status glow round all four edges: a bright rim a few pixels wide,
    then a translucent falloff that fades to nothing about 54px in, strongest
    in the corners. Green when aligned, yellow while adjusting or asked to
    adjust, red for undetermined or any unknown status, which includes a stale
    result and a lost source. The centre of the frame is never tinted. The
    glow follows the image-content bounds: exact-zero letterbox/pillarbox bars
    round the image are left untouched (an all-zero frame glows in full).
  * the live geometry of the current result only: the silver-ring ellipse, the
    measured intersection, the fitted arm directions, the spot (ringed in the
    status colour) and the offset line between intersection and spot.

What is deliberately *not* drawn: the movement history. `trajectory` stays in
the `draw_overlay` signature for compatibility and has no effect on pixels.

The text helpers below (`status_label`, `finding_labels`, `knob_labels`, the
ASCII `*_line` functions and `banner_text`) still produce the same strings for
callers and tests that use them; `draw_overlay` simply no longer draws them.
`renderer` and `cfg` are likewise kept as arguments and are not used to draw.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from laser_diagnose import STATUS_TEXT_EN, STATUS_TEXT_ZH
from laser_features import NOMINAL_ARM_ANGLES
from laser_text_cjk import TextRenderer

UNCALIBRATED_BANNER = "UNCALIBRATED PX ONLY"
# Used when offset_reference_px is non-zero. Still px, still one camera
# position: "reference" is the honest word, "calibrated" would not be.
CAMERA_REFERENCE_BANNER = "CAMERA-REFERENCE PX ONLY"

# Geometry colours, BGR.
_C_INTERSECTION = (230, 220, 120)
_C_ARM = (180, 140, 255)
_C_LINE = (0, 220, 255)
# The active silver-ring reference: bright when locked, dim while acquiring.
_C_RING = (255, 200, 120)
_C_RING_ACQ = (120, 120, 120)

# Edge glow colour per status, BGR: green aligned, yellow while there is
# something to adjust, red for anything that could not be judged (including a
# stale or lost source, which surfaces as undetermined).
_C_GLOW_ALIGNED = (60, 235, 60)
_C_GLOW_ADJUST = (0, 225, 255)
_C_GLOW_UNKNOWN = (40, 40, 255)
_C_GLOW = {
    "aligned": _C_GLOW_ALIGNED,
    "adjusting": _C_GLOW_ADJUST,
    "please_adjust": _C_GLOW_ADJUST,
}
# Glow shape: a narrow, nearly opaque rim, then a translucent inward falloff
# that is exactly zero past `_GLOW_RIM_PX + _GLOW_FALLOFF_PX`.
_GLOW_RIM_PX = 6
_GLOW_RIM_ALPHA = 0.9
_GLOW_FALLOFF_PX = 48
_GLOW_FALLOFF_ALPHA = 0.45

# How far the fitted arm directions are drawn from the intersection.
_ARM_DRAW_PX = 90


def _fmt(value: Optional[float], digits: int = 1) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def status_label(snapshot: Dict[str, Any], renderer: TextRenderer) -> str:
    """The main status string, Chinese when the font allows it."""
    status = snapshot.get("status") or "undetermined"
    return renderer.label(STATUS_TEXT_ZH.get(status, STATUS_TEXT_ZH["undetermined"]),
                          STATUS_TEXT_EN.get(status, STATUS_TEXT_EN["undetermined"]))


def finding_labels(snapshot: Dict[str, Any], renderer: TextRenderer) -> List[str]:
    """One line per finding, then the removable plus when it is being checked."""
    out: List[str] = []
    for finding in snapshot.get("findings") or []:
        chinese = finding.get("text") or ""
        english = finding.get("text_en") or chinese
        out.append(renderer.label(chinese, english))
    cross = snapshot.get("cross_detection")
    if cross:
        out.append(renderer.label(cross["message"], cross["message_en"]))
    return out


def knob_labels(snapshot: Dict[str, Any], renderer: TextRenderer) -> List[str]:
    """One line per suggested knob turn, saying so while the mapping is unverified."""
    out: List[str] = []
    for turn in snapshot.get("knob_guidance") or []:
        note, note_en = ("", "") if turn["mapping_verified"] else ("（未驗證）", " (UNVERIFIED)")
        out.append(renderer.label(turn["message"] + note,
                                  f"TURN {turn['knob']} {turn['rotation']}{note_en}"))
    return out


def diagnostic_line(snapshot: Dict[str, Any]) -> str:
    """ASCII service facts, drawn with the built-in OpenCV font.

    Kept ASCII on purpose: it needs no font file, so it is still legible on a
    host where the CJK font is missing.
    """
    diag = snapshot.get("diagnostics") or {}
    confidence = snapshot.get("confidence")
    return (
        f"seq={snapshot.get('seq')} src={snapshot.get('source')} "
        f"{'VALID' if snapshot.get('valid') else 'NO-MEASURE'} "
        f"age={snapshot.get('age_ms')}ms fps={diag.get('detector_fps', 0.0)} "
        f"conf={'n/a' if confidence is None else f'{float(confidence):.2f}'} "
        f"arms={diag.get('arms_found', 0)}/4 streak={diag.get('stable_streak', 0)} "
        f"reason={diag.get('reason')}"
    )


def banner_text(cfg: Dict[str, Any]) -> str:
    """Which bottom banner this configuration has earned.

    Either reference earns the camera-space banner: a corrected angle on the
    frame must no more sit under `UNCALIBRATED` than a corrected offset does.
    """
    offset = cfg.get("offset_reference_px") or (0.0, 0.0)
    if any(float(value) != 0.0 for value in offset):
        return CAMERA_REFERENCE_BANNER
    angles = cfg.get("arm_reference_angles_deg") or NOMINAL_ARM_ANGLES
    if any(float(value) % 180.0 != float(nominal)
           for value, nominal in zip(angles, NOMINAL_ARM_ANGLES)):
        return CAMERA_REFERENCE_BANNER
    return UNCALIBRATED_BANNER


def angle_reference_line(snapshot: Dict[str, Any]) -> str:
    """ASCII per-slot angle reference, so no corrected rotation stands alone.

    It is configuration rather than a measurement, so it is drawn even on an
    unmeasured frame: it says what the `A=` / `B=` numbers *would* have been
    corrected against. The arms' own raw angles are drawn as the arm lines.
    """
    references = (snapshot.get("diagnostics") or {}).get("arm_reference_angles_deg")
    if not references:
        return "aref=n/a slots=0/45/90/135 deg"
    drawn = "/".join(_fmt(value) for value in references)
    return f"aref={drawn} slots=0/45/90/135 deg"


def reference_line(snapshot: Dict[str, Any]) -> str:
    """ASCII `raw / ref / corr`, so no corrected number stands on its own.

    Every component is `n/a` when nothing was measured: an unmeasured offset is
    not rendered as (0.0, 0.0).
    """
    def pair(value: Optional[Dict[str, float]]) -> str:
        if not value:
            return "n/a"
        return f"({_fmt(value.get('x'))},{_fmt(value.get('y'))})"

    return (f"raw={pair(snapshot.get('raw_offset_px'))} "
            f"ref={pair(snapshot.get('offset_reference_px'))} "
            f"corr={pair(snapshot.get('corrected_offset_px'))} px")


def reference_target_line(snapshot: Dict[str, Any]) -> str:
    """ASCII: where the Mirror A/B target on this frame came from.

    silver_ring frames say whether the ring is locked (LOCK), still being
    acquired (ACQ n) or absent (NONE, with why), and the current frame's fit.
    """
    diagnostics = snapshot.get("diagnostics") or {}
    mode = diagnostics.get("reference_mode") or "n/a"
    if mode != "silver_ring":
        return f"tgt={mode}"
    reference = diagnostics.get("reference") or {}
    ring = reference.get("ring")
    if reference.get("locked") is True:
        state = "LOCK"
    elif reference.get("locked") is None and ring:
        state = "FRAME"   # stateless measurement: no lock applies
    elif ring:
        state = f"ACQ {reference.get('lock_run')}"
    else:
        why = reference.get("ring_reason") or diagnostics.get("reason")
        return f"tgt=silver_ring NONE why={why}"
    centre, axes = ring["centre"], ring["axes"]
    return (f"tgt=silver_ring {state} c=({centre['x']:.1f},{centre['y']:.1f}) "
            f"ax={axes[0]:.0f}x{axes[1]:.0f} q={float(ring['quality']):.2f}")


def _draw_ring(out: np.ndarray, snapshot: Dict[str, Any]) -> None:
    """Outline the silver-ring ellipse the target was measured from."""
    reference = (snapshot.get("diagnostics") or {}).get("reference") or {}
    ring = reference.get("ring")
    if not ring:
        return
    try:
        centre = (float(ring["centre"]["x"]), float(ring["centre"]["y"]))
        axes = (float(ring["axes"][0]) / 2.0, float(ring["axes"][1]) / 2.0)
        angle = float(ring["angle_deg"])
    except (KeyError, TypeError, ValueError, IndexError):
        return
    if not all(np.isfinite(v) for v in centre + axes + (angle,)):
        return
    acquiring = reference.get("locked") is False
    # Fixed-point drawing keeps the sub-pixel centre the target was taken from.
    shift = 4
    scale = 1 << shift
    cv2.ellipse(out, (int(round(centre[0] * scale)), int(round(centre[1] * scale))),
                (int(round(axes[0] * scale)), int(round(axes[1] * scale))), angle,
                0, 360, _C_RING_ACQ if acquiring else _C_RING, 1 if acquiring else 2,
                cv2.LINE_AA, shift)


def geometry_line(snapshot: Dict[str, Any]) -> str:
    """ASCII measured numbers, all camera pixels and image-space degrees."""
    offset = snapshot.get("offset_px")
    exposure = snapshot.get("exposure") or {}
    return (
        f"dx={_fmt(offset and offset['x'])}px dy={_fmt(offset and offset['y'])}px "
        f"A={_fmt(snapshot.get('cross_a_angle_error_deg'), 2)}deg "
        f"B={_fmt(snapshot.get('cross_b_angle_error_deg'), 2)}deg "
        f"exp={exposure.get('verdict')}"
    )


def _draw_arms(out: np.ndarray, snapshot: Dict[str, Any], origin: Tuple[int, int]) -> None:
    """Draw each fitted arm direction through the measured intersection."""
    arms = snapshot.get("arms") or {}
    cx, cy = origin
    for arm in arms.values():
        angle = arm.get("angle_deg")
        if angle is None:
            continue
        radians = np.radians(float(angle))
        dx = int(round(np.cos(radians) * _ARM_DRAW_PX))
        dy = int(round(np.sin(radians) * _ARM_DRAW_PX))
        cv2.line(out, (cx - dx, cy - dy), (cx + dx, cy + dy), _C_ARM, 1, cv2.LINE_AA)


def _edge_profile(length: int, depth: int) -> np.ndarray:
    """Glow alpha along one axis, by distance to the nearer edge; 0 past `depth`."""
    dist = np.minimum(np.arange(length), np.arange(length)[::-1]).astype(np.float32)
    falloff = 1.0 - (dist - _GLOW_RIM_PX) / float(_GLOW_FALLOFF_PX)
    alpha = _GLOW_FALLOFF_ALPHA * np.clip(falloff, 0.0, 1.0) ** 2
    alpha[dist < _GLOW_RIM_PX] = _GLOW_RIM_ALPHA
    alpha[dist >= depth] = 0.0
    return alpha


@lru_cache(maxsize=4)
def _glow_mask(height: int, width: int) -> Tuple[int, np.ndarray]:
    """(band depth, HxWx1 alpha) for one frame size, built once per size.

    The two axes combine as 1-(1-a)(1-b), so the corners glow brightest.
    """
    depth = min(_GLOW_RIM_PX + _GLOW_FALLOFF_PX, height // 2, width // 2)
    ay = _edge_profile(height, depth)[:, None]
    ax = _edge_profile(width, depth)[None, :]
    alpha = (1.0 - (1.0 - ay) * (1.0 - ax)).astype(np.float32)[:, :, None]
    alpha.setflags(write=False)
    return depth, alpha


def _draw_glow(out: np.ndarray, colour: Tuple[int, int, int]) -> None:
    """Blend a status glow into the four edge bands only; the centre is untouched."""
    height, width = out.shape[:2]
    depth, alpha = _glow_mask(height, width)
    if depth <= 0:
        return
    tint = np.array(colour, dtype=np.float32)
    bands = (
        (slice(0, depth), slice(0, width)),
        (slice(height - depth, height), slice(0, width)),
        (slice(depth, height - depth), slice(0, depth)),
        (slice(depth, height - depth), slice(width - depth, width)),
    )
    for rows, cols in bands:
        region = out[rows, cols].astype(np.float32)
        region += (tint - region) * alpha[rows, cols]
        out[rows, cols] = np.clip(np.rint(region), 0, 255).astype(np.uint8)


def _content_bounds(frame: np.ndarray) -> Tuple[int, int, int, int]:
    """(top, bottom, left, right) of the image inside any exact-zero letterbox.

    Only contiguous all-zero outer rows/columns (the bars `prepare_processing_frame`
    adds) are trimmed; dark rows inside the image stop the scan. An all-zero
    frame (lost source) keeps the full frame so its glow still shows.
    """
    height, width = frame.shape[:2]
    top, bottom = 0, height
    while top < bottom and not frame[top].any():
        top += 1
    if top == bottom:
        return 0, height, 0, width
    while not frame[bottom - 1].any():
        bottom -= 1
    left, right = 0, width
    while not frame[top:bottom, left].any():
        left += 1
    while not frame[top:bottom, right - 1].any():
        right -= 1
    return top, bottom, left, right


def draw_overlay(
    frame_bgr: np.ndarray,
    snapshot: Dict[str, Any],
    trajectory: Sequence[Sequence[float]],
    cfg: Dict[str, Any],
    renderer: TextRenderer,
) -> np.ndarray:
    """Return a new copy of the frame with the status glow and live geometry.

    Never mutates the input. No text is drawn; `trajectory`, `cfg` and
    `renderer` are accepted for API compatibility and do not affect pixels.
    """
    out = frame_bgr.copy()
    status = snapshot.get("status") or "undetermined"
    colour = _C_GLOW.get(status, _C_GLOW_UNKNOWN)

    # Glow first, so the live geometry stays crisp where it reaches an edge.
    # It follows the image content only, so letterbox/pillarbox bars stay black.
    top, bottom, left, right = _content_bounds(frame_bgr)
    _draw_glow(out[top:bottom, left:right], colour)

    intersection = snapshot.get("intersection_pixel")
    spot = snapshot.get("spot_pixel")
    _draw_ring(out, snapshot)

    if intersection:
        ix, iy = int(round(intersection["x"])), int(round(intersection["y"]))
        # green_x: the X is visible in the light itself; lines would cover it.
        if (snapshot.get("diagnostics") or {}).get("reference_mode") != "green_x":
            _draw_arms(out, snapshot, (ix, iy))
        # The measured target: the arms' crossing point, the legacy fixed
        # centre, or the current frame's silver-ring centre.
        cv2.line(out, (ix - 14, iy), (ix + 14, iy), _C_INTERSECTION, 1, cv2.LINE_AA)
        cv2.line(out, (ix, iy - 14), (ix, iy + 14), _C_INTERSECTION, 1, cv2.LINE_AA)
        cv2.circle(out, (ix, iy), 5, _C_INTERSECTION, 1, cv2.LINE_AA)

    if spot:
        sx, sy = int(round(spot["x"])), int(round(spot["y"]))
        cv2.circle(out, (sx, sy), 16, colour, 2, cv2.LINE_AA)
        if intersection:
            # The offset being diagnosed, drawn as it is measured.
            cv2.line(out, (int(round(intersection["x"])), int(round(intersection["y"]))),
                     (sx, sy), _C_LINE, 1, cv2.LINE_AA)
    return out
