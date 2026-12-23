"""Annotation layer for the frames republished on /laser.

What is burnt into every frame:

  * the main status, in Traditional Chinese: 請調整 / 調整中 / 已對準 / 無法判定
  * one line per finding, naming the part and the direction to correct
  * the measured geometry: cross intersection, spot, the offset between them,
    and the fitted arm directions
  * `raw / ref / corr`: the raw measured offset, the camera-space reference it
    was measured against, and the correction the findings describe. All three,
    always, so a screenshot cannot show a corrected number without showing
    what corrected it.
  * `aref`: the per-slot camera angle reference the `A=` / `B=` rotations on
    the frame were corrected against, for the same reason.
  * a bottom banner naming what kind of number is on the frame:
    `UNCALIBRATED PX ONLY` with neither reference configured, or
    `CAMERA-REFERENCE PX ONLY` with either one. Neither claims a millimetre or
    a physical calibration, because a reference measured off one camera
    position is not either of those things.

What is deliberately *not* here any more: the CENTER reticle, the HIT banner and
the green-spot marker. Those belonged to the retired green-dot PoC contract.

Chinese text is drawn by a `TextRenderer` the caller owns, so fonts are opened
once per process and each fixed string is rasterised once. The renderer is a
required argument precisely so no code path can construct one per frame.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from laser_diagnose import STATUS_TEXT_EN, STATUS_TEXT_ZH
from laser_features import NOMINAL_ARM_ANGLES
from laser_text_cjk import TextRenderer

UNCALIBRATED_BANNER = "UNCALIBRATED PX ONLY"
# Used when offset_reference_px is non-zero. Still px, still one camera
# position: "reference" is the honest word, "calibrated" would not be.
CAMERA_REFERENCE_BANNER = "CAMERA-REFERENCE PX ONLY"

_FONT = cv2.FONT_HERSHEY_SIMPLEX

# Status colours, BGR.
_C_STATUS = {
    "aligned": (90, 230, 90),
    "adjusting": (60, 220, 240),
    "please_adjust": (70, 90, 250),
    "undetermined": (190, 190, 190),
}
_C_SPOT = (80, 255, 80)
_C_INTERSECTION = (230, 220, 120)
_C_ARM = (180, 140, 255)
_C_LINE = (0, 220, 255)
_C_TRAIL = (255, 170, 60)
_C_TEXT = (240, 240, 240)
_C_BANNER = (40, 40, 240)
_C_PANEL = (18, 18, 18)
# The active silver-ring reference: bright when locked, dim while acquiring.
_C_RING = (255, 200, 120)
_C_RING_ACQ = (120, 120, 120)

# Longest trail actually rendered, independent of what the caller passes in.
_MAX_TRAIL = 64
# How far the fitted arm directions are drawn from the intersection.
_ARM_DRAW_PX = 90
# Text block layout.
_TEXT_X = 10
_STATUS_Y = 8
_PANEL_W = 360
# Height reserved below the findings for the five ASCII lines (diagnostic,
# geometry, offset `raw/ref/corr`, angle `aref`, target reference), drawn 16px
# apart from y+12.
_ASCII_BLOCK_H = 92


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


def _clip_points(points: Iterable[Sequence[float]], width: int, height: int) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for pt in points:
        try:
            x, y = float(pt[0]), float(pt[1])
        except (TypeError, IndexError, ValueError):
            continue
        if not (np.isfinite(x) and np.isfinite(y)):
            continue
        if -width <= x <= 2 * width and -height <= y <= 2 * height:
            out.append((int(round(x)), int(round(y))))
    return out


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


def draw_overlay(
    frame_bgr: np.ndarray,
    snapshot: Dict[str, Any],
    trajectory: Sequence[Sequence[float]],
    cfg: Dict[str, Any],
    renderer: TextRenderer,
) -> np.ndarray:
    """Return a new annotated copy of the frame. Never mutates the input."""
    out = frame_bgr.copy()
    height, width = out.shape[:2]
    status = snapshot.get("status") or "undetermined"
    colour = _C_STATUS.get(status, _C_STATUS["undetermined"])

    # Bounded trajectory of measured spot positions, oldest -> newest.
    trail = _clip_points(trajectory or [], width, height)[-_MAX_TRAIL:]
    for i in range(1, len(trail)):
        cv2.line(out, trail[i - 1], trail[i], _C_TRAIL, 1, cv2.LINE_AA)

    intersection = snapshot.get("intersection_pixel")
    spot = snapshot.get("spot_pixel")
    _draw_ring(out, snapshot)

    if intersection:
        ix, iy = int(round(intersection["x"])), int(round(intersection["y"]))
        _draw_arms(out, snapshot, (ix, iy))
        # The measured target: the arms' crossing point, the legacy fixed
        # centre, or the current frame's silver-ring centre.
        cv2.line(out, (ix - 14, iy), (ix + 14, iy), _C_INTERSECTION, 1, cv2.LINE_AA)
        cv2.line(out, (ix, iy - 14), (ix, iy + 14), _C_INTERSECTION, 1, cv2.LINE_AA)
        cv2.circle(out, (ix, iy), 5, _C_INTERSECTION, 1, cv2.LINE_AA)
        if (snapshot.get("diagnostics") or {}).get("reference_mode") == "silver_ring":
            cv2.putText(out, "RING", (ix + 8, iy + 24), _FONT, 0.4, _C_RING, 1, cv2.LINE_AA)

    if spot:
        sx, sy = int(round(spot["x"])), int(round(spot["y"]))
        cv2.circle(out, (sx, sy), 16, _C_SPOT if status == "aligned" else colour, 2, cv2.LINE_AA)
        if intersection:
            # The offset being diagnosed, drawn as it is measured.
            cv2.line(out, (int(round(intersection["x"])), int(round(intersection["y"]))),
                     (sx, sy), _C_LINE, 1, cv2.LINE_AA)

    # Readable panel behind the text so it survives a bright camera frame.
    labels = finding_labels(snapshot, renderer)
    main_size = int(cfg["overlay_font_size_main"])
    detail_size = int(cfg["overlay_font_size_detail"])
    panel_h = _STATUS_Y + main_size + 8 + (detail_size + 6) * len(labels) + _ASCII_BLOCK_H
    panel_h = min(panel_h, height)
    panel = out[0:panel_h, 0:min(_PANEL_W, width)]
    if panel.size:
        out[0:panel_h, 0:min(_PANEL_W, width)] = cv2.addWeighted(
            panel, 0.35, np.full_like(panel, _C_PANEL, dtype=np.uint8), 0.65, 0
        )

    # Main status, then one line per finding: both from cached sprites.
    renderer.draw_text(out, status_label(snapshot, renderer), (_TEXT_X, _STATUS_Y),
                       main_size, colour)
    y = _STATUS_Y + main_size + 8
    for label in labels:
        renderer.draw_text(out, label, (_TEXT_X, y), detail_size, _C_TEXT)
        y += detail_size + 6

    # ASCII service/measurement lines need no font file.
    cv2.putText(out, diagnostic_line(snapshot), (_TEXT_X, y + 12),
                _FONT, 0.38, _C_TEXT, 1, cv2.LINE_AA)
    cv2.putText(out, geometry_line(snapshot), (_TEXT_X, y + 28),
                _FONT, 0.38, _C_TEXT, 1, cv2.LINE_AA)
    cv2.putText(out, reference_line(snapshot), (_TEXT_X, y + 44),
                _FONT, 0.38, _C_TEXT, 1, cv2.LINE_AA)
    cv2.putText(out, angle_reference_line(snapshot), (_TEXT_X, y + 60),
                _FONT, 0.38, _C_TEXT, 1, cv2.LINE_AA)
    cv2.putText(out, reference_target_line(snapshot), (_TEXT_X, y + 76),
                _FONT, 0.38, _C_TEXT, 1, cv2.LINE_AA)

    # Knob turns at the bottom left, clear of the ring and the measurement text.
    knobs = knob_labels(snapshot, renderer)
    y = height - 36 - (detail_size + 6) * len(knobs)
    if knobs and y > 0:
        out[y - 6:height - 32, :] = (out[y - 6:height - 32, :] * 0.35).astype(np.uint8)
    for label in knobs:
        renderer.draw_text(out, label, (_TEXT_X, y), detail_size, _C_LINE)
        y += detail_size + 6

    # Repeat the banner bottom-right: a cropped screenshot stays unambiguous.
    cv2.putText(out, banner_text(cfg), (max(8, width - 330), height - 10),
                _FONT, 0.55, _C_BANNER, 2, cv2.LINE_AA)
    return out
