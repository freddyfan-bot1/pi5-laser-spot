"""Four-factor alignment diagnosis over measured frame features.

The deployed screen has four independent things that can be wrong, and any
number of them can be wrong at the same time:

    mirror_a   deflection mirror A -> horizontal spot offset
    mirror_b   deflection mirror B -> vertical spot offset
    cross_a    calibration cross A -> rotation of the 0/90 arms
    cross_b    calibration cross B -> rotation of the 45/135 arms

Direction contract
------------------
A direction names *the correction to apply*, not the deviation observed:

    spot sits right of the intersection  -> mirror_a 向左 (move it left)
    spot sits below the intersection     -> mirror_b 向上 (move it up)
    cross measured rotated clockwise     -> 逆時針 (rotate it back)

"A moves x / B moves y" is the simulated screen's contract. It is not a claim
about which real knob does what, nor about rotation sense on real hardware.

Camera-space offset reference
-----------------------------
The mirror findings are measured from the *corrected* offset:

    corrected = raw (spot - intersection) - cfg["offset_reference_px"]

On a fixed camera the raw offset never reaches zero - perspective and the
halo's centroid bias put a constant shift between the measured spot centroid
and the measured arm intersection, so a raw-offset tolerance could never be
met. The reference is that constant, measured from known-aligned frames of the
same camera/screen pair. It is still a pair of camera pixels: no millimetre, no
homography, nothing that survives moving the camera.

Both numbers are reported, never just one: `raw_offset_px` is what the pixels
said, `offset_reference_px` what it was measured against, `corrected_offset_px`
what the findings describe.

Camera-space arm angle reference
--------------------------------
The same correction, applied to the arm angles:

    corrected arm error = measured angle - cfg["arm_reference_angles_deg"][slot]

Under perspective the four arms are not seen at 0/45/90/135. Measured against
the nominal, the two rigid arms of one cross then disagree by several degrees;
`_confidence` reads that disagreement as measurement error and collapses to
zero, while the *mean* of the pair can still land inside tolerance and raise no
finding. That combination is what produced a burnt-in "已對準 conf=0.00" on the
deployed rig, and it is why both the findings and the confidence read the
*corrected* per-arm errors here.

`FrameFeatures` is left exactly as measured: `lines[*].angle_deg` is the raw
image fit and `lines[*].error_deg` is still its distance from the nominal, so a
reader can always see what the pixels said before any reference was applied.
The corrected pair errors live on the `Diagnosis`, as
`cross_a_angle_error_deg` / `cross_b_angle_error_deg`, next to the reference
they came from. Like the offset reference, the default is the identity
(the nominal angles), which is what every synthetic fixture measures against,
and neither reference is a physical calibration.

Honesty rules this module enforces
----------------------------------
* `aligned` requires every factor inside tolerance *and* `stable_frames`
  consecutive in-tolerance measurements. One good frame is never enough.
* Insufficient features produce `undetermined` - never `aligned`, never
  `please_adjust`. A missing measurement is not evidence of being correct.
* `confidence` is `None` whenever nothing was measured. It is derived from the
  measurement's own support and self-consistency, never invented.
* A complete measurement whose confidence is below
  `cfg["min_alignment_confidence"]` is `undetermined` with reason
  `low_confidence`, even with nothing out of tolerance. "In tolerance" is not
  evidence against a measurement that contradicts itself, and 已對準 at
  confidence 0.00 is the one claim this gate exists to make impossible. The
  refused confidence and the measurement behind it are still published - the
  frame is refused, not hidden.

`diagnose` is a pure function of (features, cfg, streak). `AlignmentTracker`
is the only stateful piece and holds nothing but the streak counter.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

from laser_config import resolve_reference_mode
from laser_features import (
    CROSS_A_ARMS, CROSS_B_ARMS, NOMINAL_ARM_ANGLES, FrameFeatures, wrap_angle_error,
)

STATUSES: Tuple[str, ...] = ("aligned", "adjusting", "please_adjust", "undetermined")
PARTS: Tuple[str, ...] = ("mirror_a", "mirror_b", "cross_a", "cross_b")
DIRECTIONS: Tuple[str, ...] = ("left", "right", "up", "down", "cw", "ccw")

STATUS_TEXT_ZH: Dict[str, str] = {
    "please_adjust": "請調整",
    "adjusting": "調整中",
    "aligned": "已對準",
    # Keep the fail-closed machine status while giving the operator a useful
    # non-terminal action state. Missing evidence still never becomes a guessed
    # direction or an aligned claim.
    "undetermined": "追蹤中",
}

PART_TEXT_ZH: Dict[str, str] = {
    "mirror_a": "偏轉鏡 A",
    "mirror_b": "偏轉鏡 B",
    "cross_a": "校正十字 A",
    "cross_b": "校正十字 B",
}

DIRECTION_TEXT_ZH: Dict[str, str] = {
    "left": "向左",
    "right": "向右",
    "up": "向上",
    "down": "向下",
    "cw": "順時針",
    "ccw": "逆時針",
}

# Used only when no CJK font is available and the config allows running anyway.
# An explicit English word is honest; a tofu box is not.
STATUS_TEXT_EN: Dict[str, str] = {
    "please_adjust": "PLEASE ADJUST",
    "adjusting": "ADJUSTING",
    "aligned": "ALIGNED",
    "undetermined": "TRACKING",
}

PART_TEXT_EN: Dict[str, str] = {
    "mirror_a": "MIRROR A",
    "mirror_b": "MIRROR B",
    "cross_a": "CROSS A",
    "cross_b": "CROSS B",
}

DIRECTION_TEXT_EN: Dict[str, str] = {
    "left": "LEFT",
    "right": "RIGHT",
    "up": "UP",
    "down": "DOWN",
    "cw": "CW",
    "ccw": "CCW",
}

# Confidence is capped below 1.0: a screen stand-in never justifies certainty.
_CONFIDENCE_CAP = 0.95
# Arm support (fitted mask pixels) at which the support term saturates.
_SUPPORT_REFERENCE = 400.0
# The streak counter stops growing here; it only ever needs to reach stable_frames.
_STREAK_CAP = 1000


@dataclass(frozen=True)
class Finding:
    part: str
    direction: str
    magnitude: float
    unit: str          # "px" or "deg"

    @property
    def text(self) -> str:
        """The burnt-in Traditional Chinese line: part, direction, amount."""
        return (f"{PART_TEXT_ZH[self.part]}：{DIRECTION_TEXT_ZH[self.direction]} "
                f"{self.magnitude:.1f} {self.unit}")

    @property
    def text_en(self) -> str:
        """ASCII equivalent, for hosts with no CJK font."""
        return (f"{PART_TEXT_EN[self.part]}: {DIRECTION_TEXT_EN[self.direction]} "
                f"{self.magnitude:.1f} {self.unit}")

    def as_dict(self) -> Dict[str, Any]:
        return {
            "part": self.part,
            "part_text": PART_TEXT_ZH[self.part],
            "direction": self.direction,
            "direction_text": DIRECTION_TEXT_ZH[self.direction],
            "magnitude": round(float(self.magnitude), 2),
            "unit": self.unit,
            "text": self.text,
            "text_en": self.text_en,
        }


def _point(value: Optional[Tuple[float, float]]) -> Optional[Dict[str, float]]:
    if value is None:
        return None
    return {"x": round(float(value[0]), 3), "y": round(float(value[1]), 3)}


@dataclass(frozen=True)
class Diagnosis:
    status: str
    status_text: str
    findings: Tuple[Finding, ...] = ()
    confidence: Optional[float] = None
    reason: Optional[str] = None
    stable_streak: int = 0
    tolerances: Dict[str, float] = field(default_factory=dict)
    # All three are None together: nothing was measured, so there is no offset
    # and nothing was referenced. None of them is ever substituted with 0.0.
    raw_offset_px: Optional[Tuple[float, float]] = None
    offset_reference_px: Optional[Tuple[float, float]] = None
    corrected_offset_px: Optional[Tuple[float, float]] = None
    # Each cross's rotation against the camera-space angle reference - the
    # numbers the cross findings describe. None when that cross had no arms.
    # The raw per-arm angles and nominal errors stay on `FrameFeatures`.
    cross_a_angle_error_deg: Optional[float] = None
    cross_b_angle_error_deg: Optional[float] = None

    @property
    def measured(self) -> bool:
        return self.status != "undetermined"

    def as_dict(self) -> Dict[str, Any]:
        def num(value: Optional[float]) -> Optional[float]:
            return None if value is None else round(float(value), 3)

        return {
            "status": self.status,
            "status_text": self.status_text,
            "findings": [f.as_dict() for f in self.findings],
            "confidence": None if self.confidence is None else round(float(self.confidence), 3),
            "reason": self.reason,
            "stable_streak": int(self.stable_streak),
            "tolerances": dict(self.tolerances),
            "raw_offset_px": _point(self.raw_offset_px),
            "offset_reference_px": _point(self.offset_reference_px),
            "corrected_offset_px": _point(self.corrected_offset_px),
            "cross_a_angle_error_deg": num(self.cross_a_angle_error_deg),
            "cross_b_angle_error_deg": num(self.cross_b_angle_error_deg),
        }


def _undetermined(reason: Optional[str], tolerances: Dict[str, float]) -> Diagnosis:
    return Diagnosis(
        status="undetermined", status_text=STATUS_TEXT_ZH["undetermined"],
        findings=(), confidence=None, reason=reason or "not_measured",
        stable_streak=0, tolerances=tolerances,
    )


def offset_reference(cfg: Dict[str, Any]) -> Tuple[float, float]:
    """The configured camera-space reference, as a pair of floats.

    Absent or malformed means "no reference": `load_config` has already refused
    anything malformed, so this only has to cope with a hand-built cfg dict in
    a test.
    """
    value = cfg.get("offset_reference_px") if hasattr(cfg, "get") else None
    if value is None:
        return (0.0, 0.0)
    return (float(value[0]), float(value[1]))


def arm_reference_angles(cfg: Dict[str, Any]) -> Dict[float, float]:
    """The configured camera angle per nominal arm slot, keyed by that slot.

    Absent or the wrong length means "no reference": each slot references its
    own nominal, which is the identity. `load_config` has already refused
    anything malformed, so this only has to cope with a hand-built cfg dict in
    a test.
    """
    value = cfg.get("arm_reference_angles_deg") if hasattr(cfg, "get") else None
    if value is None or len(value) != len(NOMINAL_ARM_ANGLES):
        return {float(nominal): float(nominal) for nominal in NOMINAL_ARM_ANGLES}
    return {float(nominal): float(value[index]) % 180.0
            for index, nominal in enumerate(NOMINAL_ARM_ANGLES)}


def corrected_arm_errors_deg(features: FrameFeatures,
                             cfg: Dict[str, Any]) -> Dict[float, float]:
    """Each measured arm's error against the camera angle reference for its slot.

    Keyed by nominal slot, one entry per arm actually measured. The measurement
    itself is not touched: `features.lines[*].error_deg` stays the raw distance
    from the nominal.
    """
    references = arm_reference_angles(cfg)
    return {nominal: wrap_angle_error(fit.angle_deg, references.get(nominal, nominal))
            for nominal, fit in features.lines.items()}


def corrected_cross_errors_deg(
    features: FrameFeatures, cfg: Dict[str, Any]
) -> Tuple[Optional[float], Optional[float]]:
    """(cross A, cross B) rotation against the reference. A cross rotates
    rigidly, so its error is the mean of its arms' corrected errors; a cross
    with no measured arm is None rather than 0.0."""
    errors = corrected_arm_errors_deg(features, cfg)
    out = []
    for arms in (CROSS_A_ARMS, CROSS_B_ARMS):
        present = [errors[arm] for arm in arms if arm in errors]
        out.append(None if not present else float(sum(present) / len(present)))
    return (out[0], out[1])


def _confidence(features: FrameFeatures, cfg: Dict[str, Any]) -> float:
    """Derived from evidence appropriate to the selected geometry profile.

    A fixed-intersection profile has already validated the colour-selected spot
    against exposure and area bounds, and its reference geometry is calibrated
    rather than re-estimated per frame. Runtime arm support is intentionally not
    part of that profile's confidence.

    Generic profiles have two honest arm signals available without a physical
    reference:
      * how many mask pixels each arm fit actually used, and
      * whether the two arms of one cross agree about that cross's rotation
        (they are rigid, so disagreement is measurement error).

    The agreement is read from the *corrected* per-arm errors. Against the
    nominal, perspective alone puts a fixed several-degree gap between the two
    arms of a cross on the deployed rig, and reading that as measurement error
    is what forced the confidence to zero on every frame.
    """
    mode = resolve_reference_mode(cfg)
    if mode == "silver_ring":
        # The target is re-measured every frame, so its own fit is the
        # evidence: the ring quality (edge coverage, ROI containment, fit RMS
        # against its gate). No ring fit, no confidence.
        ring = (features.reference or {}).get("ring")
        if features.spot is None or not ring:
            return 0.0
        return float(max(0.0, min(_CONFIDENCE_CAP,
                                  _CONFIDENCE_CAP * float(ring.get("quality") or 0.0))))
    if mode == "green_x":
        # Depth of the fainter X shadow; twice the acceptance cut is full marks.
        scores = (features.reference or {}).get("x_scores") or {}
        if features.spot is None or len(scores) < len(CROSS_B_ARMS):
            return 0.0
        depth = min(scores.values()) / (2.0 * float(cfg["green_x_min_score"]))
        return float(_CONFIDENCE_CAP * max(0.0, min(1.0, depth)))
    if cfg.get("fixed_intersection_px") is not None:
        return float(_CONFIDENCE_CAP if features.spot is not None else 0.0)

    supports = [fit.support_px for fit in features.lines.values()]
    support_term = min(1.0, (sum(supports) / len(supports)) / _SUPPORT_REFERENCE) if supports else 0.0

    arm_errors = corrected_arm_errors_deg(features, cfg)
    tolerance = float(cfg["angle_tolerance_deg"])
    agreement_term = 1.0
    for arms in (CROSS_A_ARMS, CROSS_B_ARMS):
        if all(arm in arm_errors for arm in arms):
            spread = abs(arm_errors[arms[0]] - arm_errors[arms[1]])
            agreement_term = min(agreement_term, max(0.0, 1.0 - spread / (2.0 * tolerance)))

    return float(max(0.0, min(_CONFIDENCE_CAP, _CONFIDENCE_CAP * support_term * agreement_term)))


def _mirror_findings(offset: Tuple[float, float], tolerance: float) -> list:
    dx, dy = float(offset[0]), float(offset[1])
    out = []
    if abs(dx) > tolerance:
        # Spot right of the intersection -> it has to move left.
        out.append(Finding("mirror_a", "left" if dx > 0 else "right", abs(dx), "px"))
    if abs(dy) > tolerance:
        # Image y grows downward: spot below the intersection -> move it up.
        out.append(Finding("mirror_b", "up" if dy > 0 else "down", abs(dy), "px"))
    return out


def _cross_findings(cross_a: Optional[float], cross_b: Optional[float],
                    tolerance: float) -> list:
    """From the corrected cross errors, so a finding names a real rotation."""
    out = []
    for part, error in (("cross_a", cross_a), ("cross_b", cross_b)):
        if error is None or abs(error) <= tolerance:
            continue
        # A positive error is a clockwise rotation in image space, so the
        # correction is counter-clockwise.
        out.append(Finding(part, "ccw" if error > 0 else "cw", abs(error), "deg"))
    return out


def diagnose(features: FrameFeatures, cfg: Dict[str, Any], stable_streak: int = 0) -> Diagnosis:
    """Diagnose one measurement. Pure: the streak is an argument, not state."""
    tolerances = {
        "offset_px": float(cfg["offset_tolerance_px"]),
        "angle_deg": float(cfg["angle_tolerance_deg"]),
        "stable_frames": int(cfg["stable_frames"]),
    }

    if features is None or not features.measured or features.offset_px is None:
        return _undetermined(None if features is None else features.reason, tolerances)

    offset_tolerance = float(cfg["offset_tolerance_px"])
    angle_tolerance = float(cfg["angle_tolerance_deg"])

    # The measured offset is left exactly as the pixels gave it; the reference
    # is subtracted here, for the diagnosis only.
    raw = (float(features.offset_px[0]), float(features.offset_px[1]))
    reference = offset_reference(cfg)
    corrected = (raw[0] - reference[0], raw[1] - reference[1])

    # Likewise for the angles: the measured fits stay raw, the reference is
    # subtracted here, for the diagnosis only.
    cross_a, cross_b = corrected_cross_errors_deg(features, cfg)

    findings = _mirror_findings(corrected, offset_tolerance)
    if cfg.get("adjustable_crosses", True):
        findings += _cross_findings(cross_a, cross_b, angle_tolerance)
    # Worst first, grouped by unit so pixels and degrees are not compared.
    findings.sort(key=lambda f: (f.unit, -f.magnitude))

    confidence = _confidence(features, cfg)
    minimum = float(cfg.get("min_alignment_confidence", 0.0)) if hasattr(cfg, "get") else 0.0

    if findings:
        # Out of tolerance is actionable whatever the confidence, and the weak
        # confidence is published alongside rather than suppressed.
        status = "please_adjust"
        streak = 0
    elif confidence < minimum:
        # Nothing to report and nothing to believe: a complete measurement that
        # contradicts itself is refused, not promoted to 調整中 / 已對準.
        return Diagnosis(
            status="undetermined", status_text=STATUS_TEXT_ZH["undetermined"],
            findings=(), confidence=confidence, reason="low_confidence",
            stable_streak=0, tolerances=tolerances,
            raw_offset_px=raw, offset_reference_px=reference, corrected_offset_px=corrected,
            cross_a_angle_error_deg=cross_a, cross_b_angle_error_deg=cross_b,
        )
    else:
        streak = min(_STREAK_CAP, int(stable_streak) + 1)
        # In tolerance is not yet aligned: it has to hold for stable_frames.
        status = "aligned" if streak >= int(cfg["stable_frames"]) else "adjusting"

    return Diagnosis(
        status=status, status_text=STATUS_TEXT_ZH[status], findings=tuple(findings),
        confidence=confidence, reason=None, stable_streak=streak, tolerances=tolerances,
        raw_offset_px=raw, offset_reference_px=reference, corrected_offset_px=corrected,
        cross_a_angle_error_deg=cross_a, cross_b_angle_error_deg=cross_b,
    )


class AlignmentTracker:
    """Holds the stability streak across measurements. Nothing else."""

    def __init__(self, cfg: Dict[str, Any]):
        self._cfg = cfg
        self.stable_streak = 0

    def reset(self) -> None:
        self.stable_streak = 0

    def update(self, features: FrameFeatures) -> Diagnosis:
        diagnosis = diagnose(features, self._cfg, self.stable_streak)
        # An undetermined or out-of-tolerance frame restarts the streak, so a
        # dropout can never be counted as time spent aligned.
        self.stable_streak = diagnosis.stable_streak
        return diagnosis
