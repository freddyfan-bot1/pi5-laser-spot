"""Which mirror knob to turn, and which way, for the current corrected offset.

A lookup on top of the diagnosis: it measures nothing and never changes the
findings. One spot has only two observable axes, so `active_mapping` names one
knob per axis; the other two physical knobs are described but never suggested.

A knob is named only for a current, locked, confident measurement that already
asks for an adjustment, and only when the mapping may be trusted: the
`simulator` profile (published as `mapping_verified: false`), or any other
profile once `verified` is set after checking the real mirrors. No turn count,
angle or command is ever produced.
"""
from __future__ import annotations

from typing import Any, Dict, List

from laser_diagnose import Diagnosis
from laser_features import FrameFeatures

POSITION_TEXT_ZH = {"upper_right": "右上方旋鈕", "lower_left": "左下方旋鈕",
                    "near": "靠近使用者的旋鈕（{knob}）", "far": "遠離使用者的旋鈕（{knob}）"}
ROTATION_TEXT_ZH = {"CW": "順時針", "CCW": "逆時針"}


def knob_guidance(features: FrameFeatures, diagnosis: Diagnosis,
                  cfg: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Suggested turns, most important first; [] when none can be trusted."""
    guide = cfg["knob_guidance"]
    if not guide["enabled"] or not (guide["verified"] or guide["profile"] == "simulator"):
        return []
    if diagnosis.status != "please_adjust" or (features.reference or {}).get("locked") is not True:
        return []
    if diagnosis.confidence is None or diagnosis.confidence < float(cfg["min_alignment_confidence"]):
        return []

    # The mirror findings already carry the tolerance test and the direction the
    # spot has to move. Largest first; x (mirror_a) wins a tie.
    axis = {"mirror_a": "x", "mirror_b": "y"}
    moves = sorted((f for f in diagnosis.findings if f.part in axis),
                   key=lambda f: (-f.magnitude, axis[f.part]))
    if guide["single_step_adjustment"]:
        moves = moves[:1]
    out = []
    for finding in moves:
        mapping = guide["active_mapping"][axis[finding.part]]
        knob = guide["physical_knobs"][mapping["knob"]]
        rotation = "CW" if finding.direction == mapping["cw_direction"] else "CCW"
        out.append({
            "mirror": knob["mirror"],
            "knob": mapping["knob"],
            "position": knob["position"],
            "rotation": rotation,
            "target_direction": finding.direction,
            "mapping_profile": guide["profile"],
            "mapping_verified": guide["verified"],
            "message": f"請{ROTATION_TEXT_ZH[rotation]}微調偏轉鏡 {knob['mirror']} "
                       f"{POSITION_TEXT_ZH[knob['position']].format(knob=mapping['knob'])}",
        })
    return out
