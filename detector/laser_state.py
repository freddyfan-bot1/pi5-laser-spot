"""Immutable-snapshot store for the newest alignment result (contract v2).

Design rules this module enforces:

  * The raw measured offset and the EMA-filtered offset are stored separately;
    the API never presents a smoothed value as the measurement.
  * The offset is published three ways at once - `raw_offset_px` as the pixels
    gave it, `offset_reference_px` as the camera-space constant it was measured
    against, `corrected_offset_px` as what the findings describe. Publishing
    only the corrected one would hide which rig the reference belongs to.
    `offset_px` keeps its original meaning: the raw measurement.
  * `cross_a_angle_error_deg` / `cross_b_angle_error_deg` are the rotations the
    findings describe, i.e. corrected against the camera-space angle reference.
    The `arms` map alongside them keeps each arm's raw fitted angle and its raw
    distance from the nominal, and `diagnostics.arm_reference_angles_deg` names
    the reference, so no corrected angle stands on its own either.
  * An unmeasured factor is `null`. There is no code path that substitutes 0.0,
    and `confidence` stays `null` unless something was measured.
  * A result older than `stale_ms` stops claiming a status: it reports
    `undetermined` / 無法判定 with reason `stale_result`. A stale frame that
    once said 已對準 must never keep saying it.
  * Millimetre and calibration fields stay null until a physical calibration
    exists. There is no code path that fills them.
  * Exactly one JPEG is retained, bound to the current seq, so JSON and image
    can never disagree and memory cannot grow.
"""
from __future__ import annotations

import copy
import threading
import time
from collections import deque
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

from laser_config import resolve_reference_mode
from laser_cross import CrossResult
from laser_diagnose import STATUS_TEXT_ZH, Diagnosis
from laser_features import FrameFeatures
from laser_guidance import knob_guidance

CONTRACT_VERSION = 2

CONTRACT_KEYS: Tuple[str, ...] = (
    "version",
    "seq",
    "source",
    "capture_time_utc",
    "age_ms",
    "valid",
    "stale",
    "status",
    "status_text",
    "findings",
    "confidence",
    "spot_pixel",
    "intersection_pixel",
    "offset_px",
    "filtered_offset_px",
    "raw_offset_px",
    "offset_reference_px",
    "corrected_offset_px",
    "cross_a_angle_error_deg",
    "cross_b_angle_error_deg",
    "arms",
    "exposure",
    "diagnostics",
    "target_mm",
    "offset_mm",
    "calibration_id",
    "jpeg_url",
    # Whether the removable plus is installed (laser_cross.py). Independent of
    # `status`; null when cross_detection is disabled.
    "cross_detection",
    # Suggested knob turns (laser_guidance.py); [] whenever none can be trusted.
    "knob_guidance",
)

DIAGNOSTIC_KEYS: Tuple[str, ...] = (
    "reason",
    "frame_width",
    "frame_height",
    "stale_threshold_ms",
    "ema_alpha",
    "miss_streak",
    "detector_fps",
    "analysis_fps",
    "spot_area_px",
    "arms_found",
    "stable_streak",
    "tolerances",
    # The camera-space angle reference `cross_*_angle_error_deg` was corrected
    # by. Configuration, like `tolerances`, so it is echoed even when nothing
    # was measured - and it belongs here rather than in the top-level contract,
    # which stays exactly as v2 defined it.
    "arm_reference_angles_deg",
    # Where the Mirror A/B target (`intersection_pixel`, legacy name) comes
    # from: generic_arms / fixed_intersection / silver_ring. Configuration, so
    # always echoed.
    "reference_mode",
    # Per-frame reference detail for modes that measure one (silver_ring:
    # source, lock state, ring fit and quality, or why there is none). null
    # for the other modes and whenever the result is absent or stale.
    "reference",
)

# Consecutive unmeasured frames after which the EMA is reseeded instead of dragged.
FILTER_RESET_MISSES = 10


def _utc_iso(epoch_seconds: float) -> str:
    return datetime.fromtimestamp(epoch_seconds, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + \
        f"{int((epoch_seconds % 1) * 1000):03d}Z"


def _point(value: Optional[Tuple[float, float]]) -> Optional[Dict[str, float]]:
    if value is None:
        return None
    return {"x": round(float(value[0]), 3), "y": round(float(value[1]), 3)}


class LatestStore:
    def __init__(self, cfg: Dict[str, Any], clock=time.time):
        self._cfg = cfg
        self._clock = clock
        self._lock = threading.Lock()
        self._seq = 0
        self._jpeg: Optional[bytes] = None
        self._jpeg_seq = 0
        self._capture_time: Optional[float] = None
        self._features: Optional[FrameFeatures] = None
        self._diagnosis: Optional[Diagnosis] = None
        self._cross: Optional[CrossResult] = None
        self._filtered: Optional[Tuple[float, float]] = None
        self._frame_width = 0
        self._frame_height = 0
        self._miss_streak = 0
        self._trajectory: deque = deque(maxlen=int(cfg["trajectory_len"]))
        self._fps = 0.0
        self._last_publish: Optional[float] = None

    # ---------------- write side (detector thread only) ----------------

    def publish(
        self,
        features: FrameFeatures,
        diagnosis: Diagnosis,
        frame_width: int,
        frame_height: int,
        capture_time: float,
        jpeg_bytes: Optional[bytes] = None,
        cross: Optional[CrossResult] = None,
    ) -> Dict[str, Any]:
        """Commit one frame result and return its snapshot."""
        with self._lock:
            alpha = float(self._cfg["ema_alpha"])
            measured = features is not None and features.measured and features.offset_px is not None

            if measured:
                raw = (float(features.offset_px[0]), float(features.offset_px[1]))
                if self._filtered is None or self._miss_streak >= FILTER_RESET_MISSES:
                    self._filtered = raw
                else:
                    self._filtered = (
                        alpha * raw[0] + (1.0 - alpha) * self._filtered[0],
                        alpha * raw[1] + (1.0 - alpha) * self._filtered[1],
                    )
                self._miss_streak = 0
                if features.spot is not None:
                    self._trajectory.append((float(features.spot[0]), float(features.spot[1])))
            else:
                self._miss_streak += 1

            if self._last_publish is not None:
                dt = capture_time - self._last_publish
                if dt > 0:
                    inst = 1.0 / dt
                    self._fps = inst if self._fps <= 0 else self._fps * 0.9 + inst * 0.1
            self._last_publish = capture_time

            self._seq += 1
            self._features = features
            self._diagnosis = diagnosis
            self._cross = cross
            self._capture_time = float(capture_time)
            self._frame_width = int(frame_width)
            self._frame_height = int(frame_height)
            # Exactly one retained frame, always the current seq.
            self._jpeg = jpeg_bytes
            self._jpeg_seq = self._seq
            return self._snapshot_locked(self._clock())

    # ---------------- read side (HTTP threads) ----------------

    @property
    def current_seq(self) -> int:
        with self._lock:
            return self._seq

    @property
    def stored_frame_count(self) -> int:
        with self._lock:
            return 1 if self._jpeg is not None else 0

    def attach_jpeg(self, seq: int, jpeg_bytes: bytes) -> bool:
        """Bind the annotated frame to its seq.

        The overlay is rendered from the published snapshot, so the image can
        only be attached after publish(). A late attach for a superseded seq is
        refused rather than silently stored against the current one.
        """
        with self._lock:
            if int(seq) != self._seq:
                return False
            self._jpeg = jpeg_bytes
            self._jpeg_seq = self._seq
            return True

    def jpeg_for_seq(self, seq: int) -> Optional[bytes]:
        """Fail closed: only the current seq's frame is ever returned."""
        with self._lock:
            if self._jpeg is None or int(seq) != self._jpeg_seq:
                return None
            return self._jpeg

    def trajectory(self) -> List[Tuple[float, float]]:
        with self._lock:
            return list(self._trajectory)

    def snapshot(self, now: Optional[float] = None) -> Dict[str, Any]:
        with self._lock:
            return self._snapshot_locked(self._clock() if now is None else float(now))

    def _snapshot_locked(self, now: float) -> Dict[str, Any]:
        stale_ms = int(self._cfg["stale_ms"])
        features = self._features
        diagnosis = self._diagnosis

        if features is None or diagnosis is None or self._capture_time is None:
            age_ms: Optional[int] = None
            stale = True
            capture_iso: Optional[str] = None
        else:
            age_ms = int(round((now - self._capture_time) * 1000.0))
            stale = age_ms > stale_ms
            capture_iso = _utc_iso(self._capture_time)

        # What may be reported at all. A stale result describes a moment that has
        # passed, so none of its measurements are presented as current.
        if features is None or diagnosis is None:
            reason: Optional[str] = "no_result_yet"
            present = False
        elif stale:
            reason = "stale_result"
            present = False
        else:
            # The diagnosis may refuse a frame the measurement itself completed
            # (`low_confidence`); on every other path the two agree.
            reason = diagnosis.reason or features.reason
            present = True

        measured = bool(present and features is not None and features.measured)

        if present and diagnosis is not None:
            status = diagnosis.status
            findings = [f.as_dict() for f in diagnosis.findings]
            confidence = diagnosis.confidence
            stable_streak = diagnosis.stable_streak
            tolerances = dict(diagnosis.tolerances)
        else:
            status = "undetermined"
            findings = []
            confidence = None
            stable_streak = 0
            tolerances = {
                "offset_px": float(self._cfg["offset_tolerance_px"]),
                "angle_deg": float(self._cfg["angle_tolerance_deg"]),
                "stable_frames": int(self._cfg["stable_frames"]),
            }

        if measured and features is not None:
            spot = _point(features.spot)
            intersection = _point(features.intersection)
            offset = _point(features.offset_px)
            filtered = _point(self._filtered)
            # Taken from the diagnosis, which is the only thing that applied the
            # reference; recomputing them here could disagree with the findings.
            raw_offset = _point(diagnosis.raw_offset_px)
            reference = _point(diagnosis.offset_reference_px)
            corrected = _point(diagnosis.corrected_offset_px)
            # Also taken from the diagnosis: these are the corrected rotations
            # the findings describe. The `arms` map below keeps each arm's raw
            # fitted angle and its raw distance from the nominal, so publishing
            # the corrected pair hides nothing.
            cross_a = diagnosis.cross_a_angle_error_deg
            cross_b = diagnosis.cross_b_angle_error_deg
            arms = {f"{int(k)}": v.as_dict() for k, v in sorted(features.lines.items())}
            exposure = features.exposure.as_dict()
            spot_area = features.spot_area_px
            arms_found = len(features.lines)
        else:
            # Nothing measurable: every measurement field is null, not zero.
            # That includes the reference - with no offset to correct, naming
            # what it would have been corrected against would be noise.
            spot = intersection = offset = filtered = None
            raw_offset = reference = corrected = None
            cross_a = cross_b = None
            arms = {}
            exposure = (features.exposure.as_dict() if (present and features is not None)
                        else {"verdict": "invalid", "usable": False})
            spot_area = features.spot_area_px if (present and features is not None) else None
            arms_found = len(features.lines) if (present and features is not None) else 0

        if not self._cfg["cross_detection"]["enabled"]:
            cross = None
        elif present and self._cross is not None:
            cross = self._cross.as_dict()
        else:
            cross = CrossResult(reason=reason).as_dict()

        diagnostics = {
            "reason": reason,
            "frame_width": self._frame_width,
            "frame_height": self._frame_height,
            "stale_threshold_ms": stale_ms,
            "ema_alpha": float(self._cfg["ema_alpha"]),
            "miss_streak": self._miss_streak,
            "detector_fps": round(self._fps, 2),
            "analysis_fps": int(self._cfg["analysis_fps"]),
            "spot_area_px": None if spot_area is None else round(float(spot_area), 1),
            "arms_found": int(arms_found),
            "stable_streak": int(stable_streak),
            "tolerances": tolerances,
            "arm_reference_angles_deg": [
                float(value) for value in self._cfg["arm_reference_angles_deg"]],
            "reference_mode": resolve_reference_mode(self._cfg),
            # Only the current, non-stale frame's reference: a ring from a
            # moment that has passed is never presented.
            "reference": (copy.deepcopy(features.reference)
                          if present and features is not None else None),
        }

        snap = {
            "version": CONTRACT_VERSION,
            "seq": self._seq,
            "source": self._cfg["source_name"],
            "capture_time_utc": capture_iso,
            "age_ms": age_ms,
            # valid means "this is a current, complete measurement"; it does not
            # mean aligned.
            "valid": measured,
            "stale": stale,
            "status": status,
            "status_text": STATUS_TEXT_ZH[status],
            "findings": findings,
            "confidence": None if confidence is None else round(float(confidence), 3),
            "spot_pixel": spot,
            "intersection_pixel": intersection,
            "offset_px": offset,
            "filtered_offset_px": filtered,
            "raw_offset_px": raw_offset,
            "offset_reference_px": reference,
            "corrected_offset_px": corrected,
            "cross_a_angle_error_deg": None if cross_a is None else round(float(cross_a), 3),
            "cross_b_angle_error_deg": None if cross_b is None else round(float(cross_b), 3),
            "arms": arms,
            "exposure": exposure,
            "diagnostics": diagnostics,
            # Never populated before a physical calibration exists.
            "target_mm": None,
            "offset_mm": None,
            "calibration_id": None,
            "jpeg_url": f"/api/laser/frame.jpg?seq={self._seq}",
            "cross_detection": cross,
            "knob_guidance": (knob_guidance(features, diagnosis, self._cfg)
                              if measured and diagnosis is not None else []),
        }
        # Key order is the published contract order.
        ordered = {key: snap[key] for key in CONTRACT_KEYS}
        return copy.deepcopy(ordered)
