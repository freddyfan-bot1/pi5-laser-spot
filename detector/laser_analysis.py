"""Center-hit observation analysis over a series of /api/laser/latest samples.

What this measures: how often the *detected* spot was observed within a stated
normalized tolerance of the *camera frame* centre, and how regularly that
recurred. Nothing here is calibrated to the screen or to millimetres, so the
result is an observation of cadence, not a geometric accuracy claim.
"""
from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional

DISCLAIMER = (
    "Observation only: near-centre means within the stated normalized tolerance of the "
    "camera frame centre. This is not a calibrated geometric measurement and does not "
    "establish screen-to-camera alignment or physical accuracy."
)

# A cadence claim needs at least this much wall time and this many events.
MIN_DURATION_S = 12.0
MIN_EVENTS = 2
# Tolerated deviation of each observed interval from the expected period.
PERIOD_TOLERANCE_S = 0.75
# A dwell survives this much time without an in-tolerance sample. Dropping one
# or two frames inside a dwell is a detection miss, not the spot leaving the
# centre; anything longer closes the event rather than assuming continuity.
GAP_TOLERANCE_S = 0.5


def _distance(normalized: Dict[str, Any]) -> Optional[float]:
    try:
        dx = float(normalized["x"]) - 0.5
        dy = float(normalized["y"]) - 0.5
    except (KeyError, TypeError, ValueError):
        return None
    return (dx * dx + dy * dy) ** 0.5


def analyze_center_hits(
    samples: Iterable[Dict[str, Any]],
    tolerance: float,
    expected_period_s: float,
) -> Dict[str, Any]:
    """Collapse consecutive near-centre samples into events and report cadence."""
    raw = list(samples)
    total = len(raw)

    # Each seq is one detector result; polling may return the same seq twice.
    unique: List[Dict[str, Any]] = []
    seen = set()
    for item in raw:
        seq = item.get("seq")
        key = seq if seq is not None else ("t", item.get("t"))
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)

    times = [float(item["t"]) for item in unique if item.get("t") is not None]
    duration = (max(times) - min(times)) if times else 0.0

    valid = 0
    min_distance: Optional[float] = None
    events: List[Dict[str, float]] = []
    current: Optional[Dict[str, float]] = None

    for item in unique:
        normalized = item.get("normalized")
        if not item.get("valid") or not normalized:
            # A miss contributes nothing. It only closes the open dwell once the
            # gap since the last in-tolerance sample exceeds GAP_TOLERANCE_S.
            if current is not None and float(item.get("t", 0.0)) - current["end_s"] > GAP_TOLERANCE_S:
                events.append(current)
                current = None
            continue
        valid += 1
        distance = _distance(normalized)
        if distance is None:
            continue
        if min_distance is None or distance < min_distance:
            min_distance = distance
        t = float(item.get("t", 0.0))
        if distance <= tolerance:
            if current is not None and t - current["end_s"] > GAP_TOLERANCE_S:
                events.append(current)
                current = None
            if current is None:
                current = {"start_s": t, "end_s": t, "min_distance": distance, "samples": 1}
            else:
                current["end_s"] = t
                current["samples"] += 1
                current["min_distance"] = min(current["min_distance"], distance)
        elif current is not None:
            events.append(current)
            current = None
    if current is not None:
        events.append(current)

    intervals = [
        round(events[i]["start_s"] - events[i - 1]["start_s"], 3)
        for i in range(1, len(events))
    ]
    mean_interval = round(sum(intervals) / len(intervals), 3) if intervals else None
    longest_dwell = round(max((e["end_s"] - e["start_s"] for e in events), default=0.0), 3)

    meets = (
        duration >= MIN_DURATION_S
        and len(events) >= MIN_EVENTS
        and bool(intervals)
        and all(abs(i - expected_period_s) <= PERIOD_TOLERANCE_S for i in intervals)
    )

    return {
        "tolerance_normalized": tolerance,
        "expected_period_s": expected_period_s,
        "duration_s": round(duration, 3),
        "samples_total": total,
        "samples_unique_seq": len(unique),
        "samples_valid": valid,
        "events": len(events),
        "event_detail": [
            {
                "start_s": round(e["start_s"], 3),
                "end_s": round(e["end_s"], 3),
                "dwell_s": round(e["end_s"] - e["start_s"], 3),
                "samples": int(e["samples"]),
                "min_distance_normalized": round(e["min_distance"], 5),
            }
            for e in events
        ],
        "intervals_s": intervals,
        "mean_interval_s": mean_interval,
        "longest_dwell_s": longest_dwell,
        "min_distance_normalized": round(min_distance, 5) if min_distance is not None else None,
        "meets_expected_period": meets,
        "min_duration_required_s": MIN_DURATION_S,
        "period_tolerance_s": PERIOD_TOLERANCE_S,
        "gap_tolerance_s": GAP_TOLERANCE_S,
        "disclaimer": DISCLAIMER,
    }
