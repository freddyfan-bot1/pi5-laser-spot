"""green_x mode: the X shadow in the green spot is the target, not the ring."""
import os
import sys

import cv2
import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "detector"))

from laser_config import load_config  # noqa: E402
from laser_diagnose import AlignmentTracker, diagnose  # noqa: E402
from laser_features import FeatureAnalyzer, measure_features  # noqa: E402

X = (310.0, 317.0)


def config(**extra):
    return load_config(os.path.join(ROOT, "config", "detector.json"), overrides={
        "reference_mode": "green_x", "cross_detection": {"enabled": False},
        "offset_reference_px": [0.0, 0.0], **extra})


def scene(x=X, light=X, arms=((0, 7), (90, 8), (45, 4), (135, 4)), amp=70.0, ring=None):
    rng = np.random.default_rng(3)
    yy, xx = np.mgrid[:640, :640].astype(float)
    d = np.hypot(xx - light[0], yy - light[1])
    lit = np.clip(1 - (d / 44) ** 4, 0, 1) * amp
    for angle, width in arms:
        t = np.radians(angle)
        off = np.abs(-np.sin(t) * (xx - x[0]) + np.cos(t) * (yy - x[1]))
        lit = lit * (1 - 0.85 * np.clip(width / 2 - off + 0.5, 0, 1))
    lit = cv2.GaussianBlur(lit, (0, 0), 1.3) * (1 + rng.normal(0, 0.2, lit.shape))
    frame = np.full((640, 640, 3), 130.0) + rng.normal(0, 1.5, (640, 640, 1))
    if ring:
        r = np.hypot(xx - ring[0], yy - ring[1])
        frame[(r > 112) & (r < 148)] = 185.0
    frame[:140] = frame[500:] = 0
    frame[:, :, 1] += lit
    return np.clip(frame, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("light", [(0, 0), (8, 0), (0, -8), (-12, 6), (15, 15)])
def test_target_stays_on_the_x_when_the_light_moves(light):
    f = measure_features(scene(light=(X[0] + light[0], X[1] + light[1])), config())
    assert f.measured, f.reason
    assert np.allclose(f.intersection, X, atol=0.6)
    for got, want in zip(f.offset_px, light):
        assert abs(got) < 1.0 if want == 0 else got * want > 0 and abs(got) >= abs(want) - 1


def test_the_ring_position_does_not_matter():
    a = measure_features(scene(ring=(310, 315)), config())
    b = measure_features(scene(ring=(325, 305)), config())
    assert np.allclose(a.offset_px, b.offset_px, atol=0.3)


@pytest.mark.parametrize("arms", [(), ((0, 7), (90, 8)), ((0, 7), (90, 8), (45, 4))])
def test_no_complete_x_is_no_target(arms):
    f = measure_features(scene(arms=arms), config())
    assert not f.measured and f.reason == "x_not_found"
    assert f.intersection is None and f.offset_px is None


def test_no_light_is_no_spot():
    assert measure_features(scene(amp=0.0), config()).reason == "no_spot"


def test_reference_zeroes_the_calibrated_pose_and_aligns():
    shifted = scene(light=(X[0] + 5, X[1]))
    raw = measure_features(shifted, config()).offset_px
    cfg = config(offset_reference_px=[raw[0], raw[1]])
    analyzer, tracker = FeatureAnalyzer(cfg), AlignmentTracker(cfg)
    assert [tracker.update(analyzer.measure(shifted)).status for _ in range(3)][-1] == "aligned"
    assert diagnose(measure_features(scene(), cfg), cfg).status == "please_adjust"


def test_config_is_checked():
    for bad in ({"green_x_min_score": 0}, {"green_x_min_score": True},
                {"spot_color_mode": "luminance"}):
        with pytest.raises(ValueError):
            config(**bad)


def test_overlay_does_not_draw_lines_over_the_x():
    from laser_overlay import draw_overlay
    frame = np.full((640, 640, 3), 100, np.uint8)
    snapshot = {"status": "aligned", "spot_pixel": {"x": 310, "y": 317},
                "intersection_pixel": {"x": 310, "y": 317},
                "diagnostics": {"reference_mode": "green_x"}}
    arms = {"45": {"angle_deg": 45.0}, "135": {"angle_deg": 135.0}}
    without = draw_overlay(frame, {**snapshot, "arms": {}}, [], {}, None)
    assert np.array_equal(draw_overlay(frame, {**snapshot, "arms": arms}, [], {}, None), without)
    snapshot["diagnostics"] = {"reference_mode": "generic_arms"}
    assert not np.array_equal(draw_overlay(frame, {**snapshot, "arms": arms}, [], {}, None), without)
