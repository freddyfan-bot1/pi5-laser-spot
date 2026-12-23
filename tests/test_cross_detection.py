"""Removable-plus detection: per-frame verdict, confirmation, publication."""
import math
import os
import sys
import unittest
from unittest import mock

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "detector"))

from laser_config import DEFAULT_CONFIG, load_config  # noqa: E402
from laser_cross import CrossResult, CrossTracker, measure_cross  # noqa: E402
from laser_diagnose import diagnose  # noqa: E402
from laser_exposure import assess_exposure  # noqa: E402
from laser_features import FrameFeatures, source_lost_features  # noqa: E402
from laser_main import FrameProcessor  # noqa: E402
from laser_overlay import finding_labels  # noqa: E402
from laser_state import LatestStore  # noqa: E402

RING = (355.0, 306.0)
RADIUS = 88.0
FACE = 150.0


def cfg(cross=None, **overrides):
    return load_config(overrides={
        "reference_mode": "silver_ring", "spot_color_mode": "green_excess",
        "offset_tolerance_px": 3.0, "ring_max_step_px": 2.0,
        "cross_detection": {"enabled": True, **(cross or {})}, **overrides})


def scene(spot=(0.0, 0.0), plus=True, x=True, light=60.0, centre=RING):
    """Green disc cut by gray separators through `centre`; `spot` is its offset."""
    yy, xx = np.mgrid[0:640, 0:640].astype(np.float64)
    dx, dy = xx - centre[0], yy - centre[1]
    r = np.hypot(dx - spot[0], dy - spot[1]) / (0.23 * RADIUS)
    green = np.interp(r, [0, 0.3, 0.68, 0.9, 1], [1, 0.96, 0.73, 0.33, 0]) * light
    lines = ([(0, 4.1), (90, 4.1)] if plus else []) + ([(45, 2.1), (135, 2.1)] if x else [])
    for angle, width in lines:
        t = math.radians(angle)
        distance = np.abs(-math.sin(t) * dx + math.cos(t) * dy)
        green *= 1.0 - np.clip(width / 2 + 0.5 - distance, 0, 1)
    frame = np.repeat(np.full((640, 640, 1), FACE), 3, axis=2)
    frame[:, :, 1] += cv2.GaussianBlur(green, (0, 0), 0.8)
    noise = np.random.default_rng(7).normal(0, 3, frame.shape)
    return np.clip(frame + noise, 0, 255).astype(np.uint8)


def features(frame, spot=(0.0, 0.0), measured=True):
    ring = {"centre": {"x": RING[0], "y": RING[1]}, "axes": [2 * RADIUS, 2 * RADIUS],
            "angle_deg": 0.0, "quality": 0.8}
    return FrameFeatures(
        exposure=assess_exposure(frame, cfg()), spot=(RING[0] + spot[0], RING[1] + spot[1]),
        spot_area_px=900.0, intersection=RING if measured else None, lines={},
        cross_a_error_deg=None, cross_b_error_deg=None,
        offset_px=tuple(spot) if measured else None, measured=measured,
        reason=None if measured else "ring_acquiring", reference={"ring": ring})


def verdict(spot=(0.0, 0.0), config=None, **kwargs):
    frame = scene(spot, **kwargs)
    return measure_cross(frame, features(frame, spot), config or cfg())


class TestVerdict(unittest.TestCase):
    def test_installed_and_removed_are_told_apart_wherever_both_lines_are_lit(self):
        for spot in ((0, 0), (9, -6), (-12, 5), (4, 12)):
            with self.subTest(spot=spot):
                self.assertEqual(verdict(spot).status, "installed")
                self.assertEqual(verdict(spot, plus=False).status, "removed")

    def test_unlit_lines_are_undetermined_never_removed(self):
        for spot in ((30, 0), (0, -30), (24, 24)):
            for plus in (True, False):
                with self.subTest(spot=spot, plus=plus):
                    self.assertEqual(verdict(spot, plus=plus).status, "undetermined")

    def test_without_a_visible_x_a_missing_plus_is_not_claimed(self):
        result = verdict(plus=False, x=False)
        self.assertEqual((result.status, result.reason), ("undetermined", "cross_x_not_seen"))

    def test_no_light_blur_and_cover_fail_closed(self):
        self.assertEqual(verdict(light=5.0).reason, "cross_weak_light")
        for plus in (True, False):
            frame = scene(plus=plus)
            blurred = cv2.GaussianBlur(frame, (0, 0), 4.0)
            self.assertEqual(measure_cross(blurred, features(frame), cfg()).status, "undetermined")
            covered = frame.copy()
            x, y = map(int, RING)
            covered[y:y + 40, x - 40:x + 40] = int(FACE)
            self.assertEqual(measure_cross(covered, features(frame), cfg()).reason, "cross_covered")

    def test_unmeasured_frame_keeps_its_reason(self):
        frame = scene()
        self.assertEqual(measure_cross(frame, features(frame, measured=False), cfg()).reason,
                         "ring_acquiring")

    def test_the_offset_reference_moves_the_expected_centre(self):
        frame = scene(centre=(RING[0] - 4, RING[1] - 4), plus=False)
        found = measure_cross(frame, features(frame, (-4.0, -4.0)),
                              cfg(offset_reference_px=[-4.0, -4.0]))
        self.assertEqual(found.status, "removed")

    def test_a_plus_declared_fixed_is_never_reported_removed(self):
        self.assertEqual(verdict(plus=False, config=cfg({"removable": False})).status,
                         "undetermined")


class TestConfirmation(unittest.TestCase):
    def setUp(self):
        self.tracker = CrossTracker(cfg())
        self.on, self.off = scene(), scene(plus=False)

    def feed(self, frame, measured=True):
        return self.tracker.update(frame, features(frame, measured=measured))

    def test_three_frames_confirm_each_change(self):
        for frame, status in ((self.on, "installed"), (self.off, "removed"),
                              (self.on, "installed")):
            results = [self.feed(frame) for _ in range(4)]
            self.assertEqual([r.status for r in results],
                             ["undetermined", "undetermined", status, status])
            self.assertEqual(results[0].reason, "cross_confirming")

    def test_an_unmeasured_frame_restarts_the_count(self):
        for _ in range(3):
            self.feed(self.off)
        self.assertEqual(self.feed(self.off, measured=False).status, "undetermined")
        self.assertEqual([self.feed(self.off).status for _ in range(3)],
                         ["undetermined", "undetermined", "removed"])


class TestPublication(unittest.TestCase):
    def setUp(self):
        self.now = 1000.0
        self.cfg = cfg()
        self.store = LatestStore(self.cfg, clock=lambda: self.now)

    def publish(self, status):
        frame = scene()
        measured = features(frame)
        return self.store.publish(measured, diagnose(measured, self.cfg, 5), 640, 640,
                                  self.now, cross=CrossResult(status=status))

    def test_cross_state_is_independent_of_alignment(self):
        snapshot = self.publish("removed")
        self.assertEqual(snapshot["status"], "aligned")
        cross = snapshot["cross_detection"]
        self.assertEqual((cross["status"], cross["plus_pattern_detected"], cross["message"]),
                         ("removed", False, "校正十字未安裝"))
        self.assertIs(self.publish("installed")["cross_detection"]["plus_pattern_detected"], True)
        self.assertIsNone(self.publish("undetermined")["cross_detection"]["plus_pattern_detected"])

    def test_stale_result_claims_nothing(self):
        self.publish("removed")
        self.now += 5.0
        cross = self.store.snapshot()["cross_detection"]
        self.assertEqual((cross["status"], cross["reason"]), ("undetermined", "stale_result"))

    def test_disabled_is_null_and_draws_no_line(self):
        store = LatestStore(load_config(), clock=lambda: self.now)
        self.assertIsNone(store.snapshot()["cross_detection"])
        renderer = mock.Mock(label=lambda zh, en: zh)
        self.assertEqual(finding_labels(store.snapshot(), renderer), [])
        self.assertEqual(finding_labels(self.publish("removed"), renderer), ["校正十字未安裝"])

    def test_only_analysed_frames_count_and_source_loss_resets(self):
        frame = scene(plus=False)
        analyzer = mock.Mock()
        analyzer.measure.return_value = features(frame)
        analyzer.measure_source_lost.return_value = source_lost_features()
        processor = FrameProcessor(self.cfg, self.store, mock.Mock(), analyzer=analyzer)
        status = lambda: self.store.snapshot()["cross_detection"]["status"]  # noqa: E731
        with mock.patch("laser_main.draw_overlay", return_value=frame):
            seen = []
            for tick in range(6):
                processor.process(frame, self.now, tick)
                seen.append(status())
            self.assertEqual(seen, ["undetermined"] * 4 + ["removed"] * 2)
            processor.process_source_lost(frame, self.now)
            self.assertEqual(status(), "undetermined")
            processor.process(frame, self.now, 0)
            self.assertEqual(status(), "undetermined")


class TestConfig(unittest.TestCase):
    def test_partial_block_keeps_the_other_defaults(self):
        block = load_config(overrides={"cross_detection": {"confirm_frames": 5}})["cross_detection"]
        self.assertEqual(block, {**DEFAULT_CONFIG["cross_detection"], "confirm_frames": 5})

    def test_bad_values_are_refused(self):
        for bad in (None, {"typo": 1}, {"enabled": 1}, {"confirm_frames": 0}, {"lit_radius": 0},
                    {"max_stderr": float("nan")}, {"absent_max": 0.6}, {"centre_exclusion": 0.3}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                load_config(overrides={"cross_detection": bad})
        with self.assertRaises(ValueError):
            load_config(overrides={"cross_detection": {"enabled": True}})

    def test_shipped_profile_enables_it(self):
        shipped = load_config(os.path.join(ROOT, "config", "detector.json"))["cross_detection"]
        self.assertTrue(shipped["enabled"] and shipped["removable"])
        self.assertEqual(shipped["confirm_frames"], 3)


if __name__ == "__main__":
    unittest.main()
