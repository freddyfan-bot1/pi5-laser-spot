"""RED-first tests for relative brightness / exposure assessment.

The rule under test: the verdict comes from the *relationship* between the
measured background and the measured extremes of the frame, never from one
fixed absolute level. The same screen content at very different camera gains
must still be measurable, and a frame with nothing in it must say so.
"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "detector"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ir_synth  # noqa: E402
from laser_config import load_config  # noqa: E402
from laser_exposure import (  # noqa: E402
    EXPOSURE_VERDICTS, ExposureReport, assess_exposure, to_gray,
)


class TestVerdictVocabulary(unittest.TestCase):
    def test_verdicts_are_a_closed_set(self):
        self.assertEqual(
            sorted(EXPOSURE_VERDICTS),
            ["invalid", "normal", "overexposed", "underexposed"],
        )


class TestNormalExposure(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(overrides={"roi": None})

    def test_well_exposed_screen_is_normal_and_reports_levels(self):
        report = assess_exposure(ir_synth.render_screen(), self.cfg)
        self.assertIsInstance(report, ExposureReport)
        self.assertEqual(report.verdict, "normal")
        self.assertTrue(report.usable)
        # background is the mid-tone screen, not the arms and not the spot
        self.assertGreater(report.background, 80)
        self.assertLess(report.background, 150)
        self.assertGreater(report.bright, report.background)
        self.assertLess(report.dark, report.background)
        self.assertGreater(report.dynamic_range, self.cfg["min_dynamic_range"])

    def test_thresholds_are_relative_to_the_measured_background(self):
        report = assess_exposure(ir_synth.render_screen(), self.cfg)
        self.assertGreater(report.spot_threshold, report.background)
        self.assertLess(report.spot_threshold, report.bright)
        self.assertLess(report.dark_threshold, report.background)
        self.assertGreater(report.dark_threshold, report.dark)

    def test_the_same_scene_at_half_gain_is_still_normal_with_scaled_thresholds(self):
        bright_scene = ir_synth.render_screen(background=150, spot_level=250, line_level=40)
        dim_scene = ir_synth.render_screen(background=75, spot_level=125, line_level=20)
        a = assess_exposure(bright_scene, self.cfg)
        b = assess_exposure(dim_scene, self.cfg)
        self.assertEqual(a.verdict, "normal")
        self.assertEqual(b.verdict, "normal", "a single absolute threshold would reject this")
        # the spot cut must follow the scene, roughly halving with it
        self.assertLess(b.spot_threshold, a.spot_threshold * 0.75)


class TestUnderexposed(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(overrides={"roi": None})

    def test_dim_frame_is_underexposed_and_not_usable(self):
        report = assess_exposure(ir_synth.dim_frame(scale=0.12), self.cfg)
        self.assertEqual(report.verdict, "underexposed")
        self.assertFalse(report.usable)
        self.assertLessEqual(report.bright, self.cfg["underexposed_bright_max"])


class TestOverexposed(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(overrides={"roi": None})

    def test_blown_frame_is_overexposed_and_not_usable(self):
        report = assess_exposure(ir_synth.blown_frame(gain=3.4), self.cfg)
        self.assertEqual(report.verdict, "overexposed")
        self.assertFalse(report.usable)

    def test_mostly_saturated_frame_is_overexposed(self):
        frame = ir_synth.render_screen(background=252, line_level=250, spot_level=255)
        self.assertEqual(assess_exposure(frame, self.cfg).verdict, "overexposed")


class TestInvalid(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(overrides={"roi": None})

    def test_flat_frame_has_no_dynamic_range_and_is_invalid(self):
        report = assess_exposure(ir_synth.flat_frame(120), self.cfg)
        self.assertEqual(report.verdict, "invalid")
        self.assertFalse(report.usable)
        self.assertLess(report.dynamic_range, self.cfg["min_dynamic_range"])

    def test_missing_frame_is_invalid_and_invents_no_levels(self):
        for frame in (None, np.zeros((0, 0, 3), dtype=np.uint8)):
            report = assess_exposure(frame, self.cfg)
            self.assertEqual(report.verdict, "invalid")
            self.assertIsNone(report.background)
            self.assertIsNone(report.spot_threshold)

    def test_report_is_json_safe_and_immutable(self):
        import json
        report = assess_exposure(ir_synth.render_screen(), self.cfg)
        payload = report.as_dict()
        json.dumps(payload)
        self.assertEqual(payload["verdict"], "normal")
        with self.assertRaises(Exception):
            report.verdict = "invalid"  # type: ignore[misc]


class TestRoiAndCost(unittest.TestCase):
    def test_exposure_is_measured_inside_the_roi_only(self):
        screen = ir_synth.render_screen(size=(320, 200), center=(160.0, 100.0))
        frame = ir_synth.embed(screen, (640, 360), (100, 80), surround=4)
        whole = load_config(overrides={"roi": None})
        gated = load_config(overrides={"roi": [100, 80, 320, 200]})
        # The dark room around the screen dominates the whole-frame background.
        self.assertLess(assess_exposure(frame, whole).background,
                        assess_exposure(frame, gated).background - 40)
        self.assertEqual(assess_exposure(frame, gated).verdict, "normal")

    def test_to_gray_accepts_bgr_and_already_gray_input(self):
        bgr = ir_synth.render_screen()
        self.assertEqual(to_gray(bgr).shape, bgr.shape[:2])
        self.assertEqual(to_gray(to_gray(bgr)).shape, bgr.shape[:2])

    def test_assessment_does_not_mutate_the_frame(self):
        frame = ir_synth.render_screen()
        before = frame.copy()
        assess_exposure(frame, load_config(overrides={"roi": None}))
        self.assertTrue(np.array_equal(frame, before))


if __name__ == "__main__":
    unittest.main(verbosity=2)
