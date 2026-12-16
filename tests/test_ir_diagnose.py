"""RED-first tests for the four-factor diagnosis.

Four independent factors, any number of which may be wrong at once:

  deflection mirror A -> horizontal spot offset   (left / right)
  deflection mirror B -> vertical spot offset     (up / down)
  calibration cross A -> rotation of the 0/90 arms   (cw / ccw)
  calibration cross B -> rotation of the 45/135 arms (cw / ccw)

Rules under test:
  * "aligned" needs every factor inside tolerance AND a stability streak.
  * insufficient features must say "undetermined" - never "aligned".
  * confidence is None when nothing was measured; it is never invented.

Direction contract: a direction names the correction to apply - which way the
spot must move, or which way the cross must be rotated.
"""
import os
import sys
import unittest
from dataclasses import replace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "detector"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ir_synth  # noqa: E402
from laser_config import load_config  # noqa: E402
from laser_diagnose import (  # noqa: E402
    DIRECTION_TEXT_ZH, PART_TEXT_ZH, STATUS_TEXT_ZH, STATUSES,
    AlignmentTracker, diagnose,
)
from laser_features import FrameFeatures, LineFit, measure_features  # noqa: E402
from laser_exposure import assess_exposure  # noqa: E402

CENTER = (320.0, 180.0)


def cfg(**overrides):
    base = {"roi": None}
    base.update(overrides)
    return load_config(overrides=base)


def features_for(frame, configuration=None):
    return measure_features(frame, configuration or cfg())


def synthetic_features(offset=(0.0, 0.0), cross_a=0.0, cross_b=0.0, measured=True,
                       reason=None, support=900):
    """Hand-built features, so tolerance boundaries can be hit exactly."""
    exposure = assess_exposure(ir_synth.render_screen(), cfg())
    lines = {}
    for nominal, error in ((0.0, cross_a), (90.0, cross_a), (45.0, cross_b), (135.0, cross_b)):
        lines[nominal] = LineFit(
            nominal_deg=nominal, angle_deg=nominal + error, error_deg=error,
            rho=0.0, theta_deg=nominal + 90.0, support_px=support,
        )
    return FrameFeatures(
        exposure=exposure,
        spot=(CENTER[0] + offset[0], CENTER[1] + offset[1]),
        spot_area_px=380.0,
        intersection=CENTER,
        lines=lines if measured else {},
        cross_a_error_deg=cross_a if measured else None,
        cross_b_error_deg=cross_b if measured else None,
        offset_px=tuple(offset) if measured else None,
        measured=measured,
        reason=reason,
    )


def parts_of(diag):
    return {finding.part: finding.direction for finding in diag.findings}


def stable(features, configuration=None):
    """Feed one measurement until the stability gate can have been satisfied."""
    configuration = configuration or cfg()
    tracker = AlignmentTracker(configuration)
    diag = None
    for _ in range(configuration["stable_frames"]):
        diag = tracker.update(features)
    return diag


class TestVocabulary(unittest.TestCase):
    def test_statuses_are_a_closed_set_with_traditional_chinese_text(self):
        self.assertEqual(sorted(STATUSES),
                         ["adjusting", "aligned", "please_adjust", "undetermined"])
        self.assertEqual(STATUS_TEXT_ZH["please_adjust"], "請調整")
        self.assertEqual(STATUS_TEXT_ZH["adjusting"], "調整中")
        self.assertEqual(STATUS_TEXT_ZH["aligned"], "已對準")
        self.assertEqual(STATUS_TEXT_ZH["undetermined"], "追蹤中")

    def test_part_and_direction_text_is_traditional_chinese(self):
        self.assertEqual(PART_TEXT_ZH["mirror_a"], "偏轉鏡 A")
        self.assertEqual(PART_TEXT_ZH["mirror_b"], "偏轉鏡 B")
        self.assertEqual(PART_TEXT_ZH["cross_a"], "校正十字 A")
        self.assertEqual(PART_TEXT_ZH["cross_b"], "校正十字 B")
        self.assertEqual(DIRECTION_TEXT_ZH["left"], "向左")
        self.assertEqual(DIRECTION_TEXT_ZH["right"], "向右")
        self.assertEqual(DIRECTION_TEXT_ZH["up"], "向上")
        self.assertEqual(DIRECTION_TEXT_ZH["down"], "向下")
        self.assertEqual(DIRECTION_TEXT_ZH["cw"], "順時針")
        self.assertEqual(DIRECTION_TEXT_ZH["ccw"], "逆時針")


class TestAligned(unittest.TestCase):
    def test_aligned_screen_reports_aligned_once_stable(self):
        diag = stable(features_for(ir_synth.render_screen(center=CENTER)))
        self.assertEqual(diag.status, "aligned")
        self.assertEqual(diag.status_text, "已對準")
        self.assertEqual(diag.findings, ())
        self.assertIsNotNone(diag.confidence)
        self.assertLessEqual(diag.confidence, 1.0)

    def test_in_tolerance_but_not_yet_stable_is_adjusting_not_aligned(self):
        configuration = cfg(stable_frames=3)
        tracker = AlignmentTracker(configuration)
        good = features_for(ir_synth.render_screen(center=CENTER), configuration)
        first = tracker.update(good)
        second = tracker.update(good)
        third = tracker.update(good)
        self.assertEqual(first.status, "adjusting")
        self.assertEqual(second.status, "adjusting")
        self.assertEqual(third.status, "aligned")
        self.assertEqual(third.stable_streak, 3)

    def test_a_single_bad_frame_breaks_the_streak(self):
        configuration = cfg(stable_frames=3)
        tracker = AlignmentTracker(configuration)
        good = features_for(ir_synth.render_screen(center=CENTER), configuration)
        bad = features_for(ir_synth.render_screen(center=CENTER, spot_offset=(30.0, 0.0)),
                           configuration)
        for _ in range(3):
            tracker.update(good)
        self.assertEqual(tracker.update(bad).status, "please_adjust")
        self.assertEqual(tracker.update(good).status, "adjusting", "streak must restart")


class TestMirrorFindings(unittest.TestCase):
    def test_spot_right_of_the_intersection_asks_for_mirror_a_left(self):
        diag = diagnose(features_for(
            ir_synth.render_screen(center=CENTER, spot_offset=(30.0, 0.0))), cfg())
        self.assertEqual(diag.status, "please_adjust")
        self.assertEqual(parts_of(diag), {"mirror_a": "left"})
        finding = diag.findings[0]
        self.assertIn("偏轉鏡 A", finding.text)
        self.assertIn("向左", finding.text)
        self.assertEqual(finding.unit, "px")
        self.assertAlmostEqual(finding.magnitude, 30.0, delta=3.0)

    def test_spot_left_of_the_intersection_asks_for_mirror_a_right(self):
        diag = diagnose(features_for(
            ir_synth.render_screen(center=CENTER, spot_offset=(-26.0, 0.0))), cfg())
        self.assertEqual(parts_of(diag), {"mirror_a": "right"})
        self.assertIn("向右", diag.findings[0].text)

    def test_spot_below_the_intersection_asks_for_mirror_b_up(self):
        diag = diagnose(features_for(
            ir_synth.render_screen(center=CENTER, spot_offset=(0.0, 24.0))), cfg())
        self.assertEqual(parts_of(diag), {"mirror_b": "up"})
        self.assertIn("偏轉鏡 B", diag.findings[0].text)
        self.assertIn("向上", diag.findings[0].text)

    def test_spot_above_the_intersection_asks_for_mirror_b_down(self):
        diag = diagnose(features_for(
            ir_synth.render_screen(center=CENTER, spot_offset=(0.0, -21.0))), cfg())
        self.assertEqual(parts_of(diag), {"mirror_b": "down"})
        self.assertIn("向下", diag.findings[0].text)

    def test_offset_inside_tolerance_raises_no_mirror_finding(self):
        diag = diagnose(synthetic_features(offset=(5.0, -5.0)), cfg(offset_tolerance_px=6.0))
        self.assertEqual(diag.findings, ())

    def test_tolerance_boundary_is_inclusive_and_just_beyond_it_is_not(self):
        inside = diagnose(synthetic_features(offset=(6.0, 0.0)), cfg(offset_tolerance_px=6.0))
        outside = diagnose(synthetic_features(offset=(6.4, 0.0)), cfg(offset_tolerance_px=6.0))
        self.assertEqual(inside.findings, ())
        self.assertEqual(parts_of(outside), {"mirror_a": "left"})


class TestCrossFindings(unittest.TestCase):
    def test_cross_a_rotated_clockwise_asks_for_counter_clockwise(self):
        diag = diagnose(features_for(
            ir_synth.render_screen(center=CENTER, cross_a_rot_deg=8.0)), cfg())
        self.assertEqual(parts_of(diag), {"cross_a": "ccw"})
        finding = diag.findings[0]
        self.assertIn("校正十字 A", finding.text)
        self.assertIn("逆時針", finding.text)
        self.assertEqual(finding.unit, "deg")
        self.assertAlmostEqual(finding.magnitude, 8.0, delta=1.5)

    def test_cross_a_rotated_counter_clockwise_asks_for_clockwise(self):
        diag = diagnose(features_for(
            ir_synth.render_screen(center=CENTER, cross_a_rot_deg=-7.0)), cfg())
        self.assertEqual(parts_of(diag), {"cross_a": "cw"})
        self.assertIn("順時針", diag.findings[0].text)

    def test_cross_b_rotation_is_reported_against_cross_b_only(self):
        diag = diagnose(features_for(
            ir_synth.render_screen(center=CENTER, cross_b_rot_deg=9.0)), cfg())
        self.assertEqual(parts_of(diag), {"cross_b": "ccw"})
        self.assertIn("校正十字 B", diag.findings[0].text)

    def test_cross_b_counter_clockwise(self):
        diag = diagnose(features_for(
            ir_synth.render_screen(center=CENTER, cross_b_rot_deg=-6.0)), cfg())
        self.assertEqual(parts_of(diag), {"cross_b": "cw"})

    def test_angle_inside_tolerance_raises_no_cross_finding(self):
        diag = diagnose(synthetic_features(cross_a=2.0, cross_b=-2.0), cfg(angle_tolerance_deg=2.5))
        self.assertEqual(diag.findings, ())


class TestFixedMiPatternProfile(unittest.TestCase):
    def test_fixed_pattern_uses_crosses_for_measurement_but_never_requests_rotation(self):
        features = synthetic_features(offset=(24.0, -18.0), cross_a=8.0, cross_b=-9.0)
        diag = diagnose(features, cfg(adjustable_crosses=False))
        self.assertEqual(diag.status, "please_adjust")
        self.assertEqual(parts_of(diag), {"mirror_a": "left", "mirror_b": "down"})
        self.assertIsNotNone(diag.cross_a_angle_error_deg)
        self.assertIsNotNone(diag.cross_b_angle_error_deg)

    def test_fixed_intersection_confidence_does_not_require_runtime_arms(self):
        features = replace(
            synthetic_features(offset=(-3.6, -2.64)),
            lines={}, cross_a_error_deg=None, cross_b_error_deg=None,
        )
        profile = cfg(
            adjustable_crosses=False,
            fixed_intersection_px=[309.5, 268.5],
            offset_reference_px=[-3.599, -2.640],
            min_alignment_confidence=0.20,
        )

        diag = diagnose(features, profile, stable_streak=profile["stable_frames"])

        self.assertEqual(diag.status, "aligned")
        self.assertGreaterEqual(diag.confidence, profile["min_alignment_confidence"])


class TestCompound(unittest.TestCase):
    def test_all_four_factors_can_be_reported_at_once(self):
        diag = diagnose(synthetic_features(offset=(24.0, -18.0), cross_a=6.0, cross_b=-7.0), cfg())
        self.assertEqual(diag.status, "please_adjust")
        self.assertEqual(
            parts_of(diag),
            {"mirror_a": "left", "mirror_b": "down", "cross_a": "ccw", "cross_b": "cw"},
        )
        self.assertEqual(len(diag.findings), 4)

    def test_compound_deviation_measured_from_pixels(self):
        diag = diagnose(features_for(ir_synth.render_screen(
            center=CENTER, spot_offset=(26.0, -18.0),
            cross_a_rot_deg=5.0, cross_b_rot_deg=-7.0)), cfg())
        self.assertEqual(
            parts_of(diag),
            {"mirror_a": "left", "mirror_b": "down", "cross_a": "ccw", "cross_b": "cw"},
        )

    def test_findings_are_ordered_worst_first_within_each_unit(self):
        diag = diagnose(synthetic_features(offset=(10.0, 40.0)), cfg())
        self.assertEqual([f.part for f in diag.findings], ["mirror_b", "mirror_a"])


class TestUndetermined(unittest.TestCase):
    def test_unmeasured_features_never_report_aligned(self):
        for frame in (ir_synth.flat_frame(120), ir_synth.dim_frame(scale=0.12),
                      ir_synth.blown_frame(gain=3.4), ir_synth.noise_only(sigma=40.0),
                      ir_synth.spot_only(center=CENTER), ir_synth.cross_only(center=CENTER),
                      None):
            diag = stable(features_for(frame))
            self.assertEqual(diag.status, "undetermined", f"{frame is None} {diag.reason}")
            self.assertEqual(diag.status_text, "追蹤中")
            self.assertEqual(diag.findings, ())
            self.assertIsNone(diag.confidence, "confidence must not be invented")
            self.assertIsNotNone(diag.reason)

    def test_undetermined_resets_the_stability_streak(self):
        configuration = cfg(stable_frames=2)
        tracker = AlignmentTracker(configuration)
        good = features_for(ir_synth.render_screen(center=CENTER), configuration)
        tracker.update(good)
        tracker.update(good)
        self.assertEqual(tracker.update(features_for(ir_synth.flat_frame(120))).status,
                         "undetermined")
        self.assertEqual(tracker.update(good).status, "adjusting")
        self.assertEqual(tracker.update(good).status, "aligned")

    def test_partial_features_are_undetermined_even_when_offset_looks_fine(self):
        diag = diagnose(synthetic_features(measured=False, reason="arms_incomplete"), cfg())
        self.assertEqual(diag.status, "undetermined")
        self.assertEqual(diag.reason, "arms_incomplete")


class TestPurityAndContract(unittest.TestCase):
    def test_diagnosis_is_immutable_and_json_safe(self):
        import json
        diag = diagnose(synthetic_features(offset=(20.0, 0.0)), cfg())
        payload = diag.as_dict()
        json.dumps(payload, ensure_ascii=False)
        self.assertEqual(payload["status"], "please_adjust")
        self.assertEqual(payload["status_text"], "請調整")
        self.assertEqual(payload["findings"][0]["part"], "mirror_a")
        self.assertEqual(payload["findings"][0]["part_text"], "偏轉鏡 A")
        self.assertEqual(payload["findings"][0]["direction_text"], "向左")
        with self.assertRaises(Exception):
            diag.status = "aligned"  # type: ignore[misc]

    def test_diagnose_is_pure_and_takes_the_streak_as_an_argument(self):
        features = synthetic_features()
        a = diagnose(features, cfg(stable_frames=3), stable_streak=0)
        b = diagnose(features, cfg(stable_frames=3), stable_streak=2)
        self.assertEqual(a.status, "adjusting")
        self.assertEqual(b.status, "aligned")
        # calling it again must not have changed anything
        self.assertEqual(diagnose(features, cfg(stable_frames=3), stable_streak=0).status,
                         "adjusting")

    def test_tracker_exposes_its_streak_and_is_bounded(self):
        configuration = cfg(stable_frames=2)
        tracker = AlignmentTracker(configuration)
        good = features_for(ir_synth.render_screen(center=CENTER), configuration)
        for _ in range(500):
            tracker.update(good)
        self.assertEqual(tracker.update(good).status, "aligned")
        self.assertLessEqual(tracker.stable_streak, 1000, "streak must not grow unbounded")


if __name__ == "__main__":
    unittest.main(verbosity=2)
