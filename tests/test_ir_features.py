"""RED-first tests for pure pixel feature measurement.

What must be measured from frame pixels alone:
  * the bright spot centre
  * the common intersection of cross A and cross B
  * the four arm directions (nominally 0 / 45 / 90 / 135 deg)

and from those, the spot-to-intersection offset and each cross's angle error.

Ground truth here comes from `ir_synth`, which is hand-written from the screen
contract and imports nothing from `detector/`.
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
from laser_features import (  # noqa: E402
    FEATURE_REASONS, NOMINAL_ARM_ANGLES, FrameFeatures, measure_features,
)

CENTER = (320.0, 180.0)


def cfg(**overrides):
    base = {"roi": None}
    base.update(overrides)
    return load_config(overrides=base)


class TestVocabulary(unittest.TestCase):
    def test_nominal_arm_angles_are_the_deployed_contract(self):
        self.assertEqual(tuple(NOMINAL_ARM_ANGLES), (0.0, 45.0, 90.0, 135.0))

    def test_reasons_are_a_closed_set(self):
        for reason in ("no_frame", "exposure_underexposed", "exposure_overexposed",
                       "exposure_invalid", "no_spot", "spot_area_out_of_bounds",
                       "arms_incomplete", "no_intersection"):
            self.assertIn(reason, FEATURE_REASONS, reason)


class TestAlignedFrame(unittest.TestCase):
    def test_aligned_screen_measures_spot_intersection_and_four_arms(self):
        features = measure_features(ir_synth.render_screen(center=CENTER), cfg())
        self.assertIsInstance(features, FrameFeatures)
        self.assertTrue(features.measured, features.reason)
        self.assertIsNone(features.reason)

        self.assertAlmostEqual(features.spot[0], CENTER[0], delta=2.0)
        self.assertAlmostEqual(features.spot[1], CENTER[1], delta=2.0)
        self.assertAlmostEqual(features.intersection[0], CENTER[0], delta=2.5)
        self.assertAlmostEqual(features.intersection[1], CENTER[1], delta=2.5)

        self.assertEqual(sorted(features.lines), [0.0, 45.0, 90.0, 135.0])
        for nominal, fit in features.lines.items():
            self.assertAlmostEqual(fit.error_deg, 0.0, delta=1.0, msg=f"arm {nominal}")

        self.assertAlmostEqual(features.offset_px[0], 0.0, delta=2.5)
        self.assertAlmostEqual(features.offset_px[1], 0.0, delta=2.5)
        self.assertAlmostEqual(features.cross_a_error_deg, 0.0, delta=1.0)
        self.assertAlmostEqual(features.cross_b_error_deg, 0.0, delta=1.0)

    def test_intersection_is_found_away_from_the_frame_centre(self):
        off_centre = (245.0, 128.0)
        features = measure_features(ir_synth.render_screen(center=off_centre), cfg())
        self.assertTrue(features.measured, features.reason)
        self.assertAlmostEqual(features.intersection[0], off_centre[0], delta=2.5)
        self.assertAlmostEqual(features.intersection[1], off_centre[1], delta=2.5)

    def test_moderate_sensor_noise_does_not_break_the_measurement(self):
        features = measure_features(
            ir_synth.render_screen(center=CENTER, noise_sigma=6.0, seed=5), cfg())
        self.assertTrue(features.measured, features.reason)
        self.assertAlmostEqual(features.offset_px[0], 0.0, delta=3.0)
        self.assertAlmostEqual(features.offset_px[1], 0.0, delta=3.0)


class TestMirrorOffsets(unittest.TestCase):
    def test_mirror_a_moves_the_spot_horizontally_only(self):
        for dx in (+28.0, -22.0):
            features = measure_features(
                ir_synth.render_screen(center=CENTER, spot_offset=(dx, 0.0)), cfg())
            self.assertTrue(features.measured, features.reason)
            self.assertAlmostEqual(features.offset_px[0], dx, delta=3.0)
            self.assertAlmostEqual(features.offset_px[1], 0.0, delta=3.0)

    def test_mirror_b_moves_the_spot_vertically_only(self):
        for dy in (+24.0, -19.0):
            features = measure_features(
                ir_synth.render_screen(center=CENTER, spot_offset=(0.0, dy)), cfg())
            self.assertTrue(features.measured, features.reason)
            self.assertAlmostEqual(features.offset_px[0], 0.0, delta=3.0)
            self.assertAlmostEqual(features.offset_px[1], dy, delta=3.0)

    def test_both_mirrors_off_at_once(self):
        features = measure_features(
            ir_synth.render_screen(center=CENTER, spot_offset=(-30.0, 21.0)), cfg())
        self.assertTrue(features.measured, features.reason)
        self.assertAlmostEqual(features.offset_px[0], -30.0, delta=3.0)
        self.assertAlmostEqual(features.offset_px[1], 21.0, delta=3.0)


class TestCrossAngles(unittest.TestCase):
    def test_cross_a_rotation_is_measured_on_its_own_arms_only(self):
        for rot in (+7.0, -6.0):
            features = measure_features(
                ir_synth.render_screen(center=CENTER, cross_a_rot_deg=rot), cfg())
            self.assertTrue(features.measured, features.reason)
            self.assertAlmostEqual(features.cross_a_error_deg, rot, delta=1.2)
            self.assertAlmostEqual(features.cross_b_error_deg, 0.0, delta=1.2)
            self.assertAlmostEqual(features.lines[0.0].error_deg, rot, delta=1.5)
            self.assertAlmostEqual(features.lines[90.0].error_deg, rot, delta=1.5)

    def test_cross_b_rotation_is_measured_on_its_own_arms_only(self):
        for rot in (+8.0, -5.0):
            features = measure_features(
                ir_synth.render_screen(center=CENTER, cross_b_rot_deg=rot), cfg())
            self.assertTrue(features.measured, features.reason)
            self.assertAlmostEqual(features.cross_b_error_deg, rot, delta=1.2)
            self.assertAlmostEqual(features.cross_a_error_deg, 0.0, delta=1.2)
            self.assertAlmostEqual(features.lines[45.0].error_deg, rot, delta=1.5)
            self.assertAlmostEqual(features.lines[135.0].error_deg, rot, delta=1.5)

    def test_small_rotation_near_zero_keeps_its_sign_across_the_wrap(self):
        # A nominally horizontal arm at -2 deg is measured near 178 deg; the
        # reported error must be -2, not +178.
        features = measure_features(
            ir_synth.render_screen(center=CENTER, cross_a_rot_deg=-2.0), cfg())
        self.assertTrue(features.measured, features.reason)
        self.assertLess(features.cross_a_error_deg, 0.0)
        self.assertAlmostEqual(features.cross_a_error_deg, -2.0, delta=1.2)

    def test_compound_deviation_of_all_four_factors(self):
        features = measure_features(
            ir_synth.render_screen(center=CENTER, spot_offset=(26.0, -18.0),
                                   cross_a_rot_deg=5.0, cross_b_rot_deg=-7.0),
            cfg())
        self.assertTrue(features.measured, features.reason)
        self.assertAlmostEqual(features.offset_px[0], 26.0, delta=3.5)
        self.assertAlmostEqual(features.offset_px[1], -18.0, delta=3.5)
        self.assertAlmostEqual(features.cross_a_error_deg, 5.0, delta=1.5)
        self.assertAlmostEqual(features.cross_b_error_deg, -7.0, delta=1.5)


class TestRoi(unittest.TestCase):
    def test_screen_inside_a_dark_room_needs_the_roi_and_reports_frame_pixels(self):
        screen = ir_synth.render_screen(size=(360, 240), center=(180.0, 120.0),
                                        spot_offset=(20.0, 0.0))
        frame = ir_synth.embed(screen, (640, 360), (140, 60), surround=5)
        gated = measure_features(frame, cfg(roi=[140, 60, 360, 240]))
        self.assertTrue(gated.measured, gated.reason)
        # coordinates must be returned in full-frame pixels, not ROI-local ones
        self.assertAlmostEqual(gated.intersection[0], 140 + 180.0, delta=3.0)
        self.assertAlmostEqual(gated.intersection[1], 60 + 120.0, delta=3.0)
        self.assertAlmostEqual(gated.offset_px[0], 20.0, delta=3.0)


class TestInsufficientFeatures(unittest.TestCase):
    def test_no_frame_refuses_without_inventing_values(self):
        for frame in (None, np.zeros((0, 0, 3), dtype=np.uint8)):
            features = measure_features(frame, cfg())
            self.assertFalse(features.measured)
            self.assertEqual(features.reason, "no_frame")
            self.assertIsNone(features.spot)
            self.assertIsNone(features.intersection)
            self.assertIsNone(features.offset_px)
            self.assertEqual(features.lines, {})

    def test_underexposed_frame_refuses_with_the_exposure_reason(self):
        features = measure_features(ir_synth.dim_frame(scale=0.12), cfg())
        self.assertFalse(features.measured)
        self.assertEqual(features.reason, "exposure_underexposed")
        self.assertIsNone(features.offset_px)

    def test_overexposed_frame_refuses_with_the_exposure_reason(self):
        features = measure_features(ir_synth.blown_frame(gain=3.4), cfg())
        self.assertFalse(features.measured)
        self.assertEqual(features.reason, "exposure_overexposed")

    def test_featureless_frame_refuses(self):
        features = measure_features(ir_synth.flat_frame(120), cfg())
        self.assertFalse(features.measured)
        self.assertEqual(features.reason, "exposure_invalid")

    def test_pure_noise_measures_no_geometry(self):
        features = measure_features(ir_synth.noise_only(sigma=40.0), cfg())
        self.assertFalse(features.measured)
        self.assertIsNone(features.offset_px)
        self.assertIn(features.reason, FEATURE_REASONS)

    def test_spot_without_any_arms_cannot_produce_an_offset(self):
        features = measure_features(ir_synth.spot_only(center=CENTER), cfg())
        self.assertFalse(features.measured)
        self.assertIsNotNone(features.spot, "the spot itself is still measurable")
        self.assertIsNone(features.intersection)
        self.assertIsNone(features.offset_px)
        self.assertIn(features.reason, ("arms_incomplete", "no_intersection"))

    def test_crosses_without_a_spot_cannot_produce_an_offset(self):
        features = measure_features(ir_synth.cross_only(center=CENTER), cfg())
        self.assertFalse(features.measured)
        self.assertIsNone(features.spot)
        self.assertIsNone(features.offset_px)
        self.assertEqual(features.reason, "no_spot")
        # the arms it could see are still reported
        self.assertEqual(sorted(features.lines), [0.0, 45.0, 90.0, 135.0])

    def test_only_one_cross_visible_is_incomplete(self):
        features = measure_features(
            ir_synth.render_screen(center=CENTER, draw_cross_b=False), cfg())
        self.assertFalse(features.measured)
        self.assertEqual(features.reason, "arms_incomplete")
        self.assertEqual(sorted(features.lines), [0.0, 90.0])
        self.assertIsNone(features.cross_b_error_deg)
        self.assertIsNotNone(features.cross_a_error_deg)

    def test_oversized_bright_region_is_rejected_by_the_area_bound(self):
        features = measure_features(
            ir_synth.render_screen(center=CENTER, spot_radius=90), cfg(max_spot_area_px=4000))
        self.assertFalse(features.measured)
        self.assertEqual(features.reason, "spot_area_out_of_bounds")
        self.assertIsNone(features.spot)


class TestLocalArmSearch(unittest.TestCase):
    """The line search must be confined to the lit neighbourhood of the spot.

    `ir_synth.render_lit_screen` models what the camera really sees: the 米 is
    only legible inside the laser's halo, so its arms are *mid-tone* pixels,
    while the screen bezel and its reflections - far away, near the edge of the
    region - own the dark end of the histogram.

    Searching the whole region for dark lines therefore finds the bezel, not the
    screen pattern, and crosses four bezel edges at a point nowhere near the 米.
    """

    TRUE_CROSS = (320.0, 180.0)

    def test_bezel_clutter_is_not_mistaken_for_the_cross(self):
        features = measure_features(
            ir_synth.render_lit_screen(center=self.TRUE_CROSS, spot_offset=(28.0, -16.0)),
            cfg())
        self.assertIsNotNone(features.intersection, features.reason)
        # The bezel edges cross well below the screen pattern. Reporting that
        # point - as a whole-region line search does - is the failure.
        self.assertAlmostEqual(features.intersection[0], self.TRUE_CROSS[0], delta=5.0)
        self.assertAlmostEqual(features.intersection[1], self.TRUE_CROSS[1], delta=5.0)

    def test_all_four_arms_are_found_inside_the_lit_neighbourhood(self):
        features = measure_features(
            ir_synth.render_lit_screen(center=self.TRUE_CROSS), cfg())
        self.assertTrue(features.measured, features.reason)
        self.assertEqual(sorted(features.lines), [0.0, 45.0, 90.0, 135.0])
        for nominal, fit in features.lines.items():
            self.assertAlmostEqual(fit.error_deg, 0.0, delta=2.0, msg=f"arm {nominal}")

    def test_offset_is_measured_against_the_screen_pattern(self):
        for dx, dy in ((28.0, -16.0), (-24.0, 19.0), (0.0, 0.0)):
            with self.subTest(offset=(dx, dy)):
                features = measure_features(
                    ir_synth.render_lit_screen(center=self.TRUE_CROSS, spot_offset=(dx, dy)),
                    cfg())
                self.assertTrue(features.measured, features.reason)
                self.assertAlmostEqual(features.offset_px[0], dx, delta=4.0)
                self.assertAlmostEqual(features.offset_px[1], dy, delta=4.0)

    def test_the_search_region_follows_the_spot(self):
        """The region is derived per frame, so a moving spot keeps the same cross."""
        found = []
        for dx in (-26.0, 0.0, 26.0):
            features = measure_features(
                ir_synth.render_lit_screen(center=self.TRUE_CROSS, spot_offset=(dx, 0.0)),
                cfg())
            self.assertTrue(features.measured, features.reason)
            found.append(features.intersection)
        for point in found:
            self.assertAlmostEqual(point[0], self.TRUE_CROSS[0], delta=5.0)
            self.assertAlmostEqual(point[1], self.TRUE_CROSS[1], delta=5.0)

    def test_moderate_noise_does_not_pull_the_search_onto_the_bezel(self):
        features = measure_features(
            ir_synth.render_lit_screen(center=self.TRUE_CROSS, spot_offset=(18.0, 12.0),
                                       noise_sigma=4.0, seed=3),
            cfg())
        self.assertTrue(features.measured, features.reason)
        self.assertAlmostEqual(features.intersection[1], self.TRUE_CROSS[1], delta=6.0)

    def test_a_radius_cap_too_small_to_reach_the_arms_refuses(self):
        """The cap bounds the region; it must refuse, not reach out to clutter.

        `arm_ridge_width_px` is pinned to its legal minimum here only so that
        the cap, not config validation, is what rejects this frame - the point
        being tested is the measurement's behaviour, not the schema's.
        """
        features = measure_features(
            ir_synth.render_lit_screen(center=self.TRUE_CROSS),
            cfg(arm_search_radius_scale=0.1, arm_search_margin_px=1.0,
                arm_search_max_radius_px=6.0, arm_ridge_width_px=3))
        self.assertFalse(features.measured)
        self.assertEqual(features.reason, "arms_incomplete")
        self.assertIsNone(features.offset_px)

    def test_an_uncapped_region_is_what_lets_the_bezel_back_in(self):
        """Pins why the cap exists, rather than leaving it an unexplained number."""
        wide = measure_features(
            ir_synth.render_lit_screen(center=self.TRUE_CROSS),
            cfg(arm_search_margin_px=400.0, arm_search_max_radius_px=400.0))
        if wide.intersection is not None:
            self.assertGreater(abs(wide.intersection[1] - self.TRUE_CROSS[1]), 20.0,
                               "a region wide enough to contain the bezel should be "
                               "dragged off the screen pattern")

    def test_arms_are_still_reported_when_no_spot_defines_a_region(self):
        """No spot means no derived region; the flat-rendered screen still works."""
        features = measure_features(ir_synth.cross_only(center=CENTER), cfg())
        self.assertEqual(features.reason, "no_spot")
        self.assertEqual(sorted(features.lines), [0.0, 45.0, 90.0, 135.0])


class TestPurity(unittest.TestCase):
    def test_measurement_does_not_mutate_the_frame(self):
        frame = ir_synth.render_screen(center=CENTER)
        before = frame.copy()
        measure_features(frame, cfg())
        self.assertTrue(np.array_equal(frame, before))

    def test_features_are_immutable_and_json_safe(self):
        import json
        features = measure_features(ir_synth.render_screen(center=CENTER), cfg())
        json.dumps(features.as_dict())
        with self.assertRaises(Exception):
            features.measured = False  # type: ignore[misc]

    def test_measurement_is_deterministic(self):
        frame = ir_synth.render_screen(center=CENTER, spot_offset=(12.0, -9.0))
        first = measure_features(frame, cfg())
        second = measure_features(frame, cfg())
        self.assertEqual(first.as_dict(), second.as_dict())


if __name__ == "__main__":
    unittest.main(verbosity=2)
