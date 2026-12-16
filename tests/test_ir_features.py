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
    FEATURE_REASONS, NOMINAL_ARM_ANGLES, FeatureAnalyzer, FrameFeatures, measure_features,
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


class TestColourAwareSpot(unittest.TestCase):
    def test_green_excess_ignores_a_larger_gray_receiver(self):
        frame = np.full((360, 640, 3), 15, dtype=np.uint8)
        yy, xx = np.ogrid[:360, :640]
        receiver = (xx - CENTER[0]) ** 2 + (yy - CENTER[1]) ** 2 <= 110 ** 2
        frame[receiver] = (110, 110, 110)
        expected = (CENTER[0] + 24.0, CENTER[1] - 12.0)
        green = (xx - expected[0]) ** 2 + (yy - expected[1]) ** 2 <= 25 ** 2
        frame[green] = (25, 245, 80)

        features = measure_features(
            frame,
            cfg(spot_color_mode="green_excess", spot_green_excess_min=40.0),
        )

        self.assertIsNotNone(features.spot)
        self.assertAlmostEqual(features.spot[0], expected[0], delta=1.0)
        self.assertAlmostEqual(features.spot[1], expected[1], delta=1.0)
        self.assertLess(features.spot_area_px, 3000.0)

    def test_green_excess_spot_is_the_union_of_petals_split_by_the_fixed_separators(self):
        """The fixed 米 separators cut one glow into eight petals.

        Evidence: the 2026-12-16 current-view /cam recording splits the green
        return into up to 8 components (largest 186-1160 px of a ~1465 px
        union); the largest-component rule hopped between petals by ~30 px
        inside a single aligned dwell. The spot is the whole green return.
        """
        yy, xx = np.ogrid[:360, :640]
        for offset in ((0.0, 0.0), (14.0, -9.0), (-11.0, 6.0)):
            with self.subTest(offset=offset):
                frame = np.full((360, 640, 3), 15, dtype=np.uint8)
                receiver = (xx - CENTER[0]) ** 2 + (yy - CENTER[1]) ** 2 <= 110 ** 2
                frame[receiver] = (165, 168, 164)
                disc_c = (CENTER[0] + offset[0], CENTER[1] + offset[1])
                disc = (xx - disc_c[0]) ** 2 + (yy - disc_c[1]) ** 2 <= 24 ** 2
                frame[disc] = (25, 245, 80)
                for angle, width in ((0.0, 6.0), (90.0, 6.0), (45.0, 3.0), (135.0, 3.0)):
                    th = np.radians(angle)
                    band = np.abs(-(xx - CENTER[0]) * np.sin(th)
                                  + (yy - CENTER[1]) * np.cos(th)) <= width / 2.0
                    frame[disc & band] = (165, 168, 164)
                green = (frame[:, :, 1].astype(int)
                         - np.maximum(frame[:, :, 0], frame[:, :, 2]).astype(int)) >= 40
                gys, gxs = np.nonzero(green)
                expected = (float(gxs.mean()), float(gys.mean()))

                features = measure_features(
                    frame, cfg(spot_color_mode="green_excess", spot_green_excess_min=40.0,
                               fixed_intersection_px=list(CENTER)))

                self.assertIsNotNone(features.spot, features.reason)
                self.assertAlmostEqual(features.spot[0], expected[0], delta=0.5)
                self.assertAlmostEqual(features.spot[1], expected[1], delta=0.5)
                self.assertGreater(features.spot_area_px, 0.9 * len(gxs))

    @staticmethod
    def _petal_target_with_distant_green(spot_offset, distant_centre):
        """Eight-petal green return near CENTER plus one unrelated green blob.

        Returns the frame and the petals-only green pixels, which are what the
        spot must be measured from.
        """
        yy, xx = np.ogrid[:360, :640]
        frame = np.full((360, 640, 3), 15, dtype=np.uint8)
        receiver = (xx - CENTER[0]) ** 2 + (yy - CENTER[1]) ** 2 <= 110 ** 2
        frame[receiver] = (165, 168, 164)
        disc_c = (CENTER[0] + spot_offset[0], CENTER[1] + spot_offset[1])
        disc = (xx - disc_c[0]) ** 2 + (yy - disc_c[1]) ** 2 <= 24 ** 2
        frame[disc] = (25, 245, 80)
        for angle, width in ((0.0, 6.0), (90.0, 6.0), (45.0, 3.0), (135.0, 3.0)):
            th = np.radians(angle)
            band = np.abs(-(xx - CENTER[0]) * np.sin(th)
                          + (yy - CENTER[1]) * np.cos(th)) <= width / 2.0
            frame[disc & band] = (165, 168, 164)
        petals = (frame[:, :, 1].astype(int)
                  - np.maximum(frame[:, :, 0], frame[:, :, 2]).astype(int)) >= 40
        distant = ((xx - distant_centre[0]) ** 2 + (yy - distant_centre[1]) ** 2
                   <= 16 ** 2)
        frame[distant] = (25, 245, 80)
        return frame, petals

    def test_fixed_intersection_green_spot_ignores_a_distant_unrelated_green_component(self):
        """Only green reaching the calibrated 米 neighbourhood is the laser return.

        The union-of-petals rule must not union a green object elsewhere in the
        ROI: it would drag the centroid toward it and inflate the area. The
        fixed centre is in full processing-frame pixels while the spot is
        measured in ROI-local pixels, so a non-zero ROI origin is exercised too.
        """
        distant_centre = (CENTER[0] + 170.0, CENTER[1] - 110.0)
        for roi in (None, [100, 40, 460, 300]):
            for spot_offset in ((0.0, 0.0), (14.0, -9.0), (-11.0, 6.0)):
                with self.subTest(roi=roi, spot_offset=spot_offset):
                    frame, petals = self._petal_target_with_distant_green(
                        spot_offset, distant_centre)
                    gys, gxs = np.nonzero(petals)
                    expected = (float(gxs.mean()), float(gys.mean()))

                    features = measure_features(
                        frame, cfg(roi=roi, spot_color_mode="green_excess",
                                   spot_green_excess_min=40.0,
                                   fixed_intersection_px=list(CENTER)))

                    self.assertTrue(features.measured, features.reason)
                    self.assertAlmostEqual(features.spot[0], expected[0], delta=0.5)
                    self.assertAlmostEqual(features.spot[1], expected[1], delta=0.5)
                    # No inflation by the distant blob, no petal lost either.
                    self.assertLessEqual(features.spot_area_px, 1.02 * len(gxs))
                    self.assertGreater(features.spot_area_px, 0.9 * len(gxs))

    def test_temporal_analyzer_applies_the_same_fixed_neighbourhood(self):
        frame, petals = self._petal_target_with_distant_green(
            (14.0, -9.0), (CENTER[0] + 170.0, CENTER[1] - 110.0))
        gys, gxs = np.nonzero(petals)
        analyzer = FeatureAnalyzer(cfg(roi=[100, 40, 460, 300],
                                       spot_color_mode="green_excess",
                                       spot_green_excess_min=40.0,
                                       fixed_intersection_px=list(CENTER)))
        features = analyzer.measure(frame)
        self.assertTrue(features.measured, features.reason)
        self.assertAlmostEqual(features.spot[0], float(gxs.mean()), delta=0.5)
        self.assertAlmostEqual(features.spot[1], float(gys.mean()), delta=0.5)
        self.assertLessEqual(features.spot_area_px, 1.02 * len(gxs))

    def test_green_spot_entirely_outside_the_fixed_neighbourhood_is_not_a_spot(self):
        """Fail closed: distant green alone is never reported as the laser."""
        yy, xx = np.ogrid[:360, :640]
        frame = np.full((360, 640, 3), 15, dtype=np.uint8)
        far = (xx - (CENTER[0] + 170.0)) ** 2 + (yy - (CENTER[1] - 110.0)) ** 2 <= 16 ** 2
        frame[far] = (25, 245, 80)
        features = measure_features(
            frame, cfg(spot_color_mode="green_excess", spot_green_excess_min=40.0,
                       fixed_intersection_px=list(CENTER)))
        self.assertFalse(features.measured)
        self.assertIsNone(features.spot)
        self.assertEqual(features.reason, "no_spot")

    def test_luminance_mode_is_not_restricted_by_the_fixed_neighbourhood(self):
        """Generic luminance behaviour is unchanged: largest bright component."""
        yy, xx = np.ogrid[:360, :640]
        frame = np.full((360, 640, 3), 15, dtype=np.uint8)
        near = (xx - CENTER[0]) ** 2 + (yy - CENTER[1]) ** 2 <= 8 ** 2
        far_c = (CENTER[0] + 170.0, CENTER[1] - 110.0)
        far = (xx - far_c[0]) ** 2 + (yy - far_c[1]) ** 2 <= 20 ** 2
        frame[near] = (230, 230, 230)
        frame[far] = (230, 230, 230)
        features = measure_features(frame, cfg(fixed_intersection_px=list(CENTER)))
        self.assertIsNotNone(features.spot, features.reason)
        self.assertAlmostEqual(features.spot[0], far_c[0], delta=1.0)
        self.assertAlmostEqual(features.spot[1], far_c[1], delta=1.0)

    def test_fixed_intersection_measures_offset_without_requiring_runtime_arms(self):
        frame = np.full((360, 640, 3), 15, dtype=np.uint8)
        yy, xx = np.ogrid[:360, :640]
        receiver = (xx - CENTER[0]) ** 2 + (yy - CENTER[1]) ** 2 <= 110 ** 2
        frame[receiver] = (110, 110, 110)
        expected = (CENTER[0] + 24.0, CENTER[1] - 12.0)
        green = (xx - expected[0]) ** 2 + (yy - expected[1]) ** 2 <= 25 ** 2
        frame[green] = (25, 245, 80)

        features = measure_features(
            frame,
            cfg(
                spot_color_mode="green_excess",
                spot_green_excess_min=40.0,
                fixed_intersection_px=list(CENTER),
            ),
        )

        self.assertTrue(features.measured)
        self.assertIsNone(features.reason)
        self.assertEqual(features.lines, {})
        self.assertAlmostEqual(features.intersection[0], CENTER[0], delta=0.01)
        self.assertAlmostEqual(features.intersection[1], CENTER[1], delta=0.01)
        self.assertAlmostEqual(features.offset_px[0], 24.0, delta=1.0)
        self.assertAlmostEqual(features.offset_px[1], -12.0, delta=1.0)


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

    def test_small_lit_target_keeps_arms_inside_the_spot_available(self):
        """A small catcher cannot discard its whole bright disc as a washed-out core."""
        features = measure_features(
            ir_synth.render_lit_screen(
                center=self.TRUE_CROSS,
                halo_radius=18,
                spot_radius=5,
                arm_reach=24,
                line_width=2,
            ),
            cfg(arm_rel_threshold=0.25, arm_min_votes_frac=0.25),
        )
        self.assertTrue(features.measured, features.reason)
        self.assertEqual(sorted(features.lines), [0.0, 45.0, 90.0, 135.0])
        self.assertAlmostEqual(features.intersection[0], self.TRUE_CROSS[0], delta=2.0)
        self.assertAlmostEqual(features.intersection[1], self.TRUE_CROSS[1], delta=2.0)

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
