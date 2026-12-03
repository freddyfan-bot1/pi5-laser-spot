"""Bounded temporal arm evidence: the production, stateful analysis entry point.

Why this exists, measured on the recorded clip
(`evidence/optical-alignment-screen-20261201/two-cycles-cam.mp4`, 107 samples at
5 fps):

    a spot was measured in           107/107 samples
    four arms were fitted in          41/107
    arm   0 was missing in            65/107
    arm  45 missing 16, arm 135 missing 5, arm 90 missing 1
    spot displacement between samples  median 0.5 px, p90 20 px, max 38 px
    measured angle of a shared arm between samples  p50 0.43 deg, p95 7.0 deg

So the cross is not what is missing - the *light on it* is. A single frame can
only fit the arms the laser happens to be lighting, which is why 66 of 107
samples refuse with `arms_incomplete` despite every one of them containing a
perfectly good spot and a cross that has not moved.

What is tested here is a bounded merge of recent frames' arm evidence, at the
mask level rather than the fit level: a stretch of arm too short for one frame
to fit can still combine with the next frame's stretch into a line. Three
properties keep that from becoming a way of reporting what the camera is not
currently showing:

* the window is **bounded** - `arm_history_frames` masks, never a growing list;
* the **current frame alone** supplies the spot, the exposure and the offset;
  history only ever adds arm evidence;
* it **clears rather than blends** on anything that says the scene changed, and
  the merged arms must still agree with whatever arms the current frame can see
  for itself.

Nothing here consults a clock, a seed, a slider or a simulator's ground truth
beyond the intersection the fixture was asked to draw.
"""
import importlib.util
import math
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "detector"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import ir_synth  # noqa: E402
from laser_config import load_config  # noqa: E402
from laser_features import (  # noqa: E402
    ArmEvidenceWindow, FeatureAnalyzer, measure_features,
)

CROSS = (320.0, 180.0)


def cfg(**overrides):
    base = {"roi": None}
    base.update(overrides)
    return load_config(overrides=base)


def sequence(**kwargs):
    return ir_synth.render_lit_sequence(center=CROSS, **kwargs)


class TestTheSequenceFixtureIsWhatItClaims(unittest.TestCase):
    """The fixture has to pose the problem before anything can be said to solve it."""

    def test_no_single_frame_of_the_sequence_can_be_measured(self):
        for index, frame in enumerate(sequence()):
            with self.subTest(frame=index):
                features = measure_features(frame, cfg())
                self.assertFalse(features.measured)
                self.assertEqual(features.reason, "arms_incomplete")
                self.assertIsNone(features.offset_px)
                self.assertLess(len(features.lines), 4)

    def test_every_frame_still_shows_its_own_spot(self):
        """The arms are what is missing, not the spot - as on the recorded clip."""
        for index, frame in enumerate(sequence()):
            with self.subTest(frame=index):
                self.assertIsNotNone(measure_features(frame, cfg()).spot)

    def test_the_spot_moves_while_the_cross_does_not(self):
        spots = [measure_features(f, cfg()).spot for f in sequence()]
        self.assertGreater(max(math.dist(a, b) for a in spots for b in spots), 20.0)

    def test_the_frames_between_them_light_all_four_arms(self):
        seen = set()
        for frame in sequence():
            seen |= set(measure_features(frame, cfg()).lines)
        self.assertEqual(sorted(seen), [0.0, 45.0, 90.0, 135.0])

    def test_the_fixture_refuses_to_describe_a_frame_only_half_way(self):
        with self.assertRaises(ValueError):
            ir_synth.render_lit_sequence(spot_steps=((0.0, 0.0),), lit_arms=())


class TestArmEvidenceWindowIsBounded(unittest.TestCase):
    def test_the_window_holds_at_most_arm_history_frames_masks(self):
        window = ArmEvidenceWindow(cfg(arm_history_frames=3))
        self.assertEqual(window.span, 3)
        for _ in range(50):
            window.observe(np.zeros((8, 8), dtype=np.uint8), (1.0, 1.0), {})
            self.assertLessEqual(len(window), 3)
        self.assertEqual(len(window), 3)

    def test_the_window_retains_no_colour_frame(self):
        """Only processing-size binary masks and small metadata may be kept."""
        window = ArmEvidenceWindow(cfg())
        frame = sequence()[0]
        self.assertEqual(frame.ndim, 3)
        for _ in range(6):
            window.observe(np.zeros((360, 640), dtype=np.uint8), (1.0, 1.0), {})
        for mask in window.masks():
            self.assertEqual(mask.ndim, 2, "a retained array must be a single-channel mask")
            self.assertEqual(mask.dtype, np.uint8)

    def test_the_window_bounds_its_own_memory(self):
        window = ArmEvidenceWindow(cfg(arm_history_frames=4))
        for _ in range(40):
            window.observe(np.zeros((360, 640), dtype=np.uint8), (1.0, 1.0), {})
        held = sum(mask.nbytes for mask in window.masks())
        self.assertLessEqual(held, 4 * 360 * 640)

    def test_clearing_empties_the_window(self):
        window = ArmEvidenceWindow(cfg())
        window.observe(np.zeros((8, 8), dtype=np.uint8), (1.0, 1.0), {})
        window.clear()
        self.assertEqual(len(window), 0)
        self.assertIsNone(window.union())

    def test_an_empty_window_unions_to_nothing(self):
        self.assertIsNone(ArmEvidenceWindow(cfg()).union())

    def test_the_union_is_the_pixelwise_maximum_of_what_was_observed(self):
        window = ArmEvidenceWindow(cfg(arm_history_frames=2))
        first = np.zeros((4, 4), dtype=np.uint8)
        first[0, 0] = 255
        second = np.zeros((4, 4), dtype=np.uint8)
        second[3, 3] = 255
        window.observe(first, (1.0, 1.0), {})
        window.observe(second, (1.0, 1.0), {})
        union = window.union()
        self.assertEqual(union[0, 0], 255)
        self.assertEqual(union[3, 3], 255)
        self.assertEqual(int(union.sum()), 2 * 255)

    def test_observing_does_not_retain_the_caller_s_array(self):
        window = ArmEvidenceWindow(cfg())
        mask = np.zeros((4, 4), dtype=np.uint8)
        mask[1, 1] = 255
        window.observe(mask, (1.0, 1.0), {})
        mask[:] = 0
        self.assertEqual(int(window.union().sum()), 255)


class TestTheAnalyzerRecoversArmsAcrossFrames(unittest.TestCase):
    def test_the_first_frame_cannot_borrow_from_frames_it_has_not_seen(self):
        analyzer = FeatureAnalyzer(cfg())
        first = analyzer.measure(sequence()[0])
        self.assertFalse(first.measured)
        self.assertEqual(first.reason, "arms_incomplete")
        self.assertIsNone(first.offset_px)

    def test_the_analyzer_matches_the_stateless_measurement_on_the_first_frame(self):
        frame = sequence()[0]
        stateless = measure_features(frame, cfg())
        stateful = FeatureAnalyzer(cfg()).measure(frame)
        self.assertEqual(stateful.as_dict(), stateless.as_dict())

    def test_four_arms_are_recovered_once_enough_frames_have_been_seen(self):
        analyzer = FeatureAnalyzer(cfg())
        results = [analyzer.measure(frame) for frame in sequence()]
        final = results[-1]
        self.assertTrue(final.measured, f"refused with reason={final.reason}")
        self.assertIsNone(final.reason)
        self.assertEqual(sorted(final.lines), [0.0, 45.0, 90.0, 135.0])

    def test_the_recovered_intersection_is_where_the_cross_was_drawn(self):
        analyzer = FeatureAnalyzer(cfg())
        for frame in sequence():
            features = analyzer.measure(frame)
        self.assertIsNotNone(features.intersection)
        self.assertAlmostEqual(features.intersection[0], CROSS[0], delta=4.0)
        self.assertAlmostEqual(features.intersection[1], CROSS[1], delta=4.0)

    def test_the_offset_is_measured_from_the_current_frame_s_spot(self):
        """History supplies arms. Where the laser is now comes from now."""
        steps = ir_synth.SEQUENCE_SPOT_STEPS
        analyzer = FeatureAnalyzer(cfg())
        for frame in sequence():
            features = analyzer.measure(frame)
        self.assertIsNotNone(features.offset_px)
        expected = steps[-1]
        self.assertAlmostEqual(features.offset_px[0], expected[0], delta=4.0)
        self.assertAlmostEqual(features.offset_px[1], expected[1], delta=4.0)
        # And the spot itself is the one in the final frame, not a merged one.
        self.assertAlmostEqual(features.spot[0], CROSS[0] + expected[0], delta=4.0)
        self.assertAlmostEqual(features.spot[1], CROSS[1] + expected[1], delta=4.0)

    def test_a_history_of_one_frame_is_the_per_frame_behaviour(self):
        analyzer = FeatureAnalyzer(cfg(arm_history_frames=1))
        for frame in sequence():
            stateful = analyzer.measure(frame)
            self.assertEqual(stateful.as_dict(), measure_features(frame, cfg()).as_dict())

    def test_a_frame_that_needs_no_help_is_measured_on_its_own(self):
        analyzer = FeatureAnalyzer(cfg())
        features = analyzer.measure(ir_synth.render_lit_screen(center=CROSS))
        self.assertTrue(features.measured)
        self.assertEqual(sorted(features.lines), [0.0, 45.0, 90.0, 135.0])

    def test_the_analyzer_is_deterministic(self):
        def run():
            analyzer = FeatureAnalyzer(cfg())
            return [analyzer.measure(f).as_dict() for f in sequence()]
        self.assertEqual(run(), run())

    def test_evidence_falls_out_of_the_window_once_it_is_full(self):
        """Bounded: an arm lit long ago must not prop a measurement up forever."""
        analyzer = FeatureAnalyzer(cfg(arm_history_frames=2))
        frames = sequence()
        analyzer.measure(frames[0])                       # lights 0 and 90
        for _ in range(2):
            features = analyzer.measure(frames[1])        # lights 45 and 135, twice
        self.assertEqual(sorted(features.lines), [45.0, 135.0])
        self.assertFalse(features.measured)
        self.assertEqual(features.reason, "arms_incomplete")


class TestTheAnalyzerClearsItsEvidence(unittest.TestCase):
    """Anything that says "this is a different scene" must empty the window."""

    def _primed(self, **overrides):
        analyzer = FeatureAnalyzer(cfg(**overrides))
        for frame in sequence()[:3]:
            analyzer.measure(frame)
        return analyzer

    def test_an_unusable_exposure_clears_the_evidence(self):
        analyzer = self._primed()
        blown = analyzer.measure(ir_synth.blown_frame(center=CROSS))
        self.assertFalse(blown.measured)
        self.assertEqual(len(analyzer.evidence), 0)
        after = analyzer.measure(sequence()[3])
        self.assertFalse(after.measured, "arms from before the outage must not be reused")

    def test_an_underexposed_frame_clears_the_evidence(self):
        analyzer = self._primed()
        analyzer.measure(ir_synth.dim_frame(center=CROSS))
        self.assertEqual(len(analyzer.evidence), 0)

    def test_a_missing_frame_clears_the_evidence(self):
        analyzer = self._primed()
        missing = analyzer.measure(None)
        self.assertEqual(missing.reason, "no_frame")
        self.assertEqual(len(analyzer.evidence), 0)

    def test_source_loss_clears_the_evidence(self):
        analyzer = self._primed()
        lost = analyzer.measure_source_lost()
        self.assertFalse(lost.measured)
        self.assertEqual(lost.reason, "source_lost")
        self.assertEqual(len(analyzer.evidence), 0)
        after = analyzer.measure(sequence()[3])
        self.assertFalse(after.measured, "arms from before the outage must not be reused")

    def test_reset_clears_the_evidence(self):
        analyzer = self._primed()
        analyzer.reset()
        self.assertEqual(len(analyzer.evidence), 0)
        after = analyzer.measure(sequence()[3])
        self.assertFalse(after.measured)

    def test_a_frame_with_no_spot_clears_the_evidence(self):
        """No spot means no search region and no offset: the arms are moot."""
        analyzer = self._primed()
        analyzer.measure(ir_synth.flat_frame(110))
        self.assertEqual(len(analyzer.evidence), 0)

    def test_a_change_of_frame_geometry_clears_the_evidence(self):
        analyzer = self._primed()
        bigger = ir_synth.render_lit_screen(size=(800, 480), center=CROSS,
                                           arms=(45.0, 135.0), halo_radius=40.0,
                                           arm_reach=60.0)
        analyzer.measure(bigger)
        self.assertLessEqual(len(analyzer.evidence), 1,
                             "masks of a different shape cannot be unioned")

    def test_a_large_jump_of_the_spot_clears_the_evidence(self):
        """The gate itself must fire - the arms are still there to be found.

        `arm_reach` is long enough that the 米 extends out to where the laser
        lands, so the jumped frame supports a perfectly good local search. What
        drops the older masks is the jump, not an absence of anything to fit.
        """
        analyzer = self._primed()
        def lit(offset):
            return ir_synth.render_lit_screen(center=CROSS, spot_offset=offset,
                                              arms=(45.0, 135.0), halo_radius=40.0,
                                              arm_reach=150.0)
        analyzer.measure(lit((0.0, 0.0)))
        self.assertGreater(len(analyzer.evidence), 1)
        after = analyzer.measure(lit((90.0, 60.0)))
        self.assertEqual(len(analyzer.evidence), 1,
                         "evidence from before a large spot jump must be dropped")
        self.assertFalse(after.measured)


class TestTheAnalyzerDoesNotMixDifferentScenes(unittest.TestCase):
    def test_a_cross_that_rotates_mid_window_is_not_declared_aligned(self):
        """Arms from before and after a rotation must not be merged into one 米."""
        analyzer = FeatureAnalyzer(cfg())
        before = ir_synth.render_lit_sequence(
            center=CROSS, spot_steps=ir_synth.SEQUENCE_SPOT_STEPS[:2],
            lit_arms=((0.0, 90.0), (0.0, 90.0)))
        for frame in before:
            analyzer.measure(frame)
        # Cross B appears, but the whole glyph has rotated by well over the gate.
        rotated = ir_synth.render_lit_screen(
            center=CROSS, spot_offset=(0.0, -22.0), arms=(45.0, 135.0),
            cross_a_rot_deg=14.0, cross_b_rot_deg=14.0,
            halo_radius=40.0, arm_reach=60.0)
        after = analyzer.measure(rotated)
        if after.measured:
            # If it does claim a measurement it must be of the rotated glyph
            # only - never a cross A from before the rotation.
            self.assertAlmostEqual(after.cross_a_error_deg, 14.0, delta=4.0,
                                   msg="cross A was reported from stale arms")

    def test_a_screen_that_moves_mid_window_is_not_merged(self):
        analyzer = FeatureAnalyzer(cfg())
        analyzer.measure(ir_synth.render_lit_screen(
            center=CROSS, arms=(0.0, 90.0), halo_radius=40.0, arm_reach=60.0))
        moved = ir_synth.render_lit_screen(
            center=(250.0, 250.0), arms=(45.0, 135.0), halo_radius=40.0, arm_reach=60.0)
        after = analyzer.measure(moved)
        self.assertFalse(after.measured,
                         "arms that cannot be one glyph must not be merged into one")

    def test_a_rotation_within_the_gate_is_still_measured(self):
        """The gate must reject discontinuities, not ordinary misalignment."""
        analyzer = FeatureAnalyzer(cfg())
        tilted = ir_synth.render_lit_sequence(
            center=CROSS, cross_a_rot_deg=5.0, cross_b_rot_deg=5.0)
        for frame in tilted:
            features = analyzer.measure(frame)
        self.assertTrue(features.measured, f"refused with reason={features.reason}")
        self.assertAlmostEqual(features.cross_a_error_deg, 5.0, delta=2.0)
        self.assertAlmostEqual(features.cross_b_error_deg, 5.0, delta=2.0)


class TestProductionAndOfflineShareTheAnalyzer(unittest.TestCase):
    """One analysis entry point. No shortcut that only the smoke run takes.

    `bin/offline_smoke.py` and `detector/laser_main.py` both drive frames
    through `FrameProcessor`, so asserting that `FrameProcessor` owns the
    analyzer is what ties the recorded-clip numbers to the deployed behaviour.
    """

    def _processor(self, **overrides):
        from laser_main import FrameProcessor
        from laser_state import LatestStore
        from laser_text_cjk import TextRenderer

        configuration = cfg(**overrides)
        clock = lambda: 0.0  # noqa: E731 - the store only needs a monotone source
        return FrameProcessor(configuration, LatestStore(configuration, clock=clock),
                              TextRenderer(configuration))

    def test_the_frame_processor_owns_a_feature_analyzer(self):
        self.assertIsInstance(self._processor().analyzer, FeatureAnalyzer)

    def test_offline_smoke_measures_through_the_same_frame_processor(self):
        spec = importlib.util.spec_from_file_location(
            "offline_smoke", os.path.join(ROOT, "bin", "offline_smoke.py"))
        smoke = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(smoke)
        self.assertIs(smoke.FrameProcessor, self._processor().__class__)

    def test_consecutive_frames_through_the_processor_recover_the_arms(self):
        processor = self._processor()
        for index, frame in enumerate(sequence()):
            processor.process(frame, float(index), index * processor.analysis_interval)
        self.assertEqual(processor.last_status, "please_adjust",
                         "the processor must benefit from the same temporal evidence")

    def test_source_loss_through_the_processor_clears_the_evidence(self):
        processor = self._processor()
        for index, frame in enumerate(sequence()[:3]):
            processor.process(frame, float(index), index * processor.analysis_interval)
        self.assertGreater(len(processor.analyzer.evidence), 1)
        processor.process_source_lost(np.zeros((360, 640, 3), dtype=np.uint8), 9.0)
        self.assertEqual(len(processor.analyzer.evidence), 0)


class TestTheStatelessApiIsUnchanged(unittest.TestCase):
    def test_measure_features_remains_stateless(self):
        """Repeating one incomplete frame must never accumulate into a measurement."""
        frame = sequence()[0]
        for _ in range(8):
            features = measure_features(frame, cfg())
            self.assertFalse(features.measured)
            self.assertEqual(features.reason, "arms_incomplete")

    def test_measure_features_does_not_depend_on_call_order(self):
        frames = sequence()
        forward = [measure_features(f, cfg()).as_dict() for f in frames]
        backward = [measure_features(f, cfg()).as_dict() for f in reversed(frames)]
        self.assertEqual(forward, list(reversed(backward)))


if __name__ == "__main__":
    unittest.main(verbosity=2)
