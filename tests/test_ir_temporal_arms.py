"""RED-first tests for recovering the four arms across consecutive frames.

Why this exists, from the recorded clip
(`evidence/local-arm-search-20261201/per-slot-candidates.json`, 107 samples):

    arm 0 found in  42/107 frames      2 arms found in 21 frames
    arm 45 found in 91/107             3 arms found in 45 frames
    arm 90 found in 106/107            4 arms found in 41 frames
    arm 135 found in 102/107
    intersection present in 107/107, IQR (1.32, 1.16) px

The laser only lights part of the 米 at any one moment, so *which* arms a frame
can show depends on where the spot happens to be. The cross itself does not
move - every frame already agrees on where it is to about a pixel - so the
missing arms are a property of one frame's lighting, not of the screen.

What is tested here is therefore a pure, bounded merge over recent frames: a
single frame may still legitimately refuse, while a short run of frames that
between them have shown all four arms can be measured. Nothing here consults a
clock, a seed, or a simulator; the only input is per-frame fits.
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "detector"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ir_synth  # noqa: E402
from laser_config import load_config  # noqa: E402
from laser_features import (  # noqa: E402
    ArmWindow, intersect_lines, measure_features,
)

CROSS = (320.0, 180.0)
# Each frame lights a different pair; between them they cover all four.
PARTIAL_SEQUENCE = (
    (0.0, 90.0),
    (45.0, 135.0),
    (0.0, 45.0),
    (90.0, 135.0),
)


def cfg(**overrides):
    base = {"roi": None}
    base.update(overrides)
    return load_config(overrides=base)


def lit(arms, spot_offset=(0.0, 0.0)):
    return ir_synth.render_lit_screen(center=CROSS, spot_offset=spot_offset, arms=arms)


class TestSingleFrameStillRefuses(unittest.TestCase):
    def test_a_frame_showing_two_arms_is_not_measured(self):
        for arms in PARTIAL_SEQUENCE:
            with self.subTest(arms=arms):
                features = measure_features(lit(arms), cfg())
                self.assertFalse(features.measured)
                self.assertEqual(features.reason, "arms_incomplete")
                self.assertIsNone(features.offset_px)


class TestArmWindow(unittest.TestCase):
    def test_a_window_merges_arms_seen_across_recent_frames(self):
        window = ArmWindow(cfg())
        for arms in PARTIAL_SEQUENCE:
            window.observe(measure_features(lit(arms), cfg()).lines)
        merged = window.merged()
        self.assertEqual(sorted(merged), [0.0, 45.0, 90.0, 135.0])
        crossing = intersect_lines(merged)
        self.assertAlmostEqual(crossing[0], CROSS[0], delta=4.0)
        self.assertAlmostEqual(crossing[1], CROSS[1], delta=4.0)

    def test_a_window_reports_only_what_it_has_actually_seen(self):
        window = ArmWindow(cfg())
        window.observe(measure_features(lit((0.0, 90.0)), cfg()).lines)
        self.assertEqual(sorted(window.merged()), [0.0, 90.0])

    def test_an_empty_window_merges_to_nothing(self):
        self.assertEqual(ArmWindow(cfg()).merged(), {})

    def test_observations_fall_out_of_the_window_once_it_is_full(self):
        """Bounded: an arm seen long ago must not prop a measurement up forever."""
        window = ArmWindow(cfg(arm_window_frames=2))
        window.observe(measure_features(lit((0.0, 45.0)), cfg()).lines)
        for _ in range(2):
            window.observe(measure_features(lit((90.0, 135.0)), cfg()).lines)
        self.assertEqual(sorted(window.merged()), [90.0, 135.0])

    def test_a_window_of_one_frame_is_the_per_frame_behaviour(self):
        window = ArmWindow(cfg(arm_window_frames=1))
        window.observe(measure_features(lit((0.0, 90.0)), cfg()).lines)
        window.observe(measure_features(lit((45.0, 135.0)), cfg()).lines)
        self.assertEqual(sorted(window.merged()), [45.0, 135.0])

    def test_merging_a_moved_screen_refuses_rather_than_averaging_it(self):
        """Arms from two different screen positions do not agree on a crossing."""
        window = ArmWindow(cfg())
        window.observe(measure_features(lit((0.0, 90.0)), cfg()).lines)
        moved = ir_synth.render_lit_screen(center=(250.0, 250.0), arms=(45.0, 135.0))
        window.observe(measure_features(moved, cfg()).lines)
        self.assertEqual(window.merged(), {},
                         "arms that cannot be one glyph must not be merged into one")

    def test_a_complete_frame_needs_no_help_from_the_window(self):
        window = ArmWindow(cfg())
        window.observe(measure_features(lit(None), cfg()).lines)
        merged = window.merged()
        self.assertEqual(sorted(merged), [0.0, 45.0, 90.0, 135.0])
        crossing = intersect_lines(merged)
        self.assertAlmostEqual(crossing[0], CROSS[0], delta=4.0)
        self.assertAlmostEqual(crossing[1], CROSS[1], delta=4.0)

    def test_the_merge_is_deterministic(self):
        def run():
            window = ArmWindow(cfg())
            for arms in PARTIAL_SEQUENCE:
                window.observe(measure_features(lit(arms), cfg()).lines)
            return {k: v.as_dict() for k, v in window.merged().items()}
        self.assertEqual(run(), run())

    def test_observing_does_not_retain_the_caller_s_dict(self):
        window = ArmWindow(cfg())
        fits = dict(measure_features(lit((0.0, 90.0)), cfg()).lines)
        window.observe(fits)
        fits.clear()
        self.assertEqual(sorted(window.merged()), [0.0, 90.0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
