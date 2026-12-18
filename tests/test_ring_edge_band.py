"""RED-first tests for the edge-band silver-ring fallback.

Evidence (2026-12-18, /cam on the photo-scene simulator, 30 raw frames,
evidence/recognition-20261218/): the silver ring is a DARK band (gray ~80-96)
between a bright receiver face (~165) and a bright real scene (~108-120). Every
gray cut merges the ring into the scene, so the contour path fails 30/30
(ring_partial). A two-edge band (inner + outer ellipse, contrast on both sides)
fits 30/30 with centre std 0.05 px, outer RMS ~0.5 px, coverage ~0.96.

The fallback runs only when no contour fit passes, keeps every existing gate
value, and must fail closed on anything that is not ONE complete band ring.
Fixtures are drawn with numpy/cv2 only.
"""
import json
import math
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "detector"))
sys.path.insert(0, os.path.join(ROOT, "tests"))

from laser_config import DEFAULT_CONFIG, load_config  # noqa: E402
from test_silver_ring_reference import _inside, ring_cfg  # noqa: E402

GREEN = (25, 245, 80)
CENTRE = (300.0, 290.0)
OUTER_AXES = (200.0, 184.0)
ANGLE = 12.0
INNER_SCALE = 0.76            # frosted-disc edge / silver outer edge, simulator geometry


def photo_scene(centre=CENTRE, axes=OUTER_AXES, angle=ANGLE, band_gray=85.0,
                face_gray=165.0, surround_gray=116.0, spot=CENTRE, box=True,
                ring=True, band=True, occlude=None, seed=7, extra_rings=()):
    """A real-scene-like catcher: bright surround with a gradient and a brighter
    box behind the ring, a DARK silver band, a bright receiver face."""
    import cv2
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:640, 0:640].astype(np.float64)
    gray = surround_gray + 12.0 * (xx - 320.0) / 320.0 - 6.0 * (yy - 320.0) / 320.0
    if box:
        gray[(xx > centre[0] + 40) & (xx < centre[0] + 190) & (yy > centre[1] - 60)
             & (yy < centre[1] + 140)] = surround_gray + 30.0
    rings = ([(centre, axes, angle)] if ring else []) + list(extra_rings)
    for c, a, t in rings:
        if band:
            gray[_inside(xx, yy, c, a, t)] = band_gray
        gray[_inside(xx, yy, c, a, t, INNER_SCALE)] = face_gray
    if occlude is not None:
        gray[occlude(xx, yy)] = surround_gray
    gray = gray + rng.normal(0.0, 2.5, gray.shape)
    gray = cv2.GaussianBlur(np.clip(gray, 0, 255).astype(np.float32), (0, 0), 1.0)
    frame = np.repeat(np.clip(gray, 0, 255).astype(np.uint8)[:, :, None], 3, axis=2)
    if spot is not None:
        frame[(xx - spot[0]) ** 2 + (yy - spot[1]) ** 2 <= 14.0 ** 2] = GREEN
    return frame


def bright_band_scene(centre=CENTRE, axes=OUTER_AXES, angle=ANGLE):
    """Opposite polarity: a BRIGHT band between a darker face and a mid-gray
    surround the gray cuts cannot separate from the band."""
    return photo_scene(centre, axes, angle, band_gray=200.0, face_gray=95.0,
                       surround_gray=150.0, box=False)


def edge_cfg(**overrides):
    return ring_cfg(**overrides)


class TestEdgeFallbackConfig(unittest.TestCase):
    def test_default_is_on_and_typed(self):
        self.assertIs(DEFAULT_CONFIG["ring_edge_fallback"], True)
        self.assertIs(load_config()["ring_edge_fallback"], True)

    def test_only_a_bool_is_accepted(self):
        for value in (0, 1, "true", None, [True]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                load_config(overrides={"ring_edge_fallback": value})
        self.assertIs(load_config(overrides={"ring_edge_fallback": False})
                      ["ring_edge_fallback"], False)


class TestDarkBandRingInARealScene(unittest.TestCase):
    def test_contour_path_alone_cannot_measure_the_photo_scene(self):
        from laser_features import measure_features
        features = measure_features(photo_scene(), edge_cfg(ring_edge_fallback=False))
        self.assertFalse(features.measured)
        self.assertTrue(features.reason.startswith("ring_"), features.reason)

    def test_edge_band_measures_the_outer_ring_centre(self):
        from laser_features import measure_features
        features = measure_features(photo_scene(), edge_cfg())
        self.assertTrue(features.reference["ring"] is not None, features.reason)
        ring = features.reference["ring"]
        self.assertAlmostEqual(ring["centre"]["x"], CENTRE[0], delta=0.5)
        self.assertAlmostEqual(ring["centre"]["y"], CENTRE[1], delta=0.5)
        # The OUTER edge: full axes of the silver outer ellipse, not the face.
        self.assertAlmostEqual(max(ring["axes"]), max(OUTER_AXES), delta=3.0)
        self.assertAlmostEqual(min(ring["axes"]), min(OUTER_AXES), delta=3.0)
        self.assertLessEqual(ring["rms_px"], DEFAULT_CONFIG["ring_max_fit_rms_px"])
        self.assertGreaterEqual(ring["coverage"], DEFAULT_CONFIG["ring_min_coverage"])
        self.assertAlmostEqual(features.intersection[0], ring["centre"]["x"], delta=1e-3)
        json.dumps(features.as_dict(), allow_nan=False)

    def test_translated_rings_are_followed(self):
        from laser_features import measure_features
        for centre in ((300.0, 290.0), (318.4, 279.6), (284.7, 301.3)):
            with self.subTest(centre=centre):
                features = measure_features(photo_scene(centre=centre, spot=centre), edge_cfg())
                ring = features.reference["ring"]
                self.assertIsNotNone(ring, features.reason)
                self.assertAlmostEqual(ring["centre"]["x"], centre[0], delta=0.5)
                self.assertAlmostEqual(ring["centre"]["y"], centre[1], delta=0.5)

    def test_the_opposite_polarity_band_is_measured_too(self):
        from laser_features import measure_features
        features = measure_features(bright_band_scene(), edge_cfg())
        ring = features.reference["ring"]
        self.assertIsNotNone(ring, features.reason)
        self.assertAlmostEqual(ring["centre"]["x"], CENTRE[0], delta=0.5)
        self.assertAlmostEqual(ring["centre"]["y"], CENTRE[1], delta=0.5)

    def test_production_analyzer_locks_and_publishes_the_ring_target(self):
        from laser_features import FeatureAnalyzer
        cfg = edge_cfg()
        analyzer = FeatureAnalyzer(cfg)
        frame = photo_scene(spot=(CENTRE[0] + 6.0, CENTRE[1] - 4.0))
        results = [analyzer.measure(frame) for _ in range(int(cfg["ring_lock_frames"]))]
        self.assertEqual(results[0].reason, "ring_acquiring")
        last = results[-1]
        self.assertIs(last.reference["locked"], True)
        self.assertAlmostEqual(last.intersection[0], CENTRE[0], delta=0.5)
        self.assertAlmostEqual(last.intersection[1], CENTRE[1], delta=0.5)

    def test_green_can_not_move_the_edge_band_target(self):
        from laser_features import measure_features
        base = measure_features(photo_scene(spot=None), edge_cfg()).reference["ring"]
        self.assertIsNotNone(base)
        # A spot sitting on the inner edge of the band.
        r_in = INNER_SCALE * OUTER_AXES[0] / 2.0
        a = math.radians(ANGLE)
        spot = (CENTRE[0] + r_in * math.cos(a), CENTRE[1] + r_in * math.sin(a))
        moved = measure_features(photo_scene(spot=spot), edge_cfg()).reference["ring"]
        self.assertIsNotNone(moved)
        self.assertLessEqual(math.dist((base["centre"]["x"], base["centre"]["y"]),
                                       (moved["centre"]["x"], moved["centre"]["y"])), 0.5)


class TestEdgeBandFailsClosed(unittest.TestCase):
    def assert_refused(self, frame, cfg=None, expected=None):
        from laser_features import measure_features
        features = measure_features(frame, cfg or edge_cfg())
        self.assertFalse(features.measured)
        self.assertIsNone(features.intersection)
        self.assertIsNone(features.reference["ring"])
        self.assertTrue(features.reason.startswith("ring_"), features.reason)
        if expected is not None:
            self.assertEqual(features.reason, expected)
        json.dumps(features.as_dict(), allow_nan=False)
        return features

    def test_a_bright_disc_without_a_band_is_not_a_ring(self):
        # One step edge only (face straight onto the surround): no band.
        self.assert_refused(photo_scene(band=False))

    def test_no_ring_at_all(self):
        self.assert_refused(photo_scene(ring=False, spot=None))

    def test_a_half_occluded_band_is_refused(self):
        self.assert_refused(photo_scene(occlude=lambda xx, yy: (xx > CENTRE[0])
                                        & ~_inside(xx, yy, CENTRE, OUTER_AXES, ANGLE, INNER_SCALE)))

    def test_a_band_ring_below_the_axis_floor_is_refused(self):
        floor = DEFAULT_CONFIG["ring_min_axis_px"]
        self.assert_refused(photo_scene(axes=(floor - 8.0, floor - 14.0), box=False))

    def test_a_band_ring_too_elongated_is_refused(self):
        self.assert_refused(photo_scene(axes=(240.0, 160.0), angle=0.0, box=False))

    def test_a_band_ring_cut_by_the_roi_is_refused(self):
        self.assert_refused(photo_scene(centre=(560.0, 290.0), spot=(560.0, 290.0), box=False))

    def test_two_separate_band_rings_are_ambiguous(self):
        frame = photo_scene(centre=(190.0, 300.0), spot=None, box=False,
                            axes=(160.0, 150.0),
                            extra_rings=[((420.0, 300.0), (160.0, 150.0), 0.0)])
        self.assert_refused(frame, expected="ring_ambiguous")

    def test_the_kill_switch_restores_the_contour_only_behaviour(self):
        self.assert_refused(photo_scene(), cfg=edge_cfg(ring_edge_fallback=False))


class TestContourPathIsUnchanged(unittest.TestCase):
    def test_a_ring_the_contour_path_measures_is_not_touched_by_the_fallback(self):
        from laser_features import measure_features
        from test_silver_ring_reference import ring_frame
        frame = ring_frame(spot=(300.0, 290.0))
        on = measure_features(frame, edge_cfg()).as_dict()
        off = measure_features(frame, edge_cfg(ring_edge_fallback=False)).as_dict()
        self.assertEqual(on, off)


if __name__ == "__main__":
    unittest.main()
