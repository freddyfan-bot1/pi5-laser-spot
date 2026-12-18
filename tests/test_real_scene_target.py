"""RED-first tests: real-scene target centre and real-scene green spot.

Evidence (2026-12-18, 32 s /cam clip after the camera view changed,
evidence/recognition-20261218/cam32.mp4): the simulator returns the green
blob to the 米 centre every 10 s.

* Target: the outer ellipse centre is NOT the image of the ring centre under
  perspective. Two concentric circle images give it exactly (eigenvector of
  C_inner^-1 C_outer). Dwell spot offset: outer-ellipse 4.29 px, projective
  0.76 px; projective centre std 0.07 px.
* Green: the camera tints the receiver lavender (green excess baseline ~ -36,
  with a ~13/120 px vertical gradient); the dimmed blob reads 55-80 ABOVE the
  local baseline but never 40 absolute. Moire leaves 5-12 px specks with at
  most one strong pixel. Plane baseline + >= 5 strong px per component: 158/158
  spots, dwell bias y -2.0 -> -0.85 px.

Every new behaviour is a config switch whose DEFAULT keeps the old one.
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
from test_ring_edge_band import photo_scene  # noqa: E402
from test_silver_ring_reference import ring_cfg, ring_frame  # noqa: E402

FLAT_CENTRE = (320.0, 320.0)
OUTER_R = 120.0
INNER_R = 0.76 * OUTER_R
# A tilted view of the flat target: the image of FLAT_CENTRE is not the
# centre of either projected ellipse.
QUAD = np.float32([[170, 40], [560, 140], [545, 560], [110, 600]])


def tilted_scene(spot_flat=None, spot_score=None):
    """Flat real-scene catcher (dark band, bright face) seen through a
    perspective homography. Returns (frame, H)."""
    import cv2
    yy, xx = np.mgrid[0:640, 0:640].astype(np.float64)
    r = np.hypot(xx - FLAT_CENTRE[0], yy - FLAT_CENTRE[1])
    gray = 116.0 + 10.0 * (xx - 320.0) / 320.0
    gray[r <= OUTER_R] = 85.0
    gray[r <= INNER_R] = 165.0
    flat = np.repeat(gray.astype(np.uint8)[:, :, None], 3, axis=2)
    if spot_flat is not None:
        flat[np.hypot(xx - spot_flat[0], yy - spot_flat[1]) <= 16.0] = (60, 230, 70)
    src = np.float32([[0, 0], [640, 0], [640, 640], [0, 640]])
    H = cv2.getPerspectiveTransform(src, QUAD)
    frame = cv2.warpPerspective(flat, H, (640, 640), flags=cv2.INTER_LINEAR,
                                borderMode=cv2.BORDER_REPLICATE)
    return frame, H


def project(H, point):
    p = H @ np.array([point[0], point[1], 1.0])
    return float(p[0] / p[2]), float(p[1] / p[2])


def tinted_face(spot=(300.0, 290.0), spot_excess=30.0, gradient=13.0, speck=None,
                seed=3):
    """Lavender receiver face: green excess baseline -36 with a vertical
    gradient of `gradient` per 120 px, plus a weak green blob whose ABSOLUTE
    excess stays below 40 while it sits ~70 above the local baseline."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:640, 0:640].astype(np.float64)
    base_excess = -36.0 + gradient * (yy - 290.0) / 120.0
    g = np.full(xx.shape, 150.0)
    r = g - base_excess                     # R = B = G - excess (> G: lavender)
    b = r.copy()
    if spot is not None:
        d = np.hypot(xx - spot[0], yy - spot[1])
        boost = np.clip(1.0 - d / 18.0, 0.0, 1.0) ** 0.5 * (spot_excess + 36.0)
        r = r - boost
        b = b - boost
    if speck is not None:
        sx, sy = speck
        r[sy - 1:sy + 2, sx - 1:sx + 2] -= 80.0
        b[sy - 1:sy + 2, sx - 1:sx + 2] -= 80.0
    frame = np.stack([b, g, r], axis=2) + rng.normal(0.0, 1.5, (640, 640, 3))
    return np.clip(frame, 0, 255).astype(np.uint8)


def spot_cfg(**overrides):
    base = {"spot_color_mode": "green_excess", "spot_green_excess_min": 40.0,
            "spot_green_grow_min": 25.0, "roi": [0, 0, 640, 640]}
    base.update(overrides)
    return load_config(overrides=base)


# --------------------------------------------------------------------------
class TestNewConfigKeys(unittest.TestCase):
    def test_defaults_keep_the_old_behaviour(self):
        self.assertEqual(DEFAULT_CONFIG["ring_centre_mode"], "outer_ellipse")
        self.assertEqual(DEFAULT_CONFIG["spot_green_baseline"], "none")
        self.assertEqual(DEFAULT_CONFIG["spot_green_min_strong_px"], 1)
        self.assertEqual(DEFAULT_CONFIG["spot_green_baseline_radius_px"], 60.0)
        self.assertEqual(DEFAULT_CONFIG["ring_edge_contrast_min"], 12.0)
        self.assertEqual(DEFAULT_CONFIG["ring_edge_min_grad"], 2.0)

    def test_values_are_validated(self):
        bad = {
            "ring_centre_mode": ("outer", "", None, 1),
            "spot_green_baseline": ("local", None, 0),
            "spot_green_min_strong_px": (0, -1, 2.5, True),
            "spot_green_baseline_radius_px": (0.0, -5.0, "60"),
            "ring_edge_contrast_min": (0.0, -1.0, 256.0),
            "ring_edge_min_grad": (0.0, -1.0),
        }
        for key, values in bad.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    load_config(overrides={key: value})
        cfg = load_config(overrides={"ring_centre_mode": "concentric",
                                     "spot_green_baseline": "plane",
                                     "spot_green_min_strong_px": 5})
        self.assertEqual((cfg["ring_centre_mode"], cfg["spot_green_baseline"],
                          cfg["spot_green_min_strong_px"]), ("concentric", "plane", 5))
        self.assertEqual(load_config(overrides={"spot_green_baseline": "median"})
                         ["spot_green_baseline"], "median")

    def test_shipped_profile_uses_the_real_scene_settings(self):
        cfg = load_config(path=os.path.join(ROOT, "config", "detector.json"))
        self.assertEqual(cfg["ring_centre_mode"], "concentric")
        self.assertEqual(cfg["spot_green_baseline"], "plane")
        self.assertEqual(cfg["spot_green_min_strong_px"], 5)
        # The thresholds themselves are unchanged.
        self.assertEqual(cfg["spot_green_excess_min"], 40.0)
        self.assertEqual(cfg["spot_green_grow_min"], 25.0)


# --------------------------------------------------------------------------
class TestProjectiveRingCentre(unittest.TestCase):
    def test_the_fixture_really_separates_the_two_centres(self):
        from laser_features import measure_features
        frame, H = tilted_scene()
        truth = project(H, FLAT_CENTRE)
        ring = measure_features(frame, ring_cfg(roi=[0, 0, 640, 640])).reference["ring"]
        self.assertIsNotNone(ring)
        self.assertGreater(math.dist((ring["centre"]["x"], ring["centre"]["y"]), truth), 1.5)

    def test_concentric_mode_targets_the_image_of_the_true_centre(self):
        from laser_features import measure_features
        frame, H = tilted_scene()
        truth = project(H, FLAT_CENTRE)
        features = measure_features(frame, ring_cfg(roi=[0, 0, 640, 640],
                                                    ring_centre_mode="concentric"))
        self.assertIsNotNone(features.reference["ring"], features.reason)
        self.assertLessEqual(math.dist(features.intersection, truth), 0.5)
        json.dumps(features.as_dict(), allow_nan=False)

    def test_outer_ellipse_mode_is_unchanged(self):
        from laser_features import measure_features
        frame, _ = tilted_scene()
        features = measure_features(frame, ring_cfg(roi=[0, 0, 640, 640]))
        ring = features.reference["ring"]
        self.assertAlmostEqual(features.intersection[0], ring["centre"]["x"], delta=1e-3)
        self.assertAlmostEqual(features.intersection[1], ring["centre"]["y"], delta=1e-3)

    def test_the_lock_still_tracks_the_ellipse_and_publishes_the_projective_target(self):
        from laser_features import FeatureAnalyzer
        cfg = ring_cfg(roi=[0, 0, 640, 640], ring_centre_mode="concentric")
        frame, H = tilted_scene()
        analyzer = FeatureAnalyzer(cfg)
        last = None
        for _ in range(int(cfg["ring_lock_frames"])):
            last = analyzer.measure(frame)
        self.assertIs(last.reference["locked"], True)
        self.assertLessEqual(math.dist(last.intersection, project(H, FLAT_CENTRE)), 0.5)

    def test_a_contour_ring_without_an_inner_fit_keeps_its_ellipse_centre(self):
        from laser_features import measure_features
        frame = ring_frame(spot=(300.0, 290.0))
        on = measure_features(frame, ring_cfg(ring_centre_mode="concentric")).as_dict()
        off = measure_features(frame, ring_cfg()).as_dict()
        self.assertEqual(on, off)


# --------------------------------------------------------------------------
class TestRealSceneGreenSpot(unittest.TestCase):
    TARGET = (300.0, 290.0)

    def spot(self, frame, **overrides):
        from laser_exposure import assess_exposure
        from laser_features import measure_spot
        cfg = spot_cfg(**overrides)
        gray = frame.mean(axis=2).astype(np.uint8)
        return measure_spot(gray, assess_exposure(frame, cfg), cfg, color=frame,
                            target_local=self.TARGET)

    def test_absolute_excess_never_sees_the_tinted_spot(self):
        spot, _, why = self.spot(tinted_face())
        self.assertIsNone(spot)
        self.assertEqual(why, "no_spot")

    def test_plane_baseline_finds_it_at_its_centre(self):
        true = (306.0, 284.0)
        spot, area, why = self.spot(tinted_face(spot=true), spot_green_baseline="plane")
        self.assertIsNone(why)
        self.assertLessEqual(math.dist(spot, true), 0.5)

    def test_plane_beats_a_single_median_under_a_tint_gradient(self):
        true = (306.0, 284.0)
        frame = tinted_face(spot=true, gradient=26.0)
        plane, _, _ = self.spot(frame, spot_green_baseline="plane")
        median, _, _ = self.spot(frame, spot_green_baseline="median")
        self.assertIsNotNone(plane)
        self.assertIsNotNone(median)
        self.assertLess(math.dist(plane, true), math.dist(median, true))
        self.assertLessEqual(math.dist(plane, true), 0.5)

    def test_a_moire_speck_with_few_strong_pixels_does_not_drag_the_spot(self):
        true = (306.0, 284.0)
        frame = tinted_face(spot=true, speck=(340, 325))
        loose, _, _ = self.spot(frame, spot_green_baseline="plane", spot_green_min_strong_px=1)
        strict, _, _ = self.spot(frame, spot_green_baseline="plane", spot_green_min_strong_px=12)
        self.assertGreater(math.dist(loose, true), math.dist(strict, true))
        self.assertLessEqual(math.dist(strict, true), 0.5)

    def test_green_beyond_the_baseline_region_is_never_part_of_the_spot(self):
        # The baseline is only known where it was fitted. A greenish region
        # outside it, joined to the laser by a weak bridge, must not be
        # unioned into the spot (2026-12-18 /cam: 1353 px "spot", 10 px off).
        true = (300.0, 290.0)
        frame = tinted_face(spot=true)
        frame = frame.astype(np.int16)
        frame[296:338, 299:302, 0] -= 30          # weak bridge straight down
        frame[296:338, 299:302, 2] -= 30
        frame[338:440, 285:316, 0] -= 90          # strong green beyond 40 px
        frame[338:440, 285:316, 2] -= 90
        frame = np.clip(frame, 0, 255).astype(np.uint8)
        spot, area, why = self.spot(frame, spot_green_baseline="plane",
                                    spot_green_min_strong_px=5,
                                    spot_green_baseline_radius_px=40.0)
        self.assertIsNone(why)
        self.assertLessEqual(math.dist(spot, true), 3.0)
        self.assertLess(area, math.pi * 40.0 ** 2)

    def test_no_green_is_no_spot_even_relative_to_the_baseline(self):
        spot, _, why = self.spot(tinted_face(spot=None), spot_green_baseline="plane",
                                 spot_green_min_strong_px=5)
        self.assertIsNone(spot)
        self.assertEqual(why, "no_spot")

    def test_default_baseline_none_is_bit_identical_to_before(self):
        frame = tinted_face(spot_excess=80.0)
        a = self.spot(frame)
        b = self.spot(frame, spot_green_baseline="none", spot_green_min_strong_px=1)
        self.assertEqual(a, b)
        self.assertIsNotNone(a[0])


def petal_spot(centre=(300.0, 290.0), radius=22.0, bright_side=1.0, separators=True):
    """Lit disc on a tinted face, brighter on its right half (`bright_side`
    extra excess factor), cut into petals by a fixed 米 through `centre`."""
    yy, xx = np.mgrid[0:640, 0:640].astype(np.float64)
    excess = np.full(xx.shape, -36.0)
    d = np.hypot(xx - centre[0], yy - centre[1])
    lit = d <= radius
    gain = np.where(xx > centre[0], 70.0 * bright_side, 70.0)
    excess[lit] = -36.0 + gain[lit] * (1.0 - 0.5 * d[lit] / radius) + 30.0
    if separators:
        for angle in (0, 45, 90, 135):
            t = math.radians(angle)
            dist = np.abs(-(xx - centre[0]) * math.sin(t) + (yy - centre[1]) * math.cos(t))
            excess[lit & (dist <= 1.5)] = -36.0
    g = np.full(xx.shape, 150.0)
    rb = g - excess
    frame = np.stack([rb, g, rb], axis=2)
    return np.clip(frame, 0, 255).astype(np.uint8)


class TestSpotCentreMethod(unittest.TestCase):
    TARGET = (300.0, 290.0)

    def spot(self, frame, **overrides):
        from laser_exposure import assess_exposure
        from laser_features import measure_spot
        base = {"spot_green_baseline": "plane", "spot_green_min_strong_px": 5}
        base.update(overrides)
        cfg = spot_cfg(**base)
        gray = frame.mean(axis=2).astype(np.uint8)
        return measure_spot(gray, assess_exposure(frame, cfg), cfg, color=frame,
                            target_local=self.TARGET)

    def test_config_default_and_validation(self):
        self.assertEqual(DEFAULT_CONFIG["spot_centre_method"], "weighted")
        self.assertEqual(load_config(path=os.path.join(ROOT, "config", "detector.json"))
                         ["spot_centre_method"], "outline_circle")
        for value in ("circle", "", None, 1):
            with self.subTest(value=value), self.assertRaises(ValueError):
                load_config(overrides={"spot_centre_method": value})

    def test_outline_circle_ignores_uneven_brightness_inside_the_lit_disc(self):
        true = (306.0, 284.0)
        frame = petal_spot(centre=true, bright_side=1.8)
        weighted, _, _ = self.spot(frame)
        outline, _, why = self.spot(frame, spot_centre_method="outline_circle")
        self.assertIsNone(why)
        self.assertGreater(math.dist(weighted, true), 1.0)       # fixture discriminates
        self.assertLessEqual(math.dist(outline, true), 0.5)

    def test_outline_circle_on_an_even_disc_agrees_with_the_weighted_centre(self):
        true = (296.0, 293.0)
        frame = petal_spot(centre=true)
        weighted, _, _ = self.spot(frame)
        outline, _, _ = self.spot(frame, spot_centre_method="outline_circle")
        self.assertLessEqual(math.dist(outline, true), 0.5)
        self.assertLessEqual(math.dist(weighted, true), 0.5)


class TestEdgeBandThresholdsAreConfigurable(unittest.TestCase):
    def test_contrast_minimum_comes_from_config(self):
        from laser_features import measure_features
        self.assertTrue(measure_features(photo_scene(), ring_cfg()).reference["ring"])
        refused = measure_features(photo_scene(), ring_cfg(ring_edge_contrast_min=200.0))
        self.assertIsNone(refused.reference["ring"])
        self.assertTrue(refused.reason.startswith("ring_"))

    def test_gradient_minimum_comes_from_config(self):
        from laser_features import measure_features
        refused = measure_features(photo_scene(), ring_cfg(ring_edge_min_grad=200.0))
        self.assertIsNone(refused.reference["ring"])


if __name__ == "__main__":
    unittest.main()
