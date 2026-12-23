"""RED-first tests for the dynamic silver-ring reference.

The formal profile's Mirror A/B target is the centre of the visible OUTER
silver-ring ellipse, measured from the current frame's own pixels, instead of a
fixed camera coordinate. The green laser never defines or trains that target.

Evidence the defaults are derived from (local capture of the current /cam view):
  /tmp/pi5-current-webrtc-calibration/cam-20261216T005551Z.mp4
  1197/1197 frames fit an outer ellipse, centre (294.003, 274.879) with a p5-p95
  spread of 0.03 px, axes ~250.46 x 265.54 processing px. The inner receiver
  face ellipse wanders by tens of px across the same clip and must not move the
  target.

Fixtures are drawn here with numpy only; nothing is imported from the detector
to build them.
"""
import copy
import json
import math
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "detector"))

from laser_config import DEFAULT_CONFIG, load_config  # noqa: E402

SHIPPED_PATH = os.path.join(ROOT, "config", "detector.json")
REFERENCE_MODES = ("generic_arms", "fixed_intersection", "silver_ring")


def ring_cfg(**overrides):
    """The formal silver-ring profile on a synthetic frame."""
    base = {
        "reference_mode": "silver_ring",
        "spot_color_mode": "green_excess",
        "spot_green_excess_min": 40.0,
        "fixed_intersection_px": None,
        "adjustable_crosses": False,
        "roi": [40, 60, 560, 520],
    }
    base.update(overrides)
    return load_config(overrides=base)


# --------------------------------------------------------------------------
# Cycle A - configuration: explicit validated reference mode, back-compat.
# --------------------------------------------------------------------------
class TestReferenceModeConfig(unittest.TestCase):
    def test_default_mode_is_inferred_so_old_configs_keep_their_behaviour(self):
        self.assertIn("reference_mode", DEFAULT_CONFIG)
        self.assertIsNone(DEFAULT_CONFIG["reference_mode"])
        self.assertEqual(load_config()["reference_mode"], "generic_arms")
        legacy = load_config(overrides={"fixed_intersection_px": [289.51, 274.793]})
        self.assertEqual(legacy["reference_mode"], "fixed_intersection")

    def test_every_explicit_mode_is_accepted(self):
        self.assertEqual(load_config(overrides={"reference_mode": "generic_arms"})
                         ["reference_mode"], "generic_arms")
        self.assertEqual(load_config(overrides={
            "reference_mode": "fixed_intersection",
            "fixed_intersection_px": [289.51, 274.793]})["reference_mode"],
            "fixed_intersection")
        self.assertEqual(ring_cfg()["reference_mode"], "silver_ring")

    def test_unknown_modes_are_refused(self):
        for value in ("hough", "", "SILVER_RING", 3, ["silver_ring"]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                load_config(overrides={"reference_mode": value})

    def test_fixed_intersection_mode_requires_its_point(self):
        with self.assertRaises(ValueError):
            load_config(overrides={"reference_mode": "fixed_intersection",
                                   "fixed_intersection_px": None})

    def test_a_fixed_point_with_another_mode_is_ambiguous_and_refused(self):
        for mode in ("generic_arms", "silver_ring"):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                load_config(overrides={"reference_mode": mode,
                                       "spot_color_mode": "green_excess",
                                       "fixed_intersection_px": [289.51, 274.793]})

    def test_silver_ring_needs_green_excess_to_keep_the_laser_out_of_the_target(self):
        with self.assertRaises(ValueError):
            ring_cfg(spot_color_mode="luminance")

    def test_ring_gate_defaults_are_present_and_typed(self):
        cfg = ring_cfg()
        for key in ("ring_rel_threshold", "ring_min_axis_px", "ring_max_axis_px",
                    "ring_min_axis_ratio", "ring_min_coverage", "ring_max_fit_rms_px",
                    "ring_max_step_px"):
            self.assertIsInstance(cfg[key], float, key)
        self.assertIsInstance(cfg["ring_lock_frames"], int)
        # The recorded ring (250.46 x 265.54, ratio 0.943, rms ~0.82 px) passes.
        self.assertLess(cfg["ring_min_axis_px"], 250.46)
        # ...and the moved camera's current view (177.17 x 189.69 minor/major).
        self.assertLess(cfg["ring_min_axis_px"], 177.17)
        self.assertGreater(cfg["ring_max_axis_px"], 265.54)
        self.assertLess(cfg["ring_min_axis_ratio"], 250.46 / 265.54)
        self.assertGreater(cfg["ring_max_fit_rms_px"], 0.835)
        self.assertGreaterEqual(cfg["ring_lock_frames"], 2)

    def test_ring_gates_are_validated(self):
        bad = (
            {"ring_rel_threshold": 0.0}, {"ring_rel_threshold": 1.0},
            {"ring_min_axis_px": 0.0},
            {"ring_min_axis_px": 300.0, "ring_max_axis_px": 200.0},
            {"ring_min_axis_ratio": 0.0}, {"ring_min_axis_ratio": 1.2},
            {"ring_min_coverage": 0.0}, {"ring_min_coverage": 1.5},
            {"ring_max_fit_rms_px": 0.0}, {"ring_max_fit_rms_px": float("nan")},
            {"ring_lock_frames": 0}, {"ring_lock_frames": 30},
            {"ring_max_step_px": 0.0},
            # A step the lock tolerates silently must not be able to flip a
            # mirror finding on its own.
            {"ring_max_step_px": 7.0, "offset_tolerance_px": 6.0},
        )
        for override in bad:
            with self.subTest(override=override), self.assertRaises(ValueError):
                ring_cfg(**override)

    def test_legacy_modes_with_tight_offset_tolerance_still_load(self):
        """The ring step only matters to silver_ring; legacy profiles that set
        offset_tolerance_px <= the inherited 3 px step must keep loading."""
        for tolerance in (3.0, 2.0, 1.5):
            with self.subTest(mode="generic_arms", tolerance=tolerance):
                cfg = load_config(overrides={"reference_mode": "generic_arms",
                                             "offset_tolerance_px": tolerance})
                self.assertEqual(cfg["reference_mode"], "generic_arms")
            with self.subTest(mode="fixed_intersection", tolerance=tolerance):
                cfg = load_config(overrides={"fixed_intersection_px": [289.51, 274.793],
                                             "offset_tolerance_px": tolerance})
                self.assertEqual(cfg["reference_mode"], "fixed_intersection")
            with self.subTest(mode="silver_ring", tolerance=tolerance), \
                    self.assertRaises(ValueError):
                ring_cfg(offset_tolerance_px=tolerance)


# --------------------------------------------------------------------------
# Synthetic catcher: dark surround, silver ring, darker groove, receiver face.
# Proportions follow the recorded view (face ~0.80 of the outer ring).
# --------------------------------------------------------------------------
SILVER = (205, 200, 200)
GROOVE = (95, 95, 95)
FACE = (220, 218, 220)
GREEN = (25, 245, 80)


def _inside(xx, yy, centre, axes, angle_deg, scale=1.0):
    """Analytic filled ellipse, first axis along `angle_deg` (fitEllipse order)."""
    t = math.radians(angle_deg)
    dx, dy = xx - centre[0], yy - centre[1]
    u = dx * math.cos(t) + dy * math.sin(t)
    v = -dx * math.sin(t) + dy * math.cos(t)
    return (u / (axes[0] / 2.0 * scale)) ** 2 + (v / (axes[1] / 2.0 * scale)) ** 2 <= 1.0


def ring_frame(centre=(300.0, 290.0), axes=(250.0, 266.0), angle_deg=79.0,
               size=(640, 640), spot=None, spot_radius=22.0, face_centre=None,
               distractors=(), ring=True):
    width, height = size
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    frame = np.full((height, width, 3), 6, dtype=np.uint8)
    if ring:
        frame[_inside(xx, yy, centre, axes, angle_deg)] = SILVER
        frame[_inside(xx, yy, centre, axes, angle_deg, 0.86)] = GROOVE
        face = centre if face_centre is None else face_centre
        frame[_inside(xx, yy, face, axes, angle_deg, 0.80)] = FACE
    else:
        # Something bright enough for a normal exposure, but no ring.
        frame[(np.abs(xx - centre[0]) < 30) & (np.abs(yy - centre[1]) < 30)] = FACE
    for where, radius in ([(spot, spot_radius)] if spot is not None else []) + list(distractors):
        frame[(xx - where[0]) ** 2 + (yy - where[1]) ** 2 <= radius ** 2] = GREEN
    return frame


def green_centroid(frame):
    score = (frame[:, :, 1].astype(int)
             - np.maximum(frame[:, :, 0], frame[:, :, 2]).astype(int))
    ys, xs = np.nonzero(score >= 40)
    return float(xs.mean()), float(ys.mean())


def locked(analyzer, frame, cfg):
    """Feed one frame until the bounded lock run is satisfied, return the last."""
    features = None
    for _ in range(int(cfg["ring_lock_frames"])):
        features = analyzer.measure(frame)
    return features


# --------------------------------------------------------------------------
# Cycle B - a complete translated ellipse yields the translated target.
# --------------------------------------------------------------------------
TRANSLATED_CENTRES = ((300.0, 290.0), (318.4, 279.6), (284.7, 301.3))


class TestTranslatedRingIsTheTarget(unittest.TestCase):
    def test_measure_features_reports_the_ring_centre_as_the_target(self):
        from laser_features import measure_features
        for centre in TRANSLATED_CENTRES:
            with self.subTest(centre=centre):
                spot = (centre[0] + 9.0, centre[1] - 5.0)
                frame = ring_frame(centre=centre, spot=spot)
                features = measure_features(frame, ring_cfg())
                self.assertTrue(features.measured, features.reason)
                self.assertEqual(features.lines, {})
                self.assertAlmostEqual(features.intersection[0], centre[0], delta=0.5)
                self.assertAlmostEqual(features.intersection[1], centre[1], delta=0.5)
                gx, gy = green_centroid(frame)
                self.assertAlmostEqual(features.offset_px[0], gx - centre[0], delta=0.6)
                self.assertAlmostEqual(features.offset_px[1], gy - centre[1], delta=0.6)

    def test_the_reference_names_its_source_and_ring_quality(self):
        from laser_features import measure_features
        features = measure_features(ring_frame(spot=(300.0, 290.0)), ring_cfg())
        self.assertTrue(features.measured, features.reason)
        reference = features.reference
        self.assertEqual(reference["source"], "silver_ring")
        ring = reference["ring"]
        self.assertAlmostEqual(ring["centre"]["x"], 300.0, delta=0.5)
        self.assertAlmostEqual(ring["centre"]["y"], 290.0, delta=0.5)
        self.assertAlmostEqual(min(ring["axes"]), 250.0, delta=2.5)
        self.assertAlmostEqual(max(ring["axes"]), 266.0, delta=2.5)
        self.assertLess(ring["rms_px"], 1.0)
        self.assertGreaterEqual(ring["coverage"], 0.95)
        self.assertGreater(ring["quality"], 0.0)
        self.assertLessEqual(ring["quality"], 1.0)
        json.dumps(features.as_dict(), allow_nan=False)

    def test_production_analyzer_tracks_the_translated_target_after_lock(self):
        from laser_features import FeatureAnalyzer
        for roi in ([40, 60, 560, 520], [0, 0, 640, 640]):
            for centre in TRANSLATED_CENTRES:
                with self.subTest(roi=roi, centre=centre):
                    cfg = ring_cfg(roi=roi)
                    analyzer = FeatureAnalyzer(cfg)
                    features = locked(analyzer, ring_frame(
                        centre=centre, spot=(centre[0] - 7.0, centre[1] + 4.0)), cfg)
                    self.assertTrue(features.measured, features.reason)
                    self.assertAlmostEqual(features.intersection[0], centre[0], delta=0.5)
                    self.assertAlmostEqual(features.intersection[1], centre[1], delta=0.5)
                    self.assertAlmostEqual(features.offset_px[0], -7.0, delta=0.6)
                    self.assertAlmostEqual(features.offset_px[1], 4.0, delta=0.6)
                    self.assertTrue(features.reference["locked"])


# --------------------------------------------------------------------------
# Cycle C - the laser (and other green, and the inner face) never move it.
# --------------------------------------------------------------------------
class TestGreenNeverMovesTheTarget(unittest.TestCase):
    CENTRE = (300.0, 290.0)

    def target(self, frame, cfg=None):
        from laser_features import measure_features
        features = measure_features(frame, cfg or ring_cfg())
        ring = (features.reference or {}).get("ring")
        self.assertIsNotNone(ring, features.reason)
        return ring["centre"]["x"], ring["centre"]["y"], features

    def test_a_moving_spot_including_over_the_ring_edge_leaves_the_target(self):
        base_x, base_y, _ = self.target(ring_frame(centre=self.CENTRE))
        cx, cy = self.CENTRE
        # Inside the face, at the groove, and straddling the outer ring edge
        # (outer semi-axes are 125 / 133 px). A green blob on the edge must not
        # bend the fit, only remove support from it.
        for spot in ((cx, cy), (cx + 40, cy - 25), (cx - 60, cy + 30),
                     (cx + 104, cy - 8), (cx + 4, cy + 128), (cx - 126, cy + 2)):
            with self.subTest(spot=spot):
                x, y, _ = self.target(ring_frame(centre=self.CENTRE, spot=spot,
                                                 spot_radius=24.0))
                self.assertAlmostEqual(x, base_x, delta=0.3)
                self.assertAlmostEqual(y, base_y, delta=0.3)

    def test_distant_green_moves_neither_target_nor_spot(self):
        cx, cy = self.CENTRE
        spot = (cx + 8.0, cy - 6.0)
        clean = ring_frame(centre=self.CENTRE, spot=spot)
        expected_spot = green_centroid(clean)
        base_x, base_y, _ = self.target(clean)
        # In the dark surround, and one touching the ring from outside.
        for distractor in (((520.0, 120.0), 18.0), ((cx - 150.0, cy - 10.0), 20.0)):
            with self.subTest(distractor=distractor):
                x, y, features = self.target(ring_frame(
                    centre=self.CENTRE, spot=spot, distractors=[distractor]))
                self.assertAlmostEqual(x, base_x, delta=0.3)
                self.assertAlmostEqual(y, base_y, delta=0.3)
                self.assertTrue(features.measured, features.reason)
                self.assertAlmostEqual(features.spot[0], expected_spot[0], delta=0.5)
                self.assertAlmostEqual(features.spot[1], expected_spot[1], delta=0.5)

    def test_the_unstable_inner_receiver_face_does_not_move_the_target(self):
        base_x, base_y, _ = self.target(ring_frame(centre=self.CENTRE))
        for shift in ((10.0, -8.0), (-12.0, 6.0)):
            with self.subTest(shift=shift):
                face = (self.CENTRE[0] + shift[0], self.CENTRE[1] + shift[1])
                x, y, _ = self.target(ring_frame(centre=self.CENTRE, face_centre=face))
                self.assertAlmostEqual(x, base_x, delta=0.1)
                self.assertAlmostEqual(y, base_y, delta=0.1)

    def test_the_analyzer_target_does_not_follow_a_spot_sweeping_across_frames(self):
        from laser_features import FeatureAnalyzer
        cfg = ring_cfg()
        analyzer = FeatureAnalyzer(cfg)
        cx, cy = self.CENTRE
        targets = []
        for step in range(12):
            spot = (cx - 60.0 + 10.0 * step, cy + 40.0 - 7.0 * step)
            features = analyzer.measure(ring_frame(centre=self.CENTRE, spot=spot))
            if features.intersection is not None:
                targets.append(features.intersection)
        self.assertGreaterEqual(len(targets), 12 - int(cfg["ring_lock_frames"]) + 1)
        xs, ys = [t[0] for t in targets], [t[1] for t in targets]
        self.assertLess(max(xs) - min(xs), 0.2)
        self.assertLess(max(ys) - min(ys), 0.2)


# --------------------------------------------------------------------------
# Cycle D - missing / partial / implausible rings fail closed, with a reason.
# --------------------------------------------------------------------------
def square_frame(centre=(300.0, 290.0), side=250.0, spot=None):
    """A bright square catcher stand-in: right size, wrong shape."""
    yy, xx = np.mgrid[0:640, 0:640].astype(np.float64)
    frame = np.full((640, 640, 3), 6, dtype=np.uint8)
    frame[(np.abs(xx - centre[0]) <= side / 2) & (np.abs(yy - centre[1]) <= side / 2)] = FACE
    if spot is not None:
        frame[(xx - spot[0]) ** 2 + (yy - spot[1]) ** 2 <= 22.0 ** 2] = GREEN
    return frame


# Just below the configured axis floor, yet above the area gate, so it must be
# refused specifically as ring_implausible. Derived from the gate so it keeps
# meaning "too small" if the floor is re-measured.
_FLOOR = DEFAULT_CONFIG["ring_min_axis_px"]
TOO_SMALL_AXES = (_FLOOR - 10.0, _FLOOR - 2.0)


class TestRingFailsClosed(unittest.TestCase):
    CASES = (
        # (name, frame factory, cfg overrides, expected reason or None for "any ring_*")
        ("no_ring", lambda: ring_frame(ring=False, spot=(300.0, 290.0)), {}, "ring_not_found"),
        ("clipped_by_roi", lambda: ring_frame(centre=(545.0, 290.0), spot=(545.0, 290.0)),
         {}, "ring_partial"),
        ("too_small", lambda: ring_frame(axes=TOO_SMALL_AXES, spot=(300.0, 290.0)),
         {}, "ring_implausible"),
        ("too_elongated", lambda: ring_frame(axes=(190.0, 300.0), angle_deg=0.0,
                                             spot=(300.0, 290.0)), {}, "ring_implausible"),
        ("too_large", lambda: ring_frame(centre=(320.0, 320.0), axes=(330.0, 340.0),
                                         spot=(320.0, 320.0)),
         {"roi": [0, 0, 640, 640], "ring_max_axis_px": 320.0}, "ring_implausible"),
        ("not_an_ellipse", lambda: square_frame(spot=(300.0, 290.0)), {}, "ring_poor_fit"),
    )

    def assert_fail_closed(self, features, expected):
        self.assertFalse(features.measured)
        self.assertIsNone(features.intersection)
        self.assertIsNone(features.offset_px)
        if expected is None:
            self.assertTrue(features.reason.startswith("ring_"), features.reason)
        else:
            self.assertEqual(features.reason, expected)
        reference = features.reference
        self.assertEqual(reference["source"], "silver_ring")
        self.assertIsNone(reference["ring"])
        self.assertEqual(reference["ring_reason"], features.reason)
        json.dumps(features.as_dict(), allow_nan=False)

    def test_stateless_measurement_refuses_each_bad_ring(self):
        from laser_features import FEATURE_REASONS, measure_features
        for name, make, overrides, expected in self.CASES:
            with self.subTest(case=name):
                features = measure_features(make(), ring_cfg(**overrides))
                self.assert_fail_closed(features, expected)
                self.assertIn(features.reason, FEATURE_REASONS)
                # Without a target there is no neighbourhood to vet green by,
                # so no spot is reported either.
                self.assertIsNone(features.spot)

    def test_production_analyzer_refuses_each_bad_ring_every_frame(self):
        from laser_diagnose import AlignmentTracker
        from laser_features import FeatureAnalyzer
        for name, make, overrides, expected in self.CASES:
            with self.subTest(case=name):
                cfg = ring_cfg(**overrides)
                analyzer, tracker = FeatureAnalyzer(cfg), AlignmentTracker(cfg)
                frame = make()
                for _ in range(int(cfg["ring_lock_frames"]) + 2):
                    features = analyzer.measure(frame)
                    self.assert_fail_closed(features, expected)
                    self.assertIs(features.reference["locked"], False)
                    diagnosis = tracker.update(features)
                    self.assertEqual(diagnosis.status, "undetermined")
                    self.assertEqual(diagnosis.reason, features.reason)
                    self.assertEqual(diagnosis.findings, ())

    def test_an_occluded_half_ring_is_refused(self):
        from laser_features import measure_features
        frame = ring_frame(spot=(300.0, 290.0))
        frame[:, 300:] = 6
        features = measure_features(frame, ring_cfg())
        self.assert_fail_closed(features, None)

    def test_unusable_exposure_still_wins_over_the_ring(self):
        from laser_features import FeatureAnalyzer, measure_features
        dark = np.full((640, 640, 3), 3, dtype=np.uint8)
        cfg = ring_cfg()
        self.assertEqual(measure_features(dark, cfg).reason, "exposure_underexposed")
        self.assertEqual(FeatureAnalyzer(cfg).measure(dark).reason, "exposure_underexposed")


# --------------------------------------------------------------------------
# Cycle E - bounded temporal lock: acquire, drift, jump/reacquire, reset.
# --------------------------------------------------------------------------
class TestRingLock(unittest.TestCase):
    CENTRE = (300.0, 290.0)

    def setUp(self):
        from laser_features import FeatureAnalyzer
        self.cfg = ring_cfg()
        self.lock = int(self.cfg["ring_lock_frames"])
        self.analyzer = FeatureAnalyzer(self.cfg)

    def frame(self, centre=None, axes=(250.0, 266.0), spot_offset=(6.0, -4.0), spot=True):
        centre = centre or self.CENTRE
        where = (centre[0] + spot_offset[0], centre[1] + spot_offset[1]) if spot else None
        return ring_frame(centre=centre, axes=axes, spot=where)

    def assert_acquiring(self, features, run):
        self.assertFalse(features.measured)
        self.assertEqual(features.reason, "ring_acquiring")
        self.assertIsNone(features.intersection)
        self.assertIsNone(features.offset_px)
        self.assertIs(features.reference["locked"], False)
        self.assertEqual(features.reference["lock_run"], run)
        # The candidate is still reported, as diagnostics of this frame.
        self.assertIsNotNone(features.reference["ring"])

    def assert_locked_on(self, features, centre):
        self.assertTrue(features.measured, features.reason)
        self.assertIs(features.reference["locked"], True)
        self.assertAlmostEqual(features.intersection[0], centre[0], delta=0.5)
        self.assertAlmostEqual(features.intersection[1], centre[1], delta=0.5)

    def acquire(self, centre=None):
        frame = self.frame(centre)
        for run in range(1, self.lock):
            self.assert_acquiring(self.analyzer.measure(frame), run)
        features = self.analyzer.measure(frame)
        self.assert_locked_on(features, centre or self.CENTRE)
        return features

    def test_initial_ring_needs_a_short_stable_run_before_lock(self):
        self.assertGreaterEqual(self.lock, 2)
        self.acquire()

    def test_small_drift_after_lock_updates_the_target_from_the_current_frame(self):
        self.acquire()
        step = 0.5 * float(self.cfg["ring_max_step_px"])
        for i in range(1, 7):
            centre = (self.CENTRE[0] + step * i, self.CENTRE[1] - 0.5 * step * i)
            features = self.analyzer.measure(self.frame(centre))
            # Same frame's ring, not a smoothed or lagging one.
            self.assert_locked_on(features, centre)

    def test_a_sudden_jump_is_not_published_until_reacquired(self):
        self.acquire()
        jump = float(self.cfg["ring_max_step_px"]) * 3.0 + 2.0
        moved = (self.CENTRE[0] + jump, self.CENTRE[1] + 1.0)
        for run in range(1, self.lock):
            self.assert_acquiring(self.analyzer.measure(self.frame(moved)), run)
        self.assert_locked_on(self.analyzer.measure(self.frame(moved)), moved)

    def test_a_sudden_axis_change_also_forces_reacquisition(self):
        self.acquire()
        zoom = float(self.cfg["ring_max_step_px"]) * 3.0 + 2.0
        features = self.analyzer.measure(self.frame(axes=(250.0 + zoom, 266.0 + zoom)))
        self.assert_acquiring(features, 1)

    def test_a_missing_ring_resets_the_lock_and_nothing_stale_is_replayed(self):
        self.acquire()
        gone = self.analyzer.measure(ring_frame(ring=False, spot=self.CENTRE))
        self.assertEqual(gone.reason, "ring_not_found")
        self.assertIsNone(gone.intersection)
        self.assertIs(gone.reference["locked"], False)
        self.assertEqual(gone.reference["lock_run"], 0)
        # Back at the very same place: still a fresh acquisition, not a replay.
        self.assert_acquiring(self.analyzer.measure(self.frame()), 1)

    def test_an_implausible_ring_resets_the_lock_too(self):
        self.acquire()
        bad = self.analyzer.measure(self.frame(axes=TOO_SMALL_AXES))
        self.assertEqual(bad.reason, "ring_implausible")
        self.assert_acquiring(self.analyzer.measure(self.frame()), 1)

    def test_exposure_loss_source_loss_and_reset_all_drop_the_lock(self):
        from laser_features import FeatureAnalyzer
        dark = np.full((640, 640, 3), 3, dtype=np.uint8)
        drops = {
            "underexposed": lambda analyzer: analyzer.measure(dark),
            "source_lost": lambda analyzer: analyzer.measure_source_lost(),
            "reset": lambda analyzer: analyzer.reset(),
            "no_frame": lambda analyzer: analyzer.measure(None),
        }
        for name, drop in drops.items():
            with self.subTest(drop=name):
                self.analyzer = FeatureAnalyzer(self.cfg)
                self.acquire()
                drop(self.analyzer)
                self.assert_acquiring(self.analyzer.measure(self.frame()), 1)

    def test_a_frame_without_the_laser_does_not_break_or_train_the_lock(self):
        self.acquire()
        nospot = self.analyzer.measure(self.frame(spot=False))
        self.assertEqual(nospot.reason, "no_spot")
        self.assertIs(nospot.reference["locked"], True)
        self.assert_locked_on(self.analyzer.measure(self.frame()), self.CENTRE)

    def test_a_frame_geometry_change_forces_a_fresh_acquisition(self):
        """Same ring at the same processing-frame centre, but the frame (and so
        the ROI region) changed shape: the pixels no longer mean the same thing,
        so the lock must start again rather than carry over."""
        self.acquire()
        centre = self.CENTRE
        # ring_cfg ROI is [40, 60, 560, 520]: a 560-row frame clips the region
        # to 500 rows while the ring (y 157..423) stays wholly inside it.
        shorter = ring_frame(centre=centre, size=(640, 560),
                             spot=(centre[0] + 6.0, centre[1] - 4.0))
        for run in range(1, self.lock):
            self.assert_acquiring(self.analyzer.measure(shorter), run)
        self.assert_locked_on(self.analyzer.measure(shorter), centre)
        # ...and back again is another geometry change.
        self.assert_acquiring(self.analyzer.measure(self.frame()), 1)

    def test_a_full_frame_resolution_change_with_an_identical_roi_crop_reacquires(self):
        """Shipped ROI [20,120,470,360] lies inside both 640x640 and 800x640, so
        the crop shape and origin and the ring in it are identical. The frame
        still changed: both transitions must re-run the full acquisition."""
        from laser_features import FeatureAnalyzer
        cfg = load_config(path=SHIPPED_PATH)
        lock = int(cfg["ring_lock_frames"])
        centre, axes, angle = REAIMED_RING
        spot = (centre[0] - 5.0, centre[1] + 3.0)
        small = ring_frame(centre=centre, axes=axes, angle_deg=angle, spot=spot,
                           spot_radius=8.0, size=(640, 640))
        wide = ring_frame(centre=centre, axes=axes, angle_deg=angle, spot=spot,
                          spot_radius=8.0, size=(800, 640))
        x0, y0, w, h = cfg["roi"]
        self.assertTrue(np.array_equal(small[y0:y0 + h, x0:x0 + w], wide[y0:y0 + h, x0:x0 + w]))
        analyzer = FeatureAnalyzer(cfg)
        for frame in (small, wide, small):
            for run in range(1, lock):
                features = analyzer.measure(frame)
                self.assertEqual(features.reason, "ring_acquiring", f"run {run}")
                self.assertEqual(features.reference["lock_run"], run)
                self.assertIsNone(features.intersection)
            features = analyzer.measure(frame)
            self.assertTrue(features.measured, features.reason)
            self.assertIs(features.reference["locked"], True)

    def test_the_lock_state_is_bounded(self):
        frame = self.frame()
        for _ in range(40):
            features = self.analyzer.measure(frame)
        self.assertLessEqual(features.reference["lock_run"], self.lock)
        self.assertTrue(features.measured)


# --------------------------------------------------------------------------
# Cycle F - diagnosis / API / overlay observable behaviour, shipped profile.
# --------------------------------------------------------------------------
# The published v2 contract, copied literally: nothing may be removed,
# renamed or reordered by the ring reference.
V2_CONTRACT_KEYS = (
    "version", "seq", "source", "capture_time_utc", "age_ms", "valid", "stale",
    "status", "status_text", "findings", "confidence", "spot_pixel",
    "intersection_pixel", "offset_px", "filtered_offset_px", "raw_offset_px",
    "offset_reference_px", "corrected_offset_px", "cross_a_angle_error_deg",
    "cross_b_angle_error_deg", "arms", "exposure", "diagnostics", "target_mm",
    "offset_mm", "calibration_id", "jpeg_url",
    "cross_detection", "knob_guidance",   # appended for V3 phases 1B, 1C
)
V2_DIAGNOSTIC_KEYS = (
    "reason", "frame_width", "frame_height", "stale_threshold_ms", "ema_alpha",
    "miss_streak", "detector_fps", "analysis_fps", "spot_area_px", "arms_found",
    "stable_streak", "tolerances", "arm_reference_angles_deg",
)
# Recorded outer ring (geometry_summary.json, fitEllipse order).
RECORDED_RING = ((294.003, 274.879), (250.46, 265.54), 79.15)


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def publish_locked(spot_offset=(2.0, 1.0), cfg=None, frames=None):
    """Run the production analyzer + tracker + store; return the last snapshot."""
    from laser_diagnose import AlignmentTracker
    from laser_features import FeatureAnalyzer
    from laser_state import LatestStore
    cfg = cfg or ring_cfg()
    analyzer, tracker = FeatureAnalyzer(cfg), AlignmentTracker(cfg)
    store = LatestStore(cfg, clock=FakeClock())
    frame = ring_frame(spot=(300.0 + spot_offset[0], 290.0 + spot_offset[1]))
    count = frames or int(cfg["ring_lock_frames"]) + int(cfg["stable_frames"])
    snapshot = diagnosis = features = None
    for _ in range(count):
        features = analyzer.measure(frame)
        diagnosis = tracker.update(features)
        snapshot = store.publish(features, diagnosis, 640, 640, 1000.0)
    return cfg, features, diagnosis, snapshot, store


def ellipse_points(centre, axes, angle_deg, samples=360):
    t = math.radians(angle_deg)
    s = np.linspace(0.0, 2.0 * math.pi, samples, endpoint=False)
    x = centre[0] + axes[0] / 2 * np.cos(s) * math.cos(t) - axes[1] / 2 * np.sin(s) * math.sin(t)
    y = centre[1] + axes[0] / 2 * np.cos(s) * math.sin(t) + axes[1] / 2 * np.sin(s) * math.cos(t)
    return x, y


class TestFormalRingDiagnosis(unittest.TestCase):
    def test_an_in_tolerance_spot_aligns_with_confidence_earned_from_the_ring(self):
        cfg, features, diagnosis, _, _ = publish_locked((2.0, 1.0))
        self.assertTrue(features.measured, features.reason)
        self.assertEqual(diagnosis.status, "aligned", diagnosis.reason)
        self.assertGreaterEqual(diagnosis.confidence, cfg["min_alignment_confidence"])
        self.assertAlmostEqual(diagnosis.confidence,
                               0.95 * features.reference["ring"]["quality"], delta=0.01)

    def test_an_off_target_spot_asks_only_for_mirror_a_and_b(self):
        _, features, diagnosis, _, _ = publish_locked((20.0, -15.0))
        self.assertEqual(diagnosis.status, "please_adjust")
        parts = {f.part: f.direction for f in diagnosis.findings}
        self.assertEqual(parts, {"mirror_a": "left", "mirror_b": "down"})
        # Zero formal reference: what is corrected is exactly what was measured.
        self.assertEqual(diagnosis.offset_reference_px, (0.0, 0.0))
        self.assertEqual(diagnosis.corrected_offset_px, diagnosis.raw_offset_px)

    def test_no_ring_quality_means_no_confidence_to_align_on(self):
        from dataclasses import replace
        from laser_diagnose import diagnose
        cfg, features, _, _, _ = publish_locked((2.0, 1.0))
        stripped = replace(features, reference={**features.reference, "ring": None})
        diagnosis = diagnose(stripped, cfg, stable_streak=10)
        self.assertEqual(diagnosis.status, "undetermined")
        self.assertEqual(diagnosis.reason, "low_confidence")


class TestFormalRingPublication(unittest.TestCase):
    def test_contract_is_unchanged_and_intersection_carries_the_ring_centre(self):
        from laser_state import CONTRACT_KEYS, DIAGNOSTIC_KEYS
        self.assertEqual(tuple(CONTRACT_KEYS), V2_CONTRACT_KEYS)
        for key in V2_DIAGNOSTIC_KEYS:
            self.assertIn(key, DIAGNOSTIC_KEYS)
        _, features, _, snap, _ = publish_locked((2.0, 1.0))
        self.assertEqual(list(snap), list(V2_CONTRACT_KEYS))
        self.assertTrue(snap["valid"])
        self.assertAlmostEqual(snap["intersection_pixel"]["x"], 300.0, delta=0.5)
        self.assertAlmostEqual(snap["intersection_pixel"]["y"], 290.0, delta=0.5)
        self.assertEqual(snap["offset_reference_px"], {"x": 0.0, "y": 0.0})
        self.assertEqual(snap["arms"], {})
        self.assertEqual({f["part"] for f in snap["findings"]} - {"mirror_a", "mirror_b"},
                         set())
        json.dumps(snap, allow_nan=False)

    def test_diagnostics_name_the_silver_ring_source_and_quality(self):
        _, features, _, snap, _ = publish_locked((2.0, 1.0))
        diagnostics = snap["diagnostics"]
        self.assertEqual(diagnostics["reference_mode"], "silver_ring")
        reference = diagnostics["reference"]
        self.assertEqual(reference["source"], "silver_ring")
        self.assertIs(reference["locked"], True)
        ring = reference["ring"]
        self.assertEqual(ring["centre"], snap["intersection_pixel"])
        for key in ("axes", "angle_deg", "rms_px", "coverage", "in_roi", "quality"):
            self.assertIn(key, ring)

    def test_acquiring_publishes_no_target_but_says_why(self):
        _, _, _, snap, _ = publish_locked((2.0, 1.0), frames=1)
        self.assertFalse(snap["valid"])
        self.assertEqual(snap["status"], "undetermined")
        self.assertIsNone(snap["intersection_pixel"])
        self.assertEqual(snap["diagnostics"]["reason"], "ring_acquiring")
        self.assertIs(snap["diagnostics"]["reference"]["locked"], False)
        self.assertIsNotNone(snap["diagnostics"]["reference"]["ring"])

    def test_stale_results_do_not_replay_the_ring(self):
        _, _, _, _, store = publish_locked((2.0, 1.0))
        stale = store.snapshot(now=1000.0 + 5.0)
        self.assertIsNone(stale["intersection_pixel"])
        self.assertIsNone(stale["diagnostics"]["reference"])

    def test_legacy_modes_name_their_source(self):
        from laser_state import LatestStore
        for overrides, mode in (({}, "generic_arms"),
                                ({"fixed_intersection_px": [289.51, 274.793]},
                                 "fixed_intersection")):
            with self.subTest(mode=mode):
                snap = LatestStore(load_config(overrides=overrides),
                                   clock=FakeClock()).snapshot()
                self.assertEqual(snap["diagnostics"]["reference_mode"], mode)
                self.assertIsNone(snap["diagnostics"]["reference"])

    def test_api_serves_the_ring_target(self):
        import threading
        import urllib.request
        from laser_api import make_server
        cfg = ring_cfg(api_host="127.0.0.1", api_port=0)
        _, _, _, snap, store = publish_locked((2.0, 1.0), cfg=cfg)
        server = make_server(store, cfg)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/api/laser/latest"
            with urllib.request.urlopen(url, timeout=5) as response:
                payload = json.loads(response.read())
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
        self.assertEqual(list(payload), list(V2_CONTRACT_KEYS))
        self.assertEqual(payload["intersection_pixel"], snap["intersection_pixel"])
        self.assertEqual(payload["diagnostics"]["reference"]["source"], "silver_ring")


ACTIONABLE_KEYS = ("intersection_pixel", "offset_px", "filtered_offset_px", "raw_offset_px",
                   "corrected_offset_px", "offset_mm", "target_mm")


def serve_once(store, cfg):
    import threading
    import urllib.request
    from laser_api import make_server
    server = make_server(store, cfg)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}/api/laser/latest"
        with urllib.request.urlopen(url, timeout=5) as response:
            return json.loads(response.read())
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


class TestFormalRingActionableOutput(unittest.TestCase):
    def test_off_target_findings_are_serialised_and_served_as_mirror_a_b_only(self):
        cfg = ring_cfg(api_host="127.0.0.1", api_port=0)
        _, _, diagnosis, snap, store = publish_locked((20.0, -15.0), cfg=cfg)
        self.assertEqual(snap["status"], "please_adjust")
        self.assertTrue(snap["valid"])
        parts = {f["part"]: f["direction"] for f in snap["findings"]}
        self.assertEqual(parts, {"mirror_a": "left", "mirror_b": "down"})
        self.assertAlmostEqual(snap["offset_px"]["x"], 20.0, delta=1.0)
        self.assertAlmostEqual(snap["offset_px"]["y"], -15.0, delta=1.0)
        round_trip = json.loads(json.dumps(snap, allow_nan=False))
        self.assertEqual(round_trip["findings"], snap["findings"])
        payload = serve_once(store, cfg)
        self.assertEqual(payload["findings"], snap["findings"])
        self.assertEqual(payload["status"], "please_adjust")
        self.assertEqual(payload["offset_px"], snap["offset_px"])

    def assert_not_actionable(self, snap, why):
        self.assertFalse(snap["valid"], why)
        self.assertEqual(snap["status"], "undetermined", why)
        self.assertEqual(snap["findings"], [], why)
        for key in ACTIONABLE_KEYS:
            self.assertIsNone(snap[key], f"{why}: {key}")

    def test_acquiring_stale_and_source_lost_carry_no_target_offset_or_findings(self):
        from laser_diagnose import AlignmentTracker
        from laser_features import FeatureAnalyzer
        from laser_state import LatestStore
        cfg = ring_cfg(api_host="127.0.0.1", api_port=0)
        # Acquiring, with an off-target spot in view.
        _, _, _, snap, store = publish_locked((20.0, -15.0), cfg=cfg, frames=1)
        self.assertEqual(snap["diagnostics"]["reason"], "ring_acquiring")
        self.assert_not_actionable(snap, "acquiring")
        self.assert_not_actionable(serve_once(store, cfg), "acquiring via API")
        # Stale after an off-target lock.
        _, _, _, live, store = publish_locked((20.0, -15.0), cfg=cfg)
        self.assertTrue(live["findings"])
        self.assert_not_actionable(store.snapshot(now=1000.0 + 5.0), "stale")
        # Source lost after an off-target lock.
        analyzer, tracker = FeatureAnalyzer(cfg), AlignmentTracker(cfg)
        store = LatestStore(cfg, clock=FakeClock())
        frame = ring_frame(spot=(320.0, 275.0))
        for _ in range(int(cfg["ring_lock_frames"]) + int(cfg["stable_frames"])):
            features = analyzer.measure(frame)
            store.publish(features, tracker.update(features), 640, 640, 1000.0)
        self.assertTrue(store.snapshot()["findings"])
        lost = analyzer.measure_source_lost()
        snap = store.publish(lost, tracker.update(lost), 640, 640, 1000.0)
        self.assertEqual(snap["diagnostics"]["reason"], "source_lost")
        self.assert_not_actionable(snap, "source_lost")
        self.assert_not_actionable(serve_once(store, cfg), "source_lost via API")


class TestStaleHttpEndpoint(unittest.TestCase):
    def test_stale_http_response_after_an_off_target_lock_is_not_actionable(self):
        from laser_diagnose import AlignmentTracker
        from laser_features import FeatureAnalyzer
        from laser_state import LatestStore
        cfg = ring_cfg(api_host="127.0.0.1", api_port=0)
        clock = FakeClock(1000.0)
        analyzer, tracker = FeatureAnalyzer(cfg), AlignmentTracker(cfg)
        store = LatestStore(cfg, clock=clock)
        frame = ring_frame(spot=(320.0, 275.0))
        for _ in range(int(cfg["ring_lock_frames"]) + int(cfg["stable_frames"])):
            features = analyzer.measure(frame)
            store.publish(features, tracker.update(features), 640, 640, clock.t)
        live = serve_once(store, cfg)
        self.assertTrue(live["valid"])
        self.assertTrue(live["findings"])
        clock.t += float(cfg["stale_ms"]) / 1000.0 + 4.0
        stale = serve_once(store, cfg)
        self.assertTrue(stale["stale"])
        self.assertFalse(stale["valid"])
        self.assertEqual(stale["status"], "undetermined")
        self.assertEqual(stale["findings"], [])
        for key in ACTIONABLE_KEYS:
            self.assertIsNone(stale[key], key)
        self.assertIsNone(stale["diagnostics"]["reference"])


class TestFormalRingOverlay(unittest.TestCase):
    def renderer(self, cfg):
        from laser_text_cjk import TextRenderer
        return TextRenderer(cfg)

    def ring_drawn_fraction(self, out, ring):
        x, y = ellipse_points((ring["centre"]["x"], ring["centre"]["y"]),
                              ring["axes"], ring["angle_deg"])
        hits = total = 0
        for px, py in zip(np.round(x).astype(int), np.round(y).astype(int)):
            if py < 220 or not (2 <= px < 638 and py < 638):
                continue  # keep clear of the text panel
            total += 1
            hits += int(out[py - 2:py + 3, px - 2:px + 3].any())
        return hits / max(total, 1)

    def test_the_active_ring_is_drawn_and_named(self):
        from laser_overlay import draw_overlay, reference_target_line
        cfg = ring_cfg(overlay_font_required=False)
        _, _, _, snap, _ = publish_locked((2.0, 1.0), cfg=cfg)
        line = reference_target_line(snap)
        self.assertIn("silver_ring", line)
        self.assertIn("LOCK", line)
        self.assertIn(f"{snap['intersection_pixel']['x']:.1f}", line)
        out = draw_overlay(np.zeros((640, 640, 3), np.uint8), snap, [], cfg,
                           self.renderer(cfg))
        ring = snap["diagnostics"]["reference"]["ring"]
        self.assertGreater(self.ring_drawn_fraction(out, ring), 0.9)

    def test_acquiring_is_shown_as_acquiring_and_no_target_marker(self):
        from laser_overlay import reference_target_line
        cfg = ring_cfg(overlay_font_required=False)
        _, _, _, snap, _ = publish_locked((2.0, 1.0), cfg=cfg, frames=1)
        line = reference_target_line(snap)
        self.assertIn("ACQ", line)
        self.assertNotIn("LOCK", line)

    def test_legacy_modes_are_named_on_the_frame(self):
        from laser_overlay import reference_target_line
        from laser_state import LatestStore
        snap = LatestStore(load_config(overrides={"fixed_intersection_px": [289.51, 274.793]}),
                           clock=FakeClock()).snapshot()
        self.assertIn("fixed_intersection", reference_target_line(snap))


class TestShippedProfileAcceptsBothRecordedViews(unittest.TestCase):
    """Regression for the post-acceptance blocker: the camera moved.

    Independent geometry of /tmp/pi5-dynamic-ring-current-view.mp4 (588 frames):
    outer centre median (348.019, 361.595), axes median 177.46 x 189.49, angle
    ~85 deg. The shipped 180 px axis floor refused all 98 samples as
    ring_implausible. Both views must be measured with the shipped config; the
    shipped ROI clips the current ring's right edge, as it does live.
    """
    VIEWS = {
        "old_view_2026-12-16T00:55Z": ((294.003, 274.879), (250.46, 265.54), 79.15),
        "current_view": ((348.019, 361.595), (177.46, 189.49), 85.06),
    }

    def test_shipped_config_measures_each_recorded_view_geometry(self):
        from laser_features import FeatureAnalyzer, measure_features
        cfg = load_config(path=SHIPPED_PATH)
        for name, (centre, axes, angle) in self.VIEWS.items():
            with self.subTest(view=name):
                frame = ring_frame(centre=centre, axes=axes, angle_deg=angle,
                                   spot=(centre[0] - 3.0, centre[1] + 2.0),
                                   spot_radius=18.0)
                stateless = measure_features(frame, cfg)
                self.assertTrue(stateless.measured, stateless.reason)
                features = locked(FeatureAnalyzer(cfg), frame, cfg)
                self.assertTrue(features.measured, features.reason)
                self.assertIs(features.reference["locked"], True)
                self.assertAlmostEqual(features.intersection[0], centre[0], delta=0.5)
                self.assertAlmostEqual(features.intersection[1], centre[1], delta=0.5)
                ring = features.reference["ring"]
                self.assertAlmostEqual(min(ring["axes"]), min(axes), delta=2.5)
                self.assertAlmostEqual(max(ring["axes"]), max(axes), delta=2.5)


class TestShippedSilverRingProfile(unittest.TestCase):
    def shipped(self):
        with open(SHIPPED_PATH, "r", encoding="utf-8") as handle:
            return json.load(handle)

    def test_shipped_profile_selects_the_dynamic_silver_ring(self):
        data = self.shipped()
        self.assertEqual(data["reference_mode"], "silver_ring")
        self.assertIsNone(data["fixed_intersection_px"])
        # 2026-12-18 dwell calibration: the edge-band ring centre reads ~1.8 px
        # below the true centre in this camera view (y only).
        self.assertEqual([float(v) for v in data["offset_reference_px"]], [-0.9, -3.2])
        self.assertIs(data["adjustable_crosses"], False)
        self.assertEqual(data["spot_color_mode"], "green_excess")
        cfg = load_config(path=SHIPPED_PATH)
        self.assertEqual(cfg["reference_mode"], "silver_ring")

    def test_shipped_roi_contains_the_whole_recorded_outer_ring(self):
        x0, y0, w, h = self.shipped()["roi"]
        x, y = ellipse_points(*RECORDED_RING)
        self.assertTrue(np.all((x >= x0) & (x <= x0 + w - 1)))
        self.assertTrue(np.all((y >= y0) & (y <= y0 + h - 1)))

    def test_shipped_roi_contains_both_recorded_outer_rings_after_camera_move(self):
        """The dynamic reference must not start with either observed ring clipped.

        Current-view evidence: /tmp/pi5-dynamic-ring-current-view.mp4,
        outer centre (348.019, 361.595), axes 177.46 x 189.49, angle 85.06.
        The previous [25,140,405,320] ROI ended at x=429 and clipped that ring.
        """
        x0, y0, w, h = self.shipped()["roi"]
        for name, geometry in TestShippedProfileAcceptsBothRecordedViews.VIEWS.items():
            with self.subTest(view=name):
                centre, axes, angle = geometry
                x, y = ellipse_points(centre, axes, angle)
                self.assertTrue(np.all((x >= x0) & (x <= x0 + w - 1)),
                                f"{name} clipped horizontally by shipped ROI")
                self.assertTrue(np.all((y >= y0) & (y <= y0 + h - 1)),
                                f"{name} clipped vertically by shipped ROI")


# --------------------------------------------------------------------------
# Cycle G - the re-aimed IMX708 Wide view: glass haze touching the ring.
# --------------------------------------------------------------------------
# /tmp/pi5-current-webrtc-calibration/imx708-reaimed/cam.mp4 (594 frames):
# exposure dark 0 / bright 250, so the 0.24 cut is gray 60. Reflections on the
# monitor glass above-left of the catcher read gray 61-70 (median 65) and touch
# the ring, so at that cut ring + haze are ONE external contour (fit
# ~211 x 327, ratio 0.64) and every sample was refused as ring_implausible.
# The ring itself reads 150+; at cuts 0.30-0.39 the outer fit is clean:
# centre (326.305, 350.25), axes 161.56 x 170.83, angle 82.3, RMS ~0.46 px.
REAIMED_RING = ((326.305, 350.25), (161.56, 170.83), 82.33)
HAZE_GRAY = 65
# Full-frame box of the recorded haze blob that merges with the ring.
HAZE_BOX = (117, 185, 360, 300)


def reaimed_frame(centre=None, haze_gray=HAZE_GRAY, spot_offset=(-5.0, 3.0)):
    centre = REAIMED_RING[0] if centre is None else centre
    _, axes, angle = REAIMED_RING
    spot = None if spot_offset is None else (centre[0] + spot_offset[0],
                                            centre[1] + spot_offset[1])
    frame = ring_frame(centre=centre, axes=axes, angle_deg=angle, spot=spot,
                       spot_radius=8.0)
    if haze_gray is not None:
        yy, xx = np.mgrid[0:640, 0:640].astype(np.float64)
        x0, y0, x1, y1 = HAZE_BOX
        haze = ((xx >= x0) & (xx <= x1) & (yy >= y0) & (yy <= y1)
                & ~_inside(xx, yy, centre, axes, angle))
        frame[haze] = haze_gray
    return frame


class TestReaimedViewGlassHaze(unittest.TestCase):
    def test_shipped_config_measures_the_reaimed_ring_through_glass_haze(self):
        from laser_features import FeatureAnalyzer, measure_features
        cfg = load_config(path=SHIPPED_PATH)
        (cx, cy), axes, _ = REAIMED_RING
        frame = reaimed_frame()
        stateless = measure_features(frame, cfg)
        self.assertTrue(stateless.measured, stateless.reason)
        features = locked(FeatureAnalyzer(cfg), frame, cfg)
        self.assertTrue(features.measured, features.reason)
        self.assertIs(features.reference["locked"], True)
        # The ring centre, not the ring+haze blob and not the green spot.
        self.assertAlmostEqual(features.intersection[0], cx, delta=0.5)
        self.assertAlmostEqual(features.intersection[1], cy, delta=0.5)
        ring = features.reference["ring"]
        self.assertAlmostEqual(min(ring["axes"]), min(axes), delta=2.5)
        self.assertAlmostEqual(max(ring["axes"]), max(axes), delta=2.5)
        self.assertLess(ring["rms_px"], 1.0)
        # The edge was taken above the haze, so the haze is not in the fit.
        self.assertGreater(ring["threshold"], HAZE_GRAY)
        gx, gy = green_centroid(frame)
        self.assertAlmostEqual(features.offset_px[0], gx - cx, delta=0.6)
        self.assertAlmostEqual(features.offset_px[1], gy - cy, delta=0.6)

    def test_extra_cuts_are_validated(self):
        cfg = ring_cfg()
        self.assertEqual(cfg["ring_extra_rel_thresholds"], [0.30, 0.36])
        self.assertEqual(load_config(path=SHIPPED_PATH)["ring_extra_rel_thresholds"],
                         [0.30, 0.36])
        self.assertEqual(ring_cfg(ring_extra_rel_thresholds=[])["ring_extra_rel_thresholds"], [])
        bad = (
            {"ring_extra_rel_thresholds": 0.3},
            {"ring_extra_rel_thresholds": [0.36, 0.30]},           # not ascending
            {"ring_extra_rel_thresholds": [0.30, 0.30]},
            {"ring_extra_rel_thresholds": [0.20]},                 # not above the base cut
            {"ring_extra_rel_thresholds": [0.30, 1.0]},
            {"ring_extra_rel_thresholds": [float("nan")]},
            {"ring_extra_rel_thresholds": [True]},
            {"ring_extra_rel_thresholds": ["0.3"]},
            {"ring_extra_rel_thresholds": [0.3, 0.4, 0.5, 0.6, 0.7]},  # bounded cost
        )
        for override in bad:
            with self.subTest(override=override), self.assertRaises(ValueError):
                ring_cfg(**override)

    # ---- guards: the extra cuts must not open any fail-closed path ----
    def test_haze_brighter_than_every_cut_still_fails_closed(self):
        # No gray cut separates ring and haze. The edge-band fallback may
        # still see the ring's own edges; the invariant is unchanged: every
        # frame is either nonactionable or targets the TRUE outer centre.
        from laser_features import FeatureAnalyzer
        cfg = load_config(path=SHIPPED_PATH)
        for haze in (100, 120, 140, 170):
            analyzer = FeatureAnalyzer(cfg)
            for index in range(int(cfg["ring_lock_frames"]) + 2):
                with self.subTest(haze=haze, frame=index):
                    features = analyzer.measure(reaimed_frame(haze_gray=haze))
                    if features.intersection is None:
                        self.assertFalse(features.measured)
                        self.assertIsNone(features.offset_px)
                        self.assertTrue(features.reason.startswith("ring_"), features.reason)
                    else:
                        self.assertAlmostEqual(features.intersection[0], REAIMED_RING[0][0],
                                               delta=0.5)
                        self.assertAlmostEqual(features.intersection[1], REAIMED_RING[0][1],
                                               delta=0.5)
                    ring = features.reference["ring"]
                    if ring is not None:
                        self.assertAlmostEqual(ring["centre"]["x"], REAIMED_RING[0][0], delta=0.5)
                        self.assertAlmostEqual(ring["centre"]["y"], REAIMED_RING[0][1], delta=0.5)

    def test_a_reaimed_ring_cropped_by_the_roi_fails_closed_at_every_cut(self):
        from laser_features import FeatureAnalyzer, measure_features
        cfg = load_config(path=SHIPPED_PATH)
        # Shipped ROI ends at x=489; centre 450 puts ~40% of the ring outside.
        # Without haze the crop is named; with it the base cut still sees the
        # merged blob, so any ring_* refusal is acceptable - never a target.
        for haze, expected in ((HAZE_GRAY, None), (None, "ring_partial")):
            with self.subTest(haze=haze):
                frame = reaimed_frame(centre=(450.0, 350.25), haze_gray=haze)
                analyzer = FeatureAnalyzer(cfg)
                for features in [measure_features(frame, cfg)] + [
                        analyzer.measure(frame)
                        for _ in range(int(cfg["ring_lock_frames"]) + 2)]:
                    self.assertFalse(features.measured)
                    self.assertIsNone(features.intersection)
                    self.assertIsNone(features.offset_px)
                    self.assertTrue(features.reason.startswith("ring_"), features.reason)
                    if expected is not None:
                        self.assertEqual(features.reason, expected)


# --------------------------------------------------------------------------
# Cycle G2 - several cuts must still mean ONE outer ring.
# --------------------------------------------------------------------------
# Shipped cuts are 0.24 / 0.30 / 0.36 of (bright - dark). With dark 6 and a
# 220-240 face that is gray ~57-62 / ~70-76 / ~83-90. A ring darker than the
# 0.30 cut is visible only at 0.24; anything brighter survives the higher cuts.
DIM_RING = (70, 70, 70)


def _bumpy_inside(xx, yy, centre, axes, angle_deg, lobes=12, amplitude=0.012):
    """Filled ellipse with a slightly scalloped edge: still passes the RMS
    gate, but fits worse than a clean ellipse would."""
    t = math.radians(angle_deg)
    dx, dy = xx - centre[0], yy - centre[1]
    u = dx * math.cos(t) + dy * math.sin(t)
    v = -dx * math.sin(t) + dy * math.cos(t)
    phi = np.arctan2(v / axes[1], u / axes[0])
    scale = 1.0 + amplitude * np.sin(lobes * phi)
    return (u / (axes[0] / 2.0 * scale)) ** 2 + (v / (axes[1] / 2.0 * scale)) ** 2 <= 1.0


def displaced_face_frame(centre=(300.0, 290.0), axes=(250.0, 266.0), angle=79.0,
                         face_shift=(14.0, -9.0)):
    """Dim outer ring (seen at the base cut only) around a bright receiver face
    displaced from the ring centre (alone at the higher cuts, cleaner edge)."""
    yy, xx = np.mgrid[0:640, 0:640].astype(np.float64)
    frame = np.full((640, 640, 3), 6, dtype=np.uint8)
    frame[_bumpy_inside(xx, yy, centre, axes, angle)] = DIM_RING
    face = (centre[0] + face_shift[0], centre[1] + face_shift[1])
    frame[_inside(xx, yy, face, axes, angle, 0.80)] = FACE
    return frame


def competing_ellipses_frame():
    """Two disjoint admissible ellipses: a larger dim one (base cut only) and
    a smaller bright one. Neither contains the other."""
    yy, xx = np.mgrid[0:640, 0:640].astype(np.float64)
    frame = np.full((640, 640, 3), 6, dtype=np.uint8)
    frame[_inside(xx, yy, (175.0, 290.0), (182.0, 192.0), 80.0)] = DIM_RING
    frame[_inside(xx, yy, (440.0, 290.0), (166.0, 176.0), 80.0)] = FACE
    return frame


def two_bright_ellipses_frame(spot=(200.0, 300.0)):
    """Two disjoint, equally bright, admissible ellipses: both survive every
    cut and the larger stays larger. Plus an off-target spot on the larger."""
    yy, xx = np.mgrid[0:640, 0:640].astype(np.float64)
    frame = np.full((640, 640, 3), 6, dtype=np.uint8)
    frame[_inside(xx, yy, (180.0, 290.0), (190.0, 200.0), 80.0)] = FACE
    frame[_inside(xx, yy, (440.0, 290.0), (160.0, 170.0), 80.0)] = FACE
    if spot is not None:
        frame[(xx - spot[0]) ** 2 + (yy - spot[1]) ** 2 <= 22.0 ** 2] = GREEN
    return frame


def run_production(frame, cfg, frames):
    """FeatureAnalyzer -> AlignmentTracker -> LatestStore, every frame."""
    from laser_diagnose import AlignmentTracker
    from laser_features import FeatureAnalyzer
    from laser_state import LatestStore
    analyzer, tracker = FeatureAnalyzer(cfg), AlignmentTracker(cfg)
    store = LatestStore(cfg, clock=FakeClock())
    out = []
    for _ in range(frames):
        features = analyzer.measure(frame)
        snap = store.publish(features, tracker.update(features), 640, 640, 1000.0)
        out.append((features, snap))
    return out


class TestSameCutCompetitors(unittest.TestCase):
    def test_two_bright_ellipses_surviving_every_cut_never_publish_a_target(self):
        cfg = ring_cfg()
        frames = int(cfg["ring_lock_frames"]) + int(cfg["stable_frames"]) + 3
        for features, snap in run_production(two_bright_ellipses_frame(), cfg, frames):
            self.assertFalse(features.measured)
            self.assertIsNone(features.intersection)
            self.assertEqual(features.reason, "ring_ambiguous")
            self.assertFalse(snap["valid"])
            self.assertEqual(snap["findings"], [])
            self.assertIsNone(snap["intersection_pixel"])
            self.assertIsNone(snap["offset_px"])

    def test_small_blobs_and_an_edge_touching_strip_do_not_make_a_ring_ambiguous(self):
        from laser_features import measure_features
        cfg = ring_cfg()
        frame = ring_frame(spot=(306.0, 286.0))
        frame[70:90, 60:580] = FACE                 # bright strip on the ROI top edge
        for x, y in ((80, 480), (520, 150), (540, 470)):
            frame[y - 12:y + 12, x - 12:x + 12] = FACE   # small bright blobs
        features = measure_features(frame, cfg)
        self.assertTrue(features.measured, features.reason)
        self.assertAlmostEqual(features.intersection[0], 300.0, delta=0.5)
        self.assertAlmostEqual(features.intersection[1], 290.0, delta=0.5)


OUTER_CENTRE = (300.0, 290.0)


def haze_hidden_ring_with_face_frame():
    """Codex re-review blocker 1: the TRUE outer ring is dim (seen at the base
    cut only) and merges there with equally dim haze, so the base cut fails;
    the higher cuts isolate only a bright receiver face displaced from the ring
    centre. An off-target seeded spot sits on the face."""
    yy, xx = np.mgrid[0:640, 0:640].astype(np.float64)
    frame = np.full((640, 640, 3), 6, dtype=np.uint8)
    frame[(xx >= 60) & (xx <= 230) & (yy >= 120) & (yy <= 460)] = DIM_RING   # haze
    frame[_inside(xx, yy, OUTER_CENTRE, (250.0, 266.0), 79.0)] = DIM_RING     # outer ring
    face = (OUTER_CENTRE[0] + 14.0, OUTER_CENTRE[1] - 9.0)
    frame[_inside(xx, yy, face, (250.0, 266.0), 79.0, 0.80)] = FACE
    spot = (face[0] + 20.0, face[1] - 15.0)
    frame[(xx - spot[0]) ** 2 + (yy - spot[1]) ** 2 <= 10.0 ** 2] = GREEN
    return frame


class TestHiddenOuterRingNeverYieldsTheFace(unittest.TestCase):
    def test_a_sole_passing_displaced_face_is_never_an_actionable_target(self):
        cfg = ring_cfg()
        frames = int(cfg["ring_lock_frames"]) + int(cfg["stable_frames"]) + 3
        for index, (features, snap) in enumerate(
                run_production(haze_hidden_ring_with_face_frame(), cfg, frames)):
            with self.subTest(frame=index):
                if features.intersection is None:
                    self.assertFalse(features.measured)
                    self.assertTrue(features.reason.startswith("ring_"), features.reason)
                    self.assertFalse(snap["valid"])
                    self.assertEqual(snap["findings"], [])
                    self.assertIsNone(snap["offset_px"])
                else:
                    # Only the true outer centre may ever be published.
                    self.assertAlmostEqual(features.intersection[0], OUTER_CENTRE[0], delta=0.5)
                    self.assertAlmostEqual(features.intersection[1], OUTER_CENTRE[1], delta=0.5)

    def test_positive_control_reaimed_haze_still_locks_on_the_true_ring(self):
        cfg = load_config(path=SHIPPED_PATH)
        frames = int(cfg["ring_lock_frames"]) + int(cfg["stable_frames"])
        results = run_production(reaimed_frame(), cfg, frames)
        features, snap = results[-1]
        self.assertTrue(features.measured, features.reason)
        self.assertTrue(snap["valid"])
        self.assertAlmostEqual(features.intersection[0], REAIMED_RING[0][0], delta=0.5)
        self.assertAlmostEqual(features.intersection[1], REAIMED_RING[0][1], delta=0.5)


# Final Codex review: a dark groove right outside a displaced face makes the
# face's NEAR exterior dark, so a near-band-only outer-edge test accepts it.
GROOVE_DARK = (30, 30, 30)
GROOVE_PX = 16.0                     # semi-axes grown by this: >= 15 px all round
GROOVE_FACE_SHIFT = (8.0, 0.0)
GROOVE_AXES = (250.0 * 0.80, 266.0 * 0.80)


def _distance_outside_face(xx, yy):
    """Brute-force Euclidean distance from each pixel to the face boundary
    (dense samples), for pixels near the face only; inf elsewhere."""
    face_c = (OUTER_CENTRE[0] + GROOVE_FACE_SHIFT[0], OUTER_CENTRE[1] + GROOVE_FACE_SHIFT[1])
    t = math.radians(79.0)
    s = np.linspace(0.0, 2.0 * math.pi, 4000, endpoint=False)
    bx = (face_c[0] + GROOVE_AXES[0] / 2 * np.cos(s) * math.cos(t)
          - GROOVE_AXES[1] / 2 * np.sin(s) * math.sin(t))
    by = (face_c[1] + GROOVE_AXES[0] / 2 * np.cos(s) * math.sin(t)
          + GROOVE_AXES[1] / 2 * np.sin(s) * math.cos(t))
    near = (_inside(xx, yy, face_c, GROOVE_AXES, 79.0, 1.25)
            & ~_inside(xx, yy, face_c, GROOVE_AXES, 79.0))
    dist = np.full(xx.shape, np.inf)
    px, py = xx[near], yy[near]
    best = np.full(px.shape, np.inf)
    for start in range(0, s.size, 500):
        d = np.hypot(px[:, None] - bx[None, start:start + 500],
                     py[:, None] - by[None, start:start + 500])
        best = np.minimum(best, d.min(axis=1))
    dist[near] = best
    return dist


def grooved_face_frame(haze=True):
    """Dim true outer rim (merged with dim haze when `haze`), a bright face at
    0.80 scale shifted 8 px right, a dark groove over the first 15 px outside
    the face (rim left on the right side: ~3 px), and an off-target seeded
    spot on the face. Without haze the base cut sees the whole outer rim."""
    yy, xx = np.mgrid[0:640, 0:640].astype(np.float64)
    frame = np.full((640, 640, 3), 6, dtype=np.uint8)
    if haze:
        frame[(xx >= 60) & (xx <= 230) & (yy >= 120) & (yy <= 460)] = DIM_RING
    outer = _inside(xx, yy, OUTER_CENTRE, (250.0, 266.0), 79.0)
    frame[outer] = DIM_RING
    face_c = (OUTER_CENTRE[0] + GROOVE_FACE_SHIFT[0], OUTER_CENTRE[1] + GROOVE_FACE_SHIFT[1])
    face = _inside(xx, yy, face_c, GROOVE_AXES, 79.0)
    grown = (GROOVE_AXES[0] + 2.0 * GROOVE_PX, GROOVE_AXES[1] + 2.0 * GROOVE_PX)
    frame[_inside(xx, yy, face_c, grown, 79.0) & outer] = GROOVE_DARK
    frame[face] = FACE
    spot = (face_c[0] + 20.0, face_c[1] - 15.0)
    frame[(xx - spot[0]) ** 2 + (yy - spot[1]) ** 2 <= 10.0 ** 2] = GREEN
    return frame


class TestDarkGrooveAroundADisplacedFace(unittest.TestCase):
    """The wrong face must never acquire or publish. Every frame either uses
    the true outer centre or is explicitly nonactionable, in the features,
    the snapshot and the HTTP payload; recovery needs a fresh acquisition."""

    def cfg(self):
        return ring_cfg(api_host="127.0.0.1", api_port=0)

    def chain(self, cfg):
        from laser_diagnose import AlignmentTracker
        from laser_features import FeatureAnalyzer
        from laser_state import LatestStore
        analyzer, tracker = FeatureAnalyzer(cfg), AlignmentTracker(cfg)
        store = LatestStore(cfg, clock=FakeClock())

        def step(frame):
            features = analyzer.measure(frame)
            snap = store.publish(features, tracker.update(features), 640, 640, 1000.0)
            return features, snap, serve_once(store, cfg)
        return step

    def assert_true_outer_or_nonactionable(self, features, snap, payload, why):
        if features.intersection is None:
            self.assertFalse(features.measured, why)
            self.assertTrue(features.reason.startswith("ring_"), f"{why}: {features.reason}")
            for view, name in ((snap, "snap"), (payload, "http")):
                self.assertFalse(view["valid"], f"{why} {name}")
                self.assertEqual(view["status"], "undetermined", f"{why} {name}")
                self.assertEqual(view["findings"], [], f"{why} {name}")
                for key in ACTIONABLE_KEYS:
                    self.assertIsNone(view[key], f"{why} {name}: {key}")
            return
        self.assertAlmostEqual(features.intersection[0], OUTER_CENTRE[0], delta=0.5, msg=why)
        self.assertAlmostEqual(features.intersection[1], OUTER_CENTRE[1], delta=0.5, msg=why)
        for view in (snap, payload):
            if view["intersection_pixel"] is not None:
                self.assertAlmostEqual(view["intersection_pixel"]["x"], OUTER_CENTRE[0],
                                       delta=0.5, msg=why)
                self.assertAlmostEqual(view["intersection_pixel"]["y"], OUTER_CENTRE[1],
                                       delta=0.5, msg=why)

    def test_fixture_groove_darkens_the_whole_near_band_outside_the_face(self):
        frame = grooved_face_frame()
        yy, xx = np.mgrid[0:640, 0:640].astype(np.float64)
        dist = _distance_outside_face(xx, yy)
        band = dist <= 15.0
        self.assertGreater(int(band.sum()), 5000)
        self.assertTrue(np.all(frame[band] == GROOVE_DARK))
        # The dim true rim survives outside the groove, thinnest on the right.
        row = frame[int(OUTER_CENTRE[1]), :, 0]
        self.assertTrue(np.any(row[420:440] == DIM_RING[0]))

    def test_fresh_grooved_face_never_acquires_or_publishes(self):
        cfg = self.cfg()
        step = self.chain(cfg)
        frame = grooved_face_frame()
        for index in range(int(cfg["ring_lock_frames"]) + int(cfg["stable_frames"]) + 3):
            features, snap, payload = step(frame)
            self.assert_true_outer_or_nonactionable(features, snap, payload, f"fresh {index}")

    def test_from_an_off_target_lock_the_face_never_publishes_and_recovery_reacquires(self):
        cfg = self.cfg()
        step = self.chain(cfg)
        clean = grooved_face_frame(haze=False)
        for _ in range(int(cfg["ring_lock_frames"]) + int(cfg["stable_frames"])):
            features, snap, payload = step(clean)
        # Positive control: without haze the base cut sees the whole outer rim.
        self.assertTrue(features.measured, features.reason)
        self.assertTrue(payload["valid"])
        self.assertTrue(payload["findings"])
        self.assertTrue({f["part"] for f in payload["findings"]} <= {"mirror_a", "mirror_b"})
        self.assertAlmostEqual(features.intersection[0], OUTER_CENTRE[0], delta=0.5)
        self.assertAlmostEqual(features.intersection[1], OUTER_CENTRE[1], delta=0.5)
        refused = False
        for index in range(int(cfg["ring_lock_frames"]) + int(cfg["stable_frames"]) + 3):
            features, snap, payload = step(grooved_face_frame())
            self.assert_true_outer_or_nonactionable(features, snap, payload, f"abnormal {index}")
            refused = refused or features.intersection is None
        if refused:
            for index in range(int(cfg["ring_lock_frames"]) - 1):
                features, snap, payload = step(clean)
                self.assertEqual(features.reason, "ring_acquiring", f"recovery {index}")
                self.assertIsNone(payload["intersection_pixel"])
                self.assertEqual(payload["findings"], [])
        for _ in range(int(cfg["stable_frames"]) + 1):
            features, snap, payload = step(clean)
        self.assertTrue(features.measured, features.reason)
        self.assertTrue(payload["valid"])
        self.assertAlmostEqual(features.intersection[0], OUTER_CENTRE[0], delta=0.5)


# --------------------------------------------------------------------------
# Outer-edge evidence: positive dark rays over a FIXED 72-ray denominator.
# --------------------------------------------------------------------------
EV_SIZE = 460
EV_CENTRE = (230.0, 230.0)
EV_RADIUS = 100.0                    # far band: max(12, 0.5 * 100) = 50 px
EV_LEVEL = 50.0


def ev_canvas(width=EV_SIZE, height=EV_SIZE, exterior=10):
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float64)
    gray = np.full((height, width), exterior, dtype=np.uint8)
    gray[np.hypot(xx - EV_CENTRE[0], yy - EV_CENTRE[1]) <= EV_RADIUS] = 200
    return gray


def ev_wedges(shape, rays, r0, r1, half_deg=1.5):
    """Mask of thin annular wedges centred on the given ray indices (ray j of
    a circle fitted at angle 0 points at 5*j degrees)."""
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float64)
    r = np.hypot(xx - EV_CENTRE[0], yy - EV_CENTRE[1])
    ang = np.degrees(np.arctan2(yy - EV_CENTRE[1], xx - EV_CENTRE[0])) % 360.0
    mask = np.zeros(shape, dtype=bool)
    for j in rays:
        diff = np.abs((ang - 5.0 * j + 180.0) % 360.0 - 180.0)
        mask |= (diff <= half_deg) & (r >= r0) & (r <= r1)
    return mask


def ev_arc(shape, start_deg, stop_deg, r0, r1):
    yy, xx = np.mgrid[0:shape[0], 0:shape[1]].astype(np.float64)
    r = np.hypot(xx - EV_CENTRE[0], yy - EV_CENTRE[1])
    ang = np.degrees(np.arctan2(yy - EV_CENTRE[1], xx - EV_CENTRE[0])) % 360.0
    return (ang >= start_deg) & (ang < stop_deg) & (r >= r0) & (r <= r1)


def ev_contour(centre=EV_CENTRE, radius=EV_RADIUS):
    s = np.linspace(0.0, 2.0 * math.pi, 720, endpoint=False)
    pts = np.stack([centre[0] + radius * np.cos(s), centre[1] + radius * np.sin(s)], axis=1)
    return np.rint(pts).astype(np.int32).reshape(-1, 1, 2)


def dark_rays(gray, green=None, level=EV_LEVEL, centre=EV_CENTRE,
              axes=(2 * EV_RADIUS, 2 * EV_RADIUS), angle=0.0):
    from laser_features import _exterior_dark_rays
    return _exterior_dark_rays(gray, green, centre[0], centre[1], axes[0], axes[1], angle, level)


class TestExteriorDarkRayEvidence(unittest.TestCase):
    def test_semantics_constants(self):
        import laser_features as lf
        self.assertEqual(lf._RING_EXTERIOR_RAYS, 72)
        self.assertEqual(lf._RING_MIN_DARK_RAYS, 36)
        self.assertEqual(lf._RING_EXTERIOR_NEAR_PX, 4.0)
        self.assertEqual(lf._RING_EXTERIOR_MIN_FAR_PX, 12.0)
        self.assertEqual(lf._RING_EXTERIOR_FAR_FRACTION, 0.5)
        # Every ray has at least this many samples, ALL of which must be known.
        self.assertEqual(lf._RING_EXTERIOR_MIN_SAMPLES, 9)

    def test_a_ray_with_fewer_than_the_minimum_samples_is_never_positive(self):
        """The 9-sample minimum is enforced, not just implied by 4..12 px: a
        shorter band (here 4..8 px, 5 samples) yields no positive ray."""
        from unittest import mock
        import laser_features as lf
        gray = ev_canvas()
        with mock.patch.object(lf, "_RING_EXTERIOR_MIN_FAR_PX", 8.0), \
                mock.patch.object(lf, "_RING_EXTERIOR_FAR_FRACTION", 0.0):
            self.assertEqual(dark_rays(gray), 0)
        with mock.patch.object(lf, "_RING_EXTERIOR_MIN_FAR_PX", 12.0), \
                mock.patch.object(lf, "_RING_EXTERIOR_FAR_FRACTION", 0.0):
            self.assertEqual(dark_rays(gray), 72)          # exactly 9 samples

    def test_fully_dark_exterior_is_72_of_72(self):
        self.assertEqual(dark_rays(ev_canvas()), 72)

    def test_all_unknown_is_zero_positive_rays(self):
        gray = ev_canvas()
        self.assertEqual(dark_rays(gray, green=np.ones(gray.shape, dtype=bool)), 0)
        # Every band sample off the image: also zero, never "no evidence = pass".
        self.assertEqual(dark_rays(gray, axes=(470.0, 470.0)), 0)

    def test_exact_minimum_one_below_and_one_above(self):
        gray = ev_canvas()
        for bright_rays, expected in ((36, 36), (37, 35), (35, 37)):
            g = gray.copy()
            g[ev_wedges(g.shape, range(bright_rays), 120.0, 130.0)] = 200
            self.assertEqual(dark_rays(g), expected, bright_rays)

    def test_gate_boundary_is_at_least_36_positive_rays(self):
        from unittest import mock
        import laser_features as lf
        cfg = ring_cfg()
        gray = ev_canvas()
        for count, reason in ((35, "ring_not_outer"), (36, None), (37, None)):
            with mock.patch.object(lf, "_exterior_dark_rays", return_value=count):
                fit, why = lf._gate_contour(ev_contour(), gray, None, None, EV_LEVEL,
                                            EV_LEVEL, (0, 0), cfg)
            self.assertEqual(why, reason, count)
            self.assertEqual(fit is None, reason is not None, count)

    def test_green_over_bright_sectors_cannot_create_positive_rays(self):
        gray = ev_canvas()
        bright = ev_wedges(gray.shape, range(40), 120.0, 130.0)
        gray[bright] = 200
        self.assertEqual(dark_rays(gray), 32)
        # Green exactly over the bright sectors: those rays become unknown,
        # and unknown is never positive. Still 32 - still refused.
        self.assertEqual(dark_rays(gray, green=ev_wedges(gray.shape, range(40), 118.0, 132.0,
                                                         half_deg=2.0)), 32)
        # Green over dark rays only removes evidence.
        self.assertEqual(dark_rays(gray, green=ev_wedges(gray.shape, range(40, 50), 110.0, 140.0,
                                                         half_deg=2.0)), 22)

    def test_gate_refusal_survives_green_masking_of_the_bright_arc(self):
        """Behavioural: a bright arc over ~220 deg of the near exterior is
        refused; green over 150 deg of that arc must not flip it to accepted
        (a known-only denominator would: 14 bright of 42 known)."""
        import laser_features as lf
        cfg = ring_cfg()
        gray = ev_canvas()
        gray[ev_arc(gray.shape, 0.0, 220.0, 106.0, 112.0)] = 200
        green = ev_arc(gray.shape, 35.0, 185.0, 104.0, 114.0)
        for mask in (None, green):
            fit, why = lf._gate_contour(ev_contour(), gray, mask, None, EV_LEVEL, EV_LEVEL,
                                        (0, 0), cfg)
            self.assertIsNone(fit)
            self.assertEqual(why, "ring_not_outer")

    def test_rays_clipped_by_the_roi_inside_the_band_are_not_positive(self):
        # Right edge at x = 364: rays within 26.3 deg of +x leave the image
        # before 0.5 * rho; 11 rays (0..25 and 335..355 deg) are clipped
        # although every in-image sample on them is dark.
        self.assertEqual(dark_rays(ev_canvas(width=365)), 61)

    def test_a_sample_equal_to_the_base_cut_is_not_dark(self):
        gray = ev_canvas(exterior=50)
        self.assertEqual(dark_rays(gray, level=50.0), 0)
        self.assertEqual(dark_rays(gray, level=49.99), 0)
        self.assertEqual(dark_rays(gray, level=50.01), 72)

    def test_rotated_ellipses_sample_their_own_exterior(self):
        yy, xx = np.mgrid[0:EV_SIZE, 0:EV_SIZE].astype(np.float64)
        axes = (170.0, 250.0)
        for angle in (0.0, 30.0, 79.0, 135.0):
            gray = np.full((EV_SIZE, EV_SIZE), 10, dtype=np.uint8)
            gray[_inside(xx, yy, EV_CENTRE, axes, angle)] = 200
            self.assertEqual(dark_rays(gray, axes=axes, angle=angle), 72, angle)
            # A bright enclosing rim 20..26 px outside (inside the band).
            rim = (_inside(xx, yy, EV_CENTRE, (axes[0] + 52, axes[1] + 52), angle)
                   & ~_inside(xx, yy, EV_CENTRE, (axes[0] + 40, axes[1] + 40), angle))
            gray[rim] = 200
            self.assertEqual(dark_rays(gray, axes=axes, angle=angle), 0, angle)

    def test_nonzero_roi_origin_samples_roi_local_pixels(self):
        import laser_features as lf
        cfg = ring_cfg()
        gray = ev_canvas()
        crop = gray[53:, 37:]
        contour = ev_contour(centre=(EV_CENTRE[0] - 37.0, EV_CENTRE[1] - 53.0))
        full, why_full = lf._gate_contour(ev_contour(), gray, None, None, EV_LEVEL, EV_LEVEL,
                                          (0, 0), cfg)
        part, why_part = lf._gate_contour(contour, crop, None, None, EV_LEVEL, EV_LEVEL,
                                          (37, 53), cfg)
        self.assertIsNone(why_full)
        self.assertIsNone(why_part)
        self.assertAlmostEqual(part.centre[0], full.centre[0], places=6)
        self.assertAlmostEqual(part.centre[1], full.centre[1], places=6)
        # And an enclosing rim in the crop is still seen at ROI-local pixels.
        yy, xx = np.mgrid[0:EV_SIZE, 0:EV_SIZE].astype(np.float64)
        r = np.hypot(xx - EV_CENTRE[0], yy - EV_CENTRE[1])
        gray[(r >= 125.0) & (r <= 130.0)] = 200
        _, why = lf._gate_contour(contour, gray[53:, 37:], None, None, EV_LEVEL, EV_LEVEL,
                                  (37, 53), cfg)
        self.assertEqual(why, "ring_not_outer")


def _fit(centre, axes, angle, rms=0.5):
    from laser_features import RingFit
    return RingFit(centre=centre, axes=axes, angle_deg=angle, rms_px=rms, coverage=1.0,
                   in_roi=1.0, support_px=800, threshold=0.0, quality=0.5)


class TestEllipseGeometryHelpers(unittest.TestCase):
    """Direct checks of the identity primitives. Circles make the radial
    excess exact: (inner radius + offset) - outer radius."""

    def test_ellipse_inside_concentric_margin_boundary(self):
        from laser_features import _ellipse_inside
        outer = _fit((300.0, 300.0), (200.0, 200.0), 0.0)
        self.assertTrue(_ellipse_inside(_fit((300.0, 300.0), (204.0, 204.0), 0.0), outer, 2.5))
        self.assertFalse(_ellipse_inside(_fit((300.0, 300.0), (206.0, 206.0), 0.0), outer, 2.5))

    def test_ellipse_inside_displaced_and_tangent(self):
        from laser_features import _ellipse_inside
        outer = _fit((300.0, 300.0), (200.0, 200.0), 0.0)
        # Internally tangent: radius 50 centred 50 px off -> max excess 0.
        self.assertTrue(_ellipse_inside(_fit((350.0, 300.0), (100.0, 100.0), 0.0), outer, 2.5))
        # 2 px further: pokes out 2 px (inside margin); 5 px: outside.
        self.assertTrue(_ellipse_inside(_fit((352.0, 300.0), (100.0, 100.0), 0.0), outer, 2.5))
        self.assertFalse(_ellipse_inside(_fit((355.0, 300.0), (100.0, 100.0), 0.0), outer, 2.5))

    def test_ellipse_inside_respects_rotation(self):
        from laser_features import _ellipse_inside
        outer = _fit((300.0, 300.0), (200.0, 260.0), 0.0)
        self.assertTrue(_ellipse_inside(_fit((300.0, 300.0), (150.0, 190.0), 30.0), outer, 2.5))
        # Same shape turned 90 deg: its long axis (125 px) now lies along the
        # outer's short one (100 px) and pokes 25 px out.
        self.assertFalse(_ellipse_inside(_fit((300.0, 300.0), (190.0, 250.0), 90.0), outer, 2.5))

    def test_same_ring_requires_boundary_agreement_not_just_sorted_axes(self):
        from laser_features import _same_ring
        a = _fit((300.0, 300.0), (160.0, 200.0), 0.0)
        self.assertTrue(_same_ring(a, _fit((300.5, 299.8), (161.0, 199.0), 1.0), 3.0))
        # Equal centre and sorted axes, turned 90 deg: boundaries differ by
        # up to 20 px. Not the same ring.
        self.assertFalse(_same_ring(a, _fit((300.0, 300.0), (160.0, 200.0), 90.0), 3.0))
        # fitEllipse may report the same ellipse with axes swapped and the
        # angle turned 90 deg: that IS the same ring.
        self.assertTrue(_same_ring(a, _fit((300.0, 300.0), (200.0, 160.0), 90.0), 3.0))


class TestRingIdentityAcrossCuts(unittest.TestCase):
    def test_a_displaced_inner_face_isolated_by_a_higher_cut_is_not_the_target(self):
        from laser_features import FeatureAnalyzer, measure_features
        cfg = ring_cfg()
        frame = displaced_face_frame()
        stateless = measure_features(frame, cfg)
        ring = stateless.reference["ring"]
        self.assertIsNotNone(ring, stateless.reason)
        # The outer ring, at its own centre and size - not the face 16.6 px away.
        self.assertAlmostEqual(ring["centre"]["x"], 300.0, delta=0.5)
        self.assertAlmostEqual(ring["centre"]["y"], 290.0, delta=0.5)
        self.assertAlmostEqual(min(ring["axes"]), 250.0, delta=2.5)
        features = locked(FeatureAnalyzer(cfg), frame, cfg)
        if features.intersection is not None:
            self.assertAlmostEqual(features.intersection[0], 300.0, delta=0.5)
            self.assertAlmostEqual(features.intersection[1], 290.0, delta=0.5)

    def test_competing_ellipses_at_different_cuts_fail_closed(self):
        from laser_features import FEATURE_REASONS, FeatureAnalyzer, measure_features
        cfg = ring_cfg()
        frame = competing_ellipses_frame()
        stateless = measure_features(frame, cfg)
        self.assertFalse(stateless.measured)
        self.assertIsNone(stateless.intersection)
        self.assertEqual(stateless.reason, "ring_ambiguous")
        self.assertIn("ring_ambiguous", FEATURE_REASONS)
        self.assertIsNone(stateless.reference["ring"])
        analyzer = FeatureAnalyzer(cfg)
        for _ in range(int(cfg["ring_lock_frames"]) + 2):
            features = analyzer.measure(frame)
            self.assertFalse(features.measured)
            self.assertIsNone(features.intersection)
            self.assertIsNone(features.offset_px)
            self.assertEqual(features.reason, "ring_ambiguous")
            self.assertIs(features.reference["locked"], False)

    def test_a_higher_cut_entering_the_shaded_ring_is_not_a_competitor(self):
        """Recorded 00:55Z clip, frame 792: at 0.36 the cut enters the shaded
        ring - major axis 3.8 px short, centre 0.92 px off, edge poking at most
        0.19 px outside the 0.24 fit. That is the same ring fitted worse, not a
        competing ellipse; 6/200 samples were refused as ring_ambiguous when
        nesting allowed no fit error at all."""
        from laser_features import RingFit, _outer_ring_identity

        def fit(centre, axes, angle, rms):
            return RingFit(centre=centre, axes=axes, angle_deg=angle, rms_px=rms,
                           coverage=1.0, in_roi=1.0, support_px=800, threshold=0.0,
                           quality=0.5)
        base = fit((293.98, 274.87), (250.70, 265.74), 79.4, 0.80)
        mid = fit((294.01, 274.96), (250.06, 265.19), 79.1, 0.86)
        shaded = fit((293.12, 275.19), (250.34, 261.94), 77.5, 2.12)
        ring, why = _outer_ring_identity([base, mid, shaded], 3.0, 2.5)
        self.assertIsNone(why)
        self.assertIs(ring, base)
        # The margin is the fit's own admitted edge error, not a free pass:
        # the competing ellipse 265 px away is still refused.
        far = fit((440.0, 290.0), (165.2, 175.0), 80.0, 0.27)
        self.assertEqual(_outer_ring_identity([base, far], 3.0, 2.5), (None, "ring_ambiguous"))

    def test_each_single_cut_alone_still_measures_its_own_ellipse(self):
        """Control: each fixture ellipse is an admissible ring at a single
        cut, so the refusals above come from identity, not from the gates.
        At 0.24 alone the competing frame shows BOTH disjoint ellipses, which
        is itself a same-cut competition (ring_ambiguous); at 0.36 alone only
        the bright one remains and is measured."""
        from laser_features import measure_features
        base_only = ring_cfg(ring_extra_rel_thresholds=[])
        high_only = ring_cfg(ring_rel_threshold=0.36, ring_extra_rel_thresholds=[])
        for cfg in (base_only, high_only):
            features = measure_features(displaced_face_frame(), cfg)
            self.assertIsNotNone(features.reference["ring"], features.reason)
        self.assertEqual(measure_features(competing_ellipses_frame(), base_only).reason,
                         "ring_ambiguous")
        features = measure_features(competing_ellipses_frame(), high_only)
        self.assertIsNotNone(features.reference["ring"], features.reason)


# --------------------------------------------------------------------------
# Cycle H - the re-aimed view's washed-out green return.
# --------------------------------------------------------------------------
# Same clip, once the ring locks: the ~40 px eight-petal return sits on an
# overexposed cyan-white face, so its green excess peaks at only 43-48. At the
# 40 cut, then morph_open 3, 0-8 px survive (min_spot_area_px 40): 61
# spot_area_out_of_bounds + 34 no_spot of 99. Pixels >= 25: ~180-200 px.
# BGR; green excess = G - max(B, R).
FAINT_GREEN = (200, 235, 200)    # excess 35: below the 40 cut
STRONG_GREEN = (195, 240, 190)   # excess 45: just above it, as recorded


def washed_out_frame(spot=None, core_radius=3.0, halo_radius=18.0, extra_faint=()):
    frame = reaimed_frame(spot_offset=None)
    cx, cy = REAIMED_RING[0]
    sx, sy = (cx - 5.0, cy + 3.0) if spot is None else spot
    yy, xx = np.mgrid[0:640, 0:640].astype(np.float64)
    frame[(xx - sx) ** 2 + (yy - sy) ** 2 <= halo_radius ** 2] = FAINT_GREEN
    if core_radius:
        frame[(xx - sx) ** 2 + (yy - sy) ** 2 <= core_radius ** 2] = STRONG_GREEN
    for (fx, fy), radius in extra_faint:
        frame[(xx - fx) ** 2 + (yy - fy) ** 2 <= radius ** 2] = FAINT_GREEN
    return frame, (sx, sy)


class TestReaimedWashedOutSpot(unittest.TestCase):
    def test_shipped_config_measures_a_washed_out_return_by_its_full_extent(self):
        from laser_features import FeatureAnalyzer
        cfg = load_config(path=SHIPPED_PATH)
        frame, (sx, sy) = washed_out_frame()
        features = locked(FeatureAnalyzer(cfg), frame, cfg)
        self.assertTrue(features.measured, features.reason)
        # The whole faint return, not the few strong pixels.
        self.assertGreater(features.spot_area_px, 0.8 * math.pi * 18.0 ** 2)
        self.assertAlmostEqual(features.spot[0], sx, delta=0.5)
        self.assertAlmostEqual(features.spot[1], sy, delta=0.5)
        # Target stays the ring centre.
        self.assertAlmostEqual(features.intersection[0], REAIMED_RING[0][0], delta=0.5)
        self.assertAlmostEqual(features.intersection[1], REAIMED_RING[0][1], delta=0.5)

    def test_grow_cut_is_validated_and_off_by_default(self):
        self.assertIsNone(DEFAULT_CONFIG["spot_green_grow_min"])
        self.assertEqual(load_config(path=SHIPPED_PATH)["spot_green_grow_min"], 25.0)
        for bad in (0.0, -5.0, 40.0, 55.0, float("nan"), True, "25"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ring_cfg(spot_green_grow_min=bad)

    # ---- guards ----
    def test_faint_green_without_a_strong_core_is_never_a_spot(self):
        from laser_features import FeatureAnalyzer
        cfg = load_config(path=SHIPPED_PATH)
        frame, _ = washed_out_frame(core_radius=0.0)
        features = locked(FeatureAnalyzer(cfg), frame, cfg)
        self.assertFalse(features.measured)
        self.assertIsNone(features.spot)
        self.assertIsNone(features.offset_px)
        self.assertEqual(features.reason, "no_spot")

    def test_unseeded_faint_green_near_the_target_does_not_drag_the_spot(self):
        from laser_features import measure_features
        cfg = load_config(path=SHIPPED_PATH)
        cx, cy = REAIMED_RING[0]
        clean, (sx, sy) = washed_out_frame()
        dirty, _ = washed_out_frame(extra_faint=[((cx + 30.0, cy - 30.0), 8.0)])
        a, b = measure_features(clean, cfg), measure_features(dirty, cfg)
        self.assertTrue(a.measured, a.reason)
        self.assertTrue(b.measured, b.reason)
        self.assertAlmostEqual(b.spot[0], a.spot[0], delta=0.05)
        self.assertAlmostEqual(b.spot[1], a.spot[1], delta=0.05)
        self.assertEqual(b.spot_area_px, a.spot_area_px)

    def test_a_washed_out_return_on_the_outer_edge_does_not_move_the_ring(self):
        """The spot extent is accepted down to excess 25; every accepted pixel
        must be kept out of the ring fit, not only the >= 40 ones. Green may
        only remove ring support, never define or drag the target."""
        from laser_features import measure_features
        cfg = load_config(path=SHIPPED_PATH)
        centre, axes, angle = REAIMED_RING
        base = measure_features(reaimed_frame(spot_offset=None), cfg)
        base_ring = base.reference["ring"]
        self.assertIsNotNone(base_ring, base.reason)
        ex, ey = ellipse_points(centre, axes, angle, samples=360)
        for index, inset in ((0, 0.0), (90, 0.0), (200, 0.0), (300, 8.0), (45, -8.0)):
            # On the edge, 8 px inside it, and 8 px outside it.
            dx, dy = ex[index] - centre[0], ey[index] - centre[1]
            norm = math.hypot(dx, dy)
            where = (ex[index] - inset * dx / norm, ey[index] - inset * dy / norm)
            with self.subTest(index=index, inset=inset):
                frame, _ = washed_out_frame(spot=where)
                features = measure_features(frame, cfg)
                ring = features.reference["ring"]
                self.assertIsNotNone(ring, features.reason)
                self.assertAlmostEqual(ring["centre"]["x"], base_ring["centre"]["x"], delta=0.3)
                self.assertAlmostEqual(ring["centre"]["y"], base_ring["centre"]["y"], delta=0.3)

    def test_spot_centroid_matches_an_asymmetric_numerical_oracle(self):
        """Oracle, computed here from the fixture's own excess values:
            w = max(excess - spot_green_grow_min, 0);  centre = sum(w*p) / sum(w)
        Fixture (one row block, 20 rows, corners pre-removed so morph_open is
        the identity): strong excess 55 x 6 cols | weak excess 30 x 20 cols |
        1 neutral col | weak excess 30 x 6 cols. morph_close fills the neutral
        column's interior; those pixels sit BELOW the grow cut and must weigh
        nothing - not pull the centre away with a negative weight.
        The oracle is the WEIGHTED centroid on ABSOLUTE excess, so the shipped
        local baseline and outline-circle centre are switched off here; both
        have their own tests (test_real_scene_target.py)."""
        from laser_features import measure_features
        cfg = load_config(path=SHIPPED_PATH, overrides={"spot_green_baseline": "none",
                                                        "spot_centre_method": "weighted"})
        grow = cfg["spot_green_grow_min"]
        frame = reaimed_frame(spot_offset=None)
        cx, cy = [int(round(v)) for v in REAIMED_RING[0]]
        x0, y0, y1 = cx - 16, cy - 10, cy + 9
        frame[y0:y1 + 1, x0:x0 + 6] = (180, 235, 180)              # excess 55
        frame[y0:y1 + 1, x0 + 6:x0 + 26] = (200, 230, 200)         # excess 30
        frame[y0:y1 + 1, x0 + 27:x0 + 33] = (200, 230, 200)        # excess 30
        for x in (x0, x0 + 25, x0 + 27, x0 + 32):                  # corners
            for y in (y0, y1):
                frame[y, x] = FACE
        score = frame[:, :, 1].astype(int) - np.maximum(frame[:, :, 0], frame[:, :, 2]).astype(int)
        ys, xs = np.nonzero(score >= grow)
        weights = np.clip(score[ys, xs] - grow, 0, None).astype(float)
        oracle = ((weights * xs).sum() / weights.sum(), (weights * ys).sum() / weights.sum())
        # The oracle is discriminating: neither unweighted nor strong-only agrees.
        self.assertGreater(abs(xs.mean() - oracle[0]), 3.0)
        strong = score[ys, xs] >= cfg["spot_green_excess_min"]
        self.assertGreater(abs(xs[strong].mean() - oracle[0]), 3.0)

        features = measure_features(frame, cfg)
        self.assertTrue(features.measured, features.reason)
        self.assertAlmostEqual(features.spot[0], oracle[0], delta=0.02)
        self.assertAlmostEqual(features.spot[1], oracle[1], delta=0.02)
        # The filled column counts toward the extent, not the centre.
        self.assertGreater(features.spot_area_px, float(len(xs)))

    def test_faint_green_connected_to_a_seeded_return_is_part_of_it(self):
        """The precise guarantee: a component of the >= grow mask with no
        >= 40 pixel is never used; a faint region CONNECTED to a seeded one
        (after morphology) is part of the spot, in full."""
        from laser_features import measure_features
        cfg = load_config(path=SHIPPED_PATH)
        cx, cy = REAIMED_RING[0]
        alone, (sx, sy) = washed_out_frame(halo_radius=10.0)
        base = measure_features(alone, cfg)
        self.assertTrue(base.measured, base.reason)
        tail = np.zeros(alone.shape[:2], dtype=bool)
        joined = alone.copy()
        tail[int(sy) - 3:int(sy) + 4, int(sx) + 8:int(sx) + 34] = True     # touches halo
        joined[tail] = FAINT_GREEN
        apart = alone.copy()
        apart[int(sy) - 3:int(sy) + 4, int(sx) + 16:int(sx) + 34] = FAINT_GREEN  # 6 px gap
        a, j = measure_features(apart, cfg), measure_features(joined, cfg)
        self.assertTrue(a.measured, a.reason)
        self.assertTrue(j.measured, j.reason)
        # Separated faint green changes nothing at all.
        self.assertEqual(a.spot_area_px, base.spot_area_px)
        self.assertAlmostEqual(a.spot[0], base.spot[0], delta=1e-6)
        # Connected faint green joins the spot and moves its centre toward it.
        self.assertGreater(j.spot_area_px, base.spot_area_px + 100)
        self.assertGreater(j.spot[0], base.spot[0] + 2.0)

    def test_without_the_grow_cut_the_legacy_spot_gate_is_unchanged(self):
        from laser_features import measure_features
        cfg = load_config(path=SHIPPED_PATH, overrides={"spot_green_grow_min": None})
        frame, _ = washed_out_frame()
        self.assertEqual(measure_features(frame, cfg).reason, "spot_area_out_of_bounds")


if __name__ == "__main__":
    unittest.main(verbosity=2)
