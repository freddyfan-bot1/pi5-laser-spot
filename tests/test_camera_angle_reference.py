"""RED-first tests for the camera-space arm angle reference and the confidence floor.

Why this exists
---------------
The deployed rig reported `已對準 conf=0.00`. Both halves of that are produced
by the same cause, and the pair of them is a safety contradiction: a frame that
supports no claim at all was presented as the strongest claim available.

The cause is perspective. On the recorded clip
`evidence/optical-alignment-screen-20261201/two-cycles-cam.mp4`, over the two
dwell windows that run was judged aligned in (5.6-6.6 s and 14.8-15.8 s), the
four arms were measured at camera angles nowhere near the nominal 0/45/90/135
(per-slot median, then full range over those ten samples):

    slot 0     177.7755 deg   177.752 .. 177.799
    slot 45     40.370  deg    39.110 .. 40.476
    slot 90     96.216  deg    96.181 .. 96.444
    slot 135   137.625  deg   137.584 .. 137.631

So the raw per-arm errors against nominal are about -2.22, -4.63, +6.22, +2.63
deg. Each *cross* is a rigid pair, and `_confidence` reads the disagreement
inside a pair as measurement error: cross A's two arms differ by 8.4 deg, which
drives the agreement term - and therefore the whole confidence - to exactly
zero. Meanwhile the *mean* of a pair happened to land near zero (+2.00 for A,
-1.00 for B, inside the 2.5 deg tolerance), so no finding was raised and the
status climbed to 已對準 anyway.

Those four angles are kept here as `PREVIOUS_ANGLE_REFERENCE`: they are the
fixture the contradiction above is reproduced from, and nothing more. The
*shipped* reference is the per-slot median of the current 8 mm catcher's three
aligned-dwell observations (`tests/test_live_camera_reference.py`). These values
replace the retired large-halo camera projection rather than widening any
measurement tolerance.

Two separate contracts answer that, and neither of them weakens a threshold:

A. `arm_reference_angles_deg` - the per-slot camera angle this camera/screen
   pair reads when the rig is known to be aligned. Errors are measured against
   it instead of against the nominal. This is the same shape of fix as
   `offset_reference_px`: pixels/camera angles of one camera position, obtained
   from known-aligned dwell frames. It is **not** a physical angle, not a
   homography and not millimetres.

B. `min_alignment_confidence` - a floor. No findings but confidence under the
   floor is `undetermined` / `low_confidence`, never 調整中 and never 已對準.
   This one is a backstop, not the fix: it has to keep holding even if a future
   reference is wrong again.

`angle_tolerance_deg` is asserted unchanged at 2.5 and the confidence formula is
not loosened anywhere in here - relaxing either would be the dishonest fix both
of these exist to avoid. The raw measurement is also asserted untouched:
`FrameFeatures.lines[*].angle_deg` and `.error_deg` keep meaning exactly what
they meant, so a reader can always see what the pixels said before any
reference was applied.
"""
import importlib.util
import json
import os
import sys
import threading
import unittest
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "detector"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2  # noqa: E402
import numpy as np  # noqa: E402

import ir_synth  # noqa: E402
from laser_api import make_server  # noqa: E402
from laser_config import DEFAULT_CONFIG, load_config  # noqa: E402
from laser_diagnose import AlignmentTracker, diagnose  # noqa: E402
from laser_exposure import assess_exposure  # noqa: E402
from laser_features import (  # noqa: E402
    CROSS_A_ARMS, CROSS_B_ARMS, NOMINAL_ARM_ANGLES, FrameFeatures, LineFit,
    wrap_angle_error,
)
from laser_state import CONTRACT_KEYS, DIAGNOSTIC_KEYS, LatestStore  # noqa: E402
from laser_text_cjk import FONT_CANDIDATES, TextRenderer  # noqa: E402

SHIPPED_PATH = os.path.join(ROOT, "config", "detector.json")
W, H = 640, 360
CENTER = (320.0, 180.0)
HAVE_CJK = any(os.path.isfile(p) for p in FONT_CANDIDATES)

# Per-slot median camera angle over the live camera's three aligned-dwell
# observations, in nominal-slot order 0 / 45 / 90 / 135. The observations and
# the median itself are locked in tests/test_live_camera_reference.py.
SHIPPED_ANGLE_REFERENCE = [16.081, 39.240, 90.579, 134.274]
# The camera-space offset reference shipped alongside it; used together.
SHIPPED_OFFSET_REFERENCE = [12.624, -3.626]
# The earlier clip-dwell selection, kept only as the fixture that reproduces
# the `已對準 conf=0.00` contradiction below. Camera pixels of one camera
# position either way: replacing it says nothing about the camera having moved.
PREVIOUS_ANGLE_REFERENCE = [177.7755, 40.370, 96.216, 137.625]
PREVIOUS_OFFSET_REFERENCE = [6.65, 24.10]
# Shipped floor. Low enough that the clip's honest dwell samples (conf ~0.28 to
# ~0.50, capped by arm support) still pass, high enough that the conf~0.0
# samples that produced `已對準 conf=0.00` cannot.
SHIPPED_MIN_CONFIDENCE = 0.20

# The raw per-slot errors against nominal that the reference leaves untouched.
RAW_NOMINAL_ERRORS = {
    0.0: wrap_angle_error(SHIPPED_ANGLE_REFERENCE[0], 0.0),
    45.0: wrap_angle_error(SHIPPED_ANGLE_REFERENCE[1], 45.0),
    90.0: wrap_angle_error(SHIPPED_ANGLE_REFERENCE[2], 90.0),
    135.0: wrap_angle_error(SHIPPED_ANGLE_REFERENCE[3], 135.0),
}


def read(rel):
    with open(os.path.join(ROOT, rel), "r", encoding="utf-8") as handle:
        return handle.read()


def shipped_json():
    return json.loads(read("config/detector.json"))


def cfg(**overrides):
    base = {"roi": None}
    base.update(overrides)
    return load_config(overrides=base)


def ref_cfg(**overrides):
    """The shipped camera-reference pair: offset reference plus angle reference."""
    base = {
        "arm_reference_angles_deg": list(SHIPPED_ANGLE_REFERENCE),
        "offset_reference_px": list(SHIPPED_OFFSET_REFERENCE),
    }
    base.update(overrides)
    return cfg(**base)


def features_with_arm_angles(angles, offset=(0.0, 0.0), support=900):
    """Hand-built measured features whose raw arm angles are exactly `angles`.

    `angles` maps nominal slot -> raw measured camera angle. `error_deg` is
    derived from the nominal exactly as `measure_features` derives it, so these
    fixtures carry the same raw contract the pixel paths produce; only the
    angles are posed, which rendering cannot do to 0.001 deg.
    """
    exposure = assess_exposure(ir_synth.render_screen(), cfg())
    lines = {}
    for nominal in NOMINAL_ARM_ANGLES:
        angle = float(angles[nominal]) % 180.0
        lines[nominal] = LineFit(
            nominal_deg=float(nominal), angle_deg=angle,
            error_deg=wrap_angle_error(angle, nominal),
            rho=0.0, theta_deg=(angle + 90.0) % 180.0, support_px=support,
        )

    def cross_mean(arms):
        return float(sum(lines[arm].error_deg for arm in arms) / len(arms))

    return FrameFeatures(
        exposure=exposure,
        spot=(CENTER[0] + offset[0], CENTER[1] + offset[1]),
        spot_area_px=380.0,
        intersection=CENTER,
        lines=lines,
        # Raw, against nominal: what FrameFeatures has always reported.
        cross_a_error_deg=cross_mean(CROSS_A_ARMS),
        cross_b_error_deg=cross_mean(CROSS_B_ARMS),
        offset_px=(float(offset[0]), float(offset[1])),
        measured=True,
        reason=None,
    )


def features_at_reference(angle_reference, offset_reference,
                          rotate_a=0.0, rotate_b=0.0, offset=None, support=900):
    """A frame whose arms sit on `angle_reference`, plus the posed rotation."""
    angles = {
        0.0: angle_reference[0] + rotate_a,
        90.0: angle_reference[2] + rotate_a,
        45.0: angle_reference[1] + rotate_b,
        135.0: angle_reference[3] + rotate_b,
    }
    return features_with_arm_angles(
        angles,
        offset=tuple(offset_reference) if offset is None else offset,
        support=support)


def shipped_like_features(rotate_a=0.0, rotate_b=0.0, offset=None, support=900):
    """A frame of the deployed rig: arms at the camera reference, plus rotation."""
    return features_at_reference(SHIPPED_ANGLE_REFERENCE, SHIPPED_OFFSET_REFERENCE,
                                 rotate_a=rotate_a, rotate_b=rotate_b,
                                 offset=offset, support=support)


def weak_shipped_reference_features(offset=None, support=900):
    """Pair means match the shipped reference while each rigid pair disagrees."""
    angles = {
        0.0: SHIPPED_ANGLE_REFERENCE[0] + 8.0,
        90.0: SHIPPED_ANGLE_REFERENCE[2] - 8.0,
        45.0: SHIPPED_ANGLE_REFERENCE[1] + 8.0,
        135.0: SHIPPED_ANGLE_REFERENCE[3] - 8.0,
    }
    return features_with_arm_angles(
        angles,
        offset=tuple(SHIPPED_OFFSET_REFERENCE) if offset is None else offset,
        support=support)


def previous_dwell_features(rotate_a=0.0, rotate_b=0.0, offset=None, support=900):
    """A frame of the earlier clip dwell, the one that produced conf=0.00."""
    return features_at_reference(PREVIOUS_ANGLE_REFERENCE, PREVIOUS_OFFSET_REFERENCE,
                                 rotate_a=rotate_a, rotate_b=rotate_b,
                                 offset=offset, support=support)


def nominal_features(cross_a=0.0, cross_b=0.0, offset=(0.0, 0.0), support=900):
    """A synthetic-contract frame: arms on the nominal 0/45/90/135, plus rotation."""
    return features_with_arm_angles(
        {0.0: cross_a, 90.0: 90.0 + cross_a, 45.0: 45.0 + cross_b, 135.0: 135.0 + cross_b},
        offset=offset, support=support)


def unmeasured_features(reason="arms_incomplete"):
    exposure = assess_exposure(ir_synth.render_screen(), cfg())
    return FrameFeatures(
        exposure=exposure, spot=None, spot_area_px=None, intersection=None,
        lines={}, cross_a_error_deg=None, cross_b_error_deg=None, offset_px=None,
        measured=False, reason=reason,
    )


def parts_of(diag):
    return {finding.part: finding.direction for finding in diag.findings}


def store_for(configuration, features, streak=9):
    clock = lambda: 1000.0  # noqa: E731 - the store only needs a fixed source
    store = LatestStore(configuration, clock=clock)
    diagnosis = diagnose(features, configuration, stable_streak=streak)
    store.publish(features, diagnosis, W, H, clock(), b"x")
    return store


def smoke_module(name):
    spec = importlib.util.spec_from_file_location(
        name, os.path.join(ROOT, "bin", "offline_smoke.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ------------------------------------------------ 0. the bug being fixed


class TestTheProductionContradiction(unittest.TestCase):
    """What the deployed overlay showed, reproduced from the angles of the day.

    The fixture here is `PREVIOUS_ANGLE_REFERENCE`, the earlier clip dwell, not
    the shipped live-camera one: this class documents the bug those frames
    produced, and must keep reproducing it whatever the shipped reference is.
    """

    def previous_cfg(self, **overrides):
        """The earlier dwell measured against *its own* reference."""
        base = {
            "arm_reference_angles_deg": list(PREVIOUS_ANGLE_REFERENCE),
            "offset_reference_px": list(PREVIOUS_OFFSET_REFERENCE),
        }
        base.update(overrides)
        return cfg(**base)

    def test_the_two_arms_of_each_cross_disagree_against_the_nominal(self):
        """The actual defect: not the size of either raw error, but their gap.

        Against the nominal the four dwell angles read -2.2245 / -4.630 /
        +6.216 / +2.625 deg, and some of those are individually small. What
        breaks the confidence is that the two *rigid* arms of one cross land on
        opposite sides: slot 0 at -2.2245 against slot 90 at +6.216, and slot
        45 at -4.630 against slot 135 at +2.625. Each gap exceeds the
        agreement term's 2 * angle_tolerance_deg span, which is what sends the
        term - and the whole confidence - to zero.
        """
        features = previous_dwell_features()
        tolerance = DEFAULT_CONFIG["angle_tolerance_deg"]
        for arms in (CROSS_A_ARMS, CROSS_B_ARMS):
            spread = abs(features.lines[arms[0]].error_deg - features.lines[arms[1]].error_deg)
            self.assertGreater(spread, 2.0 * tolerance,
                              f"arms {arms} must disagree: spread {spread:.4f} deg")

    def test_yet_each_cross_mean_lands_inside_tolerance(self):
        """The other half of the contradiction: nothing to report, so no finding.

        A cross error is the mean of its arms, and two errors of opposite sign
        average towards zero. Both means sit inside the 2.5 deg tolerance, so
        the status was free to climb to 已對準 while the confidence stayed 0.00.
        """
        features = previous_dwell_features()
        tolerance = DEFAULT_CONFIG["angle_tolerance_deg"]
        self.assertLessEqual(abs(features.cross_a_error_deg), tolerance)
        self.assertLessEqual(abs(features.cross_b_error_deg), tolerance)
        no_floor = cfg(offset_reference_px=list(PREVIOUS_OFFSET_REFERENCE),
                       min_alignment_confidence=0.0)
        self.assertEqual(diagnose(features, no_floor, stable_streak=9).findings, ())

    def test_nominal_angles_report_zero_confidence_on_that_rig(self):
        configuration = cfg(offset_reference_px=list(PREVIOUS_OFFSET_REFERENCE))
        diag = diagnose(previous_dwell_features(), configuration, stable_streak=9)
        self.assertEqual(diag.confidence, 0.0)

    def test_zero_confidence_can_no_longer_be_published_as_aligned(self):
        """The exact overlay string that blocked deployment: 已對準 conf=0.00."""
        configuration = cfg(offset_reference_px=list(PREVIOUS_OFFSET_REFERENCE))
        diag = diagnose(previous_dwell_features(), configuration, stable_streak=9)
        self.assertEqual(diag.confidence, 0.0)
        self.assertNotIn(diag.status, ("aligned", "adjusting"))
        self.assertEqual(diag.status, "undetermined")
        self.assertEqual(diag.reason, "low_confidence")

    def test_the_angle_reference_is_what_restores_a_real_confidence(self):
        diag = diagnose(previous_dwell_features(), self.previous_cfg(), stable_streak=9)
        self.assertEqual(diag.status, "aligned")
        self.assertGreater(diag.confidence, SHIPPED_MIN_CONFIDENCE)

    def test_the_shipped_reference_does_the_same_for_the_live_dwell(self):
        """The same contract, now against the frames actually shipped against."""
        diag = diagnose(shipped_like_features(), ref_cfg(), stable_streak=9)
        self.assertEqual(diag.status, "aligned")
        self.assertGreater(diag.confidence, SHIPPED_MIN_CONFIDENCE)


# ------------------------------------------------------- 1. config: angles


class TestArmReferenceAnglesConfig(unittest.TestCase):
    def test_the_key_exists_and_defaults_to_the_nominal_angles(self):
        """Nominal keeps every synthetic fixture's existing angle contract."""
        self.assertIn("arm_reference_angles_deg", DEFAULT_CONFIG)
        self.assertEqual(list(DEFAULT_CONFIG["arm_reference_angles_deg"]),
                         [0.0, 45.0, 90.0, 135.0])
        self.assertEqual(list(DEFAULT_CONFIG["arm_reference_angles_deg"]),
                         [float(a) for a in NOMINAL_ARM_ANGLES])

    def test_fixed_shipped_profile_uses_nominal_non_adjustable_angles(self):
        data = shipped_json()
        self.assertIs(data["adjustable_crosses"], False)
        # Formal profile: the target comes from a fixed reference (now the
        # current frame's silver ring), never from runtime arm fits.
        self.assertEqual(data["reference_mode"], "silver_ring")
        self.assertEqual([float(v) for v in data["arm_reference_angles_deg"]],
                         [0.0, 45.0, 90.0, 135.0])

    def test_the_reference_is_four_finite_floats(self):
        value = load_config(overrides={"arm_reference_angles_deg": [0, 45, 90, 135]}
                            )["arm_reference_angles_deg"]
        self.assertEqual(len(value), 4)
        for component in value:
            self.assertIsInstance(component, float)

    def test_every_value_is_normalised_into_zero_to_one_eighty(self):
        """An orientation is mod 180: a line has no head or tail."""
        value = load_config(overrides={
            "arm_reference_angles_deg": [-2.146, 224.557, 96.570, -222.362],
        })["arm_reference_angles_deg"]
        for component in value:
            self.assertGreaterEqual(component, 0.0)
            self.assertLess(component, 180.0)
        self.assertAlmostEqual(value[0], 177.854, places=6)
        self.assertAlmostEqual(value[1], 44.557, places=6)
        self.assertAlmostEqual(value[3], 137.638, places=6)

    def test_a_full_turn_normalises_back_onto_the_nominal(self):
        value = load_config(overrides={
            "arm_reference_angles_deg": [180.0, 225.0, 270.0, 315.0],
        })["arm_reference_angles_deg"]
        self.assertEqual([round(v, 6) for v in value], [0.0, 45.0, 90.0, 135.0])

    def test_a_wrong_length_reference_is_refused_at_load_time(self):
        for bad in ([], [0.0], [0.0, 45.0], [0.0, 45.0, 90.0],
                    [0.0, 45.0, 90.0, 135.0, 180.0]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                load_config(overrides={"arm_reference_angles_deg": bad})

    def test_a_malformed_reference_is_refused_at_load_time(self):
        for bad in ("0,45,90,135", 45.0, None, {}, ["a", "b", "c", "d"],
                    [0.0, 45.0, None, 135.0]):
            with self.assertRaises((ValueError, TypeError), msg=repr(bad)):
                load_config(overrides={"arm_reference_angles_deg": bad})

    def test_a_non_finite_reference_is_refused(self):
        nan, inf = float("nan"), float("inf")
        for bad in ([nan, 45.0, 90.0, 135.0], [0.0, inf, 90.0, 135.0],
                    [0.0, 45.0, -inf, 135.0], [nan, nan, nan, nan]):
            # A NaN reference would make every corrected error NaN, which
            # compares false against the tolerance: an unmeasurable rig that
            # reports itself in tolerance.
            with self.assertRaises(ValueError, msg=repr(bad)):
                load_config(overrides={"arm_reference_angles_deg": bad})

    def test_the_angle_tolerance_is_not_relaxed_to_absorb_the_perspective(self):
        for configuration in (DEFAULT_CONFIG, load_config(path=SHIPPED_PATH)):
            self.assertAlmostEqual(configuration["angle_tolerance_deg"], 2.5)
            self.assertLessEqual(configuration["offset_tolerance_px"], 6.0)  # never relaxed above 6.0; shipped profile tightened to 4.0 on 2026-12-18
            self.assertEqual(configuration["stable_frames"], 3)


# -------------------------------------------- 2. config: confidence floor


class TestMinAlignmentConfidenceConfig(unittest.TestCase):
    def test_the_key_exists_with_a_shipped_default(self):
        self.assertIn("min_alignment_confidence", DEFAULT_CONFIG)
        self.assertAlmostEqual(DEFAULT_CONFIG["min_alignment_confidence"],
                               SHIPPED_MIN_CONFIDENCE)
        self.assertAlmostEqual(load_config(path=SHIPPED_PATH)["min_alignment_confidence"],
                               SHIPPED_MIN_CONFIDENCE)

    def test_the_shipped_config_states_the_floor_explicitly(self):
        self.assertAlmostEqual(float(shipped_json()["min_alignment_confidence"]),
                               SHIPPED_MIN_CONFIDENCE)

    def test_the_floor_is_a_float(self):
        value = load_config(overrides={"min_alignment_confidence": 0})["min_alignment_confidence"]
        self.assertIsInstance(value, float)
        self.assertAlmostEqual(value, 0.0)

    def test_zero_is_accepted_as_an_explicit_no_floor(self):
        self.assertAlmostEqual(
            load_config(overrides={"min_alignment_confidence": 0.0})["min_alignment_confidence"],
            0.0)

    def test_the_confidence_cap_is_the_upper_bound(self):
        """A floor above the cap could never be met: nothing could ever align."""
        self.assertAlmostEqual(
            load_config(overrides={"min_alignment_confidence": 0.95})["min_alignment_confidence"],
            0.95)
        for bad in (0.96, 1.0, 1.5, -0.01, -1.0):
            with self.assertRaises(ValueError, msg=repr(bad)):
                load_config(overrides={"min_alignment_confidence": bad})

    def test_a_malformed_floor_is_refused(self):
        for bad in ("high", None, [0.2], {}):
            with self.assertRaises((ValueError, TypeError), msg=repr(bad)):
                load_config(overrides={"min_alignment_confidence": bad})


# ----------------------------------------- 3. diagnose: corrected arm error


class TestCorrectedArmErrorsHelper(unittest.TestCase):
    def test_the_helper_reports_one_corrected_error_per_measured_arm(self):
        from laser_diagnose import corrected_arm_errors_deg
        errors = corrected_arm_errors_deg(shipped_like_features(), ref_cfg())
        self.assertEqual(sorted(errors), sorted(float(a) for a in NOMINAL_ARM_ANGLES))
        for nominal, error in errors.items():
            self.assertAlmostEqual(error, 0.0, places=6, msg=f"slot {nominal}")

    def test_a_nominal_reference_reproduces_the_raw_errors_exactly(self):
        from laser_diagnose import corrected_arm_errors_deg
        features = shipped_like_features()
        errors = corrected_arm_errors_deg(features, cfg())
        for nominal, fit in features.lines.items():
            self.assertAlmostEqual(errors[nominal], fit.error_deg, places=9)

    def test_a_cfg_without_the_key_falls_back_to_the_nominal(self):
        """Hand-built cfg dicts in tests must behave like the old code."""
        from laser_diagnose import corrected_arm_errors_deg
        features = shipped_like_features()
        errors = corrected_arm_errors_deg(features, {"angle_tolerance_deg": 2.5})
        for nominal, fit in features.lines.items():
            self.assertAlmostEqual(errors[nominal], fit.error_deg, places=9)

    def test_a_rotation_shows_up_on_every_arm_of_the_rotated_cross(self):
        from laser_diagnose import corrected_arm_errors_deg
        errors = corrected_arm_errors_deg(shipped_like_features(rotate_a=5.0), ref_cfg())
        self.assertAlmostEqual(errors[0.0], 5.0, places=6)
        self.assertAlmostEqual(errors[90.0], 5.0, places=6)
        self.assertAlmostEqual(errors[45.0], 0.0, places=6)
        self.assertAlmostEqual(errors[135.0], 0.0, places=6)

    def test_the_helper_reports_only_the_arms_that_were_measured(self):
        from laser_diagnose import corrected_arm_errors_deg
        features = shipped_like_features()
        partial = FrameFeatures(
            exposure=features.exposure, spot=features.spot,
            spot_area_px=features.spot_area_px, intersection=features.intersection,
            lines={0.0: features.lines[0.0], 45.0: features.lines[45.0]},
            cross_a_error_deg=None, cross_b_error_deg=None, offset_px=None,
            measured=False, reason="arms_incomplete")
        self.assertEqual(sorted(corrected_arm_errors_deg(partial, ref_cfg())), [0.0, 45.0])

    def test_the_cross_helper_averages_each_rigid_pair(self):
        from laser_diagnose import corrected_cross_errors_deg
        cross_a, cross_b = corrected_cross_errors_deg(
            shipped_like_features(rotate_a=5.0, rotate_b=-3.0), ref_cfg())
        self.assertAlmostEqual(cross_a, 5.0, places=6)
        self.assertAlmostEqual(cross_b, -3.0, places=6)

    def test_the_cross_helper_reports_none_for_a_pair_with_no_arms(self):
        from laser_diagnose import corrected_cross_errors_deg
        cross_a, cross_b = corrected_cross_errors_deg(unmeasured_features(), ref_cfg())
        self.assertIsNone(cross_a)
        self.assertIsNone(cross_b)


class TestRawMeasurementIsUntouched(unittest.TestCase):
    def test_frame_features_keeps_the_raw_angle_and_the_nominal_error(self):
        features = shipped_like_features()
        for nominal, expected in RAW_NOMINAL_ERRORS.items():
            self.assertAlmostEqual(features.lines[nominal].angle_deg,
                                   SHIPPED_ANGLE_REFERENCE[list(NOMINAL_ARM_ANGLES).index(nominal)],
                                   places=6)
            self.assertAlmostEqual(features.lines[nominal].error_deg, expected, places=6)

    def test_diagnose_does_not_mutate_the_measured_arms(self):
        features = shipped_like_features()
        before = {k: (v.angle_deg, v.error_deg) for k, v in features.lines.items()}
        diagnose(features, ref_cfg(), stable_streak=9)
        after = {k: (v.angle_deg, v.error_deg) for k, v in features.lines.items()}
        self.assertEqual(before, after)

    def test_the_feature_dict_still_publishes_the_raw_nominal_error(self):
        payload = shipped_like_features().as_dict()
        self.assertAlmostEqual(payload["arms"]["0"]["angle_deg"],
                               SHIPPED_ANGLE_REFERENCE[0], places=3)
        self.assertAlmostEqual(payload["arms"]["0"]["error_deg"],
                               round(RAW_NOMINAL_ERRORS[0.0], 3), places=3)
        self.assertAlmostEqual(payload["arms"]["0"]["nominal_deg"], 0.0)

    def test_frame_features_cross_errors_stay_raw_against_nominal(self):
        """The corrected pair lives on the Diagnosis, not on the measurement."""
        features = shipped_like_features()
        self.assertAlmostEqual(
            features.cross_a_error_deg,
            (RAW_NOMINAL_ERRORS[0.0] + RAW_NOMINAL_ERRORS[90.0]) / 2.0, places=6)
        self.assertAlmostEqual(
            features.cross_b_error_deg,
            (RAW_NOMINAL_ERRORS[45.0] + RAW_NOMINAL_ERRORS[135.0]) / 2.0, places=6)


# ------------------------------------ 4. diagnose: findings and confidence


class TestDiagnoseUsesTheCorrectedAngles(unittest.TestCase):
    def test_the_dwell_angles_raise_no_cross_finding(self):
        diag = diagnose(shipped_like_features(), ref_cfg(), stable_streak=9)
        self.assertEqual(diag.findings, ())
        self.assertEqual(diag.status, "aligned")

    def test_the_corrected_cross_errors_are_carried_on_the_diagnosis(self):
        diag = diagnose(shipped_like_features(), ref_cfg(), stable_streak=9)
        self.assertAlmostEqual(diag.cross_a_angle_error_deg, 0.0, places=6)
        self.assertAlmostEqual(diag.cross_b_angle_error_deg, 0.0, places=6)

    def test_the_corrected_cross_errors_are_in_the_json(self):
        payload = diagnose(shipped_like_features(rotate_a=5.0), ref_cfg()).as_dict()
        json.dumps(payload, ensure_ascii=False)
        for key in ("cross_a_angle_error_deg", "cross_b_angle_error_deg"):
            self.assertIn(key, payload, key)
        self.assertAlmostEqual(payload["cross_a_angle_error_deg"], 5.0, places=2)
        self.assertAlmostEqual(payload["cross_b_angle_error_deg"], 0.0, places=2)

    def test_five_degrees_on_cross_a_is_reported_against_cross_a_only(self):
        diag = diagnose(shipped_like_features(rotate_a=5.0), ref_cfg())
        self.assertEqual(diag.status, "please_adjust")
        self.assertEqual(parts_of(diag), {"cross_a": "ccw"})
        self.assertAlmostEqual(diag.findings[0].magnitude, 5.0, places=6)
        self.assertEqual(diag.findings[0].unit, "deg")

    def test_five_degrees_on_cross_b_is_reported_against_cross_b_only(self):
        diag = diagnose(shipped_like_features(rotate_b=5.0), ref_cfg())
        self.assertEqual(parts_of(diag), {"cross_b": "ccw"})
        self.assertAlmostEqual(diag.findings[0].magnitude, 5.0, places=6)

    def test_a_counter_clockwise_rotation_asks_for_clockwise(self):
        diag = diagnose(shipped_like_features(rotate_a=-6.0), ref_cfg())
        self.assertEqual(parts_of(diag), {"cross_a": "cw"})
        self.assertAlmostEqual(diag.findings[0].magnitude, 6.0, places=6)

    def test_both_crosses_can_be_rotated_at_once(self):
        diag = diagnose(shipped_like_features(rotate_a=5.0, rotate_b=-7.0), ref_cfg())
        self.assertEqual(parts_of(diag), {"cross_a": "ccw", "cross_b": "cw"})

    def test_a_rotated_cross_keeps_a_real_confidence(self):
        """Out of tolerance is not the same as unmeasurable."""
        diag = diagnose(shipped_like_features(rotate_a=5.0), ref_cfg())
        self.assertEqual(diag.status, "please_adjust")
        self.assertGreater(diag.confidence, SHIPPED_MIN_CONFIDENCE)

    def test_confidence_reads_the_corrected_pair_agreement(self):
        """Two rigid arms that agree once corrected must not be read as noise."""
        diag = diagnose(shipped_like_features(), ref_cfg(), stable_streak=9)
        self.assertGreater(diag.confidence, 0.0)
        self.assertLessEqual(diag.confidence, 0.95)
        self.assertAlmostEqual(diag.confidence, 0.95, places=6)

    def test_a_genuine_disagreement_inside_a_cross_still_lowers_confidence(self):
        """The agreement term is not disabled, only measured from the reference."""
        angles = dict(zip((0.0, 45.0, 90.0, 135.0),
                          (SHIPPED_ANGLE_REFERENCE[0], SHIPPED_ANGLE_REFERENCE[1],
                           SHIPPED_ANGLE_REFERENCE[2] + 4.0, SHIPPED_ANGLE_REFERENCE[3])))
        diag = diagnose(features_with_arm_angles(
            angles, offset=tuple(SHIPPED_OFFSET_REFERENCE)), ref_cfg())
        self.assertLess(diag.confidence, 0.5)

    def test_the_offset_reference_still_applies_alongside_the_angles(self):
        features = shipped_like_features(
            offset=(SHIPPED_OFFSET_REFERENCE[0] + 10.0, SHIPPED_OFFSET_REFERENCE[1]))
        diag = diagnose(features, ref_cfg())
        self.assertEqual(parts_of(diag), {"mirror_a": "left"})
        self.assertAlmostEqual(diag.corrected_offset_px[0], 10.0, places=6)
        self.assertAlmostEqual(diag.corrected_offset_px[1], 0.0, places=6)

    def test_diagnose_stays_pure_with_an_angle_reference_configured(self):
        features = shipped_like_features()
        configuration = ref_cfg(stable_frames=3)
        self.assertEqual(diagnose(features, configuration, stable_streak=0).status, "adjusting")
        self.assertEqual(diagnose(features, configuration, stable_streak=2).status, "aligned")
        self.assertEqual(diagnose(features, configuration, stable_streak=0).status, "adjusting")

    def test_an_unmeasured_frame_reports_both_corrected_angles_as_null(self):
        diag = diagnose(unmeasured_features(), ref_cfg())
        self.assertEqual(diag.status, "undetermined")
        self.assertIsNone(diag.cross_a_angle_error_deg)
        self.assertIsNone(diag.cross_b_angle_error_deg)
        payload = diag.as_dict()
        self.assertIsNone(payload["cross_a_angle_error_deg"])
        self.assertIsNone(payload["cross_b_angle_error_deg"])


class TestNominalReferenceLeavesTheOldContractAlone(unittest.TestCase):
    """The default reference is the nominal, so synthetic fixtures are untouched."""

    def test_an_aligned_synthetic_frame_still_aligns(self):
        diag = diagnose(nominal_features(), cfg(), stable_streak=9)
        self.assertEqual(diag.status, "aligned")
        self.assertEqual(diag.findings, ())
        self.assertAlmostEqual(diag.confidence, 0.95, places=6)

    def test_a_rotated_synthetic_frame_reports_the_same_findings_as_before(self):
        diag = diagnose(nominal_features(cross_a=6.0, cross_b=-7.0, offset=(24.0, -18.0)), cfg())
        self.assertEqual(parts_of(diag),
                         {"mirror_a": "left", "mirror_b": "down",
                          "cross_a": "ccw", "cross_b": "cw"})
        self.assertEqual(len(diag.findings), 4)

    def test_the_corrected_angles_equal_the_raw_ones_under_the_default(self):
        features = nominal_features(cross_a=6.0, cross_b=-7.0)
        diag = diagnose(features, cfg())
        self.assertAlmostEqual(diag.cross_a_angle_error_deg, features.cross_a_error_deg, places=9)
        self.assertAlmostEqual(diag.cross_b_angle_error_deg, features.cross_b_error_deg, places=9)

    def test_the_pixel_rendered_path_is_unaffected_by_the_default(self):
        from laser_features import measure_features
        configuration = cfg()
        features = measure_features(ir_synth.render_screen(center=CENTER), configuration)
        diag = diagnose(features, configuration, stable_streak=9)
        self.assertEqual(diag.status, "aligned")
        self.assertAlmostEqual(diag.cross_a_angle_error_deg, features.cross_a_error_deg, places=9)


# ------------------------------------------- 5. safety: the confidence floor


class TestConfidenceFloorRefusesToClaimAlignment(unittest.TestCase):
    def low_confidence_features(self):
        """In tolerance on both pair means, but the pairs disagree wildly.

        This is the shape of the frame that produced `已對準 conf=0.00`: each
        cross's mean error is inside tolerance while its two rigid arms are
        several degrees apart, so there is nothing to report and nothing to
        believe either.
        """
        angles = {0.0: 8.0, 90.0: 90.0 - 8.0, 45.0: 45.0 + 8.0, 135.0: 135.0 - 8.0}
        return features_with_arm_angles(angles)

    def test_the_fixture_really_has_no_findings_and_no_confidence(self):
        no_floor = cfg(min_alignment_confidence=0.0)
        diag = diagnose(self.low_confidence_features(), no_floor, stable_streak=9)
        self.assertEqual(diag.findings, ())
        self.assertEqual(diag.confidence, 0.0)

    def test_no_findings_but_low_confidence_is_undetermined(self):
        diag = diagnose(self.low_confidence_features(), cfg(), stable_streak=9)
        self.assertEqual(diag.status, "undetermined")
        self.assertEqual(diag.status_text, "追蹤中")
        self.assertEqual(diag.reason, "low_confidence")
        self.assertEqual(diag.findings, ())
        self.assertEqual(diag.stable_streak, 0)

    def test_it_can_never_be_adjusting_or_aligned_at_zero_confidence(self):
        for streak in (0, 1, 2, 3, 9, 999):
            diag = diagnose(self.low_confidence_features(), cfg(), stable_streak=streak)
            self.assertNotIn(diag.status, ("aligned", "adjusting"), f"streak {streak}")
            self.assertEqual(diag.stable_streak, 0)

    def test_the_floor_reports_the_confidence_it_refused_on(self):
        """Honest: the number that failed the gate is published, not hidden."""
        diag = diagnose(self.low_confidence_features(), cfg(), stable_streak=9)
        self.assertIsNotNone(diag.confidence)
        self.assertLess(diag.confidence, cfg()["min_alignment_confidence"])

    def test_the_floor_keeps_the_measurement_it_refused_to_judge(self):
        """The offset was measured; hiding it would lose the evidence."""
        features = weak_shipped_reference_features()
        diag = diagnose(features, ref_cfg(),
                        stable_streak=9)
        self.assertEqual(diag.reason, "low_confidence")
        self.assertIsNotNone(diag.raw_offset_px)
        self.assertIsNotNone(diag.corrected_offset_px)
        self.assertIsNotNone(diag.cross_a_angle_error_deg)

    def test_the_floor_is_measured_against_the_frames_own_confidence(self):
        """A floor the frame clears admits it; one it misses refuses it.

        Both floors are derived from the confidence this frame actually earned,
        rather than assumed, so the test cannot drift if the confidence formula
        is retuned.
        """
        # Arm support below _SUPPORT_REFERENCE, so the earned confidence sits
        # clear of the 0.95 cap and a floor above it is still a legal config.
        features = shipped_like_features(support=300)
        earned = diagnose(features, ref_cfg(min_alignment_confidence=0.0),
                          stable_streak=9).confidence
        self.assertGreater(earned, 0.02, "need headroom below the floor")
        self.assertLess(earned, 0.94, "need headroom above the floor")
        refused = diagnose(features, ref_cfg(min_alignment_confidence=earned + 0.01),
                           stable_streak=9)
        self.assertEqual(refused.status, "undetermined")
        self.assertEqual(refused.reason, "low_confidence")
        allowed = diagnose(features, ref_cfg(min_alignment_confidence=earned - 0.01),
                           stable_streak=9)
        self.assertEqual(allowed.status, "aligned")

    def test_a_confidence_exactly_on_the_floor_is_admitted(self):
        """The floor is a minimum, so meeting it is enough."""
        features = shipped_like_features()
        earned = diagnose(features, ref_cfg(min_alignment_confidence=0.0),
                          stable_streak=9).confidence
        diag = diagnose(features, ref_cfg(min_alignment_confidence=earned), stable_streak=9)
        self.assertEqual(diag.status, "aligned")

    def test_an_explicit_zero_floor_restores_the_old_behaviour(self):
        diag = diagnose(self.low_confidence_features(),
                        cfg(min_alignment_confidence=0.0), stable_streak=9)
        self.assertEqual(diag.status, "aligned")

    def test_out_of_tolerance_still_says_please_adjust_whatever_the_confidence(self):
        """A finding is actionable even when the measurement is weak."""
        angles = {0.0: 8.0, 90.0: 90.0 - 8.0, 45.0: 45.0 + 8.0, 135.0: 135.0 - 8.0}
        features = features_with_arm_angles(angles, offset=(30.0, 0.0))
        diag = diagnose(features, cfg(), stable_streak=9)
        self.assertEqual(diag.status, "please_adjust")
        self.assertEqual(parts_of(diag), {"mirror_a": "left"})
        self.assertEqual(diag.confidence, 0.0, "the weak confidence is kept, not hidden")

    def test_a_cfg_without_the_key_does_not_gate(self):
        diag = diagnose(self.low_confidence_features(),
                        {"offset_tolerance_px": 6.0, "angle_tolerance_deg": 2.5,
                         "stable_frames": 3})
        self.assertEqual(diag.status, "adjusting")

    def test_low_confidence_is_not_a_feature_reason(self):
        """It is a judgement about a complete measurement, not a missing one."""
        from laser_features import FEATURE_REASONS
        self.assertNotIn("low_confidence", FEATURE_REASONS)


class TestTrackerResetsOnLowConfidence(unittest.TestCase):
    def test_a_low_confidence_frame_breaks_the_streak(self):
        configuration = ref_cfg(stable_frames=3)
        tracker = AlignmentTracker(configuration)
        good = shipped_like_features()
        weak = weak_shipped_reference_features()
        self.assertEqual([tracker.update(good).status for _ in range(3)],
                         ["adjusting", "adjusting", "aligned"])
        refused = tracker.update(weak)
        self.assertEqual(refused.status, "undetermined")
        self.assertEqual(refused.reason, "low_confidence")
        self.assertEqual(tracker.stable_streak, 0)
        self.assertEqual(tracker.update(good).status, "adjusting", "streak must restart")

    def test_a_streak_cannot_accumulate_through_low_confidence_frames(self):
        configuration = ref_cfg(stable_frames=3)
        tracker = AlignmentTracker(configuration)
        weak = weak_shipped_reference_features()
        for _ in range(10):
            diag = tracker.update(weak)
            self.assertEqual(diag.status, "undetermined")
            self.assertEqual(tracker.stable_streak, 0)

    def test_an_explicit_reset_still_zeroes_the_streak(self):
        configuration = ref_cfg(stable_frames=3)
        tracker = AlignmentTracker(configuration)
        good = shipped_like_features()
        for _ in range(3):
            tracker.update(good)
        self.assertEqual(tracker.stable_streak, 3)
        tracker.reset()
        self.assertEqual(tracker.stable_streak, 0)
        self.assertEqual(tracker.update(good).status, "adjusting")


# ------------------------------------------------- 6. contract and overlay


class TestContractPublishesTheCorrectedAngles(unittest.TestCase):
    def test_the_contract_key_set_is_unchanged(self):
        """Minimal compatibility: the corrected angles reuse the v2 fields."""
        from laser_state import CONTRACT_VERSION
        self.assertEqual(CONTRACT_VERSION, 2)
        for key in ("cross_a_angle_error_deg", "cross_b_angle_error_deg", "arms"):
            self.assertIn(key, CONTRACT_KEYS, key)
        self.assertNotIn("arm_reference_angles_deg", CONTRACT_KEYS,
                         "the reference is config, it belongs under diagnostics")

    def test_a_measured_snapshot_publishes_the_corrected_cross_errors(self):
        snap = store_for(ref_cfg(), shipped_like_features(rotate_a=5.0)).snapshot()
        self.assertAlmostEqual(snap["cross_a_angle_error_deg"], 5.0, places=3)
        self.assertAlmostEqual(snap["cross_b_angle_error_deg"], 0.0, places=3)

    def test_the_arms_map_still_shows_the_raw_angle_and_nominal_error(self):
        """Nothing is hidden: the pixels' own numbers stay published."""
        snap = store_for(ref_cfg(), shipped_like_features()).snapshot()
        self.assertAlmostEqual(snap["arms"]["0"]["angle_deg"],
                               SHIPPED_ANGLE_REFERENCE[0], places=3)
        self.assertAlmostEqual(snap["arms"]["0"]["error_deg"],
                               round(RAW_NOMINAL_ERRORS[0.0], 3), places=3)
        self.assertAlmostEqual(snap["arms"]["90"]["angle_deg"],
                               SHIPPED_ANGLE_REFERENCE[2], places=3)
        self.assertAlmostEqual(snap["arms"]["90"]["error_deg"],
                               round(RAW_NOMINAL_ERRORS[90.0], 3), places=3)

    def test_the_snapshot_angles_come_from_the_diagnosis_not_the_features(self):
        configuration = ref_cfg()
        features = shipped_like_features()
        snap = store_for(configuration, features).snapshot()
        diag = diagnose(features, configuration, stable_streak=9)
        self.assertAlmostEqual(snap["cross_a_angle_error_deg"],
                               round(diag.cross_a_angle_error_deg, 3), places=6)
        self.assertNotAlmostEqual(snap["cross_a_angle_error_deg"],
                                  round(features.cross_a_error_deg, 3), places=3)

    def test_the_diagnostics_echo_the_reference_the_angles_were_corrected_by(self):
        self.assertIn("arm_reference_angles_deg", DIAGNOSTIC_KEYS)
        snap = store_for(ref_cfg(), shipped_like_features()).snapshot()
        echoed = snap["diagnostics"]["arm_reference_angles_deg"]
        self.assertEqual(len(echoed), 4)
        for got, want in zip(echoed, SHIPPED_ANGLE_REFERENCE):
            self.assertAlmostEqual(got, want, places=4)

    def test_the_reference_is_echoed_even_when_nothing_was_measured(self):
        """It is configuration, like the tolerances; it is always knowable."""
        snap = store_for(ref_cfg(), unmeasured_features()).snapshot()
        echoed = snap["diagnostics"]["arm_reference_angles_deg"]
        for got, want in zip(echoed, SHIPPED_ANGLE_REFERENCE):
            self.assertAlmostEqual(got, want, places=4)

    def test_an_unmeasured_snapshot_keeps_both_corrected_angles_null(self):
        snap = store_for(ref_cfg(), unmeasured_features()).snapshot()
        for key in ("cross_a_angle_error_deg", "cross_b_angle_error_deg"):
            self.assertIsNone(snap[key], f"{key} must stay null, never 0.0")
        self.assertEqual(snap["arms"], {})

    def test_a_stale_snapshot_stops_presenting_the_corrected_angles(self):
        configuration = ref_cfg()
        store = store_for(configuration, shipped_like_features())
        stale = store.snapshot(now=1000.0 + configuration["stale_ms"] / 1000.0 + 1.0)
        self.assertTrue(stale["stale"])
        self.assertEqual(stale["status"], "undetermined")
        for key in ("cross_a_angle_error_deg", "cross_b_angle_error_deg"):
            self.assertIsNone(stale[key], key)

    def test_a_low_confidence_snapshot_publishes_the_refusal_and_its_reason(self):
        configuration = ref_cfg()
        snap = store_for(configuration, weak_shipped_reference_features()).snapshot()
        self.assertEqual(snap["status"], "undetermined")
        self.assertEqual(snap["status_text"], "追蹤中")
        self.assertEqual(snap["diagnostics"]["reason"], "low_confidence")
        self.assertEqual(snap["diagnostics"]["stable_streak"], 0)
        self.assertIsNotNone(snap["confidence"])
        self.assertLess(snap["confidence"], configuration["min_alignment_confidence"])

    def test_no_millimetre_or_calibration_field_was_filled(self):
        snap = store_for(ref_cfg(), shipped_like_features()).snapshot()
        for key in ("target_mm", "offset_mm", "calibration_id"):
            self.assertIsNone(snap[key], f"{key} is not a camera-angle reference")

    def test_the_api_serves_the_corrected_angles_and_the_raw_arms(self):
        configuration = load_config(overrides={
            "roi": None, "api_host": "127.0.0.1", "api_port": 0,
            "arm_reference_angles_deg": list(SHIPPED_ANGLE_REFERENCE),
            "offset_reference_px": list(SHIPPED_OFFSET_REFERENCE),
        })
        store = store_for(configuration, shipped_like_features(rotate_a=5.0))
        server = make_server(store, configuration)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{server.server_address[1]}/api/laser/latest"
            with urllib.request.urlopen(url, timeout=5) as resp:
                payload = json.loads(resp.read())
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=5)
        self.assertEqual(list(payload), list(CONTRACT_KEYS))
        self.assertAlmostEqual(payload["cross_a_angle_error_deg"], 5.0, places=2)
        self.assertAlmostEqual(payload["arms"]["0"]["angle_deg"],
                               (SHIPPED_ANGLE_REFERENCE[0] + 5.0) % 180.0, places=2)
        for got, want in zip(payload["diagnostics"]["arm_reference_angles_deg"],
                             SHIPPED_ANGLE_REFERENCE):
            self.assertAlmostEqual(got, want, places=4)


class TestOverlayIsHonestAboutTheAngleReference(unittest.TestCase):
    def snap(self, features, configuration=None):
        configuration = configuration or ref_cfg()
        return configuration, store_for(configuration, features).snapshot()

    def test_the_geometry_line_shows_the_corrected_cross_errors(self):
        from laser_overlay import geometry_line
        _c, snap = self.snap(shipped_like_features(rotate_a=5.0))
        line = geometry_line(snap)
        line.encode("ascii")
        self.assertIn("A=5.00deg", line)
        self.assertIn("B=0.00deg", line)

    def test_a_visible_line_names_the_angle_reference(self):
        from laser_overlay import angle_reference_line
        _c, snap = self.snap(shipped_like_features())
        line = angle_reference_line(snap)
        line.encode("ascii")
        for value in SHIPPED_ANGLE_REFERENCE:
            self.assertIn(f"{value:.1f}", line, f"{value} must be on the frame")

    def test_the_angle_reference_line_claims_no_millimetre_and_no_calibration(self):
        from laser_overlay import angle_reference_line
        for configuration in (cfg(), ref_cfg()):
            _c, snap = self.snap(shipped_like_features(), configuration)
            blob = angle_reference_line(snap).lower()
            self.assertNotIn("mm", blob)
            self.assertNotIn("calibrat", blob)

    def test_the_line_renders_without_inventing_numbers_when_unmeasured(self):
        from laser_overlay import angle_reference_line
        _c, snap = self.snap(unmeasured_features())
        line = angle_reference_line(snap)
        line.encode("ascii")
        self.assertIn(f"{SHIPPED_ANGLE_REFERENCE[0]:.1f}", line,
                      "the reference is config and stays visible")

    def test_the_banner_still_says_camera_reference(self):
        from laser_overlay import CAMERA_REFERENCE_BANNER, banner_text
        self.assertEqual(banner_text(ref_cfg()), CAMERA_REFERENCE_BANNER)

    def test_an_angle_reference_alone_already_earns_the_camera_banner(self):
        """Corrected angles on the frame must never sit under UNCALIBRATED."""
        from laser_overlay import CAMERA_REFERENCE_BANNER, banner_text
        configuration = cfg(arm_reference_angles_deg=list(SHIPPED_ANGLE_REFERENCE))
        self.assertEqual(banner_text(configuration), CAMERA_REFERENCE_BANNER)

    def test_the_nominal_default_still_reads_uncalibrated(self):
        from laser_overlay import UNCALIBRATED_BANNER, banner_text
        self.assertEqual(banner_text(cfg()), UNCALIBRATED_BANNER)

    def test_the_diagnostic_line_shows_a_non_zero_confidence(self):
        from laser_overlay import diagnostic_line
        _c, snap = self.snap(shipped_like_features())
        line = diagnostic_line(snap)
        self.assertEqual(snap["status"], "aligned")
        self.assertIn("conf=0.95", line)
        self.assertNotIn("conf=0.00", line)

    @unittest.skipUnless(HAVE_CJK, "no system CJK font on this host")
    def test_an_aligned_shipped_frame_burns_in_the_chinese_status(self):
        from laser_overlay import draw_overlay, status_label
        configuration, snap = self.snap(shipped_like_features())
        renderer = TextRenderer(configuration)
        self.assertEqual(snap["status"], "aligned")
        self.assertEqual(status_label(snap, renderer), "已對準")
        frame = ir_synth.render_screen(center=CENTER)
        out = draw_overlay(frame, snap, [], configuration, renderer)
        self.assertEqual(out.shape, frame.shape)

    @unittest.skipUnless(HAVE_CJK, "no system CJK font on this host")
    def test_every_ascii_line_fits_inside_the_published_frame(self):
        """640x360 is the output profile: no line may be cut off the frame."""
        from laser_overlay import (angle_reference_line, banner_text, diagnostic_line,
                                   geometry_line, reference_line)
        configuration, snap = self.snap(shipped_like_features(rotate_a=5.0, rotate_b=-7.0))
        lines = [diagnostic_line(snap), geometry_line(snap), reference_line(snap),
                 angle_reference_line(snap)]
        for line in lines:
            (text_w, _h), _base = cv2.getTextSize(line, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
            self.assertLessEqual(10 + text_w, W, f"too wide for the frame: {line}")
        (banner_w, _bh), _bb = cv2.getTextSize(banner_text(configuration),
                                               cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        self.assertLessEqual(banner_w, W - 8)

    @unittest.skipUnless(HAVE_CJK, "no system CJK font on this host")
    def test_the_text_block_stays_inside_the_frame_with_four_findings(self):
        from laser_overlay import draw_overlay
        configuration, snap = self.snap(shipped_like_features(
            rotate_a=5.0, rotate_b=-7.0,
            offset=(SHIPPED_OFFSET_REFERENCE[0] + 30.0, SHIPPED_OFFSET_REFERENCE[1] - 24.0)))
        self.assertEqual(len(snap["findings"]), 4)
        renderer = TextRenderer(configuration)
        frame = ir_synth.render_screen(center=CENTER)
        out = draw_overlay(frame, snap, [], configuration, renderer)
        self.assertEqual(out.shape, (H, W, 3))
        # The bottom rows must still be frame, not text: nothing was pushed off.
        self.assertFalse(np.array_equal(out, frame), "the overlay must draw something")

    @unittest.skipUnless(HAVE_CJK, "no system CJK font on this host")
    def test_two_different_corrected_angles_do_not_render_identically(self):
        from laser_overlay import draw_overlay
        configuration, aligned_snap = self.snap(shipped_like_features())
        _c, rotated_snap = self.snap(shipped_like_features(rotate_a=5.0))
        renderer = TextRenderer(configuration)
        frame = ir_synth.render_screen(center=CENTER)
        a = draw_overlay(frame, aligned_snap, [], configuration, renderer)
        b = draw_overlay(frame, rotated_snap, [], configuration, renderer)
        self.assertFalse(np.array_equal(a, b))


class TestOfflineSmokeRecordsTheCorrectedAngles(unittest.TestCase):
    def test_the_sample_record_keeps_the_corrected_angles(self):
        smoke = smoke_module("offline_smoke_angles")
        for key in ("cross_a_angle_error_deg", "cross_b_angle_error_deg", "arms"):
            self.assertIn(key, smoke.SAMPLE_KEYS, key)
        record = smoke.sample_record(0, 0.0, {
            "cross_a_angle_error_deg": 5.0,
            "cross_b_angle_error_deg": 0.0,
            "arms": {"0": {"angle_deg": 182.7755, "error_deg": 2.7755}},
            "diagnostics": {"arm_reference_angles_deg": SHIPPED_ANGLE_REFERENCE},
        })
        self.assertAlmostEqual(record["cross_a_angle_error_deg"], 5.0)
        self.assertAlmostEqual(record["arms"]["0"]["error_deg"], 2.7755)
        self.assertEqual(record["diagnostics"]["arm_reference_angles_deg"],
                         SHIPPED_ANGLE_REFERENCE)

    def test_an_unmeasured_record_keeps_the_angles_null(self):
        smoke = smoke_module("offline_smoke_angles2")
        record = smoke.sample_record(0, 0.0, {"diagnostics": {"reason": "low_confidence"}})
        for key in ("cross_a_angle_error_deg", "cross_b_angle_error_deg"):
            self.assertIsNone(record[key], key)


# ----------------------------------------------------------- 7. the README


class TestReadmeDocumentsTheAngleReference(unittest.TestCase):
    def setUp(self):
        self.readme = read("README.md")

    def test_readme_names_the_key_and_the_four_shipped_values(self):
        self.assertIn("arm_reference_angles_deg", self.readme)
        for value in ("16.081", "39.240", "90.579", "134.274"):
            self.assertIn(value, self.readme, value)

    def test_readme_states_how_the_reference_must_be_obtained(self):
        lowered = self.readme.lower()
        self.assertIn("median", lowered)
        self.assertIn("dwell", lowered)
        self.assertTrue(any(token in lowered for token in ("known-aligned", "known aligned")),
                        "the README must say the values come from known-aligned dwell frames")

    def test_readme_states_the_camera_must_be_recalibrated_when_it_moves(self):
        lowered = self.readme.lower()
        self.assertTrue(any(token in lowered for token in ("re-measure", "remeasure",
                                                           "re-derive", "measured again")),
                        "moving the camera must be documented as invalidating the reference")

    def test_readme_refuses_to_call_the_values_physical_angles(self):
        lowered = self.readme.lower()
        self.assertIn("not a physical angle", lowered)
        self.assertIn("camera-reference px only", lowered)

    def test_readme_documents_the_confidence_floor(self):
        self.assertIn("min_alignment_confidence", self.readme)
        self.assertIn("0.20", self.readme)
        self.assertIn("low_confidence", self.readme)

    def test_readme_states_the_tolerance_was_not_relaxed(self):
        self.assertIn("2.5", self.readme)
        lowered = self.readme.lower()
        self.assertIn("angle_tolerance_deg", self.readme)
        self.assertTrue(any(token in lowered for token in ("stays", "unchanged", "not widened")),
                        "the README must say the tolerance was not relaxed")


if __name__ == "__main__":
    unittest.main(verbosity=2)
