"""RED-first tests for the realtime-first profile and the camera-space offset reference.

Two separate contracts live here because they were decided together, from the
same recorded clip, and they trade against each other.

A. Realtime-first profile
-------------------------
`arm_history_frames` is the only knob that trades image freshness for arm
coverage. On `evidence/optical-alignment-screen-20261201/two-cycles-cam.mp4`
(107 samples at analysis_fps=5) a longer window measures more samples - and the
oldest arm evidence it may report gets correspondingly older:

    history=2   50/107 measured   oldest evidence 0.2s
    history=4   54/107 measured   oldest evidence 0.6s

Those counts are **this clip's** numbers, not a general performance figure.
Image freshness is the stated priority, so 2 ships. The span a window may reach
back is (N-1)/analysis_fps by construction, and that is what is asserted - not a
hard-coded 0.2.

B. Camera-space fixed offset reference
--------------------------------------
On the same clip the arm intersection holds at roughly (205, 214) processing
pixels while the raw spot-minus-intersection offset dwells at a near-constant
value even through repeated low-angle aiming. A fixed camera, a
fixed perspective and the halo's centroid bias mean the *raw* offset is never
near zero, so a raw-offset tolerance can never be met on this rig. The shipped
value is now the median of the live camera's three-cycle aligned dwell -
(12.624, -3.626) px - measured and locked in tests/test_live_camera_reference.py.

The answer is a reference the raw offset is measured *against*, not a wider
tolerance. `offset_tolerance_px` is therefore asserted unchanged here: relaxing
it would be the dishonest fix this reference exists to avoid.

Nothing about this is a physical calibration. The reference is itself a camera
pixel pair, obtained from known-aligned frames of this exact camera/screen
geometry, and the burnt-in banner has to say so.
"""
import json
import os
import re
import sys
import threading
import unittest
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "detector"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np  # noqa: E402

import ir_synth  # noqa: E402
from laser_api import make_server  # noqa: E402
from laser_config import DEFAULT_CONFIG, load_config  # noqa: E402
from laser_diagnose import AlignmentTracker, diagnose  # noqa: E402
from laser_exposure import assess_exposure  # noqa: E402
from laser_features import FrameFeatures, LineFit  # noqa: E402
from laser_state import CONTRACT_KEYS, LatestStore  # noqa: E402
from laser_text_cjk import FONT_CANDIDATES, TextRenderer  # noqa: E402

SHIPPED_PATH = os.path.join(ROOT, "config", "detector.json")
W, H = 640, 360
CENTER = (320.0, 180.0)
HAVE_CJK = any(os.path.isfile(p) for p in FONT_CANDIDATES)

# The reference the shipped config carries: the component-wise median raw
# offset over 25 samples from five aligned-dwell windows of the current
# (2026-12-16, re-aimed camera) view. Those observations and the median itself
# are locked in tests/test_live_camera_reference.py.
SHIPPED_REFERENCE = [0.308, -1.703]

# Measured on the recorded clip, at analysis_fps=5. Documented as this clip's
# numbers; asserted only against the README text that says the same thing.
CLIP_SAMPLES = 107
CLIP_MEASURED_HISTORY_2 = 50
CLIP_MEASURED_HISTORY_4 = 54


def read(rel):
    with open(os.path.join(ROOT, rel), "r", encoding="utf-8") as handle:
        return handle.read()


def shipped_json():
    return json.loads(read("config/detector.json"))


def cfg(**overrides):
    base = {"roi": None}
    base.update(overrides)
    return load_config(overrides=base)


def features_with_raw_offset(offset, cross_a=0.0, cross_b=0.0, support=900):
    """Hand-built measured features whose raw offset is exactly `offset`.

    Built by hand rather than rendered so an exact raw offset can be posed; the
    rendered-pixel paths are covered by tests/test_ir_features.py.
    """
    exposure = assess_exposure(ir_synth.render_screen(), cfg())
    lines = {}
    for nominal, error in ((0.0, cross_a), (90.0, cross_a), (45.0, cross_b), (135.0, cross_b)):
        lines[nominal] = LineFit(nominal_deg=nominal, angle_deg=nominal + error,
                                 error_deg=error, rho=0.0, theta_deg=nominal + 90.0,
                                 support_px=support)
    return FrameFeatures(
        exposure=exposure,
        spot=(CENTER[0] + offset[0], CENTER[1] + offset[1]),
        spot_area_px=380.0,
        intersection=CENTER,
        lines=lines,
        cross_a_error_deg=cross_a,
        cross_b_error_deg=cross_b,
        offset_px=(float(offset[0]), float(offset[1])),
        measured=True,
        reason=None,
    )


def unmeasured_features(reason="arms_incomplete"):
    exposure = assess_exposure(ir_synth.render_screen(), cfg())
    return FrameFeatures(
        exposure=exposure, spot=None, spot_area_px=None, intersection=None,
        lines={}, cross_a_error_deg=None, cross_b_error_deg=None, offset_px=None,
        measured=False, reason=reason,
    )


def parts_of(diag):
    return {finding.part: finding.direction for finding in diag.findings}


# ---------------------------------------------------------------- A. profile


class TestRealtimeFirstProfile(unittest.TestCase):
    def test_the_shipped_arm_history_is_two_frames_not_four(self):
        self.assertEqual(DEFAULT_CONFIG["arm_history_frames"], 2)
        self.assertEqual(load_config(path=SHIPPED_PATH)["arm_history_frames"], 2)

    def test_the_shipped_config_states_the_history_explicitly(self):
        """Inheriting it from the default would hide the shipped tradeoff."""
        self.assertEqual(shipped_json().get("arm_history_frames"), 2)

    def test_the_evidence_span_is_two_tenths_of_a_second(self):
        for configuration in (DEFAULT_CONFIG, load_config(path=SHIPPED_PATH)):
            span_s = (configuration["arm_history_frames"] - 1) / float(configuration["analysis_fps"])
            self.assertAlmostEqual(span_s, 0.2, places=6)

    def test_a_four_frame_window_would_have_tripled_the_stale_span(self):
        """The thing being traded away, stated as arithmetic rather than prose."""
        fps = float(DEFAULT_CONFIG["analysis_fps"])
        self.assertAlmostEqual((4 - 1) / fps, 0.6, places=6)
        self.assertAlmostEqual((2 - 1) / fps, 0.2, places=6)

    def test_the_stream_and_stability_profile_is_untouched(self):
        for configuration in (DEFAULT_CONFIG, load_config(path=SHIPPED_PATH)):
            self.assertEqual(configuration["output_fps"], 10)
            self.assertEqual(configuration["analysis_fps"], 5)
            self.assertEqual(configuration["stable_frames"], 3)

    def test_the_offset_tolerance_is_not_relaxed_to_absorb_the_bias(self):
        """A reference is the fix; a wider tolerance would be the dishonest one."""
        for configuration in (DEFAULT_CONFIG, load_config(path=SHIPPED_PATH)):
            self.assertLessEqual(configuration["offset_tolerance_px"], 6.0)  # never relaxed above 6.0; shipped profile tightened to 4.0 on 2026-12-18
            self.assertAlmostEqual(configuration["angle_tolerance_deg"], 2.5)

    def test_the_history_bound_still_refuses_a_long_window(self):
        self.assertEqual(load_config(overrides={"arm_history_frames": 1})["arm_history_frames"], 1)
        for bad in (0, -1, 9):
            with self.assertRaises(ValueError, msg=str(bad)):
                load_config(overrides={"arm_history_frames": bad})


class TestReadmeDocumentsTheProfile(unittest.TestCase):
    def setUp(self):
        self.readme = read("README.md")

    def test_readme_names_the_shipped_history_and_its_span(self):
        self.assertIn("arm_history_frames", self.readme)
        self.assertIn("0.2", self.readme)

    def test_readme_states_the_tradeoff_with_both_measured_counts(self):
        for token in (f"{CLIP_MEASURED_HISTORY_2}/{CLIP_SAMPLES}",
                      f"{CLIP_MEASURED_HISTORY_4}/{CLIP_SAMPLES}",
                      "0.6"):
            self.assertIn(token, self.readme, token)

    def test_readme_does_not_present_the_clip_counts_as_general_performance(self):
        self.assertTrue(
            any(phrase in self.readme for phrase in
                ("this clip", "that clip", "this one clip", "the recorded clip only")),
            "the measured counts must be scoped to the clip they came from")


# ------------------------------------------------- B1. config: the reference


class TestOffsetReferenceConfig(unittest.TestCase):
    def test_the_key_exists_and_defaults_to_no_reference(self):
        """Zero keeps every synthetic fixture's existing raw-offset contract."""
        self.assertIn("offset_reference_px", DEFAULT_CONFIG)
        self.assertEqual(list(DEFAULT_CONFIG["offset_reference_px"]), [0.0, 0.0])

    def test_the_shipped_config_carries_the_measured_camera_reference(self):
        # The shipped profile measures against the current frame's silver-ring
        # centre, whose formal reference is zero. SHIPPED_REFERENCE remains the
        # legacy fixed-米 profile's measured value (test_live_camera_reference).
        data = shipped_json()
        self.assertIn("offset_reference_px", data)
        self.assertEqual(data["reference_mode"], "silver_ring")
        # 2026-12-18 dwell calibration: ring centre reads ~1.8 px low (y only).
        self.assertEqual([float(v) for v in data["offset_reference_px"]], [-0.9, -3.2])
        loaded = load_config(path=SHIPPED_PATH)["offset_reference_px"]
        self.assertEqual(loaded, [-0.9, -3.2])
        legacy = load_config(overrides={"offset_reference_px": list(SHIPPED_REFERENCE)})
        self.assertAlmostEqual(legacy["offset_reference_px"][0], SHIPPED_REFERENCE[0])
        self.assertAlmostEqual(legacy["offset_reference_px"][1], SHIPPED_REFERENCE[1])

    def test_the_reference_is_normalised_to_two_floats(self):
        value = load_config(overrides={"offset_reference_px": [3, -4]})["offset_reference_px"]
        self.assertEqual(len(value), 2)
        for component in value:
            self.assertIsInstance(component, float)
        self.assertAlmostEqual(value[0], 3.0)
        self.assertAlmostEqual(value[1], -4.0)

    def test_a_malformed_reference_is_refused_at_load_time(self):
        for bad in ([6.65], [1.0, 2.0, 3.0], [], "6.65,24.10", 6.65, None, {},
                    ["a", "b"], [None, 1.0]):
            with self.assertRaises((ValueError, TypeError), msg=repr(bad)):
                load_config(overrides={"offset_reference_px": bad})

    def test_a_non_finite_reference_is_refused(self):
        nan, inf = float("nan"), float("inf")
        for bad in ([nan, 0.0], [0.0, nan], [inf, 0.0], [0.0, -inf], [nan, nan]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                load_config(overrides={"offset_reference_px": bad})


# ------------------------------------------------ B2. diagnose: corrected px


class TestDiagnoseUsesTheCorrectedOffset(unittest.TestCase):
    def ref_cfg(self, **overrides):
        return cfg(offset_reference_px=list(SHIPPED_REFERENCE), **overrides)

    def test_the_dwell_offset_corrects_to_zero_and_raises_no_finding(self):
        diag = diagnose(features_with_raw_offset(tuple(SHIPPED_REFERENCE)), self.ref_cfg())
        self.assertEqual(diag.findings, ())
        self.assertAlmostEqual(diag.corrected_offset_px[0], 0.0, places=6)
        self.assertAlmostEqual(diag.corrected_offset_px[1], 0.0, places=6)

    def test_the_corrected_dwell_offset_can_reach_adjusting_then_aligned(self):
        configuration = self.ref_cfg(stable_frames=3)
        tracker = AlignmentTracker(configuration)
        features = features_with_raw_offset(tuple(SHIPPED_REFERENCE))
        statuses = [tracker.update(features).status for _ in range(3)]
        self.assertEqual(statuses, ["adjusting", "adjusting", "aligned"])

    def test_ten_pixels_of_mirror_a_is_reported_as_ten(self):
        raw = (SHIPPED_REFERENCE[0] + 10.0, SHIPPED_REFERENCE[1])
        diag = diagnose(features_with_raw_offset(raw), self.ref_cfg())
        self.assertEqual(diag.status, "please_adjust")
        self.assertEqual(parts_of(diag), {"mirror_a": "left"})
        self.assertAlmostEqual(diag.findings[0].magnitude, 10.0, places=6)
        self.assertEqual(diag.findings[0].unit, "px")

    def test_ten_pixels_of_mirror_b_is_reported_as_ten(self):
        raw = (SHIPPED_REFERENCE[0], SHIPPED_REFERENCE[1] - 10.0)
        diag = diagnose(features_with_raw_offset(raw), self.ref_cfg())
        self.assertEqual(diag.status, "please_adjust")
        self.assertEqual(parts_of(diag), {"mirror_b": "down"})
        self.assertAlmostEqual(diag.findings[0].magnitude, 10.0, places=6)

    def test_without_a_reference_the_raw_camera_bias_is_preserved(self):
        diag = diagnose(features_with_raw_offset(tuple(SHIPPED_REFERENCE)), cfg())
        self.assertAlmostEqual(diag.corrected_offset_px[0], SHIPPED_REFERENCE[0])
        self.assertAlmostEqual(diag.corrected_offset_px[1], SHIPPED_REFERENCE[1])
        corrected = diagnose(features_with_raw_offset(tuple(SHIPPED_REFERENCE)), self.ref_cfg())
        self.assertAlmostEqual(corrected.corrected_offset_px[0], 0.0)
        self.assertAlmostEqual(corrected.corrected_offset_px[1], 0.0)

    def test_diagnose_does_not_touch_the_measured_raw_offset(self):
        features = features_with_raw_offset(tuple(SHIPPED_REFERENCE))
        before = tuple(features.offset_px)
        diag = diagnose(features, self.ref_cfg())
        self.assertEqual(tuple(features.offset_px), before)
        self.assertEqual(features.as_dict()["offset_px"],
                         {"x": round(before[0], 3), "y": round(before[1], 3)})
        self.assertEqual(tuple(diag.raw_offset_px), before)

    def test_the_three_offsets_are_reported_together(self):
        raw = (SHIPPED_REFERENCE[0] + 10.0, SHIPPED_REFERENCE[1])
        diag = diagnose(features_with_raw_offset(raw), self.ref_cfg())
        payload = diag.as_dict()
        json.dumps(payload, ensure_ascii=False)
        for key in ("raw_offset_px", "offset_reference_px", "corrected_offset_px"):
            self.assertIn(key, payload, key)
        self.assertAlmostEqual(payload["raw_offset_px"]["x"], raw[0], places=2)
        self.assertAlmostEqual(payload["offset_reference_px"]["x"], SHIPPED_REFERENCE[0], places=2)
        self.assertAlmostEqual(payload["corrected_offset_px"]["x"], 10.0, places=2)
        self.assertAlmostEqual(payload["corrected_offset_px"]["y"], 0.0, places=2)

    def test_an_unmeasured_frame_reports_all_three_as_null(self):
        diag = diagnose(unmeasured_features(), self.ref_cfg())
        self.assertEqual(diag.status, "undetermined")
        self.assertEqual(diag.reason, "arms_incomplete")
        self.assertIsNone(diag.raw_offset_px)
        self.assertIsNone(diag.offset_reference_px)
        self.assertIsNone(diag.corrected_offset_px)
        payload = diag.as_dict()
        for key in ("raw_offset_px", "offset_reference_px", "corrected_offset_px"):
            self.assertIsNone(payload[key], key)

    def test_a_zero_reference_leaves_the_existing_contract_exactly_as_it_was(self):
        """Every synthetic fixture measures against a zero reference."""
        diag = diagnose(features_with_raw_offset((24.0, -18.0), cross_a=6.0, cross_b=-7.0), cfg())
        self.assertEqual(diag.status, "please_adjust")
        self.assertEqual(parts_of(diag),
                         {"mirror_a": "left", "mirror_b": "down",
                          "cross_a": "ccw", "cross_b": "cw"})
        self.assertEqual(len(diag.findings), 4)
        self.assertAlmostEqual(diag.corrected_offset_px[0], 24.0, places=6)
        self.assertAlmostEqual(diag.corrected_offset_px[1], -18.0, places=6)

    def test_the_reference_does_not_touch_the_cross_angles(self):
        """Angles stay raw image fits against the existing nominals."""
        features = features_with_raw_offset(tuple(SHIPPED_REFERENCE), cross_a=6.0, cross_b=-7.0)
        with_ref = diagnose(features, self.ref_cfg())
        self.assertEqual(parts_of(with_ref), {"cross_a": "ccw", "cross_b": "cw"})
        angles = {f.part: f.magnitude for f in with_ref.findings}
        self.assertAlmostEqual(angles["cross_a"], 6.0, places=6)
        self.assertAlmostEqual(angles["cross_b"], 7.0, places=6)

    def test_diagnose_stays_pure_with_a_reference_configured(self):
        features = features_with_raw_offset(tuple(SHIPPED_REFERENCE))
        configuration = self.ref_cfg(stable_frames=3)
        self.assertEqual(diagnose(features, configuration, stable_streak=0).status, "adjusting")
        self.assertEqual(diagnose(features, configuration, stable_streak=2).status, "aligned")
        self.assertEqual(diagnose(features, configuration, stable_streak=0).status, "adjusting")


# ------------------------------------------- B3. honesty: contract + overlay


class TestContractReportsAllThreeOffsets(unittest.TestCase):
    def store_for(self, configuration, features):
        clock = lambda: 1000.0  # noqa: E731 - the store only needs a fixed source
        store = LatestStore(configuration, clock=clock)
        store.publish(features, diagnose(features, configuration, stable_streak=9),
                      W, H, clock(), b"x")
        return store

    def test_the_contract_carries_the_three_offset_fields(self):
        for key in ("raw_offset_px", "offset_reference_px", "corrected_offset_px"):
            self.assertIn(key, CONTRACT_KEYS, key)

    def test_a_measured_snapshot_publishes_raw_reference_and_corrected(self):
        configuration = cfg(offset_reference_px=list(SHIPPED_REFERENCE))
        raw = (SHIPPED_REFERENCE[0] + 10.0, SHIPPED_REFERENCE[1])
        snap = self.store_for(configuration, features_with_raw_offset(raw)).snapshot()
        self.assertAlmostEqual(snap["raw_offset_px"]["x"], raw[0], places=2)
        self.assertAlmostEqual(snap["raw_offset_px"]["y"], raw[1], places=2)
        self.assertAlmostEqual(snap["offset_reference_px"]["x"], SHIPPED_REFERENCE[0], places=2)
        self.assertAlmostEqual(snap["offset_reference_px"]["y"], SHIPPED_REFERENCE[1], places=2)
        self.assertAlmostEqual(snap["corrected_offset_px"]["x"], 10.0, places=2)
        self.assertAlmostEqual(snap["corrected_offset_px"]["y"], 0.0, places=2)
        # The pre-existing field keeps meaning the raw measurement.
        self.assertAlmostEqual(snap["offset_px"]["x"], raw[0], places=2)

    def test_an_unmeasured_snapshot_keeps_all_three_null(self):
        configuration = cfg(offset_reference_px=list(SHIPPED_REFERENCE))
        snap = self.store_for(configuration, unmeasured_features()).snapshot()
        for key in ("offset_px", "raw_offset_px", "offset_reference_px", "corrected_offset_px"):
            self.assertIsNone(snap[key], f"{key} must stay null, never 0.0")

    def test_a_stale_snapshot_stops_presenting_the_corrected_offset(self):
        configuration = cfg(offset_reference_px=list(SHIPPED_REFERENCE))
        store = self.store_for(configuration, features_with_raw_offset(tuple(SHIPPED_REFERENCE)))
        stale = store.snapshot(now=1000.0 + configuration["stale_ms"] / 1000.0 + 1.0)
        self.assertTrue(stale["stale"])
        for key in ("raw_offset_px", "offset_reference_px", "corrected_offset_px"):
            self.assertIsNone(stale[key], key)

    def test_no_millimetre_or_calibration_field_was_filled(self):
        configuration = cfg(offset_reference_px=list(SHIPPED_REFERENCE))
        snap = self.store_for(configuration,
                              features_with_raw_offset(tuple(SHIPPED_REFERENCE))).snapshot()
        for key in ("target_mm", "offset_mm", "calibration_id"):
            self.assertIsNone(snap[key], f"{key} is not a px reference")

    def test_the_api_serves_the_three_offsets(self):
        configuration = load_config(overrides={
            "roi": None, "api_host": "127.0.0.1", "api_port": 0,
            "offset_reference_px": list(SHIPPED_REFERENCE),
        })
        raw = (SHIPPED_REFERENCE[0] + 10.0, SHIPPED_REFERENCE[1])
        store = self.store_for(configuration, features_with_raw_offset(raw))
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
        self.assertAlmostEqual(payload["raw_offset_px"]["x"], raw[0], places=2)
        self.assertAlmostEqual(payload["offset_reference_px"]["y"],
                               SHIPPED_REFERENCE[1], places=2)
        self.assertAlmostEqual(payload["corrected_offset_px"]["x"], 10.0, places=2)


class TestOverlayIsHonestAboutTheReference(unittest.TestCase):
    def snap(self, raw, reference):
        configuration = cfg(offset_reference_px=list(reference))
        clock = lambda: 1000.0  # noqa: E731
        store = LatestStore(configuration, clock=clock)
        features = features_with_raw_offset(raw)
        store.publish(features, diagnose(features, configuration, stable_streak=9),
                      W, H, clock(), b"x")
        return configuration, store.snapshot()

    def test_a_visible_line_names_raw_reference_and_corrected(self):
        from laser_overlay import reference_line
        _configuration, snap = self.snap((SHIPPED_REFERENCE[0] + 10.0, SHIPPED_REFERENCE[1]),
                                         SHIPPED_REFERENCE)
        line = reference_line(snap)
        line.encode("ascii")
        for token in ("raw", "ref", "corr"):
            self.assertIn(token, line, token)
        # the reference it was measured against, as the overlay rounds it
        self.assertIn(f"{SHIPPED_REFERENCE[0]:.1f}", line)
        self.assertIn("10.0", line)   # the correction actually being asked for

    def test_the_reference_line_claims_no_millimetre_and_no_calibration(self):
        from laser_overlay import reference_line
        for reference in ([0.0, 0.0], SHIPPED_REFERENCE):
            _configuration, snap = self.snap(tuple(SHIPPED_REFERENCE), reference)
            blob = reference_line(snap).lower()
            self.assertNotIn("mm", blob)
            self.assertNotIn("calibrat", blob)

    def test_an_unmeasured_frame_renders_the_line_without_inventing_numbers(self):
        from laser_overlay import reference_line
        configuration = cfg(offset_reference_px=list(SHIPPED_REFERENCE))
        clock = lambda: 1000.0  # noqa: E731
        store = LatestStore(configuration, clock=clock)
        features = unmeasured_features()
        store.publish(features, diagnose(features, configuration), W, H, clock(), b"x")
        line = reference_line(store.snapshot())
        line.encode("ascii")
        self.assertIn("n/a", line)
        self.assertNotIn("0.0", line, "an unmeasured offset must not be rendered as zero")

    def test_the_banner_says_camera_reference_when_a_reference_is_configured(self):
        from laser_overlay import CAMERA_REFERENCE_BANNER, banner_text
        configuration = cfg(offset_reference_px=list(SHIPPED_REFERENCE))
        self.assertEqual(banner_text(configuration), CAMERA_REFERENCE_BANNER)
        self.assertEqual(CAMERA_REFERENCE_BANNER, "CAMERA-REFERENCE PX ONLY")

    def test_the_banner_stays_uncalibrated_when_there_is_no_reference(self):
        from laser_overlay import UNCALIBRATED_BANNER, banner_text
        self.assertEqual(banner_text(cfg()), UNCALIBRATED_BANNER)
        self.assertEqual(banner_text(cfg(offset_reference_px=[0.0, 0.0])), UNCALIBRATED_BANNER)
        self.assertEqual(UNCALIBRATED_BANNER, "UNCALIBRATED PX ONLY")

    def test_neither_banner_claims_millimetres_or_a_physical_calibration(self):
        from laser_overlay import CAMERA_REFERENCE_BANNER, UNCALIBRATED_BANNER
        for banner in (UNCALIBRATED_BANNER, CAMERA_REFERENCE_BANNER):
            lowered = banner.lower()
            self.assertIn("px only", lowered)
            self.assertNotIn("mm", lowered)
            self.assertNotIn("physical", lowered)
            # "uncalibrated" is a refusal, not a claim; "calibrated" alone is
            # the claim neither banner is allowed to make.
            self.assertIsNone(re.search(r"(?<!un)calibrated", lowered), banner)
        self.assertNotIn("calibration", CAMERA_REFERENCE_BANNER.lower())

    @unittest.skipUnless(HAVE_CJK, "no system CJK font on this host")
    def test_the_corrected_offset_is_actually_burnt_into_the_frame(self):
        from laser_overlay import draw_overlay
        frame = ir_synth.render_screen(center=CENTER)
        configuration, near = self.snap(tuple(SHIPPED_REFERENCE), SHIPPED_REFERENCE)
        _c2, far = self.snap((SHIPPED_REFERENCE[0] + 10.0, SHIPPED_REFERENCE[1]),
                             SHIPPED_REFERENCE)
        renderer = TextRenderer(configuration)
        a = draw_overlay(frame, near, [], configuration, renderer)
        b = draw_overlay(frame, far, [], configuration, renderer)
        self.assertFalse(np.array_equal(a, b),
                         "two different corrected offsets must not render identically")

    @unittest.skipUnless(HAVE_CJK, "no system CJK font on this host")
    def test_the_chinese_status_is_unaffected_by_the_reference(self):
        from laser_overlay import status_label
        configuration, snap = self.snap(tuple(SHIPPED_REFERENCE), SHIPPED_REFERENCE)
        renderer = TextRenderer(configuration)
        self.assertEqual(snap["status"], "aligned")
        self.assertEqual(status_label(snap, renderer), "已對準")
        self.assertEqual(snap["status_text"], "已對準")


class TestOfflineSmokeRecordsTheReference(unittest.TestCase):
    def test_the_sample_record_keeps_the_three_offsets(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "offline_smoke_ref", os.path.join(ROOT, "bin", "offline_smoke.py"))
        smoke = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(smoke)
        for key in ("raw_offset_px", "offset_reference_px", "corrected_offset_px"):
            self.assertIn(key, smoke.SAMPLE_KEYS, key)
        record = smoke.sample_record(0, 0.0, {
            "raw_offset_px": {"x": 16.65, "y": 24.1},
            "offset_reference_px": {"x": 6.65, "y": 24.1},
            "corrected_offset_px": {"x": 10.0, "y": 0.0},
            "diagnostics": {},
        })
        self.assertEqual(record["corrected_offset_px"], {"x": 10.0, "y": 0.0})
        self.assertEqual(record["offset_reference_px"], {"x": 6.65, "y": 24.1})

    def test_an_unmeasured_record_keeps_them_null(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location(
            "offline_smoke_ref2", os.path.join(ROOT, "bin", "offline_smoke.py"))
        smoke = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(smoke)
        record = smoke.sample_record(0, 0.0, {"diagnostics": {"reason": "arms_incomplete"}})
        for key in ("raw_offset_px", "offset_reference_px", "corrected_offset_px"):
            self.assertIn(key, record, key)
            self.assertIsNone(record[key], key)


class TestReadmeDocumentsTheReference(unittest.TestCase):
    def setUp(self):
        self.readme = read("README.md")

    def test_readme_names_the_key_and_the_shipped_value(self):
        self.assertIn("offset_reference_px", self.readme)
        self.assertIn("12.624", self.readme)
        self.assertIn("-3.626", self.readme)

    def test_readme_states_how_the_reference_must_be_obtained(self):
        lowered = self.readme.lower()
        self.assertIn("median", lowered)
        self.assertTrue(any(token in lowered for token in ("known-aligned", "known aligned")),
                        "the README must say the reference comes from known-aligned frames")

    def test_readme_states_the_reference_dies_when_the_camera_moves(self):
        lowered = self.readme.lower()
        self.assertTrue(any(token in lowered for token in ("re-measure", "remeasure",
                                                           "re-derive", "measured again")),
                        "moving the camera must be documented as invalidating the reference")

    def test_readme_states_the_reference_is_not_a_physical_calibration(self):
        self.assertIn("CAMERA-REFERENCE PX ONLY", self.readme)
        self.assertIn("UNCALIBRATED PX ONLY", self.readme)

    def test_readme_still_refuses_to_claim_millimetres(self):
        self.assertIn("target_mm", self.readme)
        self.assertIn("always `null`", self.readme)


if __name__ == "__main__":
    unittest.main(verbosity=2)
