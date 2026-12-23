"""Evidence lock for the current-view fixed-米 camera calibration.

The camera was physically re-aimed on 2026-12-16. The earlier calibration
(fixed intersection [309.5, 268.5], offset reference [-3.599, -2.640], measured
on /tmp/pi5-formal-fixed-mi-1797342319.mp4) describes the old view and is
retired here; nothing below reuses it.

Evidence clip (local capture of the current WebRTC /cam view, RTSP over TCP):
  /tmp/pi5-current-webrtc-calibration/cam-20261216T005551Z.mp4
  sha256 8a6287b26eaf7088249d4278e9d42bb31bc8f9c65780fa1a1c0c9ae8a452b7ec
  1280x720 H.264, 39.90 s, 1197 frames, processed through the production
  640x640 letterbox.

Fixed intersection: the 米 separator intersection measured directly in every
dwell frame (all eight separators visible): median (289.51, 274.793), sigma
<= 0.041 px over 177 frames in five dwell windows. The silver-ring outer
ellipse centre (294.003, 274.879; axes 250.5 x 265.5) is 4.5 px to the right of
it - perspective tilt plus ring glare - so the ring is a cross-check only.

Offset reference: green_excess spot (union of all green components, because
the fixed separators cut the glow into eight petals) minus that intersection,
5 samples at 0.2 s around the middle of each of 5 aligned dwell windows.
"""
import json
import os
import statistics
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "detector"))

from laser_config import load_config  # noqa: E402

SHIPPED_PATH = os.path.join(ROOT, "config", "detector.json")
FIXED_INTERSECTION = [289.51, 274.793]
RETIRED_FIXED_INTERSECTION = [309.5, 268.5]
RETIRED_OFFSET_REFERENCE = [-3.599, -2.640]
NOMINAL_ARMS = [0.0, 45.0, 90.0, 135.0]
# The explicit legacy fixed-米 profile this calibration describes.
LEGACY_FIXED_PROFILE = {
    "reference_mode": "fixed_intersection",
    "fixed_intersection_px": FIXED_INTERSECTION,
    "offset_reference_px": [0.308, -1.703],
    "spot_color_mode": "green_excess",
    "adjustable_crosses": False,
}
# Every green-excess pixel seen over the whole recording, processing pixels.
GREEN_EXTENT = {"x_min": 238, "y_min": 240, "x_max": 342, "y_max": 313}

# (video time s, raw offset = green_excess union centroid - fixed intersection)
DWELL_OBSERVATIONS = (
    (0.0667, (0.316, -1.720)),
    (0.2667, (0.299, -1.663)),
    (0.4667, (0.342, -1.674)),
    (0.6667, (0.361, -1.769)),
    (0.8667, (0.111, -1.861)),
    (9.0999, (0.422, -1.630)),
    (9.2999, (0.305, -1.668)),
    (9.4999, (0.242, -1.761)),
    (9.6999, (0.252, -1.727)),
    (9.8999, (0.406, -1.686)),
    (19.1331, (0.380, -1.686)),
    (19.3331, (0.280, -1.711)),
    (19.5331, (0.266, -1.707)),
    (19.7331, (0.394, -1.739)),
    (19.9331, (0.339, -1.669)),
    (29.1664, (0.279, -1.734)),
    (29.3664, (0.277, -1.672)),
    (29.5664, (0.308, -1.690)),
    (29.7664, (0.304, -1.779)),
    (29.9664, (0.300, -1.737)),
    (38.6996, (0.321, -1.732)),
    (38.8996, (0.301, -1.703)),
    (39.0996, (0.370, -1.584)),
    (39.3329, (0.356, -1.654)),
    (39.5329, (0.380, -1.667)),
)


def window_of(t):
    return int(round(t / 10.0))


def median_offset_reference():
    return [round(statistics.median(obs[1][axis] for obs in DWELL_OBSERVATIONS), 3)
            for axis in (0, 1)]


def shipped_json():
    with open(SHIPPED_PATH, "r", encoding="utf-8") as handle:
        return json.load(handle)


class TestCurrentViewEvidence(unittest.TestCase):
    def test_five_ten_second_dwell_windows_were_observed(self):
        self.assertEqual({window_of(t) for t, _ in DWELL_OBSERVATIONS}, {0, 1, 2, 3, 4})
        self.assertEqual(len(DWELL_OBSERVATIONS), 25)

    def test_each_window_median_repeats_near_the_global_median(self):
        wanted = median_offset_reference()
        for window in range(5):
            points = [o for t, o in DWELL_OBSERVATIONS if window_of(t) == window]
            per_window = [statistics.median(p[axis] for p in points) for axis in (0, 1)]
            self.assertLess(abs(per_window[0] - wanted[0]), 0.15)
            self.assertLess(abs(per_window[1] - wanted[1]), 0.15)

    # The shipped profile now measures against the dynamic silver-ring centre
    # (tests/test_silver_ring_reference.py), whose formal offset reference is
    # [0, 0]. The fixed-米 calibration below stays locked to its evidence as the
    # explicit legacy `fixed_intersection` profile.
    def test_legacy_offset_is_the_twenty_five_sample_component_median(self):
        wanted = median_offset_reference()
        self.assertEqual(wanted, [0.308, -1.703])
        legacy = load_config(overrides=LEGACY_FIXED_PROFILE)
        self.assertEqual(legacy["offset_reference_px"], wanted)
        # 2026-12-18 dwell calibration of the ring profile (y only).
        self.assertEqual([float(v) for v in shipped_json()["offset_reference_px"]], [-0.9, -3.2])

    def test_legacy_fixed_intersection_is_the_measured_current_mi_centre(self):
        legacy = load_config(overrides=LEGACY_FIXED_PROFILE)
        self.assertEqual(legacy["reference_mode"], "fixed_intersection")
        self.assertEqual(legacy["fixed_intersection_px"], FIXED_INTERSECTION)
        data = shipped_json()
        self.assertEqual(data["reference_mode"], "silver_ring")
        self.assertIsNone(data["fixed_intersection_px"])
        self.assertEqual([float(v) for v in data["arm_reference_angles_deg"]], NOMINAL_ARMS)
        self.assertIs(data["adjustable_crosses"], False)

    def test_the_pre_move_calibration_is_not_reused(self):
        data = shipped_json()
        self.assertNotEqual(data["fixed_intersection_px"], RETIRED_FIXED_INTERSECTION)
        self.assertNotEqual([float(v) for v in data["offset_reference_px"]],
                            RETIRED_OFFSET_REFERENCE)
        self.assertNotEqual(LEGACY_FIXED_PROFILE["fixed_intersection_px"],
                            RETIRED_FIXED_INTERSECTION)

    def test_shipped_roi_contains_every_green_pixel_of_the_current_view(self):
        x, y, w, h = shipped_json()["roi"]
        self.assertLessEqual(x, GREEN_EXTENT["x_min"])
        self.assertLessEqual(y, GREEN_EXTENT["y_min"])
        self.assertGreaterEqual(x + w, GREEN_EXTENT["x_max"] + 1)
        self.assertGreaterEqual(y + h, GREEN_EXTENT["y_max"] + 1)
        # The fixed intersection itself must sit inside the analysed region.
        self.assertTrue(x <= FIXED_INTERSECTION[0] < x + w)
        self.assertTrue(y <= FIXED_INTERSECTION[1] < y + h)

    def test_shipped_spot_uses_green_excess_not_gray_receiver_luminance(self):
        loaded = load_config(path=SHIPPED_PATH)
        self.assertEqual(loaded["spot_color_mode"], "green_excess")
        self.assertAlmostEqual(loaded["spot_green_excess_min"], 40.0)

    def test_operational_thresholds_are_unchanged(self):
        shipped = load_config(path=SHIPPED_PATH)
        self.assertLessEqual(shipped["offset_tolerance_px"], 6.0)  # never relaxed above 6.0; shipped profile tightened to 4.0 on 2026-12-18
        self.assertAlmostEqual(shipped["min_alignment_confidence"], 0.20)
        self.assertEqual(shipped["morph_close_px"], 3)
        self.assertEqual(shipped["output_fps"], 10)
        self.assertEqual(shipped["analysis_fps"], 5)


class TestReadmeDocumentsCurrentCalibration(unittest.TestCase):
    def setUp(self):
        with open(os.path.join(ROOT, "README.md"), "r", encoding="utf-8") as handle:
            self.readme = handle.read()

    def test_readme_names_the_fixed_centre_offset_reference_and_roi(self):
        for value in ("289.51", "274.793", "0.308", "-1.703", "[25, 140, 405, 320]"):
            self.assertIn(value, self.readme)

    def test_readme_scopes_the_evidence(self):
        for marker in ("fixed", "green_excess", "25", "petal",
                       "8a6287b26eaf7088249d4278e9d42bb31bc8f9c65780fa1a1c0c9ae8a452b7ec"):
            self.assertIn(marker, self.readme)
        self.assertIn("CAMERA-REFERENCE PX ONLY", self.readme)
        self.assertRegex(self.readme, r"(?i)re-?measured")
        self.assertRegex(self.readme, r"(?i)not\s+a\s+physical")


if __name__ == "__main__":
    unittest.main(verbosity=2)
