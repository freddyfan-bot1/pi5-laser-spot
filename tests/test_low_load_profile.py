"""RED-first tests for the bounded low-load /laser processing profile."""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "detector"))

from laser_config import load_config  # noqa: E402
from laser_main import prepare_processing_frame  # noqa: E402


class TestLowLoadProfile(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(path=os.path.join(ROOT, "config", "detector.json"))

    def test_default_profile_is_640x640_at_10fps_and_800k(self):
        self.assertEqual(self.cfg["output_width"], 640)
        self.assertEqual(self.cfg["output_height"], 640)
        self.assertEqual(self.cfg["output_fps"], 10)
        self.assertEqual(self.cfg["bitrate"], "800k")
        # Expanded just enough to contain both recorded silver-ring poses; this
        # does not change the bounded 640x640 processing/output profile.
        self.assertEqual(self.cfg["roi"], [20, 120, 470, 360])
        self.assertEqual(self.cfg["arm_min_votes_frac"], 0.25)

    def test_source_frame_is_downscaled_before_detection_and_overlay(self):
        source = np.zeros((720, 1280, 3), dtype=np.uint8)
        source[360, 640] = (0, 255, 0)
        result = prepare_processing_frame(source, self.cfg)
        self.assertEqual(result.shape, (640, 640, 3))
        self.assertEqual(result.dtype, np.uint8)
        self.assertFalse(np.shares_memory(source, result))
        # Preserve the complete 16:9 camera view and letterbox it into the
        # square output instead of stretching or cropping it.
        self.assertTrue(np.all(result[:140] == 0))
        self.assertTrue(np.all(result[500:] == 0))
        self.assertGreater(int(result[320, 320, 1]), 0)

    def test_matching_geometry_is_still_contiguous_and_safe_for_ffmpeg(self):
        source = np.zeros((640, 640, 3), dtype=np.uint8)
        result = prepare_processing_frame(source, self.cfg)
        self.assertEqual(result.shape, (640, 640, 3))
        self.assertTrue(result.flags["C_CONTIGUOUS"])

    def test_invalid_frame_shape_fails_closed(self):
        for source in (None, np.zeros((360, 640), dtype=np.uint8), np.zeros((0, 0, 3), dtype=np.uint8)):
            with self.assertRaises(ValueError):
                prepare_processing_frame(source, self.cfg)


if __name__ == "__main__":
    unittest.main(verbosity=2)
