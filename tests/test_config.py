"""RED-first tests for the IR-Catcher alignment config schema.

The green-spot HSV window is gone: the new detector is purely intensity based
(relative background/spot estimation), so the config must stop carrying HSV
keys and must start carrying the four-factor tolerances, the analysis fps and
the CJK font settings.
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "detector"))

from laser_config import DEFAULT_CONFIG, load_config  # noqa: E402

SHIPPED = os.path.join(ROOT, "config", "detector.json")


class TestGreenSpotKeysAreGone(unittest.TestCase):
    def test_hsv_and_green_dominance_keys_are_removed(self):
        for key in ("hsv_lower", "hsv_upper", "min_green_dominance",
                    "min_circularity", "max_aspect_ratio", "max_candidates",
                    "observed_center_normalized", "center_hit_tolerance_normalized"):
            self.assertNotIn(key, DEFAULT_CONFIG, f"{key} belongs to the retired green-spot contract")

    def test_unknown_keys_including_retired_ones_are_refused(self):
        with self.assertRaises(ValueError):
            load_config(overrides={"hsv_lower": [40, 120, 120]})


class TestAlignmentKeys(unittest.TestCase):
    def test_four_factor_tolerances_exist_with_defaults(self):
        self.assertAlmostEqual(DEFAULT_CONFIG["offset_tolerance_px"], 6.0)
        self.assertAlmostEqual(DEFAULT_CONFIG["angle_tolerance_deg"], 2.5)
        self.assertEqual(DEFAULT_CONFIG["stable_frames"], 3)

    def test_relative_brightness_keys_exist_and_no_single_absolute_spot_threshold(self):
        for key in ("spot_rel_threshold", "dark_rel_threshold", "min_dynamic_range",
                    "underexposed_bright_max", "overexposed_saturated_fraction",
                    "overexposed_background_min", "min_spot_contrast", "min_dark_contrast"):
            self.assertIn(key, DEFAULT_CONFIG, key)
        # relative fractions, not absolute 0..255 levels
        self.assertTrue(0.0 < DEFAULT_CONFIG["spot_rel_threshold"] < 1.0)
        self.assertTrue(0.0 < DEFAULT_CONFIG["dark_rel_threshold"] < 1.0)

    def test_feature_measurement_keys_exist(self):
        for key in ("min_spot_area_px", "max_spot_area_px", "hough_rho_px", "hough_theta_deg",
                    "hough_min_votes", "line_assign_max_deg", "mask_border_suppress_px"):
            self.assertIn(key, DEFAULT_CONFIG, key)

    def test_hough_angular_resolution_is_finer_than_the_angle_tolerance(self):
        # A 2.5 deg tolerance cannot be judged with a coarser accumulator step.
        self.assertLess(DEFAULT_CONFIG["hough_theta_deg"], DEFAULT_CONFIG["angle_tolerance_deg"] / 4.0)

    def test_line_assignment_window_cannot_swallow_the_neighbouring_nominal(self):
        # Nominals are 45 deg apart, so the window must stay below 22.5 deg.
        self.assertLess(DEFAULT_CONFIG["line_assign_max_deg"], 22.5)

    def test_analysis_fps_is_lower_than_output_fps(self):
        self.assertEqual(DEFAULT_CONFIG["output_fps"], 10)
        self.assertEqual(DEFAULT_CONFIG["analysis_fps"], 5)
        self.assertLessEqual(DEFAULT_CONFIG["analysis_fps"], DEFAULT_CONFIG["output_fps"])

    def test_font_path_is_configurable_and_required_by_default(self):
        self.assertIn("overlay_font_path", DEFAULT_CONFIG)
        self.assertIsNone(DEFAULT_CONFIG["overlay_font_path"], "autodetect by default")
        self.assertIs(DEFAULT_CONFIG["overlay_font_required"], True)
        self.assertGreater(DEFAULT_CONFIG["overlay_font_size_main"], DEFAULT_CONFIG["overlay_font_size_detail"])
        cfg = load_config(overrides={"overlay_font_path": "/tmp/x.ttf"})
        self.assertEqual(cfg["overlay_font_path"], "/tmp/x.ttf")


class TestValidation(unittest.TestCase):
    def test_geometry_and_fps_are_validated(self):
        for overrides in (
            {"output_width": 0}, {"output_height": -2}, {"output_width": 641},
            {"output_fps": 0}, {"analysis_fps": 0},
            {"analysis_fps": 20},  # may never exceed output_fps
        ):
            with self.assertRaises(ValueError, msg=str(overrides)):
                load_config(overrides=overrides)

    def test_tolerances_must_be_positive(self):
        for overrides in ({"offset_tolerance_px": 0}, {"offset_tolerance_px": -1},
                          {"angle_tolerance_deg": 0}, {"angle_tolerance_deg": 90.0},
                          {"stable_frames": 0}):
            with self.assertRaises(ValueError, msg=str(overrides)):
                load_config(overrides=overrides)

    def test_relative_thresholds_must_stay_inside_the_open_unit_interval(self):
        for overrides in ({"spot_rel_threshold": 0.0}, {"spot_rel_threshold": 1.0},
                          {"dark_rel_threshold": -0.2}, {"dark_rel_threshold": 1.0},
                          {"overexposed_saturated_fraction": 0.0},
                          {"overexposed_saturated_fraction": 1.5}):
            with self.assertRaises(ValueError, msg=str(overrides)):
                load_config(overrides=overrides)

    def test_contrast_gates_separate_real_features_from_a_degenerate_threshold(self):
        # Without a spot, the bright percentile collapses onto the background and
        # the relative cut would mask half the frame. The gate is what refuses it.
        for key in ("min_spot_contrast", "min_dark_contrast"):
            self.assertGreaterEqual(DEFAULT_CONFIG[key], 5, key)
            with self.assertRaises(ValueError, msg=key):
                load_config(overrides={key: 0})
            with self.assertRaises(ValueError, msg=key):
                load_config(overrides={key: 256})

    def test_hough_parameters_are_validated(self):
        for overrides in ({"hough_rho_px": 0}, {"hough_rho_px": -1},
                          {"hough_theta_deg": 0.0}, {"hough_theta_deg": 5.0},
                          {"hough_min_votes": 0},
                          {"line_assign_max_deg": 0.0}, {"line_assign_max_deg": 22.5},
                          {"mask_border_suppress_px": -1}):
            with self.assertRaises(ValueError, msg=str(overrides)):
                load_config(overrides=overrides)
        self.assertEqual(load_config(overrides={"hough_min_votes": 40})["hough_min_votes"], 40)
        self.assertEqual(load_config(overrides={"mask_border_suppress_px": 0})["mask_border_suppress_px"], 0)

    def test_retired_morphological_line_keys_are_gone(self):
        for key in ("line_kernel_px", "min_line_pixels"):
            self.assertNotIn(key, DEFAULT_CONFIG, key)

    def test_spot_area_bounds_must_be_ordered(self):
        with self.assertRaises(ValueError):
            load_config(overrides={"min_spot_area_px": 500, "max_spot_area_px": 100})

    def test_fixed_spot_neighbourhood_radius_has_a_default_and_is_validated(self):
        # Configs written before the key existed must still load, and the
        # shipped profile inherits the default rather than re-stating it.
        self.assertAlmostEqual(DEFAULT_CONFIG["fixed_spot_neighbourhood_radius_px"], 60.0)
        self.assertAlmostEqual(
            load_config(path=SHIPPED)["fixed_spot_neighbourhood_radius_px"], 60.0)
        self.assertAlmostEqual(
            load_config(overrides={"fixed_spot_neighbourhood_radius_px": 45})[
                "fixed_spot_neighbourhood_radius_px"], 45.0)
        for value in (0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError, msg=str(value)):
                load_config(overrides={"fixed_spot_neighbourhood_radius_px": value})

    def test_roi_is_still_supported_for_the_screen_region(self):
        cfg = load_config(overrides={"roi": [10, 20, 300, 200]})
        self.assertEqual(cfg["roi"], [10, 20, 300, 200])
        with self.assertRaises(ValueError):
            load_config(overrides={"roi": [10, 20, 0, 200]})


class TestShippedConfig(unittest.TestCase):
    def test_shipped_config_loads_under_the_new_schema(self):
        cfg = load_config(path=SHIPPED)
        self.assertEqual(cfg["source_url"], "rtsp://127.0.0.1:8554/cam")
        self.assertEqual(cfg["publish_url"], "rtsp://127.0.0.1:8554/laser")
        self.assertEqual((cfg["output_width"], cfg["output_height"]), (640, 640))
        self.assertEqual(cfg["output_fps"], 10)
        self.assertEqual(cfg["analysis_fps"], 5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
