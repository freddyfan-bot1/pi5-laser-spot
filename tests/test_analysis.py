"""RED-first tests for the center-hit observation analysis.

This analysis is an *observation* of the detected spot returning near the frame
centre. It is not a geometric ground-truth claim: the camera is not calibrated
to the screen, so "near centre" means near the centre of the camera frame
within a stated normalized tolerance.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "detector"))

from laser_analysis import analyze_center_hits  # noqa: E402


def sample(t, nx, ny, valid=True, seq=None):
    return {
        "t": t,
        "seq": seq if seq is not None else int(t * 15),
        "valid": valid,
        "normalized": {"x": nx, "y": ny} if nx is not None else None,
    }


def synthetic_run(duration_s=15.0, period_s=5.0, fps=15.0, tol=0.05):
    """Spot sits near centre for ~0.9s once per period, elsewhere otherwise."""
    out = []
    n = int(duration_s * fps)
    for i in range(n):
        t = i / fps
        phase = t % period_s
        if phase >= period_s - 0.9:
            out.append(sample(t, 0.5 + tol * 0.2, 0.5 - tol * 0.2, seq=i))
        else:
            out.append(sample(t, 0.5 + 0.25, 0.5 - 0.2, seq=i))
    return out


class TestAnalysis(unittest.TestCase):
    def test_recurring_center_dwell_is_detected_once_per_cycle(self):
        report = analyze_center_hits(synthetic_run(), tolerance=0.05, expected_period_s=5.0)
        self.assertEqual(report["tolerance_normalized"], 0.05)
        self.assertEqual(report["events"], 3)
        self.assertEqual(report["samples_total"], 225)
        self.assertGreater(report["samples_valid"], 200)
        self.assertEqual(len(report["intervals_s"]), 2)
        for interval in report["intervals_s"]:
            self.assertAlmostEqual(interval, 5.0, delta=0.2)
        self.assertAlmostEqual(report["mean_interval_s"], 5.0, delta=0.2)
        self.assertGreaterEqual(report["duration_s"], 12.0)

    def test_consecutive_near_centre_samples_collapse_into_one_event(self):
        samples = [sample(i / 15.0, 0.5, 0.5, seq=i) for i in range(20)]
        report = analyze_center_hits(samples, tolerance=0.05, expected_period_s=5.0)
        self.assertEqual(report["events"], 1)
        self.assertEqual(report["intervals_s"], [])
        self.assertIsNone(report["mean_interval_s"])
        self.assertGreaterEqual(report["longest_dwell_s"], 1.2)

    def test_no_centre_observation_is_reported_honestly(self):
        samples = [sample(i / 15.0, 0.9, 0.1, seq=i) for i in range(200)]
        report = analyze_center_hits(samples, tolerance=0.05, expected_period_s=5.0)
        self.assertEqual(report["events"], 0)
        self.assertEqual(report["intervals_s"], [])
        self.assertIsNone(report["mean_interval_s"])
        self.assertFalse(report["meets_expected_period"])
        self.assertIsNotNone(report["min_distance_normalized"])

    def test_invalid_and_missing_samples_are_excluded_not_guessed(self):
        samples = synthetic_run(duration_s=15.0)
        for i in range(0, len(samples), 3):
            samples[i] = sample(samples[i]["t"], None, None, valid=False, seq=samples[i]["seq"])
        report = analyze_center_hits(samples, tolerance=0.05, expected_period_s=5.0)
        self.assertEqual(report["samples_total"], 225)
        self.assertEqual(report["samples_valid"], 150)
        self.assertEqual(report["events"], 3)

    def test_duplicate_seq_samples_are_not_double_counted(self):
        samples = synthetic_run(duration_s=15.0)
        doubled = []
        for s in samples:
            doubled.append(s)
            doubled.append(dict(s))  # same seq polled twice
        report = analyze_center_hits(doubled, tolerance=0.05, expected_period_s=5.0)
        self.assertEqual(report["samples_unique_seq"], 225)
        self.assertEqual(report["events"], 3)

    def test_tolerance_is_respected_and_reported(self):
        samples = [sample(i / 15.0, 0.5 + 0.04, 0.5, seq=i) for i in range(30)]
        loose = analyze_center_hits(samples, tolerance=0.05, expected_period_s=5.0)
        tight = analyze_center_hits(samples, tolerance=0.01, expected_period_s=5.0)
        self.assertEqual(loose["events"], 1)
        self.assertEqual(tight["events"], 0)
        self.assertEqual(tight["tolerance_normalized"], 0.01)

    def test_expected_period_check_requires_enough_duration_and_events(self):
        short = analyze_center_hits(synthetic_run(duration_s=6.0), tolerance=0.05, expected_period_s=5.0)
        self.assertFalse(short["meets_expected_period"], "6s is not enough to claim a 5s cadence")
        good = analyze_center_hits(synthetic_run(duration_s=16.0), tolerance=0.05, expected_period_s=5.0)
        self.assertTrue(good["meets_expected_period"])
        self.assertIn("observation", good["disclaimer"].lower())
        self.assertIn("not", good["disclaimer"].lower())

    def test_report_is_json_serialisable_and_claims_no_millimetres(self):
        import json
        text = json.dumps(analyze_center_hits(synthetic_run(), tolerance=0.05, expected_period_s=5.0))
        self.assertNotIn("mm", text)

    def test_empty_input_does_not_crash(self):
        report = analyze_center_hits([], tolerance=0.05, expected_period_s=5.0)
        self.assertEqual(report["samples_total"], 0)
        self.assertEqual(report["events"], 0)
        self.assertFalse(report["meets_expected_period"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
