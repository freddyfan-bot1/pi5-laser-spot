"""RED-first tests for the live-camera dwell the shipped references are measured from.

Where the numbers come from
---------------------------
Three aligned-dwell observations of the deployed camera/screen pair, one per
animation cycle. Each cycle runs a *different* drift plan, so the fact that the
rig reads the same thing in all three is what makes the state a dwell rather
than a coincidence of one trajectory:

    t = 4.4000 s   raw offset (7.390, 24.675) px
    t = 13.3999 s  raw offset (7.436, 24.639) px
    t = 23.3998 s  raw offset (7.423, 24.678) px

with the per-slot camera angles recorded alongside them (0/45/90/135).

The 13.4 -> 23.4 pair is ten seconds apart and differs by 0.041 px of offset and
0.069 deg summed over all four arms. A repeat that tight, across two different
drift plans, is the evidence that the three observations describe one repeated
physical state and not three unrelated samples.

What is asserted here
---------------------
The shipped `offset_reference_px` and `arm_reference_angles_deg` are the
*component-wise median* of those three observations - computed here, not
copied - and the tolerances, the arm history and the confidence floor they are
measured against are untouched.

These remain camera pixels and camera angles of one camera position:
`CAMERA-REFERENCE PX ONLY`. Nothing here is a physical calibration, a mirror
angle or a millimetre, and the dwell is not attributed to any single cause.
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

# The nominal arm slots, in the order the reference is indexed by.
SLOTS = (0.0, 45.0, 90.0, 135.0)

# One observation per animation cycle: (t_seconds, raw offset px, arms by slot).
DWELL_OBSERVATIONS = (
    (4.4000, (7.390, 24.675), {0.0: 177.854, 45.0: 44.688, 90.0: 96.419, 135.0: 137.673}),
    (13.3999, (7.436, 24.639), {0.0: 177.810, 45.0: 44.557, 90.0: 96.586, 135.0: 137.638}),
    (23.3998, (7.423, 24.678), {0.0: 177.854, 45.0: 44.557, 90.0: 96.570, 135.0: 137.629}),
)


def median_offset_reference():
    """Component-wise median raw offset over the dwell observations."""
    return [statistics.median([obs[1][axis] for obs in DWELL_OBSERVATIONS])
            for axis in (0, 1)]


def median_arm_reference():
    """Per-slot median camera angle over the dwell observations."""
    return [statistics.median([obs[2][slot] for obs in DWELL_OBSERVATIONS])
            for slot in SLOTS]


def read(rel):
    with open(os.path.join(ROOT, rel), "r", encoding="utf-8") as handle:
        return handle.read()


def shipped_json():
    return json.loads(read("config/detector.json"))


class TestTheDwellObservationsAreOneRepeatedState(unittest.TestCase):
    """Why these three observations may be medianed together at all."""

    def test_three_cycles_were_observed(self):
        self.assertEqual(len(DWELL_OBSERVATIONS), 3)
        times = [obs[0] for obs in DWELL_OBSERVATIONS]
        self.assertEqual(times, sorted(times))

    def test_the_ten_second_pair_repeats_to_a_twentieth_of_a_pixel(self):
        """13.4 s -> 23.4 s, two different drift plans, the same reading."""
        _, (x1, y1), _ = DWELL_OBSERVATIONS[1]
        _, (x2, y2), _ = DWELL_OBSERVATIONS[2]
        distance = ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5
        self.assertLess(distance, 0.05, f"offset repeat {distance:.4f} px")

    def test_the_ten_second_pair_repeats_to_a_tenth_of_a_degree_over_four_arms(self):
        _, _, arms1 = DWELL_OBSERVATIONS[1]
        _, _, arms2 = DWELL_OBSERVATIONS[2]
        summed = sum(abs(arms2[slot] - arms1[slot]) for slot in SLOTS)
        self.assertLess(summed, 0.1, f"summed arm repeat {summed:.4f} deg")


class TestShippedReferencesAreTheDwellMedians(unittest.TestCase):
    """The shipped config is the median of the observations, not a hand pick."""

    def test_the_shipped_offset_reference_is_the_component_wise_median(self):
        wanted = median_offset_reference()
        self.assertEqual(wanted, [7.423, 24.675])
        self.assertEqual([float(v) for v in shipped_json()["offset_reference_px"]], wanted)
        loaded = load_config(path=SHIPPED_PATH)["offset_reference_px"]
        for got, want in zip(loaded, wanted):
            self.assertAlmostEqual(got, want, places=6)

    def test_the_shipped_arm_reference_is_the_per_slot_median(self):
        wanted = median_arm_reference()
        self.assertEqual(wanted, [177.854, 44.557, 96.570, 137.638])
        self.assertEqual([float(v) for v in shipped_json()["arm_reference_angles_deg"]],
                         wanted)
        loaded = load_config(path=SHIPPED_PATH)["arm_reference_angles_deg"]
        for got, want in zip(loaded, wanted):
            self.assertAlmostEqual(got, want, places=6)

    def test_a_median_not_a_mean_so_one_observation_cannot_move_it(self):
        for index, slot in enumerate(SLOTS):
            observed = [obs[2][slot] for obs in DWELL_OBSERVATIONS]
            self.assertIn(median_arm_reference()[index], observed,
                          "a median of three must be one of the observed values")

    def test_the_thresholds_the_reference_is_measured_against_are_untouched(self):
        shipped = load_config(path=SHIPPED_PATH)
        self.assertAlmostEqual(shipped["offset_tolerance_px"], 6.0)
        self.assertAlmostEqual(shipped["angle_tolerance_deg"], 2.5)
        self.assertAlmostEqual(shipped["min_alignment_confidence"], 0.20)
        self.assertEqual(shipped["arm_history_frames"], 2)
        self.assertEqual(shipped["output_fps"], 10)
        self.assertEqual(shipped["analysis_fps"], 5)


class TestReadmeDocumentsTheLiveDwell(unittest.TestCase):
    """The README has to say where the shipped numbers came from, and no more."""

    def setUp(self):
        self.readme = read("README.md")

    def test_readme_names_the_shipped_offset_and_arm_references(self):
        for value in ("7.423", "24.675", "177.854", "44.557", "96.570", "137.638"):
            self.assertIn(value, self.readme, f"README must name {value}")

    def test_readme_names_the_three_dwell_observations_it_medianed(self):
        for marker in ("4.4", "13.4", "23.4"):
            self.assertIn(marker, self.readme, f"README must name cycle {marker}s")
        self.assertRegex(self.readme, r"(?i)median")

    def test_readme_explains_why_the_repeat_is_dwell_evidence(self):
        """Different drift plans reading the same thing is the whole argument."""
        self.assertRegex(self.readme, r"(?i)drift plan")
        self.assertRegex(self.readme, r"(?i)0\.041\s*px")
        self.assertRegex(self.readme, r"(?i)0\.069")

    def test_readme_records_what_the_earlier_value_actually_was(self):
        """40.370 was an earlier, non-common dwell selection - not the camera moving."""
        self.assertIn("40.370", self.readme)
        window = self.readme[self.readme.index("40.370") - 900:
                             self.readme.index("40.370") + 900]
        self.assertRegex(window,
                         r"(?is)not\b.{0,160}?(camera|rig)\s+(movement|moved|motion)")

    def test_readme_claims_no_physical_angle_and_no_calibration(self):
        self.assertIn("CAMERA-REFERENCE PX ONLY", self.readme)
        self.assertRegex(self.readme, r"(?i)not\s+a\s+physical")
        self.assertRegex(self.readme, r"(?i)re-?measured")

    def test_readme_does_not_attribute_the_dwell_to_a_single_cause(self):
        """No "the cause is X" claim: a repeated reading names no mechanism."""
        self.assertNotRegex(self.readme, r"(?i)proves\s+the\s+camera")
        self.assertNotRegex(self.readme, r"(?i)the\s+only\s+explanation")


if __name__ == "__main__":
    unittest.main(verbosity=2)
