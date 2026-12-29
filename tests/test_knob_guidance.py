"""Knob guidance: mapping, single step, trust gates, publication."""
import os
import sys
import unittest
from unittest import mock

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "detector"))

from laser_config import DEFAULT_CONFIG, load_config  # noqa: E402
from laser_diagnose import diagnose  # noqa: E402
from laser_exposure import assess_exposure  # noqa: E402
from laser_features import FrameFeatures  # noqa: E402
from laser_guidance import knob_guidance  # noqa: E402
from laser_overlay import knob_labels  # noqa: E402
from laser_state import LatestStore  # noqa: E402


def cfg(**guide):
    return load_config(overrides={
        "reference_mode": "silver_ring", "spot_color_mode": "green_excess",
        "offset_tolerance_px": 3.0, "ring_max_step_px": 2.0, "adjustable_crosses": False,
        "knob_guidance": {"enabled": True, **guide}})


def features(dx, dy, locked=True, quality=0.8):
    return FrameFeatures(
        exposure=assess_exposure(None, cfg()), spot=(300.0 + dx, 300.0 + dy), spot_area_px=900.0,
        intersection=(300.0, 300.0), lines={}, cross_a_error_deg=None, cross_b_error_deg=None,
        offset_px=(dx, dy), measured=True, reason=None,
        reference={"locked": locked, "ring": {"quality": quality}})


def turns(dx, dy, config=None, **kwargs):
    config = config or cfg()
    measured = features(dx, dy, **kwargs)
    return knob_guidance(measured, diagnose(measured, config), config)


class TestGuidance(unittest.TestCase):
    def test_each_direction_names_the_agreed_knob(self):
        for offset, expected in (((5, 0), ("A-X", "CCW", "left")), ((-5, 0), ("A-X", "CW", "right")),
                                 ((0, 5), ("B-Y", "CCW", "up")), ((0, -5), ("B-Y", "CW", "down"))):
            with self.subTest(offset=offset):
                [turn] = turns(*offset)
                self.assertEqual((turn["knob"], turn["rotation"], turn["target_direction"]), expected)

    def test_published_shape(self):
        self.assertEqual(turns(12.0, -8.0), [{
            "mirror": "A", "knob": "A-X", "position": "upper_right", "rotation": "CCW",
            "target_direction": "left", "mapping_profile": "simulator", "mapping_verified": False,
            "message": "請逆時針微調偏轉鏡 A 右上方旋鈕"}])

    def test_tolerance_edge_gives_no_turn(self):
        for offset in ((3, 3), (-3, -3), (0, 0)):
            self.assertEqual(turns(*offset), [])

    def test_larger_axis_first_and_x_wins_a_tie(self):
        self.assertEqual([t["knob"] for t in turns(4, -9)], ["B-Y"])
        self.assertEqual([t["knob"] for t in turns(-6, 6)], ["A-X"])
        both = cfg(single_step_adjustment=False)
        self.assertEqual([t["knob"] for t in turns(4, -9, both)], ["B-Y", "A-X"])

    def test_mapping_can_be_reversed(self):
        mapping = {"x": {"knob": "B-X", "cw_direction": "left", "ccw_direction": "right"},
                   "y": DEFAULT_CONFIG["knob_guidance"]["active_mapping"]["y"]}
        [turn] = turns(5, 0, cfg(active_mapping=mapping))
        self.assertEqual((turn["mirror"], turn["knob"], turn["rotation"]), ("B", "B-X", "CW"))

    def test_mockup_profile_follows_the_measured_screws(self):
        # Measured on the mockup 2026-12-29 (/cam image): A1 CW left, B2 CW up.
        mockup = cfg(profile="mockup", verified=True)
        for offset, expected in (((5, 0), ("A1", "CW", "left")), ((-5, 0), ("A1", "CCW", "right")),
                                 ((0, 5), ("B2", "CW", "up")), ((0, -5), ("B2", "CCW", "down"))):
            with self.subTest(offset=offset):
                [turn] = turns(*offset, mockup)
                self.assertEqual((turn["knob"], turn["rotation"], turn["target_direction"]), expected)
        self.assertEqual(turns(12.0, -8.0, mockup), [{
            "mirror": "A", "knob": "A1", "position": "near", "rotation": "CW",
            "target_direction": "left", "mapping_profile": "mockup", "mapping_verified": True,
            "message": "請順時針微調偏轉鏡 A 靠近使用者的旋鈕（A1）"}])
        self.assertEqual(turns(9, 0, cfg(profile="mockup")), [])   # silent until verified

    def test_simulator_mapping_cannot_leak_into_the_mockup_profile(self):
        with self.assertRaises(ValueError):
            cfg(profile="mockup", active_mapping=DEFAULT_CONFIG["knob_guidance"]["active_mapping"])

    def test_untrusted_cases_give_nothing(self):
        self.assertEqual(turns(9, 0, cfg(enabled=False)), [])
        self.assertEqual(turns(9, 0, cfg(profile="real_mirrors")), [])
        self.assertEqual(turns(9, 0, locked=False), [])
        self.assertEqual(turns(9, 0, quality=0.1), [])
        [turn] = turns(9, 0, cfg(profile="real_mirrors", verified=True))
        self.assertTrue(turn["mapping_verified"])


class TestPublication(unittest.TestCase):
    def test_snapshot_carries_turns_and_drops_them_when_stale(self):
        now = [1000.0]
        config = cfg()
        store = LatestStore(config, clock=lambda: now[0])
        self.assertEqual(store.snapshot()["knob_guidance"], [])
        measured = features(9, 4)
        snapshot = store.publish(measured, diagnose(measured, config), 640, 640, now[0])
        self.assertEqual([t["knob"] for t in snapshot["knob_guidance"]], ["A-X"])
        self.assertEqual(len(snapshot["findings"]), 2)
        renderer = mock.Mock(label=lambda zh, en: zh)
        self.assertEqual(knob_labels(snapshot, renderer), ["請逆時針微調偏轉鏡 A 右上方旋鈕（未驗證）"])
        now[0] += 5
        self.assertEqual(store.snapshot()["knob_guidance"], [])


class TestConfig(unittest.TestCase):
    def test_bad_blocks_are_refused(self):
        x = DEFAULT_CONFIG["knob_guidance"]["active_mapping"]["x"]
        y = DEFAULT_CONFIG["knob_guidance"]["active_mapping"]["y"]
        for bad in (None, {"typo": 1}, {"verified": 1}, {"profile": ""}, {"profile": []}, {"mode": "matrix"},
                    {"physical_knobs": {"A-X": {"mirror": "C", "position": "upper_right"}}},
                    {"active_mapping": {"x": x}},
                    {"active_mapping": {"x": {**x, "knob": "Z"}, "y": y}},
                    {"active_mapping": {"x": {**x, "ccw_direction": "right"}, "y": y}}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                load_config(overrides={"knob_guidance": bad})

    def test_shipped_profile_is_the_unverified_simulator_mapping(self):
        guide = load_config(os.path.join(ROOT, "config", "detector.json"))["knob_guidance"]
        self.assertEqual((guide["enabled"], guide["profile"], guide["verified"]),
                         (True, "simulator", False))
        self.assertEqual(guide["active_mapping"], DEFAULT_CONFIG["knob_guidance"]["active_mapping"])


if __name__ == "__main__":
    unittest.main()
