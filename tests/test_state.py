"""RED-first tests for the alignment result store (contract v2).

Migrated from the retired green-spot contract. The store machinery under test is
unchanged in spirit - monotonic seq, exactly one retained JPEG bound to that
seq, read-time freshness, bounded trajectory - but the payload is now the
four-factor diagnosis, and the honesty rules are stricter:

  * a stale result may not present a status at all; it reports 無法判定
  * an unmeasured factor is null, never 0.0
  * confidence is null unless something was actually measured
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "detector"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ir_synth  # noqa: E402
from laser_config import load_config  # noqa: E402
from laser_diagnose import diagnose  # noqa: E402
from laser_features import measure_features, source_lost_features  # noqa: E402
from laser_state import CONTRACT_KEYS, CONTRACT_VERSION, DIAGNOSTIC_KEYS, LatestStore  # noqa: E402

W, H = 640, 360
CENTER = (320.0, 180.0)


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, seconds):
        self.t += seconds


def cfg(**overrides):
    base = {"roi": None}
    base.update(overrides)
    return load_config(overrides=base)


def aligned(configuration=None, streak=9):
    """A measured, in-tolerance frame."""
    configuration = configuration or cfg()
    features = measure_features(ir_synth.render_screen(center=CENTER), configuration)
    return features, diagnose(features, configuration, stable_streak=streak)


def deviated(dx=30.0, dy=0.0, configuration=None):
    configuration = configuration or cfg()
    features = measure_features(
        ir_synth.render_screen(center=CENTER, spot_offset=(dx, dy)), configuration)
    return features, diagnose(features, configuration)


def unmeasurable(configuration=None):
    configuration = configuration or cfg()
    features = measure_features(ir_synth.flat_frame(120), configuration)
    return features, diagnose(features, configuration)


def lost(configuration=None):
    configuration = configuration or cfg()
    features = source_lost_features()
    return features, diagnose(features, configuration)


class TestContract(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.cfg = cfg()
        self.store = LatestStore(self.cfg, clock=self.clock)

    def test_contract_version_is_two(self):
        self.assertEqual(CONTRACT_VERSION, 2)

    def test_contract_key_set_is_exactly_the_agreed_alignment_shape(self):
        # raw/reference/corrected were added alongside the camera-space offset
        # reference. Purely additive: `offset_px` still carries the raw
        # measurement it always did, so no existing reader changed meaning and
        # the contract version stays 2.
        self.assertEqual(
            list(CONTRACT_KEYS),
            [
                "version", "seq", "source", "capture_time_utc", "age_ms", "valid", "stale",
                "status", "status_text", "findings", "confidence",
                "spot_pixel", "intersection_pixel", "offset_px", "filtered_offset_px",
                "raw_offset_px", "offset_reference_px", "corrected_offset_px",
                "cross_a_angle_error_deg", "cross_b_angle_error_deg", "arms", "exposure",
                "diagnostics", "target_mm", "offset_mm", "calibration_id", "jpeg_url",
                "cross_detection", "knob_guidance",
            ],
        )

    def test_retired_green_spot_fields_are_gone(self):
        for key in ("pixel", "normalized", "filtered_pixel"):
            self.assertNotIn(key, CONTRACT_KEYS, f"{key} is the retired spot contract")

    def test_snapshot_before_any_frame_is_the_full_contract_and_claims_nothing(self):
        snap = self.store.snapshot()
        self.assertEqual(set(snap), set(CONTRACT_KEYS))
        self.assertEqual(snap["seq"], 0)
        self.assertFalse(snap["valid"])
        self.assertTrue(snap["stale"])
        self.assertEqual(snap["status"], "undetermined")
        self.assertEqual(snap["status_text"], "追蹤中")
        self.assertEqual(snap["findings"], [])
        self.assertIsNone(snap["confidence"])
        self.assertIsNone(snap["offset_px"])
        self.assertIsNone(snap["capture_time_utc"])
        self.assertIsNone(snap["age_ms"])
        self.assertEqual(snap["diagnostics"]["reason"], "no_result_yet")

    def test_millimetre_and_calibration_fields_are_always_null(self):
        features, diag = aligned(self.cfg)
        self.store.publish(features, diag, W, H, self.clock(), b"jpeg")
        for key in ("target_mm", "offset_mm", "calibration_id"):
            self.assertIsNone(self.store.snapshot()[key], key)
        features, diag = unmeasurable(self.cfg)
        self.store.publish(features, diag, W, H, self.clock(), b"jpeg")
        for key in ("target_mm", "offset_mm", "calibration_id"):
            self.assertIsNone(self.store.snapshot()[key], key)

    def test_measured_alignment_is_published_in_full(self):
        features, diag = aligned(self.cfg)
        self.store.publish(features, diag, W, H, self.clock(), b"jpeg")
        snap = self.store.snapshot()
        self.assertEqual(snap["version"], 2)
        self.assertEqual(snap["seq"], 1)
        self.assertEqual(snap["source"], "cam")
        self.assertTrue(snap["valid"])
        self.assertFalse(snap["stale"])
        self.assertEqual(snap["status"], "aligned")
        self.assertEqual(snap["status_text"], "已對準")
        self.assertEqual(snap["findings"], [])
        self.assertIsNotNone(snap["confidence"])
        self.assertAlmostEqual(snap["spot_pixel"]["x"], CENTER[0], delta=2.5)
        self.assertAlmostEqual(snap["intersection_pixel"]["y"], CENTER[1], delta=2.5)
        self.assertAlmostEqual(snap["offset_px"]["x"], 0.0, delta=2.5)
        self.assertEqual(sorted(snap["arms"]), ["0", "135", "45", "90"])
        self.assertEqual(snap["exposure"]["verdict"], "normal")
        self.assertEqual(set(snap["diagnostics"]), set(DIAGNOSTIC_KEYS))
        self.assertEqual(snap["diagnostics"]["frame_width"], W)
        self.assertEqual(snap["diagnostics"]["arms_found"], 4)
        self.assertEqual(snap["jpeg_url"], "/api/laser/frame.jpg?seq=1")
        self.assertTrue(snap["capture_time_utc"].endswith("Z"))

    def test_findings_are_published_with_their_chinese_text(self):
        features, diag = deviated(dx=30.0, configuration=self.cfg)
        self.store.publish(features, diag, W, H, self.clock(), b"jpeg")
        snap = self.store.snapshot()
        self.assertEqual(snap["status"], "please_adjust")
        self.assertEqual(snap["status_text"], "請調整")
        self.assertEqual(len(snap["findings"]), 1)
        self.assertEqual(snap["findings"][0]["part"], "mirror_a")
        self.assertEqual(snap["findings"][0]["part_text"], "偏轉鏡 A")
        self.assertIn("向左", snap["findings"][0]["text"])

    def test_unmeasurable_frame_publishes_nulls_not_zeroes(self):
        features, diag = unmeasurable(self.cfg)
        self.store.publish(features, diag, W, H, self.clock(), b"jpeg")
        snap = self.store.snapshot()
        self.assertFalse(snap["valid"])
        self.assertEqual(snap["status"], "undetermined")
        self.assertEqual(snap["findings"], [])
        self.assertIsNone(snap["confidence"])
        self.assertIsNone(snap["offset_px"])
        self.assertIsNone(snap["spot_pixel"])
        self.assertIsNone(snap["intersection_pixel"])
        self.assertIsNone(snap["cross_a_angle_error_deg"])
        self.assertIsNone(snap["cross_b_angle_error_deg"])
        self.assertEqual(snap["arms"], {})
        self.assertEqual(snap["diagnostics"]["reason"], "exposure_invalid")

    def test_source_lost_is_published_as_undetermined_and_never_aligned(self):
        features, diag = aligned(self.cfg)
        self.store.publish(features, diag, W, H, self.clock(), b"jpeg")
        features, diag = lost(self.cfg)
        self.store.publish(features, diag, W, H, self.clock(), b"jpeg")
        snap = self.store.snapshot()
        self.assertEqual(snap["status"], "undetermined")
        self.assertFalse(snap["valid"])
        self.assertIsNone(snap["confidence"])
        self.assertIsNone(snap["offset_px"])
        self.assertEqual(snap["diagnostics"]["reason"], "source_lost")

    def test_snapshot_is_a_defensive_copy(self):
        features, diag = deviated(dx=30.0, configuration=self.cfg)
        self.store.publish(features, diag, W, H, self.clock(), b"jpeg")
        snap = self.store.snapshot()
        snap["seq"] = 999
        snap["offset_px"]["x"] = -1
        snap["findings"].clear()
        snap["diagnostics"]["reason"] = "tampered"
        again = self.store.snapshot()
        self.assertEqual(again["seq"], 1)
        self.assertNotEqual(again["offset_px"]["x"], -1)
        self.assertEqual(len(again["findings"]), 1)
        self.assertIsNone(again["diagnostics"]["reason"])

    def test_snapshot_is_json_serialisable_with_chinese_intact(self):
        import json
        features, diag = deviated(dx=30.0, configuration=self.cfg)
        self.store.publish(features, diag, W, H, self.clock(), b"jpeg")
        text = json.dumps(self.store.snapshot(), ensure_ascii=False)
        self.assertIn('"target_mm": null', text)
        self.assertIn('"calibration_id": null', text)
        self.assertIn("請調整", text)


class TestSeqAndJpeg(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.cfg = cfg()
        self.store = LatestStore(self.cfg, clock=self.clock)
        self.features, self.diag = aligned(self.cfg)

    def test_seq_increments_monotonically_per_published_result(self):
        for expected in range(1, 6):
            self.store.publish(self.features, self.diag, W, H, self.clock(), b"x")
            self.assertEqual(self.store.current_seq, expected)
            self.assertEqual(self.store.snapshot()["seq"], expected)

    def test_jpeg_is_only_served_for_the_current_seq(self):
        self.store.publish(self.features, self.diag, W, H, self.clock(), b"first")
        self.assertEqual(self.store.jpeg_for_seq(1), b"first")
        self.store.publish(self.features, self.diag, W, H, self.clock(), b"second")
        self.assertEqual(self.store.jpeg_for_seq(2), b"second")
        self.assertIsNone(self.store.jpeg_for_seq(1), "stale seq must not be served")
        self.assertIsNone(self.store.jpeg_for_seq(3))
        self.assertIsNone(self.store.jpeg_for_seq(0))

    def test_jpeg_can_be_attached_after_the_result_is_published(self):
        snap = self.store.publish(self.features, self.diag, W, H, self.clock(), None)
        self.assertEqual(snap["seq"], 1)
        self.assertIsNone(self.store.jpeg_for_seq(1), "no frame until one is attached")
        self.assertTrue(self.store.attach_jpeg(1, b"annotated"))
        self.assertEqual(self.store.jpeg_for_seq(1), b"annotated")

    def test_attaching_to_a_superseded_seq_is_refused(self):
        self.store.publish(self.features, self.diag, W, H, self.clock(), None)
        self.store.publish(self.features, self.diag, W, H, self.clock(), None)
        self.assertFalse(self.store.attach_jpeg(1, b"late"))
        self.assertIsNone(self.store.jpeg_for_seq(1))
        self.assertIsNone(self.store.jpeg_for_seq(2))
        self.assertFalse(self.store.attach_jpeg(99, b"future"))

    def test_store_does_not_accumulate_frames(self):
        for i in range(50):
            self.store.publish(self.features, self.diag, W, H, self.clock(),
                               bytes([i % 256]) * 1000)
        self.assertEqual(self.store.stored_frame_count, 1)


class TestStale(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.cfg = cfg()
        self.store = LatestStore(self.cfg, clock=self.clock)
        self.features, self.diag = aligned(self.cfg)

    def test_age_and_stale_use_the_1000ms_threshold(self):
        self.store.publish(self.features, self.diag, W, H, self.clock(), b"x")
        self.assertEqual(self.store.snapshot()["age_ms"], 0)
        self.clock.advance(0.250)
        snap = self.store.snapshot()
        self.assertEqual(snap["age_ms"], 250)
        self.assertFalse(snap["stale"])
        self.clock.advance(0.740)  # 990ms total
        self.assertFalse(self.store.snapshot()["stale"])
        self.clock.advance(0.020)  # 1010ms total
        snap = self.store.snapshot()
        self.assertEqual(snap["age_ms"], 1010)
        self.assertTrue(snap["stale"])

    def test_stale_threshold_is_configurable(self):
        store = LatestStore(cfg(stale_ms=300), clock=self.clock)
        store.publish(self.features, self.diag, W, H, self.clock(), b"x")
        self.clock.advance(0.400)
        snap = store.snapshot()
        self.assertTrue(snap["stale"])
        self.assertEqual(snap["diagnostics"]["stale_threshold_ms"], 300)

    def test_a_stale_aligned_result_stops_claiming_to_be_aligned(self):
        self.store.publish(self.features, self.diag, W, H, self.clock(), b"x")
        self.assertEqual(self.store.snapshot()["status"], "aligned")
        self.clock.advance(5.0)
        snap = self.store.snapshot()
        self.assertTrue(snap["stale"])
        self.assertFalse(snap["valid"])
        self.assertEqual(snap["status"], "undetermined",
                         "a stale measurement must not keep reporting aligned")
        self.assertEqual(snap["status_text"], "追蹤中")
        self.assertEqual(snap["findings"], [])
        self.assertIsNone(snap["confidence"])
        self.assertIsNone(snap["offset_px"])
        self.assertEqual(snap["diagnostics"]["reason"], "stale_result")

    def test_snapshot_at_explicit_now_does_not_mutate_state(self):
        self.store.publish(self.features, self.diag, W, H, self.clock(), b"x")
        far = self.store.snapshot(now=self.clock() + 10.0)
        self.assertTrue(far["stale"])
        self.assertFalse(self.store.snapshot()["stale"])


class TestOffsetEma(unittest.TestCase):
    """The EMA smooths the reported offset; the raw measurement is kept intact."""

    def setUp(self):
        self.clock = FakeClock()
        self.cfg = cfg(ema_alpha=0.5)
        self.store = LatestStore(self.cfg, clock=self.clock)

    def publish_offset(self, dx, dy=0.0):
        features, diag = deviated(dx=dx, dy=dy, configuration=self.cfg)
        self.store.publish(features, diag, W, H, self.clock(), b"x")
        return self.store.snapshot()

    def test_first_measurement_seeds_the_filter_with_the_raw_offset(self):
        snap = self.publish_offset(30.0)
        self.assertAlmostEqual(snap["filtered_offset_px"]["x"], snap["offset_px"]["x"], places=6)

    def test_raw_and_filtered_offsets_are_preserved_separately(self):
        first = self.publish_offset(-28.0)
        second = self.publish_offset(28.0)
        self.assertGreater(second["offset_px"]["x"], 20.0, "raw must not be smoothed")
        self.assertLess(abs(second["filtered_offset_px"]["x"]),
                        abs(second["offset_px"]["x"]),
                        "filtered must lag between the two measurements")
        self.assertAlmostEqual(
            second["filtered_offset_px"]["x"],
            0.5 * second["offset_px"]["x"] + 0.5 * first["offset_px"]["x"],
            places=5,
        )

    def test_an_unmeasured_frame_does_not_feed_the_filter(self):
        seeded = self.publish_offset(30.0)
        features, diag = unmeasurable(self.cfg)
        self.store.publish(features, diag, W, H, self.clock(), b"x")
        snap = self.store.snapshot()
        self.assertIsNone(snap["offset_px"])
        self.assertIsNone(snap["filtered_offset_px"],
                          "an unmeasured frame must not report a filtered offset as current")
        # the filter itself is not corrupted: the next measurement continues
        again = self.publish_offset(30.0)
        self.assertAlmostEqual(again["filtered_offset_px"]["x"], seeded["offset_px"]["x"], delta=1.0)

    def test_filter_reseeds_after_a_long_dropout(self):
        self.publish_offset(-30.0)
        features, diag = unmeasurable(self.cfg)
        for _ in range(30):
            self.store.publish(features, diag, W, H, self.clock(), b"x")
        snap = self.publish_offset(30.0)
        self.assertAlmostEqual(snap["filtered_offset_px"]["x"], snap["offset_px"]["x"], places=5,
                               msg="filter must reseed, not drag a stale offset")

    def test_miss_streak_is_reported(self):
        features, diag = unmeasurable(self.cfg)
        for _ in range(3):
            self.store.publish(features, diag, W, H, self.clock(), b"x")
        self.assertEqual(self.store.snapshot()["diagnostics"]["miss_streak"], 3)


class TestTrajectory(unittest.TestCase):
    def test_trajectory_is_bounded_and_ordered(self):
        clock = FakeClock()
        configuration = cfg(trajectory_len=8)
        store = LatestStore(configuration, clock=clock)
        for dx in range(0, 40, 2):
            features, diag = deviated(dx=float(dx) - 20.0, configuration=configuration)
            store.publish(features, diag, W, H, clock(), b"x")
        traj = store.trajectory()
        self.assertEqual(len(traj), 8)
        self.assertLess(traj[0][0], traj[-1][0], "oldest first")
        traj.append((0, 0))
        self.assertEqual(len(store.trajectory()), 8, "trajectory() must return a copy")

    def test_unmeasured_frames_do_not_add_trajectory_points(self):
        clock = FakeClock()
        configuration = cfg()
        store = LatestStore(configuration, clock=clock)
        features, diag = aligned(configuration)
        store.publish(features, diag, W, H, clock(), b"x")
        features, diag = unmeasurable(configuration)
        store.publish(features, diag, W, H, clock(), b"x")
        self.assertEqual(len(store.trajectory()), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
