"""RED-first tests for `bin/offline_smoke.py`.

README advertises an offline smoke run over a recorded clip. It is a wiring and
fail-closed check, not an accuracy measurement: a recorded clip carries no
ground truth, so the script must say so in its own output and must never be
able to report a pass by relaxing a threshold.

What these tests pin down:

  * The script reads frame pixels and drives the *production* path
    (FrameProcessor / LatestStore / TextRenderer). It may not carry its own
    copy of the measurement or the diagnosis.
  * Sampling is ordered and derived from the clip's own fps, not from a clock,
    a seed or a UI slider.
  * Unmeasured fields stay `null` in the JSONL - never 0.0, never dropped.
  * A clip the detector cannot judge is still exit 0: fail-closed is the
    correct answer. Only an unreadable clip (or one with no frames) is nonzero.
"""
import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import unittest

import cv2
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "detector"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ir_synth  # noqa: E402
from laser_diagnose import STATUS_TEXT_ZH  # noqa: E402
from laser_state import CONTRACT_VERSION, DIAGNOSTIC_KEYS  # noqa: E402
from laser_text_cjk import FONT_CANDIDATES  # noqa: E402

SCRIPT = os.path.join(ROOT, "bin", "offline_smoke.py")
SHIPPED_CONFIG = os.path.join(ROOT, "config", "detector.json")
# The dev host's own CJK font. The shipped config names the Pi's, which is why
# the script has to accept an override instead of hard-coding either one.
LOCAL_FONT = next((p for p in FONT_CANDIDATES if os.path.isfile(p)), None)


def load_script():
    """Import the CLI as a module, the way its own unit tests must."""
    spec = importlib.util.spec_from_file_location("offline_smoke", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def write_clip(path, frames, fps):
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), float(fps),
                             (frames[0].shape[1], frames[0].shape[0]))
    assert writer.isOpened(), "test host cannot encode mp4v"
    for frame in frames:
        writer.write(frame)
    writer.release()


def aligned_clip_frames(count=12):
    """A composed screen, drifting a little, so the clip is not a still."""
    return [ir_synth.render_screen(size=(640, 360), spot_offset=(0.4 * i, 0.0))
            for i in range(count)]


def run_cli(args):
    return subprocess.run([sys.executable, SCRIPT] + args, cwd=ROOT,
                          capture_output=True, text=True)


class TestArtifact(unittest.TestCase):
    def test_the_script_readme_advertises_exists_and_is_executable(self):
        self.assertTrue(os.path.isfile(SCRIPT), "README documents bin/offline_smoke.py")
        self.assertTrue(os.access(SCRIPT, os.X_OK), "must be runnable")

    def test_readme_documents_the_offline_smoke_entry_point(self):
        with open(os.path.join(ROOT, "README.md"), "r", encoding="utf-8") as handle:
            readme = handle.read()
        self.assertIn("bin/offline_smoke.py", readme)

    def test_script_compiles(self):
        self.assertEqual(subprocess.run([sys.executable, "-m", "py_compile", SCRIPT]).returncode, 0)


class TestUsesTheProductionPath(unittest.TestCase):
    def setUp(self):
        with open(SCRIPT, "r", encoding="utf-8") as handle:
            self.source = handle.read()

    def test_it_drives_the_shipped_pipeline_objects(self):
        for name in ("FrameProcessor", "LatestStore", "TextRenderer", "prepare_processing_frame",
                     "load_config"):
            self.assertIn(name, self.source, f"{name} is the production path")

    def test_repo_detector_precedes_the_optional_deployed_fallback(self):
        self.assertIn("REPO_DETECTOR", self.source)
        self.assertIn("if os.path.isdir(REPO_DETECTOR)", self.source)
        self.assertIn('sys.path.insert(0, "/opt/pi5-laser-spot/detector")', self.source)
        self.assertNotIn(
            'sys.path.insert(0, REPO_DETECTOR)\nsys.path.insert(0, "/opt/pi5-laser-spot/detector")',
            self.source,
            "an unconditional final insert silently replaces candidate code with deployed code",
        )

    def test_it_does_not_carry_its_own_measurement_or_diagnosis(self):
        # The whole point is to exercise the deployed algorithm. A second copy
        # of the feature extraction here could pass while the service is broken.
        for token in ("HoughLines", "connectedComponentsWithStats", "cv2.threshold",
                      "measure_features(", "measure_spot(", "measure_arms(",
                      "intersect_lines(", "diagnose(", "AlignmentTracker("):
            self.assertNotIn(token, self.source, f"{token} belongs to detector/, not this script")

    def test_it_reads_no_browser_state_no_seed_and_no_wall_clock(self):
        # Sampling and freshness are driven by the clip's own timestamps, so a
        # rerun over the same file is identical.
        for token in ("motion.js", "slider", "seed", "random", "time.time",
                      "datetime.now", "urllib"):
            self.assertNotIn(token, self.source, f"{token} must not influence the smoke run")


class TestCli(unittest.TestCase):
    def setUp(self):
        self.module = load_script()

    def test_documented_flags_and_defaults(self):
        args = self.module.build_parser().parse_args(["clip.mp4", "--out", "d"])
        self.assertEqual(args.input, "clip.mp4")
        self.assertEqual(args.out, "d")
        self.assertEqual(args.sample_fps, 5.0)
        self.assertIsNone(args.config)

    def test_out_is_required(self):
        with self.assertRaises(SystemExit):
            self.module.build_parser().parse_args(["clip.mp4"])

    def test_sample_fps_and_config_are_accepted(self):
        args = self.module.build_parser().parse_args(
            ["clip.mp4", "--out", "d", "--sample-fps", "2", "--config", SHIPPED_CONFIG])
        self.assertEqual(args.sample_fps, 2.0)
        self.assertEqual(args.config, SHIPPED_CONFIG)

    def test_font_can_be_overridden_without_editing_the_shipped_config(self):
        # The shipped JSON names the Pi's font. Running the smoke on a dev host
        # must not require rewriting it.
        args = self.module.build_parser().parse_args(
            ["clip.mp4", "--out", "d", "--font", "/f.ttf"])
        self.assertEqual(args.font, "/f.ttf")


class TestSampling(unittest.TestCase):
    def setUp(self):
        self.module = load_script()

    def test_sampling_is_ordered_strictly_increasing_and_in_range(self):
        indices = self.module.sample_frame_indices(638, 30.0, 5.0)
        self.assertEqual(indices, sorted(indices))
        self.assertEqual(len(set(indices)), len(indices))
        self.assertEqual(indices[0], 0)
        self.assertLess(indices[-1], 638)

    def test_thirty_fps_sampled_at_five_fps_takes_every_sixth_frame(self):
        self.assertEqual(self.module.sample_frame_indices(19, 30.0, 5.0), [0, 6, 12, 18])

    def test_sampling_faster_than_the_clip_takes_every_frame(self):
        self.assertEqual(self.module.sample_frame_indices(4, 10.0, 30.0), [0, 1, 2, 3])

    def test_an_empty_or_unknown_clip_yields_no_samples(self):
        self.assertEqual(self.module.sample_frame_indices(0, 30.0, 5.0), [])
        self.assertEqual(self.module.sample_frame_indices(-1, 30.0, 5.0), [])

    def test_annotated_picks_are_first_middle_and_last(self):
        self.assertEqual(self.module.annotated_picks(0), [])
        self.assertEqual(self.module.annotated_picks(1), [0])
        self.assertEqual(self.module.annotated_picks(2), [0, 1])
        self.assertEqual(self.module.annotated_picks(107), [0, 53, 106])
        picks = self.module.annotated_picks(9)
        self.assertEqual(picks, [0, 4, 8])


class TestRecordKeepsNulls(unittest.TestCase):
    def setUp(self):
        self.module = load_script()

    def _snapshot(self, **overrides):
        snap = {
            "version": CONTRACT_VERSION, "seq": 3, "status": "undetermined",
            "status_text": STATUS_TEXT_ZH["undetermined"], "valid": False, "stale": False,
            "findings": [], "confidence": None, "spot_pixel": None,
            "intersection_pixel": None, "offset_px": None, "filtered_offset_px": None,
            "cross_a_angle_error_deg": None, "cross_b_angle_error_deg": None,
            "arms": {}, "exposure": {"verdict": "ok", "usable": True},
            "diagnostics": {key: None for key in DIAGNOSTIC_KEYS},
        }
        snap["diagnostics"]["reason"] = "no_spot"
        snap.update(overrides)
        return snap

    def test_every_required_field_is_present(self):
        record = self.module.sample_record(7, 1.4, self._snapshot())
        for key in ("sample_index", "video_time_s", "status", "status_text",
                    "valid", "reason", "findings"):
            self.assertIn(key, record, key)
        self.assertEqual(record["sample_index"], 7)
        self.assertAlmostEqual(record["video_time_s"], 1.4)
        self.assertEqual(record["status"], "undetermined")
        self.assertEqual(record["status_text"], STATUS_TEXT_ZH["undetermined"])
        self.assertIs(record["valid"], False)
        self.assertEqual(record["reason"], "no_spot")
        self.assertEqual(record["findings"], [])

    def test_unmeasured_fields_are_null_and_are_not_dropped(self):
        record = self.module.sample_record(0, 0.0, self._snapshot())
        for key in ("offset_px", "spot_pixel", "intersection_pixel", "confidence",
                    "cross_a_angle_error_deg", "cross_b_angle_error_deg"):
            self.assertIn(key, record, key)
            self.assertIsNone(record[key], f"{key} must stay null, never 0.0")
        # and it survives a JSONL round trip as null
        back = json.loads(json.dumps(record))
        self.assertIsNone(back["offset_px"])

    def test_a_measured_snapshot_carries_its_numbers_through(self):
        record = self.module.sample_record(2, 0.4, self._snapshot(
            status="aligned", status_text=STATUS_TEXT_ZH["aligned"], valid=True,
            confidence=0.9, offset_px={"x": 1.0, "y": -2.0}))
        self.assertIs(record["valid"], True)
        self.assertEqual(record["status"], "aligned")
        self.assertEqual(record["offset_px"], {"x": 1.0, "y": -2.0})
        self.assertAlmostEqual(record["confidence"], 0.9)


class TestSummaryIsHonest(unittest.TestCase):
    def setUp(self):
        self.module = load_script()
        self.records = [
            {"status": "aligned", "valid": True, "reason": None},
            {"status": "needs_adjust", "valid": True, "reason": None},
            {"status": "undetermined", "valid": False, "reason": "no_spot"},
            {"status": "undetermined", "valid": False, "reason": "no_spot"},
        ]

    def summary(self):
        return self.module.summarise(
            self.records, input_path="clip.mp4", sample_fps=5.0, video_fps=30.0,
            frame_count=638, frames_read=638, font_path="/f.ttf", config_path=SHIPPED_CONFIG)

    def test_it_states_that_nothing_here_is_an_accuracy_measurement(self):
        summary = self.summary()
        self.assertIs(summary["no_ground_truth"], True)
        self.assertIs(summary["accuracy_not_computed"], True)

    def test_status_counts_and_measured_counts(self):
        summary = self.summary()
        self.assertEqual(summary["status_counts"],
                         {"aligned": 1, "needs_adjust": 1, "undetermined": 2})
        self.assertEqual(summary["measured_samples"], 2)
        self.assertEqual(summary["undetermined_samples"], 2)
        self.assertEqual(summary["samples"], 4)

    def test_it_records_the_input_and_the_sample_rate(self):
        summary = self.summary()
        self.assertEqual(summary["input"], "clip.mp4")
        self.assertAlmostEqual(summary["sample_fps"], 5.0)

    def test_it_records_the_font_actually_used_so_an_override_is_visible(self):
        self.assertEqual(self.summary()["overlay_font_path_used"], "/f.ttf")

    def test_an_all_undetermined_run_is_summarised_as_such_not_as_a_failure(self):
        self.records = [{"status": "undetermined", "valid": False, "reason": "arms_incomplete"}] * 3
        summary = self.summary()
        self.assertEqual(summary["measured_samples"], 0)
        self.assertEqual(summary["undetermined_samples"], 3)
        self.assertEqual(summary["reason_counts"], {"arms_incomplete": 3})
        self.assertIs(summary["any_measured"], False)

    def test_summary_is_json_serialisable(self):
        json.dumps(self.summary())


@unittest.skipIf(LOCAL_FONT is None, "no CJK font on this host; the overlay cannot be rendered")
class TestEndToEnd(unittest.TestCase):
    """Runs the real CLI over a real encoded clip. No sockets, no ffmpeg."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.clip = os.path.join(self.tmp.name, "clip.mp4")
        self.out = os.path.join(self.tmp.name, "out")

    def smoke(self, frames, extra=(), config=SHIPPED_CONFIG):
        write_clip(self.clip, frames, 30.0)
        result = run_cli([self.clip, "--out", self.out, "--sample-fps", "5",
                          "--config", config, "--font", LOCAL_FONT] + list(extra))
        return result

    def read_out(self):
        with open(os.path.join(self.out, "summary.json"), "r", encoding="utf-8") as handle:
            summary = json.load(handle)
        with open(os.path.join(self.out, "samples.jsonl"), "r", encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
        return summary, records

    def test_a_readable_clip_writes_jsonl_summary_and_annotated_jpegs(self):
        result = self.smoke(aligned_clip_frames(13))
        self.assertEqual(result.returncode, 0, result.stderr)
        summary, records = self.read_out()
        self.assertEqual(summary["samples"], len(records))
        self.assertEqual(len(records), 3)  # 13 frames, every 6th
        self.assertEqual([r["sample_index"] for r in records], [0, 1, 2])
        self.assertEqual([r["frame_index"] for r in records], [0, 6, 12])
        jpegs = sorted(n for n in os.listdir(self.out) if n.endswith(".jpg"))
        self.assertGreaterEqual(len(jpegs), 3, "first, middle and last sample")
        for name in jpegs:
            image = cv2.imread(os.path.join(self.out, name))
            self.assertIsNotNone(image, name)
            self.assertEqual(image.shape[:2], (640, 640))

    def test_video_time_follows_the_clip_not_the_wall_clock(self):
        self.assertEqual(self.smoke(aligned_clip_frames(13)).returncode, 0)
        _summary, records = self.read_out()
        self.assertAlmostEqual(records[0]["video_time_s"], 0.0, places=3)
        self.assertAlmostEqual(records[1]["video_time_s"], 0.2, places=3)
        self.assertAlmostEqual(records[2]["video_time_s"], 0.4, places=3)

    def test_the_snapshot_really_comes_from_the_shipped_contract(self):
        self.assertEqual(self.smoke(aligned_clip_frames(13)).returncode, 0)
        _summary, records = self.read_out()
        self.assertEqual(records[0]["contract_version"], CONTRACT_VERSION)
        self.assertEqual(set(records[0]["diagnostics"]), set(DIAGNOSTIC_KEYS))
        self.assertIn(records[0]["status_text"], set(STATUS_TEXT_ZH.values()))
        self.assertIs(records[0]["stale"], False, "video time drives freshness")

    def test_a_clip_with_nothing_to_measure_is_still_exit_zero(self):
        # Fail-closed is the correct answer, not an error. The script may not
        # turn a refusal into a nonzero exit, and may not invent a status.
        result = self.smoke([ir_synth.flat_frame(120) for _ in range(13)])
        self.assertEqual(result.returncode, 0, result.stderr)
        summary, records = self.read_out()
        self.assertEqual(summary["measured_samples"], 0)
        self.assertIs(summary["any_measured"], False)
        for record in records:
            self.assertEqual(record["status"], "undetermined")
            self.assertIs(record["valid"], False)
            self.assertIsNotNone(record["reason"])
            self.assertIsNone(record["offset_px"])

    def test_an_unreadable_clip_is_nonzero_and_writes_no_summary(self):
        result = run_cli([os.path.join(self.tmp.name, "nope.mp4"), "--out", self.out,
                          "--config", SHIPPED_CONFIG, "--font", LOCAL_FONT])
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(os.path.exists(os.path.join(self.out, "summary.json")))

    def test_a_clip_with_no_decodable_frames_is_nonzero(self):
        with open(self.clip, "wb") as handle:
            handle.write(b"not a video")
        result = run_cli([self.clip, "--out", self.out, "--config", SHIPPED_CONFIG,
                          "--font", LOCAL_FONT])
        self.assertNotEqual(result.returncode, 0)

    def test_rerunning_the_same_clip_produces_the_same_records(self):
        self.assertEqual(self.smoke(aligned_clip_frames(13)).returncode, 0)
        _summary, first = self.read_out()
        result = run_cli([self.clip, "--out", self.out, "--sample-fps", "5",
                          "--config", SHIPPED_CONFIG, "--font", LOCAL_FONT])
        self.assertEqual(result.returncode, 0, result.stderr)
        _summary, second = self.read_out()
        self.assertEqual(first, second, "the smoke run must be deterministic")

    def test_a_composed_synthetic_screen_is_actually_measured(self):
        # Not an accuracy claim: it proves the production measurement really
        # ran, so an all-undetermined result on real footage is a finding about
        # the footage rather than about dead wiring.
        frames = [ir_synth.render_screen(size=(640, 360))] * 25
        # This generic fixture is neutral grayscale and has runtime arms. Do not
        # accidentally ask it to satisfy the deployed green/fixed-centre profile.
        generic_config = os.path.join(self.tmp.name, "generic-detector.json")
        with open(SHIPPED_CONFIG, "r", encoding="utf-8") as handle:
            data = json.load(handle)
        data["spot_color_mode"] = "luminance"
        data["fixed_intersection_px"] = None
        data["reference_mode"] = "generic_arms"
        data["adjustable_crosses"] = True
        data["cross_detection"]["enabled"] = False   # needs the ring
        with open(generic_config, "w", encoding="utf-8") as handle:
            json.dump(data, handle)
        result = self.smoke(frames, config=generic_config)
        self.assertEqual(result.returncode, 0, result.stderr)
        summary, records = self.read_out()
        self.assertGreater(summary["measured_samples"], 0,
                           f"nothing measured; reasons={summary['reason_counts']}")
        measured = [r for r in records if r["valid"]]
        self.assertIsNotNone(measured[0]["offset_px"])
        self.assertIsNotNone(measured[0]["intersection_pixel"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
