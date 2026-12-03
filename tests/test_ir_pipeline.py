"""RED-first tests for the low-load service pipeline.

The service publishes /laser at `output_fps` but only *measures* at
`analysis_fps`. Between measurements every frame is still annotated, reusing the
most recent diagnosis - and once that diagnosis goes stale it stops being
presented at all.

Nothing here opens a socket, spawns ffmpeg or touches the camera: the pipeline
work is in `FrameProcessor`, which takes frames as arguments.
"""
import os
import queue
import sys
import unittest
from unittest import mock

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "detector"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ir_synth  # noqa: E402
from laser_config import load_config  # noqa: E402
from laser_main import (  # noqa: E402
    AnalysisScheduler, FfmpegPublisher, FrameProcessor, prepare_processing_frame,
)
from laser_state import LatestStore  # noqa: E402
from laser_text_cjk import FONT_CANDIDATES, TextRenderer  # noqa: E402

CENTER = (320.0, 180.0)
HAVE_CJK = any(os.path.isfile(p) for p in FONT_CANDIDATES)


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, s):
        self.t += s


def cfg(**overrides):
    base = {"roi": None}
    base.update(overrides)
    return load_config(overrides=base)


class TestAnalysisScheduler(unittest.TestCase):
    def test_ten_fps_output_with_five_fps_analysis_measures_every_other_tick(self):
        scheduler = AnalysisScheduler(cfg(output_fps=10, analysis_fps=5))
        self.assertEqual(scheduler.interval, 2)
        pattern = [scheduler.should_analyse(tick) for tick in range(6)]
        self.assertEqual(pattern, [True, False, True, False, True, False])

    def test_equal_rates_measure_every_tick(self):
        scheduler = AnalysisScheduler(cfg(output_fps=10, analysis_fps=10))
        self.assertEqual(scheduler.interval, 1)
        self.assertTrue(all(scheduler.should_analyse(t) for t in range(10)))

    def test_interval_is_at_least_one_for_any_valid_pair(self):
        for output_fps, analysis_fps in ((10, 3), (10, 4), (15, 5), (10, 10), (30, 1)):
            scheduler = AnalysisScheduler(cfg(output_fps=output_fps, analysis_fps=analysis_fps))
            self.assertGreaterEqual(scheduler.interval, 1)


@unittest.skipUnless(HAVE_CJK, "no system CJK font on this host")
class TestFrameProcessor(unittest.TestCase):
    def setUp(self):
        self.cfg = cfg(output_fps=10, analysis_fps=5, stable_frames=2)
        self.clock = FakeClock()
        self.store = LatestStore(self.cfg, clock=self.clock)
        self.renderer = TextRenderer(self.cfg)
        self.processor = FrameProcessor(self.cfg, self.store, self.renderer)
        self.frame = ir_synth.render_screen(center=CENTER)

    def test_analysis_runs_at_the_lower_rate_but_every_frame_is_annotated(self):
        annotated = []
        for tick in range(10):
            annotated.append(self.processor.process(self.frame, self.clock(), tick))
            self.clock.advance(0.1)
        self.assertEqual(len(annotated), 10)
        self.assertEqual(self.processor.analyses, 5, "analysis must be decimated")
        self.assertEqual(self.store.current_seq, 5, "seq advances per measurement only")
        for out in annotated:
            self.assertEqual(out.shape, self.frame.shape)

    def test_a_skipped_tick_reuses_the_most_recent_diagnosis(self):
        self.processor.process(self.frame, self.clock(), 0)
        first = self.store.snapshot()
        self.clock.advance(0.1)
        self.processor.process(self.frame, self.clock(), 1)  # skipped tick
        second = self.store.snapshot()
        self.assertEqual(second["seq"], first["seq"], "a skipped tick is not a new result")
        self.assertEqual(second["status"], first["status"])
        self.assertEqual(self.processor.last_status, first["status"])

    def test_a_reused_diagnosis_that_goes_stale_stops_being_presented(self):
        self.processor.process(self.frame, self.clock(), 0)
        self.processor.process(self.frame, self.clock(), 2)
        self.assertEqual(self.store.snapshot()["status"], "aligned")
        # No further measurement, and the source keeps producing frames.
        self.clock.advance(5.0)
        self.processor.process(self.frame, self.clock(), 3)  # skipped tick
        snap = self.store.snapshot()
        self.assertTrue(snap["stale"])
        self.assertEqual(snap["status"], "undetermined",
                         "a stale reused diagnosis must not keep claiming aligned")

    def test_aligned_frame_reaches_aligned_after_the_stability_gate(self):
        statuses = []
        for tick in range(0, 8, 2):
            self.processor.process(self.frame, self.clock(), tick)
            statuses.append(self.store.snapshot()["status"])
            self.clock.advance(0.1)
        self.assertEqual(statuses[0], "adjusting")
        self.assertEqual(statuses[1], "aligned")

    def test_deviated_frame_is_diagnosed_with_a_finding(self):
        frame = ir_synth.render_screen(center=CENTER, spot_offset=(30.0, 0.0))
        self.processor.process(frame, self.clock(), 0)
        snap = self.store.snapshot()
        self.assertEqual(snap["status"], "please_adjust")
        self.assertEqual(snap["findings"][0]["part"], "mirror_a")

    def test_source_lost_fails_closed_and_never_replays_the_last_result(self):
        self.processor.process(self.frame, self.clock(), 0)
        self.processor.process(self.frame, self.clock(), 2)
        self.assertEqual(self.store.snapshot()["status"], "aligned")
        self.clock.advance(0.2)
        black = np.zeros((360, 640, 3), dtype=np.uint8)
        out = self.processor.process_source_lost(black, self.clock())
        snap = self.store.snapshot()
        self.assertEqual(snap["status"], "undetermined")
        self.assertFalse(snap["valid"])
        self.assertIsNone(snap["confidence"])
        self.assertIsNone(snap["offset_px"])
        self.assertEqual(snap["diagnostics"]["reason"], "source_lost")
        self.assertTrue(np.any(out != black), "the outage must be visible on the stream")

    def test_jpeg_is_bound_to_the_measured_seq(self):
        self.processor.process(self.frame, self.clock(), 0)
        seq = self.store.current_seq
        self.assertIsNotNone(self.store.jpeg_for_seq(seq))
        self.assertEqual(self.store.stored_frame_count, 1)

    def test_font_is_never_loaded_per_frame(self):
        loads = self.renderer.font_loads
        for tick in range(20):
            self.processor.process(self.frame, self.clock(), tick)
            self.clock.advance(0.1)
        self.assertEqual(self.renderer.font_loads, loads)

    def test_steady_state_does_not_re_rasterise_text(self):
        for tick in range(4):
            self.processor.process(self.frame, self.clock(), tick)
            self.clock.advance(0.1)
        misses = self.renderer.cache_misses
        for tick in range(4, 20):
            self.processor.process(self.frame, self.clock(), tick)
            self.clock.advance(0.1)
        self.assertEqual(self.renderer.cache_misses, misses,
                         "an unchanged status must not be re-rasterised each frame")

    def test_no_subprocess_is_spawned_while_processing_frames(self):
        with mock.patch("subprocess.Popen", side_effect=AssertionError("per-frame subprocess")):
            for tick in range(6):
                self.processor.process(self.frame, self.clock(), tick)
                self.clock.advance(0.1)

    def test_processing_does_not_mutate_the_source_frame(self):
        before = self.frame.copy()
        for tick in range(4):
            self.processor.process(self.frame, self.clock(), tick)
        self.assertTrue(np.array_equal(self.frame, before))

    def test_output_geometry_is_fixed_regardless_of_source_size(self):
        big = ir_synth.render_screen(size=(1280, 720), center=(640.0, 360.0))
        prepared = prepare_processing_frame(big, self.cfg)
        out = self.processor.process(prepared, self.clock(), 0)
        self.assertEqual(out.shape, (640, 640, 3))


class TestBoundedPublisher(unittest.TestCase):
    def test_queue_is_bounded_and_drops_instead_of_blocking(self):
        publisher = FfmpegPublisher(cfg(), 640, 360)
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        for _ in range(50):
            publisher.submit(frame)
        self.assertLessEqual(publisher.queue_size, publisher.queue_limit)
        self.assertGreater(publisher.dropped, 0, "backpressure must drop, not grow")

    def test_publisher_never_spawns_ffmpeg_merely_by_being_constructed(self):
        with mock.patch("subprocess.Popen", side_effect=AssertionError("spawned on construct")):
            FfmpegPublisher(cfg(), 640, 360)

    def test_queue_limit_is_small(self):
        publisher = FfmpegPublisher(cfg(), 640, 360)
        self.assertLessEqual(publisher.queue_limit, 4)
        self.assertIsInstance(publisher._queue, queue.Queue)


class TestFontPrerequisite(unittest.TestCase):
    def test_service_refuses_to_start_without_a_cjk_font_when_required(self):
        from laser_text_cjk import FontUnavailableError
        with self.assertRaises(FontUnavailableError):
            TextRenderer(cfg(overlay_font_path="/nonexistent/font.ttf",
                             overlay_font_required=True))


if __name__ == "__main__":
    unittest.main(verbosity=2)
