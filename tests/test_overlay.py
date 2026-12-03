"""RED-first tests for the annotated /laser overlay.

Migrated from the green-spot overlay. What is deliberately gone: the CENTER
reticle, the HIT banner and the green-spot marker contract. What replaces it:
the four-factor diagnosis burnt into the frame in Traditional Chinese, with the
main status always present.

Retained from the old suite because they still apply: the overlay never mutates
its input, survives an oversized or out-of-frame trajectory, and annotates even
when nothing could be measured.
"""
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "detector"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ir_synth  # noqa: E402
from laser_config import load_config  # noqa: E402
from laser_diagnose import (  # noqa: E402
    DIRECTION_TEXT_EN, PART_TEXT_EN, STATUS_TEXT_EN, diagnose,
)
from laser_features import measure_features, source_lost_features  # noqa: E402
from laser_overlay import (  # noqa: E402
    UNCALIBRATED_BANNER, diagnostic_line, draw_overlay, finding_labels, status_label,
)
from laser_state import LatestStore  # noqa: E402
from laser_text_cjk import FONT_CANDIDATES, TextRenderer  # noqa: E402

W, H = 640, 360
CENTER = (320.0, 180.0)
HAVE_CJK = any(os.path.isfile(p) for p in FONT_CANDIDATES)
MISSING_FONT = "/nonexistent/no-such-font.ttf"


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


def snap_for(frame, configuration=None, streak=9, clock=None, points=0):
    """Publish one measured frame and return (snapshot, trajectory)."""
    configuration = configuration or cfg()
    clock = clock or FakeClock()
    store = LatestStore(configuration, clock=clock)
    for i in range(points):
        # Spread the trail well clear of the spot/intersection markers, or the
        # markers would hide it and the trail assertion would prove nothing.
        extra = measure_features(
            ir_synth.render_screen(center=CENTER,
                                   spot_offset=(float(i) * 4.0 - 64.0, float(i) * 2.0 - 34.0)),
            configuration)
        store.publish(extra, diagnose(extra, configuration), W, H, clock(), b"x")
    features = measure_features(frame, configuration) if frame is not None else source_lost_features()
    store.publish(features, diagnose(features, configuration, stable_streak=streak),
                  W, H, clock(), b"x")
    return store.snapshot(), store.trajectory()


def renderer_for(configuration=None):
    return TextRenderer(configuration or cfg())


@unittest.skipUnless(HAVE_CJK, "no system CJK font on this host")
class TestOverlayText(unittest.TestCase):
    def setUp(self):
        self.cfg = cfg()
        self.renderer = renderer_for(self.cfg)

    def test_banner_is_explicit_about_being_uncalibrated_pixels(self):
        self.assertEqual(UNCALIBRATED_BANNER, "UNCALIBRATED PX ONLY")

    def test_main_status_is_always_one_of_the_four_chinese_states(self):
        cases = {
            "aligned": ir_synth.render_screen(center=CENTER),
            "please_adjust": ir_synth.render_screen(center=CENTER, spot_offset=(30.0, 0.0)),
            "undetermined": ir_synth.flat_frame(120),
        }
        seen = {}
        for expected, frame in cases.items():
            snap, _ = snap_for(frame, self.cfg)
            self.assertEqual(snap["status"], expected)
            seen[expected] = status_label(snap, self.renderer)
        self.assertEqual(seen["aligned"], "已對準")
        self.assertEqual(seen["please_adjust"], "請調整")
        self.assertEqual(seen["undetermined"], "追蹤中")
        self.assertNotEqual(seen["undetermined"], "無法判定")

    def test_adjusting_state_has_its_own_label(self):
        snap, _ = snap_for(ir_synth.render_screen(center=CENTER), self.cfg, streak=0)
        self.assertEqual(snap["status"], "adjusting")
        self.assertEqual(status_label(snap, self.renderer), "調整中")

    def test_finding_labels_name_the_part_and_the_direction(self):
        snap, _ = snap_for(
            ir_synth.render_screen(center=CENTER, spot_offset=(30.0, 24.0)), self.cfg)
        labels = finding_labels(snap, self.renderer)
        blob = " | ".join(labels)
        self.assertIn("偏轉鏡 A", blob)
        self.assertIn("向左", blob)
        self.assertIn("偏轉鏡 B", blob)
        self.assertIn("向上", blob)

    def test_all_four_factors_can_be_listed_at_once(self):
        snap, _ = snap_for(ir_synth.render_screen(
            center=CENTER, spot_offset=(26.0, -18.0),
            cross_a_rot_deg=6.0, cross_b_rot_deg=-7.0), self.cfg)
        blob = " | ".join(finding_labels(snap, self.renderer))
        for token in ("偏轉鏡 A", "偏轉鏡 B", "校正十字 A", "校正十字 B"):
            self.assertIn(token, blob)

    def test_undetermined_lists_no_findings_and_says_why(self):
        snap, _ = snap_for(ir_synth.flat_frame(120), self.cfg)
        self.assertEqual(finding_labels(snap, self.renderer), [])
        self.assertIn("exposure_invalid", diagnostic_line(snap))

    def test_no_millimetre_value_is_ever_rendered(self):
        for frame in (ir_synth.render_screen(center=CENTER), ir_synth.flat_frame(120)):
            snap, _ = snap_for(frame, self.cfg)
            blob = (status_label(snap, self.renderer) + " "
                    + " ".join(finding_labels(snap, self.renderer)) + " "
                    + diagnostic_line(snap)).lower()
            self.assertNotIn("mm", blob)

    def test_retired_green_spot_wording_is_gone(self):
        snap, _ = snap_for(ir_synth.render_screen(center=CENTER), self.cfg)
        blob = (status_label(snap, self.renderer) + " "
                + " ".join(finding_labels(snap, self.renderer)) + " "
                + diagnostic_line(snap))
        self.assertNotIn("CENTER", blob)
        self.assertNotIn("HIT", blob)

    def test_diagnostic_line_is_ascii_and_carries_the_service_facts(self):
        snap, _ = snap_for(ir_synth.render_screen(center=CENTER), self.cfg)
        line = diagnostic_line(snap)
        line.encode("ascii")
        self.assertIn("seq=", line)
        self.assertIn("age=", line)
        self.assertIn("fps=", line)
        self.assertIn("conf=", line)


@unittest.skipUnless(HAVE_CJK, "no system CJK font on this host")
class TestOverlayPixels(unittest.TestCase):
    def setUp(self):
        self.cfg = cfg()
        self.renderer = renderer_for(self.cfg)
        self.frame = ir_synth.render_screen(center=CENTER)

    def test_overlay_changes_pixels_and_keeps_shape(self):
        snap, traj = snap_for(self.frame, self.cfg, points=6)
        out = draw_overlay(self.frame, snap, traj, self.cfg, self.renderer)
        self.assertEqual(out.shape, self.frame.shape)
        self.assertEqual(out.dtype, self.frame.dtype)
        changed = int(np.count_nonzero(np.any(out != self.frame, axis=2)))
        self.assertGreater(changed, 2000, f"overlay only changed {changed} pixels")

    def test_overlay_does_not_mutate_the_input_frame(self):
        snap, traj = snap_for(self.frame, self.cfg, points=6)
        before = self.frame.copy()
        draw_overlay(self.frame, snap, traj, self.cfg, self.renderer)
        self.assertTrue(np.array_equal(self.frame, before))

    def test_marks_the_measured_intersection_and_the_spot(self):
        frame = ir_synth.render_screen(center=CENTER, spot_offset=(60.0, 40.0))
        snap, traj = snap_for(frame, self.cfg)
        out = draw_overlay(frame, snap, traj, self.cfg, self.renderer)
        diff = np.any(out != frame, axis=2)
        ix, iy = int(snap["intersection_pixel"]["x"]), int(snap["intersection_pixel"]["y"])
        sx, sy = int(snap["spot_pixel"]["x"]), int(snap["spot_pixel"]["y"])
        self.assertTrue(diff[iy - 12:iy + 13, ix - 12:ix + 13].any(), "no intersection marker")
        self.assertTrue(diff[sy - 20:sy + 21, sx - 20:sx + 21].any(), "no spot marker")

    def test_chinese_text_region_changes_pixels(self):
        snap, traj = snap_for(
            ir_synth.render_screen(center=CENTER, spot_offset=(30.0, 0.0)), self.cfg)
        out = draw_overlay(self.frame, snap, traj, self.cfg, self.renderer)
        # The status band is at the top-left of the frame by contract.
        band = np.any(out[:120, :360] != self.frame[:120, :360], axis=2)
        self.assertGreater(int(band.sum()), 300, "no Chinese text was burnt into the frame")

    def test_different_statuses_produce_different_text_pixels(self):
        aligned_snap, traj_a = snap_for(ir_synth.render_screen(center=CENTER), self.cfg)
        bad_snap, traj_b = snap_for(
            ir_synth.render_screen(center=CENTER, spot_offset=(30.0, 0.0)), self.cfg)
        a = draw_overlay(self.frame, aligned_snap, traj_a, self.cfg, self.renderer)
        b = draw_overlay(self.frame, bad_snap, traj_b, self.cfg, self.renderer)
        self.assertFalse(np.array_equal(a[:120, :360], b[:120, :360]))

    def test_same_status_reuses_the_cached_sprite(self):
        snap, traj = snap_for(ir_synth.render_screen(center=CENTER), self.cfg)
        draw_overlay(self.frame, snap, traj, self.cfg, self.renderer)
        misses = self.renderer.cache_misses
        hits = self.renderer.cache_hits
        for _ in range(12):
            draw_overlay(self.frame, snap, traj, self.cfg, self.renderer)
        self.assertEqual(self.renderer.cache_misses, misses,
                         "an unchanged status must not be re-rasterised")
        self.assertGreater(self.renderer.cache_hits, hits)

    def test_font_is_never_loaded_during_overlay_drawing(self):
        snap, traj = snap_for(ir_synth.render_screen(center=CENTER), self.cfg)
        loads = self.renderer.font_loads
        for _ in range(20):
            draw_overlay(self.frame, snap, traj, self.cfg, self.renderer)
        self.assertEqual(self.renderer.font_loads, loads)

    def test_unmeasurable_frame_is_still_annotated_but_marks_no_geometry(self):
        flat = ir_synth.flat_frame(120)
        snap, traj = snap_for(flat, self.cfg)
        out = draw_overlay(flat, snap, traj, self.cfg, self.renderer)
        self.assertTrue(np.any(out != flat), "an unmeasurable frame must still be annotated")
        self.assertIsNone(snap["spot_pixel"])

    def test_source_lost_frame_is_annotated_as_undetermined(self):
        black = np.zeros((H, W, 3), dtype=np.uint8)
        snap, traj = snap_for(None, self.cfg)
        self.assertEqual(snap["diagnostics"]["reason"], "source_lost")
        out = draw_overlay(black, snap, traj, self.cfg, self.renderer)
        self.assertTrue(np.any(out != black))
        self.assertEqual(status_label(snap, self.renderer), "追蹤中")

    def test_trajectory_is_drawn_and_bounded(self):
        snap, traj = snap_for(self.frame, self.cfg, points=30)
        self.assertLessEqual(len(traj), self.cfg["trajectory_len"])
        with_trail = draw_overlay(self.frame, snap, traj, self.cfg, self.renderer)
        without = draw_overlay(self.frame, snap, [], self.cfg, self.renderer)
        self.assertGreater(
            int(np.count_nonzero(np.any(with_trail != self.frame, axis=2))),
            int(np.count_nonzero(np.any(without != self.frame, axis=2))),
            "trajectory must add pixels",
        )

    def test_overlay_survives_an_oversized_trajectory_and_out_of_frame_points(self):
        snap, _ = snap_for(self.frame, self.cfg)
        wild = [(float(i * 37 % 4000) - 1000.0, float(i * 53 % 3000) - 900.0) for i in range(500)]
        out = draw_overlay(self.frame, snap, wild, self.cfg, self.renderer)
        self.assertEqual(out.shape, self.frame.shape)

    def test_overlay_handles_a_pre_first_frame_snapshot(self):
        store = LatestStore(self.cfg, clock=FakeClock())
        out = draw_overlay(self.frame, store.snapshot(), [], self.cfg, self.renderer)
        self.assertEqual(out.shape, self.frame.shape)
        self.assertTrue(np.any(out != self.frame))

    def test_uncalibrated_banner_is_burnt_in(self):
        snap, traj = snap_for(self.frame, self.cfg)
        out = draw_overlay(self.frame, snap, traj, self.cfg, self.renderer)
        # bottom strip carries the repeated banner
        self.assertTrue(np.any(out[-24:, :] != self.frame[-24:, :]))


class TestEnglishFallback(unittest.TestCase):
    def test_english_text_tables_cover_every_status_part_and_direction(self):
        self.assertEqual(STATUS_TEXT_EN["aligned"], "ALIGNED")
        self.assertEqual(STATUS_TEXT_EN["please_adjust"], "PLEASE ADJUST")
        self.assertEqual(STATUS_TEXT_EN["adjusting"], "ADJUSTING")
        self.assertEqual(STATUS_TEXT_EN["undetermined"], "TRACKING")
        self.assertEqual(PART_TEXT_EN["mirror_a"], "MIRROR A")
        self.assertEqual(DIRECTION_TEXT_EN["ccw"], "CCW")

    def test_without_a_cjk_font_the_overlay_draws_stated_english_not_tofu(self):
        configuration = cfg(overlay_font_path=MISSING_FONT, overlay_font_required=False)
        renderer = TextRenderer(configuration)
        self.assertFalse(renderer.renders_cjk)
        frame = ir_synth.render_screen(center=CENTER, spot_offset=(30.0, 0.0))
        snap, traj = snap_for(frame, configuration)
        self.assertEqual(status_label(snap, renderer), "PLEASE ADJUST")
        labels = finding_labels(snap, renderer)
        self.assertTrue(labels)
        for label in labels:
            label.encode("ascii")  # no CJK, so nothing can turn into tofu
        out = draw_overlay(frame, snap, traj, configuration, renderer)
        self.assertTrue(np.any(out != frame))


if __name__ == "__main__":
    unittest.main(verbosity=2)
