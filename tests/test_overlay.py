"""RED-first tests for the annotated /laser overlay.

The visual contract: no burnt-in text of any kind (status, findings, knob
guidance, diagnostics, RING label, banner) and no movement-history trail. The
status is shown only as a soft edge glow, green when aligned, yellow while
adjusting or asked to adjust, red for undetermined, stale, lost or unknown.
The glow is a bright narrow rim with a translucent inward falloff, and the
centre of the frame is untouched. Only the current result's geometry (ring,
intersection, arms, spot, offset line) is drawn.

The text helpers (`status_label`, `finding_labels`, `diagnostic_line`) still
produce their strings for other consumers; `TestOverlayText` covers those
strings, not pixels.

Retained from the old suite because they still apply: the overlay never mutates
its input, survives an oversized or out-of-frame trajectory, and annotates even
when nothing could be measured.
"""
import copy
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
# Past this distance from every edge the status glow must have faded to nothing.
GLOW_CLEAR_PX = 64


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

    def test_drawing_rasterises_no_text_at_all(self):
        snap, traj = snap_for(
            ir_synth.render_screen(center=CENTER, spot_offset=(30.0, 24.0)), self.cfg)
        self.assertTrue(snap["findings"], "findings exist but must not be drawn")
        misses, hits = self.renderer.cache_misses, self.renderer.cache_hits
        for _ in range(12):
            draw_overlay(self.frame, snap, traj, self.cfg, self.renderer)
        self.assertEqual((self.renderer.cache_misses, self.renderer.cache_hits), (misses, hits),
                         "the overlay must not render any text sprite")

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

    def test_overlay_handles_a_pre_first_frame_snapshot(self):
        store = LatestStore(self.cfg, clock=FakeClock())
        out = draw_overlay(self.frame, store.snapshot(), [], self.cfg, self.renderer)
        self.assertEqual(out.shape, self.frame.shape)
        self.assertTrue(np.any(out != self.frame))


def _font_free_cfg():
    """A configuration whose renderer needs no font file, so these run anywhere."""
    return cfg(overlay_font_path=MISSING_FONT, overlay_font_required=False)


def _dominant(pixel):
    """Name the colour of one BGR pixel: green, yellow or red."""
    b, g, r = (int(v) for v in pixel)
    if g > 150 and r < 100 and b < 100:
        return "green"
    if g > 150 and r > 150 and b < 100:
        return "yellow"
    if r > 150 and g < 100 and b < 100:
        return "red"
    return f"other{(b, g, r)}"


class TestOverlayVisualContract(unittest.TestCase):
    """The text-free /laser frame: a status glow round the edge, live geometry only."""

    def setUp(self):
        self.cfg = _font_free_cfg()
        self.renderer = TextRenderer(self.cfg)
        self.black = np.zeros((H, W, 3), dtype=np.uint8)

    def edge_colours(self, snap):
        out = draw_overlay(self.black, snap, [], self.cfg, self.renderer)
        # Mid-edge rim pixels on all four sides, clear of any centred geometry.
        return {_dominant(out[1, W // 2]), _dominant(out[H - 2, W // 2]),
                _dominant(out[H // 2, 1]), _dominant(out[H // 2, W - 2])}

    def test_status_maps_to_a_green_yellow_or_red_edge_glow(self):
        cases = {
            "aligned": (ir_synth.render_screen(center=CENTER), 9, "green"),
            "adjusting": (ir_synth.render_screen(center=CENTER), 0, "yellow"),
            "please_adjust": (ir_synth.render_screen(center=CENTER, spot_offset=(30.0, 0.0)),
                              9, "yellow"),
            "undetermined": (ir_synth.flat_frame(120), 9, "red"),
        }
        for status, (frame, streak, colour) in cases.items():
            snap, _ = snap_for(frame, self.cfg, streak=streak)
            self.assertEqual(snap["status"], status)
            self.assertEqual(self.edge_colours(snap), {colour}, status)

    def test_stale_and_source_lost_results_glow_red(self):
        clock = FakeClock()
        store = LatestStore(self.cfg, clock=clock)
        features = measure_features(ir_synth.render_screen(center=CENTER), self.cfg)
        store.publish(features, diagnose(features, self.cfg, stable_streak=9), W, H, clock(), b"x")
        self.assertEqual(self.edge_colours(store.snapshot()), {"green"}, "fresh result")
        clock.advance(float(self.cfg["stale_ms"]) / 1000.0 + 1.0)
        stale = store.snapshot()
        self.assertTrue(stale["stale"])
        self.assertEqual(self.edge_colours(stale), {"red"}, "stale result")
        lost, _ = snap_for(None, self.cfg)
        self.assertEqual(lost["diagnostics"]["reason"], "source_lost")
        self.assertEqual(self.edge_colours(lost), {"red"}, "source lost")
        before_first = LatestStore(self.cfg, clock=FakeClock()).snapshot()
        self.assertEqual(self.edge_colours(before_first), {"red"}, "no result yet")
        self.assertEqual(self.edge_colours({"status": "something_new"}), {"red"}, "unknown")

    def no_geometry_snapshots(self):
        flat, _ = snap_for(ir_synth.flat_frame(120), self.cfg)
        lost, _ = snap_for(None, self.cfg)
        first = LatestStore(self.cfg, clock=FakeClock()).snapshot()
        for snap in (flat, lost, first):
            self.assertIsNone(snap["spot_pixel"])
            self.assertIsNone(snap["intersection_pixel"])
        return {"flat": flat, "source_lost": lost, "before_first": first}

    def test_without_geometry_the_centre_is_left_exactly_as_captured(self):
        textured = np.random.default_rng(7).integers(0, 256, (H, W, 3), dtype=np.uint8)
        for name, snap in self.no_geometry_snapshots().items():
            out = draw_overlay(textured, snap, [], self.cfg, self.renderer)
            inner = (slice(GLOW_CLEAR_PX, H - GLOW_CLEAR_PX), slice(GLOW_CLEAR_PX, W - GLOW_CLEAR_PX))
            self.assertTrue(np.array_equal(out[inner], textured[inner]),
                            f"{name}: text, panel or banner pixels inside the frame")

    def test_without_geometry_the_edge_bands_carry_only_the_glow(self):
        """On a uniform frame the glow is uniform along each edge: no text, no banner."""
        grey = np.full((H, W, 3), 90, dtype=np.uint8)
        c = GLOW_CLEAR_PX
        for name, snap in self.no_geometry_snapshots().items():
            out = draw_overlay(grey, snap, [], self.cfg, self.renderer).astype(int)
            for band in (out[:c, c:W - c], out[H - c:, c:W - c]):
                self.assertTrue(np.array_equal(band, np.broadcast_to(band[:, :1], band.shape)),
                                f"{name}: something other than glow along a horizontal edge")
            for band in (out[c:H - c, :c], out[c:H - c, W - c:]):
                self.assertTrue(np.array_equal(band, np.broadcast_to(band[:1], band.shape)),
                                f"{name}: something other than glow along a vertical edge")
            # Mirror symmetry: the glow is the same on opposite edges.
            self.assertTrue(np.array_equal(out, out[::-1]), name)
            self.assertTrue(np.array_equal(out, out[:, ::-1]), name)

    def test_text_only_fields_never_reach_the_pixels(self):
        """Labels, findings, knob turns, service numbers and banners are not drawn."""
        frame = ir_synth.render_screen(center=CENTER, spot_offset=(30.0, 24.0))
        snap, _ = snap_for(frame, self.cfg)
        self.assertIsNotNone(snap["intersection_pixel"])
        self.assertIsNotNone(snap["spot_pixel"])
        quiet = copy.deepcopy(snap)
        quiet["findings"] = []
        quiet["knob_guidance"] = []
        quiet["cross_detection"] = None
        quiet["diagnostics"]["reference_mode"] = "fixed_intersection"
        loud = copy.deepcopy(snap)
        loud["seq"], loud["age_ms"], loud["source"] = 98765, 4321, "something-else"
        loud["knob_guidance"] = [{"knob": "A-TR", "rotation": "CCW", "mapping_verified": False,
                                  "message": "請逆時針微調偏轉鏡 A 右上方旋鈕"}]
        loud["cross_detection"] = {"message": "請移除校正十字", "message_en": "REMOVE THE PLUS"}
        loud["diagnostics"]["reference_mode"] = "silver_ring"   # used to add a RING label
        loud["diagnostics"]["reason"] = "a-very-long-reason-string"
        banner_cfg = _font_free_cfg()
        banner_cfg["offset_reference_px"] = [12.0, -7.0]   # used to switch the banner text
        expected = draw_overlay(frame, quiet, [], self.cfg, self.renderer)
        actual = draw_overlay(frame, loud, [], banner_cfg, self.renderer)
        self.assertTrue(np.array_equal(expected, actual), "a text-only field changed the frame")

    def test_glow_is_a_bright_rim_with_a_translucent_inward_falloff(self):
        size = 640
        snap = {"status": "aligned"}
        dark = draw_overlay(np.zeros((size, size, 3), np.uint8), snap, [], self.cfg,
                            self.renderer).astype(int)
        light = draw_overlay(np.full((size, size, 3), 255, np.uint8), snap, [], self.cfg,
                             self.renderer).astype(int)
        mid = size // 2
        strength = dark[:GLOW_CLEAR_PX + 1, mid, 1]   # green channel, top edge inwards
        self.assertTrue((strength[:4] >= 200).all(), f"rim not bright: {strength[:8]}")
        self.assertTrue((np.diff(strength) <= 0).all(), "glow must fade inwards")
        self.assertGreater(strength[30], 0, "the falloff must reach at least 30px in")
        self.assertEqual(int(strength[GLOW_CLEAR_PX]), 0, "glow must be gone by 64px")
        # Corners are the strongest point at a given depth.
        self.assertGreater(dark[20, 20, 1], dark[20, mid, 1])
        # Translucent inside the rim: the frame underneath still shows through.
        for depth in (8, 20, 40):
            self.assertGreaterEqual(int(light[depth, mid, 0] - dark[depth, mid, 0]), 100, depth)

    def test_glow_follows_the_letterboxed_image_not_the_black_bars(self):
        """/laser is 640x640 with a 640x360 image at rows 140:500 and exact-zero bars."""
        size, top, bottom = 640, 140, 500
        content = np.random.default_rng(11).integers(1, 256, (bottom - top, size, 3),
                                                     dtype=np.uint8)
        content[10] = 0   # internal dark row: content, not letterbox
        frame = np.zeros((size, size, 3), dtype=np.uint8)
        frame[top:bottom] = content
        statuses = {"aligned": "green", "adjusting": "yellow",
                    "please_adjust": "yellow", "undetermined": "red"}
        for status, colour in statuses.items():
            snap = {"status": status}
            out = draw_overlay(frame, snap, [], self.cfg, self.renderer)
            self.assertTrue((out[:top] == 0).all(), f"{status}: top letterbox bar was coloured")
            self.assertTrue((out[bottom:] == 0).all(), f"{status}: bottom letterbox bar was coloured")
            # Exactly the glow the bare 640x360 image gets: it starts at the image edge.
            self.assertTrue(np.array_equal(
                out[top:bottom], draw_overlay(content, snap, [], self.cfg, self.renderer)), status)
            mid_row = (top + bottom) // 2
            rims = {_dominant(out[top, size // 2]), _dominant(out[bottom - 1, size // 2]),
                    _dominant(out[mid_row, 0]), _dominant(out[mid_row, size - 1])}
            self.assertEqual(rims, {colour}, status)
            self.assertTrue(np.any(out[top + 10] != frame[top + 10]),
                            f"{status}: an internal dark row was treated as letterbox")
            c = GLOW_CLEAR_PX
            self.assertTrue(np.array_equal(out[top + c:bottom - c, c:size - c],
                                           frame[top + c:bottom - c, c:size - c]), status)

    def test_glow_follows_a_pillarboxed_image_not_the_side_bars(self):
        left, right = 80, 560
        content = np.random.default_rng(12).integers(1, 256, (H, right - left, 3), dtype=np.uint8)
        frame = np.zeros((H, W, 3), dtype=np.uint8)
        frame[:, left:right] = content
        snap = {"status": "aligned"}
        out = draw_overlay(frame, snap, [], self.cfg, self.renderer)
        self.assertTrue((out[:, :left] == 0).all(), "left pillarbox bar was coloured")
        self.assertTrue((out[:, right:] == 0).all(), "right pillarbox bar was coloured")
        self.assertTrue(np.array_equal(
            out[:, left:right], draw_overlay(content, snap, [], self.cfg, self.renderer)))
        self.assertEqual(_dominant(out[H // 2, left]), "green")

    def test_an_all_black_frame_still_glows_round_the_whole_frame(self):
        """A lost source is all zero: it must still show the red glow, not nothing."""
        out = draw_overlay(np.zeros((640, 640, 3), np.uint8), {"status": "undetermined"}, [],
                           self.cfg, self.renderer)
        self.assertEqual({_dominant(out[1, 320]), _dominant(out[638, 320]),
                          _dominant(out[320, 1]), _dominant(out[320, 638])}, {"red"})

    def test_spot_marker_follows_the_same_status_colours(self):
        """Red means undetermined only: a measured spot is never ringed in red."""
        cases = (
            (ir_synth.render_screen(center=CENTER), 9, "aligned", "green"),
            (ir_synth.render_screen(center=CENTER), 0, "adjusting", "yellow"),
            (ir_synth.render_screen(center=CENTER, spot_offset=(60.0, 40.0)), 9,
             "please_adjust", "yellow"),
        )
        for frame, streak, status, colour in cases:
            snap, _ = snap_for(frame, self.cfg, streak=streak)
            self.assertEqual(snap["status"], status)
            out = draw_overlay(self.black, snap, [], self.cfg, self.renderer)
            sx, sy = int(round(snap["spot_pixel"]["x"])), int(round(snap["spot_pixel"]["y"]))
            # The marker's right-hand side, away from the intersection and arms.
            arc = [_dominant(out[sy + dy, sx + 16]) for dy in (-1, 0, 1)]
            self.assertIn(colour, arc, f"{status}: {arc}")
            self.assertNotIn("red", arc, status)

    def test_trajectory_has_no_pixel_effect(self):
        frame = ir_synth.render_screen(center=CENTER)
        snap, traj = snap_for(frame, self.cfg, points=30)
        self.assertGreater(len(traj), 1, "the trail must exist for this to prove anything")
        self.assertLessEqual(len(traj), self.cfg["trajectory_len"])
        with_trail = draw_overlay(frame, snap, traj, self.cfg, self.renderer)
        without = draw_overlay(frame, snap, [], self.cfg, self.renderer)
        self.assertTrue(np.array_equal(with_trail, without), "the history trail must not be drawn")

    def test_an_oversized_out_of_frame_trajectory_is_harmless(self):
        frame = ir_synth.render_screen(center=CENTER)
        snap, _ = snap_for(frame, self.cfg)
        wild = [(float(i * 37 % 4000) - 1000.0, float(i * 53 % 3000) - 900.0) for i in range(500)]
        wild += [(float("nan"), 1.0), ("x", None), (), None]
        out = draw_overlay(frame, snap, wild, self.cfg, self.renderer)
        self.assertEqual(out.shape, frame.shape)
        self.assertTrue(np.array_equal(out, draw_overlay(frame, snap, [], self.cfg, self.renderer)))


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
