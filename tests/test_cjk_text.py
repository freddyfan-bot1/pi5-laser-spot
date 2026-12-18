"""RED-first tests for the Traditional Chinese sprite renderer.

Requirements being pinned down:
  * cv2.putText cannot draw CJK, so text comes from Pillow + a real CJK font.
  * Fonts are opened once, at construction. Never per frame.
  * Each distinct string is rasterised once into a sprite and then alpha-blended
    by OpenCV. Never a whole-frame BGR<->PIL conversion per frame.
  * A font that lacks CJK glyphs must be detected (it would draw tofu boxes) and
    must either fail fast or fall back to explicit English - never tofu.
  * The CJK font is not required to have Latin glyphs. The Pi's
    DroidSansFallbackFull draws every one of `AB09°.,:+-=/()` as the same
    hollow .notdef box, so the ASCII half of a mixed status line needs its own
    face, aligned on a shared baseline.
"""
import json
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "detector"))

from laser_config import DEFAULT_CONFIG, load_config  # noqa: E402
from laser_text_cjk import (  # noqa: E402
    ASCII_FONT_CANDIDATES, ASCII_PROBE, FONT_CANDIDATES, FontUnavailableError,
    TextRenderer, font_has_ascii_glyphs, font_has_cjk_glyphs,
    resolve_ascii_font_path, resolve_font_path, segment_runs,
)

CJK_FONTS = [p for p in FONT_CANDIDATES if os.path.isfile(p)]
ASCII_FONTS = [p for p in ASCII_FONT_CANDIDATES if os.path.isfile(p)]
# Present on this host but deliberately Latin-only: it renders CJK as tofu.
LATIN_ONLY_FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
# The same file, in its other role: Latin-only is exactly what the ASCII face is.
ASCII_FONT = LATIN_ONLY_FONT
# The font the service actually ships with. Real CJK glyphs, no Latin ones.
PI_CJK_FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"
MISSING_FONT = "/nonexistent/no-such-font.ttf"

ZH = "請調整"


def shipped_config():
    with open(os.path.join(ROOT, "config/detector.json"), "r", encoding="utf-8") as handle:
        return json.load(handle)


def cfg(**overrides):
    base = {"roi": None}
    base.update(overrides)
    return load_config(overrides=base)


def have_cjk_font():
    return bool(CJK_FONTS)


def have_ascii_font():
    return bool(ASCII_FONTS)


class TestFontResolution(unittest.TestCase):
    def test_candidate_list_includes_the_pi_and_dev_host_paths(self):
        self.assertIn("/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf", FONT_CANDIDATES)
        self.assertIn("/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc", FONT_CANDIDATES)

    def test_explicit_config_path_wins_over_the_candidates(self):
        self.assertEqual(resolve_font_path(cfg(overlay_font_path=LATIN_ONLY_FONT)),
                         LATIN_ONLY_FONT)

    def test_a_configured_path_that_does_not_exist_resolves_to_nothing(self):
        self.assertIsNone(resolve_font_path(cfg(overlay_font_path=MISSING_FONT)))

    @unittest.skipUnless(have_cjk_font(), "no system CJK font on this host")
    def test_autodetect_finds_a_system_cjk_font(self):
        self.assertIn(resolve_font_path(cfg(overlay_font_path=None)), CJK_FONTS)


class TestAsciiFontConfig(unittest.TestCase):
    """The ASCII face is configuration, like the CJK one, and is shipped set."""

    def test_default_config_has_an_ascii_font_key_that_autodetects(self):
        self.assertIn("overlay_ascii_font_path", DEFAULT_CONFIG)
        self.assertIsNone(DEFAULT_CONFIG["overlay_ascii_font_path"], "autodetect by default")

    def test_an_explicit_ascii_font_path_survives_validation(self):
        self.assertEqual(cfg(overlay_ascii_font_path=ASCII_FONT)["overlay_ascii_font_path"],
                         ASCII_FONT)

    def test_an_empty_ascii_font_path_is_rejected(self):
        with self.assertRaises(ValueError):
            cfg(overlay_ascii_font_path="")

    def test_shipped_config_names_the_exact_dejavu_ascii_path(self):
        # Being resolvable by probe order is not enough, exactly as for the CJK
        # path: the shipped string has to be the one present on the Pi.
        self.assertEqual(shipped_config()["overlay_ascii_font_path"], ASCII_FONT)

    def test_shipped_config_keeps_the_low_load_and_reference_profile(self):
        # The ASCII face must not have been bought with a tuning change.
        data = shipped_config()
        self.assertIs(data["overlay_font_required"], True)
        self.assertEqual(data["output_fps"], 10)
        self.assertEqual(data["analysis_fps"], 5)
        self.assertEqual(data["arm_history_frames"], 2)
        self.assertEqual(data["offset_tolerance_px"], 3.0)  # tightened 6 -> 4 -> 3 on 2026-12-18 after the y calibration
        self.assertEqual(data["angle_tolerance_deg"], 2.5)
        self.assertEqual(data["min_alignment_confidence"], 0.20)


class TestRunSegmentation(unittest.TestCase):
    """A status line is cut into the runs each face can actually draw."""

    FINDING = "偏轉鏡 A：向左 12.3 px"

    def test_a_pure_chinese_line_is_a_single_cjk_run(self):
        self.assertEqual(segment_runs("請調整"), (("cjk", "請調整"),))

    def test_a_pure_ascii_line_is_a_single_ascii_run(self):
        self.assertEqual(segment_runs("MIRROR A: LEFT 12.3 px"),
                         (("ascii", "MIRROR A: LEFT 12.3 px"),))

    def test_a_real_finding_line_splits_on_the_script_boundary(self):
        self.assertEqual(segment_runs(self.FINDING),
                         (("cjk", "偏轉鏡 "), ("ascii", "A"),
                          ("cjk", "：向左 "), ("ascii", "12.3 px")))

    def test_digits_and_the_degree_sign_go_to_the_ascii_face(self):
        self.assertEqual(segment_runs("順時針 2.5°"),
                         (("cjk", "順時針 "), ("ascii", "2.5°")))

    def test_fullwidth_punctuation_stays_with_the_chinese_face(self):
        # The Latin face has no U+FF1A; splitting it off would be the tofu
        # this segmentation exists to prevent.
        self.assertEqual(segment_runs("偏轉鏡：向左"), (("cjk", "偏轉鏡：向左"),))

    def test_whitespace_never_opens_a_run_of_its_own(self):
        for text in ("請調整 A", "A 請調整", "  A  ", "請 調 整", self.FINDING):
            for kind, run in segment_runs(text):
                self.assertTrue(run.strip(), f"{text!r} produced a whitespace-only run")

    def test_adjacent_runs_always_change_face(self):
        for text in ("請調整 A", "A 請調整", self.FINDING, "A：B：C"):
            kinds = [kind for kind, _ in segment_runs(text)]
            self.assertEqual([k for i, k in enumerate(kinds) if i == 0 or k != kinds[i - 1]],
                             kinds, f"{text!r} has two consecutive runs of one face")

    def test_the_runs_reassemble_into_the_original_text(self):
        for text in ("", "請調整", self.FINDING, "  A  ", "順時針 2.5°", "A：B"):
            self.assertEqual("".join(run for _, run in segment_runs(text)), text)

    def test_empty_text_has_no_runs(self):
        self.assertEqual(segment_runs(""), ())


class TestAsciiFontResolution(unittest.TestCase):
    def test_the_dejavu_path_is_an_ascii_candidate(self):
        self.assertIn(ASCII_FONT, ASCII_FONT_CANDIDATES)

    def test_explicit_config_path_wins_over_the_candidates(self):
        self.assertEqual(resolve_ascii_font_path(cfg(overlay_ascii_font_path=MISSING_FONT + "x")),
                         None)
        self.assertEqual(resolve_ascii_font_path(cfg(overlay_ascii_font_path=ASCII_FONT)),
                         ASCII_FONT)

    @unittest.skipUnless(have_ascii_font(), "no system Latin font on this host")
    def test_autodetect_finds_a_system_latin_font(self):
        self.assertIn(resolve_ascii_font_path(cfg(overlay_ascii_font_path=None)), ASCII_FONTS)


class TestAsciiTofuDetection(unittest.TestCase):
    def test_the_probe_names_every_glyph_the_overlay_draws_in_latin(self):
        for char in "AB09°.,:+-=/()":
            self.assertIn(char, ASCII_PROBE, char)

    @unittest.skipUnless(os.path.isfile(ASCII_FONT), "DejaVuSans not installed")
    def test_a_latin_font_passes_the_ascii_probe(self):
        self.assertTrue(font_has_ascii_glyphs(ASCII_FONT, 24))

    @unittest.skipUnless(os.path.isfile(PI_CJK_FONT), "DroidSansFallbackFull not installed")
    def test_the_pi_cjk_font_fails_the_ascii_probe(self):
        # This is the live tofu, reproduced: the shipped CJK font maps every one
        # of `AB09°.,:+-=/()` onto the same hollow .notdef box. Having CJK
        # glyphs therefore says nothing about having Latin ones.
        self.assertTrue(font_has_cjk_glyphs(PI_CJK_FONT, 24))
        self.assertFalse(font_has_ascii_glyphs(PI_CJK_FONT, 24))

    def test_a_file_that_is_not_a_font_fails_both_probes(self):
        with tempfile.NamedTemporaryFile(suffix=".ttf", delete=False) as handle:
            handle.write(b"this is not a font")
            path = handle.name
        self.addCleanup(os.unlink, path)
        self.assertFalse(font_has_ascii_glyphs(path, 24))
        self.assertFalse(font_has_cjk_glyphs(path, 24))


class TestTofuDetection(unittest.TestCase):
    def test_a_latin_only_font_is_rejected_as_having_no_cjk_glyphs(self):
        # DejaVuSans draws the .notdef box for every CJK codepoint. Accepting it
        # would burn tofu into the stream.
        self.assertFalse(font_has_cjk_glyphs(LATIN_ONLY_FONT, 24))

    @unittest.skipUnless(have_cjk_font(), "no system CJK font on this host")
    def test_a_real_cjk_font_is_accepted(self):
        self.assertTrue(font_has_cjk_glyphs(CJK_FONTS[0], 24))


class TestFailFastAndFallback(unittest.TestCase):
    def test_missing_font_fails_fast_when_required(self):
        with self.assertRaises(FontUnavailableError):
            TextRenderer(cfg(overlay_font_path=MISSING_FONT, overlay_font_required=True))

    def test_latin_only_font_fails_fast_when_required(self):
        with self.assertRaises(FontUnavailableError):
            TextRenderer(cfg(overlay_font_path=LATIN_ONLY_FONT, overlay_font_required=True))

    def test_missing_font_falls_back_to_explicit_english_when_not_required(self):
        renderer = TextRenderer(cfg(overlay_font_path=MISSING_FONT, overlay_font_required=False))
        self.assertFalse(renderer.renders_cjk)
        # The fallback is a stated English string, never the CJK one, and never tofu.
        self.assertEqual(renderer.label(ZH, "PLEASE ADJUST"), "PLEASE ADJUST")

    @unittest.skipUnless(have_cjk_font(), "no system CJK font on this host")
    def test_a_working_renderer_uses_the_chinese_label(self):
        renderer = TextRenderer(cfg())
        self.assertTrue(renderer.renders_cjk)
        self.assertEqual(renderer.label(ZH, "PLEASE ADJUST"), ZH)


@unittest.skipUnless(have_cjk_font(), "no system CJK font on this host")
class TestAsciiFailFastAndFallback(unittest.TestCase):
    """The ASCII face is as load-bearing as the CJK one: no face, no drawing."""

    def ascii_cfg(self, path, required):
        return cfg(overlay_font_path=CJK_FONTS[0], overlay_ascii_font_path=path,
                   overlay_font_required=required)

    def test_a_missing_ascii_font_fails_fast_when_required(self):
        with self.assertRaises(FontUnavailableError):
            TextRenderer(self.ascii_cfg(MISSING_FONT, True))

    @unittest.skipUnless(os.path.isfile(PI_CJK_FONT), "DroidSansFallbackFull not installed")
    def test_a_cjk_only_font_as_the_ascii_face_fails_fast_when_required(self):
        # The live bug: the CJK font was doing both jobs and drew `A 12.3 px`
        # as a row of .notdef boxes. Having CJK glyphs must not buy it the
        # ASCII job.
        with self.assertRaises(FontUnavailableError):
            TextRenderer(self.ascii_cfg(PI_CJK_FONT, True))

    def test_the_failure_names_the_ascii_face_and_not_the_cjk_one(self):
        with self.assertRaises(FontUnavailableError) as caught:
            TextRenderer(self.ascii_cfg(MISSING_FONT, True))
        self.assertIn("ascii", str(caught.exception).lower())

    def test_a_missing_ascii_font_falls_back_to_english_when_not_required(self):
        renderer = TextRenderer(self.ascii_cfg(MISSING_FONT, False))
        self.assertFalse(renderer.renders_cjk, "a half-drawable line must not be drawn")
        self.assertEqual(renderer.unusable_reason, "no_ascii_font_found")
        self.assertEqual(renderer.label(ZH, "PLEASE ADJUST"), "PLEASE ADJUST")

    @unittest.skipUnless(os.path.isfile(PI_CJK_FONT), "DroidSansFallbackFull not installed")
    def test_a_tofu_ascii_face_falls_back_to_english_when_not_required(self):
        renderer = TextRenderer(self.ascii_cfg(PI_CJK_FONT, False))
        self.assertFalse(renderer.renders_cjk)
        self.assertEqual(renderer.unusable_reason, "ascii_font_has_no_ascii_glyphs")


@unittest.skipUnless(have_cjk_font() and have_ascii_font(), "need both faces")
class TestTwoFacePreload(unittest.TestCase):
    def setUp(self):
        self.renderer = TextRenderer(cfg())

    def test_the_two_faces_are_separate_files(self):
        self.assertTrue(self.renderer.renders_cjk)
        self.assertNotEqual(self.renderer.font_path, self.renderer.ascii_font_path)
        self.assertTrue(os.path.isfile(self.renderer.ascii_font_path))

    def test_both_faces_are_opened_once_at_each_configured_size(self):
        sizes = {self.renderer.main_size, self.renderer.detail_size}
        self.assertEqual(self.renderer.font_loads, 2 * len(sizes),
                         "both faces must be pre-opened at every configured size")

    def test_a_mixed_line_opens_no_font_while_streaming(self):
        loads = self.renderer.font_loads
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        for _ in range(40):
            self.renderer.draw_text(frame, "偏轉鏡 A：向左 12.3 px", (10, 10),
                                    self.renderer.detail_size, (255, 255, 255))
            self.renderer.draw_text(frame, ZH, (10, 60),
                                    self.renderer.main_size, (255, 255, 255))
        self.assertEqual(self.renderer.font_loads, loads,
                         "neither face may be re-opened while streaming")


@unittest.skipUnless(have_cjk_font() and have_ascii_font(), "need both faces")
class TestMixedLineRendering(unittest.TestCase):
    FINDING = "偏轉鏡 A：向左 12.3 px"
    WHITE = (255, 255, 255)

    def setUp(self):
        self.renderer = TextRenderer(cfg())
        self.size = self.renderer.detail_size

    @staticmethod
    def ink_rows(alpha):
        rows = np.nonzero(alpha.max(axis=1) > 0.25)[0]
        return int(rows.min()), int(rows.max())

    def test_a_mixed_line_is_one_sprite_rasterised_once_then_reused(self):
        before = self.renderer.cache_misses
        self.renderer.sprite(self.FINDING, self.size, self.WHITE)
        self.assertEqual(self.renderer.cache_misses, before + 1,
                         "the whole line is one sprite, not one per run")
        hits = self.renderer.cache_hits
        for _ in range(25):
            self.renderer.sprite(self.FINDING, self.size, self.WHITE)
        self.assertEqual(self.renderer.cache_misses, before + 1)
        self.assertEqual(self.renderer.cache_hits, hits + 25)

    def test_latin_keeps_its_baseline_inside_a_mixed_line(self):
        # Top-aligning the runs instead of sharing a baseline is the mistake
        # this pins: the `A` must occupy exactly the rows it occupies alone.
        alone = self.renderer.sprite("A", self.size, self.WHITE)
        mixed = self.renderer.sprite("請 A", self.size, self.WHITE)
        tail = mixed.alpha[:, -alone.alpha.shape[1]:]
        self.assertEqual(self.ink_rows(tail), self.ink_rows(alone.alpha))

    def test_the_latin_run_is_not_tofu(self):
        # Tofu draws every codepoint as the same box, so distinct Latin
        # characters would be pixel-identical.
        a = self.renderer.sprite("A", self.size, self.WHITE)
        b = self.renderer.sprite("B", self.size, self.WHITE)
        zero = self.renderer.sprite("0", self.size, self.WHITE)
        degree = self.renderer.sprite("°", self.size, self.WHITE)
        self.assertFalse(np.array_equal(a.alpha, b.alpha), "A and B drew the same box")
        self.assertFalse(np.array_equal(zero.alpha, degree.alpha), "0 and ° drew the same box")
        for sprite in (a, b, zero, degree):
            self.assertGreater(float(sprite.alpha.max()), 0.5, f"{sprite.text!r} has no ink")

    def test_both_scripts_put_ink_in_a_mixed_line(self):
        mixed = self.renderer.sprite(self.FINDING, self.size, self.WHITE)
        cjk_only = self.renderer.sprite("偏轉鏡", self.size, self.WHITE)
        ascii_only = self.renderer.sprite("A 12.3 px", self.size, self.WHITE)
        self.assertGreater(int((mixed.alpha > 0.25).sum()),
                           int((cjk_only.alpha > 0.25).sum()))
        self.assertGreater(int((mixed.alpha > 0.25).sum()),
                           int((ascii_only.alpha > 0.25).sum()))
        self.assertGreater(mixed.bgr.shape[1], cjk_only.bgr.shape[1])

    def test_no_ascender_or_descender_is_clipped(self):
        for text in (self.FINDING, "順時針 2.5°", "(12.3) px", "請調整 pgjq", "A請"):
            for size in (self.size, self.renderer.main_size):
                alpha = self.renderer.sprite(text, size, self.WHITE).alpha
                self.assertEqual(float(alpha[0].max()), 0.0, f"{text!r} clips at the top")
                self.assertEqual(float(alpha[-1].max()), 0.0, f"{text!r} clips at the bottom")
                self.assertEqual(float(alpha[:, 0].max()), 0.0, f"{text!r} clips at the left")
                self.assertEqual(float(alpha[:, -1].max()), 0.0, f"{text!r} clips at the right")

    def test_a_mixed_line_blends_without_raising_and_leaves_ink(self):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        self.renderer.draw_text(frame, self.FINDING, (10, 40), self.size, self.WHITE)
        self.assertGreater(int(np.count_nonzero(np.any(frame != 0, axis=2))), 100)


@unittest.skipUnless(have_cjk_font(), "no system CJK font on this host")
class TestSpriteCache(unittest.TestCase):
    def setUp(self):
        self.renderer = TextRenderer(cfg())

    def test_font_is_loaded_once_per_size_not_per_frame(self):
        loads = self.renderer.font_loads
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        for _ in range(40):
            self.renderer.draw_text(frame, ZH, (10, 10), self.renderer.main_size, (255, 255, 255))
        self.assertEqual(self.renderer.font_loads, loads,
                         "font must not be re-opened while streaming")

    def test_the_same_string_is_rasterised_once_and_then_reused(self):
        frame = np.zeros((360, 640, 3), dtype=np.uint8)
        self.renderer.draw_text(frame, ZH, (10, 10), 22, (255, 255, 255))
        after_first = self.renderer.cache_misses
        hits = self.renderer.cache_hits
        for _ in range(25):
            self.renderer.draw_text(frame, ZH, (10, 10), 22, (255, 255, 255))
        self.assertEqual(self.renderer.cache_misses, after_first, "no re-rasterisation")
        self.assertEqual(self.renderer.cache_hits, hits + 25)

    def test_a_different_string_or_size_or_colour_is_its_own_sprite(self):
        base = self.renderer.cache_misses
        self.renderer.sprite(ZH, 22, (255, 255, 255))
        self.renderer.sprite("已對準", 22, (255, 255, 255))
        self.renderer.sprite(ZH, 30, (255, 255, 255))
        self.renderer.sprite(ZH, 22, (0, 0, 255))
        self.assertEqual(self.renderer.cache_misses, base + 4)

    def test_cache_is_bounded(self):
        for i in range(self.renderer.cache_limit * 3):
            self.renderer.sprite(f"測試{i}", 22, (255, 255, 255))
        self.assertLessEqual(self.renderer.cache_size, self.renderer.cache_limit)

    def test_sprite_carries_an_alpha_mask_sized_to_the_text(self):
        sprite = self.renderer.sprite(ZH, 30, (255, 255, 255))
        self.assertEqual(sprite.alpha.shape, sprite.bgr.shape[:2])
        self.assertEqual(sprite.bgr.dtype, np.uint8)
        self.assertEqual(sprite.alpha.dtype, np.float32)
        self.assertGreater(sprite.alpha.max(), 0.5, "sprite must contain ink")
        # three CJK glyphs at size 30 occupy roughly 90px, not the whole frame
        self.assertLess(sprite.bgr.shape[1], 200)
        self.assertLess(sprite.bgr.shape[0], 60)


@unittest.skipUnless(have_cjk_font(), "no system CJK font on this host")
class TestBlending(unittest.TestCase):
    def setUp(self):
        self.renderer = TextRenderer(cfg())
        self.frame = np.zeros((360, 640, 3), dtype=np.uint8)

    def test_drawing_changes_pixels_only_in_the_text_region(self):
        self.renderer.draw_text(self.frame, ZH, (40, 60), 30, (255, 255, 255))
        changed = np.any(self.frame != 0, axis=2)
        self.assertGreater(int(changed.sum()), 100, "no ink was blended")
        ys, xs = np.nonzero(changed)
        self.assertGreaterEqual(int(xs.min()), 40)
        self.assertGreaterEqual(int(ys.min()), 60)
        self.assertLess(int(xs.max()), 40 + 200)
        self.assertLess(int(ys.max()), 60 + 60)

    def test_rendered_chinese_is_not_a_tofu_box(self):
        # A tofu box is a hollow rectangle: its ink sits on the border and its
        # interior is empty. Real glyphs put ink inside the bounding box too.
        sprite = self.renderer.sprite("請", 36, (255, 255, 255))
        ink = sprite.alpha > 0.25
        h, w = ink.shape
        interior = ink[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
        self.assertGreater(float(interior.mean()), 0.1,
                           "glyph interior is empty - this looks like a tofu box")

    def test_two_different_statuses_produce_different_pixels(self):
        a = np.zeros((80, 300, 3), dtype=np.uint8)
        b = np.zeros((80, 300, 3), dtype=np.uint8)
        self.renderer.draw_text(a, "已對準", (5, 5), 30, (255, 255, 255))
        self.renderer.draw_text(b, "無法判定", (5, 5), 30, (255, 255, 255))
        self.assertFalse(np.array_equal(a, b))

    def test_blending_clips_at_the_frame_edge_without_raising(self):
        for org in ((-30, -20), (620, 340), (639, 359), (0, 0)):
            self.renderer.draw_text(self.frame, ZH, org, 30, (255, 255, 255))
        self.assertEqual(self.frame.shape, (360, 640, 3))

    def test_drawing_does_not_convert_the_whole_frame(self):
        # A full-frame PIL round trip per frame is the thing being avoided; the
        # blend must touch only the sprite's own window.
        sprite = self.renderer.sprite(ZH, 22, (255, 255, 255))
        before = self.frame.copy()
        self.renderer.draw_text(self.frame, ZH, (100, 100), 22, (255, 255, 255))
        touched = int(np.count_nonzero(np.any(self.frame != before, axis=2)))
        self.assertLessEqual(touched, sprite.bgr.shape[0] * sprite.bgr.shape[1])

    def test_text_colour_is_honoured(self):
        self.renderer.draw_text(self.frame, "準", (10, 10), 30, (0, 0, 255))
        ink = self.frame[np.any(self.frame != 0, axis=2)]
        self.assertGreater(int(ink[:, 2].max()), 200, "red channel expected")
        self.assertEqual(int(ink[:, 0].max()), 0, "blue channel must stay empty")


if __name__ == "__main__":
    unittest.main(verbosity=2)
