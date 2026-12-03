"""Traditional Chinese text for the annotated stream.

`cv2.putText` draws Hershey strokes only: it has no CJK glyphs and silently
renders Chinese as garbage. So the Chinese text is rasterised by Pillow with a
real CJK font, and OpenCV only alpha-blends the result.

Cost control, which is the whole reason this is a module and not three lines in
the overlay:

* Fonts are opened once per size at construction. Never per frame.
* Each distinct (text, size, colour) is rasterised once into a small sprite and
  cached. Steady-state streaming is then a bounded number of small blends.
* The blend touches only the sprite's own window. There is no per-frame
  whole-frame BGR->PIL->BGR conversion.

Two faces, not one: the Pi's `DroidSansFallbackFull` has real CJK glyphs but
draws every one of `AB09°.,:+-=/()` as the same hollow `.notdef` box, so a
status line like `偏轉鏡 A：向左 12.3 px` needs a Latin face as well. Each line
is cut by `segment_runs` into the runs each face can draw, and the runs are laid
out on one shared baseline into a single line sprite - so the cache, and
everything downstream of it, still sees one sprite per line.

Tofu safety: a font can exist and still have no glyphs for the script it is
being asked to draw, in which case Pillow draws the `.notdef` box. That is
detected by comparing a rendered sample glyph against the `.notdef` glyph
itself, for both faces. A face that fails its check is either fatal
(`overlay_font_required`) or forces the explicit English fallback - it is never
used to draw boxes.
"""
from __future__ import annotations

import math
import os
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Only ever used for the ASCII fallback: it has no CJK glyphs at all.
_CV_FONT = cv2.FONT_HERSHEY_SIMPLEX

# Probed in order when `overlay_font_path` is null. Deployment prerequisite:
# at least one of these (or an explicit path) must exist on the target.
FONT_CANDIDATES: Tuple[str, ...] = (
    # Raspberry Pi OS: fonts-droid-fallback
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    # Debian/Ubuntu dev hosts: fonts-wqy-zenhei
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/wqy/wqy-microhei.ttc",
    # fonts-noto-cjk
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJKtc-Regular.otf",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    # fonts-arphic-uming / ukai
    "/usr/share/fonts/truetype/arphic/uming.ttc",
)

# The Latin half of a mixed line. Probed in order when `overlay_ascii_font_path`
# is null. Deployment prerequisite, exactly as for the CJK face.
ASCII_FONT_CANDIDATES: Tuple[str, ...] = (
    # Raspberry Pi OS and Debian/Ubuntu: fonts-dejavu-core. The shipped default.
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    # fonts-liberation / fonts-liberation2
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
    "/usr/share/fonts/truetype/liberation2/LiberationSans-Regular.ttf",
    # fonts-freefont-ttf
    "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    # fonts-noto-core
    "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
)

# Sample glyphs the overlay actually needs. A font must render all of them.
CJK_PROBE = "請調整已對準追蹤中偏轉鏡校正十字向左右上下順逆時針"
# Everything the ASCII face has to draw: the `A`/`B` part letters, the measured
# magnitudes, the degree sign and the punctuation the lines are built from.
ASCII_PROBE = "AB09°.,:+-=/()"
# A codepoint no font defines, so Pillow is forced to draw `.notdef`.
_NOTDEF_PROBE = "￿"

_DEFAULT_CACHE_LIMIT = 64

# One transparent pixel of margin around a sprite, so antialiased edges and any
# glyph that overhangs its advance width still have somewhere to land.
_SPRITE_PAD = 1
# Pillow anchor "ls": x is the run's left edge, y is the text baseline. Laying
# every run out against this one anchor is what shares the baseline.
_BASELINE_ANCHOR = "ls"

# Run kinds, i.e. which face draws a slice of a line.
RUN_CJK = "cjk"
RUN_ASCII = "ascii"

# The degree sign is Latin-1, not ASCII, but it belongs to the Latin face: the
# CJK fallback fonts do not have it either.
_ASCII_EXTRA = "°"


class FontUnavailableError(RuntimeError):
    """No usable CJK or Latin face, and the config demands both."""


@dataclass(frozen=True)
class Sprite:
    """A pre-rendered text tile: solid colour plus a 0..1 coverage mask."""
    bgr: np.ndarray      # (h, w, 3) uint8
    alpha: np.ndarray    # (h, w) float32 in 0..1
    text: str
    size: int


def _resolve_path(configured: Any, candidates: Tuple[str, ...]) -> Optional[str]:
    """The configured font if it exists, else the first system candidate."""
    if configured:
        return str(configured) if os.path.isfile(str(configured)) else None
    for candidate in candidates:
        if os.path.isfile(candidate):
            return candidate
    return None


def resolve_font_path(cfg: Dict[str, Any]) -> Optional[str]:
    """The CJK face: `overlay_font_path`, else the first system candidate."""
    return _resolve_path(cfg.get("overlay_font_path"), FONT_CANDIDATES)


def resolve_ascii_font_path(cfg: Dict[str, Any]) -> Optional[str]:
    """The Latin face: `overlay_ascii_font_path`, else the first candidate."""
    return _resolve_path(cfg.get("overlay_ascii_font_path"), ASCII_FONT_CANDIDATES)


def _run_kind(char: str) -> Optional[str]:
    """Which face draws `char`, or None for whitespace, which either can."""
    if char.isspace():
        return None
    if "!" <= char <= "~" or char in _ASCII_EXTRA:
        return RUN_ASCII
    return RUN_CJK


def segment_runs(text: str) -> Tuple[Tuple[str, str], ...]:
    """Cut `text` into consecutive `(kind, run)` slices, one face per run.

    Whitespace has no ink, so it never opens a run of its own: it joins the run
    already open, or the one about to open at the start of the line. That keeps
    `偏轉鏡 A：向左 12.3 px` at four runs instead of eight, and leaves no
    whitespace to be measured in the wrong face.
    """
    runs: list = []
    pending = ""          # whitespace not yet assigned to a run
    for char in text:
        kind = _run_kind(char)
        if kind is None:
            pending += char
            continue
        if runs and runs[-1][0] == kind:
            runs[-1][1] += pending + char
        elif runs:
            runs[-1][1] += pending
            runs.append([kind, char])
        else:
            runs.append([kind, pending + char])
        pending = ""
    if pending:
        if runs:
            runs[-1][1] += pending
        else:
            # A line of nothing but whitespace: either face draws it the same.
            runs.append([RUN_ASCII, pending])
    return tuple((kind, run) for kind, run in runs)


def _render_glyph(font: ImageFont.FreeTypeFont, text: str, box: int) -> np.ndarray:
    image = Image.new("L", (box, box), 0)
    ImageDraw.Draw(image).text((1, 1), text, fill=255, font=font)
    return np.asarray(image)


def _font_has_glyphs(font_path: str, size: int, probe: str) -> bool:
    """True only if the font really draws every glyph in `probe`.

    Compares each probe glyph with the font's own `.notdef` rendering, and
    rejects anything that came out blank. A Latin font maps every CJK codepoint
    to that same box, and the Pi's CJK fallback maps every Latin one to it,
    which is exactly the tofu this check exists to prevent. A file that is not
    a font at all cannot be opened, and fails the same way.
    """
    try:
        font = ImageFont.truetype(font_path, int(size))
    except (OSError, ValueError):
        return False
    box = int(size) * 2 + 4
    notdef = _render_glyph(font, _NOTDEF_PROBE, box)
    for char in probe:
        rendered = _render_glyph(font, char, box)
        if np.array_equal(rendered, notdef) or not rendered.any():
            return False
    return True


def font_has_cjk_glyphs(font_path: str, size: int, probe: str = CJK_PROBE) -> bool:
    """True only if the font really draws the CJK glyphs the overlay needs."""
    return _font_has_glyphs(font_path, size, probe)


def font_has_ascii_glyphs(font_path: str, size: int, probe: str = ASCII_PROBE) -> bool:
    """True only if the font really draws the Latin glyphs the overlay needs.

    Having CJK glyphs says nothing about having these: `DroidSansFallbackFull`
    passes `font_has_cjk_glyphs` and fails this.
    """
    return _font_has_glyphs(font_path, size, probe)


class TextRenderer:
    """Cached two-face sprite renderer with an explicit English fallback."""

    def __init__(self, cfg: Dict[str, Any], cache_limit: int = _DEFAULT_CACHE_LIMIT):
        self.main_size = int(cfg["overlay_font_size_main"])
        self.detail_size = int(cfg["overlay_font_size_detail"])
        self.cache_limit = int(cache_limit)

        self._cache: "OrderedDict[Tuple[str, int, Tuple[int, int, int]], Sprite]" = OrderedDict()
        # One cache per face, keyed by size. Both are filled at construction.
        self._cjk_fonts: Dict[int, ImageFont.FreeTypeFont] = {}
        self._ascii_fonts: Dict[int, ImageFont.FreeTypeFont] = {}
        self.cache_hits = 0
        self.cache_misses = 0
        self.font_loads = 0

        required = bool(cfg["overlay_font_required"])
        cjk_path = resolve_font_path(cfg)
        ascii_path = resolve_ascii_font_path(cfg)
        self.font_path: Optional[str] = None
        self.ascii_font_path: Optional[str] = None
        self.renders_cjk = False
        self.unusable_reason: Optional[str] = None

        # Both faces or neither: half a status line drawn and half in boxes is
        # the tofu, so a missing Latin face disqualifies the whole sprite path.
        if cjk_path is None:
            self.unusable_reason = "no_font_found"
        elif not font_has_cjk_glyphs(cjk_path, self.detail_size):
            self.unusable_reason = "font_has_no_cjk_glyphs"
        elif ascii_path is None:
            self.unusable_reason = "no_ascii_font_found"
        elif not font_has_ascii_glyphs(ascii_path, self.detail_size):
            self.unusable_reason = "ascii_font_has_no_ascii_glyphs"
        else:
            self.font_path = cjk_path
            self.ascii_font_path = ascii_path
            self.renders_cjk = True

        if not self.renders_cjk:
            if required:
                # Fail fast at start-up: a stream of tofu boxes is worse than a
                # service that refuses to start and says why.
                raise FontUnavailableError(
                    f"no usable overlay fonts ({self.unusable_reason}); set "
                    f"overlay_font_path to a CJK font ({', '.join(FONT_CANDIDATES)}) "
                    f"and overlay_ascii_font_path to a Latin/ascii font "
                    f"({', '.join(ASCII_FONT_CANDIDATES)})"
                )
            return

        # Pre-open both faces at both configured sizes, so streaming never
        # opens a font: `font_loads` must stand still once frames start.
        for size in {self.main_size, self.detail_size}:
            self._face(RUN_CJK, size)
            self._face(RUN_ASCII, size)

    # ---------------- fonts ----------------

    def _face(self, kind: str, size: int) -> ImageFont.FreeTypeFont:
        """The face that draws `kind` at `size`, opened at most once."""
        size = int(size)
        if kind == RUN_ASCII:
            cache, path = self._ascii_fonts, self.ascii_font_path
        else:
            cache, path = self._cjk_fonts, self.font_path
        font = cache.get(size)
        if font is None:
            font = ImageFont.truetype(path, size)
            cache[size] = font
            self.font_loads += 1
        return font

    # ---------------- labels ----------------

    def label(self, chinese: str, english: str) -> str:
        """The Chinese string, or the stated English one if CJK is unavailable."""
        return chinese if self.renders_cjk else english

    # ---------------- sprites ----------------

    @property
    def cache_size(self) -> int:
        return len(self._cache)

    def sprite(self, text: str, size: int, colour: Tuple[int, int, int]) -> Sprite:
        """Rasterise once, then serve from the cache."""
        key = (text, int(size), (int(colour[0]), int(colour[1]), int(colour[2])))
        cached = self._cache.get(key)
        if cached is not None:
            self._cache.move_to_end(key)
            self.cache_hits += 1
            return cached

        self.cache_misses += 1
        sprite = self._rasterise(text, int(size), key[2])
        self._cache[key] = sprite
        while len(self._cache) > self.cache_limit:
            self._cache.popitem(last=False)
        return sprite

    def _rasterise(self, text: str, size: int, colour: Tuple[int, int, int]) -> Sprite:
        """Lay every run of the line onto one shared baseline, in one tile.

        The whole line becomes a single sprite, so the caller's cache and the
        blend are unchanged by there being two faces. The baseline sits at the
        deepest ascent of *both* faces - not just the ones this line happens to
        use - so a pure-Chinese line and a mixed one at the same size put their
        baseline in the same place and stacked lines do not jitter. Baseline
        and tile are then widened by any run whose own ink reaches past the
        face metrics, so neither ascenders nor descenders clip.
        """
        runs = [(self._face(kind, size), run) for kind, run in segment_runs(text)]

        ascent = descent = 0
        for kind in (RUN_CJK, RUN_ASCII):
            face_ascent, face_descent = self._face(kind, size).getmetrics()
            ascent = max(ascent, face_ascent)
            descent = max(descent, face_descent)

        # Measure first, so the tile is the size of the text and nothing more.
        top, bottom = float(-ascent), float(descent)
        left = right = cursor = 0.0
        placed = []
        for font, run in runs:
            ink_left, ink_top, ink_right, ink_bottom = font.getbbox(run, anchor=_BASELINE_ANCHOR)
            left = min(left, cursor + ink_left)
            right = max(right, cursor + ink_right)
            top = min(top, float(ink_top))
            bottom = max(bottom, float(ink_bottom))
            placed.append((font, run, int(round(cursor))))
            cursor += font.getlength(run)
        right = max(right, cursor)

        x_origin = _SPRITE_PAD - int(math.floor(left))
        baseline = _SPRITE_PAD - int(math.floor(top))
        width = max(1, x_origin + int(math.ceil(right)) + _SPRITE_PAD)
        height = max(1, baseline + int(math.ceil(bottom)) + _SPRITE_PAD)

        image = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(image)
        for font, run, offset in placed:
            draw.text((x_origin + offset, baseline), run, fill=255, font=font,
                      anchor=_BASELINE_ANCHOR)
        mask = np.asarray(image).astype(np.float32) / 255.0

        tile = np.empty((height, width, 3), dtype=np.uint8)
        tile[:, :] = np.array(colour, dtype=np.uint8)
        return Sprite(bgr=tile, alpha=mask, text=text, size=size)

    # ---------------- blending ----------------

    def draw_text(self, frame_bgr: np.ndarray, text: str, org: Tuple[int, int],
                  size: int, colour: Tuple[int, int, int]) -> None:
        """Alpha-blend a cached sprite into the frame, in place, clipped.

        With no usable CJK font (and the config permitting that), there is no
        Pillow font to rasterise with, so the caller's already-English text is
        drawn with OpenCV's built-in stroke font instead.
        """
        if not self.renders_cjk:
            self._draw_ascii(frame_bgr, text, org, size, colour)
            return
        sprite = self.sprite(text, size, colour)
        self.blit(frame_bgr, sprite, org)

    @staticmethod
    def _draw_ascii(frame_bgr: np.ndarray, text: str, org: Tuple[int, int],
                    size: int, colour: Tuple[int, int, int]) -> None:
        """Hershey fallback. `org` stays top-left, as in the sprite path."""
        scale = max(0.3, float(size) / 32.0)
        thickness = 2 if size >= 28 else 1
        (_, text_h), baseline = cv2.getTextSize(text, _CV_FONT, scale, thickness)
        baseline_y = int(org[1]) + text_h + baseline
        cv2.putText(frame_bgr, text, (int(org[0]), baseline_y), _CV_FONT, scale,
                    tuple(int(c) for c in colour), thickness, cv2.LINE_AA)

    @staticmethod
    def blit(frame_bgr: np.ndarray, sprite: Sprite, org: Tuple[int, int]) -> None:
        """Blend one sprite at `org` (top-left), clipping at the frame edges."""
        frame_h, frame_w = frame_bgr.shape[:2]
        sprite_h, sprite_w = sprite.alpha.shape

        x0, y0 = int(org[0]), int(org[1])
        # Clip the destination window, then the matching source window.
        dx0, dy0 = max(0, x0), max(0, y0)
        dx1, dy1 = min(frame_w, x0 + sprite_w), min(frame_h, y0 + sprite_h)
        if dx1 <= dx0 or dy1 <= dy0:
            return
        sx0, sy0 = dx0 - x0, dy0 - y0
        sx1, sy1 = sx0 + (dx1 - dx0), sy0 + (dy1 - dy0)

        window = frame_bgr[dy0:dy1, dx0:dx1]
        alpha = sprite.alpha[sy0:sy1, sx0:sx1, None]
        tile = sprite.bgr[sy0:sy1, sx0:sx1]
        blended = window.astype(np.float32) * (1.0 - alpha) + tile.astype(np.float32) * alpha
        frame_bgr[dy0:dy1, dx0:dx1] = blended.astype(np.uint8)
