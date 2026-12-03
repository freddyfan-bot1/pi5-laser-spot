"""Deterministic synthetic camera frames of the deployed IR-Catcher screen.

This is *test input*, written by hand from the screen contract, and it must stay
independent of `detector/`:

* It never imports a production module, so a feature measurement cannot be
  validated against the very code that produced the pixels.
* It draws with plain `cv2.line` / `cv2.circle` and its own trigonometry.

Screen contract being modelled (as deployed):

* mid-tone background, one bright circular spot
* dark upright cross A, arms nominally at 0 deg and 90 deg
* dark diagonal cross B, arms nominally at 45 deg and 135 deg
* A and B share one intersection point; together they look like the glyph 米
* deflection mirror A moves the spot horizontally only, mirror B vertically only
* cross A / cross B rotation is each cross's own angle error

Angle convention: degrees are image-space, measured with `atan2(dy, dx)` where y
grows downward, so a *positive* rotation looks clockwise on screen.
"""
from __future__ import annotations

import math
from typing import List, Optional, Tuple

import cv2
import numpy as np

DEFAULT_SIZE = (640, 360)
DEFAULT_CENTER = (320.0, 180.0)


def _arm(img, center, angle_deg, length, colour, width):
    """Draw one full chord through `center` at `angle_deg` (both directions)."""
    rad = math.radians(angle_deg)
    dx, dy = math.cos(rad) * length, math.sin(rad) * length
    p0 = (int(round(center[0] - dx)), int(round(center[1] - dy)))
    p1 = (int(round(center[0] + dx)), int(round(center[1] + dy)))
    cv2.line(img, p0, p1, colour, width, cv2.LINE_AA)


def render_screen(
    size: Tuple[int, int] = DEFAULT_SIZE,
    center: Tuple[float, float] = DEFAULT_CENTER,
    spot_offset: Tuple[float, float] = (0.0, 0.0),
    cross_a_rot_deg: float = 0.0,
    cross_b_rot_deg: float = 0.0,
    background: int = 110,
    line_level: int = 28,
    spot_level: int = 250,
    spot_radius: int = 11,
    line_width: int = 4,
    draw_spot: bool = True,
    draw_cross_a: bool = True,
    draw_cross_b: bool = True,
    noise_sigma: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """One synthetic BGR camera frame of the screen.

    `spot_offset` is (dx, dy) of the bright spot from the cross intersection, in
    pixels: +dx = spot sits right of the intersection, +dy = spot sits below it.
    """
    width, height = int(size[0]), int(size[1])
    img = np.full((height, width, 3), int(background), dtype=np.uint8)
    reach = int(math.hypot(width, height))

    dark = (int(line_level),) * 3
    if draw_cross_a:
        for nominal in (0.0, 90.0):
            _arm(img, center, nominal + cross_a_rot_deg, reach, dark, line_width)
    if draw_cross_b:
        for nominal in (45.0, 135.0):
            _arm(img, center, nominal + cross_b_rot_deg, reach, dark, line_width)

    if draw_spot:
        sx = center[0] + float(spot_offset[0])
        sy = center[1] + float(spot_offset[1])
        # A camera sees a soft halo around a bright spot, not a hard disc.
        halo = int(round(background + 0.35 * (spot_level - background)))
        cv2.circle(img, (int(round(sx)), int(round(sy))), int(spot_radius * 1.6),
                   (halo,) * 3, -1, cv2.LINE_AA)
        cv2.circle(img, (int(round(sx)), int(round(sy))), int(spot_radius),
                   (int(spot_level),) * 3, -1, cv2.LINE_AA)

    if noise_sigma > 0.0:
        rng = np.random.default_rng(seed)
        noisy = img.astype(np.int16) + rng.normal(0.0, noise_sigma, img.shape).astype(np.int16)
        img = np.clip(noisy, 0, 255).astype(np.uint8)
    return img


def render_lit_screen(
    size: Tuple[int, int] = DEFAULT_SIZE,
    center: Tuple[float, float] = DEFAULT_CENTER,
    spot_offset: Tuple[float, float] = (0.0, 0.0),
    cross_a_rot_deg: float = 0.0,
    cross_b_rot_deg: float = 0.0,
    background: int = 110,
    halo_radius: float = 60.0,
    halo_peak: int = 200,
    spot_level: int = 255,
    spot_radius: int = 12,
    arm_reach: float = 46.0,
    arm_transmission: float = 0.55,
    arms: Optional[Tuple[float, ...]] = None,
    line_width: int = 4,
    clutter: bool = True,
    clutter_level: int = 22,
    noise_sigma: float = 0.0,
    seed: int = 0,
) -> np.ndarray:
    """The screen as a camera actually sees it: arms visible only where it is lit.

    `render_screen` draws the 米 at a flat dark level across the whole frame,
    which makes the arms the darkest thing present. A real alignment screen does
    not look like that, and the difference is what this models:

    * The laser lights a **halo** around wherever it lands. The 米 is only
      legible inside that halo - it blocks a fraction (`arm_transmission`) of
      whatever light reaches it, so an arm crossing the bright halo is still a
      *mid-tone* pixel, far brighter than an unlit part of the screen.
    * The camera also frames things that are genuinely darker than any arm:
      the screen bezel, and reflections off it (`clutter`). These sit near the
      edge of the region, nowhere near the spot.

    The consequence is the one that matters for measurement: a dark cut chosen
    from the whole region's percentiles lands *below* every arm pixel, because
    the bezel - not the 米 - owns the dark end of the histogram. The arms are
    dark only relative to their own lit surroundings.

    The halo follows the spot; the 米 stays put at `center`.
    """
    width, height = int(size[0]), int(size[1])
    sx = float(center[0]) + float(spot_offset[0])
    sy = float(center[1]) + float(spot_offset[1])

    ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
    # Smooth radial falloff of the lit area, zero beyond halo_radius.
    radius = np.hypot(xs - sx, ys - sy) / float(halo_radius)
    lit = np.clip(1.0 - radius * radius, 0.0, 1.0)
    img = float(background) + (float(halo_peak) - float(background)) * lit

    # The 米 blocks a fixed fraction of whatever light reaches it, so it is only
    # legible where there is light to block. Drawn on its own layer so that
    # anti-aliased overlaps between arms do not darken twice.
    #
    # `arms` selects which of the four are legible in *this* frame. On the real
    # screen the halo only reaches part of the 米 at a time, so which arms a
    # camera can see changes as the spot moves; naming them explicitly keeps
    # that deterministic instead of a side effect of the halo geometry.
    drawn = np.zeros((height, width), dtype=np.uint8)
    wanted = (0.0, 90.0, 45.0, 135.0) if arms is None else tuple(float(a) for a in arms)
    for nominal, rotation in ((0.0, cross_a_rot_deg), (90.0, cross_a_rot_deg),
                              (45.0, cross_b_rot_deg), (135.0, cross_b_rot_deg)):
        if nominal in wanted:
            _arm(drawn, center, nominal + rotation, float(arm_reach), 255, line_width)
    blocked = drawn.astype(np.float32) / 255.0
    img = img * (1.0 - blocked * (1.0 - float(arm_transmission)))

    if clutter:
        # The bezel down the right-hand side and along the bottom, plus two
        # reflections off it: long, oblique, darker than any arm pixel, and all
        # of them well away from the 米. Their orientations are deliberately
        # close to the four nominals, so a line search that is allowed to roam
        # the whole region finds "four arms" in the bezel and crosses them at a
        # point that has nothing to do with the screen pattern.
        dark = np.zeros((height, width), dtype=np.uint8)
        for (x0, y0), (x1, y1), thickness in (
            ((0.875, 0.06), (0.915, 0.94), 7),   # right bezel   ~ 87 deg
            ((0.09, 0.92), (0.97, 0.97), 7),     # bottom bezel  ~  2 deg
            ((0.67, 0.08), (0.875, 0.42), 5),    # reflection    ~ 59 -> 45 slot
            ((0.78, 0.89), (0.95, 0.58), 5),     # reflection    ~137 deg
        ):
            cv2.line(dark, (int(x0 * width), int(y0 * height)),
                     (int(x1 * width), int(y1 * height)), 255, thickness, cv2.LINE_AA)
        cv2.ellipse(dark, (int(width * 0.11), int(height * 0.84)),
                    (int(width * 0.15), int(height * 0.13)), 18.0, 0, 360, 255, -1)
        img = np.where(dark > 0, float(clutter_level), img)

    img = np.clip(img, 0, 255)

    # The spot core is bright enough to wash the pattern out where it lands.
    core = np.zeros((height, width), dtype=np.uint8)
    cv2.circle(core, (int(round(sx)), int(round(sy))), int(spot_radius), 255, -1, cv2.LINE_AA)
    img = np.where(core > 0, float(spot_level), img)

    if noise_sigma > 0.0:
        rng = np.random.default_rng(seed)
        img = img + rng.normal(0.0, float(noise_sigma), img.shape)

    gray = np.clip(img, 0, 255).astype(np.uint8)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


# A short run of frames of one unmoving 米, lit from a different place each time.
# The spot steps around the intersection and a different pair of arms is legible
# in each frame, which is the recorded clip's behaviour in miniature: on
# `evidence/optical-alignment-screen-20261201/two-cycles-cam.mp4` arm 0 is
# legible in 42 of 107 samples while the intersection itself holds to about a
# pixel. Each frame on its own shows two arms; the four frames between them show
# all four.
#
# The laser walks a small circuit around the intersection rather than jumping
# across it: consecutive frames are ~18px apart, which is what the clip's own
# sample-to-sample displacement looks like (median 0.5px, p90 20px). A re-aim
# on that clip is 36-40px, and modelling one is the separate job of a test that
# wants the evidence dropped.
SEQUENCE_SPOT_STEPS: Tuple[Tuple[float, float], ...] = (
    (-13.0, 0.0), (0.0, -13.0), (13.0, 0.0), (0.0, 13.0),
)
SEQUENCE_LIT_ARMS: Tuple[Tuple[float, ...], ...] = (
    (0.0, 90.0), (45.0, 135.0), (0.0, 45.0), (90.0, 135.0),
)


def render_lit_sequence(
    center: Tuple[float, float] = DEFAULT_CENTER,
    spot_steps: Tuple[Tuple[float, float], ...] = SEQUENCE_SPOT_STEPS,
    lit_arms: Tuple[Tuple[float, ...], ...] = SEQUENCE_LIT_ARMS,
    halo_radius: float = 40.0,
    arm_reach: float = 60.0,
    **kwargs,
) -> List[np.ndarray]:
    """Consecutive frames of one fixed 米, each lighting a different part of it.

    The intersection stays exactly where `center` says throughout - what moves
    is the laser. So anything a measurement recovers about *where the cross is*
    has to come from the pattern, and anything it recovers about *where the
    spot is* has to come from the frame it is looking at.

    `spot_steps` and `lit_arms` are walked together, one pair per frame, so the
    caller decides both how far the halo moves and which arms it reaches. They
    must be the same length; a frame is not allowed to be implicit here.
    """
    if len(spot_steps) != len(lit_arms):
        raise ValueError("spot_steps and lit_arms must describe the same frames")
    return [
        render_lit_screen(center=center, spot_offset=offset, arms=arms,
                          halo_radius=halo_radius, arm_reach=arm_reach, **kwargs)
        for offset, arms in zip(spot_steps, lit_arms)
    ]


def flat_frame(level: int, size: Tuple[int, int] = DEFAULT_SIZE) -> np.ndarray:
    """Featureless frame: no spot, no arms, nothing to measure."""
    return np.full((int(size[1]), int(size[0]), 3), int(level), dtype=np.uint8)


def dim_frame(scale: float = 0.18, **kwargs) -> np.ndarray:
    """A correctly composed screen that the camera has badly underexposed."""
    frame = render_screen(**kwargs)
    return np.clip(frame.astype(np.float32) * float(scale), 0, 255).astype(np.uint8)


def blown_frame(gain: float = 3.4, **kwargs) -> np.ndarray:
    """A correctly composed screen that the camera has blown out."""
    frame = render_screen(**kwargs)
    return np.clip(frame.astype(np.float32) * float(gain) + 60.0, 0, 255).astype(np.uint8)


def noise_only(sigma: float = 40.0, level: int = 120, size: Tuple[int, int] = DEFAULT_SIZE,
               seed: int = 11) -> np.ndarray:
    """Sensor noise with no screen content at all."""
    rng = np.random.default_rng(seed)
    base = np.full((int(size[1]), int(size[0]), 3), int(level), dtype=np.int16)
    out = base + rng.normal(0.0, sigma, base.shape).astype(np.int16)
    return np.clip(out, 0, 255).astype(np.uint8)


def spot_only(center: Tuple[float, float] = DEFAULT_CENTER, **kwargs) -> np.ndarray:
    """Bright spot, no arms: the crosses are not visible to the camera."""
    return render_screen(center=center, draw_cross_a=False, draw_cross_b=False, **kwargs)


def cross_only(center: Tuple[float, float] = DEFAULT_CENTER, **kwargs) -> np.ndarray:
    """Both crosses, no spot: there is nothing to measure an offset from."""
    return render_screen(center=center, draw_spot=False, **kwargs)


def embed(frame: np.ndarray, size: Tuple[int, int], origin: Tuple[int, int],
          surround: int = 6) -> np.ndarray:
    """Paste a rendered screen into a larger, nearly black camera frame.

    Used to exercise ROI handling: outside the screen the camera sees the dark
    room, which must not be mistaken for cross arms.
    """
    out = np.full((int(size[1]), int(size[0]), 3), int(surround), dtype=np.uint8)
    x, y = int(origin[0]), int(origin[1])
    h, w = frame.shape[:2]
    out[y:y + h, x:x + w] = frame
    return out


def roi_for(frame_size: Tuple[int, int], origin: Tuple[int, int],
            inset: int = 0) -> list:
    """[x, y, w, h] of an embedded screen, optionally inset."""
    return [int(origin[0]) + inset, int(origin[1]) + inset,
            int(frame_size[0]) - 2 * inset, int(frame_size[1]) - 2 * inset]


def expected_intersection(center: Tuple[float, float] = DEFAULT_CENTER,
                          origin: Optional[Tuple[int, int]] = None) -> Tuple[float, float]:
    """Ground truth the renderer was asked to draw, in full-frame pixels."""
    ox, oy = (0, 0) if origin is None else origin
    return (float(center[0]) + ox, float(center[1]) + oy)
