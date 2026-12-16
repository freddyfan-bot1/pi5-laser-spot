"""Configuration for the IR-Catcher alignment detector.

Every threshold is data, not a literal buried in the algorithm, so the live
behaviour can be retuned against real screen/camera pixels without a code
change. Validation is strict and fails loudly at start-up rather than producing
silently wrong diagnoses.

Two deliberate properties of this schema:

* There is **no absolute brightness threshold** for the spot. `spot_rel_threshold`
  and `dark_rel_threshold` are fractions between the measured background and the
  measured extremes of the frame, so a dim or a bright camera exposure both work.
* `analysis_fps` is independent of `output_fps`: /laser keeps streaming at
  `output_fps` while the four-factor measurement runs at the lower rate.
"""
from __future__ import annotations

import copy
import json
import math
import os
from typing import Any, Dict, Optional

CONFIG_ENV = "LASER_SPOT_CONFIG"
DEFAULT_CONFIG_PATH = "/opt/pi5-laser-spot/config/detector.json"

DEFAULT_CONFIG: Dict[str, Any] = {
    # Subscribe to the existing published stream. Never open the CSI camera.
    "source_url": "rtsp://127.0.0.1:8554/cam",
    "source_name": "cam",
    "publish_url": "rtsp://127.0.0.1:8554/laser",
    "api_host": "0.0.0.0",
    "api_port": 8091,

    # ---- relative brightness / exposure ----
    # Spot mask level = background + spot_rel_threshold * (bright_pct - background).
    "spot_rel_threshold": 0.55,
    # Generic fixtures use luminance. The formal catcher profile uses green
    # excess so its large matte-gray receiver cannot become the laser spot.
    "spot_color_mode": "luminance",
    "spot_green_excess_min": 40.0,
    # Dark mask level = background - dark_rel_threshold * (background - dark_pct).
    "dark_rel_threshold": 0.45,
    # bright_pct - dark_pct below this means there is nothing to measure.
    "min_dynamic_range": 35,
    # The brightest percentile below this means the frame is underexposed.
    "underexposed_bright_max": 70,
    # Fraction of near-saturated pixels, and background level, that mean overexposed.
    "overexposed_saturated_fraction": 0.25,
    "overexposed_background_min": 215,
    # Minimum separation of the bright/dark ends from the background before the
    # corresponding feature is believed to exist at all. Without these, a frame
    # with no spot (or no arms) collapses its percentile onto the background and
    # the relative cut would mask half the region.
    "min_spot_contrast": 25,
    "min_dark_contrast": 15,

    # ---- feature measurement ----
    "morph_open_px": 3,
    "morph_close_px": 3,
    "min_spot_area_px": 40.0,
    "max_spot_area_px": 20000.0,
    # Hough accumulator for the four dark arms. The angular step has to be well
    # below angle_tolerance_deg or the tolerance could not be judged at all.
    "hough_rho_px": 1,
    "hough_theta_deg": 0.25,
    "hough_min_votes": 120,
    # How far from a nominal arm angle (0/45/90/135) a detected line may sit and
    # still be assigned to it. Must stay below 22.5 so nominals cannot overlap.
    "line_assign_max_deg": 18.0,
    # Dark pixels this close to the analysed-region border are dropped, so the
    # border itself cannot be mistaken for a straight arm.
    "mask_border_suppress_px": 2,

    # ---- where the arms are looked for ----
    # The 米 is only legible where the laser lights the screen, so the line
    # search runs in a disc around the measured spot rather than over the whole
    # region. Anything further out - the screen bezel, reflections off it - is
    # darker than any arm and would otherwise win the line search outright.
    #   radius = scale * (equivalent radius of the measured spot) + margin
    "arm_search_radius_scale": 2.5,
    # The largest spot-to-cross offset that must still be measurable, plus
    # enough arm either side of the cross to fit a line to. This is the knob to
    # raise if a badly misaligned screen reports arms_incomplete.
    "arm_search_margin_px": 45.0,
    # Hard cap. Without it a large spot would grow the region back out to the
    # whole frame, which is the failure this whole mechanism exists to avoid.
    "arm_search_max_radius_px": 120.0,
    # Black-hat structuring element: how wide a dark ridge can be and still
    # count as an arm. Must exceed the arm's drawn width in processing pixels.
    "arm_ridge_width_px": 9,
    # Fraction of the measured bright spot radius excluded as a washed-out core.
    # Small catcher targets carry useful dark arms inside the bright disc, so
    # excluding the full spot would erase the feature being measured.
    "arm_spot_exclusion_scale": 0.8,
    # Arm mask level, as a fraction of the strongest ridge response in the
    # region. Relative for the same reason every other level here is: how far
    # an arm sits below its surroundings depends on how brightly it is lit.
    "arm_rel_threshold": 0.35,
    # Hough votes for the local search, as a fraction of the search radius. An
    # arm crossing the disc is up to 2*radius long, so a count tuned for the
    # whole region (hough_min_votes) would reject every real arm.
    "arm_min_votes_frac": 0.40,
    # How many recent analysed frames `ArmWindow` may merge arms over. The
    # laser lights only part of the 米 at a time, so a single frame often shows
    # two or three arms of a cross that has not moved at all. 1 = per-frame
    # only. Keep this short: it bounds how stale a reported arm can be.
    "arm_window_frames": 5,
    # Merged arms must still meet at one point, to within this RMS distance,
    # or the window reports nothing. This is what stops arms from two
    # different screen positions being blended into a cross that never existed.
    "arm_window_max_residual_px": 3.0,

    # ---- bounded temporal arm evidence ----
    # How many recent analysed frames' arm masks `ArmEvidenceWindow` may union.
    # 1 = the current frame only, i.e. exactly the stateless behaviour. The
    # window may reach back (N-1)/analysis_fps seconds, so at analysis_fps=5
    # this ships 0.2s; a 4-frame window would be 0.6s.
    #
    # That span is the whole tradeoff, and image freshness is the stated
    # priority. On the recorded clip
    # `evidence/optical-alignment-screen-20261201/two-cycles-cam.mp4` (107
    # samples at 5 fps) a 2-frame window measured 50/107 and a 4-frame window
    # 54/107 - four more samples for three times the staleness. Those counts
    # describe that one clip's lighting, not detector performance in general.
    "arm_history_frames": 2,
    # If the measured spot moves further than this between analysed frames, the
    # laser is lighting a different part of the screen and older masks no
    # longer describe the same neighbourhood. Measured on the recorded clip,
    # consecutive samples move 0.5px at the median and 20px at p90, with real
    # re-aims at 36-40px, so this separates a drifting spot from a re-aim.
    "arm_history_max_spot_jump_px": 25.0,
    # If an arm the current frame can see for itself sits further than this from
    # the same arm in the previous frame, the screen moved rather than the
    # light; and a merged arm further than this from the current frame's own
    # view of it is refused. On the recorded clip a shared arm moves 0.43 deg
    # at the median and 7.0 deg at p95 between samples, so this admits ordinary
    # fit noise on a partly lit arm while still refusing a rotation.
    "arm_history_max_angle_delta_deg": 10.0,

    # ---- camera-space offset reference ----
    # [dx, dy] in processing pixels: the raw spot-minus-intersection offset this
    # camera/screen pair reads when the rig is known to be aligned. The diagnosis
    # measures against it, so `offset_tolerance_px` can stay tight.
    #
    # Why it is needed at all: on a fixed camera the raw offset never reaches
    # zero. On the recorded clip the intersection holds at about (205, 214)
    # processing pixels while the raw offset dwells at about (+6.65, +24.10)
    # even through repeated low-angle aiming - perspective plus the halo's
    # centroid bias, not a misaligned mirror.
    #
    # [0.0, 0.0] means "no reference": the corrected offset is the raw one,
    # which is what every synthetic fixture measures against. This is *not* a
    # physical calibration - both numbers are camera pixels of one particular
    # camera position, and the overlay banner says so.
    "offset_reference_px": [0.0, 0.0],

    # ---- camera-space arm angle reference ----
    # One camera angle per nominal arm slot, in the order 0/45/90/135: what this
    # camera/screen pair reads for each arm when the rig is known to be aligned.
    # Per-arm errors are measured against it instead of against the nominal.
    #
    # Why it is needed at all: under perspective the four arms are not seen at
    # 0/45/90/135. On the recorded clip, over the two dwell windows the rig is
    # known to be aligned in, the per-slot medians are 177.7755 / 40.370 /
    # 96.216 / 137.625 deg. Measured against the nominal, the two rigid arms of
    # one cross then disagree by 8.4 deg, which the confidence's agreement term
    # reads as measurement error and drives to zero - while the *mean* of the
    # pair lands inside tolerance and raises no finding. That combination is
    # what produced a burnt-in "已對準 conf=0.00".
    #
    # [0, 45, 90, 135] means "no reference": the corrected error is the raw one,
    # which is what every synthetic fixture measures against. This is *not* a
    # physical angle - each value is a pixel orientation of one particular
    # camera position, and the overlay banner says so.
    "arm_reference_angles_deg": [0.0, 45.0, 90.0, 135.0],

    # ---- diagnosis profile and tolerances ----
    # True preserves the generic four-factor simulator. False is the formal
    # fixed-米 hardware profile: arms still locate the centre, but operators are
    # only asked to adjust deflection mirrors A/B.
    "adjustable_crosses": True,
    "offset_tolerance_px": 6.0,
    "angle_tolerance_deg": 2.5,
    # Consecutive in-tolerance measurements required before claiming aligned.
    "stable_frames": 3,
    # Confidence below which a frame with no findings is refused rather than
    # reported as 調整中 / 已對準. A measurement whose own arms contradict each
    # other supports no claim, and "in tolerance" is not evidence to the
    # contrary. This is a backstop, not a tuning knob: it has to keep holding
    # even if a future `arm_reference_angles_deg` is wrong again. 0.0 disables
    # it explicitly; the upper bound is the confidence cap itself.
    "min_alignment_confidence": 0.20,

    # ---- CJK overlay ----
    # null = probe the known system font paths. A real CJK font is a deployment
    # prerequisite; see README.
    "overlay_font_path": None,
    # Face for the Latin/digit/punctuation runs of a mixed status line. The CJK
    # fallback fonts are not required to have Latin glyphs - the Pi's
    # DroidSansFallbackFull draws `A`, `12.3` and `°` as .notdef boxes - so the
    # ASCII half gets its own face. null = probe the known system paths.
    "overlay_ascii_font_path": None,
    # True = refuse to start without a CJK font rather than draw English or tofu.
    "overlay_font_required": True,
    "overlay_font_size_main": 30,
    "overlay_font_size_detail": 22,

    # ---- stream / low-load profile ----
    "ema_alpha": 0.35,
    "stale_ms": 1000,
    "output_width": 640,
    "output_height": 640,
    "output_fps": 10,
    "analysis_fps": 5,
    "trajectory_len": 40,
    "jpeg_quality": 80,
    # [x, y, w, h] in processing pixels, or None for the whole frame.
    "roi": None,
    # Optional full processing-frame [x, y] centre for a physically fixed 米
    # reference. Null keeps the generic per-frame arm/intersection detector.
    "fixed_intersection_px": None,
    # With a fixed 米 centre in green_excess mode, only green components that
    # reach within this many processing pixels of that centre are unioned into
    # the spot; green elsewhere in the ROI is not the return on the target. The
    # separators cross at the centre, so every petal of a return on the target
    # reaches close to it (2026-12-16 /cam recording: nearest pixel of every
    # component <= 12 px, farthest <= 55 px; catcher ring radius ~125 px).
    "fixed_spot_neighbourhood_radius_px": 60.0,
    "rtsp_transport": "tcp",
    "encoder": "libx264",
    "bitrate": "800k",
    "log_every": 150,
}

_INT_KEYS = (
    "api_port", "morph_open_px", "morph_close_px", "min_dynamic_range",
    "underexposed_bright_max", "overexposed_background_min",
    "hough_rho_px", "hough_min_votes", "mask_border_suppress_px", "stable_frames",
    "arm_ridge_width_px", "arm_window_frames", "arm_history_frames",
    "min_spot_contrast", "min_dark_contrast",
    "overlay_font_size_main", "overlay_font_size_detail",
    "stale_ms", "output_width", "output_height", "output_fps", "analysis_fps",
    "trajectory_len", "jpeg_quality", "log_every",
)

_FLOAT_KEYS = (
    "spot_rel_threshold", "spot_green_excess_min", "dark_rel_threshold", "overexposed_saturated_fraction",
    "min_spot_area_px", "max_spot_area_px", "offset_tolerance_px", "angle_tolerance_deg",
    "hough_theta_deg", "line_assign_max_deg", "ema_alpha",
    "arm_search_radius_scale", "arm_search_margin_px", "arm_search_max_radius_px",
    "arm_spot_exclusion_scale", "arm_rel_threshold", "arm_min_votes_frac",
    "arm_window_max_residual_px",
    "arm_history_max_spot_jump_px", "arm_history_max_angle_delta_deg",
    "min_alignment_confidence", "fixed_spot_neighbourhood_radius_px",
)

# The nominal arm slots `arm_reference_angles_deg` is indexed by. Kept local so
# config validation does not import the OpenCV-dependent feature module.
_NOMINAL_ARM_ANGLES = (0.0, 45.0, 90.0, 135.0)


def _validate(cfg: Dict[str, Any]) -> Dict[str, Any]:
    missing = set(DEFAULT_CONFIG) - set(cfg)
    if missing:
        raise ValueError(f"config missing keys: {sorted(missing)}")
    unknown = set(cfg) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"config has unknown keys: {sorted(unknown)}")

    if not isinstance(cfg["adjustable_crosses"], bool):
        raise ValueError("adjustable_crosses must be a boolean")
    if cfg["spot_color_mode"] not in ("luminance", "green_excess"):
        raise ValueError("spot_color_mode must be luminance or green_excess")

    for key in _FLOAT_KEYS:
        cfg[key] = float(cfg[key])
    for key in _INT_KEYS:
        cfg[key] = int(cfg[key])

    # ---- relative brightness ----
    for key in ("spot_rel_threshold", "dark_rel_threshold"):
        if not 0.0 < cfg[key] < 1.0:
            raise ValueError(f"{key} must be within (0,1) - it is a relative fraction")
    if not 0.0 < cfg["spot_green_excess_min"] <= 255.0:
        raise ValueError("spot_green_excess_min must be within (0,255]")
    if not 0.0 < cfg["overexposed_saturated_fraction"] < 1.0:
        raise ValueError("overexposed_saturated_fraction must be within (0,1)")
    for key in ("min_dynamic_range", "underexposed_bright_max", "overexposed_background_min"):
        if not 1 <= cfg[key] <= 255:
            raise ValueError(f"{key} must be within 1..255")
    if cfg["underexposed_bright_max"] >= cfg["overexposed_background_min"]:
        raise ValueError("underexposed_bright_max must be below overexposed_background_min")
    for key in ("min_spot_contrast", "min_dark_contrast"):
        if not 5 <= cfg[key] <= 255:
            raise ValueError(f"{key} must be within 5..255")

    # ---- feature measurement ----
    if cfg["min_spot_area_px"] <= 0 or cfg["min_spot_area_px"] >= cfg["max_spot_area_px"]:
        raise ValueError("require 0 < min_spot_area_px < max_spot_area_px")
    if cfg["hough_rho_px"] < 1:
        raise ValueError("hough_rho_px must be >= 1")
    if not 0.0 < cfg["hough_theta_deg"] <= 1.0:
        raise ValueError("hough_theta_deg must be within (0,1]")
    if cfg["hough_min_votes"] < 1:
        raise ValueError("hough_min_votes must be >= 1")
    if not 0.0 < cfg["line_assign_max_deg"] < 22.5:
        raise ValueError("line_assign_max_deg must be within (0,22.5)")
    if cfg["mask_border_suppress_px"] < 0:
        raise ValueError("mask_border_suppress_px must be >= 0")

    # ---- local arm search ----
    if cfg["arm_search_radius_scale"] <= 0.0:
        raise ValueError("arm_search_radius_scale must be > 0")
    if cfg["arm_search_margin_px"] < 0.0:
        raise ValueError("arm_search_margin_px must be >= 0")
    if cfg["arm_search_max_radius_px"] <= 0.0:
        raise ValueError("arm_search_max_radius_px must be > 0")
    if cfg["arm_ridge_width_px"] < 3:
        raise ValueError("arm_ridge_width_px must be >= 3")
    if cfg["arm_ridge_width_px"] > cfg["arm_search_max_radius_px"]:
        # A structuring element wider than the whole region cannot resolve a
        # ridge inside it; the black-hat would return nothing.
        raise ValueError("arm_ridge_width_px must not exceed arm_search_max_radius_px")
    if not 0.0 <= cfg["arm_spot_exclusion_scale"] <= 1.0:
        raise ValueError("arm_spot_exclusion_scale must be within [0,1]")
    if not 0.0 < cfg["arm_rel_threshold"] < 1.0:
        raise ValueError("arm_rel_threshold must be within (0,1) - it is a relative fraction")
    # An arm crossing the search disc is at most 2*radius long, so demanding
    # more votes than that could never be satisfied by a real arm.
    if not 0.0 < cfg["arm_min_votes_frac"] <= 2.0:
        raise ValueError("arm_min_votes_frac must be within (0,2]")
    if cfg["arm_window_frames"] < 1:
        # 1 means "this frame only"; 0 would mean a window that can never
        # report anything, which is a mistake rather than a configuration.
        raise ValueError("arm_window_frames must be >= 1")
    if cfg["arm_window_max_residual_px"] <= 0.0:
        raise ValueError("arm_window_max_residual_px must be > 0")

    # ---- bounded temporal arm evidence ----
    if cfg["arm_history_frames"] < 1:
        # 1 means "the current frame only"; 0 would be a window that can never
        # report anything, which is a mistake rather than a configuration.
        raise ValueError("arm_history_frames must be >= 1")
    if cfg["arm_history_frames"] > 8:
        # The point of the window is that it is short. A long one would let a
        # reported arm be seconds old, which is what `stale_ms` exists to stop.
        raise ValueError("arm_history_frames must be <= 8 - the window must stay short")
    if cfg["arm_history_max_spot_jump_px"] <= 0.0:
        raise ValueError("arm_history_max_spot_jump_px must be > 0")
    if not 0.0 < cfg["arm_history_max_angle_delta_deg"] <= cfg["line_assign_max_deg"]:
        # Beyond line_assign_max_deg the gate could never fire: a line that far
        # from its nominal is not assigned to the slot in the first place.
        raise ValueError(
            "arm_history_max_angle_delta_deg must be within (0, line_assign_max_deg]")

    # ---- camera-space offset reference ----
    reference = cfg["offset_reference_px"]
    if isinstance(reference, (str, bytes)) or not isinstance(reference, (list, tuple)):
        raise ValueError("offset_reference_px must be [dx, dy] in camera pixels")
    if len(reference) != 2:
        raise ValueError("offset_reference_px must be exactly two numbers [dx, dy]")
    try:
        reference = [float(value) for value in reference]
    except (TypeError, ValueError):
        raise ValueError("offset_reference_px components must be numbers")
    if not all(math.isfinite(value) for value in reference):
        # A NaN reference would silently make every corrected offset NaN, which
        # compares false against the tolerance and so could never raise a
        # finding: an unmeasurable rig that reports itself in tolerance.
        raise ValueError("offset_reference_px components must be finite")
    cfg["offset_reference_px"] = reference

    # ---- camera-space arm angle reference ----
    angles = cfg["arm_reference_angles_deg"]
    if isinstance(angles, (str, bytes)) or not isinstance(angles, (list, tuple)):
        raise ValueError(
            "arm_reference_angles_deg must be four angles, one per 0/45/90/135 arm slot")
    if len(angles) != len(_NOMINAL_ARM_ANGLES):
        raise ValueError(
            "arm_reference_angles_deg must be exactly four numbers, "
            "one per 0/45/90/135 arm slot")
    try:
        angles = [float(value) for value in angles]
    except (TypeError, ValueError):
        raise ValueError("arm_reference_angles_deg components must be numbers")
    if not all(math.isfinite(value) for value in angles):
        # A NaN reference would silently make every corrected arm error NaN,
        # which compares false against the tolerance and so could never raise a
        # finding: an unmeasurable rig that reports itself in tolerance.
        raise ValueError("arm_reference_angles_deg components must be finite")
    # An orientation is mod 180 - a line has no head or tail - so the stored
    # reference is normalised the same way a measured angle is.
    cfg["arm_reference_angles_deg"] = [value % 180.0 for value in angles]

    # ---- tolerances ----
    if cfg["offset_tolerance_px"] <= 0:
        raise ValueError("offset_tolerance_px must be > 0")
    if not 0.0 < cfg["angle_tolerance_deg"] < 45.0:
        raise ValueError("angle_tolerance_deg must be within (0,45)")
    if cfg["stable_frames"] < 1:
        raise ValueError("stable_frames must be >= 1")
    if not 0.0 <= cfg["min_alignment_confidence"] <= 0.95:
        # 0.95 is the confidence cap in laser_diagnose: a floor above it could
        # never be met, so nothing would ever be allowed to align.
        raise ValueError("min_alignment_confidence must be within 0..0.95 - the confidence cap")

    # ---- overlay ----
    for key in ("overlay_font_path", "overlay_ascii_font_path"):
        if cfg[key] is not None:
            cfg[key] = str(cfg[key])
            if not cfg[key]:
                raise ValueError(f"{key} must be null or a non-empty path")
    if not isinstance(cfg["overlay_font_required"], bool):
        raise ValueError("overlay_font_required must be a boolean")
    for key in ("overlay_font_size_main", "overlay_font_size_detail"):
        if not 8 <= cfg[key] <= 96:
            raise ValueError(f"{key} must be within 8..96")

    # ---- stream profile ----
    if not 0.0 < cfg["ema_alpha"] <= 1.0:
        raise ValueError("ema_alpha must be within (0,1]")
    if cfg["stale_ms"] < 1:
        raise ValueError("stale_ms must be >= 1")
    for key in ("output_width", "output_height"):
        if cfg[key] <= 0 or cfg[key] % 2:
            raise ValueError(f"{key} must be a positive even integer")
    if cfg["output_fps"] < 1:
        raise ValueError("output_fps must be >= 1")
    if cfg["analysis_fps"] < 1:
        raise ValueError("analysis_fps must be >= 1")
    if cfg["analysis_fps"] > cfg["output_fps"]:
        # Analysing faster than publishing would burn CPU for frames nobody sees.
        raise ValueError("analysis_fps must not exceed output_fps")
    if cfg["trajectory_len"] < 2:
        raise ValueError("trajectory_len must be >= 2")
    if not 1 <= cfg["jpeg_quality"] <= 100:
        raise ValueError("jpeg_quality must be within 1..100")
    # 0 means "ephemeral port", used by the test suite; production uses 8091.
    if not 0 <= cfg["api_port"] <= 65535:
        raise ValueError("api_port out of range")

    if cfg["roi"] is not None:
        roi = cfg["roi"]
        if not isinstance(roi, (list, tuple)) or len(roi) != 4:
            raise ValueError("roi must be null or [x, y, w, h]")
        cfg["roi"] = [int(v) for v in roi]
        if cfg["roi"][2] <= 0 or cfg["roi"][3] <= 0:
            raise ValueError("roi width/height must be positive")
        if cfg["roi"][0] < 0 or cfg["roi"][1] < 0:
            raise ValueError("roi origin must be non-negative")

    if cfg["fixed_intersection_px"] is not None:
        point = cfg["fixed_intersection_px"]
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError("fixed_intersection_px must be null or [x, y]")
        cfg["fixed_intersection_px"] = [float(v) for v in point]
        if not all(math.isfinite(v) and v >= 0.0 for v in cfg["fixed_intersection_px"]):
            raise ValueError("fixed_intersection_px values must be finite and non-negative")
    radius = cfg["fixed_spot_neighbourhood_radius_px"]
    if not (math.isfinite(radius) and radius > 0.0):
        raise ValueError("fixed_spot_neighbourhood_radius_px must be finite and > 0")

    if cfg["rtsp_transport"] not in ("tcp", "udp"):
        raise ValueError("rtsp_transport must be tcp or udp")
    if not str(cfg["publish_url"]).endswith("/laser"):
        raise ValueError("publish_url must target the /laser path")
    return cfg


def load_config(path: Optional[str] = None, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Merge defaults < JSON file < explicit overrides, then validate.

    Never mutates DEFAULT_CONFIG or the caller's override dict.
    """
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    file_path = path if path is not None else os.environ.get(CONFIG_ENV)
    if file_path:
        with open(file_path, "r", encoding="utf-8") as handle:
            from_file = json.load(handle)
        if not isinstance(from_file, dict):
            raise ValueError("config file must contain a JSON object")
        cfg.update(copy.deepcopy(from_file))
    if overrides:
        cfg.update(copy.deepcopy(overrides))
    return _validate(cfg)
