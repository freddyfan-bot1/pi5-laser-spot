"""Pure pixel measurement of the IR-Catcher alignment screen.

Measured from frame pixels only - no simulator state, no seed, no clock, no ML:

  spot           intensity-weighted centre of the bright blob
  lines          the four dark arms, nominally at 0 / 45 / 90 / 135 deg
  intersection   least-squares common crossing point of those arms
  offset_px      spot - intersection
  cross_*_error  each cross's own rotation away from its nominal angles

Method, all OpenCV CPU:

1. `laser_exposure` gives relative bright/dark cut levels from the frame's own
   percentiles. An unusable exposure stops the measurement here.
2. Bright mask -> largest connected component -> area bound -> weighted centroid.
3. Dark mask -> `cv2.HoughLines` for a coarse (rho, theta) per arm, each line
   assigned to its nearest nominal angle; then a total-least-squares refit on
   the mask pixels within a narrow band of that coarse line, which is what makes
   the angle accurate enough to judge a few degrees of tolerance.
4. The four fitted lines are intersected in the least-squares sense.

Angle convention: image space, `atan2(dy, dx)` with y growing downward, so a
positive error looks clockwise on screen. Errors are wrapped to (-90, 90].

Nothing here is a physical calibration: every number is a camera pixel or an
image-space degree.
"""
from __future__ import annotations

import copy
import itertools
import math
from collections import deque
from dataclasses import dataclass, replace
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

from laser_config import resolve_reference_mode
from laser_green_x import find_x_arms, green_centroid, green_excess
from laser_exposure import ExposureReport, assess_exposure, region_of_interest, to_gray

# The deployed screen contract: upright cross A at 0/90, diagonal cross B at 45/135.
NOMINAL_ARM_ANGLES: Tuple[float, ...] = (0.0, 45.0, 90.0, 135.0)
CROSS_A_ARMS: Tuple[float, float] = (0.0, 90.0)
CROSS_B_ARMS: Tuple[float, float] = (45.0, 135.0)

FEATURE_REASONS: Tuple[str, ...] = (
    "no_frame",
    "exposure_underexposed",
    "exposure_overexposed",
    "exposure_invalid",
    "no_spot",
    "spot_area_out_of_bounds",
    "arms_incomplete",
    "no_intersection",
    "x_not_found",         # green_x mode: the X shadow is not visible in the spot
    # Silver-ring reference mode: why the current frame has no target.
    "ring_not_found",      # no bright region large enough to be the ring
    "ring_partial",        # too little of the ring visible / inside the ROI
    "ring_implausible",    # axes or axis ratio outside the configured bounds
    "ring_poor_fit",       # the outer edge is not an ellipse to within tolerance
    "ring_ambiguous",      # cuts disagree on which ellipse is the outer ring
    "ring_not_outer",      # the fitted edge is enclosed by more bright target
    "ring_acquiring",      # ring seen, but not yet for a stable lock run
    # Produced by the service loop, not by measure_features itself.
    "source_lost",
)

_EXPOSURE_REASON = {
    "underexposed": "exposure_underexposed",
    "overexposed": "exposure_overexposed",
    "invalid": "exposure_invalid",
}

# Half-width of the band of mask pixels used to refit a coarse Hough line.
_REFIT_BAND_PX = 4.0
# A refit needs at least this many pixels to beat its own quantisation.
_MIN_REFIT_PIXELS = 60
# The first refit is seeded by a quantised Hough line, so its band is offset and
# clips the true arm asymmetrically. Re-centring the band on the new fit removes
# that: measured bias drops from ~3 deg to <0.1 deg within a few passes.
_REFIT_PASSES = 4
# Converged once a pass moves the angle less than this.
_REFIT_CONVERGED_DEG = 0.01
# How many distinct candidate lines to carry per nominal arm before deciding
# which of them is the arm. The real arm is not always the strongest candidate
# - see `_choose_by_agreement` - but it has always been among the first few.
_MAX_CANDIDATES_PER_ARM = 4
# Two coarse seeds closer than this in angle are the same arm requantised.
_SEED_DISTINCT_DEG = 2.0


@dataclass(frozen=True)
class LineFit:
    """One measured arm: where it is and how far it is from its nominal angle."""
    nominal_deg: float
    angle_deg: float          # measured orientation, [0, 180)
    error_deg: float          # measured - nominal, wrapped to (-90, 90]
    rho: float                # normal form: x*cos(theta) + y*sin(theta) = rho
    theta_deg: float
    support_px: int           # mask pixels the refit used

    def as_dict(self) -> Dict[str, Any]:
        return {
            "nominal_deg": round(self.nominal_deg, 3),
            "angle_deg": round(self.angle_deg, 3),
            "error_deg": round(self.error_deg, 3),
            "support_px": int(self.support_px),
        }


@dataclass(frozen=True)
class FrameFeatures:
    exposure: ExposureReport
    spot: Optional[Tuple[float, float]]
    spot_area_px: Optional[float]
    intersection: Optional[Tuple[float, float]]
    lines: Dict[float, LineFit]
    cross_a_error_deg: Optional[float]
    cross_b_error_deg: Optional[float]
    offset_px: Optional[Tuple[float, float]]
    measured: bool
    reason: Optional[str]
    # Where the target came from, for the reference modes that report it
    # (silver_ring): source, lock state and the current frame's ring fit.
    reference: Optional[Dict[str, Any]] = None

    def as_dict(self) -> Dict[str, Any]:
        def pt(value: Optional[Tuple[float, float]]) -> Optional[Dict[str, float]]:
            if value is None:
                return None
            return {"x": round(float(value[0]), 3), "y": round(float(value[1]), 3)}

        def num(value: Optional[float], digits: int = 3) -> Optional[float]:
            return None if value is None else round(float(value), digits)

        return {
            "measured": bool(self.measured),
            "reason": self.reason,
            "exposure": self.exposure.as_dict(),
            "spot": pt(self.spot),
            "spot_area_px": num(self.spot_area_px, 1),
            "intersection": pt(self.intersection),
            "offset_px": pt(self.offset_px),
            "cross_a_error_deg": num(self.cross_a_error_deg),
            "cross_b_error_deg": num(self.cross_b_error_deg),
            "arms": {f"{int(k)}": v.as_dict() for k, v in sorted(self.lines.items())},
            "reference": copy.deepcopy(self.reference),
        }


def _empty(exposure: ExposureReport, reason: str) -> FrameFeatures:
    return FrameFeatures(
        exposure=exposure, spot=None, spot_area_px=None, intersection=None,
        lines={}, cross_a_error_deg=None, cross_b_error_deg=None, offset_px=None,
        measured=False, reason=reason,
    )


def source_lost_features() -> FrameFeatures:
    """The RTSP source stalled: nothing was measured, and we say exactly that.

    Deliberately not "the last known good result": replaying a measurement the
    camera is no longer producing is the one failure mode that could show
    "已對準" while the stream is dead.
    """
    from laser_exposure import assess_exposure as _assess  # local: keeps import order flat
    return _empty(_assess(None, {}), "source_lost")


def wrap_angle_error(measured_deg: float, nominal_deg: float) -> float:
    """Signed difference between two orientations, wrapped to (-90, 90].

    Orientations are mod 180 (a line has no head or tail), so a horizontal arm
    measured at 178 deg is -2 deg from nominal 0, never +178.
    """
    delta = (float(measured_deg) - float(nominal_deg)) % 180.0
    if delta > 90.0:
        delta -= 180.0
    return delta


def _kernel(size: int) -> Optional[np.ndarray]:
    if not size or int(size) < 2:
        return None
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(size), int(size)))


def _clean(mask: np.ndarray, cfg: Dict[str, Any]) -> np.ndarray:
    open_k = _kernel(cfg.get("morph_open_px", 0))
    if open_k is not None:
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_k)
    close_k = _kernel(cfg.get("morph_close_px", 0))
    if close_k is not None:
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_k)
    return mask


def _suppress_border(mask: np.ndarray, width: int) -> np.ndarray:
    """Zero a border ring, so the edge of the analysed region is never an arm."""
    if width <= 0:
        return mask
    out = mask.copy()
    out[:width, :] = 0
    out[-width:, :] = 0
    out[:, :width] = 0
    out[:, -width:] = 0
    return out


def _seeded_components(labels: np.ndarray, seeds: np.ndarray) -> np.ndarray:
    """Pixels of every labelled (non-background) component holding a seed."""
    seeded = np.unique(labels[seeds & (labels > 0)])
    return np.isin(labels, seeded[seeded > 0])


_GREEN_BASELINE_EXCLUDE = 10.0     # minimum |residual| still counted as background
_GREEN_BASELINE_SIGMAS = 2.5       # symmetric trim, in robust (MAD) sigmas
_GREEN_BASELINE_PASSES = 3


def _outline_circle_centre(xs: np.ndarray, ys: np.ndarray) -> Optional[Tuple[float, float]]:
    """Centre of the least-squares circle through the convex outline of the
    spot pixels (pixel centres). None for a degenerate outline; the caller
    then uses the weighted centroid."""
    if xs.size < 5:
        return None
    hull = cv2.convexHull(np.c_[xs, ys].astype(np.int32)).reshape(-1, 2).astype(np.float64)
    if hull.shape[0] < 5:
        return None
    design = np.c_[2.0 * hull, np.ones(hull.shape[0])]
    solution, *_ = np.linalg.lstsq(design, (hull * hull).sum(axis=1), rcond=None)
    x, y = float(solution[0]), float(solution[1])
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return x, y
_GREEN_UNKNOWN = -1.0e6            # excess outside the baseline region


def _green_baseline(score: np.ndarray, target_local: Optional[Tuple[float, float]],
                    cfg: Dict[str, Any]):
    """Local green-excess baseline (`spot_green_baseline`): a scalar median or
    a per-pixel robust plane, estimated within spot_green_baseline_radius_px of
    the target (whole region without one), and the mask of that region.
    The plane is refitted with a SYMMETRIC robust trim (|residual| within
    max(_GREEN_BASELINE_EXCLUDE, 2.5 MAD-sigma)): the laser (55-80 above) is
    left out, while a one-sided trim would drag the plane down through the
    moire noise."""
    height, width = score.shape
    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    if target_local is not None:
        radius = float(cfg["spot_green_baseline_radius_px"])
        region = ((xx - float(target_local[0])) ** 2
                  + (yy - float(target_local[1])) ** 2) <= radius * radius
    else:
        region = np.ones(score.shape, dtype=bool)
    if int(region.sum()) < 16:
        return 0.0, region
    median = float(np.median(score[region]))
    if cfg["spot_green_baseline"] == "median":
        return median, region
    fit = np.full(score.shape, median, dtype=np.float32)
    use = _baseline_inliers(score - fit, region)
    for _ in range(_GREEN_BASELINE_PASSES):
        if int(use.sum()) < 16:
            break
        design = np.c_[np.ones(int(use.sum())), xx[use], yy[use]].astype(np.float64)
        coef, *_ = np.linalg.lstsq(design, score[use].astype(np.float64), rcond=None)
        fit = (coef[0] + coef[1] * xx + coef[2] * yy).astype(np.float32)
        use = _baseline_inliers(score - fit, region)
    return fit, region


def _baseline_inliers(residual: np.ndarray, region: np.ndarray) -> np.ndarray:
    values = residual[region]
    centre = float(np.median(values))
    sigma = 1.4826 * float(np.median(np.abs(values - centre)))
    limit = max(_GREEN_BASELINE_EXCLUDE, _GREEN_BASELINE_SIGMAS * sigma)
    return region & (np.abs(residual - centre) <= limit)


def measure_spot(gray: np.ndarray, exposure: ExposureReport,
                 cfg: Dict[str, Any], color: Optional[np.ndarray] = None,
                 target_local: Optional[Tuple[float, float]] = None
                 ) -> Tuple[Optional[Tuple[float, float]], Optional[float], Optional[str]]:
    """Weighted centre of the valid laser component, or why there is none.

    `target_local` is the fixed 米 centre in the same ROI-local pixels as
    `gray`/`color`; in green_excess mode it limits which components are unioned.
    """
    mode = cfg.get("spot_color_mode", "luminance")
    strong = None
    if mode == "green_excess":
        if color is None or color.ndim != 3 or color.shape[2] < 3:
            return None, None, "no_spot"
        b = color[:, :, 0].astype(np.float32)
        g = color[:, :, 1].astype(np.float32)
        r = color[:, :, 2].astype(np.float32)
        score = g - np.maximum(r, b)
        if cfg.get("spot_green_baseline", "none") != "none":
            baseline, known = _green_baseline(score, target_local, cfg)
            # The baseline is only known where it was estimated: green
            # evidence beyond that region is never used.
            score = np.where(known, score - baseline, _GREEN_UNKNOWN).astype(np.float32)
        threshold = float(cfg["spot_green_excess_min"])
        grow = cfg.get("spot_green_grow_min")
        if grow is not None:
            # Evidence at the full cut, extent at the grow cut (see below).
            strong = score >= threshold
            threshold = float(grow)
        mask = (score >= threshold).astype(np.uint8) * 255
    else:
        # With no spot in the frame, the bright percentile collapses onto the
        # background and the relative cut would select half the region. Requiring
        # real contrast refuses that before an area bound has to explain it.
        if (exposure.bright is None or exposure.background is None
                or exposure.spot_threshold is None):
            return None, None, "no_spot"
        if (exposure.bright - exposure.background) < float(cfg["min_spot_contrast"]):
            return None, None, "no_spot"
        score = gray.astype(np.float32)
        threshold = float(exposure.spot_threshold)
        mask = (score >= threshold).astype(np.uint8) * 255

    mask = _clean(mask, cfg)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return None, None, "no_spot"

    if mode == "green_excess":
        # The fixed 米 separators cut the one green return into up to eight
        # petals; only the laser is green, so the spot is every green component.
        blob = labels > 0
        if strong is not None:
            # Only grow-cut components holding a full-cut pixel: faint green
            # with no strong pixel in its component is never a spot. Faint
            # green CONNECTED to a seeded component (directly, or bridged by
            # morph_close) is part of that component and is kept in full.
            min_strong = int(cfg.get("spot_green_min_strong_px", 1))
            if min_strong <= 1:
                blob = _seeded_components(labels, strong & blob)
            else:
                counts = np.bincount(labels[strong & blob], minlength=count)
                counts[0] = 0
                blob = np.isin(labels, np.flatnonzero(counts >= min_strong))
            if not blob.any():
                return None, None, "no_spot"
        if target_local is not None:
            # ...that reaches the calibrated target neighbourhood. The petals
            # meet at the fixed centre, so green that never comes near it is
            # something else in the ROI and must not drag or inflate the spot.
            yy, xx = np.ogrid[:labels.shape[0], :labels.shape[1]]
            radius = float(cfg["fixed_spot_neighbourhood_radius_px"])
            near = ((xx - float(target_local[0])) ** 2
                    + (yy - float(target_local[1])) ** 2) <= radius * radius
            kept = np.unique(labels[near & blob])
            blob = np.isin(labels, kept[kept > 0])
            if not blob.any():
                return None, None, "no_spot"
        area = float(np.count_nonzero(blob))
    else:
        # Label 0 is the background.
        areas = stats[1:, cv2.CC_STAT_AREA]
        best = int(np.argmax(areas)) + 1
        area = float(stats[best, cv2.CC_STAT_AREA])
        blob = labels == best
    if not (float(cfg["min_spot_area_px"]) <= area <= float(cfg["max_spot_area_px"])):
        return None, area, "spot_area_out_of_bounds"

    ys, xs = np.nonzero(blob)
    if mode == "green_excess" and cfg.get("spot_centre_method", "weighted") == "outline_circle":
        centre = _outline_circle_centre(xs, ys)
        if centre is not None:
            return centre, area, None
    # Weight by how far above the selected cut each pixel is. In green-excess
    # mode a neutral gray receiver contributes zero regardless of luminance.
    weights = score[ys, xs].astype(np.float64) - threshold
    if strong is not None:
        # Seeded-grow extent: pixels morph_close added below the grow cut are
        # part of the extent but carry no weight (never a negative one).
        # Legacy paths are left exactly as they were.
        weights = np.maximum(weights, 0.0)
    total = float(weights.sum())
    if total <= 0.0:
        return (float(xs.mean()), float(ys.mean())), area, None
    return (float((weights * xs).sum() / total), float((weights * ys).sum() / total)), area, None


def _canonical(theta: float, rho: float, reference_theta: float) -> Tuple[float, float]:
    """Shift (theta, rho) by multiples of pi into a window around reference.

    (rho, theta) and (-rho, theta + pi) are the same line, so a near-vertical arm
    reported at theta ~= pi can be compared with one reported at theta ~= 0.
    """
    while theta - reference_theta > math.pi / 2.0:
        theta -= math.pi
        rho = -rho
    while theta - reference_theta <= -math.pi / 2.0:
        theta += math.pi
        rho = -rho
    return theta, rho


def _refit_once(points: np.ndarray, theta: float, rho: float) -> Optional[Tuple[float, float, int]]:
    """One total-least-squares pass over the mask pixels near a given line."""
    normal = np.array([math.cos(theta), math.sin(theta)], dtype=np.float64)
    distance = points @ normal - rho
    selected = points[np.abs(distance) <= _REFIT_BAND_PX]
    if selected.shape[0] < _MIN_REFIT_PIXELS:
        return None

    centroid = selected.mean(axis=0)
    centred = selected - centroid
    # Eigenvector of the smallest eigenvalue of the scatter matrix is the normal.
    cov = (centred.T @ centred) / float(selected.shape[0])
    values, vectors = np.linalg.eigh(cov)
    new_normal = vectors[:, int(np.argmin(values))]
    new_theta = math.atan2(float(new_normal[1]), float(new_normal[0]))
    new_rho = float(np.dot(centroid, new_normal))
    new_theta, new_rho = _canonical(new_theta, new_rho, theta)
    return new_theta, new_rho, int(selected.shape[0])


def _refit_line(points: np.ndarray, theta: float, rho: float) -> Optional[Tuple[float, float, int]]:
    """Iterated total-least-squares refit of a coarse Hough line.

    Hough is quantised by `hough_theta_deg`, so the seed line is tilted by up to
    a few degrees. A single pass inherits most of that tilt, because a tilted
    band clips the true arm asymmetrically along its whole length. Re-centring
    the band on each new fit converges on what the pixels actually say, which is
    what makes a few-degree tolerance judgeable at all.
    """
    result = _refit_once(points, theta, rho)
    if result is None:
        return None
    for _ in range(_REFIT_PASSES - 1):
        theta, rho, support = result
        nxt = _refit_once(points, theta, rho)
        if nxt is None:
            break
        result = nxt
        if abs(math.degrees(nxt[0] - theta)) < _REFIT_CONVERGED_DEG:
            break
    return result


def arm_search_radius(spot_area_px: Optional[float], cfg: Dict[str, Any]) -> Optional[float]:
    """Radius of the region around the spot that the line search may use.

    Derived from the spot the frame actually contains, never from a fixed
    position on a particular screen:

        radius = scale * (equivalent radius of the measured spot) + margin

    `margin` is what makes a *mis*aligned screen measurable - it has to cover
    the largest spot-to-cross offset that should still be diagnosed, plus
    enough arm either side of the cross to fit a line to.
    `arm_search_max_radius_px` caps the result, so the region can never grow
    back out to the whole analysed area and pick the bezel up again.
    """
    if spot_area_px is None or float(spot_area_px) <= 0.0:
        return None
    equivalent = math.sqrt(float(spot_area_px) / math.pi)
    radius = float(cfg["arm_search_radius_scale"]) * equivalent + float(cfg["arm_search_margin_px"])
    return min(radius, float(cfg["arm_search_max_radius_px"]))


def _local_arm_mask(gray: np.ndarray, spot: Tuple[float, float], radius: float,
                    inner_radius: float, cfg: Dict[str, Any]) -> Optional[np.ndarray]:
    """Arms near the spot, found against their own local background.

    Two things are wrong with thresholding the whole region at one dark level,
    and this fixes both at once.

    *Level*: the 米 is only legible where the laser lights the screen, so an arm
    crossing the halo is a mid-tone pixel. The dark end of the region's
    histogram belongs to the bezel instead, which puts the cut *below* every arm
    pixel - the arms never enter the mask at all. A black-hat responds to how
    far a pixel sits below its own surroundings, so it finds the arms on the
    bright halo and on the dim screen alike, and ignores the smooth halo falloff
    that a flat cut turns into a crescent-shaped blob.

    *Place*: the structuring element is small, so the black-hat answers "is this
    a narrow dark ridge", which the bezel edges also are. Restricting the result
    to a disc around the measured spot is what excludes them.

    The spot itself is cut out of that disc. Physically the arms are washed out
    where the laser lands, so there is nothing there to fit; and a black-hat
    reports a bright ridge *around* any sharp-edged bright blob, because the
    closing spreads the blob over the darker ring next to it. Left in, that ring
    is a circle - it offers Hough a chord at every orientation at once, and so
    seeds every nominal slot with a line that is not an arm.
    """
    ridge = int(cfg["arm_ridge_width_px"])
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ridge, ridge))
    relief = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)

    height, width = gray.shape[:2]
    ys, xs = np.ogrid[0:height, 0:width]
    from_spot = (xs - float(spot[0])) ** 2 + (ys - float(spot[1])) ** 2
    disc = (from_spot <= radius * radius) & (from_spot >= inner_radius * inner_radius)
    inside = relief[disc]
    if inside.size < _MIN_REFIT_PIXELS:
        return None

    # Relative again, for the same reason every other level here is: the depth
    # of an arm below its surroundings depends on how brightly it is lit.
    peak = float(np.percentile(inside, 99.0))
    floor = float(cfg["min_dark_contrast"])
    if peak < floor:
        # Nothing in this neighbourhood is a dark ridge. No arms.
        return None
    cut = max(float(cfg["arm_rel_threshold"]) * peak, floor)

    mask = ((relief >= cut) & disc).astype(np.uint8) * 255
    return _suppress_border(mask, int(cfg["mask_border_suppress_px"]))


def _crossing(fits) -> Optional[Tuple[Tuple[float, float], float]]:
    """Least-squares common crossing point of some lines, and how well they agree.

    Each line contributes x*cos(theta) + y*sin(theta) = rho. The residual is the
    RMS distance from the solved point to the lines themselves, so it is in
    pixels: zero means they really do meet at one point.
    """
    fits = list(fits)
    if len(fits) < 2:
        return None
    normals = []
    rhos = []
    for fit in fits:
        theta = math.radians(fit.theta_deg)
        normals.append([math.cos(theta), math.sin(theta)])
        rhos.append(fit.rho)
    a = np.array(normals, dtype=np.float64)
    b = np.array(rhos, dtype=np.float64)
    gram = a.T @ a
    if abs(float(np.linalg.det(gram))) < 1e-6:
        # All lines parallel: there is no crossing point to report.
        return None
    point = np.linalg.solve(gram, a.T @ b)
    residual = float(np.sqrt(np.mean((a @ point - b) ** 2)))
    return (float(point[0]), float(point[1])), residual


def _seed_is_distinct(seed: Tuple[float, float], kept: list,
                      centre: Tuple[float, float]) -> bool:
    """True if a coarse seed is not just a requantisation of one already kept.

    Hough reports the same arm many times over at neighbouring (rho, theta)
    bins. Comparing rho alone would call two lines different merely because
    they are tilted; comparing where they pass near the middle of the searched
    region is what actually separates one arm from another.
    """
    theta, rho = seed
    offset = centre[0] * math.cos(theta) + centre[1] * math.sin(theta) - rho
    for other_theta, other_rho in kept:
        if abs(math.degrees(theta - other_theta)) >= _SEED_DISTINCT_DEG:
            continue
        other_offset = (centre[0] * math.cos(other_theta)
                        + centre[1] * math.sin(other_theta) - other_rho)
        if abs(offset - other_offset) < _REFIT_BAND_PX:
            return False
    return True


def _choose_by_agreement(candidates: Dict[float, list]) -> Dict[float, LineFit]:
    """Pick one line per arm so that the chosen arms agree on a crossing point.

    The deployed screen is one glyph: cross A and cross B share a single
    intersection, so every real arm passes through the same point. A chord that
    clips the tips of several arms does not, however many mask pixels it
    happens to cover - which is exactly the case support cannot settle, because
    such a chord sweeps across the pattern and can cover more of it than the
    arm it is competing with.

    So the choice is made on agreement, with total support only as a
    tie-breaker for the cases agreement cannot separate (any two non-parallel
    lines meet exactly, so a two-arm frame is always a tie).
    """
    slots = sorted(candidates)
    first = {nominal: candidates[nominal][0] for nominal in slots}
    if len(slots) < 2:
        return first

    best_key = None
    best_combo: Optional[Tuple] = None
    for combo in itertools.product(*(candidates[nominal] for nominal in slots)):
        scored = _crossing(combo)
        if scored is None:
            continue
        _, residual = scored
        key = (round(residual, 6), -sum(fit.support_px for fit in combo))
        if best_key is None or key < best_key:
            best_key, best_combo = key, combo
    if best_combo is None:
        return first
    return dict(zip(slots, best_combo))


def _fit_arms_in_mask(mask: np.ndarray, min_votes: int, centre: Tuple[float, float],
                      cfg: Dict[str, Any]) -> Dict[float, LineFit]:
    """Hough for coarse lines per nominal arm, refit each, then pick by agreement."""
    if not mask.any():
        return {}

    theta_step = math.radians(float(cfg["hough_theta_deg"]))
    lines = cv2.HoughLines(mask, float(cfg["hough_rho_px"]), theta_step, int(min_votes))
    if lines is None:
        return {}

    ys, xs = np.nonzero(mask)
    points = np.stack([xs, ys], axis=1).astype(np.float64)
    assign_max = float(cfg["line_assign_max_deg"])

    # Several distinct candidate lines per nominal arm, strongest first.
    # Hough's theta is the *normal* angle, so the arm's own orientation is
    # theta + 90, and `cv2.HoughLines` returns candidates in descending vote
    # order.
    #
    # Keeping only the strongest is not enough. A slot spans
    # `line_assign_max_deg` either side of its nominal, which is wide enough to
    # also admit a chord clipping the tips of several arms at once - and such a
    # chord can cover *more* mask pixels than the arm it is competing with.
    # Which of them is the arm is decided afterwards, by agreement.
    seeds: Dict[float, list] = {}
    for rho, theta in lines.reshape(-1, 2):
        orientation = (math.degrees(theta) + 90.0) % 180.0
        for nominal in NOMINAL_ARM_ANGLES:
            if abs(wrap_angle_error(orientation, nominal)) <= assign_max:
                kept = seeds.setdefault(nominal, [])
                if len(kept) < _MAX_CANDIDATES_PER_ARM:
                    reference = math.radians(nominal + 90.0)
                    seed = _canonical(float(theta), float(rho), reference)
                    if _seed_is_distinct(seed, kept, centre):
                        kept.append(seed)
                break

    candidates: Dict[float, list] = {}
    for nominal, slot_seeds in seeds.items():
        for coarse_theta, coarse_rho in slot_seeds:
            refit = _refit_line(points, coarse_theta, coarse_rho)
            if refit is None:
                continue
            theta, rho, support = refit
            orientation = (math.degrees(theta) + 90.0) % 180.0
            error = wrap_angle_error(orientation, nominal)
            if abs(error) > assign_max:
                # The refit walked onto a different structure; refuse it rather
                # than report an arm that is not this arm.
                continue
            fit = LineFit(
                nominal_deg=float(nominal), angle_deg=orientation, error_deg=error,
                rho=rho, theta_deg=math.degrees(theta), support_px=support,
            )
            slot = candidates.setdefault(nominal, [])
            # Different seeds along one arm converge to the same line.
            if not any(abs(wrap_angle_error(fit.angle_deg, other.angle_deg)) < 1.0
                       and abs(fit.rho - other.rho) < 2.0 for other in slot):
                slot.append(fit)
    return _choose_by_agreement(candidates)


@dataclass(frozen=True)
class ArmSearch:
    """The localised arm search one frame supports: where to look and in what.

    Separated out because two callers need the same mask: the stateless
    measurement fits it on its own, and `FeatureAnalyzer` also keeps it as
    evidence to union with the next few frames'.
    """
    mask: np.ndarray                  # region-size, single channel, 0 or 255
    votes: int                        # Hough votes an arm must win here
    spot: Tuple[float, float]         # search centre, in region pixels
    spot_area_px: float


def local_arm_search(gray: np.ndarray, spot: Optional[Tuple[float, float]],
                     spot_area_px: Optional[float],
                     cfg: Dict[str, Any]) -> Optional[ArmSearch]:
    """Build the local ridge mask for one frame, or None if it cannot be built."""
    radius = arm_search_radius(spot_area_px, cfg)
    if spot is None or radius is None or spot_area_px is None:
        return None
    # Hole punched only over the washed-out core. Small catcher targets keep
    # their useful dark arms inside the measured bright disc; excluding the
    # full equivalent spot radius would erase those arms before Hough sees them.
    inner = max(
        1.0,
        math.sqrt(float(spot_area_px) / math.pi)
        * float(cfg["arm_spot_exclusion_scale"]),
    )
    if inner >= radius:
        return None
    mask = _local_arm_mask(gray, spot, radius, inner, cfg)
    if mask is None:
        return None
    # Votes are measured against the width of the annulus actually searched,
    # which is the run of arm available on each side of the spot - not against
    # `radius`, most of which is the hole punched over the spot. A fixed count
    # tuned for the whole region would reject every real arm.
    votes = max(1, int(round(float(cfg["arm_min_votes_frac"]) * (radius - inner))))
    return ArmSearch(mask=_clean(mask, cfg), votes=votes,
                     spot=(float(spot[0]), float(spot[1])),
                     spot_area_px=float(spot_area_px))


def measure_arms(gray: np.ndarray, exposure: ExposureReport, cfg: Dict[str, Any],
                 spot: Optional[Tuple[float, float]] = None,
                 spot_area_px: Optional[float] = None) -> Dict[float, LineFit]:
    """Fit one line per nominal arm angle.

    With a measured spot, the search is confined to a disc around it and the
    arms are found against their local background - see `_local_arm_mask` for
    why both parts are needed. With no spot there is no region to derive and
    nothing to measure an offset from either, so this falls back to a plain dark
    cut over the whole region; the arms it reports are diagnostics only.
    """
    if spot is not None and arm_search_radius(spot_area_px, cfg) is not None:
        # A localised search was possible. If it could not be built there is
        # nothing to say about the arms; the whole-region fallback would answer
        # about the bezel instead.
        search = local_arm_search(gray, spot, spot_area_px, cfg)
        if search is None:
            return {}
        return _fit_arms_in_mask(search.mask, search.votes, search.spot, cfg)

    # Same degeneracy as the spot, in the other direction: with no arms visible
    # the dark percentile sits at the background, the relative cut masks
    # everything below the median, and Hough would happily "find" four arms in
    # it. No dark contrast means no arms.
    if (exposure.background - exposure.dark) < float(cfg["min_dark_contrast"]):
        return {}

    mask = (gray <= float(exposure.dark_threshold)).astype(np.uint8) * 255
    mask = _clean(mask, cfg)
    mask = _suppress_border(mask, int(cfg["mask_border_suppress_px"]))
    height, width = gray.shape[:2]
    return _fit_arms_in_mask(mask, int(cfg["hough_min_votes"]),
                             (width / 2.0, height / 2.0), cfg)


def intersect_lines(fits: Dict[float, LineFit]) -> Optional[Tuple[float, float]]:
    """Least-squares common crossing point of the fitted arms.

    Each arm contributes x*cos(theta) + y*sin(theta) = rho. Two arms of
    different orientation are enough; four over-determine it, which is what
    averages out the per-arm fit error.
    """
    scored = _crossing(fits.values())
    return None if scored is None else scored[0]


def _cross_error(fits: Dict[float, LineFit], arms: Tuple[float, float]) -> Optional[float]:
    """A cross rotates rigidly, so its error is the mean of its arms' errors."""
    errors = [fits[arm].error_deg for arm in arms if arm in fits]
    if not errors:
        return None
    return float(sum(errors) / len(errors))


# ---------------------------------------------------------------------------
# Silver-ring reference: the OUTER ring ellipse of the current frame.
# ---------------------------------------------------------------------------
# Contour points within this many px of a green-excess pixel are left out of
# the ring fit. Green is already removed from the bright mask; this also drops
# the edge pixels a green blob touching the ring would bend, so the laser can
# only ever *remove* support from the fit, never move it.
_RING_GREEN_GUARD_PX = 3
# The ellipse is divided into this many equal eccentric-anomaly sectors
# (5 deg each); coverage is the fraction with at least one fitted edge point.
_RING_SECTORS = 72
# Points sampled on the fitted ellipse to measure how much of it lies in the ROI.
_RING_ROI_SAMPLES = 360
# Outer-edge test. The OUTER ring edge is where the bright target ends, so
# beyond it the image stays darker than the base cut; an inner edge (a
# receiver face a higher cut isolated) has ring outside it - possibly past a
# dark groove, so the band reaches well beyond the edge blur. 72 rays from the
# fit centre (fixed denominator); on each, samples every 1 px from 4 px to
# max(12, 0.5 * rho) px beyond the fit edge (rho: centre-to-edge ray length).
# A ray is POSITIVE only if it has at least 9 samples (enforced) and every one
# of them is inside the ROI, not green, and strictly below the base cut (a
# sample AT the cut is not dark). Accepted only with at least 36 positive rays
# of 72: green, off-ROI or bright samples can only remove positives, never add
# them. Recorded passing fits, every cut, 6-frame sampling, this exact rule
# (per-contour replay export, min/median/max positive rays): re-aimed
# 40/46/47 (haze sectors), moved 60/60/61, 00:55Z 54/55/59 (ROI top clips
# the band); the same fits on the 4..12 px near band alone: 46/48/48, 72, 72.
# A 0.80-scale face 8 px off-centre with a 15 px dark groove reads 0.
_RING_EXTERIOR_RAYS = 72
_RING_EXTERIOR_NEAR_PX = 4.0
_RING_EXTERIOR_MIN_FAR_PX = 12.0
_RING_EXTERIOR_FAR_FRACTION = 0.5
_RING_EXTERIOR_STEP_PX = 1.0
_RING_EXTERIOR_MIN_SAMPLES = 9         # fewer in-band samples: never positive
_RING_MIN_DARK_RAYS = 36


@dataclass(frozen=True)
class RingFit:
    """One frame's outer silver-ring ellipse, and how much it can be believed."""
    centre: Tuple[float, float]       # processing-frame px
    axes: Tuple[float, float]         # full axes as fitted; first lies along angle_deg
    angle_deg: float
    rms_px: float                     # RMS edge-point distance to the ellipse
    coverage: float                   # fraction of sectors with edge support
    in_roi: float                     # fraction of the ellipse inside the ROI
    support_px: int                   # edge points the fit used
    threshold: float                  # gray cut the outer edge was taken at
    quality: float                    # 0..1, see `measure_ring`
    # Image of the true ring centre when it differs from the ellipse centre
    # (ring_centre_mode "concentric"); None = the ellipse centre is the target.
    # Identity and lock (`_same_ring`) always use the ellipse itself.
    target: Optional[Tuple[float, float]] = None

    def as_dict(self) -> Dict[str, Any]:
        return {
            "centre": {"x": round(self.centre[0], 3), "y": round(self.centre[1], 3)},
            "axes": [round(self.axes[0], 2), round(self.axes[1], 2)],
            "angle_deg": round(self.angle_deg, 2),
            "rms_px": round(self.rms_px, 3),
            "coverage": round(self.coverage, 3),
            "in_roi": round(self.in_roi, 3),
            "support_px": int(self.support_px),
            "threshold": round(self.threshold, 1),
            "quality": round(self.quality, 3),
        }


def measure_ring(gray: np.ndarray, color: Optional[np.ndarray], exposure: ExposureReport,
                 origin: Tuple[int, int], cfg: Dict[str, Any]
                 ) -> Tuple[Optional[RingFit], Optional[str]]:
    """Fit the outer silver-ring ellipse in one ROI, or say why it cannot be.

    Current-frame pixels only. At each gray cut (`ring_rel_threshold` and each
    `ring_extra_rel_thresholds`) every external contour large enough to be an
    admissible ring is fitted and gated: ROI containment and edge coverage,
    axis bounds and ratio, fit RMS, and the outer-edge test (at least 36 of a
    fixed 72 rays must be wholly known and below the base cut from 4 px to
    max(12, 0.5 * rho) px past the edge, `ring_not_outer` otherwise; see
    `_exterior_dark_rays`). If nothing passes, the base cut's largest-contour
    reason is returned (`ring_not_found` if it has no eligible contour). Passing fits must be ONE outer ring (`_outer_ring_identity`):
    the largest defines it; a fit whose centre, axes and sampled boundary are
    within `ring_max_step_px` of it is the same ring; a fit inside it (to
    `ring_max_fit_rms_px`) is inner structure and ignored; anything else,
    across cuts or within one, is `ring_ambiguous`. Of the same-ring fits the
    lowest-RMS one is returned.

    Accepted green (strong pixels and seeded weak extent) is removed from the
    bright mask and its 3 px dilation drops contour points: the laser can
    remove support from the fit, which can still shift a fitted centre
    slightly, but it cannot add support. `quality` is min(coverage, in_roi)
    scaled down linearly by RMS toward `ring_max_fit_rms_px`; it is NOT
    reduced near the coverage, axis or outer-edge gates.
    """
    if exposure.bright is None or exposure.dark is None:
        return None, "ring_not_found"
    green = None
    if color is not None and color.ndim == 3 and color.shape[2] >= 3:
        score = (color[:, :, 1].astype(np.int16)
                 - np.maximum(color[:, :, 0], color[:, :, 2]).astype(np.int16))
        green = score >= float(cfg["spot_green_excess_min"])
        grow = cfg.get("spot_green_grow_min")
        if grow is not None:
            # Everything the spot may accept is kept out of the ring, not just
            # the strong pixels: the same seeded weak extent measure_spot uses
            # (before its target-neighbourhood filter, so a superset of it).
            weak = _clean((score >= float(grow)).astype(np.uint8) * 255, cfg)
            _, labels = cv2.connectedComponents(weak, connectivity=8)
            green = green | _seeded_components(labels, green)
    near_green = None
    if green is not None and green.any():
        # Invariant across cuts: computed once per frame.
        size = 2 * _RING_GREEN_GUARD_PX + 1
        near_green = cv2.dilate(green.astype(np.uint8),
                                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)))
    passing = []
    base_reason: Optional[str] = None
    base_level = float(exposure.dark) + float(cfg["ring_rel_threshold"]) * (
        float(exposure.bright) - float(exposure.dark))
    rels = [float(cfg["ring_rel_threshold"])] + [
        float(v) for v in cfg.get("ring_extra_rel_thresholds", ())]
    for index, rel in enumerate(rels):
        cut = float(exposure.dark) + rel * (float(exposure.bright) - float(exposure.dark))
        fits, why = _fit_ring_at_cut(gray, green, near_green, cut, base_level, origin, cfg)
        if index == 0:
            base_reason = why
        passing.extend(fits)
    if not passing and cfg.get("ring_edge_fallback", True):
        # No gray cut isolates the ring (e.g. a band against a bright real
        # scene): try the edge band, under the same gates.
        passing, edge_reason = _fit_ring_by_edges(gray, near_green, origin, cfg)
        if not passing and base_reason in ("ring_partial", "ring_not_found") \
                and edge_reason is not None:
            # The contour path saw nothing ring-like; the band's refusal is
            # the more specific reason.
            base_reason = edge_reason
    if not passing:
        return None, base_reason
    return _outer_ring_identity(passing, float(cfg["ring_max_step_px"]),
                                float(cfg["ring_max_fit_rms_px"]))


def _same_ring(a: RingFit, b: RingFit, limit: float) -> bool:
    """Centre, both (sorted) full axes, AND the sampled boundary within
    `limit` px of each other. The boundary check carries orientation: equal
    centres and sorted axes turned 90 deg are not the same ring."""
    return (math.dist(a.centre, b.centre) <= limit
            and all(abs(x - y) <= limit for x, y in zip(sorted(a.axes), sorted(b.axes)))
            and float(np.max(np.abs(_radial_excess(b, a)))) <= limit)


def _ellipse_inside(inner: RingFit, outer: RingFit, margin: float) -> bool:
    """Every sampled point of `inner`'s ellipse lies within `outer`'s, or at
    most `margin` px (along the ray from `outer`'s centre) outside it."""
    return bool(np.all(_radial_excess(inner, outer) <= margin))


def _radial_excess(inner: RingFit, outer: RingFit) -> np.ndarray:
    """Signed px by which each sampled point of `inner`'s ellipse lies outside
    `outer`'s, along the ray from `outer`'s centre (negative = inside)."""
    s = np.linspace(0.0, 2.0 * math.pi, _RING_ROI_SAMPLES, endpoint=False)
    t = math.radians(inner.angle_deg)
    ex = (inner.centre[0] + inner.axes[0] / 2.0 * np.cos(s) * math.cos(t)
          - inner.axes[1] / 2.0 * np.sin(s) * math.sin(t))
    ey = (inner.centre[1] + inner.axes[0] / 2.0 * np.cos(s) * math.sin(t)
          + inner.axes[1] / 2.0 * np.sin(s) * math.cos(t))
    t = math.radians(outer.angle_deg)
    dx, dy = ex - outer.centre[0], ey - outer.centre[1]
    u = dx * math.cos(t) + dy * math.sin(t)
    v = -dx * math.sin(t) + dy * math.cos(t)
    r = np.sqrt((u / (outer.axes[0] / 2.0)) ** 2 + (v / (outer.axes[1] / 2.0)) ** 2)
    return np.hypot(u, v) * (1.0 - 1.0 / np.maximum(r, 1e-9))


def _outer_ring_identity(passing: list, limit: float, margin: float
                         ) -> Tuple[Optional[RingFit], Optional[str]]:
    """One outer ring from the fits that passed every gate at their own cut.

    The largest fit is the outer-ring candidate: a higher cut can only shrink
    the bright region. Another fit counts as the same ring if it is within
    `limit` of it; if it lies inside it (to within `margin`, the edge error
    a passing fit is already allowed: `ring_max_fit_rms_px`) it is inner
    structure - a receiver face, or a cut that has entered the shaded ring -
    and is not used; any other fit is a competing ellipse, and the frame
    fails closed.
    """
    outer = max(passing, key=lambda r: r.axes[0] * r.axes[1])
    same = [outer]
    for ring in passing:
        if ring is outer:
            continue
        if _same_ring(outer, ring, limit):
            same.append(ring)
        elif not _ellipse_inside(ring, outer, margin):
            return None, "ring_ambiguous"
    return min(same, key=lambda r: r.rms_px), None


def _fit_ring_at_cut(gray: np.ndarray, green: Optional[np.ndarray],
                     near_green: Optional[np.ndarray], cut: float, base_level: float,
                     origin: Tuple[int, int], cfg: Dict[str, Any]
                     ) -> Tuple[list, Optional[str]]:
    """One gray cut of `measure_ring`: every external contour large enough to
    be an admissible ring is fitted and gated. Returns the passing fits (any
    number - competitors are resolved by `_outer_ring_identity`) and the
    refusal reason of the LARGEST contour (None if it passed).
    `green` is removed from the bright mask; contour points on `near_green`
    (green dilated by the guard) are left out of the fit."""
    bright = gray > cut
    if green is not None:
        bright &= ~green
    contours, _ = cv2.findContours(bright.astype(np.uint8) * 255,
                                   cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    min_axis = float(cfg["ring_min_axis_px"])
    min_coverage = float(cfg["ring_min_coverage"])
    # The smallest region that could still be an admissible ring: a circle at
    # the minimum axis, with only the minimum coverage of it visible. Spots,
    # noise and small blobs never reach the gates.
    floor = math.pi / 4.0 * min_axis * min_axis * min_coverage
    sized = sorted((c for c in contours if cv2.contourArea(c) >= floor),
                   key=cv2.contourArea, reverse=True)
    if not sized:
        return [], "ring_not_found"
    passing, largest_reason = [], None
    for index, contour in enumerate(sized):
        fit, why = _gate_contour(contour, gray, green, near_green, cut, base_level,
                                 origin, cfg)
        if index == 0:
            largest_reason = why
        if fit is not None:
            passing.append(fit)
    return passing, largest_reason


def _exterior_dark_rays(gray: np.ndarray, green: Optional[np.ndarray],
                        cx: float, cy: float, axis_u: float, axis_v: float,
                        angle_deg: float, level: float) -> int:
    """How many of the 72 rays are POSITIVE dark-exterior evidence: the ray
    has at least `_RING_EXTERIOR_MIN_SAMPLES` samples from 4 px to
    max(12, 0.5 * rho) px beyond the fit edge (1 px steps), and every one is
    inside the image, not green, and strictly below `level`. ROI-local
    coordinates. Work is bounded: rho <= ring_max_axis_px / 2."""
    height, width = gray.shape[:2]
    t = math.radians(angle_deg)
    s = np.linspace(0.0, 2.0 * math.pi, _RING_EXTERIOR_RAYS, endpoint=False)
    ex = cx + axis_u / 2.0 * np.cos(s) * math.cos(t) - axis_v / 2.0 * np.sin(s) * math.sin(t)
    ey = cy + axis_u / 2.0 * np.cos(s) * math.sin(t) + axis_v / 2.0 * np.sin(s) * math.cos(t)
    rho = np.maximum(np.hypot(ex - cx, ey - cy), 1e-9)
    ux, uy = (ex - cx) / rho, (ey - cy) / rho
    far = np.maximum(_RING_EXTERIOR_MIN_FAR_PX, _RING_EXTERIOR_FAR_FRACTION * rho)
    offsets = np.arange(_RING_EXTERIOR_NEAR_PX, float(far.max()) + 1e-6, _RING_EXTERIOR_STEP_PX)
    in_band = offsets[:, None] <= far[None, :] + 1e-6
    x = np.rint(ex[None, :] + offsets[:, None] * ux[None, :]).astype(int)
    y = np.rint(ey[None, :] + offsets[:, None] * uy[None, :]).astype(int)
    known = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    xs, ys = np.clip(x, 0, width - 1), np.clip(y, 0, height - 1)
    if green is not None:
        known &= ~green[ys, xs]
    dark = known & (gray[ys, xs] < level)
    enough = np.count_nonzero(in_band, axis=0) >= _RING_EXTERIOR_MIN_SAMPLES
    return int(np.count_nonzero(enough & np.all(dark | ~in_band, axis=0)))


def _gate_contour(contour: np.ndarray, gray: np.ndarray, green: Optional[np.ndarray],
                  near_green: Optional[np.ndarray], cut: float, base_level: float,
                  origin: Tuple[int, int], cfg: Dict[str, Any]
                  ) -> Tuple[Optional[RingFit], Optional[str]]:
    """Ellipse fit of one external contour, and every ring gate on it."""
    min_axis = float(cfg["ring_min_axis_px"])
    min_coverage = float(cfg["ring_min_coverage"])
    points = contour.reshape(-1, 2)
    height, width = gray.shape[:2]
    # Where the region is cut by the ROI its contour runs along the ROI edge;
    # that is the crop, not the ring.
    keep = ~((points[:, 0] <= 0) | (points[:, 1] <= 0)
             | (points[:, 0] >= width - 1) | (points[:, 1] >= height - 1))
    if near_green is not None:
        keep &= near_green[points[:, 1], points[:, 0]] == 0
    used = points[keep].astype(np.float64)
    if used.shape[0] < 5:
        return None, "ring_partial"

    (cx, cy), (axis_u, axis_v), angle = cv2.fitEllipse(used.astype(np.float32))
    if not all(math.isfinite(v) for v in (cx, cy, axis_u, axis_v, angle)) \
            or axis_u <= 0.0 or axis_v <= 0.0:
        return None, "ring_implausible"
    theta = math.radians(angle)
    cos_t, sin_t = math.cos(theta), math.sin(theta)
    dx, dy = used[:, 0] - cx, used[:, 1] - cy
    u = dx * cos_t + dy * sin_t
    v = -dx * sin_t + dy * cos_t
    nu, nv = u / (axis_u / 2.0), v / (axis_v / 2.0)
    norm = np.sqrt(nu * nu + nv * nv)
    # Distance along the ray from the centre: |p| * (1 - 1/r). Close to the
    # true normal distance for a near-circular ring, and in pixels.
    dist = np.hypot(u, v) * (1.0 - 1.0 / np.maximum(norm, 1e-9))
    rms = float(np.sqrt(np.mean(dist * dist)))
    sectors = np.floor((np.arctan2(nv, nu) + math.pi) / (2.0 * math.pi) * _RING_SECTORS)
    coverage = float(np.unique(sectors.astype(int) % _RING_SECTORS).size) / _RING_SECTORS

    s = np.linspace(0.0, 2.0 * math.pi, _RING_ROI_SAMPLES, endpoint=False)
    ex = cx + axis_u / 2.0 * np.cos(s) * cos_t - axis_v / 2.0 * np.sin(s) * sin_t
    ey = cy + axis_u / 2.0 * np.cos(s) * sin_t + axis_v / 2.0 * np.sin(s) * cos_t
    in_roi = float(np.mean((ex >= 0) & (ex <= width - 1) & (ey >= 0) & (ey <= height - 1)))
    centre_inside = 0.0 <= cx <= width - 1 and 0.0 <= cy <= height - 1

    if not centre_inside or coverage < min_coverage or in_roi < min_coverage:
        return None, "ring_partial"
    minor, major = sorted((float(axis_u), float(axis_v)))
    if (minor < min_axis or major > float(cfg["ring_max_axis_px"])
            or minor / major < float(cfg["ring_min_axis_ratio"])):
        return None, "ring_implausible"
    max_rms = float(cfg["ring_max_fit_rms_px"])
    if rms > max_rms:
        return None, "ring_poor_fit"
    if _exterior_dark_rays(gray, green, cx, cy, axis_u, axis_v, angle,
                           base_level) < _RING_MIN_DARK_RAYS:
        return None, "ring_not_outer"

    quality = max(0.0, min(1.0, min(coverage, in_roi) * (1.0 - rms / max_rms)))
    return RingFit(
        centre=(float(cx) + origin[0], float(cy) + origin[1]),
        axes=(float(axis_u), float(axis_v)), angle_deg=float(angle),
        rms_px=rms, coverage=coverage, in_roi=in_roi, support_px=int(used.shape[0]),
        threshold=cut, quality=quality,
    ), None


# ---------------------------------------------------------------------------
# Edge-band fallback (`ring_edge_fallback`). A real scene shows the silver ring
# as a band between two concentric edges whose polarity depends on the scene
# (photo-scene /cam: a DARK band between a bright face and a bright surround).
# Each Hough seed is unwrapped to polar (angle x radius); the band's two edges
# are traced as closed max-gradient paths (one radius per angle, bounded
# radial step), fitted as ellipses and gated with the same ring gates.
# ---------------------------------------------------------------------------
_RING_EDGE_COLUMNS = 120          # polar angle samples (3 deg), final pass
_RING_EDGE_COARSE_COLUMNS = 60    # first pass: only re-centres the search
_RING_EDGE_STEP_PX = 0.5          # polar radial step
_RING_EDGE_MAX_JUMP = 2           # radial steps between neighbouring columns
_RING_EDGE_MIN_GRAD = 2.0         # default of ring_edge_min_grad
_RING_EDGE_INLIER_PX = 1.5        # edge column supports a fit within this
_RING_EDGE_MIN_INLIERS = 12
_RING_EDGE_BAND_MIN_PX = 3.0
_RING_EDGE_BAND_MAX_FRACTION = 0.45   # of the seed radius
_RING_EDGE_CONTRAST_MIN = 12.0    # default of ring_edge_contrast_min
_RING_EDGE_SIDE_NEAR_PX = 3.0
_RING_EDGE_SIDE_FAR_PX = 8.0
_RING_EDGE_SEEDS = 3
# A band is inner structure if an edge of the OPPOSITE polarity to its outer
# edge (the band's surround ending again) closes round it, from 1 px outside,
# on at least this fraction of the 72 sectors within the RMS gate. Partial on
# purpose: an outer rim merged with haze on one side must still disqualify.
_RING_EDGE_ENCLOSING_START_PX = 1.0
_RING_EDGE_ENCLOSING_COVERAGE = 0.50
_RING_EDGE_REFINES = 2
_RING_EDGE_HOUGH_CANNY = 100
_RING_EDGE_HOUGH_VOTES = 30


def _closed_paths(cost: np.ndarray) -> np.ndarray:
    """Max-sum closed path through each (columns x radii) cost image of a
    batch: one radius index per column, at most `_RING_EDGE_MAX_JUMP` between
    neighbouring columns. A half-lap warm-up, then one full lap whose path is
    returned, so the result does not depend on where the scan starts."""
    batch, columns, n = cost.shape
    jump = _RING_EDGE_MAX_JUMP
    warm = columns // 2
    total = warm + columns
    ext = np.full((batch, n + 2 * jump), -np.inf)
    back = np.zeros((total, batch, n), dtype=np.int8)
    best = np.empty((batch, n))
    pick = np.empty((batch, n), dtype=np.int8)
    ext[:, jump:jump + n] = cost[:, (-warm) % columns]
    for k in range(1, total):
        best[:] = ext[:, 0:n]
        pick.fill(-jump)
        for o in range(1, 2 * jump + 1):
            view = ext[:, o:o + n]
            better = view > best
            np.copyto(best, view, where=better)
            pick[better] = o - jump
        back[k] = pick
        ext[:, jump:jump + n] = best + cost[:, (k - warm) % columns]
    index = np.empty((batch, total), dtype=np.int64)
    index[:, -1] = np.argmax(ext[:, jump:jump + n], axis=1)
    rows = np.arange(batch)
    for k in range(total - 1, 0, -1):
        index[:, k - 1] = index[:, k] + back[k, rows, index[:, k]]
    return index[:, warm:]


def _subpixel_radius(cost: np.ndarray, index: np.ndarray) -> np.ndarray:
    """Parabolic peak refinement of one path, in radial samples."""
    rows = np.arange(index.shape[0])
    i = np.clip(index, 1, cost.shape[1] - 2)
    a, b, c = cost[rows, i - 1], cost[rows, i], cost[rows, i + 1]
    den = a - 2.0 * b + c
    safe = np.where(den < 0.0, den, -1.0)
    return i + np.clip(np.where(den < 0.0, 0.5 * (a - c) / safe, 0.0), -0.5, 0.5)


def _ellipse_residuals(points: np.ndarray, ellipse) -> Tuple[np.ndarray, np.ndarray]:
    """Signed radial distance of each point to the ellipse (as `_gate_contour`
    measures it) and its 72-sector index."""
    (cx, cy), (axis_u, axis_v), angle = ellipse
    t = math.radians(angle)
    dx, dy = points[:, 0] - cx, points[:, 1] - cy
    u = dx * math.cos(t) + dy * math.sin(t)
    v = -dx * math.sin(t) + dy * math.cos(t)
    nu, nv = u / (axis_u / 2.0), v / (axis_v / 2.0)
    norm = np.sqrt(nu * nu + nv * nv)
    dist = np.hypot(u, v) * (1.0 - 1.0 / np.maximum(norm, 1e-9))
    sectors = np.floor((np.arctan2(nv, nu) + math.pi) / (2.0 * math.pi) * _RING_SECTORS)
    return dist, sectors.astype(int) % _RING_SECTORS


def _inlier_ellipse(points: np.ndarray, valid: np.ndarray):
    """Ellipse through the edge columns that agree with it to within
    `_RING_EDGE_INLIER_PX`, refitted until the inlier set is stable. Returns
    (ellipse, inliers, rms, coverage) or None."""
    keep = valid.copy()
    for _ in range(4):
        if int(keep.sum()) < _RING_EDGE_MIN_INLIERS:
            return None
        ellipse = cv2.fitEllipse(points[keep].astype(np.float32))
        if not all(math.isfinite(v) for v in (*ellipse[0], *ellipse[1], ellipse[2])) \
                or min(ellipse[1]) <= 0.0:
            return None
        dist, _ = _ellipse_residuals(points, ellipse)
        new = valid & (np.abs(dist) <= _RING_EDGE_INLIER_PX)
        if np.array_equal(new, keep):
            break
        keep = new
    if int(keep.sum()) < _RING_EDGE_MIN_INLIERS:
        return None
    ellipse = cv2.fitEllipse(points[keep].astype(np.float32))
    dist, sectors = _ellipse_residuals(points[keep], ellipse)
    rms = float(np.sqrt(np.mean(dist * dist)))
    coverage = float(np.unique(sectors).size) / _RING_SECTORS
    return ellipse, keep, rms, coverage


def _band_at_seed(blur: np.ndarray, near_green: Optional[np.ndarray],
                  cx: float, cy: float, radius: float, max_rms: float,
                  columns_n: int = _RING_EDGE_COLUMNS,
                  check_enclosure: bool = True,
                  contrast_min: float = _RING_EDGE_CONTRAST_MIN,
                  min_grad: float = _RING_EDGE_MIN_GRAD) -> Optional[Dict[str, Any]]:
    """Best two-edge band around one seed, over both band polarities and both
    anchors (inner edge traced first, or outer first). None if no pair fits.
    `enclosed` says an opposite-polarity ellipse edge closes round the band
    (see `_RING_EDGE_ENCLOSING_COVERAGE`): the band is then inner structure
    (a groove round a receiver face), not the outer ring."""
    height, width = blur.shape
    step = _RING_EDGE_STEP_PX
    radii = np.arange(max(4.0, 0.5 * radius), 1.5 * radius, step)
    n = radii.size
    theta = np.linspace(0.0, 2.0 * math.pi, columns_n, endpoint=False)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    xs = (cx + np.outer(cos_t, radii)).astype(np.float32)
    ys = (cy + np.outer(sin_t, radii)).astype(np.float32)
    inside = (xs >= 0) & (xs <= width - 1) & (ys >= 0) & (ys <= height - 1)
    profile = cv2.remap(blur, xs, ys, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    grad = np.gradient(profile.astype(np.float64), step, axis=1)
    grad[~inside] = 0.0
    rising, falling = np.maximum(grad, 0.0), np.maximum(-grad, 0.0)
    columns = np.arange(columns_n)
    cumulative = np.concatenate([np.zeros((columns_n, 1)),
                                 np.cumsum(profile, axis=1, dtype=np.float64)], axis=1)
    known = np.concatenate([np.zeros((columns_n, 1)),
                            np.cumsum(inside, axis=1)], axis=1)

    def mean_between(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        a = np.clip(np.round((lo - radii[0]) / step).astype(int), 0, n)
        b = np.clip(np.round((hi - radii[0]) / step).astype(int), 0, n)
        count = b - a
        full = (known[columns, b] - known[columns, a]) == count
        mean = (cumulative[columns, b] - cumulative[columns, a]) / np.maximum(count, 1)
        return np.where((count >= 3) & full, mean, np.nan)

    index = np.arange(n)[None, :]
    band_min = _RING_EDGE_BAND_MIN_PX / step
    band_max = _RING_EDGE_BAND_MAX_FRACTION * radius / step
    # polarity +1: band darker than both sides (inner edge falls, outer rises)
    first = _closed_paths(np.stack([falling, rising]))
    combos = []          # (polarity, inner cost, outer cost, anchored idx, anchor is inner)
    for polarity, inner_cost, outer_cost, anchor_in, anchor_out in (
            (1, falling, rising, first[0], first[1]),
            (-1, rising, falling, first[1], first[0])):
        lo = anchor_in[:, None] + band_min
        hi = anchor_in[:, None] + band_max
        combos.append((polarity, inner_cost, outer_cost, anchor_in, True,
                       np.where((index >= lo) & (index <= hi), outer_cost, 0.0)))
        lo = anchor_out[:, None] - band_max
        hi = anchor_out[:, None] - band_min
        combos.append((polarity, inner_cost, outer_cost, anchor_out, False,
                       np.where((index >= lo) & (index <= hi), inner_cost, 0.0)))
    second = _closed_paths(np.stack([c[5] for c in combos]))
    best = None
    for (polarity, inner_cost, outer_cost, anchored, anchor_inner, masked), other in zip(
            combos, second):
        if anchor_inner:
            i_in, i_out = anchored, other
            r_in = radii[0] + _subpixel_radius(inner_cost, i_in) * step
            r_out = radii[0] + _subpixel_radius(masked, i_out) * step
        else:
            i_in, i_out = other, anchored
            r_in = radii[0] + _subpixel_radius(masked, i_in) * step
            r_out = radii[0] + _subpixel_radius(outer_cost, i_out) * step
        strong = ((inner_cost[columns, i_in] > min_grad)
                  & (outer_cost[columns, i_out] > min_grad)
                  & (r_out - r_in >= _RING_EDGE_BAND_MIN_PX))
        inner_pts = np.c_[cx + r_in * cos_t, cy + r_in * sin_t]
        outer_pts = np.c_[cx + r_out * cos_t, cy + r_out * sin_t]
        if near_green is not None:
            # Green may remove edge support, never add it.
            for pts in (inner_pts, outer_pts):
                px = np.clip(np.rint(pts[:, 0]).astype(int), 0, width - 1)
                py = np.clip(np.rint(pts[:, 1]).astype(int), 0, height - 1)
                strong &= near_green[py, px] == 0
        outer = _inlier_ellipse(outer_pts, strong)
        inner = _inlier_ellipse(inner_pts, strong)
        if outer is None or inner is None:
            continue
        mid = 0.5 * (r_in + r_out)
        wide = r_out - r_in >= 2.0 * _RING_EDGE_SIDE_NEAR_PX + 1.0
        band_mean = np.where(wide, mean_between(r_in + 1.5, r_out - 1.5),
                             mean_between(mid - 1.5, mid + 1.5))
        in_mean = mean_between(r_in - _RING_EDGE_SIDE_FAR_PX, r_in - _RING_EDGE_SIDE_NEAR_PX)
        out_mean = mean_between(r_out + _RING_EDGE_SIDE_NEAR_PX, r_out + _RING_EDGE_SIDE_FAR_PX)
        with np.errstate(invalid="ignore"):
            contrast = (strong & (polarity * (in_mean - band_mean) >= contrast_min)
                        & (polarity * (out_mean - band_mean) >= contrast_min))
        rays = int(np.unique(columns[contrast] * _RING_EXTERIOR_RAYS
                             // columns_n).size)
        edge_level = 0.5 * (band_mean + out_mean)
        candidate = {
            "outer": outer, "inner": inner, "polarity": polarity, "contrast_rays": rays,
            "r_out": r_out,
            "level": float(np.nanmedian(edge_level[outer[1]])) if np.any(
                np.isfinite(edge_level[outer[1]])) else 0.0,
        }
        rank = (min(outer[3], inner[3]), rays, -outer[2])
        if best is None or rank > best[0]:
            best = (rank, candidate)
    if best is None:
        return None
    band = best[1]
    band["enclosed"] = False
    if not check_enclosure:
        return band
    # Dark band: its outer edge rises, so the surround ending is a FALL.
    edge = falling if band["polarity"] > 0 else rising
    start = (band["r_out"][:, None] + _RING_EDGE_ENCLOSING_START_PX - radii[0]) / step
    beyond = np.where(index >= start, edge, 0.0)
    path = _closed_paths(beyond[None])[0]
    r_enc = radii[0] + _subpixel_radius(beyond, path) * step
    support = (beyond[columns, path] > min_grad) & inside[columns, path]
    enclosing = _inlier_ellipse(np.c_[cx + r_enc * cos_t, cy + r_enc * sin_t], support)
    band["enclosed"] = bool(enclosing is not None
                            and enclosing[3] >= _RING_EDGE_ENCLOSING_COVERAGE
                            and enclosing[2] <= max_rms)
    return band


def _gate_band(band: Dict[str, Any], width: int, height: int, origin: Tuple[int, int],
               cfg: Dict[str, Any]) -> Tuple[Optional[RingFit], Optional[str]]:
    """The ring gates on one edge band, in `_gate_contour`'s order."""
    min_coverage = float(cfg["ring_min_coverage"])
    (cx, cy), (axis_u, axis_v), angle = band["outer"][0]
    outer_rms, outer_cov = band["outer"][2], band["outer"][3]
    inner_ellipse, inner_rms, inner_cov = band["inner"][0], band["inner"][2], band["inner"][3]
    t = math.radians(angle)
    s = np.linspace(0.0, 2.0 * math.pi, _RING_ROI_SAMPLES, endpoint=False)
    ex = cx + axis_u / 2.0 * np.cos(s) * math.cos(t) - axis_v / 2.0 * np.sin(s) * math.sin(t)
    ey = cy + axis_u / 2.0 * np.cos(s) * math.sin(t) + axis_v / 2.0 * np.sin(s) * math.cos(t)
    in_roi = float(np.mean((ex >= 0) & (ex <= width - 1) & (ey >= 0) & (ey <= height - 1)))
    centre_inside = 0.0 <= cx <= width - 1 and 0.0 <= cy <= height - 1
    coverage = min(outer_cov, inner_cov)
    if not centre_inside or coverage < min_coverage or in_roi < min_coverage:
        return None, "ring_partial"
    minor, major = sorted((float(axis_u), float(axis_v)))
    if (minor < float(cfg["ring_min_axis_px"]) or major > float(cfg["ring_max_axis_px"])
            or minor / major < float(cfg["ring_min_axis_ratio"])):
        return None, "ring_implausible"
    max_rms = float(cfg["ring_max_fit_rms_px"])
    if max(outer_rms, inner_rms) > max_rms:
        return None, "ring_poor_fit"
    outer_fit = RingFit(centre=(float(cx), float(cy)), axes=(float(axis_u), float(axis_v)),
                        angle_deg=float(angle), rms_px=outer_rms, coverage=coverage,
                        in_roi=in_roi, support_px=int(band["outer"][1].sum()),
                        threshold=band["level"], quality=0.0)
    inner_fit = RingFit(centre=(float(inner_ellipse[0][0]), float(inner_ellipse[0][1])),
                        axes=(float(inner_ellipse[1][0]), float(inner_ellipse[1][1])),
                        angle_deg=float(inner_ellipse[2]), rms_px=inner_rms,
                        coverage=inner_cov, in_roi=1.0, support_px=0, threshold=0.0,
                        quality=0.0)
    # One physical OUTER ring: no complete ellipse edge outside it, concentric
    # edges, the inner one inside the outer one, and the band contrasted
    # against BOTH sides on enough rays.
    if (band["enclosed"]
            or math.dist(outer_fit.centre, inner_fit.centre) > float(cfg["ring_max_step_px"])
            or not _ellipse_inside(inner_fit, outer_fit, max_rms)
            or band["contrast_rays"] < _RING_MIN_DARK_RAYS):
        return None, "ring_not_outer"
    quality = max(0.0, min(1.0, min(coverage, in_roi) * (1.0 - outer_rms / max_rms)))
    target = None
    if cfg.get("ring_centre_mode", "outer_ellipse") == "concentric":
        target = _concentric_centre(band["outer"][0], inner_ellipse)
        if target is None or math.dist(target, (cx, cy)) > 0.25 * minor:
            # Two edges that do not define one projected centre are not one
            # physical ring: refuse rather than fall back to a biased centre.
            return None, "ring_poor_fit"
        target = (target[0] + origin[0], target[1] + origin[1])
    return replace(outer_fit, centre=(float(cx) + origin[0], float(cy) + origin[1]),
                   quality=quality, target=target), None


def _ellipse_conic(ellipse) -> np.ndarray:
    """3x3 symmetric conic matrix of an OpenCV ((cx,cy),(w,h),angle) ellipse."""
    (cx, cy), (axis_u, axis_v), angle = ellipse
    a, b, t = axis_u / 2.0, axis_v / 2.0, math.radians(angle)
    c, s = math.cos(t), math.sin(t)
    qa = c * c / (a * a) + s * s / (b * b)
    qb = 2.0 * c * s * (1.0 / (a * a) - 1.0 / (b * b))
    qc = s * s / (a * a) + c * c / (b * b)
    qd = -2.0 * qa * cx - qb * cy
    qe = -qb * cx - 2.0 * qc * cy
    qf = qa * cx * cx + qb * cx * cy + qc * cy * cy - 1.0
    return np.array([[qa, qb / 2.0, qd / 2.0], [qb / 2.0, qc, qe / 2.0],
                     [qd / 2.0, qe / 2.0, qf]])


def _concentric_centre(outer, inner) -> Optional[Tuple[float, float]]:
    """Image of the common centre of two concentric circles from their image
    ellipses: the eigenvector of C_inner^-1 C_outer whose eigenvalue differs
    from the other two (the pole of the vanishing line w.r.t. both conics).
    None if the pencil is numerically degenerate."""
    try:
        pencil = np.linalg.solve(_ellipse_conic(inner), _ellipse_conic(outer))
        values, vectors = np.linalg.eig(pencil)
    except np.linalg.LinAlgError:
        return None
    if np.max(np.abs(np.imag(values))) > 1e-6 * max(1.0, np.max(np.abs(values))):
        return None
    values, vectors = np.real(values), np.real(vectors)
    spread = [abs(values[i] - values[j]) + abs(values[i] - values[k])
              for i, j, k in ((0, 1, 2), (1, 0, 2), (2, 0, 1))]
    i = int(np.argmax(spread))
    others = [values[j] for j in range(3) if j != i]
    # The two repeated eigenvalues must actually agree better than the third.
    if abs(others[0] - others[1]) > 0.25 * min(spread[i] / 2.0, abs(values[i]) + 1e-12):
        return None
    vec = vectors[:, i]
    if abs(vec[2]) < 1e-12:
        return None
    x, y = float(vec[0] / vec[2]), float(vec[1] / vec[2])
    if not (math.isfinite(x) and math.isfinite(y)):
        return None
    return x, y


def _ring_target(ring: RingFit) -> Tuple[float, float]:
    """The point the spot is measured against: the projective centre when
    known, else the outer ellipse centre."""
    return ring.target if ring.target is not None else ring.centre


def _fit_ring_by_edges(gray: np.ndarray, near_green: Optional[np.ndarray],
                       origin: Tuple[int, int], cfg: Dict[str, Any]
                       ) -> Tuple[list, Optional[str]]:
    """Edge-band candidates for `measure_ring`: every passing fit (competitors
    are resolved by `_outer_ring_identity`) and the first seed's reason."""
    blur8 = cv2.GaussianBlur(gray, (5, 5), 1.2)
    min_r = float(cfg["ring_min_axis_px"]) / 2.0
    max_r = float(cfg["ring_max_axis_px"]) / 2.0
    circles = cv2.HoughCircles(blur8, cv2.HOUGH_GRADIENT, dp=1, minDist=min_r / 2.0,
                               param1=_RING_EDGE_HOUGH_CANNY,
                               param2=_RING_EDGE_HOUGH_VOTES,
                               minRadius=int(0.75 * min_r), maxRadius=int(max_r))
    if circles is None:
        return [], "ring_not_found"
    blur = blur8.astype(np.float32)
    height, width = gray.shape[:2]
    passing, first_reason, covered = [], None, []
    for index, (sx, sy, sr) in enumerate(circles[0][:_RING_EDGE_SEEDS]):
        seed = (float(sx), float(sy))
        # A seed inside an already-passing band would converge to the same
        # ring (or inner structure, which _outer_ring_identity ignores).
        if any(_inside_ellipse(seed, ellipse) for ellipse in covered):
            continue
        cx, cy, radius = seed[0], seed[1], float(sr)
        band = None
        for refine in range(_RING_EDGE_REFINES):
            final = refine == _RING_EDGE_REFINES - 1
            band = _band_at_seed(blur, near_green, cx, cy, radius,
                                 float(cfg["ring_max_fit_rms_px"]),
                                 _RING_EDGE_COLUMNS if final else _RING_EDGE_COARSE_COLUMNS,
                                 check_enclosure=final,
                                 contrast_min=float(cfg["ring_edge_contrast_min"]),
                                 min_grad=float(cfg["ring_edge_min_grad"]))
            if band is None:
                break
            (cx, cy), (axis_u, axis_v), _a = band["outer"][0]
            # Centre the next search between the two edges.
            radius = 0.25 * (axis_u + axis_v) * 0.88
        if band is None:
            fit, why = None, "ring_partial"
        else:
            fit, why = _gate_band(band, width, height, origin, cfg)
        if index == 0:
            first_reason = why
        if fit is not None:
            passing.append(fit)
            covered.append(band["inner"][0])
    return passing, first_reason


def _inside_ellipse(point: Tuple[float, float], ellipse) -> bool:
    (cx, cy), (axis_u, axis_v), angle = ellipse
    t = math.radians(angle)
    dx, dy = point[0] - cx, point[1] - cy
    u = dx * math.cos(t) + dy * math.sin(t)
    v = -dx * math.sin(t) + dy * math.cos(t)
    return (u / (axis_u / 2.0)) ** 2 + (v / (axis_v / 2.0)) ** 2 <= 1.0


def _ring_reference(ring: Optional[RingFit], locked: Optional[bool], lock_run: Optional[int],
                    ring_reason: Optional[str] = None) -> Dict[str, Any]:
    """Diagnostics for a silver-ring target. `locked` is None when stateless."""
    return {
        "source": "silver_ring",
        "locked": locked,
        "lock_run": lock_run,
        "ring_reason": ring_reason,
        "ring": None if ring is None else ring.as_dict(),
    }


def _ring_failure(exposure: ExposureReport, reason: str,
                  locked: Optional[bool] = None, lock_run: Optional[int] = None) -> FrameFeatures:
    """No usable ring in this frame: no target, so no spot filter and no offset."""
    return replace(_empty(exposure, reason),
                   reference=_ring_reference(None, locked, lock_run, reason))


def _assemble(exposure: ExposureReport, origin: Tuple[int, int],
              spot_local: Optional[Tuple[float, float]], spot_area: Optional[float],
              spot_reason: Optional[str],
              fits: Dict[float, LineFit],
              fixed_intersection: Optional[Tuple[float, float]] = None,
              reference: Optional[Dict[str, Any]] = None) -> FrameFeatures:
    """Turn one frame's spot and arms into a result, in full-frame coordinates.

    Shared by the stateless measurement and by `FeatureAnalyzer`, so that where
    the arms came from cannot change what a complete measurement means.
    """
    ox, oy = origin
    spot = None if spot_local is None else (spot_local[0] + ox, spot_local[1] + oy)
    intersection_local = intersect_lines(fits) if fixed_intersection is None else None
    intersection = (fixed_intersection if fixed_intersection is not None else
                    (None if intersection_local is None
                     else (intersection_local[0] + ox, intersection_local[1] + oy)))

    cross_a = _cross_error(fits, CROSS_A_ARMS)
    cross_b = _cross_error(fits, CROSS_B_ARMS)

    # Reason precedence: say the most fundamental thing that is missing.
    reason: Optional[str] = None
    if spot is None:
        reason = spot_reason or "no_spot"
    elif fixed_intersection is None and len(fits) < len(NOMINAL_ARM_ANGLES):
        reason = "arms_incomplete"
    elif intersection is None:
        reason = "no_intersection"

    offset = None
    if spot is not None and intersection is not None:
        offset = (spot[0] - intersection[0], spot[1] - intersection[1])

    return FrameFeatures(
        exposure=exposure,
        spot=spot,
        spot_area_px=spot_area,
        intersection=intersection,
        lines=fits,
        cross_a_error_deg=cross_a,
        cross_b_error_deg=cross_b,
        # An offset is only reported alongside a complete measurement; a partial
        # one stays available for diagnostics but `measured` stays False.
        offset_px=offset if reason is None else None,
        measured=reason is None,
        reason=reason,
        reference=reference,
    )


def _fixed_local(fixed: Optional[Any], origin: Tuple[int, int]) -> Optional[Tuple[float, float]]:
    """Full processing-frame fixed centre -> the ROI-local pixels spots use."""
    if fixed is None:
        return None
    return float(fixed[0]) - origin[0], float(fixed[1]) - origin[1]


def _assemble_on_ring(exposure: ExposureReport, gray: np.ndarray, region: np.ndarray,
                      origin: Tuple[int, int], ring: RingFit, cfg: Dict[str, Any],
                      locked: Optional[bool], lock_run: Optional[int]) -> FrameFeatures:
    """Spot against this frame's ring centre: ROI-local for the green-component
    neighbourhood filter, processing-frame for the published target/offset."""
    spot_local, spot_area, spot_reason = measure_spot(
        gray, exposure, cfg, color=region, target_local=_fixed_local(_ring_target(ring), origin))
    return _assemble(exposure, origin, spot_local, spot_area, spot_reason, {},
                     fixed_intersection=_ring_target(ring),
                     reference=_ring_reference(ring, locked, lock_run))


def _measure_on_green_x(exposure: ExposureReport, gray: np.ndarray, region: np.ndarray,
                        origin: Tuple[int, int], cfg: Dict[str, Any]) -> FrameFeatures:
    """Green centroid against the crossing of the X shadow inside it."""
    spot, area, why = measure_spot(gray, exposure, cfg, color=region)
    fits: Dict[float, LineFit] = {}
    scores: Dict[str, float] = {}
    if spot is not None:
        green = green_excess(region)
        spot = green_centroid(green, spot)
        if spot is None:
            why = "no_spot"
        else:
            arms = find_x_arms(green, spot, CROSS_B_ARMS, float(cfg["green_x_min_score"]))
            for nominal, (angle, rho, score) in arms.items():
                fits[nominal] = LineFit(
                    nominal_deg=nominal, angle_deg=angle,
                    error_deg=wrap_angle_error(angle, nominal),
                    rho=rho, theta_deg=angle + 90.0, support_px=0)
                scores[f"{int(nominal)}"] = round(score, 3)
    found = len(fits) == len(CROSS_B_ARMS)
    centre = intersect_lines(fits) if found else None
    reference = {"source": "green_x", "locked": centre is not None, "x_scores": scores}
    if centre is None:
        partial = _assemble(exposure, origin, spot, area, why, fits, reference=reference)
        return replace(partial, intersection=None, offset_px=None, measured=False,
                       reason=partial.reason if spot is None else "x_not_found")
    return _assemble(exposure, origin, spot, area, why, fits,
                     fixed_intersection=(centre[0] + origin[0], centre[1] + origin[1]),
                     reference=reference)


def measure_features(frame: Optional[np.ndarray], cfg: Dict[str, Any]) -> FrameFeatures:
    """Measure every alignment feature available in one frame.

    Stateless by contract: the same frame always produces the same result, and
    repeating an incomplete frame never accumulates into a measurement. The
    temporal counterpart is `FeatureAnalyzer`.
    """
    if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
        return _empty(assess_exposure(None, cfg), "no_frame")

    exposure = assess_exposure(frame, cfg)
    if not exposure.usable:
        return _empty(exposure, _EXPOSURE_REASON.get(exposure.verdict, "exposure_invalid"))

    region, origin = region_of_interest(frame, cfg)
    gray = to_gray(region)
    if resolve_reference_mode(cfg) == "silver_ring":
        # Stateless: this frame's ring, no lock run (that is FeatureAnalyzer's).
        ring, why = measure_ring(gray, region, exposure, origin, cfg)
        if ring is None:
            return _ring_failure(exposure, why)
        return _assemble_on_ring(exposure, gray, region, origin, ring, cfg, None, None)
    if resolve_reference_mode(cfg) == "green_x":
        return _measure_on_green_x(exposure, gray, region, origin, cfg)
    fixed = cfg.get("fixed_intersection_px")
    spot_local, spot_area, spot_reason = measure_spot(
        gray, exposure, cfg, color=region, target_local=_fixed_local(fixed, origin))
    if fixed is not None:
        return _assemble(exposure, origin, spot_local, spot_area, spot_reason, {},
                         fixed_intersection=(float(fixed[0]), float(fixed[1])))
    # The spot is measured first because it is what localises the line search.
    fits = measure_arms(gray, exposure, cfg, spot=spot_local, spot_area_px=spot_area)
    return _assemble(exposure, origin, spot_local, spot_area, spot_reason, fits)


@dataclass(frozen=True)
class ArmEvidence:
    """What one analysed frame contributes to the window.

    Deliberately small: a single-channel mask at processing size plus two
    scalars and the handful of lines that frame could fit on its own. The
    colour frame is not kept - nothing downstream of a measurement needs it,
    and retaining a few of them is how a 5fps loop on a Pi starts to cost
    memory it does not have.
    """
    mask: np.ndarray                  # region-size, single channel, 0 or 255
    spot: Tuple[float, float]         # where the laser was, in region pixels
    fits: Dict[float, LineFit]        # what that frame could fit unaided


class ArmEvidenceWindow:
    """A bounded run of recent frames' local arm masks, unioned on demand.

    Merging at the *mask* level rather than the fit level is the point. A
    stretch of arm the laser lit only briefly can be too short for any one
    frame to fit a line to - too few pixels for the refit, too few votes for
    Hough - while the same stretch combined with the next frame's is not. A
    fit-level merge (`ArmWindow`) can only carry forward arms some frame
    already measured; this can recover an arm that no single frame could.

    Bounded by construction: `arm_history_frames` masks in a `deque` with a
    `maxlen`, so an arm drops out as soon as it leaves the window and a
    measurement can never be propped up by something lit arbitrarily long ago.
    A window of 1 is exactly the per-frame behaviour.

    Pure: no clock, no seed, no frame pixels beyond the masks it is handed.
    """

    def __init__(self, cfg: Dict[str, Any]):
        self.span = int(cfg["arm_history_frames"])
        self._frames: deque = deque(maxlen=self.span)

    def __len__(self) -> int:
        return len(self._frames)

    def clear(self) -> None:
        """Forget everything. Called for anything that says the scene changed."""
        self._frames.clear()

    def observe(self, mask: np.ndarray, spot: Tuple[float, float],
                fits: Optional[Dict[float, LineFit]]) -> None:
        """Record one frame's evidence, oldest falling out once the window is full.

        The mask is copied: the caller's array is a working buffer that later
        stages are free to modify.
        """
        self._frames.append(ArmEvidence(
            mask=np.array(mask, dtype=np.uint8, copy=True),
            spot=(float(spot[0]), float(spot[1])),
            fits=dict(fits or {}),
        ))

    def masks(self) -> Tuple[np.ndarray, ...]:
        return tuple(frame.mask for frame in self._frames)

    def latest(self) -> Optional[ArmEvidence]:
        return self._frames[-1] if self._frames else None

    def union(self) -> Optional[np.ndarray]:
        """Pixelwise maximum of every mask in the window, or None if empty."""
        if not self._frames:
            return None
        merged = self._frames[0].mask.copy()
        for frame in tuple(self._frames)[1:]:
            np.maximum(merged, frame.mask, out=merged)
        return merged


def _angles_disagree(left: Dict[float, LineFit], right: Dict[float, LineFit],
                     max_delta_deg: float) -> bool:
    """True if two frames measured a shared arm at meaningfully different angles.

    Only arms *both* frames fitted for themselves are compared, so this asks
    about the screen rather than about the lighting: an arm one frame could not
    see is not evidence that anything moved.
    """
    for nominal in set(left) & set(right):
        if abs(wrap_angle_error(left[nominal].angle_deg,
                                right[nominal].angle_deg)) > max_delta_deg:
            return True
    return False


class FeatureAnalyzer:
    """The production analysis entry point: one frame in, one measurement out.

    Identical to `measure_features` except for where the *arms* may come from.
    Everything a diagnosis is anchored to is taken from the frame in hand:

      * the exposure verdict, and so whether to measure at all;
      * the spot, its area, and the search disc derived from them;
      * the offset, which is this frame's spot minus the fitted intersection.

    Only arm evidence is allowed to come from recent frames, and only because
    the recorded clip shows that is the one thing a single frame reliably
    lacks: 107 of 107 samples contain a good spot, 66 of them cannot fit four
    arms, and the intersection those that can agree on holds to about a pixel.
    The 米 is not moving; the light on it is.

    The window is emptied - not blended - on anything that says this is a
    different scene: an unusable exposure, a missing frame, a lost source, a
    reset, a frame or ROI of a different shape, no spot at all, a spot that
    jumped further than `arm_history_max_spot_jump_px`, or an arm whose
    measured angle moved more than `arm_history_max_angle_delta_deg` from the
    previous frame's view of the same arm.

    Known limit, stated rather than papered over: an arm that *no* recent frame
    could see cannot be cross-checked against the current one. What bounds the
    exposure to that is the window's length and the clear-on-discontinuity
    gates, not a claim that merged arms are verified individually.
    """

    def __init__(self, cfg: Dict[str, Any]):
        self._cfg = cfg
        self.evidence = ArmEvidenceWindow(cfg)
        self._max_spot_jump_px = float(cfg["arm_history_max_spot_jump_px"])
        self._max_angle_delta_deg = float(cfg["arm_history_max_angle_delta_deg"])
        self._max_residual_px = float(cfg["arm_window_max_residual_px"])
        # Frame size, region shape and ROI origin of the frames in the window.
        # Masks of different shapes cannot be unioned, and an ROI that has moved
        # means the pixels no longer mean the same thing.
        self._geometry: Optional[Tuple[Tuple[int, ...], ...]] = None
        # Silver-ring lock: the previous frame's ring (for continuity only -
        # never published) and how many consecutive continuous frames have
        # been seen, capped at `ring_lock_frames`. Two scalars and one small
        # record; the target itself is always the current frame's ring.
        self._ring_lock_frames = int(cfg.get("ring_lock_frames", 1))
        self._ring_max_step_px = float(cfg.get("ring_max_step_px", 0.0))
        self._ring_previous: Optional[RingFit] = None
        self._ring_run = 0

    def reset(self) -> None:
        """Drop all temporal evidence. The next frame is measured on its own."""
        self.evidence.clear()
        self._geometry = None
        self._ring_previous = None
        self._ring_run = 0

    def _ring_continues(self, ring: RingFit) -> bool:
        """Same ring as last frame: centre, both axes and the sampled boundary
        within one step (`_same_ring`)."""
        previous = self._ring_previous
        if previous is None:
            return False
        return _same_ring(previous, ring, self._ring_max_step_px)

    def _measure_on_ring(self, exposure: ExposureReport, gray: np.ndarray,
                         region: np.ndarray, origin: Tuple[int, int]) -> FrameFeatures:
        """Silver-ring target with a bounded reacquisition lock.

        * No usable ring in this frame: lock dropped, explicit ring_* reason.
        * A ring that does not continue the previous frame's (first sight, or
          a jump/zoom beyond `ring_max_step_px`) starts a new run; until the
          run reaches `ring_lock_frames` the frame is `ring_acquiring` and no
          target is published.
        * Locked: the target is *this* frame's ring centre, so small drift is
          followed immediately and nothing older is ever replayed.
        The spot plays no part in any of it.
        """
        self.evidence.clear()
        ring, why = measure_ring(gray, region, exposure, origin, self._cfg)
        if ring is None:
            self._ring_previous = None
            self._ring_run = 0
            return _ring_failure(exposure, why, locked=False, lock_run=0)
        run = self._ring_run + 1 if self._ring_continues(ring) else 1
        self._ring_run = min(run, self._ring_lock_frames)
        self._ring_previous = ring
        locked = self._ring_run >= self._ring_lock_frames
        features = _assemble_on_ring(exposure, gray, region, origin, ring, self._cfg,
                                     locked, self._ring_run)
        if locked:
            return features
        # Acquiring: the candidate ring and this frame's spot stay visible as
        # diagnostics, but there is no target and so no offset.
        return replace(features, intersection=None, offset_px=None,
                       measured=False, reason="ring_acquiring")

    def measure_source_lost(self) -> FrameFeatures:
        """The source stalled: report exactly that, and keep no arms from before it."""
        self.reset()
        return source_lost_features()

    def measure(self, frame: Optional[np.ndarray]) -> FrameFeatures:
        cfg = self._cfg
        if frame is None or not isinstance(frame, np.ndarray) or frame.size == 0:
            self.reset()
            return _empty(assess_exposure(None, cfg), "no_frame")

        exposure = assess_exposure(frame, cfg)
        if not exposure.usable:
            # Levels this frame could not be measured against are levels the
            # masks in the window were not built at either.
            self.reset()
            return _empty(exposure, _EXPOSURE_REASON.get(exposure.verdict, "exposure_invalid"))

        region, origin = region_of_interest(frame, cfg)
        gray = to_gray(region)
        # Full processing-frame size too: a resolution change can leave the
        # ROI crop shape and origin identical while the pixels mean otherwise.
        geometry = (tuple(frame.shape[:2]), tuple(gray.shape[:2]), tuple(origin))
        if self._geometry != geometry:
            self.evidence.clear()
            # A ring seen through a different region is a new acquisition,
            # even at the same apparent centre.
            self._ring_previous = None
            self._ring_run = 0
            self._geometry = geometry

        if resolve_reference_mode(cfg) == "silver_ring":
            return self._measure_on_ring(exposure, gray, region, origin)
        if resolve_reference_mode(cfg) == "green_x":
            return _measure_on_green_x(exposure, gray, region, origin, cfg)

        fixed = cfg.get("fixed_intersection_px")
        spot_local, spot_area, spot_reason = measure_spot(
            gray, exposure, cfg, color=region, target_local=_fixed_local(fixed, origin))
        if fixed is not None:
            self.evidence.clear()
            return _assemble(exposure, origin, spot_local, spot_area, spot_reason, {},
                             fixed_intersection=(float(fixed[0]), float(fixed[1])))
        search = local_arm_search(gray, spot_local, spot_area, cfg)
        if search is None:
            # No localised search: either there is no spot to centre one on, or
            # the neighbourhood holds no dark ridge. Either way there is nothing
            # current for history to be anchored to, so it goes.
            self.evidence.clear()
            fits = measure_arms(gray, exposure, cfg, spot=spot_local, spot_area_px=spot_area)
            return _assemble(exposure, origin, spot_local, spot_area, spot_reason, fits)

        current = _fit_arms_in_mask(search.mask, search.votes, search.spot, cfg)

        previous = self.evidence.latest()
        if previous is not None and (
                math.dist(search.spot, previous.spot) > self._max_spot_jump_px
                or _angles_disagree(current, previous.fits, self._max_angle_delta_deg)):
            self.evidence.clear()
        self.evidence.observe(search.mask, search.spot, current)

        fits = current
        if len(current) < len(NOMINAL_ARM_ANGLES) and len(self.evidence) > 1:
            merged = _fit_arms_in_mask(self.evidence.union(), search.votes, search.spot, cfg)
            if self._accepts(merged, current):
                fits = merged
        return _assemble(exposure, origin, spot_local, spot_area, spot_reason, fits)

    def _accepts(self, merged: Dict[float, LineFit], current: Dict[float, LineFit]) -> bool:
        """Whether a merged arm set may stand in for what this frame fitted alone.

        Four conditions, all of them refusals rather than adjustments:

        * it has to actually add an arm, or there is no reason to prefer it;
        * every cross it reports an angle for must be **anchored to now**: the
          current frame has to have fitted at least one arm of that cross
          itself. Without this, a window spanning a rotation can complete a
          cross entirely out of arms from before it and report that cross's
          old angle as the current one - measured, four arms, and wrong. Cross
          A and cross B rotate independently, so each needs its own anchor;
        * it may not contradict the current frame - every arm this frame fitted
          for itself must still be where this frame put it, which is what the
          anchor above makes a real check rather than a vacuous one;
        * the merged arms must meet at one point, which is what the screen
          contract says a 米 is. Arms from two screen positions do not, and are
          refused instead of being averaged into a cross that never existed.
        """
        if len(merged) <= len(current):
            return False
        for cross in (CROSS_A_ARMS, CROSS_B_ARMS):
            if any(arm in merged for arm in cross) and not any(arm in current for arm in cross):
                return False
        if _angles_disagree(merged, current, self._max_angle_delta_deg):
            return False
        scored = _crossing(merged.values())
        return scored is not None and scored[1] <= self._max_residual_px


class ArmWindow:
    """A bounded run of recent frames' arm fits, merged into one set of arms.

    The laser lights only part of the 米 at a time, so which arms a single
    frame can show depends on where the spot happens to be. On the recorded
    clip that is the whole of what stops a measurement: the cross itself does
    not move - every frame agrees on where it is to about a pixel - while the
    horizontal arm is legible in well under half of them.

    This merges what the last `arm_window_frames` frames saw. Two properties
    keep that from becoming a way of reporting things the camera is not
    currently showing:

    * It is **bounded**. An arm drops out as soon as it leaves the window, so a
      measurement cannot be propped up by something seen arbitrarily long ago.
      A window of 1 is exactly the per-frame behaviour.
    * It **refuses rather than averages**. The merged arms must still agree on
      a single crossing point, which is what the screen contract says a 米 is.
      Arms from a screen that has moved mid-window do not agree, and are
      dropped instead of being blended into a cross that was never there.

    Pure: no clock, no seed, no frame pixels - only the fits it is given, in
    the order it is given them.
    """

    def __init__(self, cfg: Dict[str, Any]):
        self.span = int(cfg["arm_window_frames"])
        self.max_residual_px = float(cfg["arm_window_max_residual_px"])
        self._frames: deque = deque(maxlen=self.span)

    def observe(self, fits: Dict[float, LineFit]) -> None:
        """Record one frame's arms, oldest falling out once the window is full."""
        self._frames.append(dict(fits or {}))

    def merged(self) -> Dict[float, LineFit]:
        """One line per arm seen anywhere in the window, or {} if they disagree."""
        seen: Dict[float, list] = {}
        for frame in self._frames:
            for nominal, fit in frame.items():
                seen.setdefault(nominal, []).append(fit)
        if not seen:
            return {}

        merged = {nominal: _median_line(nominal, fits) for nominal, fits in seen.items()}
        scored = _crossing(merged.values())
        if scored is not None and scored[1] > self.max_residual_px:
            # These arms cannot be one glyph. Say nothing rather than invent a
            # cross by averaging two screen positions together.
            return {}
        return dict(sorted(merged.items()))


def _median_line(nominal: float, fits: list) -> LineFit:
    """The representative line for one arm across several observations.

    Every observation is of the same physical arm, so a median - not a mean -
    is what shrugs off the odd frame in which the fit caught a reflection.
    """
    if len(fits) == 1:
        return fits[0]
    # Bring every observation into one angular branch before averaging, or a
    # near-horizontal arm reported at 179 and at 1 degree would median to 90.
    reference = math.radians(fits[0].theta_deg)
    thetas = []
    rhos = []
    for fit in fits:
        theta, rho = _canonical(math.radians(fit.theta_deg), fit.rho, reference)
        thetas.append(theta)
        rhos.append(rho)
    theta = float(np.median(thetas))
    rho = float(np.median(rhos))
    orientation = (math.degrees(theta) + 90.0) % 180.0
    return LineFit(
        nominal_deg=float(nominal),
        angle_deg=orientation,
        error_deg=wrap_angle_error(orientation, nominal),
        rho=rho,
        theta_deg=math.degrees(theta),
        # What the best single view of this arm rested on, not the sum over
        # frames: the latter would read as more evidence than one frame holds.
        support_px=max(fit.support_px for fit in fits),
    )
