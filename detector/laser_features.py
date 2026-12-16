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

import itertools
import math
from collections import deque
from dataclasses import dataclass
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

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


def measure_spot(gray: np.ndarray, exposure: ExposureReport,
                 cfg: Dict[str, Any], color: Optional[np.ndarray] = None,
                 target_local: Optional[Tuple[float, float]] = None
                 ) -> Tuple[Optional[Tuple[float, float]], Optional[float], Optional[str]]:
    """Weighted centre of the valid laser component, or why there is none.

    `target_local` is the fixed 米 centre in the same ROI-local pixels as
    `gray`/`color`; in green_excess mode it limits which components are unioned.
    """
    mode = cfg.get("spot_color_mode", "luminance")
    if mode == "green_excess":
        if color is None or color.ndim != 3 or color.shape[2] < 3:
            return None, None, "no_spot"
        b = color[:, :, 0].astype(np.float32)
        g = color[:, :, 1].astype(np.float32)
        r = color[:, :, 2].astype(np.float32)
        score = g - np.maximum(r, b)
        threshold = float(cfg["spot_green_excess_min"])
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
    # Weight by how far above the selected cut each pixel is. In green-excess
    # mode a neutral gray receiver contributes zero regardless of luminance.
    weights = score[ys, xs].astype(np.float64) - threshold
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


def _assemble(exposure: ExposureReport, origin: Tuple[int, int],
              spot_local: Optional[Tuple[float, float]], spot_area: Optional[float],
              spot_reason: Optional[str],
              fits: Dict[float, LineFit],
              fixed_intersection: Optional[Tuple[float, float]] = None) -> FrameFeatures:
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
    )


def _fixed_local(fixed: Optional[Any], origin: Tuple[int, int]) -> Optional[Tuple[float, float]]:
    """Full processing-frame fixed centre -> the ROI-local pixels spots use."""
    if fixed is None:
        return None
    return float(fixed[0]) - origin[0], float(fixed[1]) - origin[1]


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
        # Region shape and ROI origin of the frames currently in the window.
        # Masks of different shapes cannot be unioned, and an ROI that has moved
        # means the pixels no longer mean the same thing.
        self._geometry: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None

    def reset(self) -> None:
        """Drop all temporal evidence. The next frame is measured on its own."""
        self.evidence.clear()
        self._geometry = None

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
        geometry = (tuple(gray.shape[:2]), tuple(origin))
        if self._geometry != geometry:
            self.evidence.clear()
            self._geometry = geometry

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
