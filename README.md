# pi5-laser-spot — IR-Catcher alignment PoC

**This is a simulated-screen PoC.** A Pi drives a screen that *plays the part of*
the IR-Catcher optical target; a camera watches that screen; the detector reads
the camera frames and diagnoses the alignment. No real laser, no real mirror and
no real IR hardware is involved anywhere in this repository.

| Piece | What it is | Where |
| --- | --- | --- |
| Stage page | Full-screen target: one bright spot plus the 米 crosses | `web/` served on `127.0.0.1:8090` |
| Kiosk | Chromium on the existing Wayland session, HDMI-A-1 | `systemd/laser-simulator-kiosk.service` |
| Detector | Subscribes `rtsp://127.0.0.1:8554/cam`, diagnoses, publishes `/laser`, serves a read-only API | `detector/`, API on `0.0.0.0:8091` |

## Screen contract

A bright circular spot, a dark upright cross **A** (arms nominally 0° and 90°)
and a dark diagonal cross **B** (arms nominally 45° and 135°), sharing one
intersection, together looking like the glyph 米.

| Factor | Simulated effect | Reported as |
| --- | --- | --- |
| Deflection mirror A | moves the spot **horizontally** only | 偏轉鏡 A：向左 / 向右 |
| Deflection mirror B | moves the spot **vertically** only | 偏轉鏡 B：向上 / 向下 |
| Calibration cross A | rotates the 0/90 arms | 校正十字 A：順時針 / 逆時針 |
| Calibration cross B | rotates the 45/135 arms | 校正十字 B：順時針 / 逆時針 |

> **A = x and B = y is the simulator's contract, not a hardware claim.** On real
> equipment nothing guarantees that one knob moves exactly one axis, nor which
> way a knob turns for a given correction. The directions printed on the frame
> name the correction to apply *to the image* — which way the spot must move, or
> which way the cross must be rotated. Re-deriving that mapping against real
> optics is a separate calibration job that this repository does not do.

### Operator tests: removable plus and manual knobs

The upright plus can be hidden for 2 s (it comes back by itself; the X stays),
and four virtual mirror knobs can move the spot. Both are driven from a control
page in the operator's own browser, never from the kiosk screen:

```bash
ssh -t -L 8092:127.0.0.1:8092 pi5 python3 /opt/pi5-laser-spot/bin/sim_control_server.py
# then open http://127.0.0.1:8092/ ; Ctrl-C ends the session
```

- The server is loopback only, started by hand, and not a service. Without it
  the kiosk shows the stock 10 s drift. If it stops during a session, the kiosk
  returns to that drift and restores the plus after about 5 s.
- Turning a knob pauses the drift; reset resumes it on its original timeline.
  Step and limit are in `web/scenario.js`. Knob directions are the PoC mapping
  and have not been verified on real mirrors.
- Random removal is **off** by default. Switch it on from the control page, or
  with `?crossAuto=1` (`crossAutoMin`, `crossAutoMax` in ms, `crossSeed`).
- The server prints commands and removed/restored events with UTC time. Use
  them to score recordings, never as detector input.

## How the detection works

Pixels only. The detector never reads `web/motion.js`, a seed, a query string,
a timestamp or any simulator state — it is given frames and nothing else.

1. **Relative exposure.** Background, bright and dark levels come from the
   frame's own percentiles; the spot/arm cut levels are fractions between them.
   There is no fixed absolute threshold, so a change of camera gain does not
   break detection. Verdict: 曝光不足 / 正常 / 過曝 / invalid.
2. **Spot.** Relative bright mask → largest component → area bound →
   intensity-weighted centroid.
3. **Arms.** Relative dark mask → `cv2.HoughLines` for a coarse line per nominal
   angle → iterated total-least-squares refit on the mask pixels in a narrow
   band around it. The refit is what gets the angle accurate enough to judge a
   2.5° tolerance; raw Hough quantisation alone is biased by a few degrees.
4. **Intersection.** Least-squares common crossing point of the four arms.
5. **Diagnosis.** Offset (corrected against `offset_reference_px`, below) and
   per-cross rotation against the configured tolerances, then a stability gate.

Classical CPU OpenCV throughout. No ML, no YOLO, no accelerator.

## Status reporting

| Status | Meaning |
| --- | --- |
| 已對準 | every factor inside tolerance for `stable_frames` consecutive measurements |
| 調整中 | inside tolerance, but the streak has not been held yet |
| 請調整 | at least one factor out of tolerance; each is listed with part and direction |
| 無法判定 | the features needed were not measurable |

Several factors can be reported at once. **無法判定 is not a failure mode to be
avoided** — it is the correct answer whenever the frame does not support a
diagnosis, and the service refuses to guess rather than report a false 已對準.
That includes a badly exposed frame, a missing spot, fewer than four visible
arms, a stalled RTSP source, and a measurement that has gone stale.

> A single frame of *real* equipment — photographed off-axis, through glass,
> with the spot blown out over the crossing — may well be unrecognisable to this
> detector. The required behaviour in that case is to refuse (無法判定) and say
> why in `diagnostics.reason`, never to produce a confident-looking number.
> Apparent arm angles under perspective are not the true cross angles; judging
> real optics would need a homography this PoC does not compute.

## Overlay / font prerequisite

`cv2.putText` has no CJK glyphs, so the Chinese text is rasterised by Pillow
with a real font and alpha-blended by OpenCV. Each fixed string is rendered once
into a cached sprite; fonts are opened once per process.

* `overlay_font_path` — absolute path to a CJK font. `null` probes the known
  system paths. Shipped value is the Pi's
  `/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf`
  (package `fonts-droid-fallback`).
* `overlay_font_required` — `true` (shipped) makes a missing or non-CJK font a
  **start-up failure**. Set it to `false` only to accept the explicit English
  fallback (`PLEASE ADJUST`, `MIRROR A: LEFT …`).

A font that exists but has no CJK glyphs (DejaVu, Liberation) is detected and
rejected; the overlay never draws tofu boxes.

## Low-load profile

Processing and output are fixed at **640×360 @ 10 fps**, while the four-factor
measurement runs at **`analysis_fps` = 5 fps**. Frames between measurements are
still annotated with the most recent diagnosis — and because freshness is
recomputed at read time, a reused diagnosis that ages past `stale_ms` stops
being presented at all. The publisher queue is bounded (2 frames) and drops
rather than growing. No per-frame subprocess, no per-frame font load.

### Realtime-first arm history

The laser lights only part of the 米 at a time, so a single analysed frame often
cannot fit all four arms. `arm_history_frames` is how many recent frames' arm
**masks** may be unioned to recover them. It is the one knob that trades image
freshness for arm coverage, and the window may reach back

```
(arm_history_frames - 1) / analysis_fps
```

seconds. **Shipped value is 2**, i.e. a 0.2 s span at `analysis_fps` = 5.

Measured on `evidence/optical-alignment-screen-20261201/two-cycles-cam.mp4`
(107 samples at 5 fps):

| `arm_history_frames` | measured samples | oldest arm evidence |
| --- | --- | --- |
| 2 (shipped) | 50/107 | 0.2 s |
| 4 | 54/107 | 0.6 s |

Four extra measured samples for three times the staleness is the wrong trade
here: image immediacy is the stated priority, recognition rate second. **Those
two counts describe this clip's lighting only** — they are not a general
detector performance figure, and nothing about them should be read as a hit
rate for a different scene, camera or aiming pattern. The current frame always
supplies the spot, the exposure and the offset; history only ever adds arm
evidence, and it is cleared outright on anything that says the scene changed.

## Camera-space offset reference

On a fixed camera the raw `spot − intersection` offset never reaches zero. On
the recorded clip the arm intersection holds at about **(205, 214)** processing
pixels while the raw offset dwells at a near-constant value even through
repeated low-angle aiming. That constant is perspective plus the halo's
centroid bias — not a misaligned mirror — so a raw-offset tolerance could never
be satisfied on this rig.

`offset_reference_px` is that constant, and the diagnosis measures against it:

```
corrected = raw (spot − intersection) − offset_reference_px
```

* Shipped value: `[0.0, 0.0]` — the shipped `silver_ring` target is defined as
  the ring centre itself (see below). The legacy fixed-米 profile's measured
  value is `[0.308, -1.703]`. Default: `[0.0, 0.0]`, meaning no reference.
* `offset_tolerance_px` stays **6.0**. The reference is the fix; widening the
  tolerance to absorb a known constant bias would be the dishonest one.
* **How to obtain it:** take the *median* raw offset over frames the rig is
  **known-aligned** in, read off `raw_offset_px` in `samples.jsonl` or
  `/api/laser/latest`. A median, not a mean, so one bad frame cannot move it.
* **It is valid only for the present fixed camera and screen.** It encodes one
  camera position, one lens, one perspective. Move, refocus or re-mount the
  camera, or change the screen geometry, and the old reference is simply wrong:
  it must be **re-measured** from fresh known-aligned frames. There is no code
  path that detects that for you.

### Target reference modes (`reference_mode`)

| mode | Mirror A/B target (`intersection_pixel`, legacy name) |
| --- | --- |
| `generic_arms` | per-frame Hough/TLS intersection of the four arms |
| `fixed_intersection` | legacy calibrated `fixed_intersection_px` |
| `silver_ring` (**shipped**) | centre of the OUTER silver-ring ellipse, measured from each current frame |

`null` infers the pre-mode behaviour (`fixed_intersection` if a fixed point is
set, else `generic_arms`). `silver_ring` requires `green_excess` and a null
`fixed_intersection_px`.

**Silver ring.** Three gray cuts per frame, `dark + r × (bright − dark)` for
r = `ring_rel_threshold` (0.24) and each of `ring_extra_rel_thresholds`
(shipped `[0.30, 0.36]`). At each cut, accepted green is removed from the
bright mask (see *Green and the ring* below), and EVERY external contour at
least as large as the smallest admissible ring (a circle at
`ring_min_axis_px` × `ring_min_coverage`) is fitted with `cv2.fitEllipse`,
with contour points on the ROI edge or within 3 px of removed green left out.
Every such contour runs the same gates (all fail closed with an explicit
reason): centre in ROI / edge coverage / in-ROI fraction ≥
`ring_min_coverage` (`ring_partial`), axes within [`ring_min_axis_px`,
`ring_max_axis_px`] and ratio ≥ `ring_min_axis_ratio` (`ring_implausible`),
RMS ≤ `ring_max_fit_rms_px` (`ring_poor_fit`), and the outer-edge test
(`ring_not_outer`). That test casts 72 rays from the fit centre through the
fitted edge and samples each every 1 px from 4 px (past the edge blur) to
max(12, 0.5 × ρ) px beyond the edge, ρ being that ray's centre-to-edge length
(so 9 to ~77 samples per ray; a ray with fewer than 9 is never positive). A ray is
positive dark-exterior evidence only if EVERY one of its samples is inside the
ROI, not green, and strictly below the BASE (0.24) cut; a sample equal to the
cut is not dark. The fit is accepted only with at least 36 positive rays out
of the fixed 72. Green, off-ROI and bright samples can only remove positive
rays, never add them, so too little evidence fails closed. An outer ring is
where the bright target ends. A receiver face that a higher cut isolates has
ring outside it: right against it, or past a dark groove, within the far band.
Recorded passing fits read at least 40 positive rays (re-aimed: the haze
sectors take the rest), 60 (moved) and 54 (00:55Z: the ROI top clips some
bands); the near band alone (4–12 px) read 46 / 72 / 72. A 0.80-scale face
8 px off-centre with a 15 px dark groove reads 0 (the near band alone read 72).
The base reason starts as `ring_not_found`, which is kept if the 0.24 cut
has no contour of admissible size; otherwise it is the reason of that cut's
largest contour. It is reported if nothing passes at any cut.

*One outer ring.* All passing fits, from all cuts and all contours, must be
one ring. The largest defines it. Another fit is the same ring if its centre,
each axis and its sampled boundary are within `ring_max_step_px` (3 px) of it
(the boundary check carries orientation); a fit inside it (to within
`ring_max_fit_rms_px`, 2.5 px) is inner structure — a face, or a cut that has
entered the shaded ring — and is not used; any other fit (a competing ellipse
at another cut OR at the same cut) fails the frame closed as
`ring_ambiguous`. Of the same-ring fits the lowest-RMS one is the target. Why
several cuts: in the re-aimed IMX708 Wide view
(`/tmp/pi5-current-webrtc-calibration/imx708-reaimed/cam.mp4`) haze on the
monitor glass reads gray 61–70 and touches the ring, so at 0.24 (gray 60)
ring + haze are one contour (99/99 `ring_implausible`); the 00:55Z view enters
its shaded ring above ~0.34, so no single cut serves every view. If the true
outer ring is hidden (merged with haze at 0.24 and below the higher cuts), a
face the higher cuts isolate is refused when its ring shows within the far
band in more than 36 of the 72 rays; then the frame fails closed. Limits of
that evidence: a face whose enclosing ring lies beyond 0.5 × ρ in at least 36
directions (a face smaller than ~0.67 of its ring), or whose ring is no
brighter than the base cut there, is not distinguishable from an outer ring
by these pixels. If, in such a case, the true outer ring also passes, the
face is inner structure and ignored; if it does not, the face could be taken.
The tests cover the 0.80-scale, 8 px, 15 px-groove case, not every geometry.

*Lock.* The production `FeatureAnalyzer` needs `ring_lock_frames` (3)
consecutive rings that move ≤ `ring_max_step_px` (3 px: centre, each axis
and the sampled boundary, the same rule as *One outer ring*) before publishing a target (`ring_acquiring` until then). A missing or
implausible ring, an exposure/source loss, a reset, or any change of the
full processing-frame size, the ROI region shape or its origin drops the lock
(restarting acquisition even at an unchanged apparent centre); a jump restarts acquisition; the target
is always the current frame's ring — nothing older is replayed. In
`silver_ring` mode `ring_max_step_px` must be below `offset_tolerance_px`
(legacy modes are not constrained by it); that bounds one absorbed step, it
does not stop a step from flipping a finding whose offset already sits near
the tolerance edge. Confidence = 0.95 × ring quality.

**Washed-out spot (`spot_green_grow_min`).** Default null = off: extent and
evidence are both `spot_green_excess_min` (40), exactly as before. Shipped
25: the spot's extent is the cleaned (`morph_open`/`morph_close`) mask of
green excess ≥ 25, keeping only connected components that contain at least
one *raw* pixel ≥ 40 (the seed), then only components reaching within
`fixed_spot_neighbourhood_radius_px` of the ring centre. A component with no
≥ 40 pixel is never used; faint green connected to a seeded component
(directly, or bridged by `morph_close`) is part of it, in full. Centroid
weight per pixel = max(excess − 25, 0), so pixels `morph_close` added below
25 count toward the area but carry no weight. Reason: on the re-aimed view
the return on the overexposed face peaks at excess 43–48; at 40 plus
`morph_open` only 0–8 px survive.

**Green and the ring.** The ring's green mask is every raw pixel ≥ 40, plus
(with the grow cut) every seeded ≥ 25 component — a superset of any spot
extent the spot measurement can accept. It is removed from the bright mask at
every cut, its 3 px dilation (computed once per frame) drops nearby contour
points, and a ray with any green sample is not positive in the outer-edge
test (the 72-ray denominator does not shrink). So green never ADDS support to
the ring or positive exterior evidence; removing support can still shift a
fitted centre slightly (tests bound it at ≤ 0.3 px for returns on and near
the edge), and green also enters the exposure percentiles that set the cuts.

`diagnostics.reference_mode` / `diagnostics.reference` (source, lock, ring
fit) are published; the v2 top-level contract is unchanged.

Recording replays, shipped config, `bin/offline_smoke.py --sample-fps 5`
(every 6th frame); detector decisions without ground truth, camera pixels
only, not a physical calibration:

| clip | measured | not measured | cut used (gray) | target x × y (px) |
| --- | --- | --- | --- | --- |
| 00:55Z (`cam-20261216T005551Z.mp4`) | 198/200 | 2 `ring_acquiring` | 0.24 on all (55.7/55.9) | 293.966–293.994 × 274.849–274.883 |
| moved (`pi5-dynamic-ring-current-view.mp4`) | 96/98 | 2 `ring_acquiring` | 0.24 on 94 (61.2), 0.30 on 4 (76.5) | 348.007–348.095 × 361.577–361.614 |
| re-aimed (`imx708-reaimed/cam.mp4`) | 83/99 | 2 `ring_acquiring`, 9 `spot_area_out_of_bounds`, 5 `no_spot` | 0.36 on all (90.0/90.4) | 326.276–326.325 × 350.225–350.294 |

All three lock from sample 2 and never drop the lock afterwards; findings are
only mirror A / mirror B. 00:55Z, all 1197 frames stateless: 0 ring failures,
centre range 0.031 × 0.041 px, axes ≈ 250.7 × 265.7, RMS 0.785–0.805 px,
quality ≈ 0.68. Its 65 aligned samples read a median (−4.2, −1.4) px against
the ring centre — the ring centre sits ~4.5 px right of the 米 centre in that
view. Versus `spot_green_grow_min` null on the same code and samples, the
moved view's spot centroid moves by a median 6.13 px (p95 8.50) and 20 of its
decisions change, mostly by dropping mirror B as the y offset shrinks; 53
shipped moved-view samples have an offset component within 1.5 px of the
6 px tolerance. No ground truth exists to say which centroid is correct.

### Legacy fixed-米 calibration (camera re-aimed 2026-12-16)

The legacy `fixed_intersection` profile is the formal fixed-米 receiver:
`spot_color_mode` = `green_excess` (G − max(R, B) ≥ 40, so the large
matte-gray receiver can never be selected as the spot by luminance),
`fixed_intersection_px` set, and `adjustable_crosses` = `false`, so the only
findings are mirror A / mirror B. It is no longer the shipped profile.

Evidence: `/cam` recorded over RTSP/TCP,
`/tmp/pi5-current-webrtc-calibration/cam-20261216T005551Z.mp4`
(sha256 `8a6287b26eaf7088249d4278e9d42bb31bc8f9c65780fa1a1c0c9ae8a452b7ec`,
1280×720, 39.9 s), measured in the production 640×640 letterbox.

* `fixed_intersection_px` = `[289.51, 274.793]`: the 米 separator
  intersection fitted directly in every aligned-dwell frame (σ ≤ 0.041 px over
  177 frames in five dwell windows). The silver-ring outer ellipse centre
  (294.003, 274.879) sits 4.5 px to its right — perspective tilt plus ring
  glare — so it is a cross-check only.
* `offset_reference_px` = `[0.308, -1.703]`: component-wise median of 25
  dwell samples (5 per window, 5 windows) of the `green_excess` spot − fixed
  intersection.
* `roi` = `[25, 140, 405, 320]`: same x span and bottom as before, top raised
  to the first camera row so it contains every green pixel of the recording
  (x 238–342, y 240–313); the old top edge at y = 245 clipped the glow.
* The fixed separators cut the glow into up to eight petals, so in
  `green_excess` mode the spot is the union of all green components, not the
  largest one (which hopped between petals by ~30 px within one dwell).

The previous view's values (`[309.5, 268.5]`, `[-3.599, -2.640]`) are retired.
Any further camera movement means these must be re-measured the same way.

This is **not** a physical calibration. Both components are camera pixels; no
millimetre, no homography, no knob mapping is involved or implied. Accordingly
each annotated frame carries `CAMERA-REFERENCE PX ONLY` when a non-zero
reference is configured, and `UNCALIBRATED PX ONLY` when it is not.

### Historical arm-fitting dwell (retired; not the shipped fixed-米 profile)

The following three observations came from an earlier 8 mm catcher analysis
that still fitted runtime arms. They are retained as failure-analysis evidence,
not as the active calibration shipped in `config/detector.json`:

| observation | raw offset px | arm 0 | arm 45 | arm 90 | arm 135 |
| --- | --- | --- | --- | --- | --- |
| t = 5.8 s | (12.643, -3.626) | 16.276° | 39.342° | 90.579° | 134.274° |
| t = 15.8 s | (12.624, -3.644) | 16.081° | 39.240° | 90.579° | 134.237° |
| t = 25.8 s | (12.618, -3.620) | 15.749° | 39.240° | 90.579° | 134.274° |
| **component-wise median (historical)** | **(12.624, -3.626)** | **16.081°** | **39.240°** | **90.579°** | **134.274°** |

The 15.8 s → 25.8 s pair is ten seconds apart and differs by **0.025 px** of
offset and **0.369°** summed over all four arms. Each cycle runs a *different*
drift plan, so the same reading turning up in all three is what makes this a
repeated aligned state rather than one trajectory being sampled twice. That
repeat is the whole argument for medianing the three together; it names no
mechanism and attributes the dwell to no single cause.

These are still camera pixels and camera angles of one camera position:
`CAMERA-REFERENCE PX ONLY`.

> These values belong to a retired runtime-arm analysis of the **8 mm catcher**.
> The legacy fixed-米 profile instead uses `fixed_intersection_px =
> [289.51, 274.793]`, `offset_reference_px = [0.308, -1.703]`, nominal arm
> references, and `adjustable_crosses = false`; the shipped profile is now
> `silver_ring` with `offset_reference_px = [0.0, 0.0]`.

## Historical camera-space arm angle analysis

The same problem one level up: under perspective the four arms are **not seen**
at 0/45/90/135. The per-slot *median* camera angle over the live-camera dwell
above is

| slot | reference angle | range over the three observations | raw error vs nominal |
| --- | --- | --- | --- |
| 0 | **16.081°** | 15.749–16.276 | +16.081° |
| 45 | **39.240°** | 39.240–39.342 | −5.760° |
| 90 | **90.579°** | 90.579–90.579 | +0.579° |
| 135 | **134.274°** | 134.237–134.274 | −0.726° |

Read against the nominal those errors are *opposed* inside a rigid pair: cross
A's two arms sit 15.50° apart here. The confidence's agreement term reads a
disagreement between two rigid arms as measurement error, so it collapses —
while the *mean* of each pair averages towards zero and stays inside tolerance,
raising no finding at all. On the earlier clip-dwell angles
(`[177.7755, 40.370, 96.216, 137.625]`, cross A 8.44° apart and cross B 7.26°)
that combination documented the prior detector failure; it was **not** evidence
that the camera or rig moved. It drove the confidence to exactly **0.00** and still let the
status climb, which is how the deployed overlay came to burn in
**`已對準 conf=0.00`**: the strongest claim available, on a frame that supported
none.

For a generic adjustable-cross profile, `arm_reference_angles_deg` can hold four
camera angles in nominal-slot order `[0, 45, 90, 135]`, and both findings and
confidence then measure against it:

```
corrected arm error = measured angle − arm_reference_angles_deg[slot]
cross error         = mean of its two arms' corrected errors
```

* The values `[16.081, 39.240, 90.579, 134.274]` are historical measurements
  from the retired runtime-arm analysis above; they are **not shipped**.
* The shipped `silver_ring` profile (like the legacy fixed-米 one) ships `[0.0, 45.0, 90.0, 135.0]`, the nominal
  identity, because `adjustable_crosses = false` and operators are asked to
  adjust only mirror A / mirror B.
* `angle_tolerance_deg` **stays 2.5** and the confidence formula is unchanged.
  The reference is the fix; widening the tolerance, or dropping the agreement
  term that caught the problem, would be the dishonest ones.
* Every value is normalised to `[0, 180)` on load — an orientation is mod 180,
  because a line has no head or tail. Four finite numbers are required; a
  wrong length, a non-number or a NaN is refused at start-up.
* **How to obtain them:** the *median* measured `arms[slot].angle_deg` per slot
  over frames the rig is **known-aligned** in — read off `samples.jsonl` or
  `/api/laser/latest`. A median, not a mean, so one bad frame cannot move it.
* These are pixel/camera angles, **not a physical angle** and not a cross
  orientation in the world. They encode one camera position, one lens, one
  perspective. Move, refocus or re-mount the camera, or change the screen
  geometry, and they must be **re-measured** from fresh known-aligned frames.
  No code path detects that for you.

The raw measurement is never overwritten: `arms[slot].angle_deg` stays the raw
image fit and `arms[slot].error_deg` stays its raw distance from the nominal.
Only `cross_a_angle_error_deg` / `cross_b_angle_error_deg` are corrected, and
`diagnostics.arm_reference_angles_deg` names what corrected them. The overlay
shows the same thing in its `aref=` line, under the same
`CAMERA-REFERENCE PX ONLY` banner — which a non-nominal angle reference earns
on its own, just as a non-zero offset reference does.

### Confidence floor

`min_alignment_confidence` (shipped **0.20**, validated `0.0 … 0.95`) is the
backstop for the failure above, not the fix for it. With **no findings** but a
confidence below the floor, the status is 無法判定 with reason
`low_confidence`, the stability streak is reset to 0, and 調整中 / 已對準 are
unreachable. "Every factor inside tolerance" is not evidence in favour of a
measurement whose own arms contradict each other.

* The refused confidence and the measurement behind it are still published —
  the frame is refused, not hidden.
* A frame that *is* out of tolerance still reports 請調整 with its findings
  whatever its confidence: a correction to apply is actionable either way.
* `0.0` disables the floor explicitly. The upper bound is the confidence cap
  itself, since a floor above it could never be met by anything.

## API

```
GET /healthz
GET /api/laser/latest
GET /api/laser/frame.jpg?seq=N
GET /quest
GET /quest/
```

Read-only; `POST`/`PUT`/`DELETE`/`PATCH` return 405. A JPEG is served only when
`seq` equals the currently stored seq — otherwise 409, never a different frame.
Results older than `stale_ms` (1000) report `stale: true` and `valid: false`,
and their operator-facing status reverts to 追蹤中.

`cross_detection` reports whether the removable plus is installed
(`installed` / `removed` / `undetermined`), independently of `status`; it is
`null` when the feature is disabled. See `docs/DETECTOR_TUNING.md` section 4.5.

`knob_guidance` lists the suggested mirror-knob turn, or `[]` when none can be
trusted. The mapping is the simulator's and is published with
`mapping_verified: false`. The `mockup` profile holds the screw directions
measured on the mockup, which are the reverse of the simulator's (section 4.6).

### Quest 3 大字操作面板

在 Quest Browser 開啟：

```text
http://<pi-address>:8091/quest/
```

面板每 200 ms 輪詢同源的 `/api/laser/latest`。操作指令只接受新的
`seq`；任何 `stale: true`、`valid: false`、`age_ms > 1000` 或網路逾時都會
立即清除舊方向（包含旋鈕指引與十字狀態）。操作員模式顯示大字狀態與最多四項調整方向；工程資訊可展開
`seq`、age、confidence、corrected offset 與兩組 cross angle。頁面是唯讀的，
不提供硬體控制 route，也不改變 JSON contract。

Contract v2 is alignment-shaped: `status`, `status_text`, `findings[]`,
`offset_px`, `cross_a_angle_error_deg`, `cross_b_angle_error_deg`, `arms`,
`exposure`. **Anything not measured is `null`, never `0.0`**, and `confidence`
is `null` unless something was actually measured. `valid` means "this is a
current, complete measurement" — it does not mean aligned.

The offset is published three ways at once, so a corrected number never stands
on its own: `raw_offset_px` as the pixels gave it, `offset_reference_px` as the
camera-space constant it was measured against, and `corrected_offset_px` as
what `findings[]` describe. `offset_px` keeps its original meaning — the raw
measurement. All of them are `null` together when nothing was measured or the
result has gone stale. The same three fields appear in the overlay's
`raw / ref / corr` line and in the offline smoke `samples.jsonl`.

The cross rotations work the same way. `cross_a_angle_error_deg` /
`cross_b_angle_error_deg` are corrected against the camera-space angle
reference — the numbers `findings[]` describe — while `arms[slot].angle_deg`
and `arms[slot].error_deg` stay raw against the nominal, and
`diagnostics.arm_reference_angles_deg` echoes the reference itself. Adding the
reference under `diagnostics` rather than to the top-level fields keeps the
published contract at **v2**: no key was renamed, removed or re-typed.

`target_mm`, `offset_mm` and `calibration_id` are always `null`. There is no
code path that fills them. Every coordinate is a camera pixel, and each
annotated frame carries `CAMERA-REFERENCE PX ONLY` or `UNCALIBRATED PX ONLY`
depending on whether a reference is configured.

## What this does not prove

Nothing here demonstrates millimetre accuracy, a homography, knob turns,
IR behaviour, real-laser imaging or laser safety. It validates the image and
software pipeline against a screen stand-in only. The synthetic frames the test
suite measures are drawn by `tests/ir_synth.py`, which imports nothing from
`detector/` — the measurement is never checked against the code that produced
the pixels.

## Tests

```
node --test tests/*.mjs                                  # motion + page wiring
python3 -m pytest -q                                     # features, diagnosis, overlay, API, artifacts
```

The Python suite needs `cv2`, `numpy` and `Pillow` (see `requirements.txt`), so
it runs on the Pi. Node is not installed on the Pi, so the JS suite runs on the
development host; the browser still loads the identical tested module.

Tests that need a CJK font skip themselves (with a stated reason) on a host
without one, rather than silently passing.

## Offline smoke over a recorded clip

```
python3 bin/offline_smoke.py evidence/<dir>/<clip>.mp4 --out evidence/<dir>/smoke
```

Reads frame pixels only and writes a per-sample JSONL, a summary and annotated
JPEGs. It is a wiring and fail-closed check, **not** an accuracy measurement:
there is no ground truth in a recorded clip.

## Deploy / rollback

For a company-internal AI agent deploying this PoC to another network, VLAN,
site, user account or Raspberry Pi, use the evidence-first handoff contract:

- [`docs/DETECTOR_TUNING.md`](docs/DETECTOR_TUNING.md) — 偵測器參數調整、校正、部署與還原手冊（調參數先讀這份）
- [`docs/AI_AGENT_DEPLOYMENT_GUIDE.md`](docs/AI_AGENT_DEPLOYMENT_GUIDE.md)

For the current company test target — an NVIDIA mini PC with a USB Webcam and
an external display — use the platform-specific handoff instead of running the
Pi deployment scripts unchanged:

- [`docs/COMPANY_AGENT_HANDOFF_NVIDIA_USB_WEBCAM.md`](docs/COMPANY_AGENT_HANDOFF_NVIDIA_USB_WEBCAM.md)

The guide requires target discovery, minimal environment adaptation, staged
`/cam` → simulator → calibration → `/laser` rollout, real frame decoding,
power/load evidence and a deployment receipt. The original-lab
`deploy/push_deploy.sh` and `deploy/pi.env` are not portable company entry
points.

On the target Pi, after the guide's preflight and staging steps:

```
sudo bash <stage>/deploy/deploy.sh                       # backs up, validates, installs
sudo bash /opt/pi5-laser-spot/deploy/rollback.sh <backup-dir>
```

`deploy/allowlist.txt` is the exact set of remote paths that may be touched.

## Power/load guard (`pi5-power-load-guard`)

A separate, optional safe-mode watchdog for the Pi 5's power rail. It is *not* part of the
Phase-1 pipeline and is installed by its own script. Source: `guard/pi5_power_load_guard.py`,
unit: `systemd/pi5-power-load-guard.service`.

### What it does

Every **5 seconds** it reads `vcgencmd get_throttled` and decodes the documented bits
(0 = under-voltage now, 1 = frequency capped now, 2 = throttled now, 3 = soft temp limit now;
16–19 = the same four, sticky "has occurred since boot").

| Observation | Action |
| --- | --- |
| Under-voltage **now** (bit 0) | Shed optional load, latch for the boot, suppress all restarts this cycle |
| Historical under-voltage (bit 16) seen for the **first time** this boot | Shed optional load once, latch |
| Same sticky bit on later samples | Nothing — it is sticky until the next boot, so re-acting would be a stop loop |
| `vcgencmd` fails or is unparseable | `command_error`, and no restarts that cycle |
| Power clean | Restart allowlisted units that are `inactive`/`failed`, under cooldown and budget |

Shedding means `systemctl stop` on these two units **only**, and only when they are active:

```
laser-spot-detector.service
pi-camera-rtsp2.service
```

Restartable (required) allowlist:

```
mediamtx.service  pi-camera-rtsp.service  laser-simulator-web.service  laser-simulator-kiosk.service
```

### What it will never do

It cannot power-cycle the host, change clocks, frequency or governor, or touch any unit outside
the six names above — the allowlist is enforced in `stop_service`/`restart_service`, which raise
`ValueError` for anything else, and tested against both scripts and the unit file. **It never
brings a shed load back by itself.** That is the point: after an under-voltage event the optional
load stays off until a human decides the power supply is adequate.

### Restart protection

Per unit: a **60 s** cooldown between attempts, at most **3 attempts per 10 minutes**, then one
`restart_give_up` event and no further attempts. Observing the unit `active` continuously for
**300 s** clears that history (`recovery_observed`), so a unit that genuinely recovers is not
permanently blacklisted.

### Evidence

One JSON object per line on stdout, so journald is the persistent record. Events: `startup`,
`sample_heartbeat`, `undervoltage_detected`, `load_shed`, `service_restart`, `restart_failed`,
`restart_give_up`, `recovery_observed`, `command_error`. Runtime state is bounded
(six fixed units, ≤3 timestamps each) and lives in `/run/pi5-power-load-guard/state.json`, so it
is empty again after every boot by design.

```bash
journalctl -u pi5-power-load-guard.service -o cat -n 50
journalctl -u pi5-power-load-guard.service -o cat | grep load_shed
```

### Running it by hand

```bash
python3 guard/pi5_power_load_guard.py --once --dry-run          # decide and log, mutate nothing
python3 guard/pi5_power_load_guard.py --once                    # one real cycle
python3 guard/pi5_power_load_guard.py --interval 5              # production loop
python3 guard/pi5_power_load_guard.py --once --dry-run --state-dir /tmp
```

### Install and rollback

```bash
sudo bash /tmp/<stage>/deploy/deploy_guard.sh
sudo bash /opt/pi5-laser-spot/deploy/rollback_guard.sh /opt/pi5-laser-spot/backups/guard-<TS>
```

`deploy_guard.sh` writes exactly three paths — the guard script, its unit, and the
`multi-user.target.wants` symlink — after hashing and backing up whatever was there, with a JSON
manifest. It does not run the project's main install path and does not touch the stream server,
the publishers, the display, the network, journald or the accelerator.

### Restoring a shed load (manual, deliberate)

The guard will not do this for you. Check the rail first — `vcgencmd get_throttled` should read
`throttled=0x0` after a reboot on a supply you trust — then:

```bash
# detector
sudo systemctl start laser-spot-detector.service
sudo systemctl enable laser-spot-detector.service        # only if it was disabled
systemctl status laser-spot-detector.service

# second camera stream
sudo systemctl start pi-camera-rtsp2.service
sudo systemctl enable pi-camera-rtsp2.service            # only if it was disabled
systemctl status pi-camera-rtsp2.service
```

If the guard is still running and the historical under-voltage bit is set, it will **not** stop
them again in the same boot — the latch is already spent and only a *new* current-under-voltage
reading triggers another shed. To restore a load without any guard interference at all, stop the
guard first: `sudo systemctl stop pi5-power-load-guard.service`.
