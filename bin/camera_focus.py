#!/usr/bin/env python3
"""Find the lens position that is sharpest on the ring, and print it.

Run by the camera publisher before it opens the camera, so the stream can start
with a fixed `--lens-position`. The camera must be free. The built-in autofocus
is not used: on the simulator panel it settled anywhere from 7.3 to 12 while the
sharpest position was 9 (2026-12-31).

The lens is stepped through its range and the camera's own focus figure (FocusFoM)
is read inside --window. The peak is accepted only when it is clear and not at the
end of the range; otherwise the last good position from --state is printed. Exit 1
with no output means there is neither.

    python3 bin/camera_focus.py --window 0.23,0.35,0.44,0.36 --state cam.focus.json
"""
import argparse
import json
import os
import statistics
import sys
import time

COARSE_STEP = 1.0
FINE_STEP = 0.25
MIN_PEAK_RATIO = 1.5    # peak over the median of the sweep
SETTLE_FRAMES = 6       # lens travel, after the move shows up in the metadata
MOVE_TIMEOUT_FRAMES = 30
SAMPLE_FRAMES = 3


def pick_peak(curve, min_ratio=MIN_PEAK_RATIO):
    """(position, reason): sub-step peak of [(position, sharpness)], or None and why."""
    curve = sorted(curve)
    values = [v for _, v in curve]
    if len(curve) < 5:
        return None, "too_few_samples"
    i = max(range(len(values)), key=values.__getitem__)
    if i in (0, len(values) - 1):
        return None, "peak_at_range_end"
    if values[i] < min_ratio * max(statistics.median(values), 1e-6):
        return None, "no_clear_peak"
    (x0, a), (x1, b), (x2, c) = curve[i - 1:i + 2]
    bend = a - 2 * b + c
    if x1 - x0 != x2 - x1 or bend >= 0:
        return x1, None
    return x1 + 0.5 * (a - c) / bend * (x1 - x0), None


def steps(low, high, step):
    return [round(low + i * step, 3) for i in range(int((high - low) / step + 1e-6) + 1)]


def find_focus(measure, low, high):
    """Coarse sweep, then a fine one around its peak. `measure(position)` -> sharpness."""
    coarse = [(p, measure(p)) for p in steps(low, high, COARSE_STEP)]
    peak, why = pick_peak(coarse)
    if peak is None:
        return None, why, coarse
    near = min(coarse, key=lambda c: abs(c[0] - peak))[0]
    # The coarse sweep proved the peak is clear; the fine one only places it.
    fine = [(p, measure(p)) for p in steps(max(low, near - 1), min(high, near + 1), FINE_STEP)]
    peak, why = pick_peak(fine, min_ratio=1.0)
    return peak, why, coarse + fine


def load_last(path, low, high):
    try:
        with open(path, encoding="utf-8") as handle:
            value = json.load(handle)["lens_position"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    ok = isinstance(value, (int, float)) and not isinstance(value, bool) and low <= value <= high
    return float(value) if ok else None


def save_last(path, record):
    with open(path + ".new", "w", encoding="utf-8") as handle:
        json.dump(record, handle)
        handle.write("\n")
    os.replace(path + ".new", path)


def camera_measure(index, window, low, high):
    """(measure, close, low, high) over a Picamera2 session in the stream's mode."""
    from picamera2 import Picamera2

    camera = Picamera2(index)
    try:
        if "LensPosition" not in camera.camera_controls:
            raise RuntimeError("this camera has no focus motor")
        lens_low, lens_high, _ = camera.camera_controls["LensPosition"]
        low, high = max(low, lens_low), min(high, lens_high)
        camera.configure(camera.create_video_configuration(
            {"size": (1280, 720)}, sensor={"output_size": (1536, 864), "bit_depth": 10}))
        sx, sy, sw, sh = camera.camera_controls["ScalerCrop"][1]
        x, y, w, h = window
        camera.set_controls({
            "AfMode": 0, "LensPosition": low, "AfMetering": 1,
            "AfWindows": [(int(sx + x * sw), int(sy + y * sh), int(w * sw), int(h * sh))]})
        camera.start()
        time.sleep(1.0)
        # Exposure must not change during the sweep: it would change the figure.
        camera.set_controls({"AeEnable": False})
    except Exception:
        camera.close()
        raise

    def measure(position):
        camera.set_controls({"LensPosition": position})
        # Frames already queued were taken at the previous position.
        for _ in range(MOVE_TIMEOUT_FRAMES):
            if abs(camera.capture_metadata().get("LensPosition", -1.0) - position) < 0.05:
                break
        else:
            raise RuntimeError(f"the lens did not reach {position}")
        for _ in range(SETTLE_FRAMES):
            camera.capture_metadata()
        return statistics.median(
            camera.capture_metadata()["FocusFoM"] for _ in range(SAMPLE_FRAMES))

    return measure, camera.close, low, high


def window_arg(text):
    values = tuple(float(v) for v in text.split(","))
    if len(values) != 4 or min(values) < 0 or min(values[2:]) == 0 \
            or values[0] + values[2] > 1 or values[1] + values[3] > 1:
        raise argparse.ArgumentTypeError("window is x,y,w,h as fractions of the image")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--window", type=window_arg, required=True, help="x,y,w,h fractions")
    parser.add_argument("--min", type=float, default=1.0, help="farthest position, dioptres")
    parser.add_argument("--max", type=float, default=15.0, help="nearest position, dioptres")
    parser.add_argument("--state", required=True, help="JSON file with the last good position")
    args = parser.parse_args()
    # Picamera2 and libcamera may print to stdout, which carries the result only.
    result = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)

    peak, why, curve = None, None, []
    try:
        measure, close, low, high = camera_measure(args.camera, args.window, args.min, args.max)
        try:
            peak, why, curve = find_focus(measure, low, high)
        finally:
            close()
    except Exception as error:  # noqa: BLE001 - the stream must start regardless
        why = f"{type(error).__name__}: {error}"
    print("focus sweep " + " ".join(f"{p:g}:{v:g}" for p, v in curve), file=sys.stderr)
    if peak is not None:
        peak = round(peak, 2)
        try:
            save_last(args.state, {"lens_position": peak, "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())})
        except OSError as error:
            print(f"focus state not saved: {error}", file=sys.stderr)
        print(f"focus locked at {peak}", file=sys.stderr)
    else:
        peak = load_last(args.state, args.min, args.max)
        print(f"focus not found ({why}); last good {peak}", file=sys.stderr)
    if peak is None:
        return 1
    print(peak, file=result, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
