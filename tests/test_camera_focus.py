"""Focus sweep: the peak must be real before the lens is locked on it."""
import json
import math
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "bin"))

import camera_focus as focus  # noqa: E402


def lens(best, height=800.0, floor=35.0):
    return lambda p: floor + height * math.exp(-((p - best) / 1.2) ** 2)


@pytest.mark.parametrize("best", [3.1, 6.5, 9.0, 12.4])
def test_finds_the_sharpest_position(best):
    peak, why, _ = focus.find_focus(lens(best), 1.0, 15.0)
    assert why is None and abs(peak - best) < 0.1


@pytest.mark.parametrize("measure,reason", [
    (lambda p: 50.0, "peak_at_range_end"),
    (lambda p: 50.0 + (p == 7.0), "no_clear_peak"),
    (lambda p: p, "peak_at_range_end"),
    (lambda p: -p, "peak_at_range_end"),
])
def test_refuses_an_unclear_peak(measure, reason):
    peak, why, _ = focus.find_focus(measure, 1.0, 15.0)
    assert peak is None and why == reason


def test_state_round_trip_and_bad_content(tmp_path):
    path = str(tmp_path / "focus.json")
    assert focus.load_last(path, 1, 15) is None
    focus.save_last(path, {"lens_position": 9.02})
    assert focus.load_last(path, 1, 15) == 9.02
    assert focus.load_last(path, 1, 8) is None
    for bad in ("", "[]", json.dumps({"lens_position": "9; rm"}), json.dumps({"lens_position": True})):
        (tmp_path / "focus.json").write_text(bad)
        assert focus.load_last(path, 1, 15) is None


@pytest.mark.parametrize("text", ["0,0,1", "0.5,0,0.6,1", "-0.1,0,1,1", "0,0,0,1"])
def test_window_is_checked(text):
    with pytest.raises(Exception):
        focus.window_arg(text)
