"""RED-first behaviour tests for the Pi 5 power/load guard.

Everything here runs against a fake command runner and a fake clock. No
subprocess is spawned, no systemctl is called, no vcgencmd is required, so the
suite runs identically on the N100 workstation and on the Pi.
"""
import json
import os
import re
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "guard"))

import pi5_power_load_guard as g  # noqa: E402


VCGENCMD = ("/usr/bin/vcgencmd", "get_throttled")


class FakeClock:
    """Monotonic-ish clock the test drives by hand."""

    def __init__(self, now=1_000_000.0):
        self.now = float(now)

    def __call__(self):
        return self.now

    def advance(self, seconds):
        self.now += float(seconds)
        return self.now


class FakeRunner:
    """Records argv tuples and answers from a scripted service table."""

    def __init__(self, throttled="throttled=0x0", states=None, fail=(),
                 vcgencmd_rc=0, show_fail=()):
        self.throttled = throttled
        self.vcgencmd_rc = vcgencmd_rc
        # unit -> (ActiveState, UnitFileState[, LoadState]); LoadState defaults
        # to "loaded", which is what systemctl reports for a unit that exists.
        self.states = dict(states or {})
        self.fail = set(fail)
        # Units whose `systemctl show` fails, e.g. while systemd is busy.
        self.show_fail = set(show_fail)
        self.calls = []

    def _entry(self, unit):
        entry = self.states.get(unit, ("active", "enabled"))
        active, enabled = entry[0], entry[1]
        load = entry[2] if len(entry) > 2 else "loaded"
        return active, enabled, load

    def run(self, argv):
        argv = tuple(argv)
        self.calls.append(argv)
        if argv == VCGENCMD:
            if self.vcgencmd_rc != 0:
                return g.CommandResult(self.vcgencmd_rc, "", "VCHI initialization failed")
            return g.CommandResult(0, self.throttled, "")
        if argv[1] == "show":
            unit = argv[2]
            if unit in self.show_fail:
                return g.CommandResult(1, "", f"Failed to get properties of {unit}")
            active, enabled, load = self._entry(unit)
            return g.CommandResult(
                0, f"ActiveState={active}\nLoadState={load}\nUnitFileState={enabled}\n", "")
        if argv[1] in ("restart", "stop"):
            unit = argv[2]
            if unit in self.fail:
                return g.CommandResult(1, "", f"Job for {unit} failed")
            _active, enabled, load = self._entry(unit)
            self.states[unit] = ("active" if argv[1] == "restart" else "inactive",
                                 enabled, load)
            return g.CommandResult(0, "", "")
        raise AssertionError(f"unexpected argv: {argv}")

    # -- helpers ---------------------------------------------------------
    def verbs(self, verb):
        return [c[2] for c in self.calls if len(c) > 2 and c[1] == verb]

    def stopped(self):
        return self.verbs("stop")

    def restarted(self):
        return self.verbs("restart")


def build(tmpdir, runner=None, clock=None, **kw):
    runner = runner or FakeRunner()
    clock = clock or FakeClock()
    events = []
    guard = g.PowerLoadGuard(
        runner=runner,
        clock=clock,
        state_dir=tmpdir,
        emit=events.append,
        **kw,
    )
    return guard, runner, clock, events


def kinds(events):
    return [json.loads(line)["event"] for line in events]


def of_kind(events, kind):
    return [json.loads(line) for line in events if json.loads(line)["event"] == kind]


class GuardCase(unittest.TestCase):
    def setUp(self):
        import tempfile
        self.tmp = tempfile.mkdtemp(prefix="guard-test-")
        self.addCleanup(__import__("shutil").rmtree, self.tmp, True)


# ---------------------------------------------------------------- parsing
class TestThrottledParsing(unittest.TestCase):
    def test_zero_means_no_bits_at_all(self):
        s = g.parse_throttled("throttled=0x0")
        self.assertEqual(s.raw, 0)
        for field in ("undervoltage_now", "freq_capped_now", "throttled_now", "soft_temp_now",
                      "undervoltage_ever", "freq_capped_ever", "throttled_ever", "soft_temp_ever"):
            self.assertFalse(getattr(s, field), field)

    def test_bit0_is_current_undervoltage_only(self):
        s = g.parse_throttled("throttled=0x1")
        self.assertTrue(s.undervoltage_now)
        self.assertFalse(s.undervoltage_ever)
        self.assertFalse(s.throttled_now)

    def test_bit16_is_historical_undervoltage_only(self):
        s = g.parse_throttled("throttled=0x10000")
        self.assertFalse(s.undervoltage_now)
        self.assertTrue(s.undervoltage_ever)

    def test_observed_pi_value_0x50000_is_historical_undervoltage_and_throttling(self):
        s = g.parse_throttled("throttled=0x50000")
        self.assertTrue(s.undervoltage_ever)
        self.assertTrue(s.throttled_ever)
        self.assertFalse(s.freq_capped_ever)
        self.assertFalse(s.undervoltage_now)
        self.assertFalse(s.throttled_now)
        self.assertEqual(s.hex, "0x50000")

    def test_throttling_and_capping_bits_parse_independently(self):
        s = g.parse_throttled("throttled=0x6")
        self.assertFalse(s.undervoltage_now)
        self.assertTrue(s.freq_capped_now)
        self.assertTrue(s.throttled_now)
        s = g.parse_throttled("throttled=0xf000f")
        for field in ("undervoltage_now", "freq_capped_now", "throttled_now", "soft_temp_now",
                      "undervoltage_ever", "freq_capped_ever", "throttled_ever", "soft_temp_ever"):
            self.assertTrue(getattr(s, field), field)

    def test_bare_hex_and_surrounding_whitespace_are_tolerated(self):
        self.assertEqual(g.parse_throttled(" 0x50000\n").raw, 0x50000)
        self.assertEqual(g.parse_throttled("throttled=0x50000\n").raw, 0x50000)

    def test_unparseable_output_raises(self):
        for bad in ("", "   ", None, "throttled=", "throttled=zz", "no idea"):
            with self.assertRaises(ValueError):
                g.parse_throttled(bad)


# ------------------------------------------------------------- load shed
class TestLoadShed(GuardCase):
    def test_current_undervoltage_sheds_exactly_the_two_optional_loads(self):
        runner = FakeRunner(throttled="throttled=0x1")
        guard, runner, _c, events = build(self.tmp, runner)
        guard.sample()
        self.assertEqual(sorted(runner.stopped()),
                         ["laser-spot-detector.service", "pi-camera-rtsp2.service"])
        self.assertEqual(len(of_kind(events, "undervoltage_detected")), 1)
        shed = of_kind(events, "load_shed")
        self.assertEqual(len(shed), 1)
        self.assertEqual(sorted(shed[0]["stopped"]),
                         ["laser-spot-detector.service", "pi-camera-rtsp2.service"])

    def test_first_historical_transition_sheds_once_and_sticky_value_does_not_repeat(self):
        runner = FakeRunner(throttled="throttled=0x50000")
        guard, runner, clock, events = build(self.tmp, runner)
        guard.sample()
        self.assertEqual(len(of_kind(events, "load_shed")), 1)
        first = sorted(runner.stopped())
        self.assertEqual(first, ["laser-spot-detector.service", "pi-camera-rtsp2.service"])
        for _ in range(5):
            clock.advance(5)
            guard.sample()
        # The historical bit is sticky until the next boot; it must not shed again.
        self.assertEqual(sorted(runner.stopped()), first)
        self.assertEqual(len(of_kind(events, "load_shed")), 1)
        self.assertEqual(len(of_kind(events, "undervoltage_detected")), 1)

    def test_only_active_optional_loads_are_stopped(self):
        runner = FakeRunner(throttled="throttled=0x1",
                            states={"pi-camera-rtsp2.service": ("inactive", "enabled")})
        guard, runner, _c, _e = build(self.tmp, runner)
        guard.sample()
        self.assertEqual(runner.stopped(), ["laser-spot-detector.service"])

    def test_undervoltage_never_stops_a_required_service(self):
        runner = FakeRunner(throttled="throttled=0x1")
        guard, runner, _c, _e = build(self.tmp, runner)
        guard.sample()
        for unit in g.REQUIRED_SERVICES:
            self.assertNotIn(unit, runner.stopped())

    def test_optional_allowlist_is_exactly_the_two_shed_candidates(self):
        self.assertEqual(tuple(g.OPTIONAL_SERVICES),
                         ("laser-spot-detector.service", "pi-camera-rtsp2.service"))

    def test_required_allowlist_is_exactly_the_four_agreed_units(self):
        self.assertEqual(tuple(g.REQUIRED_SERVICES), (
            "mediamtx.service",
            "pi-camera-rtsp.service",
            "laser-simulator-web.service",
            "laser-simulator-kiosk.service",
        ))

    def test_no_unit_outside_the_optional_allowlist_can_be_stopped(self):
        guard, runner, _c, _e = build(self.tmp)
        for unit in ("mediamtx.service", "sshd.service", "laser-simulator-kiosk.service",
                     "pi5-power-load-guard.service", "", "*", "laser-spot-detector"):
            with self.assertRaises(ValueError, msg=unit):
                guard.stop_service(unit)
        self.assertEqual(runner.stopped(), [])

    def test_no_unit_outside_the_managed_allowlist_can_be_restarted(self):
        guard, runner, _c, _e = build(self.tmp)
        for unit in ("sshd.service", "dbus.service", "pi5-power-load-guard.service", "x"):
            with self.assertRaises(ValueError, msg=unit):
                guard.restart_service(unit)
        self.assertEqual(runner.restarted(), [])

    def test_only_restart_and_stop_verbs_exist(self):
        self.assertEqual(tuple(g.ALLOWED_VERBS), ("restart", "stop"))
        for forbidden in ("enable", "disable", "mask", "unmask", "kill", "isolate"):
            self.assertNotIn(forbidden, g.ALLOWED_VERBS)


# ------------------------------------------ shed that did not happen (B6)
class TestShedMustNotLatchUntilConfirmed(GuardCase):
    """A shed is only done when every optional unit is confirmed non-active.

    Latching on an unconfirmed shed is fail-unsafe: the historical bit is
    sticky, so `new_historical` is False on every later cycle and the stop
    would never be retried while the load keeps running.
    """

    def test_show_failure_leaves_the_shed_pending_and_does_not_latch(self):
        runner = FakeRunner(throttled="throttled=0x50000",
                            show_fail=set(g.OPTIONAL_SERVICES))
        guard, runner, _c, events = build(self.tmp, runner)
        guard.sample()
        self.assertEqual(runner.stopped(), [])
        shed = of_kind(events, "load_shed")
        self.assertEqual(len(shed), 1)
        self.assertFalse(shed[0]["complete"])
        self.assertFalse(shed[0]["latched"])
        self.assertEqual(sorted(shed[0]["pending"]), sorted(g.OPTIONAL_SERVICES))
        self.assertFalse(guard.state["shed_latched"])
        self.assertTrue(guard.state["shed_pending"])
        # The sticky trigger must not be recorded as handled, or the retry
        # could never fire again in this boot.
        self.assertFalse(guard.state["seen_undervoltage_ever"])

    def test_a_pending_shed_is_retried_on_a_later_cycle_and_then_latches(self):
        runner = FakeRunner(throttled="throttled=0x50000",
                            show_fail=set(g.OPTIONAL_SERVICES))
        guard, runner, clock, events = build(self.tmp, runner)
        guard.sample()
        self.assertEqual(runner.stopped(), [])
        runner.show_fail.clear()                 # systemd answers again
        clock.advance(5)
        guard.sample()
        self.assertEqual(sorted(runner.stopped()), sorted(g.OPTIONAL_SERVICES))
        self.assertTrue(guard.state["shed_latched"])
        self.assertFalse(guard.state["shed_pending"])
        self.assertTrue(of_kind(events, "load_shed")[-1]["complete"])
        # Having succeeded, it must not shed again on the sticky value.
        for _ in range(4):
            clock.advance(5)
            guard.sample()
        self.assertEqual(sorted(runner.stopped()), sorted(g.OPTIONAL_SERVICES))
        self.assertEqual(len(of_kind(events, "load_shed")), 2)

    def test_stop_failure_keeps_that_unit_pending_and_retries_until_it_succeeds(self):
        runner = FakeRunner(throttled="throttled=0x50000",
                            fail={"pi-camera-rtsp2.service"})
        guard, runner, clock, events = build(self.tmp, runner)
        guard.sample()
        first = of_kind(events, "load_shed")[0]
        self.assertEqual(first["stopped"], ["laser-spot-detector.service"])
        self.assertEqual(first["pending"], ["pi-camera-rtsp2.service"])
        self.assertFalse(first["complete"])
        self.assertFalse(guard.state["shed_latched"])
        self.assertEqual(guard.state["shed"], ["laser-spot-detector.service"])

        clock.advance(5)
        guard.sample()                           # retries the one that failed
        self.assertEqual(runner.stopped().count("pi-camera-rtsp2.service"), 2)
        self.assertFalse(guard.state["shed_latched"])

        runner.fail.clear()
        clock.advance(5)
        guard.sample()
        self.assertTrue(guard.state["shed_latched"])
        self.assertFalse(guard.state["shed_pending"])
        self.assertEqual(sorted(guard.state["shed"]), sorted(g.OPTIONAL_SERVICES))
        last = of_kind(events, "load_shed")[-1]
        self.assertTrue(last["complete"])
        self.assertTrue(last["latched"])
        # The unit that did stop was stopped once, not once per retry.
        self.assertEqual(runner.stopped().count("laser-spot-detector.service"), 1)
        errs = [e for e in of_kind(events, "command_error") if e["operation"] == "stop"]
        self.assertEqual(len(errs), 2)
        self.assertEqual(errs[0]["unit"], "pi-camera-rtsp2.service")

    def test_no_optional_unit_is_restarted_while_a_shed_is_still_pending(self):
        runner = FakeRunner(throttled="throttled=0x50000",
                            show_fail=set(g.OPTIONAL_SERVICES))
        guard, runner, clock, _e = build(self.tmp, runner)
        guard.sample()
        self.assertTrue(guard.state["shed_pending"])
        self.assertEqual(guard.state["shed"], [])
        # The detector answers again and now looks restartable (inactive,
        # enabled, clean power, and never recorded in `shed`), but the other
        # optional unit is still unknown, so the shed is unfinished.
        runner.show_fail = {"pi-camera-rtsp2.service"}
        runner.states["laser-spot-detector.service"] = ("inactive", "enabled")
        runner.throttled = "throttled=0x0"
        for _ in range(3):
            clock.advance(120)
            guard.sample()
        self.assertEqual(runner.restarted(), [])
        self.assertTrue(guard.state["shed_pending"])
        self.assertFalse(guard.state["shed_latched"])

    def test_a_pending_shed_survives_a_guard_restart_and_is_retried(self):
        runner = FakeRunner(throttled="throttled=0x50000",
                            show_fail=set(g.OPTIONAL_SERVICES))
        guard, runner, clock, _e = build(self.tmp, runner)
        guard.sample()
        # Same /run state dir, as RuntimeDirectoryPreserve=restart guarantees.
        guard2 = g.PowerLoadGuard(runner=runner, clock=clock, state_dir=self.tmp,
                                  emit=lambda _l: None)
        self.assertTrue(guard2.state["shed_pending"])
        self.assertFalse(guard2.state["shed_latched"])
        self.assertFalse(guard2.state["seen_undervoltage_ever"])
        runner.show_fail.clear()
        clock.advance(5)
        guard2.sample()
        self.assertEqual(sorted(runner.stopped()), sorted(g.OPTIONAL_SERVICES))
        self.assertTrue(guard2.state["shed_latched"])


# ------------------------------------------- units that do not exist (R1)
class TestUnloadedUnitsAreSkipped(GuardCase):
    """LoadState, not ActiveState, is what says whether a unit exists.

    `systemctl show` exits 0 for a name that is not installed at all,
    reporting ActiveState=inactive and an empty UnitFileState, so without
    LoadState the guard would spend its whole restart budget on a typo.
    """

    def test_service_state_asks_for_and_returns_load_state(self):
        guard, runner, _c, _e = build(self.tmp)
        self.assertEqual(tuple(guard.service_state("mediamtx.service")),
                         ("active", "enabled", "loaded"))
        show = [c for c in runner.calls if len(c) > 1 and c[1] == "show"]
        self.assertTrue(show)
        self.assertIn("--property=LoadState", show[0])

    def test_a_required_unit_that_does_not_exist_is_never_restarted(self):
        runner = FakeRunner(states={
            "pi-camera-rtsp.service": ("inactive", "", "not-found")})
        guard, runner, clock, events = build(self.tmp, runner)
        for _ in range(6):
            guard.sample()
            clock.advance(120)
        self.assertEqual(runner.restarted(), [])
        rec = guard.state["services"]["pi-camera-rtsp.service"]
        self.assertEqual(rec["attempts"], [], "budget must not be burned")
        self.assertFalse(rec["gave_up"])
        self.assertEqual(of_kind(events, "restart_failed"), [])
        self.assertEqual(of_kind(events, "restart_give_up"), [])

    def test_the_missing_unit_is_reported_once_per_boot_not_every_cycle(self):
        runner = FakeRunner(states={
            "pi-camera-rtsp.service": ("inactive", "", "not-found")})
        guard, runner, clock, events = build(self.tmp, runner)
        for _ in range(6):
            guard.sample()
            clock.advance(120)
        errs = [e for e in of_kind(events, "command_error")
                if e.get("operation") == "unit_not_loaded"]
        self.assertEqual(len(errs), 1, "bounded to one event per unit per boot")
        self.assertEqual(errs[0]["unit"], "pi-camera-rtsp.service")
        self.assertEqual(errs[0]["load_state"], "not-found")

    def test_an_optional_unit_that_does_not_exist_does_not_block_the_shed(self):
        runner = FakeRunner(throttled="throttled=0x50000", states={
            "pi-camera-rtsp2.service": ("inactive", "", "not-found")})
        guard, runner, _c, events = build(self.tmp, runner)
        guard.sample()
        self.assertEqual(runner.stopped(), ["laser-spot-detector.service"])
        shed = of_kind(events, "load_shed")[0]
        self.assertEqual(shed["pending"], [])
        self.assertTrue(shed["complete"])
        self.assertTrue(shed["latched"])


# ------------------------------------------------- restart suppression
class TestRestartSuppression(GuardCase):
    def test_active_undervoltage_suppresses_every_restart(self):
        runner = FakeRunner(throttled="throttled=0x1", states={
            "mediamtx.service": ("failed", "enabled"),
            "pi-camera-rtsp.service": ("inactive", "enabled"),
            "laser-simulator-web.service": ("failed", "enabled"),
        })
        guard, runner, clock, events = build(self.tmp, runner)
        for _ in range(4):
            guard.sample()
            clock.advance(120)
        self.assertEqual(runner.restarted(), [])
        hb = of_kind(events, "sample_heartbeat")
        self.assertTrue(hb)
        self.assertTrue(all(h["restarts_suppressed"] for h in hb))

    def test_shed_latch_blocks_optional_restarts_for_the_rest_of_the_boot(self):
        runner = FakeRunner(throttled="throttled=0x1")
        guard, runner, clock, events = build(self.tmp, runner)
        guard.sample()                      # undervoltage -> shed both
        runner.throttled = "throttled=0x0"  # power recovers, nothing sticky
        for _ in range(6):
            clock.advance(120)
            guard.sample()
        self.assertEqual(runner.restarted(), [])
        self.assertEqual(of_kind(events, "load_shed")[0]["latched"], True)

    def test_recovery_does_not_re_enable_or_restart_shed_loads(self):
        runner = FakeRunner(throttled="throttled=0x50000")
        guard, runner, clock, events = build(self.tmp, runner)
        guard.sample()
        runner.throttled = "throttled=0x0"
        clock.advance(3600)
        guard.sample()
        self.assertEqual(runner.restarted(), [])
        for call in runner.calls:
            self.assertNotIn("enable", call)
            self.assertNotIn("disable", call)

    def test_command_error_blocks_restarts_for_that_cycle(self):
        runner = FakeRunner(vcgencmd_rc=1, states={"mediamtx.service": ("failed", "enabled")})
        guard, runner, _c, events = build(self.tmp, runner)
        guard.sample()
        self.assertEqual(runner.restarted(), [])
        self.assertEqual(len(of_kind(events, "command_error")), 1)
        self.assertTrue(of_kind(events, "sample_heartbeat")[0]["restarts_suppressed"])


# ---------------------------------------------------- restart behaviour
class TestRestartBehaviour(GuardCase):
    def test_required_failed_unit_is_restarted_once(self):
        runner = FakeRunner(states={"mediamtx.service": ("failed", "enabled")})
        guard, runner, clock, events = build(self.tmp, runner)
        guard.sample()
        self.assertEqual(runner.restarted(), ["mediamtx.service"])
        ev = of_kind(events, "service_restart")
        self.assertEqual(len(ev), 1)
        self.assertEqual(ev[0]["unit"], "mediamtx.service")
        self.assertEqual(ev[0]["reason"], "failed")
        clock.advance(5)
        guard.sample()  # now active again
        self.assertEqual(runner.restarted(), ["mediamtx.service"])

    def test_required_inactive_unit_is_restarted(self):
        runner = FakeRunner(states={"pi-camera-rtsp.service": ("inactive", "enabled")})
        guard, runner, _c, _e = build(self.tmp, runner)
        guard.sample()
        self.assertEqual(runner.restarted(), ["pi-camera-rtsp.service"])

    def test_enabled_unshed_optional_unit_is_restarted_when_power_is_clean(self):
        runner = FakeRunner(states={"laser-spot-detector.service": ("inactive", "enabled")})
        guard, runner, _c, _e = build(self.tmp, runner)
        guard.sample()
        self.assertEqual(runner.restarted(), ["laser-spot-detector.service"])

    def test_disabled_optional_unit_is_never_restarted(self):
        runner = FakeRunner(states={
            "laser-spot-detector.service": ("inactive", "disabled"),
            "pi-camera-rtsp2.service": ("failed", "disabled"),
        })
        guard, runner, clock, _e = build(self.tmp, runner)
        for _ in range(5):
            guard.sample()
            clock.advance(120)
        self.assertEqual(runner.restarted(), [])

    def test_failed_restart_emits_restart_failed(self):
        runner = FakeRunner(states={"mediamtx.service": ("failed", "enabled")},
                            fail={"mediamtx.service"})
        guard, runner, _c, events = build(self.tmp, runner)
        guard.sample()
        self.assertEqual(of_kind(events, "service_restart"), [])
        failed = of_kind(events, "restart_failed")
        self.assertEqual(len(failed), 1)
        self.assertEqual(failed[0]["unit"], "mediamtx.service")
        self.assertEqual(failed[0]["rc"], 1)


# --------------------------------------------------- restart protection
class TestRestartProtection(GuardCase):
    def _flapping(self):
        runner = FakeRunner(states={"mediamtx.service": ("failed", "enabled")},
                            fail={"mediamtx.service"})
        return build(self.tmp, runner)

    def test_cooldown_of_at_least_60s_between_attempts_on_one_unit(self):
        self.assertGreaterEqual(g.RESTART_COOLDOWN_SECONDS, 60)
        guard, runner, clock, _e = self._flapping()
        guard.sample()
        self.assertEqual(len(runner.restarted()), 1)
        clock.advance(59)
        guard.sample()
        self.assertEqual(len(runner.restarted()), 1, "cooldown must block the retry")
        clock.advance(2)
        guard.sample()
        self.assertEqual(len(runner.restarted()), 2)

    def test_attempts_are_bounded_to_three_per_ten_minutes_then_gives_up(self):
        self.assertEqual(g.RESTART_MAX_ATTEMPTS, 3)
        self.assertEqual(g.RESTART_WINDOW_SECONDS, 600)
        guard, runner, clock, events = self._flapping()
        for _ in range(12):            # 12 * 61s = 732s of flapping
            guard.sample()
            clock.advance(61)
        self.assertEqual(len(runner.restarted()), 3, "bounded to 3 attempts")
        giveups = of_kind(events, "restart_give_up")
        self.assertEqual(len(giveups), 1, "give up is logged once, not every cycle")
        self.assertEqual(giveups[0]["unit"], "mediamtx.service")
        self.assertEqual(giveups[0]["attempts"], 3)

    def test_history_resets_after_sustained_active_observation(self):
        guard, runner, clock, events = self._flapping()
        for _ in range(6):
            guard.sample()
            clock.advance(61)
        self.assertEqual(len(runner.restarted()), 3)
        # Operator fixes it by hand; the unit stays active for a long while.
        runner.fail.clear()
        runner.states["mediamtx.service"] = ("active", "enabled")
        guard.sample()
        clock.advance(g.HEALTHY_RESET_SECONDS + 1)
        guard.sample()
        rec = of_kind(events, "recovery_observed")
        self.assertEqual(len(rec), 1)
        self.assertEqual(rec[0]["unit"], "mediamtx.service")
        # A later genuine failure is allowed to be restarted again.
        runner.states["mediamtx.service"] = ("failed", "enabled")
        clock.advance(61)
        guard.sample()
        self.assertEqual(len(runner.restarted()), 4)


# ------------------------------------------------------------- dry run
class TestDryRun(GuardCase):
    def test_dry_run_mutates_nothing_even_under_undervoltage(self):
        runner = FakeRunner(throttled="throttled=0x1", states={
            "mediamtx.service": ("failed", "enabled"),
        })
        guard, runner, _c, events = build(self.tmp, runner, dry_run=True)
        guard.sample()
        self.assertEqual(runner.stopped(), [])
        self.assertEqual(runner.restarted(), [])
        self.assertIn("load_shed", kinds(events))
        self.assertTrue(of_kind(events, "load_shed")[0]["dry_run"])
        self.assertTrue(all(json.loads(e)["dry_run"] for e in events))

    def test_dry_run_writes_no_state_file(self):
        runner = FakeRunner(throttled="throttled=0x1")
        guard, _r, _c, _e = build(self.tmp, runner, dry_run=True)
        guard.sample()
        self.assertFalse(os.path.exists(os.path.join(self.tmp, g.STATE_FILENAME)))


# -------------------------------------------------------- events/state
class TestEventsAndState(GuardCase):
    def test_every_event_is_one_line_of_json_with_the_common_envelope(self):
        runner = FakeRunner(throttled="throttled=0x1", states={
            "mediamtx.service": ("failed", "enabled")})
        guard, _r, clock, events = build(self.tmp, runner)
        guard.log_startup()
        guard.sample()
        runner.throttled = "throttled=0x0"
        clock.advance(120)
        guard.sample()
        self.assertIn("startup", kinds(events))
        self.assertIn("sample_heartbeat", kinds(events))
        for line in events:
            self.assertNotIn("\n", line)
            rec = json.loads(line)
            for key in ("ts", "event", "service", "dry_run"):
                self.assertIn(key, rec)
            self.assertEqual(rec["service"], "pi5-power-load-guard")

    def test_startup_event_reports_interval_and_allowlists(self):
        guard, _r, _c, events = build(self.tmp)
        guard.log_startup()
        rec = of_kind(events, "startup")[0]
        self.assertEqual(rec["interval_seconds"], 5.0)
        self.assertEqual(rec["required"], list(g.REQUIRED_SERVICES))
        self.assertEqual(rec["optional"], list(g.OPTIONAL_SERVICES))

    def test_heartbeat_carries_the_raw_throttled_word(self):
        runner = FakeRunner(throttled="throttled=0x50000")
        guard, _r, _c, events = build(self.tmp, runner)
        guard.sample()
        hb = of_kind(events, "sample_heartbeat")[0]
        self.assertEqual(hb["throttled"], "0x50000")
        self.assertFalse(hb["undervoltage_now"])
        self.assertTrue(hb["undervoltage_ever"])

    def test_no_event_payload_carries_a_secret_shaped_field(self):
        runner = FakeRunner(throttled="throttled=0x1", states={
            "mediamtx.service": ("failed", "enabled")})
        guard, _r, _c, events = build(self.tmp, runner)
        guard.log_startup()
        guard.sample()
        for line in events:
            low = line.lower()
            for token in ("password", "token", "secret", "api_key", "apikey",
                          "private_key", "ssh-rsa", "begin rsa"):
                self.assertNotIn(token, low)

    def test_state_lives_under_run_and_is_not_persistent_across_boot(self):
        self.assertTrue(g.STATE_DIR.startswith("/run/"))
        self.assertEqual(g.STATE_DIR, "/run/pi5-power-load-guard")

    def test_state_is_bounded_and_round_trips(self):
        runner = FakeRunner(states={"mediamtx.service": ("failed", "enabled")},
                            fail={"mediamtx.service"})
        guard, runner, clock, _e = build(self.tmp, runner)
        for _ in range(40):
            guard.sample()
            clock.advance(61)
        path = os.path.join(self.tmp, g.STATE_FILENAME)
        self.assertTrue(os.path.exists(path))
        self.assertLess(os.path.getsize(path), 4096)
        with open(path, encoding="utf-8") as fh:
            state = json.load(fh)
        self.assertEqual(sorted(state["services"]), sorted(g.MANAGED_SERVICES))
        for unit, rec in state["services"].items():
            self.assertLessEqual(len(rec["attempts"]), g.RESTART_MAX_ATTEMPTS, unit)
        # A fresh guard resumes from that state rather than re-shedding.
        guard2 = g.PowerLoadGuard(runner=runner, clock=clock, state_dir=self.tmp,
                                  emit=lambda _l: None)
        self.assertEqual(guard2.state["services"]["mediamtx.service"]["gave_up"], True)


# ------------------------------------------------------------- the CLI
class TestCli(GuardCase):
    def test_production_interval_is_exactly_five_seconds(self):
        self.assertEqual(g.PRODUCTION_INTERVAL_SECONDS, 5.0)
        args = g.parse_args([])
        self.assertEqual(args.interval, 5.0)
        self.assertFalse(args.once)
        self.assertFalse(args.dry_run)

    def test_cli_exposes_once_dry_run_and_interval(self):
        args = g.parse_args(["--once", "--dry-run", "--interval", "0.01"])
        self.assertTrue(args.once)
        self.assertTrue(args.dry_run)
        self.assertEqual(args.interval, 0.01)

    def test_interval_must_be_positive(self):
        with self.assertRaises(SystemExit):
            g.parse_args(["--interval", "0"])
        with self.assertRaises(SystemExit):
            g.parse_args(["--interval", "-5"])

    def test_main_accepts_an_injected_runner_and_runs_exactly_one_cycle(self):
        runner = FakeRunner(states={"mediamtx.service": ("failed", "enabled")})
        clock = FakeClock()
        lines = []
        rc = g.main(["--once", "--state-dir", self.tmp], runner=runner, clock=clock,
                    emit=lines.append)
        self.assertEqual(rc, 0)
        self.assertEqual(runner.restarted(), ["mediamtx.service"])
        self.assertIn("startup", kinds(lines))
        self.assertEqual(len(of_kind(lines, "sample_heartbeat")), 1)

    def test_run_forever_honours_the_injected_interval_and_sleep(self):
        runner = FakeRunner()
        clock = FakeClock()
        slept = []
        guard, runner, _c, _e = build(self.tmp, runner, clock, interval=0.25)
        guard.run_forever(sleep=lambda s: (slept.append(s), clock.advance(s))[0],
                          max_cycles=3)
        self.assertEqual(slept, [0.25, 0.25, 0.25])


# --------------------------------------------------- source assertions
GUARD_SOURCES = [
    "guard/pi5_power_load_guard.py",
    "systemd/pi5-power-load-guard.service",
    "deploy/deploy_guard.sh",
    "deploy/rollback_guard.sh",
]


def read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


class TestSourceSafety(unittest.TestCase):
    def test_no_power_cycling_or_clock_changing_command_exists_anywhere(self):
        forbidden = ("reboot", "poweroff", "shutdown", "halt", "systemctl enable",
                     "systemctl disable", "scaling_governor", "cpufreq", "governor",
                     "force_turbo", "arm_freq", "config.txt", "vcgencmd set",
                     "set_config", "sysrq")
        for rel in GUARD_SOURCES:
            text = read(rel).lower()
            for token in forbidden:
                self.assertNotIn(token, text, f"{rel} mentions {token}")

    def test_guard_does_not_import_cv2_or_any_third_party_module(self):
        text = read("guard/pi5_power_load_guard.py")
        self.assertNotIn("cv2", text)
        imported = set(re.findall(r"^\s*(?:import|from)\s+([A-Za-z0-9_.]+)", text, re.M))
        stdlib = {"argparse", "dataclasses", "json", "os", "re", "subprocess", "sys",
                  "time", "tempfile", "typing", "__future__", "errno", "signal"}
        self.assertTrue(imported <= stdlib, f"non-stdlib imports: {imported - stdlib}")

    def test_the_only_units_named_in_the_guard_source_are_the_allowlisted_ones(self):
        text = read("guard/pi5_power_load_guard.py")
        # Unit names only ever appear as string literals, never as attributes.
        named = set(re.findall(r'"([A-Za-z0-9_.@-]+\.service)"', text))
        self.assertEqual(named, set(g.MANAGED_SERVICES))

    def test_guard_source_shells_out_only_to_vcgencmd_and_systemctl(self):
        text = read("guard/pi5_power_load_guard.py")
        self.assertEqual(set(re.findall(r'"(/usr/bin/[a-z]+)"', text)),
                         {"/usr/bin/vcgencmd", "/usr/bin/systemctl"})
        self.assertNotIn("shell=True", text)


if __name__ == "__main__":
    unittest.main()
