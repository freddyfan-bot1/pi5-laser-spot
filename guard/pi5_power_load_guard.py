#!/usr/bin/env python3
"""pi5-power-load-guard: shed optional load when the Pi 5 reports undervoltage.

What it does, and nothing else:

* every cycle (5 s in production) reads `vcgencmd get_throttled`;
* on **current** undervoltage, or the **first** time the historical
  undervoltage bit is observed in this boot, stops the two optional loads if
  they are active and latches that decision for the rest of the boot;
* when power looks clean, restarts allowlisted units that are inactive or
  failed, under a per-unit cooldown and a bounded attempt budget;
* emits one JSON object per line to stdout, which journald keeps.

What it must never do: power-cycle the host, touch clocks or frequency, or
bring a shed load back by itself. An operator restores those by hand; the
commands are in README.md. The only binaries it runs are vcgencmd and
systemctl, and the only units it may mutate are the allowlists below.

State lives in /run, so it is deliberately empty again after every boot.
Persistent journald is the evidence store.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass

# ------------------------------------------------------------------ tuning
PRODUCTION_INTERVAL_SECONDS = 5.0
RESTART_COOLDOWN_SECONDS = 60.0
RESTART_MAX_ATTEMPTS = 3
RESTART_WINDOW_SECONDS = 600.0
HEALTHY_RESET_SECONDS = 300.0
COMMAND_TIMEOUT_SECONDS = 10.0

STATE_DIR = "/run/pi5-power-load-guard"
STATE_FILENAME = "state.json"
EVENT_SOURCE = "pi5-power-load-guard"

VCGENCMD = "/usr/bin/vcgencmd"
SYSTEMCTL = "/usr/bin/systemctl"

# Units that must keep running for the pipeline to exist. Restartable.
REQUIRED_SERVICES = (
    "mediamtx.service",
    "pi-camera-rtsp.service",
    "laser-simulator-web.service",
    "laser-simulator-kiosk.service",
)
# Optional high-load units. These, and only these, may be stopped.
OPTIONAL_SERVICES = (
    "laser-spot-detector.service",
    "pi-camera-rtsp2.service",
)
MANAGED_SERVICES = REQUIRED_SERVICES + OPTIONAL_SERVICES
ALLOWED_VERBS = ("restart", "stop")

# vcgencmd get_throttled bit layout (Raspberry Pi documented ABI).
UNDERVOLTAGE_NOW_BIT = 0
FREQ_CAPPED_NOW_BIT = 1
THROTTLED_NOW_BIT = 2
SOFT_TEMP_NOW_BIT = 3
UNDERVOLTAGE_EVER_BIT = 16
FREQ_CAPPED_EVER_BIT = 17
THROTTLED_EVER_BIT = 18
SOFT_TEMP_EVER_BIT = 19

_WORD_RE = re.compile(r"^(?:0x)?([0-9a-f]+)$")
_UNRESTARTABLE_FILE_STATES = ("masked", "masked-runtime", "not-found", "bad")


# ----------------------------------------------------------------- parsing
@dataclass(frozen=True)
class ThrottleStatus:
    """One decoded sample. `*_now` bits are live, `*_ever` are sticky per boot."""

    raw: int
    undervoltage_now: bool
    freq_capped_now: bool
    throttled_now: bool
    soft_temp_now: bool
    undervoltage_ever: bool
    freq_capped_ever: bool
    throttled_ever: bool
    soft_temp_ever: bool

    @property
    def hex(self) -> str:
        return f"0x{self.raw:x}"


def _bit(raw: int, index: int) -> bool:
    return bool((raw >> index) & 1)


def parse_throttled(text):
    """Decode 'throttled=0x50000' (or a bare '0x50000') into a ThrottleStatus."""
    if not isinstance(text, str):
        raise ValueError("vcgencmd produced no output")
    token = text.strip().rsplit("=", 1)[-1].strip().lower()
    match = _WORD_RE.match(token)
    if not match:
        raise ValueError(f"unparseable get_throttled output: {text!r}")
    raw = int(match.group(1), 16)
    return ThrottleStatus(
        raw=raw,
        undervoltage_now=_bit(raw, UNDERVOLTAGE_NOW_BIT),
        freq_capped_now=_bit(raw, FREQ_CAPPED_NOW_BIT),
        throttled_now=_bit(raw, THROTTLED_NOW_BIT),
        soft_temp_now=_bit(raw, SOFT_TEMP_NOW_BIT),
        undervoltage_ever=_bit(raw, UNDERVOLTAGE_EVER_BIT),
        freq_capped_ever=_bit(raw, FREQ_CAPPED_EVER_BIT),
        throttled_ever=_bit(raw, THROTTLED_EVER_BIT),
        soft_temp_ever=_bit(raw, SOFT_TEMP_EVER_BIT),
    )


# ------------------------------------------------------- command plumbing
@dataclass(frozen=True)
class CommandResult:
    rc: int
    stdout: str
    stderr: str


class SubprocessRunner:
    """The only place this program touches the system. Fixed argv, no shell."""

    def __init__(self, timeout=COMMAND_TIMEOUT_SECONDS):
        self.timeout = timeout

    def run(self, argv):
        try:
            proc = subprocess.run(
                list(argv),
                stdin=subprocess.DEVNULL,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return CommandResult(127, "", f"{type(exc).__name__}: {exc}")
        return CommandResult(proc.returncode, proc.stdout or "", proc.stderr or "")


def _default_emit(line):
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def _blank_service_record():
    return {"attempts": [], "gave_up": False, "last_attempt": None, "healthy_since": None}


# --------------------------------------------------------------- the guard
class PowerLoadGuard:
    def __init__(self, runner=None, clock=time.time, interval=PRODUCTION_INTERVAL_SECONDS,
                 dry_run=False, state_dir=STATE_DIR, emit=None):
        self.runner = runner if runner is not None else SubprocessRunner()
        self.clock = clock
        self.interval = float(interval)
        self.dry_run = bool(dry_run)
        self.state_dir = state_dir
        self.state_path = os.path.join(state_dir, STATE_FILENAME)
        self._emit = emit if emit is not None else _default_emit
        self.state = self._load_state()

    # -- events ----------------------------------------------------------
    def emit(self, event, **payload):
        """One line of JSON. Payload keys are fixed in code; no user data flows here."""
        record = {"ts": round(float(self.clock()), 3), "event": event,
                  "service": EVENT_SOURCE, "dry_run": self.dry_run}
        record.update(payload)
        self._emit(json.dumps(record, sort_keys=True, separators=(",", ":")))

    def log_startup(self):
        self.emit("startup", interval_seconds=self.interval,
                  required=list(REQUIRED_SERVICES), optional=list(OPTIONAL_SERVICES),
                  cooldown_seconds=RESTART_COOLDOWN_SECONDS,
                  max_attempts=RESTART_MAX_ATTEMPTS,
                  window_seconds=RESTART_WINDOW_SECONDS,
                  state_dir=self.state_dir,
                  shed_latched=self.state["shed_latched"])

    # -- state -----------------------------------------------------------
    def _load_state(self):
        state = {"shed_latched": False, "seen_undervoltage_ever": False,
                 "shed_pending": False, "shed": [], "not_loaded_reported": [],
                 "services": {unit: _blank_service_record() for unit in MANAGED_SERVICES}}
        try:
            with open(self.state_path, encoding="utf-8") as fh:
                stored = json.load(fh)
        except (OSError, ValueError):
            return state
        if not isinstance(stored, dict):
            return state
        state["shed_latched"] = bool(stored.get("shed_latched"))
        state["seen_undervoltage_ever"] = bool(stored.get("seen_undervoltage_ever"))
        state["shed_pending"] = bool(stored.get("shed_pending"))
        state["shed"] = [u for u in stored.get("shed", []) if u in OPTIONAL_SERVICES]
        state["not_loaded_reported"] = [u for u in stored.get("not_loaded_reported", [])
                                        if u in MANAGED_SERVICES]
        for unit, rec in (stored.get("services") or {}).items():
            if unit not in MANAGED_SERVICES or not isinstance(rec, dict):
                continue
            attempts = [float(t) for t in rec.get("attempts", [])
                        if isinstance(t, (int, float))]
            state["services"][unit] = {
                "attempts": attempts[-RESTART_MAX_ATTEMPTS:],
                "gave_up": bool(rec.get("gave_up")),
                "last_attempt": rec.get("last_attempt"),
                "healthy_since": rec.get("healthy_since"),
            }
        return state

    def _save_state(self):
        """Bounded by construction: 6 fixed units, <=3 attempt stamps each."""
        if self.dry_run:
            return
        for rec in self.state["services"].values():
            rec["attempts"] = rec["attempts"][-RESTART_MAX_ATTEMPTS:]
        self.state["shed"] = sorted(set(self.state["shed"]) & set(OPTIONAL_SERVICES))
        self.state["not_loaded_reported"] = sorted(
            set(self.state["not_loaded_reported"]) & set(MANAGED_SERVICES))
        blob = json.dumps(self.state, sort_keys=True, separators=(",", ":"))
        tmp = self.state_path + ".tmp"
        try:
            os.makedirs(self.state_dir, exist_ok=True)
            with open(tmp, "w", encoding="utf-8") as fh:
                fh.write(blob)
            os.replace(tmp, self.state_path)
        except OSError as exc:
            self.emit("command_error", operation="save_state", detail=str(exc))

    # -- reads -----------------------------------------------------------
    def read_throttled(self):
        result = self.runner.run([VCGENCMD, "get_throttled"])
        if result.rc != 0:
            self.emit("command_error", operation="get_throttled", rc=result.rc,
                      detail=result.stderr.strip()[:200])
            return None
        try:
            return parse_throttled(result.stdout)
        except ValueError as exc:
            self.emit("command_error", operation="parse_throttled", rc=0, detail=str(exc)[:200])
            return None

    def service_state(self, unit):
        """(ActiveState, UnitFileState, LoadState), or three Nones on failure.

        LoadState is the only field that says whether the unit exists at all:
        `systemctl show` exits 0 for a name that is not installed, reporting
        ActiveState=inactive and an empty UnitFileState.
        """
        if unit not in MANAGED_SERVICES:
            raise ValueError(f"unit outside the managed allowlist: {unit!r}")
        result = self.runner.run([SYSTEMCTL, "show", unit, "--property=ActiveState",
                                  "--property=LoadState",
                                  "--property=UnitFileState", "--no-pager"])
        if result.rc != 0:
            self.emit("command_error", operation="show", unit=unit, rc=result.rc,
                      detail=result.stderr.strip()[:200])
            return (None, None, None)
        fields = {}
        for line in result.stdout.splitlines():
            if "=" in line:
                key, _, value = line.partition("=")
                fields[key.strip()] = value.strip()
        return (fields.get("ActiveState"), fields.get("UnitFileState"),
                fields.get("LoadState"))

    def _is_loaded(self, unit, load_state):
        """False for a unit systemd does not have loaded. Reported once per boot."""
        if load_state == "loaded":
            return True
        if unit not in self.state["not_loaded_reported"]:
            self.state["not_loaded_reported"].append(unit)
            self.emit("command_error", operation="unit_not_loaded", unit=unit,
                      load_state=load_state if load_state is not None else "missing",
                      detail="unit is not loaded on this host; skipped for this boot")
        return False

    # -- mutations -------------------------------------------------------
    def _mutate(self, verb, unit, allowed_units):
        if verb not in ALLOWED_VERBS:
            raise ValueError(f"verb outside the allowlist: {verb!r}")
        if unit not in allowed_units:
            raise ValueError(f"unit outside the {verb} allowlist: {unit!r}")
        if self.dry_run:
            return CommandResult(0, "", "")
        return self.runner.run([SYSTEMCTL, verb, unit])

    def stop_service(self, unit):
        """Stop an optional load. Refuses every other unit, by name."""
        return self._mutate("stop", unit, OPTIONAL_SERVICES)

    def restart_service(self, unit):
        return self._mutate("restart", unit, MANAGED_SERVICES)

    # -- one cycle -------------------------------------------------------
    def sample(self):
        status = self.read_throttled()
        undervoltage_now = bool(status and status.undervoltage_now)
        # A newly observed sticky bit counts once per boot; it stays set until
        # the next boot, so re-acting on it every cycle would be a stop loop.
        new_historical = bool(
            status and status.undervoltage_ever and not self.state["seen_undervoltage_ever"]
        )

        shed = []
        trigger = None
        if undervoltage_now or new_historical:
            trigger = "current" if undervoltage_now else "historical_transition"
            self.emit("undervoltage_detected", trigger=trigger,
                      throttled=status.hex, undervoltage_now=undervoltage_now,
                      undervoltage_ever=status.undervoltage_ever)
        # An unfinished shed is retried on later cycles whatever the rail now
        # reads: the power event already happened, and the sticky bit alone
        # would never trigger a second attempt.
        if trigger is not None or self.state["shed_pending"]:
            shed, complete = self._shed_optional_loads(retry=trigger is None)
            # Only record the sticky bit as handled once the shed is confirmed.
            if complete and status is not None and status.undervoltage_ever:
                self.state["seen_undervoltage_ever"] = True

        suppressed = undervoltage_now or status is None
        restarted = [] if suppressed else self._restart_pass(undervoltage_now)
        self._observe_health(suppress_events=False)

        self.emit("sample_heartbeat",
                  throttled=status.hex if status else None,
                  undervoltage_now=undervoltage_now,
                  undervoltage_ever=bool(status and status.undervoltage_ever),
                  throttled_now=bool(status and status.throttled_now),
                  throttled_ever=bool(status and status.throttled_ever),
                  restarts_suppressed=suppressed,
                  shed_latched=self.state["shed_latched"],
                  shed_pending=self.state["shed_pending"],
                  shed=sorted(self.state["shed"]),
                  restarted=restarted)
        self._save_state()
        return {"throttled": status.hex if status else None,
                "undervoltage_now": undervoltage_now, "shed": shed,
                "restarted": restarted, "restarts_suppressed": suppressed}

    def _shed_optional_loads(self, retry=False):
        """Stop optional load and latch only after every unit is confirmed safe.

        A failed/unknown `show` or failed `stop` remains pending, so the next
        5-second cycle retries it.  A unit that is not installed is already
        non-runnable and therefore does not block completion.
        """
        stopped = []
        pending = []
        for unit in OPTIONAL_SERVICES:
            active, _file_state, load_state = self.service_state(unit)
            if active is None:
                pending.append(unit)
                continue
            if not self._is_loaded(unit, load_state):
                continue
            if active != "active":
                continue
            result = self.stop_service(unit)
            if result.rc == 0:
                stopped.append(unit)
                self.state["shed"] = sorted(set(self.state["shed"]) | {unit})
            else:
                pending.append(unit)
                self.emit("command_error", operation="stop", unit=unit, rc=result.rc,
                          detail=result.stderr.strip()[:200])

        complete = not pending
        self.state["shed_pending"] = not complete
        if complete:
            self.state["shed_latched"] = True
        self.emit("load_shed", stopped=sorted(stopped), pending=sorted(pending),
                  complete=complete, latched=self.state["shed_latched"],
                  retry=bool(retry), shed=sorted(self.state["shed"]))
        return stopped, complete

    def _restart_pass(self, undervoltage_now):
        restarted = []
        for unit in MANAGED_SERVICES:
            active, file_state, load_state = self.service_state(unit)
            if active is None:
                continue
            if not self._is_loaded(unit, load_state):
                continue
            if active == "active" or active == "activating":
                continue
            if file_state in _UNRESTARTABLE_FILE_STATES:
                continue
            if unit in OPTIONAL_SERVICES:
                # Optional load comes back only on an operator's say-so. A
                # partially completed shed is also a hard restart barrier.
                if (self.state["shed_latched"] or self.state["shed_pending"]
                        or unit in self.state["shed"]):
                    continue
                if file_state != "enabled":
                    continue
            if self._try_restart(unit, reason=active):
                restarted.append(unit)
        return restarted

    def _try_restart(self, unit, reason):
        now = float(self.clock())
        rec = self.state["services"][unit]
        if rec["gave_up"]:
            return False
        rec["attempts"] = [t for t in rec["attempts"] if now - t < RESTART_WINDOW_SECONDS]
        if rec["last_attempt"] is not None and now - rec["last_attempt"] < RESTART_COOLDOWN_SECONDS:
            return False
        if len(rec["attempts"]) >= RESTART_MAX_ATTEMPTS:
            rec["gave_up"] = True
            self.emit("restart_give_up", unit=unit, attempts=len(rec["attempts"]),
                      window_seconds=RESTART_WINDOW_SECONDS, state=reason)
            return False
        rec["attempts"].append(now)
        rec["last_attempt"] = now
        result = self.restart_service(unit)
        if result.rc == 0:
            self.emit("service_restart", unit=unit, reason=reason,
                      attempt=len(rec["attempts"]))
            return True
        self.emit("restart_failed", unit=unit, reason=reason, rc=result.rc,
                  attempt=len(rec["attempts"]), detail=result.stderr.strip()[:200])
        return False

    def _observe_health(self, suppress_events=False):
        """Sustained active observation clears a unit's attempt history."""
        now = float(self.clock())
        for unit in MANAGED_SERVICES:
            rec = self.state["services"][unit]
            active, _file_state, load_state = self.service_state(unit)
            if active is None or not self._is_loaded(unit, load_state):
                rec["healthy_since"] = None
                continue
            if active != "active":
                rec["healthy_since"] = None
                continue
            if rec["healthy_since"] is None:
                rec["healthy_since"] = now
                continue
            healthy_for = now - rec["healthy_since"]
            if healthy_for < HEALTHY_RESET_SECONDS:
                continue
            if rec["attempts"] or rec["gave_up"]:
                rec["attempts"] = []
                rec["gave_up"] = False
                rec["last_attempt"] = None
                if not suppress_events:
                    self.emit("recovery_observed", unit=unit,
                              healthy_for_seconds=round(healthy_for, 1),
                              history="cleared")

    # -- loop ------------------------------------------------------------
    def run_forever(self, sleep=time.sleep, max_cycles=None):
        cycles = 0
        while max_cycles is None or cycles < max_cycles:
            self.sample()
            cycles += 1
            sleep(self.interval)
        return cycles


# ------------------------------------------------------------------- CLI
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        prog=EVENT_SOURCE,
        description="Shed optional Pi 5 load on undervoltage. Never powers the host down.")
    parser.add_argument("--once", action="store_true", help="run a single cycle and exit")
    parser.add_argument("--dry-run", action="store_true",
                        help="decide and log, mutate nothing")
    parser.add_argument("--interval", type=float, default=PRODUCTION_INTERVAL_SECONDS,
                        help="seconds between samples (default: %(default)s)")
    parser.add_argument("--state-dir", default=STATE_DIR,
                        help="bounded runtime state directory (default: %(default)s)")
    args = parser.parse_args(argv)
    if not args.interval > 0:
        parser.error("--interval must be greater than zero")
    return args


def main(argv=None, runner=None, clock=None, emit=None):
    args = parse_args(argv)
    guard = PowerLoadGuard(
        runner=runner if runner is not None else SubprocessRunner(),
        clock=clock if clock is not None else time.time,
        interval=args.interval,
        dry_run=args.dry_run,
        state_dir=args.state_dir,
        emit=emit,
    )
    guard.log_startup()
    if args.once:
        guard.sample()
    else:
        guard.run_forever()
    return 0


if __name__ == "__main__":
    sys.exit(main())
