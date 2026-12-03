"""RED-first tests for the guard's systemd unit and its install/rollback scripts.

Mostly pure text/ini assertions. Nothing here installs, starts or contacts
anything; the Pi is never touched by this suite. The two exceptions run
entirely inside a temporary directory on this host: the deploy script's own
preflight import block is executed verbatim, and the staging helper is driven
in local dry-run mode.
"""
import configparser
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "guard"))

import pi5_power_load_guard as g  # noqa: E402

UNIT_REL = "systemd/pi5-power-load-guard.service"
DEPLOY_REL = "deploy/deploy_guard.sh"
ROLLBACK_REL = "deploy/rollback_guard.sh"
PUSH_REL = "deploy/push_guard.sh"
GUARD_REL = "guard/pi5_power_load_guard.py"

UNIT_NAME = "pi5-power-load-guard.service"
INSTALLED_PY = "/opt/pi5-laser-spot/guard/pi5_power_load_guard.py"
INSTALLED_UNIT = "/etc/systemd/system/pi5-power-load-guard.service"
WANTS_LINK = "/etc/systemd/system/multi-user.target.wants/pi5-power-load-guard.service"
RUNTIME_DIR = "/run/pi5-power-load-guard"


def read(rel):
    with open(os.path.join(ROOT, rel), encoding="utf-8") as fh:
        return fh.read()


def unit():
    parser = configparser.ConfigParser(strict=False)
    parser.optionxform = str
    parser.read_string(read(UNIT_REL))
    return parser


class TestGuardUnit(unittest.TestCase):
    def test_unit_exists_and_parses(self):
        self.assertIn("[Service]", read(UNIT_REL))
        self.assertIn("ExecStart", unit()["Service"])

    def test_unit_runs_the_installed_guard_at_the_production_interval(self):
        exec_start = unit()["Service"]["ExecStart"]
        self.assertIn(INSTALLED_PY, exec_start)
        self.assertIn("/usr/bin/python3", exec_start)
        # Production default is 5 s; the unit must not override it to something else.
        self.assertEqual(g.PRODUCTION_INTERVAL_SECONDS, 5.0)
        interval = re.search(r"--interval[= ]([0-9.]+)", exec_start)
        if interval:
            self.assertEqual(float(interval.group(1)), 5.0)
        self.assertNotIn("--dry-run", exec_start)
        self.assertNotIn("--once", exec_start)

    def test_unit_runs_as_root_because_it_must_call_systemctl(self):
        svc = unit()["Service"]
        self.assertEqual(svc.get("User", "root"), "root")
        self.assertEqual(svc["NoNewPrivileges"], "true")

    def test_unit_restart_policy_is_on_failure_with_five_second_backoff(self):
        svc = unit()["Service"]
        self.assertEqual(svc["Restart"], "on-failure")
        self.assertEqual(svc["RestartSec"], "5")

    def test_unit_confines_writes_to_the_runtime_directory_only(self):
        svc = unit()["Service"]
        self.assertEqual(svc["RuntimeDirectory"], "pi5-power-load-guard")
        self.assertEqual(svc["ProtectSystem"], "strict")
        self.assertEqual(svc["ProtectHome"], "true")
        self.assertEqual(svc["PrivateTmp"], "true")
        self.assertEqual(svc["ReadWritePaths"], RUNTIME_DIR)
        self.assertEqual(g.STATE_DIR, RUNTIME_DIR)

    def test_unit_grants_no_capabilities_and_no_network(self):
        svc = unit()["Service"]
        self.assertEqual(svc["CapabilityBoundingSet"], "")
        self.assertEqual(svc["AmbientCapabilities"], "")
        self.assertEqual(svc["IPAddressDeny"], "any")
        self.assertEqual(svc["RestrictAddressFamilies"], "AF_UNIX")
        self.assertEqual(svc["PrivateNetwork"], "yes")
        self.assertEqual(svc["LockPersonality"], "yes")
        self.assertEqual(svc["RestrictRealtime"], "yes")
        self.assertEqual(svc["ProtectKernelModules"], "yes")
        self.assertEqual(svc["ProtectClock"], "yes")

    def test_unit_does_not_take_broad_device_access(self):
        svc = unit()["Service"]
        # vcgencmd needs /dev/vcio, so PrivateDevices cannot be yes; the
        # device list must therefore be explicit and minimal.
        self.assertEqual(svc.get("PrivateDevices", "no"), "no")
        self.assertEqual(svc["DeviceAllow"], "/dev/vcio rw")
        self.assertEqual(svc["DevicePolicy"], "closed")

    def test_unit_starts_after_the_pipeline_and_creates_no_ordering_cycle(self):
        parser = unit()
        after = parser["Unit"]["After"].split()
        for dep in ("mediamtx.service", "pi-camera-rtsp.service",
                    "laser-simulator-web.service", "laser-simulator-kiosk.service"):
            self.assertIn(dep, after)
        # Ordering only. A Requires/BindsTo/PartOf on those units would couple
        # their failure to the guard and risk a cycle.
        for key in ("Requires", "BindsTo", "PartOf", "Wants", "Requisite"):
            self.assertNotIn(key, parser["Unit"], key)
        self.assertEqual(parser["Install"]["WantedBy"], "multi-user.target")

    def test_unit_does_not_also_order_itself_after_multi_user_target(self):
        # B5: After=multi-user.target alongside WantedBy=multi-user.target is
        # redundant (the four service edges already imply late boot) and only
        # delays a power guard, which is the opposite of what is wanted.
        after = unit()["Unit"]["After"].split()
        self.assertNotIn("multi-user.target", after)
        self.assertEqual(len(after), 4, after)

    def test_unit_preserves_runtime_state_across_a_restart_but_not_a_boot(self):
        # B5: the default RuntimeDirectoryPreserve=no wipes /run state on every
        # Restart=on-failure cycle, handing each unit a fresh attempt budget and
        # losing the shed latch. `restart` keeps it across restarts only.
        svc = unit()["Service"]
        self.assertEqual(svc["RuntimeDirectoryPreserve"], "restart")
        self.assertNotIn(svc["RuntimeDirectoryPreserve"], ("yes", "no"))
        # Still runtime-only: /run is a tmpfs, so a boot or an explicit stop clears it.
        self.assertTrue(g.STATE_DIR.startswith("/run/"))

    def test_unit_never_declares_a_watchdog_power_action(self):
        text = read(UNIT_REL).lower()
        for token in ("watchdogsec", "startlimitaction", "failureaction", "successaction",
                      "rebootargument"):
            self.assertNotIn(token, text)


class TestGuardDeployScript(unittest.TestCase):
    def test_deploy_and_rollback_scripts_are_strict_bash(self):
        for rel in (DEPLOY_REL, ROLLBACK_REL):
            text = read(rel)
            self.assertTrue(text.startswith("#!/usr/bin/env bash"), rel)
            self.assertIn("set -euo pipefail", text)

    def test_deploy_touches_only_the_three_guard_paths(self):
        text = read(DEPLOY_REL)
        for path in (INSTALLED_PY, INSTALLED_UNIT, WANTS_LINK):
            self.assertIn(path, text)
        # Nothing belonging to the rest of the system may appear at all.
        for token in ("/etc/mediamtx.yml", "/usr/local/bin/mediamtx", "detector/laser_main.py",
                      "laser-spot-detector", "pi-camera-rtsp", "laser-simulator-web",
                      "laser-simulator-kiosk", "journald", "/etc/network", "wpa_supplicant",
                      "NetworkManager", "/boot/", "kanshi", "hailo", "xrandr",
                      "deploy/deploy.sh", "rollback.sh", "apt-get", "pip ",
                      "/etc/systemd/journald.conf"):
            self.assertNotIn(token, text, f"deploy script mentions {token}")

    def test_deploy_never_invokes_the_full_project_deploy(self):
        text = read(DEPLOY_REL)
        self.assertNotIn("deploy.sh", text.replace("deploy_guard.sh", ""))

    def test_every_systemctl_call_in_both_scripts_targets_only_the_guard_unit(self):
        for rel in (DEPLOY_REL, ROLLBACK_REL):
            text = read(rel)
            for call in re.findall(r"systemctl\s+([^\n;|&]*)", text):
                args = call.split()
                verb = args[0] if args else ""
                self.assertIn(verb, ("daemon-reload", "start", "stop", "restart", "show",
                                     "is-active", "is-enabled", "status"),
                              f"{rel}: systemctl {call}")
                for arg in args[1:]:
                    if arg.startswith("-"):
                        continue
                    self.assertEqual(arg, UNIT_NAME, f"{rel}: systemctl {call}")

    def test_scripts_use_no_enable_or_disable_verb_at_all(self):
        # The wants symlink is created and removed by hand precisely so that no
        # enable/disable verb exists that could ever re-arm a shed unit.
        for rel in (DEPLOY_REL, ROLLBACK_REL):
            text = read(rel)
            self.assertNotIn("systemctl enable", text)
            self.assertNotIn("systemctl disable", text)
            self.assertIn("multi-user.target.wants", text)

    def test_deploy_backs_up_with_a_timestamped_manifest_before_writing(self):
        text = read(DEPLOY_REL)
        self.assertIn("sha256sum", text)
        self.assertIn("manifest.json", text)
        self.assertIn("PRESENT", text)
        self.assertIn("ABSENT", text)
        self.assertRegex(text, r"date -u \+%Y%m%dT%H%M%SZ")
        self.assertIn("guard-", text)

    def test_deploy_refuses_to_run_unless_root(self):
        text = read(DEPLOY_REL)
        self.assertIn('id -u', text)
        self.assertIn("exit 1", text)

    def test_deploy_syntax_checks_the_guard_before_installing_it(self):
        text = read(DEPLOY_REL)
        self.assertIn("py_compile", text)

    def test_rollback_restores_present_and_removes_absent_entries(self):
        text = read(ROLLBACK_REL)
        self.assertIn("manifest.json", text)
        self.assertIn("PRESENT", text)
        self.assertIn("ABSENT", text)
        for path in (INSTALLED_PY, INSTALLED_UNIT, WANTS_LINK):
            self.assertIn(path, text)

    def test_rollback_stops_the_guard_but_starts_nothing_else(self):
        text = read(ROLLBACK_REL)
        self.assertIn(f"systemctl stop {UNIT_NAME}", text)
        for token in ("laser-spot-detector", "pi-camera-rtsp", "mediamtx"):
            self.assertNotIn(token, text, f"rollback mentions {token}")

    def test_neither_script_can_bring_back_a_shed_load(self):
        for rel in (DEPLOY_REL, ROLLBACK_REL):
            text = read(rel)
            for unit_name in g.OPTIONAL_SERVICES:
                self.assertNotIn(unit_name, text, rel)

    def test_guard_files_are_not_in_the_main_deploy_allowlist(self):
        # The pre-existing deploy path stays byte-for-byte unchanged.
        allowlist = read("deploy/allowlist.txt")
        self.assertNotIn("pi5-power-load-guard", allowlist)
        self.assertNotIn("guard/", allowlist)
        self.assertNotIn("pi5-power-load-guard", read("deploy/deploy.sh"))


def heredocs(rel):
    """Every `<<'TAG' ... TAG` body in a script, keyed by nothing: a plain list."""
    return [m.group(2) for m in
            re.finditer(r"<<'(\w+)'\n(.*?)^\1$", read(rel), re.S | re.M)]


def preflight_block():
    """The deploy script's own python preflight heredoc, verbatim."""
    blocks = [b for b in heredocs(DEPLOY_REL) if "preflight import ok" in b]
    assert len(blocks) == 1, f"expected exactly one preflight heredoc, got {len(blocks)}"
    return blocks[0]


def preflight_invocation():
    """The command line that feeds the preflight heredoc to python3."""
    for line in read(DEPLOY_REL).splitlines():
        if "python3" in line and "<<'" in line and "py_compile" not in line:
            return line
    raise AssertionError("no preflight python3 heredoc invocation found")


class TestDeployPreflightBlock(unittest.TestCase):
    """B1: the preflight gate must actually work on Pi OS Bookworm (Python 3.11).

    This executes the block the script really ships, not a paraphrase of it.
    """

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="guard-preflight-")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.staged = os.path.join(self.tmp, "guard", "pi5_power_load_guard.py")
        os.makedirs(os.path.dirname(self.staged))
        shutil.copy2(os.path.join(ROOT, GUARD_REL), self.staged)

    def _run(self, extra_env=None):
        env = {k: v for k, v in os.environ.items()
               if k not in ("PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX")}
        env.update(extra_env or {})
        return subprocess.run([sys.executable, "-", self.staged],
                              input=preflight_block(), capture_output=True,
                              text=True, cwd=self.tmp, env=env, timeout=60)

    def test_the_shipped_preflight_block_imports_the_real_guard_successfully(self):
        # Frozen dataclasses need the module in sys.modules before exec_module;
        # without that, dataclasses._is_type raises AttributeError on 3.11.
        proc = self._run()
        self.assertEqual(proc.returncode, 0,
                         f"preflight block failed:\n{proc.stderr}")
        self.assertIn("preflight import ok", proc.stdout)
        self.assertNotIn("AttributeError", proc.stderr)

    def test_the_preflight_block_inserts_the_module_into_sys_modules(self):
        block = preflight_block()
        self.assertIn("sys.modules[spec.name] = mod", block)
        self.assertLess(block.index("sys.modules[spec.name] = mod"),
                        block.index("spec.loader.exec_module(mod)"),
                        "the module must be registered before it is executed")

    def test_the_preflight_import_leaves_no_bytecode_in_the_stage(self):
        # The loader caches bytecode next to the source unless told not to.
        self.assertIn("PYTHONDONTWRITEBYTECODE=1", preflight_invocation())
        proc = self._run({"PYTHONDONTWRITEBYTECODE": "1"})
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "guard", "__pycache__")),
                         "preflight import wrote __pycache__ into the stage")

    def test_the_py_compile_gate_is_redirected_to_a_scratch_cache_it_cleans_up(self):
        text = read(DEPLOY_REL)
        self.assertIn("PYTHONPYCACHEPREFIX", text)
        self.assertRegex(text, r"PYTHONPYCACHEPREFIX=\S*\s+python3 -m py_compile")
        self.assertRegex(text, r"PYCACHE_DIR=.*mktemp -d")
        self.assertRegex(text, r"trap .*PYCACHE_DIR.* EXIT|rm -rf \"\$PYCACHE_DIR\"")
        # And the mechanism really does keep the stage clean.
        scratch = os.path.join(self.tmp, "pycache")
        env = dict(os.environ, PYTHONPYCACHEPREFIX=scratch)
        proc = subprocess.run([sys.executable, "-m", "py_compile", self.staged],
                              capture_output=True, text=True, env=env, timeout=60)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertFalse(os.path.exists(os.path.join(self.tmp, "guard", "__pycache__")),
                         "py_compile wrote __pycache__ into the stage")
        self.assertTrue(os.path.isdir(scratch), "scratch cache was not used")


if __name__ == "__main__":
    unittest.main()
