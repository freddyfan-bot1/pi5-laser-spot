"""RED-first tests for deployment artifacts: units, allowlist, config, snippet."""
import configparser
import json
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "detector"))

from laser_config import load_config  # noqa: E402

UNITS = {
    "web": "systemd/laser-simulator-web.service",
    "kiosk": "systemd/laser-simulator-kiosk.service",
    "detector": "systemd/laser-spot-detector.service",
}

# The only CJK font read-only confirmed present on the deployment Pi
# (package fonts-droid-fallback). This is a string contract about what is
# shipped, deliberately not a probe of the machine running the tests.
PI_CJK_FONT = "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf"

EXPECTED_ALLOWLIST = [
    "/opt/pi5-laser-spot/",
    "/etc/systemd/system/laser-simulator-web.service",
    "/etc/systemd/system/laser-simulator-kiosk.service",
    "/etc/systemd/system/laser-spot-detector.service",
    "/etc/mediamtx.yml",
]

# Anything on this list must never appear in a deployed or deploying artifact.
FORBIDDEN_TOKENS = [
    "pi5-camera-web",
    "pi-camera-rtsp",
    "cmdline.txt",
    "kanshi",
    "hailo",
    "apt-get install",
    "apt install",
    "pip install",
    "/cam2",
    "reboot",
    "ufw",
    "iptables",
    "sshd",
]


def read(rel):
    with open(os.path.join(ROOT, rel), "r", encoding="utf-8") as handle:
        return handle.read()


def env_text(rel):
    """All Environment= values. configparser collapses duplicate keys, systemd does not."""
    return " ".join(
        line.split("=", 1)[1].strip()
        for line in read(rel).splitlines()
        if line.strip().startswith("Environment=")
    )


def unit(rel):
    parser = configparser.ConfigParser(strict=False)
    parser.optionxform = str
    parser.read_string(read(rel))
    return parser


class TestFilesExist(unittest.TestCase):
    def test_all_shipped_artifacts_are_present(self):
        for rel in list(UNITS.values()) + [
            "web/index.html",
            "web/motion.js",
            "detector/laser_config.py",
            "detector/laser_exposure.py",
            "detector/laser_features.py",
            "detector/laser_diagnose.py",
            "detector/laser_text_cjk.py",
            "detector/laser_state.py",
            "detector/laser_overlay.py",
            "detector/laser_publish.py",
            "detector/laser_api.py",
            "detector/laser_main.py",
            "bin/static_server.py",
            "bin/wait_for_port.py",
            "config/detector.json",
            "deploy/allowlist.txt",
            "deploy/mediamtx_laser_path.yml",
            "deploy/deploy.sh",
        ]:
            self.assertTrue(os.path.isfile(os.path.join(ROOT, rel)), rel)


class TestAllowlist(unittest.TestCase):
    def test_allowlist_is_exactly_the_agreed_set(self):
        lines = [ln.strip() for ln in read("deploy/allowlist.txt").splitlines()
                 if ln.strip() and not ln.strip().startswith("#")]
        self.assertEqual(lines, EXPECTED_ALLOWLIST)

    def test_deploy_script_touches_nothing_outside_the_allowlist(self):
        script = read("deploy/deploy.sh")
        for token in FORBIDDEN_TOKENS:
            self.assertNotIn(token, script, f"deploy script mentions {token}")
        self.assertIn("/opt/pi5-laser-spot", script)
        self.assertIn("/etc/mediamtx.yml", script)

    def test_deploy_script_populates_every_directory_the_tests_read(self):
        # The deployed root must be self-testing: the Pi runs the suite from
        # /opt/pi5-laser-spot, so every directory the suite reads has to be
        # installed there. systemd/ was missed once, which left the deployed
        # tree failing its own artifact tests while the services ran fine.
        script = read("deploy/deploy.sh")
        for subdir in ("web", "detector", "bin", "config", "systemd", "tests"):
            self.assertRegex(
                script,
                rf'rsync[^\n]*"\$STAGE/{subdir}/"\s*"\$ROOT/{subdir}/"',
                f"deploy.sh does not install {subdir}/ into the deployed root",
            )

    def test_deploy_script_backs_up_and_validates_before_installing(self):
        script = read("deploy/deploy.sh")
        self.assertIn("--validate-conf", script)
        self.assertIn("manifest", script)
        self.assertIn("sha256sum", script)
        self.assertIn("ABSENT", script)
        self.assertIn("PRESENT", script)
        self.assertIn("set -euo pipefail", script)

    def test_no_artifact_mentions_a_forbidden_target(self):
        # Only the directories that are deployed or that do the deploying.
        for subdir in ("web", "detector", "bin", "config", "systemd", "deploy"):
            for root, _dirs, files in os.walk(os.path.join(ROOT, subdir)):
                for name in files:
                    if not name.endswith((".py", ".sh", ".service", ".yml", ".json", ".js", ".html")):
                        continue
                    rel = os.path.relpath(os.path.join(root, name), ROOT)
                    text = read(rel)
                    for token in ("pi5-camera-web", "cmdline.txt", "kanshi", "hailo",
                                  "apt-get install", "pip install"):
                        self.assertNotIn(token, text, f"{rel} mentions {token}")


class TestMediamtxSnippet(unittest.TestCase):
    def test_snippet_is_exactly_the_laser_publisher_path(self):
        self.assertEqual(read("deploy/mediamtx_laser_path.yml"), "  laser:\n    source: publisher\n")

    def test_snippet_does_not_touch_cam_paths(self):
        text = read("deploy/mediamtx_laser_path.yml")
        self.assertNotIn("cam", text)


class TestDetectorConfigFile(unittest.TestCase):
    def test_shipped_config_loads_and_targets_cam_in_laser_out(self):
        cfg = load_config(path=os.path.join(ROOT, "config/detector.json"))
        self.assertEqual(cfg["source_url"], "rtsp://127.0.0.1:8554/cam")
        self.assertEqual(cfg["publish_url"], "rtsp://127.0.0.1:8554/laser")
        self.assertEqual(cfg["api_port"], 8091)
        self.assertEqual(cfg["api_host"], "0.0.0.0")
        self.assertEqual(cfg["stale_ms"], 1000)

    def test_shipped_config_is_valid_json_object(self):
        data = json.loads(read("config/detector.json"))
        self.assertIsInstance(data, dict)

    def test_shipped_config_carries_the_low_load_profile(self):
        cfg = load_config(path=os.path.join(ROOT, "config/detector.json"))
        self.assertEqual((cfg["output_width"], cfg["output_height"]), (640, 640))
        self.assertEqual(cfg["output_fps"], 10)
        self.assertEqual(cfg["analysis_fps"], 5)
        self.assertLess(cfg["analysis_fps"], cfg["output_fps"],
                        "analysis must be decimated below the publish rate")

    def test_shipped_config_carries_the_small_target_arm_profile(self):
        """0.25 is explicit and tied to the current 8 mm live replay evidence.

        On the 34.67 s 8 mm catcher replay captured on 2026-12-15 at 5 fps,
        the retired profile measured 3/174 samples. The bounded small-target
        profile measured 138/174, including 27/28 repeated centre-dwell samples.
        These are detector-decision counts without ground truth, not accuracy.
        """
        data = json.loads(read("config/detector.json"))
        self.assertIn("arm_min_votes_frac", data,
                      "the profile must be shipped explicitly, not inherited")
        self.assertAlmostEqual(data["arm_min_votes_frac"], 0.25)
        self.assertAlmostEqual(data["arm_rel_threshold"], 0.25)
        self.assertAlmostEqual(data["arm_spot_exclusion_scale"], 0.80)

        cfg = load_config(path=os.path.join(ROOT, "config/detector.json"))
        self.assertAlmostEqual(cfg["arm_min_votes_frac"], 0.25)
        # The frame the counts above were measured in. If any of these move the
        # measured/aligned counts are no longer comparable to the ones quoted.
        self.assertAlmostEqual(cfg["arm_search_margin_px"], 45.0)
        self.assertEqual(cfg["arm_history_frames"], 2)
        self.assertEqual(cfg["output_fps"], 10)
        self.assertEqual(cfg["analysis_fps"], 5)
        self.assertEqual(cfg["stable_frames"], 3)
        self.assertAlmostEqual(cfg["min_alignment_confidence"], 0.20)
        self.assertLessEqual(cfg["offset_tolerance_px"], 6.0)  # never relaxed above 6.0; shipped profile tightened to 4.0 on 2026-12-18
        self.assertAlmostEqual(cfg["angle_tolerance_deg"], 2.5)

    def test_shipped_config_names_a_font_that_exists_on_the_pi(self):
        # Deployment prerequisite: the Pi has fonts-droid-fallback. An absolute
        # path is shipped rather than relying on probe order.
        cfg = load_config(path=os.path.join(ROOT, "config/detector.json"))
        from laser_text_cjk import FONT_CANDIDATES
        self.assertIsNotNone(cfg["overlay_font_path"])
        self.assertIn(cfg["overlay_font_path"], FONT_CANDIDATES)
        self.assertTrue(cfg["overlay_font_required"],
                        "the service must refuse to start rather than stream tofu")

    def test_shipped_config_names_the_exact_pi_font_path(self):
        # Being in FONT_CANDIDATES is not enough: a dev-host-only path (wqy)
        # satisfies that and still makes the Pi service fail to start, because
        # resolve_font_path() does not fall back to the probe list once an
        # absolute path is configured. The shipped string must be the Pi's.
        data = json.loads(read("config/detector.json"))
        self.assertEqual(data["overlay_font_path"], PI_CJK_FONT)
        self.assertIs(data["overlay_font_required"], True)

    def test_shipped_config_does_not_name_a_dev_host_only_font(self):
        data = json.loads(read("config/detector.json"))
        shipped = str(data["overlay_font_path"])
        for dev_only in ("wqy", "noto", "arphic"):
            self.assertNotIn(dev_only, shipped.lower(),
                             f"{dev_only} is not confirmed on the deployment Pi")

    def test_readme_and_shipped_config_agree_on_the_font_path(self):
        self.assertIn(PI_CJK_FONT, read("README.md"))
        self.assertEqual(json.loads(read("config/detector.json"))["overlay_font_path"],
                         PI_CJK_FONT)

    def test_shipped_config_has_no_green_spot_keys_left(self):
        data = json.loads(read("config/detector.json"))
        for key in ("hsv_lower", "hsv_upper", "min_green_dominance",
                    "observed_center_normalized", "center_hit_tolerance_normalized"):
            self.assertNotIn(key, data, key)


class TestRequirements(unittest.TestCase):
    def test_requirements_file_lists_the_runtime_dependencies(self):
        text = read("requirements.txt").lower()
        for package in ("opencv", "numpy", "pillow"):
            self.assertIn(package, text, package)

    def test_requirements_does_not_pull_in_a_machine_learning_stack(self):
        text = read("requirements.txt").lower()
        for banned in ("torch", "tensorflow", "ultralytics", "yolo", "onnx"):
            self.assertNotIn(banned, text, f"{banned} is out of scope for this detector")


class TestReadmeHonesty(unittest.TestCase):
    def setUp(self):
        self.readme = read("README.md")

    def test_readme_states_this_is_a_simulated_screen_poc(self):
        lowered = self.readme.lower()
        self.assertIn("poc", lowered)
        self.assertIn("simulat", lowered)

    def test_readme_states_the_a_equals_x_b_equals_y_contract_is_not_a_real_knob(self):
        self.assertIn("A", self.readme)
        lowered = self.readme.lower()
        self.assertIn("knob", lowered)
        self.assertTrue("not" in lowered and "real" in lowered)

    def test_readme_states_an_unrecognisable_real_frame_must_be_refused(self):
        lowered = self.readme.lower()
        self.assertIn("無法判定", self.readme)
        self.assertIn("refus", lowered)

    def test_readme_documents_the_font_prerequisite(self):
        self.assertIn("overlay_font_path", self.readme)
        self.assertIn("DroidSansFallbackFull.ttf", self.readme)

    def test_readme_no_longer_documents_the_retired_green_spot_contract(self):
        for token in ("HIT", "green spot", "CENTER reticle"):
            self.assertNotIn(token, self.readme, f"{token} is the retired contract")


class TestUnits(unittest.TestCase):
    def test_every_unit_runs_as_freddyfan_and_restarts_safely(self):
        for key, rel in UNITS.items():
            parser = unit(rel)
            svc = parser["Service"]
            self.assertEqual(svc["User"], "freddyfan", key)
            self.assertIn(svc["Restart"], ("always", "on-failure"), key)
            self.assertGreaterEqual(int(svc["RestartSec"]), 2, key)
            # restart throttling, so a crash loop is visible instead of endless
            self.assertIn("StartLimitIntervalSec", parser["Unit"], key)
            self.assertIn("StartLimitBurst", parser["Unit"], key)
            self.assertIn("multi-user.target", parser["Install"]["WantedBy"], key)

    def test_every_unit_has_baseline_hardening(self):
        for key, rel in UNITS.items():
            svc = unit(rel)["Service"]
            self.assertEqual(svc["NoNewPrivileges"], "yes", key)
            self.assertIn(svc["ProtectSystem"], ("strict", "full"), key)
            self.assertIn("ProtectKernelTunables", svc, key)
            self.assertIn("ProtectKernelModules", svc, key)
            self.assertIn("ProtectControlGroups", svc, key)
            self.assertIn("RestrictNamespaces", svc, key)
            self.assertIn("LockPersonality", svc, key)
            self.assertEqual(svc["SystemCallArchitectures"], "native", key)

    def test_web_service_serves_the_static_stage_on_loopback_8090(self):
        svc = unit(UNITS["web"])["Service"]
        self.assertIn("/opt/pi5-laser-spot/bin/static_server.py", svc["ExecStart"])
        self.assertIn("127.0.0.1", svc["ExecStart"])
        self.assertIn("8090", svc["ExecStart"])
        self.assertNotIn("0.0.0.0", svc["ExecStart"])

    def test_kiosk_service_waits_for_the_web_service_and_uses_wayland(self):
        parser = unit(UNITS["kiosk"])
        svc, uni = parser["Service"], parser["Unit"]
        self.assertIn("laser-simulator-web.service", uni["After"])
        self.assertIn("laser-simulator-web.service", uni.get("Requires", "") + uni.get("Wants", ""))
        env = env_text(UNITS["kiosk"])
        self.assertIn("WAYLAND_DISPLAY=wayland-0", env)
        self.assertIn("XDG_RUNTIME_DIR=/run/user/1000", env)
        self.assertIn("--ozone-platform=wayland", svc["ExecStart"])
        self.assertIn("--kiosk", svc["ExecStart"])
        self.assertIn("http://127.0.0.1:8090/", svc["ExecStart"])
        self.assertIn("wait_for_port.py", svc["ExecStartPre"])

    def test_kiosk_bypasses_the_debian_chromium_wrapper(self):
        """The Debian wrapper may inject V8 flags rejected by its own binary.

        Chromium 149 on the deployment Pi injected
        ``--js-flags=--no-decommit-pooled-pages`` from ``/usr/bin/chromium``;
        renderers rejected it and the long-running kiosk eventually white-screened.
        The dedicated kiosk must call the packaged real binary directly so only
        the explicitly reviewed unit flags enter this isolated service.
        """
        exec_start = unit(UNITS["kiosk"])["Service"]["ExecStart"]
        self.assertTrue(exec_start.startswith("/usr/lib/chromium/chromium "), exec_start)
        self.assertNotIn("/usr/bin/chromium", exec_start)

    def test_kiosk_document_url_is_versioned_for_the_shipped_stage(self):
        """A deployed Pi served the new page but Chromium rendered its cached
        old document. The kiosk must open a distinct, versioned document URL
        (first 12 hex of the shipped web/index.html sha256) instead of
        clearing the persistent profile/cache."""
        import hashlib
        with open(os.path.join(ROOT, "web", "index.html"), "rb") as fh:
            version = hashlib.sha256(fh.read()).hexdigest()[:12]
        tokens = unit(UNITS["kiosk"])["Service"]["ExecStart"].split()
        urls = [t for t in tokens if t.startswith("http://") or t.startswith("https://")]
        expected = "http://127.0.0.1:8090/index.html?v=" + version
        self.assertEqual(urls, [expected], tokens)
        self.assertEqual(tokens[-1], expected)

    def test_detector_service_subscribes_to_cam_and_cannot_open_a_camera_device(self):
        parser = unit(UNITS["detector"])
        svc, uni = parser["Service"], parser["Unit"]
        self.assertIn("/opt/pi5-laser-spot/detector/laser_main.py", svc["ExecStart"])
        self.assertIn("mediamtx.service", uni["After"])
        self.assertIn("LASER_SPOT_CONFIG=/opt/pi5-laser-spot/config/detector.json",
                      env_text(UNITS["detector"]))
        # No CSI/USB camera device is reachable: the detector may only read RTSP.
        self.assertEqual(svc["PrivateDevices"], "yes")
        self.assertNotIn("video", svc.get("SupplementaryGroups", ""))

    def test_kiosk_keeps_run_user_reachable_for_the_wayland_socket(self):
        # ProtectHome=yes makes /home, /root AND /run/user inaccessible, which
        # makes the Wayland socket unreachable (verified on the Pi: chromium
        # exits with "Failed to connect to Wayland display: Permission denied").
        svc = unit(UNITS["kiosk"])["Service"]
        self.assertEqual(svc["ProtectHome"], "read-only")
        self.assertIn("/run/user/1000", svc["ReadWritePaths"])
        self.assertEqual(svc["PrivateTmp"], "yes", "chromium needs a writable /tmp for its singleton socket")

    def test_non_kiosk_units_fully_protect_home(self):
        for key in ("web", "detector"):
            self.assertEqual(unit(UNITS[key])["Service"]["ProtectHome"], "yes", key)

    def test_no_unit_writes_outside_the_project_directory(self):
        for key, rel in UNITS.items():
            svc = unit(rel)["Service"]
            for path in svc.get("ReadWritePaths", "").split():
                self.assertTrue(path.startswith("/opt/pi5-laser-spot") or path.startswith("/run/user/1000"),
                                f"{key} writes to {path}")

    def test_no_unit_runs_as_root_or_grants_privileges(self):
        for key, rel in UNITS.items():
            text = read(rel)
            self.assertNotIn("User=root", text, key)
            self.assertNotIn("AmbientCapabilities", text, key)
            self.assertNotIn("PrivateUsers=no", text, key)
            self.assertNotIn("ExecStartPre=+", text, key)


class TestPseudocodeArtifact(unittest.TestCase):
    def test_pseudocode_shows_the_confidence_floor_before_alignment(self):
        # detector/laser_diagnose.py: out-of-tolerance findings report first;
        # otherwise confidence < min_alignment_confidence is undetermined
        # (low_confidence) and never reaches the stability / ALIGNED decision.
        import html
        import re
        page = read("artifacts/laser-line-edge-detection-pseudocode.html")
        code = html.unescape(re.sub(r"<[^>]+>", "", page))
        computed = code.index("confidence = 0.95 × ring.quality")
        floor = re.search(
            r"\n(\s*)if confidence < cfg\.min_alignment_confidence:[ \t]*(?:#[^\n]*)?\n"
            r"\1\s+return UNDETERMINED\(\"low_confidence\"\)",
            code,
        )
        self.assertIsNotNone(floor, "pseudocode omits the low_confidence floor")
        self.assertLess(computed, floor.start())
        self.assertLess(code.index("return PLEASE_ADJUST(findings, confidence)"),
                        floor.start())
        self.assertLess(floor.end(), code.index("UPDATE_STABILITY(corrected)"))
        self.assertLess(floor.end(), code.index("return ALIGNED(confidence)"))


class TestStaticServer(unittest.TestCase):
    def test_static_server_defaults_to_loopback_and_the_web_directory(self):
        text = read("bin/static_server.py")
        self.assertIn("127.0.0.1", text)
        self.assertIn("8090", text)
        self.assertIn("/opt/pi5-laser-spot/web", text)

    def test_static_server_is_read_only(self):
        text = read("bin/static_server.py")
        for name in ("do_POST", "do_PUT", "do_DELETE"):
            self.assertNotIn(f"def {name}", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
