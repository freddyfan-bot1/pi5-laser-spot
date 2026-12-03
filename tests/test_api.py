"""RED-first tests for the read-only stdlib HTTP API."""
import json
import os
import socket
import sys
import threading
import unittest
import urllib.error
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "detector"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import ir_synth  # noqa: E402
from laser_api import LaserHandler, make_server  # noqa: E402
from laser_config import load_config  # noqa: E402
from laser_diagnose import diagnose  # noqa: E402
from laser_features import measure_features  # noqa: E402
from laser_state import CONTRACT_KEYS, CONTRACT_VERSION, LatestStore  # noqa: E402

W, H = 640, 360
CENTER = (320.0, 180.0)
JPEG_A = b"\xff\xd8\xff\xe0JPEG-A" + b"\x00" * 40 + b"\xff\xd9"
JPEG_B = b"\xff\xd8\xff\xe0JPEG-B" + b"\x11" * 40 + b"\xff\xd9"


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t

    def advance(self, s):
        self.t += s


def result_for(frame, configuration):
    """(features, diagnosis) measured from a synthetic frame."""
    features = measure_features(frame, configuration)
    return features, diagnose(features, configuration, stable_streak=9)


def aligned(configuration):
    return result_for(ir_synth.render_screen(center=CENTER), configuration)


def deviated(configuration, dx=30.0):
    return result_for(ir_synth.render_screen(center=CENTER, spot_offset=(dx, 0.0)), configuration)


def request(url, method="GET", data=None):
    req = urllib.request.Request(url, method=method, data=data)
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, dict(resp.headers), resp.read()
    except urllib.error.HTTPError as exc:
        return exc.code, dict(exc.headers), exc.read()


class ApiTestCase(unittest.TestCase):
    def setUp(self):
        self.clock = FakeClock()
        self.cfg = load_config(overrides={"api_host": "127.0.0.1", "api_port": 0})
        self.store = LatestStore(self.cfg, clock=self.clock)
        self.server = make_server(self.store, self.cfg)
        self.port = self.server.server_address[1]
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        self.base = f"http://127.0.0.1:{self.port}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


class TestBinding(unittest.TestCase):
    def test_production_config_binds_all_interfaces_on_8091(self):
        cfg = load_config()
        self.assertEqual(cfg["api_host"], "0.0.0.0")
        self.assertEqual(cfg["api_port"], 8091)

    def test_server_is_threaded_so_one_slow_client_cannot_block_polling(self):
        from socketserver import ThreadingMixIn
        cfg = load_config(overrides={"api_host": "127.0.0.1", "api_port": 0})
        server = make_server(LatestStore(cfg, clock=FakeClock()), cfg)
        try:
            self.assertIsInstance(server, ThreadingMixIn)
            self.assertEqual(server.address_family, socket.AF_INET)
        finally:
            server.server_close()


class TestHealthz(ApiTestCase):
    def test_healthz_reports_liveness_without_a_frame(self):
        status, headers, body = request(f"{self.base}/healthz")
        self.assertEqual(status, 200)
        self.assertIn("application/json", headers["Content-Type"])
        payload = json.loads(body)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["seq"], 0)
        self.assertEqual(payload["version"], CONTRACT_VERSION)
        self.assertIn("uptime_s", payload)

    def test_healthz_tracks_seq(self):
        self.store.publish(*aligned(self.cfg), W, H, self.clock(), JPEG_A)
        payload = json.loads(request(f"{self.base}/healthz")[2])
        self.assertEqual(payload["seq"], 1)


class TestLatest(ApiTestCase):
    def test_latest_returns_the_exact_contract(self):
        self.store.publish(*aligned(self.cfg), W, H, self.clock(), JPEG_A)
        status, headers, body = request(f"{self.base}/api/laser/latest")
        self.assertEqual(status, 200)
        self.assertIn("application/json", headers["Content-Type"])
        self.assertIn("no-store", headers.get("Cache-Control", ""))
        payload = json.loads(body)
        self.assertEqual(list(payload), list(CONTRACT_KEYS))
        self.assertTrue(payload["valid"])
        self.assertFalse(payload["stale"])
        self.assertEqual(payload["jpeg_url"], "/api/laser/frame.jpg?seq=1")
        for key in ("target_mm", "offset_mm", "calibration_id"):
            self.assertIsNone(payload[key], key)

    def test_latest_is_available_before_any_frame(self):
        status, _, body = request(f"{self.base}/api/laser/latest")
        self.assertEqual(status, 200)
        payload = json.loads(body)
        self.assertEqual(list(payload), list(CONTRACT_KEYS))
        self.assertFalse(payload["valid"])
        self.assertTrue(payload["stale"])

    def test_latest_follows_the_store_and_reports_age(self):
        self.store.publish(*deviated(self.cfg, dx=-30.0), W, H, self.clock(), JPEG_A)
        first = json.loads(request(f"{self.base}/api/laser/latest")[2])
        self.clock.advance(0.300)
        self.store.publish(*deviated(self.cfg, dx=30.0), W, H, self.clock(), JPEG_B)
        second = json.loads(request(f"{self.base}/api/laser/latest")[2])
        self.assertEqual(second["seq"], first["seq"] + 1)
        # The newest measurement is served, not the previous one.
        self.assertLess(first["offset_px"]["x"], -20.0)
        self.assertGreater(second["offset_px"]["x"], 20.0)
        self.clock.advance(1.500)
        third = json.loads(request(f"{self.base}/api/laser/latest")[2])
        self.assertEqual(third["seq"], second["seq"])
        self.assertTrue(third["stale"])
        self.assertFalse(third["valid"])
        self.assertEqual(third["age_ms"], 1500)

    def test_cross_origin_read_is_allowed_for_the_quest_client(self):
        _, headers, _ = request(f"{self.base}/api/laser/latest")
        self.assertEqual(headers.get("Access-Control-Allow-Origin"), "*")


class TestQuestPanel(ApiTestCase):
    def test_quest_route_serves_self_contained_operator_panel(self):
        status, headers, body = request(f"{self.base}/quest/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers["Content-Type"])
        self.assertIn("no-store", headers.get("Cache-Control", ""))
        text = body.decode("utf-8")
        self.assertIn("Quest 大字操作面板", text)
        self.assertIn("/api/laser/latest", text)
        self.assertIn("valid", text)
        self.assertIn("stale", text)
        self.assertIn("age_ms", text)
        self.assertIn("seq", text)
        self.assertNotIn("<script src=", text)
        self.assertNotIn("<link rel=", text)

    def test_quest_route_without_trailing_slash_is_usable(self):
        status, _, body = request(f"{self.base}/quest")
        self.assertEqual(status, 200)
        self.assertIn("Quest 大字操作面板", body.decode("utf-8"))

    def test_quest_panel_combines_live_webrtc_and_api_information(self):
        status, headers, body = request(f"{self.base}/quest/")
        self.assertEqual(status, 200)
        text = body.decode("utf-8")
        self.assertIn("即時影像與 API 監看", text)
        self.assertIn('id="live-video"', text)
        self.assertIn(":8889/${path}/", text)
        self.assertIn("setVideo('laser')", text)
        self.assertIn('id="raw-json"', text)
        self.assertIn("frame-src http://*:8889", headers.get("Content-Security-Policy", ""))


class TestFrameJpeg(ApiTestCase):
    def test_current_seq_returns_the_matching_jpeg(self):
        self.store.publish(*aligned(self.cfg), W, H, self.clock(), JPEG_A)
        status, headers, body = request(f"{self.base}/api/laser/frame.jpg?seq=1")
        self.assertEqual(status, 200)
        self.assertEqual(headers["Content-Type"], "image/jpeg")
        self.assertEqual(headers.get("X-Laser-Seq"), "1")
        self.assertEqual(body, JPEG_A)

    def test_jpeg_url_from_latest_round_trips(self):
        self.store.publish(*aligned(self.cfg), W, H, self.clock(), JPEG_A)
        payload = json.loads(request(f"{self.base}/api/laser/latest")[2])
        status, _, body = request(self.base + payload["jpeg_url"])
        self.assertEqual(status, 200)
        self.assertEqual(body, JPEG_A)

    def test_superseded_seq_fails_closed_and_never_serves_another_frame(self):
        self.store.publish(*aligned(self.cfg), W, H, self.clock(), JPEG_A)
        self.store.publish(*aligned(self.cfg), W, H, self.clock(), JPEG_B)
        status, headers, body = request(f"{self.base}/api/laser/frame.jpg?seq=1")
        self.assertIn(status, (404, 409))
        self.assertNotIn("image/jpeg", headers.get("Content-Type", ""))
        self.assertNotEqual(body, JPEG_A)
        self.assertNotEqual(body, JPEG_B)
        payload = json.loads(body)
        self.assertEqual(payload["requested_seq"], 1)
        self.assertEqual(payload["current_seq"], 2)
        self.assertIn("seq", payload["error"])

    def test_future_seq_fails_closed(self):
        self.store.publish(*aligned(self.cfg), W, H, self.clock(), JPEG_A)
        status, _, body = request(f"{self.base}/api/laser/frame.jpg?seq=99")
        self.assertIn(status, (404, 409))
        self.assertNotEqual(body, JPEG_A)

    def test_no_frame_yet_fails_closed(self):
        status, _, _ = request(f"{self.base}/api/laser/frame.jpg?seq=1")
        self.assertIn(status, (404, 409))

    def test_missing_or_malformed_seq_is_rejected(self):
        self.store.publish(*aligned(self.cfg), W, H, self.clock(), JPEG_A)
        for query in ("", "?seq=", "?seq=abc", "?seq=1.5", "?seq=-1", "?seq=../../etc/passwd"):
            status, _, body = request(f"{self.base}/api/laser/frame.jpg{query}")
            self.assertEqual(status, 400, f"query {query!r} gave {status}")
            self.assertNotEqual(body, JPEG_A)


class TestReadOnly(ApiTestCase):
    def test_write_methods_are_refused_and_change_nothing(self):
        self.store.publish(*aligned(self.cfg), W, H, self.clock(), JPEG_A)
        before = self.store.current_seq
        for method in ("POST", "PUT", "DELETE", "PATCH"):
            status, _, _ = request(f"{self.base}/api/laser/latest", method=method, data=b"{}")
            self.assertEqual(status, 405, f"{method} was not refused")
        self.assertEqual(self.store.current_seq, before)

    def test_route_table_exposes_only_read_endpoints(self):
        self.assertEqual(
            sorted(LaserHandler.ROUTES),
            ["/api/laser/frame.jpg", "/api/laser/latest", "/healthz", "/quest", "/quest/"],
        )
        for name in ("do_POST", "do_PUT", "do_DELETE", "do_PATCH"):
            handler = getattr(LaserHandler, name)
            self.assertIs(handler, LaserHandler.reject_write)

    def test_unknown_paths_are_404_and_leak_no_filesystem(self):
        for path in ("/", "/index.html", "/api", "/api/laser", "/etc/passwd",
                     "/../../etc/passwd", "/api/laser/frame.png"):
            status, _, body = request(f"{self.base}{path}")
            self.assertEqual(status, 404, path)
            self.assertNotIn(b"root:", body)

    def test_handler_does_not_inherit_a_static_file_server(self):
        from http.server import SimpleHTTPRequestHandler
        self.assertFalse(issubclass(LaserHandler, SimpleHTTPRequestHandler))


if __name__ == "__main__":
    unittest.main(verbosity=2)
