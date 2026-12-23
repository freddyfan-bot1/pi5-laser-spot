"""Operator control server: loopback relay between the panel and the kiosk page."""
import http.client
import json
import os
import sys
import threading
import unittest
from urllib.parse import urlencode

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "bin"))

import sim_control_server as control  # noqa: E402

JSON = {"Content-Type": "application/json"}


class TestControlServer(unittest.TestCase):
    def setUp(self):
        self.rows = []
        self.server = control.make_server(0, control.Relay(log=self.rows.append))
        threading.Thread(target=self.server.serve_forever, args=(0.05,), daemon=True).start()
        self.addCleanup(self.server.server_close)
        self.addCleanup(self.server.shutdown)

    def call(self, method, path, body=None, headers=None):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.server_port, timeout=5)
        try:
            conn.request(method, path, body, headers or {})
            res = conn.getresponse()
            return res.status, dict(res.getheaders()), res.read()
        finally:
            conn.close()

    def post(self, command, headers=JSON):
        return self.call("POST", "/command", json.dumps(command), headers)[0]

    def poll(self, reply=None, events=(), now=0):
        query = {"page": "p", "status": json.dumps({"nowMs": now, "events": list(events)})}
        if reply:
            query.update(session=reply["session"], after=reply["latest"])
        status, headers, body = self.call("GET", "/poll?" + urlencode(query))
        self.assertEqual(status, 200)
        self.assertEqual(headers["Access-Control-Allow-Origin"], control.KIOSK_ORIGIN)
        return json.loads(body)

    def test_binds_loopback_only(self):
        self.assertEqual(self.server.server_address[0], "127.0.0.1")

    def test_commands_arrive_once_in_order_and_old_ones_never_replay(self):
        self.assertEqual(self.post({"type": "reset"}), 200)
        first = self.poll()
        self.assertEqual(first["commands"], [])
        knob = {"type": "knob", "knob": "A-X", "rotation": "CW"}
        self.post(knob)
        self.post({"type": "remove_plus"})
        second = self.poll(first)
        self.assertEqual(second["commands"], [knob, {"type": "remove_plus"}])
        self.assertEqual(self.poll(second)["commands"], [])
        stale = {"session": "previous-server", "latest": 0}
        self.assertEqual(self.poll(stale)["commands"], [])

    def test_bad_commands_and_cross_site_posts_are_refused(self):
        for bad in ({}, [], {"type": "auto", "enabled": 1},
                    {"type": "knob", "knob": "A-X", "rotation": "UP"},
                    {"type": "knob", "knob": ["A-X"], "rotation": "CW"}):
            self.assertEqual(self.post(bad), 400, bad)
        self.assertEqual(self.post({"type": "reset"}, {"Content-Type": "text/plain"}), 415)
        self.assertEqual(self.post({"type": "reset"}, {**JSON, "Host": "evil.example"}), 403)
        self.assertEqual(self.call("OPTIONS", "/command")[0], 501)
        self.assertEqual(self.call("GET", "/poll?page=p&status=%7B%7D")[0], 400)
        self.assertEqual(self.rows, [])

    def test_status_tracks_the_kiosk_and_events_are_logged_once(self):
        self.assertEqual(json.loads(self.call("GET", "/status")[2]),
                         {"online": False, "status": None})
        old = {"seq": 1, "type": "plus_removed", "atMs": 0}
        new = {"seq": 2, "type": "plus_restored", "atMs": 2000}
        self.poll(events=[old])
        self.poll(events=[old, new], now=2100)
        self.poll(events=[old, new], now=2300)
        self.assertEqual([row.get("event") for row in self.rows], ["plus_restored"])
        self.assertTrue(json.loads(self.call("GET", "/status")[2])["online"])

    def test_serves_the_panel(self):
        status, headers, body = self.call("GET", "/")
        self.assertEqual(status, 200)
        self.assertIn("text/html", headers["Content-Type"])
        self.assertIn("模擬器控制台", body.decode())


class TestDetectorIsolation(unittest.TestCase):
    def test_detector_never_mentions_the_simulator_control_or_its_state(self):
        folder = os.path.join(ROOT, "detector")
        names = [n for n in os.listdir(folder) if n.endswith(".py")]
        self.assertTrue(names)
        for name in names:
            with open(os.path.join(folder, name), encoding="utf-8") as handle:
                text = handle.read()
            for token in ("8092", "8090", "sim_control", "scenario.js", "opticalStage"):
                self.assertNotIn(token, text, name)


if __name__ == "__main__":
    unittest.main()
