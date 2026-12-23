#!/usr/bin/env python3
"""Operator control server for simulator tests (loopback 127.0.0.1:8092).

Started by hand for a test session and stopped with Ctrl-C; it is not a service.
It serves the control panel to the operator's browser (through an SSH tunnel)
and relays its commands to the kiosk page, which polls for them. The stage
server on 8090 stays read-only.

    ssh -t -L 8092:127.0.0.1:8092 pi5 python3 /opt/pi5-laser-spot/bin/sim_control_server.py
    then open http://127.0.0.1:8092/

Commands and plus removed/restored events are printed as JSON lines with UTC
time. They are simulator ground truth: use them to score a recording, never as
detector input.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit

HOST = "127.0.0.1"
DEFAULT_PORT = 8092
KIOSK_ORIGIN = "http://127.0.0.1:8090"
PANEL = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                     "web", "control.html")
KNOBS = ("A-X", "A-Y", "B-X", "B-Y")
ROTATIONS = ("CW", "CCW")
MAX_BODY = 1024
MAX_COMMANDS = 200
KIOSK_ONLINE_S = 5.0


def parse_command(data):
    """Return the validated command, or None."""
    if not isinstance(data, dict):
        return None
    kind = data.get("type")
    if kind in ("remove_plus", "reset"):
        return {"type": kind}
    if kind == "auto" and isinstance(data.get("enabled"), bool):
        return {"type": kind, "enabled": data["enabled"]}
    if kind == "knob" and data.get("knob") in KNOBS and data.get("rotation") in ROTATIONS:
        return {"type": kind, "knob": data["knob"], "rotation": data["rotation"]}
    return None


def parse_status(text):
    """Decode the page's status; ValueError when the fields we log are malformed."""
    status = json.loads(text)
    try:
        float(status["nowMs"])
        for event in status["events"]:
            int(event["seq"]), float(event["atMs"]), str(event["type"])
    except (KeyError, TypeError) as exc:
        raise ValueError("bad status") from exc
    return status


def utc(epoch):
    stamp = datetime.datetime.fromtimestamp(epoch, datetime.timezone.utc)
    return stamp.isoformat(timespec="milliseconds")


class Relay:
    """Ordered command log plus the last status reported by the kiosk page."""

    def __init__(self, log=lambda row: print(json.dumps(row), flush=True)):
        self.session = uuid.uuid4().hex[:12]
        self._lock = threading.Lock()
        self._log = log
        self._commands = []
        self._latest = 0
        self._status = None
        self._seen_at = None
        self._page = None
        self._event_seq = 0

    def submit(self, command):
        with self._lock:
            self._latest += 1
            self._commands = (self._commands + [(self._latest, command)])[-MAX_COMMANDS:]
            self._log({"utc": utc(time.time()), "command": command})
            return self._latest

    def poll(self, page, session, after, status):
        with self._lock:
            self._status, self._seen_at = status, time.monotonic()
            self._log_events(page, status)
            pending = [] if session != self.session else [
                command for number, command in self._commands if number > after]
            return {"session": self.session, "latest": self._latest, "commands": pending}

    def _log_events(self, page, status):
        events = status["events"]
        if page != self._page:
            # First contact: whatever happened before this session is not ours.
            self._page = page
            self._event_seq = events[-1]["seq"] if events else 0
            return
        for event in events:
            if event["seq"] > self._event_seq:
                self._event_seq = event["seq"]
                age = (status["nowMs"] - event["atMs"]) / 1000.0
                self._log({"utc": utc(time.time() - age), "event": event["type"]})

    def status(self):
        with self._lock:
            online = (self._seen_at is not None
                      and time.monotonic() - self._seen_at < KIOSK_ONLINE_S)
            return {"online": online, "status": self._status if online else None}


class Handler(BaseHTTPRequestHandler):
    relay: Relay
    protocol_version = "HTTP/1.1"
    timeout = 30

    def log_message(self, fmt, *args):
        pass

    def _reply(self, code, body, kind="application/json", cors=False):
        payload = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        if cors:
            self.send_header("Access-Control-Allow-Origin", KIOSK_ORIGIN)
        self.end_headers()
        self.wfile.write(payload)

    def _local_host(self):
        """Reject DNS rebinding: only a loopback name may reach this server."""
        name = self.headers.get("Host", "").rsplit(":", 1)[0]
        if name in ("127.0.0.1", "localhost"):
            return True
        self.close_connection = True
        self._reply(403, {"error": "loopback only"})
        return False

    def do_GET(self):
        if not self._local_host():
            return
        url = urlsplit(self.path)
        if url.path == "/":
            with open(PANEL, "rb") as handle:
                self._reply(200, handle.read(), "text/html; charset=utf-8")
        elif url.path == "/status":
            self._reply(200, self.relay.status())
        elif url.path == "/poll":
            query = {key: values[0] for key, values in parse_qs(url.query).items()}
            try:
                reply = self.relay.poll(query["page"], query.get("session"),
                                        int(query.get("after", 0)),
                                        parse_status(query["status"]))
            except (KeyError, ValueError):
                self._reply(400, {"error": "bad poll"}, cors=True)
                return
            self._reply(200, reply, cors=True)
        else:
            self._reply(404, {"error": "not found"})

    def do_POST(self):
        # The body may stay unread on an error, so never reuse the connection.
        self.close_connection = True
        if not self._local_host():
            return
        # A JSON type forces a CORS preflight, which is never granted, so other
        # sites open in the operator's browser cannot send commands.
        if self.headers.get("Content-Type", "").split(";")[0].strip() != "application/json":
            self._reply(415, {"error": "application/json required"})
            return
        if self.path != "/command":
            self._reply(404, {"error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
            if not 0 < length <= MAX_BODY:
                raise ValueError("body size")
            command = parse_command(json.loads(self.rfile.read(length)))
        except ValueError:
            command = None
        if command is None:
            self._reply(400, {"error": "bad command"})
            return
        self._reply(200, {"id": self.relay.submit(command)})


def make_server(port=DEFAULT_PORT, relay=None):
    handler = type("BoundHandler", (Handler,), {"relay": relay or Relay()})
    server = ThreadingHTTPServer((HOST, port), handler)
    server.daemon_threads = True
    return server


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Simulator operator control server.")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    args = parser.parse_args(argv)
    server = make_server(args.port)
    print(f"control panel on http://{HOST}:{server.server_port}/ (Ctrl-C to stop)", flush=True)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
