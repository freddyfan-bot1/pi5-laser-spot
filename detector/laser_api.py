"""Read-only HTTP API for the latest laser-spot result.

Standard library only (no Flask on the Pi). Five read-only GET spellings,
four resources:
  GET /healthz
  GET /api/laser/latest
  GET /api/laser/frame.jpg?seq=N
  GET /quest or /quest/

There is no route that writes and no filesystem serving. The Quest panel is an
embedded constant, not a path supplied by the client. A JPEG is served only when the requested seq is
the currently stored seq, so a client can never pair a JSON result with a
different frame.
"""
from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, Optional
from urllib.parse import parse_qs, urlsplit

from laser_state import CONTRACT_VERSION, LatestStore
from quest_panel import panel_bytes

SERVER_TOKEN = "pi5-laser-spot/1"


class LaserHandler(BaseHTTPRequestHandler):
    # Bound by make_server.
    store: Optional[LatestStore] = None
    cfg: Dict[str, Any] = {}
    started_at: float = 0.0
    quiet: bool = True

    ROUTES = ("/healthz", "/api/laser/latest", "/api/laser/frame.jpg", "/quest", "/quest/")

    server_version = SERVER_TOKEN
    sys_version = ""
    protocol_version = "HTTP/1.1"

    # ---------------- plumbing ----------------

    def log_message(self, fmt, *args):  # noqa: A003 - stdlib signature
        if not self.quiet:
            super().log_message(fmt, *args)

    def _send(self, status: int, content_type: str, payload: bytes, extra: Optional[Dict[str, str]] = None):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
        # LAN read-only PoC: the Quest/browser client polls cross-origin.
        self.send_header("Access-Control-Allow-Origin", "*")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(payload)

    def _json(self, status: int, payload: Dict[str, Any], extra: Optional[Dict[str, str]] = None):
        body = json.dumps(payload, allow_nan=False).encode("utf-8")
        self._send(status, "application/json; charset=utf-8", body, extra)

    def _error(self, status: int, message: str, **fields: Any):
        self._json(status, {"error": message, **fields})

    # ---------------- routes ----------------

    def do_GET(self):  # noqa: N802 - stdlib signature
        parsed = urlsplit(self.path)
        route = parsed.path
        if route == "/healthz":
            return self._healthz()
        if route == "/api/laser/latest":
            return self._latest()
        if route == "/api/laser/frame.jpg":
            return self._frame(parsed.query)
        if route in ("/quest", "/quest/"):
            return self._quest_panel()
        return self._error(404, "not found")

    do_HEAD = do_GET

    def _healthz(self):
        store = self.store
        self._json(200, {
            "ok": True,
            "version": CONTRACT_VERSION,
            "service": SERVER_TOKEN,
            "seq": store.current_seq if store else 0,
            "source": self.cfg.get("source_name"),
            "uptime_s": round(time.time() - self.started_at, 3),
            "stale_threshold_ms": self.cfg.get("stale_ms"),
        })

    def _latest(self):
        if self.store is None:
            return self._error(503, "store unavailable")
        self._json(200, self.store.snapshot())

    def _quest_panel(self):
        self._send(200, "text/html; charset=utf-8", panel_bytes(), {
            "Content-Security-Policy": (
                "default-src 'self'; script-src 'unsafe-inline'; "
                "style-src 'unsafe-inline'; connect-src 'self'; "
                "frame-src http://*:8889; img-src 'self' data:; "
                "object-src 'none'; base-uri 'none'"
            ),
            "X-Content-Type-Options": "nosniff",
        })

    def _frame(self, query: str):
        if self.store is None:
            return self._error(503, "store unavailable")
        values = parse_qs(query, keep_blank_values=True).get("seq")
        if not values or len(values) != 1 or not values[0].isdigit():
            return self._error(400, "query parameter seq must be a single non-negative integer")
        requested = int(values[0])
        jpeg = self.store.jpeg_for_seq(requested)
        if jpeg is None:
            # Fail closed: never substitute a different frame for the one asked for.
            return self._error(
                409, "requested seq is not the current frame",
                requested_seq=requested, current_seq=self.store.current_seq,
            )
        self._send(200, "image/jpeg", jpeg, {"X-Laser-Seq": str(requested)})

    # ---------------- refusals ----------------

    def reject_write(self):
        self._error(405, "read-only API", allowed=["GET", "HEAD"])

    do_POST = reject_write
    do_PUT = reject_write
    do_DELETE = reject_write
    do_PATCH = reject_write


def make_server(store: LatestStore, cfg: Dict[str, Any], quiet: bool = True) -> ThreadingHTTPServer:
    """Build (but do not start) the API server bound per config."""
    handler = type("BoundLaserHandler", (LaserHandler,), {
        "store": store,
        "cfg": cfg,
        "started_at": time.time(),
        "quiet": quiet,
    })
    server = ThreadingHTTPServer((cfg["api_host"], int(cfg["api_port"])), handler)
    server.daemon_threads = True
    return server
