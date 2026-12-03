#!/usr/bin/env python3
"""Read-only static server for the kiosk stage page.

Loopback only by default (127.0.0.1:8090): the stage is for the local Chromium
kiosk, not for the LAN. Serves exactly one directory, refuses anything that is
not a GET/HEAD, and never lists directories.
"""
from __future__ import annotations

import argparse
import os
import sys
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8090
DEFAULT_ROOT = "/opt/pi5-laser-spot/web"


class StageHandler(SimpleHTTPRequestHandler):
    server_version = "pi5-laser-stage/1"
    sys_version = ""
    protocol_version = "HTTP/1.1"
    quiet = True

    def log_message(self, fmt, *args):  # noqa: A003 - stdlib signature
        if not self.quiet:
            super().log_message(fmt, *args)

    def list_directory(self, path):
        self.send_error(404, "no directory listing")
        return None


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Serve the laser kiosk stage page.")
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--root", default=DEFAULT_ROOT)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)

    root = os.path.realpath(args.root)
    if not os.path.isdir(root):
        print(f"stage root does not exist: {root}", file=sys.stderr)
        return 2

    handler = type("BoundStageHandler", (StageHandler,), {"quiet": not args.verbose})
    server = ThreadingHTTPServer((args.host, args.port), handler)
    server.daemon_threads = True
    # Pin the served directory for every request.
    server.RequestHandlerClass = lambda *a, **kw: handler(*a, directory=root, **kw)
    print(f"stage server on http://{args.host}:{args.port}/ root={root}", flush=True)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
