#!/usr/bin/env python3
"""Block until a TCP port accepts a connection, or time out.

Used as ExecStartPre for the kiosk so Chromium never loads before the stage
server is listening (which would leave an error page on the physical screen).
"""
from __future__ import annotations

import argparse
import socket
import sys
import time


def wait(host: str, port: int, timeout: float, interval: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with socket.create_connection((host, port), timeout=1.0):
                return True
        except OSError:
            time.sleep(interval)
    return False


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Wait for a TCP port to accept connections.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--interval", type=float, default=0.5)
    args = parser.parse_args(argv)

    if wait(args.host, args.port, args.timeout, args.interval):
        return 0
    print(f"timed out waiting for {args.host}:{args.port}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
