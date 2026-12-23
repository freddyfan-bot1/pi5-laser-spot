#!/usr/bin/env python3
"""laser-spot-detector service entry point (IR-Catcher alignment).

Pipeline:

    rtsp://127.0.0.1:8554/cam  (subscribe only, never the CSI device)
        -> latest-frame reader thread (backlog is dropped, not queued)
        -> aspect-preserved 640x640 processing frame
        -> measure features + diagnose   (at analysis_fps)
        -> LatestStore (contract v2, seq + freshness)
        -> Chinese overlay from cached sprites
        -> JPEG bound to the same seq
        -> bounded queue -> FFmpeg stdin -> rtsp://127.0.0.1:8554/laser
        -> read-only HTTP API on :8091

Low-load profile: /laser is published at `output_fps` (10) while the four-factor
measurement runs at `analysis_fps` (5). Frames between measurements are still
annotated, reusing the most recent diagnosis; once that diagnosis ages past
`stale_ms` the store stops presenting it, so a frozen measurement can never
keep showing 已對準.

Failure behaviour: if the source stalls, results are published with
reason=source_lost so the API reports undetermined instead of replaying an old
diagnosis, and /laser keeps streaming an annotated black frame so the outage is
visible rather than silent.

Deployment prerequisite: a real CJK font. With `overlay_font_required` the
service refuses to start without one rather than stream tofu boxes.
"""
from __future__ import annotations

import os
import queue
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Dict, Optional, Tuple

# RTSP transport must be set before cv2 builds its FFmpeg capture.
os.environ.setdefault("OPENCV_FFMPEG_CAPTURE_OPTIONS", "rtsp_transport;tcp|max_delay;500000")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from laser_api import make_server  # noqa: E402
from laser_config import load_config  # noqa: E402
from laser_cross import CrossTracker  # noqa: E402
from laser_diagnose import AlignmentTracker  # noqa: E402
from laser_features import FeatureAnalyzer  # noqa: E402
from laser_overlay import draw_overlay  # noqa: E402
from laser_publish import build_ffmpeg_cmd  # noqa: E402
from laser_state import LatestStore  # noqa: E402
from laser_text_cjk import TextRenderer  # noqa: E402

FALLBACK_SIZE = (1280, 720)
SOURCE_STALL_S = 1.0
RECONNECT_BACKOFF_S = (0.5, 1.0, 2.0, 3.0, 5.0)
# Two frames in flight is enough to keep ffmpeg fed; more would only add latency.
PUBLISH_QUEUE_LIMIT = 2


def log(message: str) -> None:
    print(f"[laser-detector] {message}", flush=True)


def prepare_processing_frame(frame: np.ndarray, cfg) -> np.ndarray:
    """Return an aspect-preserved, letterboxed BGR processing frame."""
    if frame is None or not isinstance(frame, np.ndarray):
        raise ValueError("source frame must be a numpy array")
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.shape[0] <= 0 or frame.shape[1] <= 0:
        raise ValueError(f"invalid source frame shape {getattr(frame, 'shape', None)}")
    target_w = int(cfg["output_width"])
    target_h = int(cfg["output_height"])
    if frame.shape[1] == target_w and frame.shape[0] == target_h:
        return np.ascontiguousarray(frame)
    scale = min(target_w / float(frame.shape[1]), target_h / float(frame.shape[0]))
    resized_w = max(1, min(target_w, int(round(frame.shape[1] * scale))))
    resized_h = max(1, min(target_h, int(round(frame.shape[0] * scale))))
    resized = cv2.resize(frame, (resized_w, resized_h), interpolation=cv2.INTER_AREA)
    out = np.zeros((target_h, target_w, 3), dtype=frame.dtype)
    x = (target_w - resized_w) // 2
    y = (target_h - resized_h) // 2
    out[y:y + resized_h, x:x + resized_w] = resized
    return np.ascontiguousarray(out)


class AnalysisScheduler:
    """Decides which output ticks carry a measurement.

    Publishing at 10 fps while measuring at 5 fps is the whole low-load budget:
    the Hough fit is the expensive step and it runs half as often as the stream.
    """

    def __init__(self, cfg: Dict[str, Any]):
        output_fps = int(cfg["output_fps"])
        analysis_fps = max(1, int(cfg["analysis_fps"]))
        self.interval = max(1, int(round(output_fps / float(analysis_fps))))

    def should_analyse(self, tick: int) -> bool:
        return int(tick) % self.interval == 0


class FrameProcessor:
    """One frame in, one annotated frame out. No sockets, no subprocesses.

    Keeping this separate from the service loop is what makes the decimation,
    the diagnosis reuse and the stale behaviour testable without a camera.
    """

    def __init__(self, cfg: Dict[str, Any], store: LatestStore, renderer: TextRenderer,
                 tracker: Optional[AlignmentTracker] = None,
                 analyzer: Optional[FeatureAnalyzer] = None):
        self._cfg = cfg
        self._store = store
        self._renderer = renderer
        self._tracker = tracker or AlignmentTracker(cfg)
        # The one analysis entry point. `bin/offline_smoke.py` drives recorded
        # pixels through this same object, so there is no path the smoke run
        # takes that the service does not.
        self.analyzer = analyzer or FeatureAnalyzer(cfg)
        self._cross = CrossTracker(cfg) if cfg["cross_detection"]["enabled"] else None
        self._scheduler = AnalysisScheduler(cfg)
        self._jpeg_params = [int(cv2.IMWRITE_JPEG_QUALITY), int(cfg["jpeg_quality"])]
        self.analyses = 0
        self.last_status = "undetermined"

    @property
    def analysis_interval(self) -> int:
        return self._scheduler.interval

    def process(self, frame: np.ndarray, captured_at: float, tick: int) -> np.ndarray:
        """Annotate one frame, measuring only on the scheduled ticks."""
        if self._scheduler.should_analyse(tick):
            features = self.analyzer.measure(frame)
            diagnosis = self._tracker.update(features)
            cross = self._cross.update(frame, features) if self._cross else None
            snapshot = self._store.publish(features, diagnosis, frame.shape[1],
                                           frame.shape[0], captured_at, cross=cross)
            self.analyses += 1
            annotated = self._annotate(frame, snapshot)
            ok, buf = cv2.imencode(".jpg", annotated, self._jpeg_params)
            if ok:
                self._store.attach_jpeg(snapshot["seq"], buf.tobytes())
        else:
            # Reuse the most recent diagnosis. Reading it back from the store
            # rather than caching a dict is deliberate: the age is recomputed,
            # so a measurement that has gone stale stops being presented.
            snapshot = self._store.snapshot()
            annotated = self._annotate(frame, snapshot)

        self.last_status = snapshot["status"]
        return annotated

    def process_source_lost(self, frame: np.ndarray, now: float) -> np.ndarray:
        """Publish an explicit no-measurement result and annotate the outage."""
        features = self.analyzer.measure_source_lost()
        diagnosis = self._tracker.update(features)
        if self._cross:
            self._cross.reset()
        snapshot = self._store.publish(features, diagnosis,
                                       frame.shape[1], frame.shape[0], now)
        annotated = self._annotate(frame, snapshot)
        ok, buf = cv2.imencode(".jpg", annotated, self._jpeg_params)
        if ok:
            self._store.attach_jpeg(snapshot["seq"], buf.tobytes())
        self.last_status = snapshot["status"]
        return annotated

    def _annotate(self, frame: np.ndarray, snapshot: Dict[str, Any]) -> np.ndarray:
        return draw_overlay(frame, snapshot, self._store.trajectory(), self._cfg, self._renderer)


class LatestFrameReader(threading.Thread):
    """Keeps only the newest decoded frame; a slow consumer never builds a backlog."""

    def __init__(self, url: str):
        super().__init__(daemon=True, name="rtsp-reader")
        self._url = url
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._frame_id = 0
        self._captured_at = 0.0
        self._stop = threading.Event()
        self.reconnects = 0

    def latest(self) -> Tuple[Optional[np.ndarray], int, float]:
        with self._lock:
            return self._frame, self._frame_id, self._captured_at

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        attempt = 0
        while not self._stop.is_set():
            cap = cv2.VideoCapture(self._url, cv2.CAP_FFMPEG)
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            except Exception:  # pragma: no cover - property is backend dependent
                pass
            if not cap.isOpened():
                cap.release()
                delay = RECONNECT_BACKOFF_S[min(attempt, len(RECONNECT_BACKOFF_S) - 1)]
                log(f"source open failed, retrying in {delay}s: {self._url}")
                attempt += 1
                self.reconnects += 1
                self._stop.wait(delay)
                continue

            log(f"source opened: {self._url}")
            attempt = 0
            while not self._stop.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    log("source read failed, reconnecting")
                    self.reconnects += 1
                    break
                now = time.time()
                with self._lock:
                    self._frame = frame
                    self._frame_id += 1
                    self._captured_at = now
            cap.release()


class FfmpegPublisher:
    """Feeds annotated frames to FFmpeg, dropping frames instead of blocking."""

    def __init__(self, cfg, width: int, height: int):
        self._cfg = cfg
        self._width = width
        self._height = height
        self.queue_limit = PUBLISH_QUEUE_LIMIT
        self._queue: queue.Queue = queue.Queue(maxsize=self.queue_limit)
        self._stop = threading.Event()
        self._proc: Optional[subprocess.Popen] = None
        self.dropped = 0
        self.restarts = 0
        self._thread = threading.Thread(target=self._run, daemon=True, name="ffmpeg-writer")

    @property
    def queue_size(self) -> int:
        return self._queue.qsize()

    def start(self) -> None:
        self._thread.start()

    def submit(self, frame: np.ndarray) -> None:
        try:
            self._queue.put_nowait(np.ascontiguousarray(frame))
        except queue.Full:
            self.dropped += 1

    def stop(self) -> None:
        self._stop.set()
        try:
            self._queue.put_nowait(None)
        except queue.Full:
            pass
        proc = self._proc
        if proc and proc.poll() is None:
            try:
                proc.stdin.close()
            except Exception:
                pass
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                proc.kill()

    def _spawn(self) -> subprocess.Popen:
        cmd = build_ffmpeg_cmd(self._cfg, self._width, self._height)
        log("ffmpeg: " + " ".join(cmd))
        return subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self._proc = self._spawn()
            except Exception as exc:  # pragma: no cover - needs a broken ffmpeg
                log(f"ffmpeg spawn failed: {exc}")
                self._stop.wait(2.0)
                continue
            try:
                while not self._stop.is_set():
                    frame = self._queue.get()
                    if frame is None:
                        return
                    if self._proc.poll() is not None:
                        raise BrokenPipeError("ffmpeg exited")
                    self._proc.stdin.write(frame.tobytes())
            except (BrokenPipeError, OSError, ValueError) as exc:
                if self._stop.is_set():
                    return
                self.restarts += 1
                log(f"ffmpeg pipe lost ({exc}); restarting publisher")
                try:
                    self._proc.kill()
                except Exception:
                    pass
                self._stop.wait(1.0)


def run(cfg) -> int:
    # Fail fast on a missing CJK font, before any stream is opened.
    renderer = TextRenderer(cfg)
    log(f"overlay font: {renderer.font_path} cjk={renderer.renders_cjk}")

    store = LatestStore(cfg, clock=time.time)
    reader = LatestFrameReader(cfg["source_url"])
    reader.start()

    # Wait briefly for the first frame to establish the source geometry. The
    # processing/publish geometry is fixed independently by the low-load profile.
    source_width, source_height = FALLBACK_SIZE
    deadline = time.monotonic() + 15.0
    while time.monotonic() < deadline:
        frame, frame_id, _ = reader.latest()
        if frame is not None:
            source_height, source_width = frame.shape[:2]
            break
        time.sleep(0.2)
    width = int(cfg["output_width"])
    height = int(cfg["output_height"])

    processor = FrameProcessor(cfg, store, renderer)
    log(
        f"source geometry {source_width}x{source_height}; "
        f"processing/output {width}x{height} @ {cfg['output_fps']}fps; "
        f"analysis {cfg['analysis_fps']}fps (every {processor.analysis_interval} frames)"
    )

    publisher = FfmpegPublisher(cfg, width, height)
    publisher.start()

    server = make_server(store, cfg)
    api_thread = threading.Thread(target=server.serve_forever, daemon=True, name="laser-api")
    api_thread.start()
    log(f"api listening on {cfg['api_host']}:{server.server_address[1]}")

    stopping = threading.Event()

    def handle_signal(signum, _frame):
        log(f"signal {signum} received, shutting down")
        stopping.set()

    signal.signal(signal.SIGTERM, handle_signal)
    signal.signal(signal.SIGINT, handle_signal)

    period = 1.0 / float(cfg["output_fps"])
    black = np.zeros((height, width, 3), dtype=np.uint8)
    last_frame_id = -1
    last_annotated: Optional[np.ndarray] = None
    tick = 0
    next_tick = time.monotonic()

    while not stopping.is_set():
        next_tick += period
        frame, frame_id, captured_at = reader.latest()
        now = time.time()
        fresh = frame is not None and frame_id != last_frame_id and (now - captured_at) <= SOURCE_STALL_S

        if fresh:
            last_frame_id = frame_id
            if frame.shape[0] != source_height or frame.shape[1] != source_width:
                log(f"source geometry changed to {frame.shape[1]}x{frame.shape[0]}; restarting")
                break
            processing_frame = prepare_processing_frame(frame, cfg)
            annotated = processor.process(processing_frame, captured_at, tick)
            last_annotated = annotated
            publisher.submit(annotated)
            tick += 1
            if tick % int(cfg["log_every"]) == 0:
                snapshot = store.snapshot()
                log(
                    f"seq={snapshot['seq']} status={snapshot['status']} "
                    f"findings={len(snapshot['findings'])} "
                    f"offset={snapshot['offset_px']} "
                    f"conf={snapshot['confidence']} "
                    f"reason={snapshot['diagnostics']['reason']} "
                    f"fps={snapshot['diagnostics']['detector_fps']} "
                    f"dropped={publisher.dropped} reconnects={reader.reconnects}"
                )
        elif frame is None or (now - captured_at) > SOURCE_STALL_S:
            # Source stalled: say so, never replay the last diagnosis as current.
            annotated = processor.process_source_lost(black, now)
            last_annotated = annotated
            publisher.submit(annotated)
        elif last_annotated is not None:
            # No new source frame yet: keep /laser at output_fps without
            # inventing a new result (seq must only advance on a measurement).
            publisher.submit(last_annotated)

        sleep_for = next_tick - time.monotonic()
        if sleep_for > 0:
            stopping.wait(sleep_for)
        else:
            next_tick = time.monotonic()

    log("stopping")
    reader.stop()
    publisher.stop()
    server.shutdown()
    server.server_close()
    return 0


def main(argv=None) -> int:
    cfg = load_config()
    log(f"config source={cfg['source_url']} publish={cfg['publish_url']} "
        f"tolerances offset={cfg['offset_tolerance_px']}px angle={cfg['angle_tolerance_deg']}deg "
        f"stable_frames={cfg['stable_frames']} stale_ms={cfg['stale_ms']}")
    return run(cfg)


if __name__ == "__main__":
    raise SystemExit(main())
