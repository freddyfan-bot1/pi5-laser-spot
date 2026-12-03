"""FFmpeg publisher for the annotated stream.

Annotated BGR frames are piped to FFmpeg on stdin and published as H.264 to
the MediaMTX `/laser` path only. The existing `/cam` and `/cam2` paths are
never written to; `laser_config` already refuses any publish_url that does not
end in `/laser`, and the builder asserts it again here.
"""
from __future__ import annotations

import shutil
from typing import Any, Dict, List, Optional


def build_ffmpeg_cmd(cfg: Dict[str, Any], width: int, height: int, ffmpeg: Optional[str] = None) -> List[str]:
    """Argument list (never a shell string) for the publisher process."""
    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        raise ValueError(f"invalid output geometry {width}x{height}")

    url = str(cfg["publish_url"])
    if not url.endswith("/laser"):
        raise ValueError("refusing to publish to anything other than the /laser path")

    binary = ffmpeg or shutil.which("ffmpeg") or "ffmpeg"
    fps = str(int(cfg["output_fps"]))
    encoder = str(cfg["encoder"])

    encode: List[str] = ["-c:v", encoder]
    if encoder == "libx264":
        # Low-latency, low-CPU settings; the Pi also publishes /cam concurrently.
        encode += ["-preset", "ultrafast", "-tune", "zerolatency"]
        # Windows VLC renders /laser grey/green while /cam is fine; /cam declares
        # BT.709 and /laser declared no colour description at all, so spell it
        # out. Baseline@3.0 covers 640x360@10fps, and repeated SPS/PPS plus
        # access unit delimiters give a decoder joining mid-stream the headers
        # and frame boundaries it needs. x264-only: not for h264_v4l2m2m.
        encode += [
            "-profile:v", "baseline",
            "-level", "3.0",
            "-color_range", "tv",
            "-colorspace", "bt709",
            "-color_primaries", "bt709",
            "-color_trc", "bt709",
            # The -color_* options above did not reach the SPS on the Pi's
            # ffmpeg/libx264 (colour_primaries=2, transfer_characteristics=2),
            # so restate the colour description as x264 parameters too.
            "-x264-params",
            "repeat-headers=1:aud=1:colorprim=bt709:transfer=bt709"
            ":colormatrix=bt709:fullrange=off",
            "-keyint_min", fps,
            "-sc_threshold", "0",
        ]
    encode += ["-pix_fmt", "yuv420p", "-b:v", str(cfg["bitrate"]), "-g", fps]

    return [
        binary,
        "-hide_banner",
        "-loglevel", "error",
        "-nostdin",
        # raw annotated frames on stdin
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{width}x{height}",
        "-r", fps,
        "-i", "-",
        "-an",
        *encode,
        "-rtsp_transport", str(cfg["rtsp_transport"]),
        "-f", "rtsp",
        url,
    ]
