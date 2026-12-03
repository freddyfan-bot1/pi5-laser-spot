"""RED-first tests for the FFmpeg publish command builder."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "detector"))

from laser_config import load_config  # noqa: E402
from laser_publish import build_ffmpeg_cmd  # noqa: E402


class TestFfmpegCommand(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()
        self.cmd = build_ffmpeg_cmd(self.cfg, self.cfg["output_width"], self.cfg["output_height"])

    def test_command_is_an_argument_list_not_a_shell_string(self):
        self.assertIsInstance(self.cmd, list)
        for arg in self.cmd:
            self.assertIsInstance(arg, str)
            for meta in (";", "|", "&&", "`", "$("):
                self.assertNotIn(meta, arg)
        self.assertEqual(os.path.basename(self.cmd[0]), "ffmpeg")

    def test_output_targets_only_the_laser_path(self):
        urls = [a for a in self.cmd if a.startswith("rtsp://")]
        self.assertEqual(urls, ["rtsp://127.0.0.1:8554/laser"])
        joined = " ".join(self.cmd)
        self.assertNotIn("8554/cam", joined)
        self.assertNotIn("/cam2", joined)
        self.assertTrue(self.cmd[-1].endswith("/laser"))

    def test_input_is_raw_bgr_frames_from_stdin(self):
        self.assertIn("-f", self.cmd)
        self.assertIn("rawvideo", self.cmd)
        self.assertIn("bgr24", self.cmd)
        self.assertIn("640x640", self.cmd)
        self.assertNotIn("640x360", self.cmd)
        self.assertNotIn("1280x720", self.cmd)
        self.assertIn("-i", self.cmd)
        self.assertIn("-", self.cmd)
        self.assertEqual(self.cmd[self.cmd.index("-i") + 1], "-")

    def test_framerate_and_encoder_come_from_config(self):
        self.assertIn(str(self.cfg["output_fps"]), self.cmd)
        self.assertIn(self.cfg["encoder"], self.cmd)
        self.assertIn(self.cfg["bitrate"], self.cmd)
        cmd = build_ffmpeg_cmd(load_config(overrides={"encoder": "h264_v4l2m2m", "output_fps": 10}), 640, 480)
        self.assertIn("h264_v4l2m2m", cmd)
        self.assertIn("10", cmd)
        self.assertIn("640x480", cmd)

    def test_rtsp_output_uses_configured_transport(self):
        self.assertIn("-rtsp_transport", self.cmd)
        self.assertEqual(self.cmd[self.cmd.index("-rtsp_transport") + 1], "tcp")
        self.assertIn("rtsp", self.cmd[-2:])

    def test_publishes_h264(self):
        self.assertTrue(any(a.startswith("libx264") or a.startswith("h264") for a in self.cmd))

    def _output_opt(self, cmd, flag):
        """Value of an output-side flag, i.e. one that follows `-i -`."""
        start = cmd.index("-i") + 2
        tail = cmd[start:]
        self.assertIn(flag, tail, f"missing output option {flag}")
        return tail[tail.index(flag) + 1]

    def test_libx264_output_declares_vlc_compatible_h264(self):
        fps = str(self.cfg["output_fps"])
        self.assertEqual(self._output_opt(self.cmd, "-profile:v"), "baseline")
        self.assertEqual(self._output_opt(self.cmd, "-level"), "3.0")
        self.assertEqual(self._output_opt(self.cmd, "-pix_fmt"), "yuv420p")
        self.assertEqual(self._output_opt(self.cmd, "-color_range"), "tv")
        self.assertEqual(self._output_opt(self.cmd, "-colorspace"), "bt709")
        self.assertEqual(self._output_opt(self.cmd, "-color_primaries"), "bt709")
        self.assertEqual(self._output_opt(self.cmd, "-color_trc"), "bt709")
        x264 = self._output_opt(self.cmd, "-x264-params")
        self.assertIn("repeat-headers=1", x264)
        self.assertIn("aud=1", x264)
        # The generic -color_* options alone did not reach the SPS on the Pi
        # (colour_primaries=2, transfer_characteristics=2); state them to x264.
        self.assertIn("colorprim=bt709", x264)
        self.assertIn("transfer=bt709", x264)
        self.assertIn("colormatrix=bt709", x264)
        self.assertIn("fullrange=off", x264)
        self.assertEqual(self._output_opt(self.cmd, "-g"), fps)
        self.assertEqual(self._output_opt(self.cmd, "-keyint_min"), fps)
        self.assertEqual(self._output_opt(self.cmd, "-sc_threshold"), "0")
        self.assertEqual(self._output_opt(self.cmd, "-preset"), "ultrafast")
        self.assertEqual(self._output_opt(self.cmd, "-tune"), "zerolatency")

    def test_v4l2m2m_path_carries_no_x264_only_options(self):
        cmd = build_ffmpeg_cmd(load_config(overrides={"encoder": "h264_v4l2m2m"}), 640, 360)
        for flag in ("-preset", "-tune", "-x264-params", "-profile:v", "-level",
                     "-keyint_min", "-sc_threshold", "-color_range", "-colorspace",
                     "-color_primaries", "-color_trc"):
            self.assertNotIn(flag, cmd, f"{flag} must not reach h264_v4l2m2m")
        self.assertIn("yuv420p", cmd)
        self.assertEqual(cmd[cmd.index("-g") + 1], "10")

    def test_rejects_non_positive_geometry(self):
        for bad in ((0, 720), (1280, 0), (-1, -1)):
            with self.assertRaises(ValueError):
                build_ffmpeg_cmd(self.cfg, *bad)

    def test_a_config_pointing_away_from_laser_cannot_be_built(self):
        with self.assertRaises(ValueError):
            load_config(overrides={"publish_url": "rtsp://127.0.0.1:8554/cam"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
