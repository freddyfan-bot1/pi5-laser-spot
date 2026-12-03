# Verification Record

## Source evidence

- Raw video: `/cam`, H.264, 1280×720, 30 fps, exactly 10.000 s.
- Recognized video: `/laser`, H.264, 640×640, 10 fps, exactly 20.000 s.
- Both final MP4 files fully decoded with FFmpeg and produced no decode error output.

## Rendered browser checks

- Page title and all nine major sections rendered.
- Both videos reached `readyState=4` with no media error.
- Browser-reported durations: 10 s and 20 s.
- Browser-reported geometries: 1280×720 and 640×640.
- Desktop DOM at 1280 CSS px had no body-level horizontal overflow (`scrollWidth=clientWidth=1280`).
- Desktop DOM counts: 8 technical detail cards, 4 fail-closed gates, 6 BOM rows, and 6 hardware spec cards.
- SVG optical path and five range controls were present.
- `示範偏差` interaction changed the model to 24 px, −18 px, +6°, −5° and updated the target spot/status.
- Quest 3 section clearly marks itself as a proposed next phase, not deployed functionality.
- Quest architecture contains separate WebRTC video and `/api/laser/latest` JSON paths, with stale/invalid fail-closed handling.
- Platform section renders a six-row hardware participation matrix and six detailed cards: Raspberry Pi 5, IMX708 Wide, AI HAT+ / Hailo-8, IMX219, HDMI target display, and storage/cooling/power/network.
- The HAT+ conclusion is explicit: detected and available, but not used by this CPU/OpenCV detector.
- Recognition deep-dive renders eight stages with shipped values: normalization/ROI, exposure, spot centroid, local arm mask, Hough/TLS, common intersection, bounded temporal evidence, and reference/diagnosis/publish.
- Four fail-closed gates are shown: exposure, feature completeness, freshness/source continuity, and physical-calibration boundary.
- Browser console had no JavaScript errors.
- Updated full-page desktop screenshot: `preview-hardware-algorithm.png`, rendered at 1440 CSS px.
- Updated full-page mobile screenshot: `preview-mobile-hardware.png`, rendered at 390×844 CSS px; visual review found no body text clipping, card overlap, broken layout, or abnormal whitespace.
- The mobile BOM is deliberately contained in its own horizontal-scroll wrapper; the body and normal content remain single-column.

## Live hardware evidence

- Board: Raspberry Pi 5 Model B Rev 1.1.
- CPU: four Cortex-A76 cores, maximum 2.4 GHz.
- Memory: 8 GB class (`8453996544` bytes reported by the OS).
- Storage: 256 GB class microSD (`256003538944` bytes); SanDisk V30 A2 from procurement/assembly record.
- OS: Debian GNU/Linux 13, aarch64; kernel `6.18.34+rpt-rpi-2712`.
- Camera 0: `imx708_wide [4608x2592 10-bit]`; active `/cam` publisher.
- Camera 1: `imx219 [3280x2464 10-bit RGGB]`; detected but not in this PoC data path.
- AI HAT+: Raspberry Pi AI HAT+ 26TOPS; Hailo-8 over PCIe at `0001:01:00.0`; firmware/HailoRT 4.23.0 and `hailo-all` 5.1.1; not used by this OpenCV detector.
- Display: HDMI-A-1, Addi-Data `0x0004`, 800×480 @ 60.048 Hz, 150×100 mm EDID size.
- Cooling: PWM fan detected, state 1 of 4 at the sample.
- `/cam` live probe: H.264 Constrained Baseline, 1280×720, 30 fps, YUV420p, BT.709.
- Recent thermal samples were approximately 54–56°C.
- `get_throttled=0x50000` records a past under-voltage and throttling event during the boot; lower bits did not indicate an active event at the sample.

## Static integrity checks

- All `src` and `poster` relative assets exist.
- No external HTTP/CDN dependency.
- No Unicode replacement character.
- Required sections and video references are present.

## Truth boundary

- Coverage is detector measurability on one fixed live clip, not accuracy.
- Optical path is a concept diagram based on the supplied architecture, not a dimensioned optical drawing.
- Interactive controls modify only the HTML SVG and do not control hardware.
- Camera references are pixel/angle bias compensation for one camera position, not physical calibration.
