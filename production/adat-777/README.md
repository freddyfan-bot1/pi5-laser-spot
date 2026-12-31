# adat-777 live configuration (snapshot 2026-12-30)

Reference copy of what runs on the production Pi. Nothing here is deployed by
`deploy/deploy.sh`.

| File | Location on the Pi |
|---|---|
| `detector.json`, `mediamtx.yml` | `~/laser-stack/config/` |
| `wait_for_wayland.sh` | `~/laser-stack/bin/` |
| `systemd/*.service` | `/etc/systemd/system/` |

`detector.json` uses `reference_mode: green_x`. Its `offset_reference_px` and
`arm_reference_angles_deg` belong to that camera pose only.
`/cam` recording of the aligned state: `cam-raw-20261230-122224.mp4` (not in git).
