# AI Agent Deployment Guide — Company-Network Handoff

## 1. Purpose

This document is a deployment contract for an internal company AI agent taking over this Raspberry Pi 5 optical-alignment simulator and monitor-validation PoC in a different company network, subnet, VLAN, or site.

If the target is the current NVIDIA mini PC plus USB Webcam test rig, use the
platform-specific handoff first:

- [`COMPANY_AGENT_HANDOFF_NVIDIA_USB_WEBCAM.md`](COMPANY_AGENT_HANDOFF_NVIDIA_USB_WEBCAM.md)

The Raspberry Pi commands and health signals in this generic guide are not a
drop-in contract for that target. In particular, USB V4L2 capture replaces CSI,
`nvidia-smi`/`sensors` or `tegrastats` replace Pi `vcgencmd` evidence, and the
existing Pi deployment scripts must be adapted rather than executed unchanged.

The agent must not treat the existing Raspberry Pi as a universal image. It must inspect the target, adapt only environment-specific values, deploy in bounded phases, preserve rollback evidence, and verify the executable video pipeline.

The repository is a **simulated-screen PoC**:

```text
HDMI simulator → camera → /cam → OpenCV detector → /laser + JSON API
```

It does not contain real-laser control, mirror actuation, millimetre calibration, or safety interlocks.

## 2. Authority and trust levels

Use these labels in every report:

- `repository_confirmed`: directly confirmed from this repository.
- `target_confirmed`: observed on the target Raspberry Pi with a command or decoded artifact.
- `metadata_inferred`: inferred from metadata but not runtime verified.
- `needs_owner_confirmation`: requires the repo owner, network owner, or hardware owner.

Never claim `target_confirmed` from repository documentation alone.

## 3. Non-negotiable safety boundaries

The agent must not:

1. Expose RTSP, WebRTC, the JSON API, SSH, or MediaMTX administration directly to the public Internet.
2. print, store, commit, or report passwords, tokens, SSH private keys, private endpoints, or company network credentials.
3. overwrite `/etc/mediamtx.yml` without validating a candidate and creating a restorable backup.
4. assume the target user is `freddyfan`, UID is `1000`, display is `wayland-0`, or resolution is `800×480`.
5. copy camera calibration values from the original rig and represent them as valid on the new rig.
6. declare success because a systemd service is `active` or an RTSP path exists. Real frames must decode.
7. enable all services at once before `/cam`, HDMI, power, and rollback are independently verified.
8. auto-reboot the device, run an unbounded restart loop, or disable company security controls.
9. install or modify Hailo/AI accelerator software for this PoC. The detector is CPU-only OpenCV.
10. convert `無法判定` into a guessed alignment verdict. Insufficient visual evidence must remain fail-closed.

## 4. Repository and immutable baseline

Record before deployment:

```bash
git remote -v
git status --short
git rev-parse HEAD
git log -1 --oneline
```

Expected baseline at the time this guide was introduced:

```text
Repository: freddyfan-bot1/pi5-laser-spot
Default branch: main
Visibility: private
```

The internal agent must authenticate through a company-approved GitHub identity. Do not place credentials in clone URLs, shell history, issue text, logs, or this repository.

Clone pattern:

```bash
git clone git@github.com:freddyfan-bot1/pi5-laser-spot.git
cd pi5-laser-spot
git checkout main
git pull --ff-only
```

If the company host cannot reach GitHub, stop and report the network/authentication blocker. Do not copy an unversioned working directory and call it the repository baseline.

## 5. What this repository includes

Included:

- `web/`: local HDMI simulator page.
- `detector/`: CPU OpenCV detection, overlay, API, and `/laser` publisher.
- `config/detector.json`: runtime detector configuration.
- `systemd/laser-simulator-web.service`: loopback stage server.
- `systemd/laser-simulator-kiosk.service`: Chromium Wayland kiosk.
- `systemd/laser-spot-detector.service`: detector/API/publisher.
- `deploy/deploy.sh`: allowlisted target deployment with backup manifest.
- `deploy/rollback.sh`: restore from the manifest.
- `tests/`: deterministic Python and browser-related tests.

Not included or not provisioned by the main installer:

- Raspberry Pi OS installation.
- company network/VLAN/DNS/firewall configuration.
- MediaMTX binary installation.
- the `/cam` camera-publisher service.
- CSI camera physical setup.
- Wayland desktop/compositor provisioning.
- real optical calibration or real laser safety controls.
- GitHub credentials.

The existing `deploy/push_deploy.sh` and `deploy/pi.env` are original-lab conveniences containing original host/user/path assumptions. They are not portable company deployment entry points.

## 6. Deployment phases

Every phase has a stop condition. Do not continue when the phase fails.

### Phase A — Read-only target inventory

Collect without modifying the target:

```bash
hostnamectl
cat /etc/os-release
uname -a
id
id -u
getent group video
getent group render
systemctl --version
command -v python3
command -v chromium || command -v chromium-browser
command -v ffmpeg
command -v ffprobe
command -v rpicam-vid || command -v libcamera-vid
command -v mediamtx
wlr-randr
loginctl list-sessions
vcgencmd get_throttled
vcgencmd measure_temp
```

Also inspect, without printing secrets:

```bash
systemctl status mediamtx.service --no-pager
systemctl list-unit-files | grep -Ei 'camera|mediamtx|laser'
ss -lntup
```

Required inventory fields:

```yaml
target:
  hostname:
  os:
  architecture:
  run_user:
  uid:
  wayland_display:
  hdmi_connector:
  display_resolution:
  camera_model:
  camera_service:
  mediamtx_binary:
  mediamtx_config:
  target_ip_or_dns:
  allowed_client_subnets:
  power_supply:
  baseline_throttled:
```

Stop if any of these are unknown:

- target execution user and UID;
- actual display connector/resolution;
- MediaMTX config and binary locations;
- `/cam` ownership and publisher;
- network ranges authorized to access the service;
- rollback authority.

### Phase B — Dependency and source preflight

Required runtime packages normally include:

```text
python3-opencv
python3-numpy
python3-pil
fonts-droid-fallback
chromium
ffmpeg
rsync
```

Do not blindly run package upgrades. First report missing packages, then install only owner-approved dependencies using the target OS package manager.

Run repository checks before target mutation:

```bash
python3 -m py_compile detector/*.py bin/*.py
python3 -m pytest -q
```

If Node.js is available, inspect the repository test inventory and run the applicable JavaScript tests. If a test cannot run, record the exact command, exit status, and blocker. Do not report skipped validation as PASS.

### Phase C — Environment adaptation plan

Before editing, produce a minimal-change plan listing exact files, old assumptions, proposed values, risks, and verification.

Known environment-specific assumptions:

| Location | Existing assumption | Required action |
| --- | --- | --- |
| `deploy/deploy.sh` | `RUN_USER=freddyfan`, `RUN_GROUP=freddyfan` | set to confirmed target account or parameterize safely |
| systemd units | `User=freddyfan`, `Group=freddyfan` | match target account |
| kiosk unit | `/run/user/1000`, `wayland-0` | use confirmed UID/session |
| kiosk unit | `--window-size=800,480` | use confirmed physical mode |
| deploy script | `/usr/local/bin/mediamtx`, `/etc/mediamtx.yml` | confirm actual locations |
| detector config | loopback `/cam` and `/laser` | preserve if MediaMTX is local; otherwise document and secure the change |
| detector config | rig-specific ROI and camera references | recalibrate on the new rig |
| push helper | original IP/key/path | do not reuse as company configuration |

Do not modify public API contracts, detector algorithms, thresholds, or system architecture merely to make deployment easier.

### Phase D — Establish `/cam` independently

The camera publisher and MediaMTX `/cam` must work before this repository's detector is started.

Require a real bounded decode:

```bash
ffmpeg -nostdin -rtsp_transport tcp \
  -i rtsp://127.0.0.1:8554/cam \
  -frames:v 30 -f null -
```

Record:

- exit status;
- codec;
- resolution;
- frame rate;
- decoded frame count;
- wall time;
- camera service restart count;
- `vcgencmd get_throttled` before and after.

An `active` service with zero decoded frames is FAIL.

### Phase E — Stage and deploy with rollback

Do not deploy directly from a mutable working tree. Record the commit and require `git status --short` to be empty, unless an approved company-specific patch is committed on a named branch.

Stage only repository-controlled deployment paths. On the Pi, run:

```bash
sudo bash <staged-project>/deploy/deploy.sh
```

The installer allowlist is intentionally limited to:

```text
/opt/pi5-laser-spot/
/etc/systemd/system/laser-simulator-web.service
/etc/systemd/system/laser-simulator-kiosk.service
/etc/systemd/system/laser-spot-detector.service
/etc/mediamtx.yml
```

Capture:

- installer stdout/stderr;
- installer exit status;
- backup directory;
- `manifest.json` path;
- post-deploy hashes of changed files;
- exact rollback command.

The installer enables units but does not prove they are running correctly. It also does not install MediaMTX or the camera publisher.

Validate MediaMTX using the actual installed binary before applying configuration:

```bash
sudo /usr/local/bin/mediamtx --validate-conf=/etc/mediamtx.yml
```

If the binary/config paths differ, use the confirmed paths and record the deviation. Apply the validated configuration according to company service policy.

### Phase F — Simulator-only canary

Start only:

```bash
sudo systemctl start laser-simulator-web.service
sudo systemctl start laser-simulator-kiosk.service
```

Verify:

- HDMI displays the intended full-screen simulator rather than a desktop/headless output;
- the target and spot are visible;
- the spot moves and returns to the centre according to the simulator contract;
- Chromium does not enter a restart loop;
- `/cam` still decodes while the kiosk runs;
- no new undervoltage event appears.

Stop here if HDMI geometry, camera framing, `/cam`, or power stability is wrong.

### Phase G — New-rig calibration

The following shipped values are original-rig evidence and must not be trusted on a new installation:

```json
"roi": [25, 245, 405, 215],
"offset_reference_px": [7.423, 24.675],
"arm_reference_angles_deg": [177.854, 44.557, 96.570, 137.638]
```

Start new-rig work from neutral camera references unless the owner supplies a verified calibration artifact:

```json
"offset_reference_px": [0.0, 0.0],
"arm_reference_angles_deg": [0.0, 45.0, 90.0, 135.0]
```

Determine a valid ROI from the new camera view. Then collect multiple known-aligned observations and calculate:

- component-wise median raw spot/intersection offset;
- per-slot median observed arm angle;
- evidence frames and timestamps;
- source video/image hashes.

These are camera-space pixel/angle references only. They are not millimetres, physical mirror motion, or real-world cross angles.

Do not widen tolerances to hide a fixed camera bias. Re-measure references instead.

### Phase H — Detector canary

Start the detector only after Phases D–G pass:

```bash
sudo systemctl start laser-spot-detector.service
```

Verify all three outputs independently:

```bash
ffmpeg -nostdin -rtsp_transport tcp \
  -i rtsp://127.0.0.1:8554/laser \
  -frames:v 30 -f null -

curl --fail http://127.0.0.1:8091/healthz
curl --fail http://127.0.0.1:8091/api/laser/latest
```

For JSON evidence, verify at minimum:

- response is parseable;
- sequence advances;
- `age_ms` remains bounded;
- stale or invalid input clears actionable directions;
- status and diagnostics agree;
- no old instruction remains visible after source loss.

For rendered evidence, decode and visually inspect at least one `/cam` frame and one `/laser` frame. Check overlay alignment, text rendering, crop/ROI, spot, arm geometry, and status readability.

### Phase I — Network publication

Expected service surfaces:

| Port | Protocol | Purpose | Exposure |
| ---: | --- | --- | --- |
| 8554 | TCP | RTSP `/cam`, `/laser` | approved clients/NVR only |
| 8889 | TCP | MediaMTX WebRTC HTTP | approved browser subnet only |
| 8189 | UDP | WebRTC media/ICE | approved browser subnet only |
| 8091 | TCP | read-only API and Quest panel | approved operator subnet only |
| 22 | TCP | SSH administration | management subnet only |
| 8090 | TCP | local simulator server | loopback only; never publish |

If viewers and the Pi are in different VLANs, obtain network-owner approval for routing/firewall rules. Configure MediaMTX WebRTC host candidates using the target's actually reachable address or approved DNS name.

Do not open router port-forwarding or public ingress as a shortcut. Prefer company VPN/private routing when remote access is required.

### Phase J — Load and endurance gate

Treat power stability as a whole-system property. Sample at least every five seconds:

- `vcgencmd get_throttled`;
- CPU temperature;
- service state and `NRestarts`;
- `/cam` and `/laser` bounded decode;
- API freshness;
- relevant process CPU/RAM.

Run gates in order:

1. short 5–10 minute canary;
2. clean-boot 30-minute aggregate-load test;
3. longer site-required endurance test.

Any new undervoltage/current-throttling event, source stall, unbounded backlog, restart loop, or stale actionable instruction is FAIL. Preserve evidence and stop the optional detector load before investigating.

## 7. Rollback

The deployment manifest provides the authoritative rollback command:

```bash
sudo bash /opt/pi5-laser-spot/deploy/rollback.sh \
  /opt/pi5-laser-spot/backups/<timestamp>
```

After rollback, revalidate the restored MediaMTX configuration and apply it according to company policy. Verify the pre-deployment `/cam` path still decodes.

Do not delete backup directories until the owner accepts the deployment and the endurance gate passes.

## 8. Required acceptance evidence

The internal agent's final report must include:

```markdown
# Deployment Receipt

## Scope
- Target host:
- Repository URL:
- Commit:
- Company branch/patch commit, if any:

## Target inventory
- OS/architecture:
- User/UID/Wayland:
- Display connector/mode:
- Camera and publisher:
- MediaMTX binary/config:
- Authorized client networks:

## Changes
- Files changed:
- Environment assumptions replaced:
- Services installed/enabled/started:

## Rollback
- Backup directory:
- Manifest path:
- Exact rollback command:

## Verification
- Repository tests:
- `/cam` decode:
- simulator/HDMI visual check:
- `/laser` decode:
- API parse/freshness:
- WebRTC/RTSP client test:
- temperature/throttled/restarts:
- canary duration:

## Claims
- repository_confirmed:
- target_confirmed:
- metadata_inferred:
- needs_owner_confirmation:

## Open risks
- ...
```

A valid receipt cites exact commands, exit codes, hashes, decoded artifacts, and observed values. Agent prose alone is not evidence.

## 9. Definition of done

Deployment is complete only when:

- the repository commit is recorded and the deployed tree is attributable to it;
- the target-specific patch is minimal and reviewable;
- rollback artifacts exist and have been read back;
- `/cam` and `/laser` both decode real frames;
- HDMI simulator behaviour is visually verified;
- API freshness/fail-closed behaviour is verified;
- company routing/firewall exposure is documented and least-privilege;
- calibration was performed on the new rig rather than copied from the old rig;
- no new undervoltage or restart-loop evidence appears during the accepted gate;
- remaining unknowns are explicitly listed.

If any item is missing, report the deployment as `PARTIAL` or `BLOCKED`, never `COMPLETE`.
