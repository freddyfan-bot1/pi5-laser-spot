# 公司 AI Agent 接手指令：NVIDIA 小電腦＋USB Webcam 驗證環境

## 0. 任務摘要

請協助在公司測試環境部署與驗證以下專案：

- Repository：<https://github.com/freddyfan-bot1/pi5-laser-spot>
- 目前目標平台：**NVIDIA 小電腦＋USB Webcam＋外接螢幕**
- 原始開發平台：Raspberry Pi 5＋CSI Camera＋800×480 HDMI 螢幕

本次不是把 Raspberry Pi 映像原封不動複製到公司設備，而是保留同一個應用契約，建立最小且可回滾的平台適配：

```text
外接螢幕顯示模擬畫面
→ USB Webcam 拍攝畫面
→ MediaMTX /cam
→ CPU OpenCV detector
→ MediaMTX /laser
→ /api/laser/latest
→ Quest／大字操作面板
```

這是模擬螢幕與監視器影像驗證 PoC，不是真實雷射、鏡片馬達或安全連鎖控制系統。

---

## 1. 啟動前必讀

請先完整閱讀：

1. `README.md`
2. `docs/AI_AGENT_DEPLOYMENT_GUIDE.md`
3. 本文件 `docs/COMPANY_AGENT_HANDOFF_NVIDIA_USB_WEBCAM.md`
4. `config/detector.json`
5. `detector/`
6. `web/`
7. `systemd/*.service`
8. `deploy/deploy.sh`
9. `deploy/rollback.sh`
10. `deploy/allowlist.txt`

### 重要平台邊界

現有部署腳本與 systemd units 是 Raspberry Pi 實驗環境基準，包含下列 Pi-specific 假設：

- 執行帳號 `freddyfan`
- UID `1000`
- Wayland socket `wayland-0`
- 顯示尺寸 `800×480`
- `/opt/pi5-laser-spot`
- `/usr/local/bin/mediamtx`
- `/etc/mediamtx.yml`
- CSI camera 已由外部服務發布成 `/cam`
- `vcgencmd` 可用
- Pi 的 power/throttling 語意

**不得在 NVIDIA 小電腦上直接執行現有 `deploy/deploy.sh` 或 `deploy/push_deploy.sh`。**

先建立 target inventory 與最小適配計畫，並由 owner 確認預計修改範圍。原部署腳本只能當作 backup、allowlist、rollback 與 systemd hardening 的參考實作。

---

## 2. Agent 執行原則

1. 先唯讀盤點，後修改。
2. 所有重要結論附命令、檔案路徑或 runtime evidence。
3. 使用以下信任標籤：
   - `repository_confirmed`
   - `target_confirmed`
   - `metadata_inferred`
   - `needs_owner_confirmation`
4. 不得輸出、提交或保存密碼、token、SSH private key、公司憑證或 `.env` 實值。
5. 不得直接把 RTSP、WebRTC、API、SSH 或 MediaMTX 管理介面暴露到公網。
6. 不因 systemd `active`、port listening 或 RTSP path 存在就宣稱成功；必須真的解碼 frame。
7. 不得沿用 Raspberry Pi 原相機的 ROI、offset reference 或 arm-angle reference。
8. 不得為了提高成功率而移除 `無法判定`、freshness、exposure 或 confidence fail-closed gate。
9. 不得聲稱使用 NVIDIA GPU，除非實際 code path、runtime backend 和量測證據都證明 GPU 參與。
10. 現有 detector 預設是 **CPU OpenCV**；NVIDIA GPU 不是本次必要條件。
11. 如需修改 production code，先建立可重現 failing test，再做最小修正。
12. 未完成任何必要 gate 時，最終狀態只能是 `PARTIAL` 或 `BLOCKED`，不可標示 `COMPLETE`。

---

## 3. 第一階段：唯讀目標盤點

在任何安裝或修改前，收集：

```bash
hostnamectl
cat /etc/os-release
uname -a
uname -m
id
id -u
getent group video
getent group render
systemctl --version

command -v python3
command -v ffmpeg
command -v ffprobe
command -v v4l2-ctl
command -v chromium || command -v chromium-browser || command -v google-chrome
command -v mediamtx
command -v nvidia-smi

loginctl list-sessions
systemctl --user status --no-pager || true
ss -lntup
```

### NVIDIA 狀態

如果 `nvidia-smi` 存在：

```bash
nvidia-smi
nvidia-smi --query-gpu=name,driver_version,temperature.gpu,power.draw,memory.used,utilization.gpu \
  --format=csv,noheader
```

這只證明 NVIDIA driver/GPU 狀態，不證明 detector 使用 GPU。

若設備其實是 Jetson，而非一般 x86 NVIDIA 小電腦，另外確認：

```bash
command -v tegrastats
cat /etc/nv_tegra_release 2>/dev/null || true
```

不要把 Jetson、一般 x86 Ubuntu＋NVIDIA GPU、Windows＋WSL 混為同一部署路線。

### 顯示環境

判定實際使用的是 X11 或 Wayland：

```bash
loginctl show-session <SESSION_ID> -p Type -p Name -p Remote -p Display
printf 'XDG_SESSION_TYPE=%s\n' "$XDG_SESSION_TYPE"
printf 'WAYLAND_DISPLAY=%s\n' "$WAYLAND_DISPLAY"
printf 'DISPLAY=%s\n' "$DISPLAY"
```

可用時盤點輸出與解析度：

```bash
wlr-randr
xrandr --query
```

只執行符合現場 session 類型的工具。記錄：

- 實際 connector
- 解析度
- refresh rate
- 旋轉方向
- 是否為 primary display
- Chromium kiosk 要使用的 session

### 必要盤點表

先輸出：

```yaml
target:
  device_type: x86_nvidia | jetson | unknown
  hostname:
  os:
  architecture:
  kernel:
  run_user:
  uid:
  groups:
  session_type: wayland | x11 | headless | unknown
  wayland_display:
  x11_display:
  monitor_connector:
  monitor_resolution:
  monitor_refresh_rate:
  webcam_model:
  webcam_usb_id:
  webcam_stable_path:
  webcam_formats:
  mediamtx_binary:
  mediamtx_config:
  target_ip_or_dns:
  allowed_client_subnets:
  gpu_driver:
  baseline_temperature_source:
```

資料不足時先標 `needs_owner_confirmation`，不要猜。

---

## 4. USB Webcam 專用盤點

### 4.1 找出真正設備

安裝／使用 `v4l-utils` 後執行：

```bash
lsusb
v4l2-ctl --list-devices
```

不要只假設 `/dev/video0`。同一支 Webcam 可能暴露多個 `/dev/videoN`，也可能在 reboot 或重新插拔後改號。

優先使用穩定 symlink：

```bash
ls -l /dev/v4l/by-id/ /dev/v4l/by-path/ 2>/dev/null
```

在設定中優先採 `/dev/v4l/by-id/...`，除非現場證明沒有穩定 symlink。

### 4.2 列出支援格式

對候選 capture node 執行：

```bash
v4l2-ctl --device <WEBCAM_PATH> --all
v4l2-ctl --device <WEBCAM_PATH> --list-formats-ext
v4l2-ctl --device <WEBCAM_PATH> --list-ctrls-menus
```

記錄實際支援的：

- pixel format：MJPG／YUYV／H264／其他
- resolution
- frame rate
- exposure controls
- focus controls
- white balance controls
- power-line frequency

不得要求 Webcam 不支援的 mode，再把 FFmpeg fallback 結果當成原定規格。

### 4.3 USB 權限與穩定性

確認執行帳號可讀取相機：

```bash
id
stat <WEBCAM_PATH>
getfacl <WEBCAM_PATH> 2>/dev/null || true
```

如果需要加入 `video` group，記錄 owner approval，重新登入後驗證；不要用 `chmod 777 /dev/video*`。

觀察 USB 錯誤：

```bash
journalctl -k -b --no-pager | grep -Ei 'usb|uvc|video|reset|disconnect|bandwidth|overrun|timeout'
```

USB hub、延長線、同一 controller 上的其他高頻寬裝置，可能造成：

- UVC bandwidth 不足
- Webcam reset／disconnect
- frame drop
- MJPEG corruption
- 裝置重新枚舉成不同 `/dev/videoN`

若發生上述情況，先處理 USB topology／線材／hub／mode，不要直接放寬 detector 判定。

---

## 5. Webcam capture contract

### 5.1 先建立原始 capture smoke test

依 Webcam 實際支援格式選擇命令。範例僅是模板，禁止盲用：

```bash
ffmpeg -nostdin \
  -f v4l2 \
  -input_format mjpeg \
  -video_size 1280x720 \
  -framerate 30 \
  -i <WEBCAM_PATH> \
  -frames:v 120 \
  -f null -
```

記錄：

- input path
- negotiated pixel format
- resolution/FPS
- decoded frames
- dropped/corrupt frames
- exit status
- wall time
- USB/kernel errors before and after

### 5.2 固定會影響辨識的相機行為

USB Webcam 常見的自動功能會令同一畫面在時間上漂移：

- auto exposure
- auto focus
- auto white balance
- gain
- backlight compensation
- flicker/power-line compensation

先觀察預設值，再決定是否需要固定。任何控制值都必須由 `v4l2-ctl --list-ctrls-menus` 證明該 Webcam 支援。

台灣公司環境若受市電照明閃爍影響，檢查 Webcam 是否支援 60 Hz power-line frequency；不可臆測控制代號或數值。

改變 exposure/focus 後，要重新執行：

- capture smoke test
- exposure/dynamic-range review
- ROI review
- new-rig calibration

### 5.3 方向與幾何

確認畫面是否：

- 左右鏡像
- 上下翻轉
- 旋轉 90°／180°
- 被 driver 或會議軟體裁切
- 使用非預期 digital zoom

不得只在視覺上調整 overlay；`/cam`、detector input、校正資料和 `/laser` 必須使用同一個明確的 frame geometry contract。

---

## 6. 建立 MediaMTX `/cam`

本 repository 不提供通用 USB Webcam publisher。請先建立獨立且可回滾的 publisher，將 Webcam 發布至本機：

```text
rtsp://127.0.0.1:8554/cam
```

要求：

1. 使用 stable Webcam path。
2. 明確指定經盤點證明可用的 format／resolution／FPS。
3. 避免 unbounded queue。
4. 服務停止時釋放 `/dev/video*`。
5. restart 有上限與 backoff，不可形成高速 restart loop。
6. 不讓其他會議軟體同時搶占 Webcam。
7. 不更改 `/laser` detector 邏輯來補救 capture 層問題。

Publisher command、MediaMTX config 與 systemd unit 應放在公司適配 branch，並附測試或至少 bounded runtime evidence。不要把公司 IP、帳密或憑證 commit 進 public repository。

### `/cam` 驗收

必須真的解碼：

```bash
ffmpeg -nostdin -rtsp_transport tcp \
  -i rtsp://127.0.0.1:8554/cam \
  -frames:v 120 \
  -f null -
```

另外輸出一張有副檔名的 JPEG 作視覺驗證：

```bash
ffmpeg -nostdin -rtsp_transport tcp \
  -i rtsp://127.0.0.1:8554/cam \
  -frames:v 1 \
  /tmp/company-webcam-cam.jpg
```

驗證：

- JPEG 可解碼
- 不是全黑／定格／錯誤相機
- 模擬螢幕完整位於畫面中
- 對焦與曝光足以看到亮點及米字
- 沒有不預期鏡像或旋轉

`active` service 或 RTSP 200 response 不能取代 frame decode。

---

## 7. 模擬畫面部署

### 7.1 先選擇現場模式

由 owner 確認其中一種：

- **模式 A：同一台 NVIDIA 小電腦驅動外接螢幕**，USB Webcam 拍攝該螢幕。
- **模式 B：另一台設備／螢幕顯示模擬畫面**，NVIDIA 小電腦只接 Webcam 與 detector。

模式不同會改變 kiosk service、display session owner 與故障隔離方式。不可自行假設。

### 7.2 Kiosk 適配

如果採模式 A：

- X11 與 Wayland 的 Chromium 啟動參數不同。
- 不可沿用 Pi 的 `/run/user/1000`、`wayland-0` 或 `800×480`。
- 使用現場確認的 session owner、DISPLAY／WAYLAND_DISPLAY、connector 與解析度。
- 先以前景 bounded command 驗證，再建立 systemd unit。
- 不要讓 root 擁有使用者 GUI session。

先只啟動 simulator，不啟動 detector。確認：

- 全螢幕顯示正確
- 畫面沒有桌面／browser chrome 外露
- 光點移動與回中心行為正確
- `/cam` 在 kiosk 負載下仍持續解碼
- Webcam 沒有 USB reset

---

## 8. Detector 適配與新設備校正

Detector 的核心契約仍維持：

```text
source_url = rtsp://127.0.0.1:8554/cam
publish_url = rtsp://127.0.0.1:8554/laser
API = :8091
```

除環境確實需要，不改 downstream contract。

### 不得沿用的原 Pi 校正值

```json
"roi": [25, 245, 405, 215],
"offset_reference_px": [7.423, 24.675],
"arm_reference_angles_deg": [177.854, 44.557, 96.570, 137.638]
```

這些值只適用原 Pi camera／screen／lens／mount／perspective。

新環境先使用中性 reference：

```json
"offset_reference_px": [0.0, 0.0],
"arm_reference_angles_deg": [0.0, 45.0, 90.0, 135.0]
```

再由 NVIDIA＋USB Webcam 現場畫面重新取得：

1. 有效 ROI。
2. 多次 known-aligned observations。
3. raw offset 的 component-wise median。
4. 四條 arm angle 的 per-slot median。
5. 對應 frame/video、時間、hash。
6. Webcam path、mode、exposure/focus controls。

這些只能稱為 camera-space pixel／angle references，不是毫米、真實鏡片角度或旋鈕圈數。

不要靠放寬 tolerance 掩蓋固定透視偏差；應重新量測 references。

---

## 9. `/laser`、API 與視覺驗收

啟動 detector 後，依序驗證：

```bash
ffmpeg -nostdin -rtsp_transport tcp \
  -i rtsp://127.0.0.1:8554/laser \
  -frames:v 120 \
  -f null -

curl --fail http://127.0.0.1:8091/healthz
curl --fail http://127.0.0.1:8091/api/laser/latest
```

保存一張 `/laser` JPEG：

```bash
ffmpeg -nostdin -rtsp_transport tcp \
  -i rtsp://127.0.0.1:8554/laser \
  -frames:v 1 \
  /tmp/company-webcam-laser.jpg
```

確認：

- `/cam` 與 `/laser` 都能解碼真實 frame。
- `/laser` overlay 對應 `/cam` 同一 scene geometry。
- 中文字型正常。
- ROI 沒裁掉有效光線。
- `seq` 持續前進。
- `age_ms` 保持 bounded。
- source loss、invalid 或 stale 時清除舊操作方向。
- 沒有「畫面已停止，但舊指令仍顯示」的情況。
- `無法判定` 有 diagnostics reason，而不是被強迫改成「已對準」。

---

## 10. NVIDIA／USB 環境健康度

Raspberry Pi 的 `vcgencmd get_throttled` 不適用於一般 NVIDIA 小電腦。

依實際平台選擇健康訊號：

### x86 Ubuntu＋NVIDIA GPU

```bash
nvidia-smi --query-gpu=name,temperature.gpu,power.draw,utilization.gpu,memory.used \
  --format=csv,noheader
sensors 2>/dev/null || true
journalctl -k -b --no-pager | grep -Ei 'thermal|thrott|usb|uvc|reset|disconnect|video'
```

### Jetson

```bash
tegrastats
journalctl -k -b --no-pager | grep -Ei 'thermal|thrott|usb|uvc|reset|disconnect|video'
```

### 所有平台

記錄：

- detector CPU/RAM
- MediaMTX CPU/RAM
- Webcam publisher CPU/RAM
- Chromium CPU/RAM（若同機 kiosk）
- service `NRestarts`
- `/cam` 與 `/laser` frame decode
- API freshness
- USB/UVC errors
- temperature source and value

不要因 NVIDIA GPU utilization 很低就判定失敗；目前 detector 是 CPU OpenCV，低 GPU 使用率可能是預期行為。

---

## 11. 建議驗證節奏

依序執行：

1. Webcam raw capture：短測試。
2. `/cam` publisher：5 分鐘。
3. simulator＋`/cam`：5～10 分鐘。
4. detector＋`/laser`＋API：5～10 分鐘。
5. 全套 aggregate-load：30 分鐘。
6. owner 要求的長時間 gate。

每 5 秒或合理固定間隔記錄健康訊號。

任何以下狀況都算 FAIL：

- Webcam disconnect/reset/re-enumeration
- wrong camera node
- frame stall或長時間 freeze
- `/cam` 或 `/laser` 無法解碼
- API stale 或 seq 停止
- stale actionable instruction 未清除
- restart loop
- unbounded memory/backlog
- 溫度超過公司設備政策
- 只有服務 active、沒有 frame evidence

失敗時停止 optional detector／kiosk load，保存 logs 與 artifact；不要自動 reboot 或無界線重試。

---

## 12. 網路與公司安全

建議服務面：

| Port | Protocol | 用途 | 暴露範圍 |
| ---: | --- | --- | --- |
| 8554 | TCP | RTSP `/cam`、`/laser` | 核准 client/NVR only |
| 8889 | TCP | MediaMTX WebRTC HTTP | 核准 browser subnet only |
| 8189 | UDP | WebRTC media/ICE | 核准 browser subnet only |
| 8091 | TCP | read-only API／Quest panel | 核准 operator subnet only |
| 22 | TCP | SSH | management subnet only |
| 8090 | TCP | simulator stage server | loopback only |

若跨 VLAN，先取得 network owner 核准。不要用 public port-forwarding 規避公司網路流程。

公司 IP、DNS、憑證、帳號與 firewall policy 放在公司私有設定或 deployment system，不提交到 public GitHub。

---

## 13. 修改與部署產物

NVIDIA／USB Webcam 適配建議使用獨立 branch：

```text
feat/nvidia-usb-webcam-deployment
```

預計可能新增或修改：

- USB Webcam publisher systemd unit
- target-specific environment example（只含 placeholder）
- NVIDIA/X11/Wayland kiosk unit或template
- target-specific deploy wrapper
- tests for generated command/config
- operator runbook

要求：

1. 不在原 Pi production path 上直接試錯。
2. 不把公司 secrets 加入 Git。
3. 先跑 tests，再部署。
4. 部署前列出 exact changed paths。
5. 建立 timestamped backup 與 manifest。
6. 提供 exact rollback command。
7. 若 deployment script 會修改系統檔，使用 allowlist，禁止任意全目錄同步。

---

## 14. 最終 Deployment Receipt

最終回報必須使用：

```markdown
# NVIDIA USB Webcam Deployment Receipt

## Status
COMPLETE / PARTIAL / BLOCKED

## Scope
- Target host:
- Device type: x86 NVIDIA / Jetson / other
- Repository URL:
- Base commit:
- Company adaptation branch/commit:

## Target inventory
- OS/architecture/kernel:
- Run user/UID/groups:
- Session type and display:
- Webcam model/USB ID/stable path:
- Webcam negotiated mode:
- MediaMTX binary/config:
- Network/VLAN boundary:

## Changes
- Files changed:
- Services added/changed:
- Pi-specific assumptions removed:
- Secrets handling:

## Webcam evidence
- `v4l2-ctl` mode evidence:
- Capture command and exit:
- USB/UVC errors:
- Exposure/focus/WB controls:
- `/cam` JPEG/video artifact and SHA-256:

## Calibration evidence
- ROI:
- Offset reference:
- Arm-angle references:
- Source artifact hashes:
- Known limitations:

## Runtime verification
- Repository tests:
- `/cam` decode:
- Simulator visual verification:
- `/laser` decode:
- API freshness/fail-closed:
- RTSP/WebRTC client validation:
- CPU/RAM/GPU/temperature:
- Service restarts:
- Canary duration:

## Rollback
- Backup directory:
- Manifest:
- Exact rollback command:
- Rollback test/readback:

## Claims
- repository_confirmed:
- target_confirmed:
- metadata_inferred:
- needs_owner_confirmation:

## Open risks and exact next step
- ...
```

每項 PASS 都要有命令、exit status、artifact、hash 或觀察證據。Agent 文字敘述不能取代 runtime evidence。

---

## 15. Definition of Done

只有以下全部成立才可標記 `COMPLETE`：

- NVIDIA 小電腦平台、session 與顯示器已實際盤點。
- USB Webcam 使用 stable path，mode 已由 `v4l2-ctl` 證明。
- `/cam` 真正解碼成功，且有視覺 artifact。
- simulator 在實際螢幕完整顯示。
- ROI 與 camera-space references 已在新 Webcam rig 重測。
- `/laser` 真正解碼成功，overlay 已視覺驗證。
- API freshness 與 fail-closed 行為通過。
- USB/UVC、restart、CPU/RAM、temperature 經 bounded canary 驗證。
- 公司網路暴露符合 least privilege。
- 沒有把公司 secrets 寫入 public repo。
- backup、manifest 與 rollback command 已保存並讀回。
- 所有未知與現場限制均已列出。

缺少任一項時，狀態只能是 `PARTIAL` 或 `BLOCKED`。

---

## 16. 立即開始的指令

請從**第一階段唯讀盤點**開始，不要立即部署。

第一份回覆只需交付：

1. Target inventory。
2. Raspberry Pi assumptions 與 NVIDIA/USB target 的差異表。
3. Missing prerequisites。
4. Minimal-change adaptation plan。
5. Exact files expected to change。
6. Verification and rollback plan。
7. `needs_owner_confirmation` 清單。

等待 owner 確認後，再進入任何 target mutation。
