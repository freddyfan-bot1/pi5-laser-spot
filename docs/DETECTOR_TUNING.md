# 偵測器調整手冊（Detector Tuning Manual）

本文件寫給之後接手調整 Pi 5 雷射光斑偵測器的 agent（或人）。內容涵蓋：系統怎麼判斷、每個參數的作用、出現什麼症狀該調哪個參數、怎麼離線試、怎麼安全部署、怎麼還原。

> 本次工作的完整紀錄：[`WORKLOG-20261218-real-scene.md`](WORKLOG-20261218-real-scene.md)。
>
> 最後更新：2026-12-18。數值以 `config/detector.json`（branch `ring-edge-band`，commit `048f13f`）為準。如果本文與程式碼不一致，**以程式碼與 `detector/laser_config.py` 的註解為準**，並修正本文。

---

## 0. 先讀：不可違反的規則

1. **每一次部署到 Pi 都必須有使用者在對話中明確下令**（例如「部署」）。離線試驗、讀取 API、錄影則不需要。
2. **只重啟 `laser-spot-detector.service`。** 不要修改或重啟 Camera、MediaMTX、Web、Kiosk。
3. **不要用 `deploy/deploy.sh` 調參數。** 它是整套安裝腳本，會動到 systemd 服務與 `/etc/mediamtx.yml`。調參數只換 `config/detector.json`，見第 6 節。
4. **不要把整個 working tree 同步到 Pi。** 只複製要換的檔案，並先核對 sha256。
5. **每次部署都要留備份和 `RECEIPT.txt`**（改前改後的 hash 和還原指令），見第 6 節。
6. **N100 的 `/home/freddy/pi5-laser-spot` 裡有使用者未 commit 的工作，不要碰。** 開發在 worktree `~/pi5-laser-spot-stage0`（branch `ring-edge-band`）進行，只 commit 在本機，使用者沒要求就不要 push。
7. **SSH 私鑰只用路徑**（`-i ~/.ssh/id_ed25519_hermes_pi109 -o IdentitiesOnly=yes`），不讀取、不複製、不提交。密碼和 token 不進 Git。
8. **程式碼變更和設定變更分開 commit。**
9. **絕不發布過時的或先前的目標。** 偵測失敗時，系統應該顯示「追蹤中」，不能沿用舊值。

---

## 1. 環境速查

| 項目 | 位置 |
|---|---|
| 開發機 N100 | `ssh n100`（freddy@192.168.1.50），worktree `~/pi5-laser-spot-stage0` |
| Pi 5 | `ssh pi5`（freddyfan@192.168.1.109），有 NOPASSWD sudo |
| Pi 上的程式 | `/opt/pi5-laser-spot/`（root 擁有），`detector/*.py`、`config/detector.json` |
| Pi 上的備份 | `/opt/pi5-laser-spot/backups/<名稱>-<UTC時間>/RECEIPT.txt` |
| 偵測服務 | `laser-spot-detector.service`（以 freddyfan 身分執行） |
| 即時 API | `http://192.168.1.109:8091/api/laser/latest` |
| 原始相機串流 | `rtsp://192.168.1.109:8554/cam` |
| 標註後串流（操作者看的畫面） | `rtsp://192.168.1.109:8554/laser` |
| 模擬器 | `/opt/pi5-laser-spot/web/index.html` + `assets/production-scene-20261230.png`（800×480 舞台；X 交點 (400, 240)，銀環內圈中心約 (400, 233)） |
| 證據與錄影 | N100 `~/pi5-laser-spot-stage0/evidence/recognition-20261218/`（gitignored；`cam32.mp4` 是 32 秒的 /cam 錄影） |

**N100 上的 Python**：使用 `/usr/bin/python3`。測試指令：`/usr/bin/python3 -m pytest -q -p no:cacheprovider`，目前 746 個全部通過。

---

## 2. 系統怎麼判斷

```
相機 /cam ─► 處理畫面 640×640 ─► ① 找銀環 ─► ② 算目標中心 ─► ③ 找綠光光斑
         ─► ④ 偏移 = 光斑 − 中心 ─► ⑤ 減去校正值 offset_reference_px
         ─► ⑥ 判斷：mirror_a ↔ dx（水平），mirror_b ↔ dy（垂直）
         ─► ⑦ 狀態：請調整 / 調整中 / 已對準 / 追蹤中 ─► API + /laser 疊圖
```

- **① 找銀環**：先試舊的灰階切割輪廓法（`ring_rel_threshold` 等）。失敗時改用「邊緣帶」法（`ring_edge_*`）：從 Hough 圓種子出發，用極座標動態規劃找環的內外邊緣，再擬合橢圓。必須連續 `ring_lock_frames` 幀，且每幀中心移動不超過 `ring_max_step_px`，才算鎖定。
- **② 目標中心**：`ring_centre_mode=concentric` 時，用內外兩個橢圓推算真正圓心的投影，可以消除相機斜看造成的透視偏差（約 3.6 px）。
- **③ 綠光**：分數 = G − max(R, B)，再減去目標附近接收面的局部背景平面。種子門檻是 `spot_green_excess_min`，延伸門檻是 `spot_green_grow_min`。光斑中心用發光圓盤外形擬合出的圓。
- **⑥ 判斷方向**：光斑在中心右邊 → 偏轉鏡 A 向左；光斑在中心下方 → 偏轉鏡 B 向上。偏移超過 `offset_tolerance_px` 時會給出調整建議。
- **⑦ 狀態**：連續 `stable_frames` 幀都在容許範圍內才顯示「已對準」；部分在範圍內顯示「調整中」。信心值低於 `min_alignment_confidence`，或任何一步失敗，就顯示「追蹤中」，不給建議。

**模擬器的驗收訊號**：綠光**每 10 秒會回到正中心停留約 2 秒**，這時真實偏移應該是 (0, 0)。所有校正和驗收都以這段停留為準。

---

## 3. 看懂即時狀態

```bash
curl -s http://192.168.1.109:8091/api/laser/latest | python3 -m json.tool
```

| 欄位 | 意義 |
|---|---|
| `status` / `status_text` | `please_adjust` 請調整 · `adjusting` 調整中 · `aligned` 已對準 · `undetermined` 追蹤中 |
| `findings` | 調整建議，例如 `{"part":"mirror_a","direction":"left","magnitude":7.5}` |
| `raw_offset_px` | 光斑 − 中心（還沒校正） |
| `offset_reference_px` | 目前的校正值 |
| `corrected_offset_px` | raw − reference，判斷用的就是這個 |
| `valid` / `stale` / `age_ms` | 資料是否有效、是否過時 |
| `diagnostics.reason` | 失敗原因；`null` 代表這幀量測完整，代碼見第 5 節 |
| `diagnostics.reference.locked` | 銀環是否已鎖定 |
| `diagnostics.detector_fps` | 實際分析幀率，目標是約 5 |
| `diagnostics.spot_area_px` | 光斑面積（px） |

標註畫面左上角會顯示狀態、建議，以及 `raw=… ref=… corr=…`、`tgt=silver_ring LOCK c=(x,y)`。要看一幀的話，在 N100 上執行：

```bash
ffmpeg -rtsp_transport tcp -i rtsp://192.168.1.109:8554/laser -frames:v 1 -y laser_now.png
```

---

## 4. 參數總表（`config/detector.json`）

所有參數都會在 `laser_config._validate` 裡檢查。不合法的值會讓服務**拒絕啟動**，所以部署前一定要做 preflight（第 6 節）。

### 4.1 判斷容許度（最常調）

| 參數 | 目前值 | 作用 / 何時調 | 限制 |
|---|---|---|---|
| `offset_tolerance_px` | 3.0 | 偏移在這個距離內才算對準。要收緊就調小（2026-12-18：6.0 → 4.0 → 3.0） | > 0，而且**必須大於 `ring_max_step_px`** |
| `stable_frames` | 3 | 連續幾幀在範圍內才顯示「已對準」（5 fps 下 3 幀約 0.6 秒） | 整數 ≥ 1 |
| `angle_tolerance_deg` | 2.5 | 十字角度容許值。目前米字固定（`adjustable_crosses=false`），用不到 | (0, 45) |
| `min_alignment_confidence` | 0.20 | 信心值低於這個就不給結論。這是安全底線，**不是調校旋鈕** | [0, 上限] |

收緊的參考：回中心時校正後的偏移最大約 0.8 px。目前 3.0 已驗證可用；**低於約 2 px 時，回中心時可能被誤判成「請調整」**，要再收緊得先降低光斑和環中心的雜訊。`ring_max_step_px` 不要低於約 1.0（正常每幀變化最大約 0.8 px）。

### 4.2 校正值

| 參數 | 目前值 | 作用 |
|---|---|---|
| `offset_reference_px` | `[-0.9, -3.2]` | 已知對準時量到的固定偏差（相機 px）。判斷會先減掉它 |

目前值的依據（2026-12-23，相機重新對準後）：線上量兩次各 60 秒，raw 中位數為 (−0.94, −3.18) 和 (−0.94, −3.27)；另一段 5 分鐘錄影在整個漂移範圍擬合出 (−0.8, −2.9)。**這個值只適用目前的相機位置。相機移動或重新對焦後必須重新量**（第 7.1 節）。舊相機位置的值是 [0, −1.8]。

### 4.3 綠光光斑

| 參數 | 目前值 | 作用 / 何時調 | 限制 |
|---|---|---|---|
| `spot_color_mode` | `green_excess` | 用 G − max(R, B) 找光斑 | |
| `spot_green_excess_min` | 40 | 種子門檻（高於背景多少）。光斑偏暗、常抓不到 → 調低；誤抓 → 調高 | (0, 255] |
| `spot_green_grow_min` | 25 | 延伸門檻，決定光斑邊界 | (0, excess_min) |
| `spot_green_baseline` | `plane` | 背景基準：`none` 是舊的絕對值算法，`median` 是常數基準，`plane` 是平面擬合 | |
| `spot_green_baseline_radius_px` | 60 | 只在目標周圍這個半徑內估背景、找光斑。接收面在畫面中變大或變小時調整（約為接收面半徑） | (0, 10000) |
| `spot_green_min_strong_px` | 5 | 一個區塊至少要有幾個強綠像素才算光斑。摩爾紋假點變多 → 調高 | 整數 ≥ 1 |
| `spot_centre_method` | `outline_circle` | 光斑中心用外形擬合的圓（不受亮度不均和米字分隔線影響）。`weighted` 是舊的加權重心 | |
| `min_spot_area_px` / `max_spot_area_px` | 40 / 20000 | 光斑面積的合理範圍 | 0 < min < max |

### 4.4 銀環

| 參數 | 目前值 | 作用 / 何時調 |
|---|---|---|
| `reference_mode` | `silver_ring` | 以銀環為基準。不要改 |
| `roi` | `[20,120,470,360]` | 分析區域 `[x,y,w,h]`。**相機移動後，環必須完整落在 ROI 內** |
| `ring_min_axis_px` / `ring_max_axis_px` | 140 / 320 | 外環直徑的合理範圍。相機拉近或拉遠時調整 |
| `ring_min_axis_ratio` | 0.80 | 短軸/長軸下限。相機斜看得更厲害時調低 |
| `ring_min_coverage` | 0.80 | 邊緣需覆蓋的比例。環被遮住一部分時會失敗（這是刻意的） |
| `ring_max_fit_rms_px` | 2.5 | 橢圓擬合誤差上限 |
| `ring_lock_frames` | 3 | 連續幾幀一致才鎖定 |
| `ring_max_step_px` | 2.0 | 鎖定後每幀中心/軸長的最大變化量。**必須小於 `offset_tolerance_px`**。實測正常每幀變化 < 0.8 px（p99 < 0.5），相機被碰到時會跳約 19 px（這時重新鎖定是正確行為） |
| `ring_rel_threshold` / `ring_extra_rel_thresholds` | 0.24 / [0.30,0.36] | 舊灰階切割法的門檻（適用於亮環配暗背景） |
| `ring_edge_fallback` | `true` | 啟用邊緣帶法（真實場景必須開，設 `false` 等於整個關掉） |
| `ring_edge_contrast_min` | 12.0 | 環帶和兩側的最低灰階對比。場景對比變低、找不到環 → 調低；誤抓其他圓形結構 → 調高 |
| `ring_edge_min_grad` | 2.0 | 邊緣最低梯度 |
| `ring_centre_mode` | `concentric` | 用內外環推算真正圓心。`outer_ellipse` 是舊算法（有透視偏差） |

### 4.5 其他（一般不需要動）

`analysis_fps`（5）、`output_fps`（10）、`ema_alpha`（0.35，偏移的平滑程度）、`stale_ms`（1000）、曝光相關的 `underexposed_*` / `overexposed_*`、疊圖字型、編碼參數。

### 4.5 可拆卸十字（＋）辨識 `cross_detection`

只判斷＋有沒有裝，不判斷角度，也不影響光路狀態。結果在 API 的 `cross_detection`：`status`（`installed` / `removed` / `undetermined`）、`plus_pattern_detected`（未確認時為 `null`）、`message`、`reason`，以及每條線的對比 `plus_contrast` [0°, 90°]、`x_contrast` [45°, 135°]。對比約 1 代表有暗線，約 0 代表沒有。

長度的單位都是銀環外半徑的比例。設定檔只需要寫想改的鍵，其他用預設值。

| 參數 | 目前值 | 作用 / 何時調 |
|---|---|---|
| `enabled` / `removable` | true / true | `removable=false` 時永遠不會回報 `removed` |
| `confirm_frames` | 3 | 連續幾個新分析幀一致才下結論；任何無效幀都重新計數 |
| `lit_radius` | 0.23 | 光斑半徑。換光源或接收面時重量 |
| `plus_width` / `x_width` | 0.047 / 0.0235 | 遮光線寬 |
| `centre_exclusion` | 0.04 | 交會處不列入計算的半徑 |
| `min_amplitude` | 20 | 光斑綠色強度下限 |
| `present_min` / `absent_max` | 0.55 / 0.30 | 對比高於前者算有線，低於後者算沒線，中間不判斷。實測已裝約 0.7–1.0、拆除約 −0.2–0.1 |
| `max_stderr` | 0.12 | 對比的誤差高於這個就當作看不清楚。誤報 `removed` 時先調低這個 |
| `min_petal_light` | 0.4 | 任一瓣的亮度低於應有的這個比例，就視為被遮住（只看應該亮的像素） |

`reason`：`cross_confirming` 確認中 · `cross_x_not_seen` 連 X 都看不清 · `cross_plus_not_observable` 光斑沒照到＋的兩條線 · `cross_covered` 被遮住 · `cross_ambiguous` 證據介於兩者之間 · `cross_weak_light` 光太弱。

實拍驗證（相機位置與亮度 0.85 固定，標準答案來自 `bin/sim_control_server.py` 的事件紀錄）：自然漂移 5 分鐘，40/40 次拆除都抓到，約 0.45 秒（最長 0.6 秒）後確認；光斑推到 stage 上 35 px 遠時 10/17，其餘回報 `undetermined`。兩段都沒有已確認的誤報。**已知限制**：遮擋物剛好像一條線時，已拆除仍可能被判成已安裝（合成手指測試，單幀 3/530）。

### 4.6 旋鈕指引 `knob_guidance`

把 `findings` 的偏移方向換成「轉哪顆、順時針或逆時針」，結果在 API 的 `knob_guidance`（沒有可信的指引時是空陣列）。不影響 `findings`，也不輸出圈數或角度。順／逆時針以正對螺絲頭為準。

| 參數 | 目前值 | 作用 |
|---|---|---|
| `enabled` | true | 關閉時永遠是空陣列 |
| `profile` / `verified` | `simulator` / false | `simulator` 以外的 profile 必須 `verified=true` 才會輸出。**在實體鏡上確認 A/B 標籤、相機方向和四顆旋鈕的實際位移之前，不要改成 true** |
| `active_mapping` | 由 `profile` 決定（見下表） | 每軸用哪顆旋鈕、哪個方向。平常不用寫；寫了會蓋過 profile 的內建值 |
| `single_step_adjustment` | true | 只提示偏移較大的一軸（相同時先 X）；false 時兩軸都提示 |

內建 profile（方向都是 `/cam` 畫面上光點移動的方向）：

| `profile` | 左右（x） | 上下（y） | 依據 |
|---|---|---|---|
| `simulator` | A-X：順時針向右、逆時針向左 | B-Y：順時針向下、逆時針向上 | 模擬器約定 |
| `mockup` | A1：順時針向左、逆時針向右 | B2：順時針向上、逆時針向下 | 2026-12-29 在 Mockup 實測四顆螺絲（1 = 靠近使用者，2 = 遠離；另一軸約偏 4 px） |

**兩者的順／逆時針相反，不要混用。** 切到 Mockup 時設 `"profile": "mockup", "verified": true`；相機裝法改變（旋轉、顛倒、鏡像）就要重測，並通知頭盔 App。同時要重新校正 `offset_reference_px`（第 7.1 節）。

只有狀態是 `please_adjust`、銀環已鎖定、信心值達 `min_alignment_confidence` 時才會輸出。實拍驗證：光斑推到各方向的 3.7 分鐘影片，1027 個有指引的分析幀方向全部正確（以模擬器的實際位置為準）。

---

## 5. 症狀對照表

| 症狀（`diagnostics.reason` 或畫面） | 可能原因 | 先看 / 先調 |
|---|---|---|
| `ring_acquiring` 持續超過 1 秒 | 環一直無法鎖定，或中心一直在跳 | `ring_max_step_px`，以及環是否完整在畫面中 |
| `ring_not_found` / `ring_partial` | 環不在 ROI 內、被遮住，或對比太低 | `roi`；`ring_edge_contrast_min` 調低 |
| `ring_implausible` | 環的大小或形狀不在範圍內 | `ring_min/max_axis_px`、`ring_min_axis_ratio` |
| `ring_poor_fit` | 擬合誤差大，或同心圓推算失敗 | `ring_max_fit_rms_px`；畫面是否模糊或晃動 |
| `ring_not_outer` | 抓到的是溝槽或其他圓，不是外環 | 一般不要放寬；檢查場景 |
| `ring_ambiguous` | 畫面中有兩個以上的候選環 | 縮小 `roi` |
| `no_spot` | 綠光太弱或不在搜尋範圍內 | `spot_green_excess_min`、`spot_green_baseline_radius_px` |
| `spot_area_out_of_bounds` | 光斑過大或過小 | `min/max_spot_area_px`；是否把別的綠色區域併進來了 |
| `underexposed` / `overexposed` | 曝光不對 | 先處理相機或螢幕亮度，不要先動門檻 |
| 回中心時不是「已對準」，偏移固定偏向一邊 | 相機位置變了，校正值失效 | 重新校正 `offset_reference_px`（第 7.1 節） |
| 回中心時偏移跳動大（std > 1 px） | 光斑抓到雜訊 | `spot_green_min_strong_px` 調高 |
| 狀態在「已對準」和「請調整」之間跳 | 容許度太緊 | `offset_tolerance_px` 調大，或 `stable_frames` 調大 |
| `detector_fps` 明顯低於 5 | Pi 負載高或降頻 | `vcgencmd get_throttled`（見第 9 節的供電問題） |

---

## 6. 部署流程（只改設定檔）

**前提：使用者已在對話中明確說「部署」。**

### 6.1 在 N100 上修改、測試、commit

```bash
cd ~/pi5-laser-spot-stage0
# 1) 修改 config/detector.json
# 2) 驗證設定可以載入
/usr/bin/python3 -c "import sys; sys.path.insert(0,'detector'); from laser_config import load_config; load_config('config/detector.json'); print('OK')"
# 3) 離線試跑（第 7.2 節）
/usr/bin/python3 bin/replay_clip.py evidence/recognition-20261218/cam32.mp4
# 4) 全部測試。有些測試鎖定了出貨值，數值改了就要同步更新那些測試，並寫明依據
/usr/bin/python3 -m pytest -q -p no:cacheprovider
# 5) 只 commit 設定（和被鎖定值的測試），訊息要寫依據與實測數字
git add config/detector.json tests && git commit
```

### 6.2 放到 Pi 暫存區、核對、preflight

```bash
# 從 N100 推過去（用 hermes 金鑰，只用路徑）
PI="ssh -i $HOME/.ssh/id_ed25519_hermes_pi109 -o IdentitiesOnly=yes freddyfan@192.168.1.109"
$PI 'rm -rf /tmp/cfg-stage && mkdir /tmp/cfg-stage'
cat config/detector.json | $PI 'cat > /tmp/cfg-stage/detector.json'
sha256sum config/detector.json
$PI 'sha256sum /tmp/cfg-stage/detector.json'        # 兩邊必須一致
# 只應該看到預期中的差異
$PI 'diff /opt/pi5-laser-spot/config/detector.json /tmp/cfg-stage/detector.json'
# preflight：用 Pi 上的程式載入新設定
$PI 'cd /opt/pi5-laser-spot/detector && python3 -c "import laser_config; laser_config.load_config(\"/tmp/cfg-stage/detector.json\"); print(\"PREFLIGHT_OK\")"'
```

### 6.3 備份、原子替換、只重啟偵測服務（在 Pi 上執行）

```bash
set -e
R=/opt/pi5-laser-spot; S=/tmp/cfg-stage; TS=$(date -u +%Y%m%dT%H%M%SZ)
B=$R/backups/<簡短名稱>-$TS
sudo mkdir -p $B/config && sudo cp -p $R/config/detector.json $B/config/
sudo install -m 664 -o root -g root $S/detector.json $R/config/.detector.json.new
sudo mv -f $R/config/.detector.json.new $R/config/detector.json
{ echo "deploy: <改了什麼>, commit <hash>"; echo "utc: $TS"
  echo "before:"; sha256sum $B/config/detector.json
  echo "after:";  sha256sum $R/config/detector.json
  echo "rollback: sudo cp -p $B/config/detector.json $R/config/ && sudo systemctl restart laser-spot-detector"
} | sudo tee $B/RECEIPT.txt
sudo systemctl restart laser-spot-detector
sleep 6; systemctl is-active laser-spot-detector
journalctl -u laser-spot-detector --since "-15s" --no-pager | grep -iE "error|traceback|api listening"
rm -rf $S
```

如果要換 `detector/*.py`（程式碼），流程相同：每個檔案都備份到 `$B/detector/`，用 `install` 產生 `.新檔名.new` 再 `mv`，RECEIPT 要列出所有檔案。

### 6.4 上線後驗收（必做）

```bash
/usr/bin/python3 bin/dwell_offset.py --seconds 60      # 在 N100 上執行
```

通過條件：
- `valid` 全部為 true，環 `locked`，`detector_fps` 約 5。
- 回中心時的 `corrected` 中位數 |x|、|y| < 0.5 px，而且回中心時狀態是「已對準」。
- 綠光漂開時，`findings` 的鏡子和方向正確：x 為正 → mirror_a 向左；y 為正 → mirror_b 向上。

### 6.5 還原

照該次備份的 `RECEIPT.txt` 最後一行執行即可。例如：

```bash
B=/opt/pi5-laser-spot/backups/offset-ref-y-20261218T094021Z
sudo cp -p $B/config/detector.json /opt/pi5-laser-spot/config/ && sudo systemctl restart laser-spot-detector
```

---

## 7. 常見工作

### 7.1 重新校正 `offset_reference_px`（相機移動後必做）

1. 確認環已鎖定、綠光每 10 秒會回中心。
2. 在 N100 上跑兩次，每次至少 60 秒：
   ```bash
   /usr/bin/python3 bin/dwell_offset.py --seconds 60
   ```
   工具會印出回中心時 raw 的中位數，以及建議的 `offset_reference_px`。
3. **只採用兩次結果一致的軸**（差距 < 0.3 px），而且最好能用錄影離線驗證（7.2）。不一致的軸就留 0，並記下原因。
4. 照第 6 節部署。驗收時 `corrected` 中位數應接近 0。
5. 在 commit 訊息和第 4.2 節更新數值與依據。

### 7.2 離線試參數（不碰 Pi）

```bash
# 錄一段新的 /cam（建議 ≥ 32 秒，涵蓋 3 次回中心）
ffmpeg -rtsp_transport tcp -i rtsp://192.168.1.109:8554/cam -t 32 -c copy /tmp/cam.mp4
# 用出貨設定跑
/usr/bin/python3 bin/replay_clip.py /tmp/cam.mp4
# 臨時覆蓋參數，不必改檔案
/usr/bin/python3 bin/replay_clip.py /tmp/cam.mp4 --set '{"offset_tolerance_px": 4.0, "spot_green_excess_min": 35}'
```

看三樣：回中心的時間點（約 t ≈ 9–11、19–21、29–31 秒，視錄影起點而定）是否都是 `aligned`、`reason` 統計裡失敗是否增加、`measure ms` 的 p95 是否低於約 110 ms（N100）。Pi 大約慢 1.6 倍，p95 必須低於 200 ms，才撐得住每秒 5 幀。

### 7.3 收緊容許度

1. 先用 7.2 試，例如 `--set '{"offset_tolerance_px": 4.0}'`。
2. `ring_max_step_px`（目前 2.0）必須比容許度小，容許度要低於 2.0 時得一起調小，否則服務會拒絕啟動。
3. 照第 6 節部署並驗收。

---

### 7.4 重新對焦（相機、螢幕或圓環移動後）

焦距只在 `pi-camera-rtsp` 啟動時掃描一次，之後固定。移動後執行（畫面中斷約 13 秒）：

```bash
sudo systemctl restart pi-camera-rtsp
journalctl -u pi-camera-rtsp -n 20 -o cat | grep focus     # 應看到 focus locked at <數值>
```

看到 `focus not found` 時，會沿用上次成功的焦距。掃描區域與範圍在 N100 `~/pi5-camera-web/cameras.py` 的 `focus`。對焦後要重做 7.1。

---

## 8. 程式碼變更（不只是調參）

- 改 `detector/*.py` 時，新參數一律加進 `laser_config.DEFAULT_CONFIG`。**預設值必須保持舊行為**，在 `_validate` 加型別和範圍檢查，在 `config/detector.json` 打開新行為，註解要寫依據和實測數字。
- 先寫會失敗的測試，再實作。真實場景的測試放在 `tests/test_real_scene_target.py` 和 `tests/test_ring_edge_band.py`。
- 在 Pi 上測效能：把檔案放到 `/tmp/<目錄>`，用 `nice -n 10` 跑，測完刪掉。**不要在 `/opt` 底下試。**

---

## 9. 已知問題

- **Pi 供電不足**：`vcgencmd get_throttled` 是 `0x50000`，`journalctl -k` 有多次 `Undervoltage detected`，EXT5V 約 4.87–4.93 V。這是硬體問題（需要 5V 5A 電源或更好的線），可能導致畫面消失或降頻。**看到 fps 掉、畫面異常時，先查這個。**
- **校正值只適用目前的相機位置**：相機一動就要重做 7.1。
- **單位是相機 px，不是 mm**：畫面上的「UNCALIBRATED PX ONLY」是刻意保留的提示，不要移除。
- **N100 上的 Hermes watchdog**（`~/.hermes/scripts/pi5_cam_stability_watchdog.py`，每分鐘一次）只做記錄，不會重開 Pi。樣本在 `~/.local/state/hermes/pi5-cam-stability/`。

---

## 10. 變更紀錄

| 日期 (UTC) | 內容 | commit | Pi 備份 |
|---|---|---|---|
| 2026-12-18 08:58 | 銀環邊緣帶法 | 2907872 | `ring-edge-band-20261218T085847Z` |
| 2026-12-18 09:27 | DP 加速、同心圓中心、綠光背景平面、光斑外形圓、新參數 | c9ce3bc + aa4e014 | `real-scene-target-green-20261218T092720Z` |
| 2026-12-18 09:40 | `offset_reference_px` 改為 [0, −1.8] | 048f13f | `offset-ref-y-20261218T094021Z` |
| 2026-12-18 14:46 | `offset_tolerance_px` 6.0 → 4.0 | 1728436 | `tolerance-4px-20261218T144637Z` |
| 2026-12-18 16:03 | `offset_tolerance_px` 4.0 → 3.0，`ring_max_step_px` 3.0 → 2.0 | 6faf762 | `tolerance-3px-20261218T160323Z` |
| 2026-12-23 15:43 | 可拆卸十字辨識（V3 1B），`offset_reference_px` 改為 [−0.9, −3.2] | df5aa82 + 599a7fd | `v3-phase1b-20261223T154310Z` |
| 2026-12-23 16:13 | 旋鈕指引（V3 1C）、Quest 頁十字與旋鈕顯示、遮蔽檢查修正 | d9341a9 + 778af90 + 542a480 | `v3-phase1c-20261223T161356Z` |
| 2026-12-29 06:05 | 內建 `mockup` 螺絲 profile（A1／B2，2026-12-29 實測方向）；出貨值仍是 `simulator` | ed96e4b | `mockup-knob-profile-20261229T060506Z` |
| 2026-12-31 09:11 | `green_x` 程式、模擬畫面改用 2026-12-30 正式機錄影 | 3f25051 + 0d12ac4 | `green-x-sim-20261231T091128Z` |
| 2026-12-31 09:14 | Pi 改用 `config/detector-green-x-sim.json`：`green_x`、ROI 縮到受光面（避開摩爾紋）、`offset_reference_px` [−1.1, 0.9]；`cross_detection` 關閉（需要銀環） | 本次 commit | `green-x-config-20261231T091423Z` |
| 2026-12-31 14:42 | 相機焦距鎖定：`bin/camera_focus.py` 在串流啟動前掃描，`pi-camera-rtsp.sh`（由 N100 `~/pi5-camera-web` 產生）以固定焦距啟動 | 本次 commit | `focus-lock-20261231T144228Z` |
| 2026-12-31 14:48 | 焦距鎖定且相機擺位改變後重新校正：ROI [190, 215, 212, 192]、`offset_reference_px` [−0.7, −0.35] | 本次 commit | `green-x-recal-20261231T144807Z` |

之後每次調整都在這張表加一列。
