# 工作紀錄：真實場景辨識優化（2026-12-18）

> 位置：N100 `~/pi5-laser-spot-stage0/docs/WORKLOG-20261218-real-scene.md`（branch `ring-edge-band`）。
> 副本：`~/HANDOFF-pi5-laser-spot-20261218.md`。
> 調參數請先讀 [`DETECTOR_TUNING.md`](DETECTOR_TUNING.md)。

## 1. 收尾狀態（2026-12-19 00:05 本地時間）

- **Pi 線上版本 = branch `ring-edge-band` 的 HEAD。** 12 個 `detector/*.py` 和 `config/detector.json` 的 sha256 都已逐一核對一致；`detector.json` 的 sha256 開頭是 `edc6596372876192`。
- `laser-spot-detector.service`：active。只有這個服務被重啟過，Camera、MediaMTX、Web、Kiosk 都沒動。
- 線上表現（容許度 3 px）：
  - 環持續鎖定，資料 100% 有效。
  - 模擬器每 10 秒回中心時 **77/77 判定「已對準」**，校正後的偏移中位數 0.56 px、最大 1.03 px。
  - 綠光漂開時給出「偏轉鏡 A/B + 方向 + px」的調整建議。
  - 每秒 4.8–5.1 幀。
- **branch 只 commit 在 N100 本機，沒有 push，也還沒合併進主 repo。**
- 主 repo `~/pi5-laser-spot`（HEAD `3e77df1`，有使用者未 commit 的 9 個變更）**完全沒碰**。

## 2. 需求與結論

使用者的要求是：辨識真實場景（模擬器改用真實錄影畫面）。流程是先找銀環、算中心，再判斷綠光和米字是否對準；所有數值都要放進設定檔，方便之後隨環境調整。模擬器每 10 秒會回到正中心，這就是驗收依據。

| 問題 | 原因 | 解法 |
|---|---|---|
| 找不到銀環（全部 `ring_partial`） | 真實照片裡銀環是**暗帶**，夾在亮的接收面和亮的背景之間；舊方法假設亮環配暗背景 | 新增邊緣帶法（`ring_edge_*`）：極座標動態規劃找內外邊緣，加上雙側對比、同心、抗溝槽檢查 |
| 中心有透視偏差（外環中心偏約 3.6 px） | 相機斜看螢幕 | `ring_centre_mode=concentric`：用內外橢圓推算真正圓心的投影 |
| 綠光全部是 `no_spot` | 相機讓接收面偏紫（背景約 −36），變暗的雷射只高出背景 55–80，絕對值永遠到不了 40 | `spot_green_baseline=plane`：以局部背景平面為基準（對稱 MAD 修剪），只在目標半徑內找 |
| 光斑中心被拉偏 | 摩爾紋假點、亮度不均、米字分隔線 | `spot_green_min_strong_px=5`、`spot_centre_method=outline_circle` |
| 回中心時 y 偏約 1.8 px | 銀環中心整體偏下（內、外、同心三種中心都偏；光斑本身沒偏） | 校正 `offset_reference_px=[0,-1.8]` |
| 容許度 | 使用者要求收緊 | `offset_tolerance_px` 6 → 4 → 3，`ring_max_step_px` 3 → 2 |

y 偏差的真值用兩種獨立方法確認，兩者一致：
- 把模擬器照片和相機畫面做 SIFT 單應性比對，將舞台 (400, 240) 投影到相機座標。
- 米字分隔線的位置。

## 3. Commits（branch `ring-edge-band`，基底 `3e77df1`）

| commit | 內容 |
|---|---|
| 2907872 | 邊緣帶銀環偵測（真實場景） |
| c9ce3bc | 邊緣帶 DP 加速；haze 測試改寫為「真實中心」不變式 |
| aa4e014 | 同心圓中心、綠光背景平面、強像素數、光斑外形圓；新參數，預設保持舊行為 |
| 048f13f | 設定：`offset_reference_px` [0, −1.8] |
| c849b2a | 調整手冊 + `bin/dwell_offset.py` + `bin/replay_clip.py` |
| a587fef | README 連到手冊 |
| 1728436 | 設定：容許度 6.0 → 4.0 |
| 0e49129 | 手冊紀錄 |
| 6faf762 | 設定：容許度 4.0 → 3.0，`ring_max_step_px` 3.0 → 2.0 |
| f4c5b72 | 手冊紀錄 |
| （本檔） | 工作紀錄 |

測試：基準 709 個 → 目前 **746 個全部通過**（`/usr/bin/python3 -m pytest -q -p no:cacheprovider`）。

## 4. Pi 部署紀錄

每次都有備份和 `RECEIPT.txt`（改前改後的 hash 與還原指令），位置是 `/opt/pi5-laser-spot/backups/`：

| UTC | 內容 | 備份目錄 |
|---|---|---|
| 12-18 08:58 | 銀環邊緣帶（2907872） | `ring-edge-band-20261218T085847Z` |
| 12-18 09:27 | c9ce3bc + aa4e014 + 新參數 | `real-scene-target-green-20261218T092720Z` |
| 12-18 09:40 | offset_reference [0, −1.8] | `offset-ref-y-20261218T094021Z` |
| 12-18 14:46 | 容許度 4.0 | `tolerance-4px-20261218T144637Z` |
| 12-18 16:03 | 容許度 3.0、step 2.0 | `tolerance-3px-20261218T160323Z` |

**全部退回今天之前的版本**：用第一個備份 `ring-edge-band-20261218T085847Z`。它保存了 08:58 以前的 `detector/*.py` 和 `config/detector.json`。把兩者都還原，再重啟 `laser-spot-detector`。

## 5. 證據與工具

`~/pi5-laser-spot-stage0/evidence/recognition-20261218/`（gitignored，約 54 MB）：

- `cam32.mp4`：32 秒的 /cam 錄影（相機重開後的視角；最後一幀螢幕被碰到、位移約 19 px）
- `raw/`：30 幀舊視角
- `scene.png`：模擬器背景照片
- `api_*.jsonl`：每階段的線上 API 取樣
- `tools/`：開發用原型和分析腳本，包括 `homography_truth.py`（單應性真值）、`dwell_truth.py`（米字分隔線真值）、`spot_estimators.py`、`replay_pipeline.py` 等

正式工具已放進 repo：`bin/dwell_offset.py`（量回中心偏移、建議校正值）、`bin/replay_clip.py`（用正式流程離線跑錄影）。

## 6. 未完成 / 待決事項

1. **Pi 供電不足**（使用者處理中）：`throttled=0x50000`，開機後仍有 Undervoltage 事件，EXT5V 約 4.92 V。需要 5V 5A 電源或更好的線。
2. **校正值只適用目前的相機位置**。相機移動或重新對焦後，照手冊 7.1 重新量。
3. **x 方向約 −0.6 px 的殘差**沒有校正，因為不同資料來源的結果不一致。
4. **branch 還沒合併**：要合併進主 repo 或 push，需使用者決定（主 repo 有使用者自己的未 commit 工作）。
5. 若要把容許度收到 2 px 以下，得先降低光斑和環中心的雜訊（回中心時最大偏移約 1 px）。
6. 單位仍是相機 px。畫面上的「UNCALIBRATED PX ONLY」依使用者指示保留。
