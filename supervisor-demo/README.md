# 光學零件智慧校正 PoC｜主管展示包

## 開啟方式

直接雙擊 `index.html` 即可。若瀏覽器因本機檔案政策不播放影片，請在本目錄啟動本機 HTTP server：

```bash
python3 -m http.server 8765
```

然後開啟：

```text
http://127.0.0.1:8765/index.html
```

## 內容

- `index.html`：主管版互動成果頁，包含完整硬體 BOM、AI HAT+ 使用界線、8 階段辨識演算法、Quest 3 建議架構與互動光路。
- `assets/raw-camera-10s.mp4`：10 秒未處理 `/cam` 實機影像。
- `assets/recognized-20s.mp4`：20 秒 `/laser` 辨識影像。
- `assets/*-poster.jpg`：影片預覽圖。
- `preview-desktop.png`、`preview-mobile.png`：前版整體版面預覽。
- `preview-quest-hardware.png`、`preview-mobile-quest.png`：前版 Quest 3／硬體章節預覽。
- `preview-hardware-algorithm.png`：本次硬體與辨識技術擴充後的最終桌面預覽。
- `preview-mobile-hardware.png`：本次擴充後的最終行動版預覽。
- `VERIFICATION.md`：交付驗證紀錄。
- `SHA256SUMS.txt`：檔案完整性校驗值。

## 重要邊界

互動光路只在瀏覽器內模擬，不會控制 Raspberry Pi 或真實硬體。現階段成果採 camera-space pixels，尚未建立毫米標定、鏡座旋鈕圈數換算或正式雷射安全驗證。

本次辨識使用 Raspberry Pi 5 CPU＋OpenCV；AI HAT+／Hailo-8 雖已安裝並通過實機枚舉，但沒有載入 HEF、沒有執行推論，不能把 Hailo 算力列入本次成果。

Quest 3 章節是下一階段整合設計，不代表已在 Quest 3 實機部署。建議以 WebRTC 傳影像、以現有 `/api/laser/latest` JSON 傳送大字狀態；`stale` 或 `invalid` 時必須清除舊操作指令。
