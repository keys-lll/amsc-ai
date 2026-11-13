# Mac 展示端＋學校桌機（Android 模擬器）現場步驟

架構：Mac 跑判斷端（Flask，0.0.0.0:5001）與視覺端（攝影機）；學校桌機的車機介面透過同一區網連到 Mac。

## 1. 在 Mac 啟動
1. 確認 Ollama 已開（選單列有圖示），且有 `gemma4:e2b`、`bge-m3`。
2. 終端機執行：`bash scripts/start_mac_demo.sh`
3. 腳本會印出 Mac 的 IP（例如 `192.168.50.196`）與「桌機請使用 http://IP:5001/」，等到出現「判斷端 就緒」才會開視覺端。第一次會跳攝影機權限，請允許。
4. 結束：在終端機按 Ctrl+C（會一併關掉判斷端）；若終端機已關，執行 `bash scripts/stop_mac_demo.sh`。log 在 `logs/brain2.log`。

## 2. 網路
- Mac 與桌機必須連**同一個 Wi-Fi／同一網段**（IP 前三段相同）。
- Mac 若有多個 IP（Wi-Fi 與 USB 網卡），挑跟桌機同網段的那個。
- 系統設定 > 網路 > 防火牆：macOS 防火牆目前是開啟的。第一次有連線進來時若跳出「是否允許 python 接受連入連線」，按**允許**；或到防火牆「選項」把 `.venv/bin/python` 設為允許連入。
- 若學校 Wi-Fi 有 **AP 隔離（client isolation）**，桌機會連不到 Mac：改用**手機熱點**，讓 Mac 與桌機都連同一支手機的熱點，並重新執行腳本取得新 IP。

## 3. 桌機先用 curl 測試（連通性）
```
curl http://<IP>:5001/status
```
應回 JSON（含 `gauge_ready`、`priority`）。連不到就回頭檢查第 2 節。

## 4. 桌機設定並安裝 App
1. 在 Android 專案的 `local.properties` 加一行（`<IP>` 換成 Mac 的 IP，注意結尾斜線）：
   `BRAIN2_BASE_URL=http://<IP>:5001/`
2. 執行：`./gradlew :app:installDebug`
3. 開啟模擬器中的 App。換網路／IP 變了要改 `local.properties` 後重新 installDebug。

## 5. 常見問題
- `/status` 逾時：看 `logs/brain2.log`；Ollama 沒開時 AI 會降級成範本句，不影響警示等級。
- 5001 被佔用：先 `bash scripts/stop_mac_demo.sh`，仍佔用再用 `lsof -nP -iTCP:5001` 查是誰。
- 不要用 5000（macOS AirPlay Receiver 佔用）。
