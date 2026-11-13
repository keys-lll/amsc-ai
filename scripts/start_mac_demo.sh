#!/usr/bin/env bash
# 一鍵啟動：判斷端（brain2，背景）＋視覺端（brain1，前景，有攝影機視窗）
# 用法：在任何位置執行 bash scripts/start_mac_demo.sh
# 注意：不含任何金鑰；金鑰由 repo 根目錄的 .env 經 python-dotenv 自動載入

# -u：用到未定義變數就報錯，避免打錯變數名默默變空字串；-o pipefail：管線中任一段失敗都算失敗
set -uo pipefail

# 取得本腳本所在目錄的上一層＝repo 根目錄；這樣不管從哪裡執行都找得到檔案
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# 一定要 cd 到根目錄：brain2 用 `from brain2...` 匯入，且 load_dotenv() 從目前目錄找 .env
cd "$ROOT" || exit 1

LOG_DIR="$ROOT/logs"                       # log 與 PID 檔都放這裡，集中好找
PID_FILE="$LOG_DIR/brain2.pid"             # 記錄「我啟動的」判斷端 PID，stop 腳本只認這個檔
PORT=5001                                  # 判斷端埠號（5000 被 macOS AirPlay 佔用，所以用 5001）
mkdir -p "$LOG_DIR"                        # 資料夾不存在 > 之後寫 log 會失敗，所以先建立

# ---------- (a) 印出區網 IP ----------
IP=""
# 先掃 en0~en5：這台 Mac 同時有 Wi-Fi(en0) 與別的網卡(en5)，桌機要連哪個要看它跟哪個同網段
for IF in en0 en1 en2 en3 en4 en5; do
  CUR="$(ipconfig getifaddr "$IF" 2>/dev/null || true)"   # 沒有 IP 的介面會回錯誤，用 || true 避免中斷
  if [ -n "$CUR" ]; then
    echo "[區網] $IF 的 IP：$CUR  -> 桌機（Android 模擬器）請使用：http://$CUR:$PORT/"
    [ -z "$IP" ] && IP="$CUR"                              # 第一個找到的當作主要 IP
  fi
done
if [ -z "$IP" ]; then
  echo "[警告] 找不到區網 IP，請先連上 Wi-Fi 或手機熱點"
else
  echo "[區網] 主要 IP（en0 優先）：${IP}；桌機要挑跟它同網段（前三段相同）的那個"
fi

# ---------- (b) 檢查 Ollama 與模型 ----------
# 判斷端的本地 AI 要靠 Ollama；沒開時 demo 會退回範本句，所以先確認好
TAGS="$(curl -s -m 3 http://127.0.0.1:11434/api/tags || true)"   # -m 3：最多等 3 秒，不要卡住
if [ -z "$TAGS" ]; then
  echo "[警告] Ollama 沒有在跑（請先開 Ollama app 或執行 ollama serve），仍會繼續啟動但 AI 會降級"
else
  echo "[Ollama] 已在跑"
  for M in gemma4:e2b bge-m3; do           # 判斷端實際使用的兩個模型
    if echo "$TAGS" | grep -q "\"name\":\"$M"; then
      echo "[Ollama] 模型存在：$M"
    else
      echo "[警告] 缺少模型：${M}（請執行 ollama pull ${M}）"
    fi
  done
fi

# ---------- (c) 背景啟動判斷端 ----------
# 若已有舊的 PID 檔且程序還活著，不重複啟動（避免 5001 被佔用）
if [ -s "$PID_FILE" ] && kill -0 "$(cat "$PID_FILE")" 2>/dev/null; then
  echo "[錯誤] 判斷端似乎已在執行（PID $(cat "$PID_FILE")），請先執行 scripts/stop_mac_demo.sh"
  exit 1
fi

# -u：python 不緩衝輸出，log 才能即時看到；-m brain2.app：用模組方式啟動才能正確 import
nohup "$ROOT/.venv/bin/python" -u -m brain2.app >"$LOG_DIR/brain2.log" 2>&1 &
BRAIN2_PID=$!                              # $! 是剛放到背景那個程序的 PID
echo "$BRAIN2_PID" >"$PID_FILE"            # 存起來，stop 腳本與 trap 只會關這個 PID
echo "[判斷端] 啟動中，PID=${BRAIN2_PID}，log：logs/brain2.log"

# 離開（Ctrl+C、視覺端結束、錯誤）時只關自己啟動的判斷端
cleanup() {
  echo; echo "[收尾] 關閉判斷端 PID=$BRAIN2_PID"
  kill "$BRAIN2_PID" 2>/dev/null || true   # 只 kill 自己的 PID，不碰 Ollama 或其他程序
  : >"$PID_FILE"                           # PID 失效了就清空內容（不刪檔，遵守「不用 rm」規則）
}
trap cleanup EXIT                          # EXIT 涵蓋正常結束；下面再把信號轉成 exit 才會觸發
trap 'exit 130' INT TERM                   # Ctrl+C / kill 時走 exit，進而觸發 EXIT 的 cleanup

# 等 /status 回 200，最多 30 秒；沒好就不要開視覺端（連不上只會一直報錯）
READY=0
for _ in $(seq 1 30); do
  CODE="$(curl -s -o /dev/null -m 2 -w '%{http_code}' "http://127.0.0.1:$PORT/status" || true)"
  if [ "$CODE" = "200" ]; then READY=1; break; fi
  kill -0 "$BRAIN2_PID" 2>/dev/null || { echo "[錯誤] 判斷端提前結束，請看 logs/brain2.log"; exit 1; }  # 程序死了就不用再等
  sleep 1
done
if [ "$READY" != "1" ]; then
  echo "[錯誤] 30 秒內 /status 沒回 200，請看 logs/brain2.log"
  exit 1
fi
echo "[判斷端] 就緒：http://127.0.0.1:$PORT/status = 200"

# ---------- (d) 前景啟動視覺端 ----------
# 前景執行：會跳出攝影機視窗，按視窗內的退出鍵或 Ctrl+C 結束
# 第一次執行 macOS 會詢問攝影機權限，請在終端機 App 允許
# 要指定判斷端網址就用 --agent-url（預設即此值；視覺端與判斷端同一台所以用 127.0.0.1）
# 其他可選：--no-ml（只用門檻不用 ML）、--no-agent（不送判斷端）；視覺端沒有 --headless 選項
cd "$ROOT/brain1" || exit 1
"$ROOT/brain1/.venv/bin/python" main.py --agent-url "http://127.0.0.1:$PORT/detect"
