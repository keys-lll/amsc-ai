#!/usr/bin/env bash
# 只關閉 start_mac_demo.sh 記錄的判斷端 PID，絕不碰其他程序（例如 Ollama）
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # repo 根目錄
PID_FILE="$ROOT/logs/brain2.pid"                           # start 腳本寫下的 PID 檔
if [ ! -s "$PID_FILE" ]; then                              # 沒檔案＝沒有我們啟動的程序
  echo "找不到 ${PID_FILE}，沒有需要關的判斷端"; exit 0
fi
PID="$(cat "$PID_FILE")"
if kill -0 "$PID" 2>/dev/null; then                        # kill -0 只測試程序是否存在，不送信號
  kill "$PID" && echo "已關閉判斷端 PID=$PID"              # 預設 SIGTERM，讓 Flask 正常結束
else
  echo "PID $PID 已不存在（可能已結束）"
fi
[ -f "$PID_FILE" ] && : >"$PID_FILE"                       # 清空 PID 檔避免下次誤判（不用 rm）
