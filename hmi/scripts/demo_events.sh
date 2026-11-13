#!/usr/bin/env bash
# 2026-10-03新增（下載即用，審查 I-1/I-3）：demo 用的「幕後按鈕」（macOS / Linux）。
# 比喻：舞台劇的幕後工作人員——不用手打 JSON，輸入一個單字就送出對應的偵測事件給判斷端。
#
# 用法（在 hmi 資料夾）：
#   bash scripts/demo_events.sh drowsy     # 嚴重疲勞（urgent，畫面變紅、自動詢問）
#   bash scripts/demo_events.sh yawn       # 打哈欠（normal，畫面變黃）
#   bash scripts/demo_events.sh distract   # 分心未看路
#   bash scripts/demo_events.sh end        # 結束目前警示（送 detected=false）
#   bash scripts/demo_events.sh wait       # 等 16 秒（urgent 維持期 15 秒，之後 /status 才會降級）
#   bash scripts/demo_events.sh reset      # end + wait：一口氣結束警示並等到可以觸發下一個新事件
#   bash scripts/demo_events.sh status     # 看目前 /status 的 priority 與 episode_id
#
# 為什麼需要 end + wait：判斷端「同一段警示 episode」內再送任何事件都不會產生新的 episode（HMI 不會重新唸警示）。
# 要先送 detected=false 結束它，再等 >15 秒讓 /status 降級，之後的新事件才會是新 episode。
#
# 判斷端網址：預設讀 local.properties 的 BRAIN2_BASE_URL（10.0.2.2 換成 127.0.0.1，因為桌機看不到那個別名）；
# 判斷端在別台機器（例如 Mac）時，BRAIN2_BASE_URL 本來就是那台的區網 IP，會直接使用。
# 想強制指定：DEMO_URL=http://192.168.1.23:5001 bash scripts/demo_events.sh drowsy

HMI_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PROPS="$HMI_DIR/local.properties"

if [ -n "$DEMO_URL" ]; then
  BASE="$DEMO_URL"
else
  BASE=""
  [ -f "$PROPS" ] && BASE="$(grep -E '^[[:space:]]*BRAIN2_BASE_URL[[:space:]]*=' "$PROPS" | tail -n 1 | sed -E 's/^[^=]*=//; s/^[[:space:]]+//; s/[[:space:]]+$//; s/\r$//')"
  [ -z "$BASE" ] && BASE="http://10.0.2.2:5001/"
  BASE="$(echo "$BASE" | sed -E 's#//10\.0\.2\.2#//127.0.0.1#')"
fi
BASE="${BASE%/}"   # 去掉結尾斜線，下面統一加

post_detect() {
  echo "送出：$1"
  curl -s --max-time 5 -X POST "$BASE/detect" -H "Content-Type: application/json" -d "$1"
  echo
}

case "$1" in
  drowsy)   post_detect '{"signal_type":"drowsiness","detected":true,"duration_sec":4,"fatigue_index":80,"confidence":0.9}' ;;
  yawn)     post_detect '{"signal_type":"yawning","detected":true,"duration_sec":2}' ;;
  distract) post_detect '{"signal_type":"inattention","detected":true,"duration_sec":3}' ;;
  end)      post_detect '{"signal_type":"drowsiness","detected":false,"duration_sec":0}' ;;
  wait)
    echo "等 16 秒（讓 urgent 維持期過去）..."
    sleep 16
    echo "好了，可以送下一個事件。" ;;
  reset)
    post_detect '{"signal_type":"drowsiness","detected":false,"duration_sec":0}'
    echo "等 16 秒（讓 urgent 維持期過去）..."
    sleep 16
    echo "好了，可以送下一個事件。" ;;
  status)
    curl -s --max-time 5 "$BASE/status" | python3 -c 'import sys,json; d=json.load(sys.stdin); print("priority=%s episode_id=%s source=%s cloud=%s" % (d.get("priority"), d.get("episode_id"), d.get("source"), d.get("cloud_available")))' 2>/dev/null \
      || curl -s --max-time 5 "$BASE/status"
    echo ;;
  *)
    echo "用法：bash scripts/demo_events.sh {drowsy|yawn|distract|end|wait|reset|status}"
    echo "目前判斷端：$BASE"
    exit 1 ;;
esac
