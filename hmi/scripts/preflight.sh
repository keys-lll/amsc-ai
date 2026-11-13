#!/usr/bin/env bash
# 2026-10-03新增（下載即用）：HMI 建置前的前置檢查（macOS / Linux）。
# 比喻：飛行前檢查表——起飛（按 Run）之前先確認鑰匙圈、判斷端有沒有活著，省得上了車才發現沒油。
# 用法：在 hmi 資料夾裡執行  bash scripts/preflight.sh
# 不會修改任何檔案、不會印出金鑰（只顯示「已設定／長度」）。

# 不用 set -e：我們要檢查完所有項目再統一回報，而不是遇到第一個失敗就中止
HMI_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # 不管從哪個資料夾呼叫，都定位到 hmi/
PROPS="$HMI_DIR/local.properties"
ERRORS=0
WARNS=0

ok()   { echo "  [OK]   $1"; }
warn() { echo "  [注意] $1"; WARNS=$((WARNS+1)); }
bad()  { echo "  [錯誤] $1"; ERRORS=$((ERRORS+1)); }

# 讀 local.properties 的某個鍵：取「第一個等號之後」全部內容，去掉前後空白與換行符號（Windows 編輯過會有 \r）
get_prop() {
  grep -E "^[[:space:]]*$1[[:space:]]*=" "$PROPS" 2>/dev/null | tail -n 1 \
    | sed -E "s/^[^=]*=//; s/^[[:space:]]+//; s/[[:space:]]+\$//; s/\r\$//"
}

echo "== HMI 前置檢查 =="
echo "專案資料夾：$HMI_DIR"
echo

echo "1) local.properties"
MAPS_KEY=""; BASE_URL=""
if [ ! -f "$PROPS" ]; then
  bad "找不到 $PROPS"
  echo "         做法：用 Android Studio 開一次 hmi 專案（會自動產生，內含 sdk.dir=...），再補上下面兩行："
  echo "           MAPS_API_KEY=你的金鑰"
  echo "           BRAIN2_BASE_URL=http://<判斷端IP>:5001/"
else
  ok "local.properties 存在"
  MAPS_KEY="$(get_prop MAPS_API_KEY)"
  BASE_URL="$(get_prop BRAIN2_BASE_URL)"
  if [ -z "$MAPS_KEY" ]; then
    bad "MAPS_API_KEY 沒設定或是空的（地圖會灰屏；沒有金鑰也想先跑，可暫填 MAPS_API_KEY=MISSING_KEY）"
  elif [ "$MAPS_KEY" = "MISSING_KEY" ]; then
    warn "MAPS_API_KEY 是佔位值 MISSING_KEY：可以編譯與執行，但地圖會灰屏"
  else
    ok "MAPS_API_KEY 已設定（${#MAPS_KEY} 個字元，內容不顯示）"
  fi
  if [ -z "$BASE_URL" ]; then
    bad "BRAIN2_BASE_URL 沒設定或是空的（模擬器請填 http://10.0.2.2:5001/；真平板填判斷端的區網 IP）"
  else
    ok "BRAIN2_BASE_URL = $BASE_URL"
  fi
fi
echo

echo "1b) 空值檢查（任何 KEY= 後面沒有值都會讓編譯失敗）"
if [ -f "$PROPS" ]; then
  EMPTY_KEYS="$(sed -E 's/\r$//' "$PROPS" | grep -E '^[[:space:]]*[A-Za-z_][A-Za-z0-9_.]*[[:space:]]*=[[:space:]]*$' | sed -E 's/[[:space:]]*=.*//; s/^[[:space:]]+//')"
  if [ -n "$EMPTY_KEYS" ]; then
    for k in $EMPTY_KEYS; do
      bad "$k= 後面沒有值：BuildConfig 會產生壞掉的程式碼（illegal start of expression）。請填值，或整行刪掉（沒寫的鍵會退回 local.defaults.properties 的預設值，寫了就不能空）"
    done
  else
    ok "沒有空值的鍵"
  fi
fi
echo

echo "2) 判斷端網址檢查"
if [ -n "$BASE_URL" ]; then
  case "$BASE_URL" in
    http://*) ok "開頭是 http://（判斷端是 http，不是 https）" ;;
    https://*) bad "不要用 https://，判斷端只有 http" ;;
    *) bad "網址要以 http:// 開頭" ;;
  esac
  case "$BASE_URL" in
    */) ok "結尾有斜線 /" ;;
    *) warn "結尾沒有 /（App 會自動補上，但建議寫成 ...:5001/ 避免混淆）"; BASE_URL="$BASE_URL/" ;;
  esac
  case "$BASE_URL" in
    *10.0.2.2*) warn "10.0.2.2 只在「模擬器」有效；如果你要用真平板，請改成這台電腦的區網 IP" ;;
    *localhost*|*127.0.0.1*) bad "localhost／127.0.0.1 在 App 裡指的是「平板自己」，連不到判斷端；模擬器用 10.0.2.2，真平板用區網 IP" ;;
  esac
fi
echo

echo "3) 判斷端有沒有活著"
TOPOLOGY=""
if [ -n "$BASE_URL" ]; then
  # 桌機自己看不到 10.0.2.2（那是模擬器內部的別名），所以檢查時換成 127.0.0.1，等於問「桌機上的判斷端」
  # 2026-10-03修改（審查 I-2）：先判斷拓樸（topology）——
  #   A（整套在桌機）：BASE_URL 是 10.0.2.2（模擬器），判斷端就在這台桌機，檢查時換成 127.0.0.1
  #   B（判斷端在別台，預設為 Mac）：BASE_URL 是那台的區網 IP，原封不動檢查（桌機要直接連得到它）
  case "$BASE_URL" in
    *10.0.2.2*) TOPOLOGY="A"; CHECK_URL="$(echo "$BASE_URL" | sed -E 's#//10\.0\.2\.2#//127.0.0.1#')"
                echo "  假設拓樸 A：判斷端跑在「這台桌機」，模擬器用 10.0.2.2；檢查時改連 $CHECK_URL" ;;
    *)          TOPOLOGY="B"; CHECK_URL="$BASE_URL"
                echo "  假設拓樸 B：判斷端跑在「別台機器」（如 Mac），直接連設定的網址 $CHECK_URL" ;;
  esac
  if ! command -v curl >/dev/null 2>&1; then
    warn "這台電腦沒有 curl，跳過連線檢查（請自己用瀏覽器開 ${CHECK_URL}status）"
  else
    echo "  正在連 ${CHECK_URL}status（最多等 3 秒）..."
    RESP="$(curl -s --max-time 3 -w '\n%{http_code}' "${CHECK_URL}status" 2>/dev/null)"
    CODE="$(echo "$RESP" | tail -n 1)"
    BODY="$(echo "$RESP" | sed '$d')"
    if [ "$CODE" = "200" ]; then
      ok "判斷端回應 200"
      case "$BODY" in
        *has_alert*) ok "回應內容含 has_alert（格式正確）" ;;
        *) warn "回應 200 但看不到 has_alert，這真的是 brain2 嗎？" ;;
      esac
    else
      bad "連不到判斷端（HTTP 狀態：${CODE:-無回應}）"
      if [ "$TOPOLOGY" = "B" ]; then
        echo "         拓樸 B 請檢查：1) 那台機器上 python -m brain2.app 有在跑"
        echo "                       2) 兩台在同一個 Wi-Fi／同一網段（學校 Wi-Fi 常有「客戶端隔離」，擋掉裝置互連）"
        echo "                       3) 那台機器的防火牆允許 5001 埠"
        echo "                       備案：兩台都連同一支手機熱點（或自己的小路由器），再用熱點上的 IP"
      else
        echo "         先在專案根目錄（有 requirements.txt 的那層）啟動：  python -m brain2.app"
        echo "         看到 Running on http://<IP>:5001 之後再重跑本檢查"
      fi
    fi
  fi
else
  warn "沒有網址可檢查，跳過"
fi
echo

echo "4) 這台電腦的區網 IP（拓樸 A 的真平板填它；拓樸 B 要填「判斷端那台（Mac）」的 IP，請在 Mac 上跑 ipconfig getifaddr en0）"
LAN_IPS=""
if command -v ipconfig >/dev/null 2>&1 && [ "$(uname)" = "Darwin" ]; then
  for ifc in en0 en1 en2; do
    ip="$(ipconfig getifaddr $ifc 2>/dev/null)"; [ -n "$ip" ] && LAN_IPS="$LAN_IPS $ip"
  done
elif command -v hostname >/dev/null 2>&1; then
  LAN_IPS="$(hostname -I 2>/dev/null)"
fi
if [ -n "$(echo "$LAN_IPS" | tr -d ' ')" ]; then
  for ip in $LAN_IPS; do echo "  - http://$ip:5001/"; done
else
  echo "  （自動偵測不到，請看系統網路設定，或判斷端啟動時印出的 Running on http://<IP>:5001）"
fi
echo

echo "== 結果：$ERRORS 個錯誤、$WARNS 個注意 =="
if [ "$ERRORS" -eq 0 ]; then
  echo "下一步：Android Studio 開啟 hmi 資料夾 -> Sync Project with Gradle Files -> 選裝置 -> 按綠色 Run。"
  echo "看到連線面板六顆燈後，照 docs/DEMO_SCRIPT.md 操作。"
  exit 0
else
  echo "請先修正上面標 [錯誤] 的項目，再重跑：bash scripts/preflight.sh"
  exit 1
fi
