# 2026-10-03新增（下載即用）：HMI 建置前的前置檢查（Windows PowerShell 5.1 / PowerShell 7 皆可）。
# 比喻：飛行前檢查表——按 Run 之前先確認鑰匙圈與判斷端，省得到現場才發現沒油。
# 用法（在 hmi 資料夾裡開 PowerShell）：
#   powershell -ExecutionPolicy Bypass -File scripts\preflight.ps1
# 為什麼加 -ExecutionPolicy Bypass：Windows 預設不讓執行未簽章的 .ps1，這樣只對這一次生效、不改系統設定。
# 不會修改任何檔案、不會印出金鑰（只顯示「已設定／長度」）。

$ErrorActionPreference = 'Continue'
$HmiDir = Split-Path -Parent $PSScriptRoot          # scripts 的上一層 = hmi/
$Props  = Join-Path $HmiDir 'local.properties'
$script:Errors = 0
$script:Warns  = 0

function Ok($m)   { Write-Host "  [OK]   $m" -ForegroundColor Green }
function Warn($m) { Write-Host "  [注意] $m" -ForegroundColor Yellow; $script:Warns++ }
function Bad($m)  { Write-Host "  [錯誤] $m" -ForegroundColor Red;    $script:Errors++ }

# 讀 local.properties 的某個鍵：取「第一個等號之後」的內容並去掉前後空白；找不到回傳空字串
function Get-Prop($name) {
    $val = ''
    foreach ($line in (Get-Content -LiteralPath $Props -Encoding UTF8)) {
        if ($line -match ('^\s*' + [regex]::Escape($name) + '\s*=(.*)$')) { $val = $Matches[1].Trim() }
    }
    return $val
}

Write-Host '== HMI 前置檢查 =='
Write-Host "專案資料夾：$HmiDir"
Write-Host ''

Write-Host '1) local.properties'
$MapsKey = ''
$BaseUrl = ''
if (-not (Test-Path -LiteralPath $Props)) {
    Bad "找不到 $Props"
    Write-Host '         做法：用 Android Studio 開一次 hmi 專案（會自動產生，內含 sdk.dir=...），再補上下面兩行：'
    Write-Host '           MAPS_API_KEY=你的金鑰'
    Write-Host '           BRAIN2_BASE_URL=http://<判斷端IP>:5001/'
} else {
    Ok 'local.properties 存在'
    $MapsKey = Get-Prop 'MAPS_API_KEY'
    $BaseUrl = Get-Prop 'BRAIN2_BASE_URL'
    if ([string]::IsNullOrEmpty($MapsKey)) {
        Bad 'MAPS_API_KEY 沒設定或是空的（地圖會灰屏；沒有金鑰也想先跑，可暫填 MAPS_API_KEY=MISSING_KEY）'
    } elseif ($MapsKey -eq 'MISSING_KEY') {
        Warn 'MAPS_API_KEY 是佔位值 MISSING_KEY：可以編譯與執行，但地圖會灰屏'
    } else {
        Ok ("MAPS_API_KEY 已設定（{0} 個字元，內容不顯示）" -f $MapsKey.Length)
    }
    if ([string]::IsNullOrEmpty($BaseUrl)) {
        Bad 'BRAIN2_BASE_URL 沒設定或是空的（模擬器請填 http://10.0.2.2:5001/；真平板填判斷端的區網 IP）'
    } else {
        Ok "BRAIN2_BASE_URL = $BaseUrl"
    }
}
Write-Host ''

Write-Host '1b) 空值檢查（任何 KEY= 後面沒有值都會讓編譯失敗）'
if (Test-Path -LiteralPath $Props) {
    $emptyFound = $false
    foreach ($line in (Get-Content -LiteralPath $Props -Encoding UTF8)) {
        if ($line -match '^\s*([A-Za-z_][A-Za-z0-9_.]*)\s*=\s*$') {
            Bad ("{0}= 後面沒有值：BuildConfig 會產生壞掉的程式碼（illegal start of expression）。請填值，或整行刪掉（沒寫的鍵會退回 local.defaults.properties 的預設值，寫了就不能空）" -f $Matches[1])
            $emptyFound = $true
        }
    }
    if (-not $emptyFound) { Ok '沒有空值的鍵' }
}
Write-Host ''

Write-Host '2) 判斷端網址檢查'
if (-not [string]::IsNullOrEmpty($BaseUrl)) {
    if ($BaseUrl.StartsWith('http://')) { Ok '開頭是 http://（判斷端是 http，不是 https）' }
    elseif ($BaseUrl.StartsWith('https://')) { Bad '不要用 https://，判斷端只有 http' }
    else { Bad '網址要以 http:// 開頭' }

    if ($BaseUrl.EndsWith('/')) { Ok '結尾有斜線 /' }
    else { Warn '結尾沒有 /（App 會自動補上，但建議寫成 ...:5001/ 避免混淆）'; $BaseUrl = $BaseUrl + '/' }

    if ($BaseUrl -like '*10.0.2.2*') { Warn '10.0.2.2 只在「模擬器」有效；如果你要用真平板，請改成這台電腦的區網 IP' }
    if (($BaseUrl -like '*localhost*') -or ($BaseUrl -like '*127.0.0.1*')) {
        Bad 'localhost／127.0.0.1 在 App 裡指的是「平板自己」，連不到判斷端；模擬器用 10.0.2.2，真平板用區網 IP'
    }
}
Write-Host ''

Write-Host '3) 判斷端有沒有活著'
if (-not [string]::IsNullOrEmpty($BaseUrl)) {
    # 桌機自己看不到 10.0.2.2（那是模擬器內部的別名），檢查時換成 127.0.0.1，等於問「桌機上的判斷端」
    # 2026-10-03修改（審查 I-2）：先判斷拓樸——A（BASE_URL 是 10.0.2.2，判斷端在這台桌機）檢查時換成 127.0.0.1；
    # B（判斷端在別台，如 Mac）直接連設定的網址
    if ($BaseUrl -like '*10.0.2.2*') {
        $Topology = 'A'
        $CheckUrl = $BaseUrl.Replace('//10.0.2.2', '//127.0.0.1')
        Write-Host "  假設拓樸 A：判斷端跑在「這台桌機」，模擬器用 10.0.2.2；檢查時改連 $CheckUrl"
    } else {
        $Topology = 'B'
        $CheckUrl = $BaseUrl
        Write-Host "  假設拓樸 B：判斷端跑在「別台機器」（如 Mac），直接連設定的網址 $CheckUrl"
    }
    Write-Host "  正在連 ${CheckUrl}status（最多等 3 秒）..."
    try {
        # -UseBasicParsing：Windows PowerShell 5.1 不加會依賴 IE 引擎，沒開過 IE 的機器會報錯
        $r = Invoke-WebRequest -Uri ($CheckUrl + 'status') -UseBasicParsing -TimeoutSec 3
        if ($r.StatusCode -eq 200) {
            Ok '判斷端回應 200'
            if ($r.Content -like '*has_alert*') { Ok '回應內容含 has_alert（格式正確）' }
            else { Warn '回應 200 但看不到 has_alert，這真的是 brain2 嗎？' }
        } else {
            Bad ("判斷端回應 HTTP {0}" -f $r.StatusCode)
        }
    } catch {
        Bad '連不到判斷端（沒有回應或逾時）'
        if ($Topology -eq 'B') {
            Write-Host '         拓樸 B 請檢查：1) 那台機器上 python -m brain2.app 有在跑'
            Write-Host '                       2) 兩台在同一個 Wi-Fi／同一網段（學校 Wi-Fi 常有「客戶端隔離」，擋掉裝置互連）'
            Write-Host '                       3) 那台機器的防火牆允許 5001 埠'
            Write-Host '                       備案：兩台都連同一支手機熱點（或自己的小路由器），再用熱點上的 IP'
        } else {
            Write-Host '         先在專案根目錄（有 requirements.txt 的那層）啟動：  python -m brain2.app'
            Write-Host '         看到 Running on http://<IP>:5001 之後再重跑本檢查'
        }
    }
} else {
    Warn '沒有網址可檢查，跳過'
}
Write-Host ''

Write-Host '4) 這台電腦的區網 IP（拓樸 A 的真平板填它；拓樸 B 要填「判斷端那台（Mac）」的 IP，請在 Mac 上跑 ipconfig getifaddr en0）'
$found = $false
try {
    $ips = [System.Net.Dns]::GetHostAddresses([System.Net.Dns]::GetHostName()) |
        Where-Object { $_.AddressFamily -eq 'InterNetwork' -and -not $_.ToString().StartsWith('127.') -and -not $_.ToString().StartsWith('169.254.') }
    foreach ($ip in $ips) { Write-Host ("  - http://{0}:5001/" -f $ip.ToString()); $found = $true }
} catch { }
if (-not $found) {
    Write-Host '  （自動偵測不到，請在命令提示字元輸入 ipconfig，看「IPv4 位址」）'
}
Write-Host ''

Write-Host ("== 結果：{0} 個錯誤、{1} 個注意 ==" -f $script:Errors, $script:Warns)
if ($script:Errors -eq 0) {
    Write-Host '下一步：Android Studio 開啟 hmi 資料夾 -> Sync Project with Gradle Files -> 選裝置 -> 按綠色 Run。'
    Write-Host '看到連線面板六顆燈後，照 docs\DEMO_SCRIPT.md 操作。'
    exit 0
} else {
    Write-Host '請先修正上面標 [錯誤] 的項目，再重跑：powershell -ExecutionPolicy Bypass -File scripts\preflight.ps1'
    exit 1
}
