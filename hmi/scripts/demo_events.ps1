# 2026-10-03新增（下載即用，審查 I-1/I-3）：demo 用的「幕後按鈕」（Windows PowerShell 5.1 / 7）。
# 比喻：舞台劇的幕後工作人員——輸入一個單字就送出對應的偵測事件，不用手打 JSON。
# 為什麼不用 curl：Windows PowerShell 把參數傳給外部 curl.exe 時會吃掉 JSON 裡的雙引號，判斷端會收到壞 JSON（回 400）；
# 這支腳本用 Invoke-RestMethod，沒有這個問題。
#
# 用法（在 hmi 資料夾）：
#   powershell -ExecutionPolicy Bypass -File scripts\demo_events.ps1 drowsy     # 嚴重疲勞（urgent，畫面變紅、自動詢問）
#   powershell -ExecutionPolicy Bypass -File scripts\demo_events.ps1 yawn       # 打哈欠（normal，畫面變黃）
#   powershell -ExecutionPolicy Bypass -File scripts\demo_events.ps1 distract   # 分心未看路
#   powershell -ExecutionPolicy Bypass -File scripts\demo_events.ps1 end        # 結束目前警示（detected=false）
#   powershell -ExecutionPolicy Bypass -File scripts\demo_events.ps1 wait       # 等 16 秒
#   powershell -ExecutionPolicy Bypass -File scripts\demo_events.ps1 reset      # end + wait
#   powershell -ExecutionPolicy Bypass -File scripts\demo_events.ps1 status     # 看 priority 與 episode_id
#
# 為什麼需要 end + wait：同一段警示 episode 內再送任何事件都不會產生新 episode（HMI 不會重新唸警示）。
# 要先送 detected=false 結束它，再等 >15 秒讓 /status 降級，之後的新事件才會是新 episode。
# 判斷端網址：預設讀 local.properties 的 BRAIN2_BASE_URL（10.0.2.2 換成 127.0.0.1）；
# 想強制指定：先 $env:DEMO_URL = 'http://192.168.1.23:5001'

param([Parameter(Position = 0)][string]$Cmd = '')

$HmiDir = Split-Path -Parent $PSScriptRoot
$Props = Join-Path $HmiDir 'local.properties'

if ($env:DEMO_URL) {
    $Base = $env:DEMO_URL
} else {
    $Base = ''
    if (Test-Path -LiteralPath $Props) {
        foreach ($line in (Get-Content -LiteralPath $Props -Encoding UTF8)) {
            if ($line -match '^\s*BRAIN2_BASE_URL\s*=(.*)$') { $Base = $Matches[1].Trim() }
        }
    }
    if ([string]::IsNullOrEmpty($Base)) { $Base = 'http://10.0.2.2:5001/' }
    $Base = $Base.Replace('//10.0.2.2', '//127.0.0.1')
}
$Base = $Base.TrimEnd('/')

function Send-Detect([string]$json) {
    Write-Host "送出：$json"
    try {
        $r = Invoke-RestMethod -Method Post -Uri "$Base/detect" -ContentType 'application/json' -Body $json -TimeoutSec 5
        Write-Host ($r | ConvertTo-Json -Compress)
    } catch {
        Write-Host "[錯誤] 送不出去：$($_.Exception.Message)（判斷端有開嗎？網址：$Base）" -ForegroundColor Red
    }
}

function Wait-Hold {
    Write-Host '等 16 秒（讓 urgent 維持期過去）...'
    Start-Sleep -Seconds 16
    Write-Host '好了，可以送下一個事件。'
}

$endJson = '{"signal_type":"drowsiness","detected":false,"duration_sec":0}'

switch ($Cmd) {
    'drowsy'   { Send-Detect '{"signal_type":"drowsiness","detected":true,"duration_sec":4,"fatigue_index":80,"confidence":0.9}' }
    'yawn'     { Send-Detect '{"signal_type":"yawning","detected":true,"duration_sec":2}' }
    'distract' { Send-Detect '{"signal_type":"inattention","detected":true,"duration_sec":3}' }
    'end'      { Send-Detect $endJson }
    'wait'     { Wait-Hold }
    'reset'    { Send-Detect $endJson; Wait-Hold }
    'status'   {
        try {
            $d = Invoke-RestMethod -Uri "$Base/status" -TimeoutSec 5
            Write-Host ("priority={0} episode_id={1} source={2} cloud={3}" -f $d.priority, $d.episode_id, $d.source, $d.cloud_available)
        } catch {
            Write-Host "[錯誤] 連不到判斷端：$Base" -ForegroundColor Red
        }
    }
    default {
        Write-Host '用法：powershell -ExecutionPolicy Bypass -File scripts\demo_events.ps1 drowsy|yawn|distract|end|wait|reset|status'
        Write-Host "目前判斷端：$Base"
        exit 1
    }
}
