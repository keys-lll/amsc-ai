package com.example.driverhmi

// 2026-10-04新增：疲勞等級的純邏輯（不碰 Android／Compose，可直接用 JUnit 測）。
// 門檻只在這裡定義一次，儀表顏色（FatigueGauge.gaugeColor）與等級文字共用，才不會顏色和文字說法不一致。

/** 疲勞值 >70 算「很睏」（紅） */
const val FATIGUE_HIGH_THRESHOLD = 70
/** 疲勞值 >=40 算「有點累」（黃）；低於此為「清醒」（綠） */
const val FATIGUE_MID_THRESHOLD = 40

enum class FatigueLevel { AWAKE, TIRED, DROWSY }

/** 依門檻分級；用 Float 是因為儀表動畫中的值是小數，顏色與文字都要用同一個判斷 */
fun fatigueLevelOf(value: Float): FatigueLevel = when {
    value > FATIGUE_HIGH_THRESHOLD -> FatigueLevel.DROWSY
    value >= FATIGUE_MID_THRESHOLD -> FatigueLevel.TIRED
    else -> FatigueLevel.AWAKE
}

/** 等級對應的顯示文字 */
fun fatigueLevelText(level: FatigueLevel): String = when (level) {
    FatigueLevel.DROWSY -> "很睏"
    FatigueLevel.TIRED -> "有點累"
    FatigueLevel.AWAKE -> "清醒"
}

/** 2026-10-06新增（儀表改版）：儀表下方的短標籤「疲勞 低／中／高」；門檻與 fatigueLevelOf 相同 */
fun fatigueLevelShort(level: FatigueLevel): String = when (level) {
    FatigueLevel.DROWSY -> "高"
    FatigueLevel.TIRED -> "中"
    FatigueLevel.AWAKE -> "低"
}

/** 視覺端超過這麼多秒沒回報，就視為「沒在偵測」 */
const val BRAIN1_STALE_SEC = 15.0

/**
 * 儀表是否有可信資料（安全：不知道時絕不能顯示「清醒」）。
 * status 為 null（連不上判斷端／還沒收到）、brain1LastSeenSec 為 null（視覺端從未回報）
 * 或超過 BRAIN1_STALE_SEC（視覺端停了）→ false。剛好 5.0 秒仍算可用。
 */
fun gaugeAvailable(status: StatusResponse?, brain1LastSeenSec: Double?, connectionError: Boolean = false): Boolean {
    // 輪詢失敗時 status 仍留著舊值，必須靠 connectionError 擋掉，否則判斷端掛了還顯示舊綠色
    if (connectionError) return false
    if (status == null) return false
    if (brain1LastSeenSec == null) return false
    return brain1LastSeenSec <= BRAIN1_STALE_SEC
}

/** 儀表三種狀態：不可用（未偵測）／可用但還在計算（計算中）／正常顯示 */
enum class GaugeState { UNAVAILABLE, CALCULATING, READY }

/**
 * 儀表狀態判斷（純函式）。優先序：不可用 > 計算中 > 正常。
 * 連不上或視覺端停了時，gauge_ready 的值已不可信，所以不可用必須優先。
 */
fun gaugeState(status: StatusResponse?, brain1LastSeenSec: Double?, connectionError: Boolean = false): GaugeState {
    if (!gaugeAvailable(status, brain1LastSeenSec, connectionError)) return GaugeState.UNAVAILABLE
    // gaugeAvailable 為 true 時 status 一定非 null；用 ?. 只是讓編譯器放心，不改變語意
    if (status?.gauge_ready == false) return GaugeState.CALCULATING
    return GaugeState.READY
}

/** >70「很睏」；40..70「有點累」；<40「清醒」 */
fun fatigueLevelLabel(value: Int): String = fatigueLevelText(fatigueLevelOf(value.toFloat()))


// 2026-10-06新增：沒有警示時「AI 建議」也要有內容——依儀表等級給一句建議，再依夜間／雨天各補一句。
// 為什麼放這裡：跟三級門檻同一個檔案，門檻改了建議跟著改；純函式方便測試
const val GAUGE_ADVICE_UNAVAILABLE = "視覺端未連線，暫時沒有建議"
const val GAUGE_ADVICE_CALCULATING = "儀表計算中（開車前 60 秒），請保持專注"

fun gaugeAdvice(value: Int, state: GaugeState, timePeriod: String? = null, weather: String? = null): String {
    val base = when (state) {
        GaugeState.UNAVAILABLE -> return GAUGE_ADVICE_UNAVAILABLE
        GaugeState.CALCULATING -> return GAUGE_ADVICE_CALCULATING
        GaugeState.READY -> when {
            value > FATIGUE_HIGH_THRESHOLD -> "疲勞指數 $value，很睏：請盡快在安全地點停車休息"
            value >= FATIGUE_MID_THRESHOLD -> "疲勞指數 $value，有點累：建議開窗通風，30 分鐘內找地方休息"
            else -> "疲勞指數 $value，狀態良好，持續監測中"
        }
    }
    val extras = buildList {
        if (timePeriod?.contains("夜") == true || timePeriod?.contains("night", ignoreCase = true) == true) add("夜間行車請放慢車速")
        if (weather?.contains("雨") == true) add("雨天路滑請保持車距")
    }
    return if (extras.isEmpty()) base else base + "。" + extras.joinToString("，")
}
