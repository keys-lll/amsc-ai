package com.example.driverhmi

// 2026-10-06新增（第二輪比較：評審點名「決策日誌」最值得拿）：車機自己記「系統做了什麼決定」。
// 比喻：飛機的黑盒子縮小版——只記「發生了什麼、誰決定的、花多久」，不記駕駛原話全文。
// 為什麼放在車機而不是判斷端：不用改 API 契約，而且評審看的就是這塊螢幕。
// 這個檔案是純 Kotlin（不含 Compose），所以能用一般 JVM 單元測試驗證規則。

/** 一筆紀錄的語氣：決定圓點顏色 */
enum class DecisionKind { URGENT, NORMAL, CLOUD, LOCAL, INFO }

/** 一筆決策紀錄：時間（HH:mm:ss）、一句話、語氣 */
data class DecisionEntry(val time: String, val text: String, val kind: DecisionKind)

/** 畫面最多顯示幾筆。2026-10-06改：4 → 2，版面不捲動也放得下（使用者要求） */
const val DECISION_LOG_MAX = 2

/** 訊號名稱 → 中文（跟視覺端的三種訊號對應） */
fun signalDisplayName(signal: String): String = when (signal.lowercase()) {
    "drowsiness" -> "閉眼"
    "yawning" -> "哈欠"
    "inattention" -> "分心"
    else -> signal.ifBlank { "訊號" }
}

/** 安全等級 → 中文（跟 priorityColor 的三色對應） */
fun priorityDisplayName(priority: String): String = when (priority.lowercase()) {
    "urgent" -> "緊急"
    "normal" -> "注意"
    else -> "正常"
}

private fun kindOfPriority(priority: String): DecisionKind = when (priority.lowercase()) {
    "urgent" -> DecisionKind.URGENT
    "normal" -> DecisionKind.NORMAL
    else -> DecisionKind.INFO
}

/**
 * 每次輪詢 /status 後呼叫：比較上一筆與這一筆，決定要不要記一行。
 * 只在三種情況記：新的一段事件開始、同一段事件的警示句換成 AI 生成、警示解除。
 * 其他每秒一次的重複輪詢一律回 null，紀錄才不會被洗版。
 */
fun statusEntry(prev: StatusResponse?, now: StatusResponse, time: String): DecisionEntry? {
    // 新事件＝episode 編號變了，或「上一筆沒警示、這一筆有」（短暫的哈欠／轉頭判斷端會沿用同一段編號，
    // 2026-10-06 實機截圖發現只認編號會漏掉「偵測到○○」那一行）
    val newEpisode = prev == null || prev.episode_id != now.episode_id || (!prev.has_alert && now.has_alert)
    if (newEpisode && now.has_alert) {
        return DecisionEntry(
            time,
            "偵測到${signalDisplayName(now.signal_type)} → ${priorityDisplayName(now.priority)}（判斷端規則）",
            kindOfPriority(now.priority)
        )
    }
    if (!newEpisode && now.has_alert && prev != null && prev.source != now.source) {
        when (now.source.lowercase()) {
            "cloud" -> return DecisionEntry(time, "警示句改由雲端 AI 生成", DecisionKind.CLOUD)
            "local" -> return DecisionEntry(time, "警示句改由本地 AI 生成", DecisionKind.LOCAL)
        }
    }
    if (prev != null && prev.has_alert && !now.has_alert) {
        return DecisionEntry(time, "警示解除，回到正常", DecisionKind.INFO)
    }
    return null
}

/** 駕駛說了一句話、判斷端回覆之後記一行：意圖、信心、誰判的、花幾秒 */
fun replyEntry(
    reply: String,
    intent: String,
    confidence: Double,
    intentSource: String,
    elapsedMs: Long,
    time: String
): DecisionEntry {
    // 只留前 10 個字：紀錄要短，而且不把整句原話留在畫面上
    val quoted = reply.trim().take(10) + if (reply.trim().length > 10) "…" else ""
    val percent = Math.round(confidence * 100)
    val kind = when {
        intentSource.contains("cloud") -> DecisionKind.CLOUD
        intentSource.contains("local") -> DecisionKind.LOCAL
        else -> DecisionKind.INFO
    }
    val seconds = String.format(java.util.Locale.ROOT, "%.1f", elapsedMs / 1000.0)
    return DecisionEntry(
        time,
        "駕駛「$quoted」→ ${intentDisplayText(intent)}（${intentSourceDisplayText(intentSource)}）· $seconds 秒",
        kind
    )
}

/** 判斷端回了導航指令時記一行（提議／開始／換目的地） */
fun navigationEntry(action: String, destinationName: String?, time: String): DecisionEntry? {
    val name = destinationName?.takeIf { it.isNotBlank() } ?: return null
    val text = when (action.lowercase()) {
        "propose" -> "提議導航到 $name"
        "start" -> "開始導航：$name"
        "ask_destination" -> return DecisionEntry(time, "詢問新的目的地", DecisionKind.INFO)
        else -> return null
    }
    return DecisionEntry(time, text, DecisionKind.INFO)
}

/** 雲端狀態翻轉時記一行（這就是 Hybrid「看得見的切換」） */
fun cloudFlipEntry(online: Boolean, time: String): DecisionEntry =
    if (online) DecisionEntry(time, "雲端恢復 → 回答改走 Gemini", DecisionKind.CLOUD)
    else DecisionEntry(time, "雲端離線 → 切換本地 AI（gemma4）", DecisionKind.LOCAL)

/** 新的放最前面，超過上限就把最舊的丟掉 */
fun appendEntry(log: List<DecisionEntry>, entry: DecisionEntry, max: Int = DECISION_LOG_MAX): List<DecisionEntry> =
    (listOf(entry) + log).take(max)

// ---------------------------------------------------------------------------
// AI 狀態列用的三個小標籤（純函式，給畫面與測試共用）
// ---------------------------------------------------------------------------

/** 休息站資料來源：Google 即時 → OpenStreetMap → 內建清單 */
fun poiProviderLabel(provider: String?, fallbackActive: Boolean): String = when {
    fallbackActive -> "內建清單"
    provider.isNullOrBlank() -> "—"
    provider.lowercase().startsWith("google") -> "Google 即時"
    provider.lowercase().startsWith("overpass") || provider.lowercase().startsWith("osm") -> "OpenStreetMap"
    provider.lowercase().startsWith("fallback") -> "內建清單"
    else -> provider
}

/** 判斷端給的 ISO 時間（2026-10-06T00:35:10）→ 只留 HH:mm；空值回 — */
fun cloudCheckLabel(iso: String?): String {
    if (iso.isNullOrBlank()) return "—"
    val t = iso.substringAfter('T', missingDelimiterValue = "")
    return if (t.length >= 5) t.substring(0, 5) else "—"
}

/** 最近一句回覆花幾秒；還沒對話過回 — */
fun replyLatencyLabel(ms: Long?): String =
    if (ms == null) "—" else String.format(java.util.Locale.ROOT, "%.1f 秒", ms / 1000.0)
