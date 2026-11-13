package com.example.driverhmi

// 2026-10-03新增（下載即用）：把「後端契約值 → 畫面／語音文字」的純函式集中在這裡。
// 為什麼獨立成檔：原本散在 MainActivity（Compose + Android API），JUnit 測不到；
// 契約值一旦新增（例如 intent_source 的 local+safety），漏接就會直接把英文原字顯示給駕駛。
// 這裡不碰任何 Android API，所以 JUnit 可以逐一驗證每個契約值都有中文顯示。
// 類比控制：查表（lookup table）——輸入代碼、輸出顯示字串，沒有副作用。

// 2026-10-03新增（下載即用）：/respond 的 intent 欄位中文化。
// 契約值：need_rest／fine／question／unclear／navigation（導航規則處理）／acknowledge（客套回應）
fun intentDisplayText(intent: String): String = when (intent) {
    "need_rest" -> "需要休息"
    "fine" -> "沒事"
    "question" -> "在問問題"
    "unclear" -> "不確定"
    "navigation" -> "導航"
    "acknowledge" -> "客套回應"
    else -> intent // 未知的新值：原樣顯示，至少看得出後端回了什麼
}

// 2026-10-03新增（下載即用）：intent_source 中文化。
// 契約值：local／cloud／safety／local+safety／cloud+safety／nav_rule／ack_rule／template／extended
// 為什麼要補：舊版只認 local/cloud/template/extended，safety 系列會把英文原字秀在畫面上
fun intentSourceDisplayText(source: String): String = when (source) {
    "local" -> "本地分類器"
    "cloud" -> "雲端"
    "safety" -> "安全關鍵字"
    "local+safety" -> "本地分類器＋安全覆蓋"
    "cloud+safety" -> "雲端＋安全覆蓋"
    "nav_rule" -> "導航規則"
    "ack_rule" -> "客套規則"
    "template" -> "保底"
    "extended" -> "延伸對話"
    else -> source
}

// 2026-10-03修改（下載即用）：「判定：…」那一行；舊後端沒有 intent 欄位時回傳空字串，畫面就不顯示這行。
// normalized：語音辨識錯字糾正後的句子（intent_normalized，沒有改動為 null），有的話附在後面方便除錯
fun buildIntentLine(
    intent: String,
    confidence: Double,
    source: String,
    normalized: String? = null
): String {
    if (intent.isBlank()) return ""
    // 2026-10-19修正（UX 審查）：不再顯示「信心 100%」這種會被評審追問的百分比，只留判定與來源；confidence 仍保留給決策紀錄用
    val base = "判定：${intentDisplayText(intent)} ‧ ${intentSourceDisplayText(source)}"
    return if (normalized.isNullOrBlank()) base else "$base ‧ 糾正為「$normalized」"
}

// 2026-10-03新增（下載即用）：唸警示前的「來源提示」短字。
// 後端 2026-10-03 起 message 是乾淨文字，來源只放在 source 欄位；駕駛想用耳朵分辨時由 HMI 自己加。
// template（固定範本）與未知值不加：範本是立即回應，加了反而囉嗦
fun sourceCuePrefix(source: String): String = when (source.lowercase()) {
    "cloud" -> "雲端，"
    "local" -> "本地，"
    else -> ""
}

// 2026-10-03新增（下載即用）：解析 BuildConfig 傳來的開關字串（local.properties 的值一律是字串）。
// 只有 true／1／yes／on（不分大小寫、容忍前後空白）算開；空字串、亂打一律關（預設關比較安全）
fun parseBooleanFlag(raw: String?): Boolean =
    when (raw?.trim()?.lowercase()) {
        "true", "1", "yes", "on" -> true
        else -> false
    }

// 2026-10-03新增（下載即用，審查 M-4）：唸給駕駛聽之前的清理（純函式，可 JUnit 測）。
// ① 去掉開頭的符號／emoji（範本警示以「⚠️」開頭，TTS 可能唸成「警告標誌」）：
//    只剝「開頭」連續的非文字字元（不是字母、數字、中日韓字、也不是空白）與變體選擇符 U+FE0F，
//    句中的標點（，。！？）不動。
// ② 去掉舊版判斷端才有的字尾「(雲端語音)」等（新版 message 已是乾淨文字，這裡只是防呆）
fun cleanForSpeech(raw: String): String {
    var s = raw
    for (tag in listOf("(雲端語音)", "（雲端語音）", "(本地語音)", "（本地語音）", "(系統提醒)", "（系統提醒）")) {
        s = s.replace(tag, "")
    }
    var start = 0
    while (start < s.length) {
        val cp = s.codePointAt(start)
        val keep = Character.isLetterOrDigit(cp) || Character.isIdeographic(cp)
        if (keep) break
        // 開頭若是「，。！？」這類標點也一起剝（開頭不該是標點）；空白一併跳過
        start += Character.charCount(cp)
    }
    return s.substring(start).trim()
}
