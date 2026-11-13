package com.example.driverhmi

// 2026-10-06新增（重錄影片：喚醒詞）：「小安」喚醒詞與「取消導航」語音指令的純邏輯。
// 比喻：像家裡的智慧音箱——平常待命只聽關鍵字，聽到「小安」才回「我在，請說」然後認真聽一句。
// 為什麼獨立成檔：不碰 Android API，才能用 JUnit 在桌機測；MainActivity 只負責把辨識文字丟進來。

/** 喚醒詞本尊 */
const val WAKE_WORD = "小安"

/** 喚醒後回的話（TTS 唸） */
const val WAKE_REPLY = "我在，請說"

/** 語音取消導航後回的話（本機直接唸，不等判斷端） */
const val CANCEL_NAV_REPLY = "好的，已取消導航"

// 語音辨識常把「小安」聽成同音字；這些都當成喚醒。
// 為什麼不用拼音比對：Android 辨識只給漢字，簡單列舉最可靠、也最好測
private val WAKE_VARIANTS = listOf("小安", "小案", "曉安", "小按", "小暗", "小岸", "筱安")

// 喚醒詞後面常跟的標點／語助詞，要剝掉才是真正的指令
private val WAKE_TRAILING = Regex("^[，,、。！!？?：:\\s哪呀啊喔欸]+")

/** 喚醒詞解析結果：command 是喚醒詞後面的指令（空字串＝只叫了名字，要再聽一句） */
data class WakeResult(val command: String)

/**
 * 判斷一句辨識文字有沒有叫「小安」。沒有 → null；有 → 回傳喚醒詞之後的指令。
 * 例：「小安」→ command=""；「小安，取消導航」→ command="取消導航"；「小安我好累」→ command="我好累"。
 * 喚醒詞前面的字一律丟掉（通常是辨識雜音，例如「嗯小安」）。
 */
fun parseWakeWord(text: String): WakeResult? {
    val t = text.trim()
    if (t.isEmpty()) return null
    // 取最先出現的變體；找不到就不是喚醒
    val hit = WAKE_VARIANTS
        .map { it to t.indexOf(it) }
        .filter { it.second >= 0 }
        .minByOrNull { it.second } ?: return null
    val after = t.substring(hit.second + hit.first.length)
    val command = after.replace(WAKE_TRAILING, "").trim()
    return WakeResult(command)
}

// 「取消導航」的各種說法；只認明確提到導航的句子，免得「取消」一個字在導航提議時被誤吃
// （「不要／取消」在提議階段是回答判斷端的，由判斷端處理）
private val CANCEL_NAV_PHRASES = listOf(
    "取消導航", "結束導航", "停止導航", "關閉導航", "不要導航", "取消道航", "取消倒航", "停止道航"
)

/**
 * 是否為「取消導航」指令。navigating＝目前是否在導航中：
 * 導航中只說「取消」也算（此時沒有別的東西可取消）；沒在導航就必須說完整的「取消導航」。
 */
fun isCancelNavigationCommand(text: String, navigating: Boolean): Boolean {
    val t = text.trim()
    if (CANCEL_NAV_PHRASES.any { t.contains(it) }) return true
    return navigating && (t == "取消" || t == "取消。" || t == "取消！")
}

/** 給「待命中」提示用：是否要把這句當成雜訊忽略（空白或只有標點） */
fun isNoiseUtterance(text: String): Boolean = text.trim().trim('。', '，', '！', '？', '.', ',').isBlank()
