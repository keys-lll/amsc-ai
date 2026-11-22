package com.example.driverhmi

import com.google.gson.Gson
import com.google.gson.JsonParser

/**
 * 串流語音斷句緩衝：邊收模型輸出邊切出可立即餵給 TTS 的流暢段落。
 * - 第一句為求低延遲，遇到句末標點或滿 firstClauseMinChars 遇逗號即先開口
 * - 開口後不再於逗號拆段（避免每段 QUEUE_ADD 之間出現 TTS 合成停頓），
 *   改為累積至 minSentenceChars 且遇到句末標點（。！？；!?;\n）才送下一段，讓語氣更連貫。
 */
class StreamSpeechBuffer(
    private val minSentenceChars: Int = 28,
    private val firstClauseMinChars: Int = 10
) {
    private val buf = StringBuilder()
    private var emittedAny = false

    fun append(delta: String): List<String> {
        if (delta.isEmpty()) return emptyList()
        val ready = mutableListOf<String>()
        for (ch in delta) {
            buf.append(ch)
            val isSentenceEnd = ch == '。' || ch == '！' || ch == '？' ||
                ch == '!' || ch == '?' || ch == '；' || ch == ';'
            val isNewline = ch == '\n'
            val isSoftBreak = ch == '，' || ch == ',' || ch == '、' || ch == '：' || ch == ':'

            val shouldEmit = if (!emittedAny) {
                isSentenceEnd || isNewline || (isSoftBreak && buf.length >= firstClauseMinChars)
            } else {
                (isSentenceEnd && buf.length >= minSentenceChars) || (isNewline && buf.length >= minSentenceChars)
            }
            if (shouldEmit) {
                val sentence = buf.toString().replace(Regex("\\s+"), " ").trim()
                buf.setLength(0)
                if (sentence.isNotEmpty()) {
                    emittedAny = true
                    ready.add(sentence)
                }
            }
        }
        return ready
    }

    fun flush(): String? {
        val remaining = buf.toString().replace(Regex("\\s+"), " ").trim()
        buf.setLength(0)
        return remaining.ifEmpty { null }
    }
}

sealed class RespondStreamEvent {
    data class Delta(val text: String) : RespondStreamEvent()
    data class Done(val response: RespondResponse) : RespondStreamEvent()
}

/** 解析 /respond/stream 回傳的單行 NDJSON。 */
fun parseRespondStreamLine(line: String, gson: Gson = Gson()): RespondStreamEvent? {
    val trimmed = line.trim()
    if (trimmed.isEmpty()) return null
    val obj = runCatching { JsonParser.parseString(trimmed).asJsonObject }.getOrNull() ?: return null
    val type = obj.get("type")?.asString ?: return null
    return when (type) {
        "delta" -> {
            val text = obj.get("delta")?.asString.orEmpty()
            if (text.isEmpty()) null else RespondStreamEvent.Delta(text)
        }
        "done" -> {
            val response = gson.fromJson(obj, RespondResponse::class.java)
            RespondStreamEvent.Done(response)
        }
        else -> null
    }
}

/** 串流回覆時即時更新對話卡片最後一則「小安」訊息（不重複新增泡泡）。 */
fun updateStreamingChat(log: List<ChatLine>, text: String, started: Boolean): List<ChatLine> {
    if (text.isBlank()) return log
    if (!started || log.lastOrNull()?.who != "小安") {
        return appendChat(log, ChatLine("小安", text))
    }
    return log.dropLast(1) + ChatLine("小安", text)
}
