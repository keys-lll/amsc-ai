package com.example.driverhmi

import com.google.gson.Gson
import com.google.gson.JsonParser

/**
 * 串流語音斷句緩衝：邊收模型輸出邊切出可立即餵給 TTS 的自然句子。
 * - 遇到強標點（。！？；!?;\n）立即切句
 * - 遇到逗號／頓號／冒號（，,、：:）且目前累積長度達 minClauseChars 時也切句，避免長句延遲開口
 */
class StreamSpeechBuffer(
    private val minClauseChars: Int = 12,
    private val firstClauseMinChars: Int = 6
) {
    private val buf = StringBuilder()
    private var emittedAny = false

    fun append(delta: String): List<String> {
        if (delta.isEmpty()) return emptyList()
        val ready = mutableListOf<String>()
        for (ch in delta) {
            buf.append(ch)
            val isHardBreak = ch == '。' || ch == '！' || ch == '？' ||
                ch == '!' || ch == '?' || ch == '；' || ch == ';' || ch == '\n'
            val isSoftBreak = ch == '，' || ch == ',' || ch == '、' || ch == '：' || ch == ':'
            val threshold = if (emittedAny) minClauseChars else firstClauseMinChars
            if (isHardBreak || (isSoftBreak && buf.length >= threshold)) {
                val sentence = buf.toString().trim()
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
        val remaining = buf.toString().trim()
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
