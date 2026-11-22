package com.example.driverhmi

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class StreamSpeechTest {

    @Test
    fun splitsFirstSentenceQuicklyThenMergesSubsequentClauses() {
        val buf = StreamSpeechBuffer(minSentenceChars = 20, firstClauseMinChars = 8)
        assertEquals(emptyList<String>(), buf.append("你好"))
        assertEquals(listOf("你好，我是小安。"), buf.append("，我是小安。"))
        // After first utterance, commas and short sentences are merged to avoid TTS gaps
        assertEquals(emptyList<String>(), buf.append("今天天氣很好，"))
        assertEquals(emptyList<String>(), buf.append("路況很順。"))
        assertEquals(
            listOf("今天天氣很好，路況很順。記得保持輕鬆的心情喔！"),
            buf.append("記得保持輕鬆的心情喔！")
        )
        assertNull(buf.flush())
    }

    @Test
    fun firstClauseStartsSpeakingOnCommaWhenLongEnough() {
        val buf = StreamSpeechBuffer(minSentenceChars = 24, firstClauseMinChars = 8)
        assertEquals(emptyList<String>(), buf.append("短句，"))
        assertEquals(listOf("短句，週末想出去放鬆一下，"), buf.append("週末想出去放鬆一下，"))
        assertEquals(emptyList<String>(), buf.append("後續逗號不拆段，繼續累積"))
        assertEquals("後續逗號不拆段，繼續累積", buf.flush())
    }

    @Test
    fun speechRateCyclesAndFormatsCleanly() {
        assertEquals(1.6f, nextSpeechRate(1.4f), 0.001f)
        assertEquals(1.0f, nextSpeechRate(1.8f), 0.001f)
        assertEquals("1.4x", formatSpeechRate(1.4f))
        assertEquals("1.25x", formatSpeechRate(1.25f))
    }

    @Test
    fun parsesDeltaAndDoneLines() {
        val delta = parseRespondStreamLine("""{"type":"delta","delta":"先休息一下。"}""")
        assertEquals(RespondStreamEvent.Delta("先休息一下。"), delta)

        val done = parseRespondStreamLine(
            """{"type":"done","message":"先休息一下。","alert_sound":false,"conversation_over":false,"intent":"question","source":"local"}"""
        )
        assertTrue(done is RespondStreamEvent.Done)
        val resp = (done as RespondStreamEvent.Done).response
        assertEquals("先休息一下。", resp.message)
        assertEquals("question", resp.intent)
        assertEquals("local", resp.source)
    }

    @Test
    fun updateStreamingChatReplacesInPlace() {
        val initial = listOf(ChatLine("你", "怎麼防疲勞？"))
        val first = updateStreamingChat(initial, "建議", started = false)
        assertEquals(2, first.size)
        assertEquals(ChatLine("小安", "建議"), first.last())

        val second = updateStreamingChat(first, "建議每兩小時休息一次。", started = true)
        assertEquals(2, second.size)
        assertEquals(ChatLine("小安", "建議每兩小時休息一次。"), second.last())
    }
}
