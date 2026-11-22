package com.example.driverhmi

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class StreamSpeechTest {

    @Test
    fun splitsOnSentencePunctuationImmediately() {
        val buf = StreamSpeechBuffer()
        assertEquals(emptyList<String>(), buf.append("你好"))
        assertEquals(listOf("你好，我是小安。"), buf.append("，我是小安。今天"))
        assertEquals(listOf("今天天氣很好！"), buf.append("天氣很好！"))
        assertNull(buf.flush())
    }

    @Test
    fun splitsLongClauseOnCommaOnceThresholdReached() {
        val buf = StreamSpeechBuffer(minClauseChars = 10, firstClauseMinChars = 10)
        assertEquals(emptyList<String>(), buf.append("短句，"))
        assertEquals(listOf("短句，這是一段比較長的說明，"), buf.append("這是一段比較長的說明，最後"))
        assertEquals("最後", buf.flush())
    }

    @Test
    fun firstClauseStartsSpeakingEarlierOnComma() {
        val buf = StreamSpeechBuffer(minClauseChars = 12, firstClauseMinChars = 6)
        assertEquals(listOf("週末想放鬆一下，"), buf.append("週末想放鬆一下，"))
        assertEquals(emptyList<String>(), buf.append("這句較短，"))
        assertEquals(listOf("這句較短，累積超過十二字才切，"), buf.append("累積超過十二字才切，"))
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
