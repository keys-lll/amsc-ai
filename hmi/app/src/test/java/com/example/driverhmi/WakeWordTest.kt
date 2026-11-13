package com.example.driverhmi

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

// 2026-10-06新增：喚醒詞「小安」與語音「取消導航」的純邏輯測試
class WakeWordTest {

    @Test fun plainWakeWordHasEmptyCommand() {
        assertEquals("", parseWakeWord("小安")?.command)
        assertEquals("", parseWakeWord("小安。")?.command)
        assertEquals("", parseWakeWord("嗯 小安啊")?.command)
    }

    @Test fun wakeWordWithCommandStripsSeparators() {
        assertEquals("取消導航", parseWakeWord("小安，取消導航")?.command)
        assertEquals("我好累", parseWakeWord("小安我好累")?.command)
        assertEquals("附近哪裡可以買咖啡", parseWakeWord("小安：附近哪裡可以買咖啡")?.command)
    }

    @Test fun homophonesCountAsWakeWord() {
        assertEquals("", parseWakeWord("小案")?.command)
        assertEquals("取消導航", parseWakeWord("曉安 取消導航")?.command)
    }

    @Test fun otherSpeechIsNotWake() {
        assertNull(parseWakeWord("我有點累"))
        assertNull(parseWakeWord(""))
        assertNull(parseWakeWord("安安你好"))
    }

    @Test fun cancelNavigationPhrases() {
        assertTrue(isCancelNavigationCommand("取消導航", navigating = false))
        assertTrue(isCancelNavigationCommand("幫我結束導航", navigating = true))
        assertTrue(isCancelNavigationCommand("取消道航", navigating = false)) // 辨識錯字
        assertTrue(isCancelNavigationCommand("取消", navigating = true))
        assertFalse(isCancelNavigationCommand("取消", navigating = false)) // 沒導航時「取消」是回答判斷端的
        assertFalse(isCancelNavigationCommand("我好累", navigating = true))
    }

    @Test fun noiseDetection() {
        assertTrue(isNoiseUtterance("。"))
        assertTrue(isNoiseUtterance("  "))
        assertFalse(isNoiseUtterance("小安"))
    }
}
