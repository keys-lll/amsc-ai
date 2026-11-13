package com.example.driverhmi

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test

// 2026-10-03新增（下載即用）：契約值 → 顯示文字的純函式測試（不需要 Android）
class ContractDisplayTest {

    // 主 repo README 列出的 intent 全部值都要有中文，不能把英文原字秀給駕駛
    @Test fun everyDocumentedIntentHasChinese() {
        for (v in listOf("need_rest", "fine", "question", "unclear", "navigation", "acknowledge")) {
            assertNotEquals(v, intentDisplayText(v))
        }
        assertEquals("future_value", intentDisplayText("future_value")) // 未知值原樣顯示，不崩
    }

    // README 列出的 intent_source 全部值（含 2026-10-03 新增的 safety 系列）都要有中文
    @Test fun everyDocumentedIntentSourceHasChinese() {
        val all = listOf("local", "cloud", "safety", "local+safety", "cloud+safety",
            "nav_rule", "ack_rule", "template", "extended")
        for (v in all) assertNotEquals(v, intentSourceDisplayText(v))
        assertEquals("local+safety?", intentSourceDisplayText("local+safety?"))
    }

    @Test fun intentLineHiddenWhenIntentBlank() {
        assertEquals("", buildIntentLine("", 0.0, "local"))
    }

    @Test fun intentLineFormat() {
        assertEquals("判定：需要休息 ‧ 本地分類器＋安全覆蓋",
            buildIntentLine("need_rest", 0.87, "local+safety"))
    }

    @Test fun intentLineAppendsNormalizedOnlyWhenPresent() {
        assertEquals("判定：需要休息 ‧ 雲端 ‧ 糾正為「我很累」",
            buildIntentLine("need_rest", 1.0, "cloud", "我很累"))
        assertEquals("判定：沒事 ‧ 雲端", buildIntentLine("fine", 0.0, "cloud", null))
        assertEquals("判定：沒事 ‧ 雲端", buildIntentLine("fine", 0.0, "cloud", "  "))
    }

    @Test fun sourceCuePrefixOnlyForCloudAndLocal() {
        assertEquals("雲端，", sourceCuePrefix("cloud"))
        assertEquals("本地，", sourceCuePrefix("LOCAL"))
        assertEquals("", sourceCuePrefix("template"))
        assertEquals("", sourceCuePrefix(""))
    }

    @Test fun booleanFlagParsing() {
        assertTrue(parseBooleanFlag("true"))
        assertTrue(parseBooleanFlag(" TRUE "))
        assertTrue(parseBooleanFlag("1"))
        assertTrue(parseBooleanFlag("on"))
        assertFalse(parseBooleanFlag("false"))
        assertFalse(parseBooleanFlag(""))
        assertFalse(parseBooleanFlag(null))
        assertFalse(parseBooleanFlag("maybe"))
    }

    // 審查 M-4：開頭的 ⚠️（含 U+FE0F）與符號要去掉，句中標點與內容不動
    @Test fun cleanForSpeechStripsLeadingSymbols() {
        assertEquals("偵測到駕駛疲勞閉眼，請立即注意行車安全",
            cleanForSpeech("\u26A0\uFE0F 偵測到駕駛疲勞閉眼，請立即注意行車安全"))
        assertEquals("請注意", cleanForSpeech("\uD83D\uDEA8\u26A0\uFE0F請注意")) // 🚨⚠️ 無空白
        assertEquals("好的，請小心駕駛。", cleanForSpeech("好的，請小心駕駛。"))
        assertEquals("3 公里外", cleanForSpeech("3 公里外"))
        assertEquals("", cleanForSpeech("\u26A0\uFE0F"))
    }

    @Test fun cleanForSpeechStripsOldSuffixes() {
        assertEquals("請休息", cleanForSpeech("請休息(雲端語音)"))
        assertEquals("請休息", cleanForSpeech("請休息（本地語音）"))
    }

    @Test fun poiFallbackNoteText() {
        assertEquals("地圖：備援資料", POI_FALLBACK_NOTE)
    }

    @Test fun statusPoiFallbackDefaultsFalseAndParses() {
        val g = com.google.gson.Gson()
        assertFalse(g.fromJson("{}", StatusResponse::class.java).poi_fallback_active)
        assertTrue(g.fromJson("""{"poi_fallback_active": true}""", StatusResponse::class.java).poi_fallback_active)
    }
}
