package com.example.driverhmi

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Assert.assertNotEquals
import org.junit.Test

// 2026-10-04新增：疲勞等級文字的邊界測試，以及「顏色門檻 = 文字門檻」的一致性測試
class FatigueLevelTest {

    @Test fun boundaryLabels() {
        assertEquals("清醒", fatigueLevelLabel(0))
        assertEquals("清醒", fatigueLevelLabel(39))
        assertEquals("有點累", fatigueLevelLabel(40))
        assertEquals("有點累", fatigueLevelLabel(70))
        assertEquals("很睏", fatigueLevelLabel(71))
        assertEquals("很睏", fatigueLevelLabel(100))
    }

    @Test fun thresholdConstantsMatchSpec() {
        assertEquals(40, FATIGUE_MID_THRESHOLD)
        assertEquals(70, FATIGUE_HIGH_THRESHOLD)
    }

    // 同一等級（同一段文字）顏色必須相同；不同等級顏色必須不同
    @Test fun colorChangesExactlyWhereLabelChanges() {
        for (a in 0..100) {
            for (b in listOf(0, 39, 40, 70, 71, 100)) {
                val sameLabel = fatigueLevelLabel(a) == fatigueLevelLabel(b)
                val sameColor = gaugeColor(a.toFloat()) == gaugeColor(b.toFloat())
                assertEquals("a=$a b=$b", sameLabel, sameColor)
            }
        }
    }

    // 動畫中的小數值：70.5 在顏色上算紅，文字也必須是「很睏」
    @Test fun fractionalValuesUseSameThresholds() {
        assertEquals("很睏", fatigueLevelText(fatigueLevelOf(70.5f)))
        assertEquals("有點累", fatigueLevelText(fatigueLevelOf(40f)))
        assertEquals(FatigueLevel.AWAKE, fatigueLevelOf(39.9f))
        assertNotEquals(gaugeColor(39.9f), gaugeColor(40f))
    }

    // 儀表可用性：沒資料時不准顯示「清醒」
    @Test fun gaugeUnavailableWhenStatusNull() {
        assertFalse(gaugeAvailable(null, 1.0))
    }

    @Test fun gaugeUnavailableWhenLastSeenNull() {
        assertFalse(gaugeAvailable(StatusResponse(), null))
    }

    @Test fun gaugeAvailableAtExactlyStaleLimit() {
        assertTrue(gaugeAvailable(StatusResponse(), BRAIN1_STALE_SEC))
    }

    @Test fun gaugeUnavailableJustOverStaleLimit() {
        assertFalse(gaugeAvailable(StatusResponse(), BRAIN1_STALE_SEC + 0.1))
    }

    @Test fun gaugeAvailableForNormalValue() {
        assertTrue(gaugeAvailable(StatusResponse(), 1.4))
        assertTrue(gaugeAvailable(StatusResponse(), 0.0))
    }

    // 輪詢失敗：status 保留舊值但 connectionError=true，一律不可用
    @Test fun gaugeUnavailableWhenConnectionError() {
        assertFalse(gaugeAvailable(StatusResponse(), 1.0, connectionError = true))
        assertTrue(gaugeAvailable(StatusResponse(), 1.0, connectionError = false))
    }

    // ---- gaugeState：三種狀態與優先序 ----
    @Test fun gaugeStateReadyWhenAvailableAndReady() {
        assertEquals(GaugeState.READY, gaugeState(StatusResponse(gauge_ready = true), 1.0))
    }

    // 舊判斷端沒帶 gauge_ready：預設 true，照常顯示
    @Test fun gaugeStateReadyWhenFieldMissing() {
        assertEquals(GaugeState.READY, gaugeState(StatusResponse(), 1.0))
    }

    @Test fun gaugeStateCalculatingWhenNotReady() {
        assertEquals(GaugeState.CALCULATING, gaugeState(StatusResponse(gauge_ready = false), 1.0))
    }

    @Test fun gaugeStateUnavailableWhenStatusNull() {
        assertEquals(GaugeState.UNAVAILABLE, gaugeState(null, 1.0))
    }

    @Test fun gaugeStateUnavailableWhenBrain1Stale() {
        assertEquals(GaugeState.UNAVAILABLE, gaugeState(StatusResponse(gauge_ready = true), BRAIN1_STALE_SEC + 0.1))
        assertEquals(GaugeState.UNAVAILABLE, gaugeState(StatusResponse(gauge_ready = true), null))
    }

    // 優先序：不可用優先於計算中
    @Test fun gaugeStateUnavailableBeatsCalculating() {
        assertEquals(GaugeState.UNAVAILABLE, gaugeState(StatusResponse(gauge_ready = false), BRAIN1_STALE_SEC + 0.1))
        assertEquals(GaugeState.UNAVAILABLE, gaugeState(StatusResponse(gauge_ready = false), 1.0, connectionError = true))
        assertEquals(GaugeState.UNAVAILABLE, gaugeState(null, null))
    }
}


// 2026-10-06新增：沒有警示時的儀表建議
class GaugeAdviceTest {
    @Test fun adviceFollowsThreeLevels() {
        assertTrue(gaugeAdvice(29, GaugeState.READY).contains("狀態良好"))
        assertTrue(gaugeAdvice(55, GaugeState.READY).contains("有點累"))
        assertTrue(gaugeAdvice(85, GaugeState.READY).contains("很睏"))
        assertTrue(gaugeAdvice(29, GaugeState.READY).contains("29"))
    }

    @Test fun unavailableAndCalculatingHaveFixedText() {
        assertEquals(GAUGE_ADVICE_UNAVAILABLE, gaugeAdvice(0, GaugeState.UNAVAILABLE))
        assertEquals(GAUGE_ADVICE_CALCULATING, gaugeAdvice(0, GaugeState.CALCULATING))
    }

    @Test fun nightAndRainAppendExtras() {
        val text = gaugeAdvice(20, GaugeState.READY, timePeriod = "夜間", weather = "小雨，氣溫約18度")
        assertTrue(text.contains("夜間行車請放慢車速"))
        assertTrue(text.contains("雨天路滑請保持車距"))
        assertEquals("疲勞指數 20，狀態良好，持續監測中", gaugeAdvice(20, GaugeState.READY, "白天", "晴朗"))
    }

    // 2026-10-06新增：儀表短標籤
    @Test fun shortLabels() {
        assertEquals("低", fatigueLevelShort(fatigueLevelOf(10f)))
        assertEquals("中", fatigueLevelShort(fatigueLevelOf(40f)))
        assertEquals("高", fatigueLevelShort(fatigueLevelOf(71f)))
    }
}
