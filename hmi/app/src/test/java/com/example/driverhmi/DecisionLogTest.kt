package com.example.driverhmi

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

// 2026-10-06新增：決策紀錄的規則測試（純函式，不碰 Compose）
class DecisionLogTest {

    private fun status(
        episode: Int,
        alert: Boolean,
        priority: String = if (alert) "urgent" else "none",
        signal: String = if (alert) "drowsiness" else "",
        source: String = "template"
    ) = StatusResponse(
        has_alert = alert, priority = priority, signal_type = signal, source = source, episode_id = episode
    )

    @Test fun newEpisodeWithAlertIsLogged() {
        val entry = statusEntry(null, status(1, true), "00:01:00")
        assertEquals("偵測到閉眼 → 緊急（判斷端規則）", entry?.text)
        assertEquals(DecisionKind.URGENT, entry?.kind)
    }

    @Test fun alertReappearingInSameEpisodeIsLoggedAsNewEvent() {
        // 判斷端短暫事件會沿用同一個 episode 編號：沒警示 → 有警示 也要記「偵測到○○」
        val entry = statusEntry(status(3, false), status(3, true, priority = "normal", signal = "yawning"), "t")
        assertEquals("偵測到哈欠 → 注意（判斷端規則）", entry?.text)
        assertEquals(DecisionKind.NORMAL, entry?.kind)
    }

    @Test fun repeatedPollOfSameEpisodeIsNotLogged() {
        val s = status(1, true)
        assertNull(statusEntry(s, s, "00:01:01"))
    }

    @Test fun sourceUpgradeToCloudIsLogged() {
        val before = status(1, true, source = "template")
        val after = status(1, true, source = "cloud")
        val entry = statusEntry(before, after, "00:01:02")
        assertEquals(DecisionKind.CLOUD, entry?.kind)
        assertTrue(entry!!.text.contains("雲端"))
    }

    @Test fun alertClearedIsLogged() {
        val entry = statusEntry(status(1, true), status(1, false), "00:01:20")
        assertEquals("警示解除，回到正常", entry?.text)
    }

    @Test fun replyEntryShortensTextAndShowsSeconds() {
        val entry = replyEntry("我真的好累想要找地方休息一下", "need_rest", 0.92, "local", 1340, "00:02:00")
        assertEquals("駕駛「我真的好累想要找地方…」→ 需要休息（本地分類器）· 1.3 秒", entry.text)
        assertEquals(DecisionKind.LOCAL, entry.kind)
    }

    @Test fun navigationEntries() {
        assertEquals("提議導航到 7-Eleven", navigationEntry("propose", "7-Eleven", "t")?.text)
        assertEquals("開始導航：台中車站", navigationEntry("start", "台中車站", "t")?.text)
        assertNull(navigationEntry("none", "x", "t"))
        assertNull(navigationEntry("propose", "", "t"))
    }

    @Test fun logKeepsNewestFirstAndCapped() {
        var log = emptyList<DecisionEntry>()
        repeat(6) { i -> log = appendEntry(log, DecisionEntry("t$i", "e$i", DecisionKind.INFO)) }
        assertEquals(DECISION_LOG_MAX, log.size)
        assertEquals(2, log.size) // 2026-10-06：上限 2
        assertEquals("e5", log.first().text)
        assertEquals("e4", log.last().text)
    }

    @Test fun poiProviderLabels() {
        assertEquals("Google 即時", poiProviderLabel("google", false))
        assertEquals("OpenStreetMap", poiProviderLabel("overpass", false))
        assertEquals("內建清單", poiProviderLabel("google", true))
        assertEquals("內建清單", poiProviderLabel("fallback", false))
        assertEquals("—", poiProviderLabel("", false))
    }

    @Test fun cloudCheckAndLatencyLabels() {
        assertEquals("00:35", cloudCheckLabel("2026-10-06T00:35:10"))
        assertEquals("—", cloudCheckLabel(""))
        assertEquals("—", cloudCheckLabel(null))
        assertEquals("1.3 秒", replyLatencyLabel(1340))
        assertEquals("—", replyLatencyLabel(null))
    }

    @Test fun cloudFlipEntries() {
        assertEquals(DecisionKind.LOCAL, cloudFlipEntry(false, "t").kind)
        assertEquals(DecisionKind.CLOUD, cloudFlipEntry(true, "t").kind)
    }
}
