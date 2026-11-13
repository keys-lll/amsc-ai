package com.example.driverhmi

import com.google.gson.Gson
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

// 2026-10-03新增（下載即用）：用主 repo README 的範例 JSON，驗證 Gson 反序列化與預設值。
// 為什麼用 Gson 本人而不是手動 new：Gson 對沒有無參數建構子的 class 會改用 Unsafe 配置物件，
// 缺漏欄位變 null（連非空型別也是），這個坑只有真的跑 Gson 才抓得到。
class ApiContractTest {
    private val gson = Gson()

    // README API 2 範例（完整欄位）
    @Test fun statusFullExample() {
        val s = gson.fromJson("""
            {"has_alert": true, "message": "⚠️ 偵測到駕駛疲勞閉眼，請立即注意行車安全", "priority": "urgent",
             "source": "local", "reference": "x", "enhancing": true, "weather": "多雲，氣溫約27度",
             "time_period": "afternoon", "episode_id": 3, "signal_type": "drowsiness", "confidence": 0.87,
             "fatigue_index": 72, "cloud_available": true, "local_llm_available": true,
             "brain1_last_seen_sec": 1.4, "last_cloud_check_at": "2026-10-02T09:30:15"}
        """, StatusResponse::class.java)
        assertTrue(s.has_alert); assertEquals("urgent", s.priority); assertEquals("local", s.source)
        assertEquals(3, s.episode_id); assertEquals(72, s.fatigue_index); assertEquals(0.87, s.confidence, 1e-9)
        assertEquals(1.4, s.brain1_last_seen_sec!!, 1e-9); assertEquals("多雲，氣溫約27度", s.weather)
    }

    // README：尚未收到偵測資料時，其餘欄位為空/預設；brain1_last_seen_sec 為 null、weather／time_period 為空字串
    @Test fun statusDefaultsAndNulls() {
        val s = gson.fromJson("""{"has_alert": false, "brain1_last_seen_sec": null, "weather": "", "time_period": ""}""",
            StatusResponse::class.java)
        assertFalse(s.has_alert); assertNull(s.brain1_last_seen_sec)
        assertEquals("none", s.priority); assertEquals("", s.message); assertEquals(0, s.episode_id)
        assertEquals("", s.weather)
    }

    // 舊後端／空物件：Gson 必須套用預設值而非 null
    @Test fun statusEmptyObjectUsesDefaults() {
        val s = gson.fromJson("{}", StatusResponse::class.java)
        assertEquals("", s.message); assertEquals("none", s.priority); assertEquals("", s.source)
        assertEquals("", s.last_cloud_check_at); assertFalse(s.cloud_available)
    }

    // gauge_ready：缺欄位預設 true（舊判斷端），明確 false 要讀得到
    @Test fun statusGaugeReadyDefaultsTrueAndParsesFalse() {
        assertTrue(gson.fromJson("{}", StatusResponse::class.java).gauge_ready)
        assertFalse(gson.fromJson("""{"gauge_ready": false}""", StatusResponse::class.java).gauge_ready)
    }

    // 沒有警示：priority none、message 可能為空
    @Test fun statusPriorityNoneParses() {
        val s = gson.fromJson("""{"has_alert": false, "priority": "none", "source": "template"}""", StatusResponse::class.java)
        assertEquals("none", s.priority); assertEquals("template", s.source)
    }

    // README API 3 基本回應
    @Test fun respondBasic() {
        val r = gson.fromJson("""{"message": "好的", "alert_sound": false, "conversation_over": true}""", RespondResponse::class.java)
        assertEquals("好的", r.message); assertFalse(r.alert_sound); assertTrue(r.conversation_over)
        assertNull(r.navigation); assertNull(r.intent_normalized); assertEquals("", r.intent)
    }

    // 缺 conversation_over 時預設 true（寧可結束也不無限追問）
    @Test fun respondEmptyObjectDefaults() {
        val r = gson.fromJson("{}", RespondResponse::class.java)
        assertEquals("", r.message); assertTrue(r.conversation_over); assertEquals(0.0, r.intent_confidence, 0.0)
    }

    @Test fun respondWithAllIntentFieldsAndExplicitNulls() {
        val r = gson.fromJson("""
            {"message": "m", "alert_sound": true, "conversation_over": false, "intent": "need_rest",
             "intent_confidence": 1, "intent_source": "cloud+safety", "intent_normalized": null, "navigation": null}
        """, RespondResponse::class.java)
        assertEquals("cloud+safety", r.intent_source); assertEquals(1.0, r.intent_confidence, 0.0)
        assertNull(r.intent_normalized); assertNull(r.navigation); assertTrue(r.alert_sound)
        val r2 = gson.fromJson("""{"intent": "need_rest", "intent_normalized": "我很累", "intent_source": "local+safety"}""", RespondResponse::class.java)
        assertEquals("我很累", r2.intent_normalized)
    }

    // README：propose 帶完整 destination（六欄位）
    @Test fun navigationProposeFull() {
        val r = gson.fromJson("""
            {"message": "m", "conversation_over": false, "intent": "need_rest", "intent_source": "local",
             "navigation": {"action": "propose", "destination": {"name": "全家斗六店", "lat": 23.70, "lon": 120.52,
                            "query": null, "distance_m": 800, "poi_type": "convenience"}}}
        """, RespondResponse::class.java)
        val n = r.navigation!!; val d = n.destination!!
        assertEquals("propose", n.action); assertEquals("全家斗六店", d.name)
        assertEquals(23.70, d.lat!!, 1e-9); assertEquals(120.52, d.lon!!, 1e-9)
        assertNull(d.query); assertEquals(800, d.distance_m); assertEquals("convenience", d.poi_type)
        assertTrue(NavigationHelper.isUsable(d))
    }

    // README：指定地名時 lat/lon 為 null、query＝name
    @Test fun navigationStartQueryOnly() {
        val r = gson.fromJson("""
            {"navigation": {"action": "start", "destination": {"name": "台中車站", "lat": null, "lon": null,
                            "query": "台中車站", "distance_m": null, "poi_type": null}}}
        """, RespondResponse::class.java)
        val d = r.navigation!!.destination!!
        assertNull(d.lat); assertNull(d.distance_m)
        assertEquals("google.navigation:q=%E5%8F%B0%E4%B8%AD%E8%BB%8A%E7%AB%99", NavigationHelper.googleNavigationUri(d))
    }

    // README：ask_destination 的 destination 為 null；cancel 同
    @Test fun navigationAskDestinationAndCancelHaveNullDestination() {
        for (a in listOf("ask_destination", "cancel")) {
            val r = gson.fromJson("""{"conversation_over": false, "navigation": {"action": "$a", "destination": null}}""",
                RespondResponse::class.java)
            assertEquals(a, r.navigation!!.action); assertNull(r.navigation!!.destination)
        }
    }

    // destination 缺欄位（防禦）：不崩，預設 null
    @Test fun navigationDestinationMissingFields() {
        val r = gson.fromJson("""{"navigation": {"action": "start", "destination": {"name": "A"}}}""", RespondResponse::class.java)
        assertNotNull(r.navigation); assertNull(r.navigation!!.destination!!.lat)
    }

    // README API 4
    @Test fun locationOkResponse() {
        assertTrue(gson.fromJson("""{"ok": true}""", OkResponse::class.java).ok)
        assertFalse(gson.fromJson("{}", OkResponse::class.java).ok)
        assertEquals("""{"lat":24.148,"lon":120.674}""", gson.toJson(LocationRequest(24.148, 120.674)))
    }

    // 請求端：lat/lon 為 null 時 Gson 預設不輸出（= 契約「選填，缺少時退回最後位置」）
    @Test fun respondRequestOmitsNullCoordinates() {
        assertEquals("""{"reply":"我清醒"}""", gson.toJson(RespondRequest("我清醒")))
        assertEquals("""{"reply":"x","lat":24.148,"lon":120.674}""", gson.toJson(RespondRequest("x", 24.148, 120.674)))
    }
}
