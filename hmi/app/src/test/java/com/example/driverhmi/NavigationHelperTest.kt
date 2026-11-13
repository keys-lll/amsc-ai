package com.example.driverhmi

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

// 2026-10-03新增（導航）：網址組裝與 BASE_URL 整理的純邏輯測試（不需要 Android）
class NavigationHelperTest {

    @Test fun coordinatesBuildGoogleNavigationUri() {
        val d = NavDestination(name = "休息站", lat = 24.1234, lon = 120.5)
        assertEquals("google.navigation:q=24.123400,120.500000", NavigationHelper.googleNavigationUri(d))
    }

    @Test fun queryIsPercentEncodedWithSpaceAsPercent20() {
        val d = NavDestination(name = "台中車站", query = "台中 車站")
        assertEquals("google.navigation:q=%E5%8F%B0%E4%B8%AD%20%E8%BB%8A%E7%AB%99",
            NavigationHelper.googleNavigationUri(d))
    }

    @Test fun nameUsedWhenQueryMissing() {
        val d = NavDestination(name = "A")
        assertEquals("google.navigation:q=A", NavigationHelper.googleNavigationUri(d))
    }

    @Test fun geoFallback() {
        assertEquals("geo:0,0?q=24.000000,120.000000(A)",
            NavigationHelper.geoFallbackUri(NavDestination(name = "A", lat = 24.0, lon = 120.0)))
        assertEquals("geo:0,0?q=A", NavigationHelper.geoFallbackUri(NavDestination(query = "A")))
    }

    @Test fun usability() {
        assertFalse(NavigationHelper.isUsable(null))
        assertFalse(NavigationHelper.isUsable(NavDestination()))
        assertFalse(NavigationHelper.isUsable(NavDestination(lat = 24.0))) // 只有一半座標
        assertTrue(NavigationHelper.isUsable(NavDestination(lat = 24.0, lon = 120.0)))
        assertTrue(NavigationHelper.isUsable(NavDestination(query = "x")))
        assertNull(NavigationHelper.googleNavigationUri(NavDestination()))
    }

    @Test fun displayNameFallsBack() {
        assertEquals("A", NavigationHelper.displayName(NavDestination(name = "A", query = "B")))
        assertEquals("B", NavigationHelper.displayName(NavDestination(query = "B")))
        assertEquals("目的地", NavigationHelper.displayName(NavDestination(lat = 1.0, lon = 2.0)))
    }

    @Test fun normalizeBaseUrl() {
        assertEquals("http://192.168.1.5:5001/", normalizeBaseUrl(" http://192.168.1.5:5001 "))
        assertEquals("http://10.0.2.2:5001/", normalizeBaseUrl("http://10.0.2.2:5001/"))
        assertEquals(DEFAULT_BASE_URL, normalizeBaseUrl(""))
    }

    // Gson 解析：舊後端沒有 navigation、或 destination 欄位為 null 時都不能出問題
    @Test fun gsonParsesNavigationAndMissingFields() {
        val gson = com.google.gson.Gson()
        val old = gson.fromJson("{\"message\":\"hi\"}", RespondResponse::class.java)
        assertNull(old.navigation)
        assertTrue(old.conversation_over)
        val r = gson.fromJson(
            "{\"message\":\"go\",\"navigation\":{\"action\":\"start\",\"destination\":" +
                "{\"name\":\"站\",\"lat\":24.5,\"lon\":120.5,\"query\":null,\"distance_m\":800}}}",
            RespondResponse::class.java
        )
        assertEquals("start", r.navigation?.action)
        assertEquals(24.5, r.navigation?.destination?.lat ?: 0.0, 0.0001)
        assertEquals(800, r.navigation?.destination?.distance_m)
        assertNull(r.navigation?.destination?.poi_type)
    }
}
