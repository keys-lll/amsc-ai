package com.example.driverhmi

import org.junit.Assert.assertEquals
import org.junit.Assert.assertNull
import org.junit.Test

// 2026-10-06新增：路線預覽的純函式測試（polyline 解碼、標籤文字、OSRM 回應解析）
class RoutePreviewTest {

    @Test fun decodesGoogleSamplePolyline() {
        // Google 官方文件的範例：(38.5, -120.2) (40.7, -120.95) (43.252, -126.453)
        val points = decodePolyline("_p~iF~ps|U_ulLnnqC_mqNvxq`@")
        assertEquals(3, points.size)
        assertEquals(38.5, points[0].latitude, 1e-5)
        assertEquals(-120.2, points[0].longitude, 1e-5)
        assertEquals(43.252, points[2].latitude, 1e-5)
        assertEquals(-126.453, points[2].longitude, 1e-5)
    }

    @Test fun labelUsesMinutesAndKilometres() {
        assertEquals("16 分鐘 · 16.1 公里 · OSRM 估算", routeLabel(RoutePreview(emptyList(), 16100.0, 16 * 60.0)))
        assertEquals("2 分鐘 · 900 公尺 · OSRM 估算", routeLabel(RoutePreview(emptyList(), 900.0, 110.0)))
        assertEquals("1 分鐘 · 50 公尺 · OSRM 估算", routeLabel(RoutePreview(emptyList(), 50.0, 10.0)))
    }

    @Test fun parsesOsrmResponseAndRejectsErrors() {
        val ok = """{"code":"Ok","routes":[{"geometry":"_p~iF~ps|U_ulLnnqC","distance":1234.5,"duration":300.0}]}"""
        val route = parseOsrmRoute(ok)!!
        assertEquals(2, route.points.size)
        assertEquals(1234.5, route.distanceMeters, 1e-6)
        assertNull(parseOsrmRoute("""{"code":"NoRoute"}"""))
        assertNull(parseOsrmRoute("not json"))
    }

    // ---- 2026-10-06新增：畫面內導航的純函式 ----
    @Test fun maneuverTexts() {
        assertEquals("右轉，進入 中山路", maneuverText("turn", "right", "中山路"))
        assertEquals("直行", maneuverText("new name", "straight", ""))
        assertEquals("抵達目的地", maneuverText("arrive", "left", "x"))
        assertEquals("出發，進入 A", maneuverText("depart", "", "A"))
        assertEquals("進入圓環", maneuverText("roundabout", "", ""))
    }

    @Test fun parsesStepsWhenPresent() {
        val json = """{"code":"Ok","routes":[{"geometry":"_p~iF~ps|U_ulLnnqC","distance":1000.0,"duration":100.0,
            "legs":[{"steps":[
              {"maneuver":{"location":[-120.2,38.5],"type":"depart"},"name":"A","distance":500.0},
              {"maneuver":{"location":[-120.95,40.7],"type":"arrive"},"name":"","distance":0.0}]}]}]}"""
        val route = parseOsrmRoute(json)!!
        assertEquals(2, route.steps.size)
        assertEquals("出發，進入 A", route.steps[0].instruction)
        assertEquals("抵達目的地", route.steps[1].instruction)
        assertEquals(40.7, route.steps[1].lat, 1e-9)
    }

    @Test fun nextInstructionAndRemaining() {
        // 一條往北的直線：(0,0) → (0.001,0) → (0.002,0) → (0.003,0)，每段約 111 公尺
        val pts = listOf(
            com.google.android.gms.maps.model.LatLng(0.0, 0.0),
            com.google.android.gms.maps.model.LatLng(0.001, 0.0),
            com.google.android.gms.maps.model.LatLng(0.002, 0.0),
            com.google.android.gms.maps.model.LatLng(0.003, 0.0)
        )
        val steps = listOf(
            RouteStep(0.0, 0.0, "出發", 222.0),
            RouteStep(0.002, 0.0, "右轉，進入 B", 111.0),
            RouteStep(0.003, 0.0, "抵達目的地", 0.0)
        )
        val route = RoutePreview(pts, 333.0, 60.0, steps)
        // 車在起點：下一個轉彎在 2 段外（約 220 公尺）
        assertEquals("220 公尺後 右轉，進入 B", nextInstruction(route, 0.0, 0.0))
        // 車過了轉彎點：只剩抵達
        assertEquals("110 公尺後 抵達目的地", nextInstruction(route, 0.002, 0.0))
        assertEquals("即將抵達目的地", nextInstruction(route, 0.003, 0.0))
        // 剩餘距離沿折線累加
        assertEquals(222.0, remainingMeters(route, 0.001, 0.0), 2.0)
        assertEquals("沿路線前進", nextInstruction(RoutePreview(pts, 333.0, 60.0), 0.0, 0.0))
        assertEquals("剩 222 公尺 · 約 1 分鐘", remainingLabel(route, 0.001, 0.0))
    }
}
