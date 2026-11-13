package com.example.driverhmi

import com.google.android.gms.maps.model.LatLng
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import okhttp3.OkHttpClient
import okhttp3.Request
import com.google.gson.JsonParser
import java.util.Locale
import java.util.concurrent.TimeUnit

// 2026-10-06新增（重錄影片）：判斷端提議／開始導航時，中控地圖先畫出「路線預覽」與「幾分鐘、幾公里」，
// 駕駛說「好」才交給 Google 地圖導航。路線向 OSRM（OpenStreetMap 的免費路徑伺服器）要，
// 不用 Google Directions（要付費）。比喻：先在儀表板上畫一條虛線給駕駛看，真的上路再開導航。
// 公開的 OSRM 伺服器沒有服務保證：拿不到就只標目的地圖釘，不影響其他流程。

/** 2026-10-06新增（畫面內導航）：一個轉彎點：位置、中文指示（「右轉，進入中山路」）、這一段的長度 */
data class RouteStep(val lat: Double, val lon: Double, val instruction: String, val distanceMeters: Double)

/** 一條路線預覽：折線座標、距離（公尺）、時間（秒）、轉彎點（畫面內導航用；舊呼叫端可不給） */
data class RoutePreview(
    val points: List<LatLng>,
    val distanceMeters: Double,
    val durationSeconds: Double,
    val steps: List<RouteStep> = emptyList()
)

// ---- 2026-10-06新增（使用者要求：不要彈出 Google 地圖，在我們的畫面內導航）----
// 比喻：以前是「把駕駛交給 Google 地圖 App」，現在是「我們自己當導航員」：
// 路線還是 OSRM 算的，但鏡頭跟車、下一個轉彎、剩多遠都由車機畫面自己顯示。

/** OSRM 的 maneuver type／modifier → 中文指示 */
fun maneuverText(type: String, modifier: String, name: String): String {
    val dir = when (modifier) {
        "left" -> "左轉"
        "right" -> "右轉"
        "slight left" -> "靠左"
        "slight right" -> "靠右"
        "sharp left" -> "急左轉"
        "sharp right" -> "急右轉"
        "uturn" -> "迴轉"
        "straight" -> "直行"
        else -> ""
    }
    val base = when (type) {
        "depart" -> "出發"
        "arrive" -> return "抵達目的地"
        "turn", "end of road", "fork" -> dir.ifBlank { "轉彎" }
        "new name", "continue", "notification" -> if (dir.isBlank() || dir == "直行") "直行" else dir
        "merge" -> "併入主線"
        "on ramp" -> "上匝道"
        "off ramp" -> "下匝道"
        "roundabout", "rotary", "roundabout turn", "exit roundabout", "exit rotary" -> "進入圓環"
        else -> dir.ifBlank { "繼續前進" }
    }
    return if (name.isNotBlank()) "$base，進入 $name" else base
}

/** 兩點球面距離（公尺）。Haversine 公式；車用精度夠 */
fun haversineMeters(lat1: Double, lon1: Double, lat2: Double, lon2: Double): Double {
    val r = 6371000.0
    val dLat = Math.toRadians(lat2 - lat1)
    val dLon = Math.toRadians(lon2 - lon1)
    val a = Math.sin(dLat / 2) * Math.sin(dLat / 2) +
        Math.cos(Math.toRadians(lat1)) * Math.cos(Math.toRadians(lat2)) * Math.sin(dLon / 2) * Math.sin(dLon / 2)
    return 2 * r * Math.atan2(Math.sqrt(a), Math.sqrt(1 - a))
}

/** 折線上離目前位置最近的點的索引（用來知道「車子走到路線的哪裡」） */
fun nearestPointIndex(points: List<LatLng>, lat: Double, lon: Double): Int {
    var best = 0
    var bestD = Double.MAX_VALUE
    points.forEachIndexed { i, p ->
        val d = haversineMeters(lat, lon, p.latitude, p.longitude)
        if (d < bestD) { bestD = d; best = i }
    }
    return best
}

/** 折線從 from 到 to 這一段的長度（公尺） */
private fun polylineMeters(points: List<LatLng>, from: Int, to: Int): Double {
    var sum = 0.0
    for (i in from until to) {
        sum += haversineMeters(points[i].latitude, points[i].longitude, points[i + 1].latitude, points[i + 1].longitude)
    }
    return sum
}

/** 從目前位置沿路線到終點還剩幾公尺（沿折線累加，比直線距離準） */
fun remainingMeters(route: RoutePreview, lat: Double, lon: Double): Double {
    if (route.points.size < 2) return route.distanceMeters
    val idx = nearestPointIndex(route.points, lat, lon)
    val offRoute = haversineMeters(lat, lon, route.points[idx].latitude, route.points[idx].longitude)
    return offRoute + polylineMeters(route.points, idx, route.points.size - 1)
}

/** 「320 公尺後」「1.2 公里後」 */
fun distanceAhead(meters: Double): String =
    if (meters >= 1000) String.format(Locale.ROOT, "%.1f 公里後", meters / 1000.0)
    else "${(Math.round(meters / 10.0) * 10).coerceAtLeast(0)} 公尺後"

/**
 * 下一個轉彎指示：「320 公尺後 右轉，進入中山路」。
 * 做法：找出車子最接近折線的哪個點，再找第一個「在車子前面」的轉彎點（出發點跳過）；
 * 找不到＝轉彎點都過了 → 「即將抵達目的地」。路線沒有轉彎資料就回「沿路線前進」。
 */
fun nextInstruction(route: RoutePreview, lat: Double, lon: Double): String {
    if (route.steps.isEmpty()) return "沿路線前進"
    if (route.points.size < 2) return route.steps.last().instruction
    val carIdx = nearestPointIndex(route.points, lat, lon)
    for (step in route.steps) {
        if (step.instruction == "出發" || step.instruction.startsWith("出發，")) continue
        val stepIdx = nearestPointIndex(route.points, step.lat, step.lon)
        if (stepIdx > carIdx) {
            val ahead = polylineMeters(route.points, carIdx, stepIdx)
            return if (step.instruction == "抵達目的地" && ahead < 30) "即將抵達目的地"
            else "${distanceAhead(ahead)} ${step.instruction}"
        }
    }
    return "即將抵達目的地"
}

/** 「剩 1.2 公里 · 約 5 分鐘」：剩餘時間用整條路線的平均速度推 */
fun remainingLabel(route: RoutePreview, lat: Double, lon: Double): String {
    val left = remainingMeters(route, lat, lon)
    val speed = if (route.distanceMeters > 0 && route.durationSeconds > 0) route.distanceMeters / route.durationSeconds else 8.0
    val minutes = Math.round(left / speed / 60.0).toInt().coerceAtLeast(1)
    val distance = if (left >= 1000) String.format(Locale.ROOT, "%.1f 公里", left / 1000.0) else "${Math.round(left)} 公尺"
    return "剩 $distance · 約 $minutes 分鐘"
}

/** Google／OSRM 共用的 polyline 編碼（精度 1e5）→ 座標串。純函式，可單元測試。 */
fun decodePolyline(encoded: String): List<LatLng> {
    val result = ArrayList<LatLng>()
    var index = 0
    var lat = 0
    var lng = 0
    while (index < encoded.length) {
        var shift = 0
        var value = 0
        var b: Int
        do {
            b = encoded[index++].code - 63
            value = value or ((b and 0x1f) shl shift)
            shift += 5
        } while (b >= 0x20)
        lat += if (value and 1 != 0) (value shr 1).inv() else value shr 1
        shift = 0
        value = 0
        do {
            b = encoded[index++].code - 63
            value = value or ((b and 0x1f) shl shift)
            shift += 5
        } while (b >= 0x20)
        lng += if (value and 1 != 0) (value shr 1).inv() else value shr 1
        result.add(LatLng(lat / 1e5, lng / 1e5))
    }
    return result
}

/** 「16 分鐘 · 16.1 公里 · OSRM 估算」；不到 1 公里用公尺 */
fun routeLabel(route: RoutePreview): String {
    val minutes = Math.round(route.durationSeconds / 60.0).toInt().coerceAtLeast(1)
    val distance = if (route.distanceMeters >= 1000) {
        String.format(Locale.ROOT, "%.1f 公里", route.distanceMeters / 1000.0)
    } else {
        "${Math.round(route.distanceMeters)} 公尺"
    }
    return "$minutes 分鐘 · $distance · OSRM 估算"
}

/** 解析 OSRM /route 回應；格式不對就回 null（呼叫端只標圖釘）。用 Gson 而不是 org.json：JVM 單元測試也能跑 */
fun parseOsrmRoute(json: String): RoutePreview? = try {
    val root = JsonParser.parseString(json).asJsonObject
    if (root.get("code")?.asString != "Ok") null else {
        val route = root.getAsJsonArray("routes").get(0).asJsonObject
        val points = decodePolyline(route.get("geometry").asString)
        // 2026-10-06新增：有 steps=true 時解析轉彎點；沒有（舊格式／預覽）就空清單，不影響預覽
        val steps = try {
            val legs = route.getAsJsonArray("legs")
            buildList {
                for (li in 0 until legs.size()) {
                    val stepArr = legs.get(li).asJsonObject.getAsJsonArray("steps") ?: continue
                    for (si in 0 until stepArr.size()) {
                        val st = stepArr.get(si).asJsonObject
                        val man = st.getAsJsonObject("maneuver")
                        val loc = man.getAsJsonArray("location")
                        add(
                            RouteStep(
                                lat = loc.get(1).asDouble,
                                lon = loc.get(0).asDouble,
                                instruction = maneuverText(
                                    man.get("type")?.asString.orEmpty(),
                                    man.get("modifier")?.asString.orEmpty(),
                                    st.get("name")?.asString.orEmpty()
                                ),
                                distanceMeters = st.get("distance")?.asDouble ?: 0.0
                            )
                        )
                    }
                }
            }
        } catch (e: Exception) {
            emptyList()
        }
        if (points.size < 2) null else RoutePreview(points, route.get("distance").asDouble, route.get("duration").asDouble, steps)
    }
} catch (e: Exception) {
    null
}

private val routeClient: OkHttpClient by lazy {
    OkHttpClient.Builder().connectTimeout(4, TimeUnit.SECONDS).readTimeout(6, TimeUnit.SECONDS).build()
}

/** 向公開 OSRM 伺服器要駕車路線；失敗回 null。在 IO 執行緒跑，不卡畫面。 */
suspend fun fetchOsrmRoute(fromLat: Double, fromLon: Double, toLat: Double, toLon: Double): RoutePreview? =
    withContext(Dispatchers.IO) {
        try {
            val url = String.format(
                Locale.ROOT,
                // 2026-10-06改：多要 steps=true（轉彎點），畫面內導航要顯示「幾公尺後右轉」
                "https://router.project-osrm.org/route/v1/driving/%.6f,%.6f;%.6f,%.6f?overview=full&geometries=polyline&steps=true",
                fromLon, fromLat, toLon, toLat
            )
            routeClient.newCall(Request.Builder().url(url).build()).execute().use { response ->
                if (!response.isSuccessful) null else parseOsrmRoute(response.body?.string().orEmpty())
            }
        } catch (e: Exception) {
            null
        }
    }
