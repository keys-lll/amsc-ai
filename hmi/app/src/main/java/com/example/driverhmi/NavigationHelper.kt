package com.example.driverhmi

import java.net.URLEncoder
import java.util.Locale

// 2026-10-03新增（導航）：把「後端給的目的地」翻成「要丟給系統的網址字串」，純 Kotlin、不碰 Android API。
// 為什麼獨立成檔：Uri.parse 在 JUnit（桌機 JVM）裡只是空殼會丟例外，所以這裡只組字串，
// 真正 Uri.parse + startActivity 留在 MainActivity；字串規則因此可以用 JUnit 驗證。
// 類比控制：這是純函式（輸入目的地 → 輸出指令字串），沒有副作用，好測。

object NavigationHelper {

    // Google 地圖 App 的套件名稱（setPackage 用，確保由 Google 地圖接手而不是別的導航 App）
    const val GOOGLE_MAPS_PACKAGE = "com.google.android.apps.maps"

    // 這個目的地有沒有足夠資訊可以導航：要有座標，或有可搜尋的文字（query 或 name）
    fun isUsable(d: NavDestination?): Boolean =
        d != null && (hasCoordinates(d) || !searchText(d).isNullOrBlank())

    fun hasCoordinates(d: NavDestination): Boolean = d.lat != null && d.lon != null

    // 只有地名時要搜尋的文字：優先 query（後端整理過的），沒有再用 name
    fun searchText(d: NavDestination): String? =
        d.query?.takeIf { it.isNotBlank() } ?: d.name?.takeIf { it.isNotBlank() }

    // 主要路線：google.navigation:q=<lat>,<lon> 或 q=<編碼過的地名>
    // 回傳 null 代表資訊不足（不該呼叫到，呼叫前先用 isUsable 擋）
    fun googleNavigationUri(d: NavDestination): String? {
        if (hasCoordinates(d)) return "google.navigation:q=${coord(d.lat!!)},${coord(d.lon!!)}"
        val text = searchText(d) ?: return null
        return "google.navigation:q=${encode(text)}"
    }

    // 備援路線（沒裝 Google 地圖時給其他地圖 App）：geo:0,0?q=...
    // 有座標時用「座標(名稱)」讓圖釘上有名字
    fun geoFallbackUri(d: NavDestination): String? {
        if (hasCoordinates(d)) {
            val label = d.name?.takeIf { it.isNotBlank() }?.let { "(${encode(it)})" } ?: ""
            return "geo:0,0?q=${coord(d.lat!!)},${coord(d.lon!!)}$label"
        }
        val text = searchText(d) ?: return null
        return "geo:0,0?q=${encode(text)}"
    }

    // 畫面上「導航中」顯示的名稱
    fun displayName(d: NavDestination): String =
        d.name?.takeIf { it.isNotBlank() } ?: searchText(d) ?: "目的地"

    // 座標一律用 Locale.US 固定小數點：避免 Double.toString 變成 1.0E-5 的科學記號，或某些語系用逗號
    private fun coord(v: Double): String = String.format(Locale.US, "%.6f", v)

    // URL 編碼。URLEncoder 會把空白變成 "+"，但 geo/google.navigation 的 q 參數要 %20，所以替換掉
    private fun encode(s: String): String = URLEncoder.encode(s, "UTF-8").replace("+", "%20")
}
