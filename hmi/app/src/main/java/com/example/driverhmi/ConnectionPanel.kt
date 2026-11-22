package com.example.driverhmi

import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.heightIn
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

// 2026-10-02新增（設計文件§4.1）：連線面板的資料模型與推導邏輯。
// 為什麼把「推導」寫成純函式（不含 Compose）：輸入 → 輸出，沒有副作用，
// 之後要寫單元測試或在桌機檢查時，一眼就能對照規則表。

/** 號誌燈：綠＝正常、黃＝降級／警告、紅＝故障、灰＝尚未連線／未知 */
enum class Light { GREEN, YELLOW, RED, GRAY }

/** 面板六盞燈的燈色與顯示文字 */
data class ConnectionState(
    val brain2: Light,
    val brain1: Light,
    val cloud: Light,
    val localLlm: Light,
    val gps: Light,
    val network: Light,
    val cloudLabel: String,
    val brain1Label: String,
    val gpsLabel: String,
    val networkLabel: String,
)

/**
 * 2026-10-02新增（設計文件§4.1）：依規則表把各來源狀態轉成六盞燈。
 * status 為 null 代表尚未收到任何 /status 回應。
 */
fun deriveConnectionState(
    status: StatusResponse?,
    connectionError: Boolean,
    gpsFix: Boolean,
    gpsPermission: Boolean,
    networkOnline: Boolean
): ConnectionState {
    // 大腦②：HMI 自己輪詢 /status，失敗就是紅燈
    val brain2 = if (connectionError) Light.RED else Light.GREEN

    // 大腦①：看後端記錄的「視覺端最後一次 /detect 距今秒數」，>15 紅、>5 黃
    val seen = status?.brain1_last_seen_sec
    val brain1 = when {
        seen == null -> Light.GRAY
        seen > 15.0 -> Light.RED
        seen > 5.0 -> Light.YELLOW
        else -> Light.GREEN
    }
    val brain1Label = if (seen == null) "視覺端 未連線" else "視覺端 ${seen.toInt()} 秒前"

    // 雲端：離線不是故障而是降級，所以用黃燈（本地 AI 仍在服務）
    val cloudOk = status?.cloud_available == true
    val cloud = if (cloudOk) Light.GREEN else Light.YELLOW
    val cloudLabel = if (cloudOk) "☁ 雲端連線中" else "⚡ 離線模式（本地 AI）"

    // 本地 LLM：活著綠、沒回應紅
    val localLlm = if (status?.local_llm_available == true) Light.GREEN else Light.RED

    // GPS：有定位 > 有權限但還沒定位 > 沒權限
    val gps = when {
        gpsFix -> Light.GREEN
        gpsPermission -> Light.YELLOW
        else -> Light.RED
    }
    val gpsLabel = when {
        gpsFix -> "已定位"
        gpsPermission -> "定位中"
        else -> "無權限"
    }

    val network = if (networkOnline) Light.GREEN else Light.RED
    val networkLabel = if (networkOnline) "網路" else "無網路"

    return ConnectionState(
        brain2 = brain2, brain1 = brain1, cloud = cloud, localLlm = localLlm,
        gps = gps, network = network,
        cloudLabel = cloudLabel, brain1Label = brain1Label,
        gpsLabel = gpsLabel, networkLabel = networkLabel
    )
}

/**
 * 2026-10-02新增（A-4）：priority → 顏色，全 HMI 唯一來源。
 * urgent 紅、normal 黃、其他（none／空）綠；舊版 high/critical/medium 已廢除。
 */
fun priorityColor(priority: String): Color = when (priority.lowercase()) {
    "urgent" -> Color(0xFFFF5A5F)
    "normal" -> Color(0xFFFFB020)
    else -> Color(0xFF34D399)
}

/** 2026-10-02新增（設計文件§4.1）：訊息來源 → 標籤文字與顏色（放大上色用） */
fun sourceLabel(source: String): Pair<String, Color> = when (source.lowercase()) {
    "cloud" -> "雲端語音" to Color(0xFF62A8FF)
    "local" -> "本地語音" to Color(0xFFFFA64D)
    else -> "系統提醒" to Color(0xFF8291A7) // template 或空值都歸為系統提醒
}

private fun lightColor(light: Light): Color = when (light) {
    Light.GREEN -> Color(0xFF34D399)
    Light.YELLOW -> Color(0xFFFFB020)
    Light.RED -> Color(0xFFFF5A5F)
    Light.GRAY -> Color(0xFF6B778A)
}

/**
 * 2026-10-02新增（設計文件§4.1）：置頂橫跨三區的連線面板。
 * 用 FlowRow：窄螢幕放不下六項時自動換行，而不是被截掉；高度最少 44.dp。
 * banner 非 null 時顯示在最右側（切換離線／恢復的一次性提示，§7）。
 */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun ConnectionPanel(
    state: ConnectionState,
    banner: String?,
    // 2026-10-03新增（下載即用，審查 M-2）：後端 poi_fallback_active＝true 時顯示「地圖：備援資料」小字（休息站改用離線種子資料）
    poiFallback: Boolean = false,
    serverUrl: String? = null,
    onServerUrlClick: (() -> Unit)? = null,
    speechRate: Float? = null,
    onSpeechRateClick: (() -> Unit)? = null,
    modifier: Modifier = Modifier
) {
    Row(
        modifier = modifier
            .fillMaxWidth()
            .background(Color(0xFF0B1424))
            .heightIn(min = 44.dp)
            .padding(horizontal = 16.dp, vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        FlowRow(
            modifier = Modifier.weight(1f),
            horizontalArrangement = Arrangement.spacedBy(18.dp),
            verticalArrangement = Arrangement.spacedBy(4.dp)
        ) {
            StatusDot(state.brain2, "判斷端")
            StatusDot(state.brain1, state.brain1Label)
            StatusDot(state.localLlm, "本地 AI")
            StatusDot(state.gps, "GPS ${state.gpsLabel}")
            StatusDot(state.network, state.networkLabel)
            if (serverUrl != null && onServerUrlClick != null) {
                Row(
                    modifier = Modifier
                        .clip(RoundedCornerShape(12.dp))
                        .background(Color(0xFF16243D))
                        .border(1.dp, Color(0xFF2B4368), RoundedCornerShape(12.dp))
                        .clickable(onClick = onServerUrlClick)
                        .padding(horizontal = 10.dp, vertical = 2.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = "IP: ${formatBaseUrlShort(serverUrl)} ✎",
                        color = Color(0xFF93C5FD),
                        fontSize = 12.sp,
                        fontWeight = FontWeight.Medium
                    )
                }
            }
            if (speechRate != null && onSpeechRateClick != null) {
                Row(
                    modifier = Modifier
                        .clip(RoundedCornerShape(12.dp))
                        .background(Color(0xFF16243D))
                        .border(1.dp, Color(0xFF2B4368), RoundedCornerShape(12.dp))
                        .clickable(onClick = onSpeechRateClick)
                        .padding(horizontal = 10.dp, vertical = 2.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = "語速 ${formatSpeechRate(speechRate)}",
                        color = Color(0xFF34D399),
                        fontSize = 12.sp,
                        fontWeight = FontWeight.Medium
                    )
                }
            }
        }

        if (poiFallback) {
            Spacer(modifier = Modifier.width(12.dp))
            Text(
                text = POI_FALLBACK_NOTE,
                color = Color(0xFFFFB020),
                fontSize = 12.sp
            )
        }

        if (banner != null) {
            Spacer(modifier = Modifier.width(12.dp))
            Text(
                text = banner,
                color = Color(0xFFFFE9A8), // 淡黃色：醒目但不像警報紅
                fontSize = 13.sp,
                fontWeight = FontWeight.Bold
            )
        }
    }
}

/** 2026-10-03新增：地圖備援提示文字（常數，測試與畫面共用） */
const val POI_FALLBACK_NOTE = "地圖：備援資料"

/** 一個「圓點＋標籤」 */
@Composable
private fun StatusDot(light: Light, label: String) {
    Row(verticalAlignment = Alignment.CenterVertically) {
        Spacer(
            modifier = Modifier
                .size(10.dp)
                .clip(CircleShape)
                .background(lightColor(light))
        )
        Spacer(modifier = Modifier.width(6.dp))
        Text(
            text = label,
            color = Color(0xFFD9E2EF),
            fontSize = 13.sp
        )
    }
}
