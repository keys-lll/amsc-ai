package com.example.driverhmi

import androidx.compose.animation.core.animateFloatAsState
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.width
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlin.math.cos
import kotlin.math.sin

// 2026-10-02新增（設計文件§7）：駕駛屏疲勞程度半圓儀表（0–100）。
// 2026-10-06改版（使用者指定樣式）：弧線改成綠→黃→紅的漸層色帶（像汽車轉速表的紅線區），
// 中間放大數字，下面寫「疲勞 低／中／高」；指針式小圓點標出目前位置。
// 比喻：像車上的水溫表，指針越往右越危險；顏色讓駕駛不必讀數字也能判斷。

/** <40 綠、40–70 黃、>70 紅（門檻與等級文字共用 FatigueLevel.kt 的常數） */
internal fun gaugeColor(value: Float): Color = when (fatigueLevelOf(value)) {
    FatigueLevel.DROWSY -> Color(0xFFFF5A5F)
    FatigueLevel.TIRED -> Color(0xFFFFB020)
    FatigueLevel.AWAKE -> Color(0xFF34D399)
}

/** 沒資料時儀表用的灰色 */
private val UNAVAILABLE_GRAY = Color(0xFF8291A7)

private val GAUGE_GREEN = Color(0xFF34D399)
private val GAUGE_YELLOW = Color(0xFFFFB020)
private val GAUGE_RED = Color(0xFFFF5A5F)

@Composable
fun FatigueGauge(value: Int, modifier: Modifier = Modifier, state: GaugeState = GaugeState.READY) {
    // 只有 READY 才顯示顏色與數字；未偵測與計算中都用灰色、數字「--」，避免沒資料時被誤讀成「清醒」
    val available = state == GaugeState.READY
    // 先夾在 0..100，避免後端給出界值時弧線畫爆
    val target = value.coerceIn(0, 100).toFloat()
    // 動畫：1 秒輪詢一次，數值是跳變的；用 animateFloatAsState 讓弧線與顏色平滑過渡
    val animated by animateFloatAsState(targetValue = target, label = "fatigueGauge")
    val level = fatigueLevelOf(animated)

    Box(
        modifier = modifier
            .width(190.dp)
            .height(120.dp),
        contentAlignment = Alignment.BottomCenter
    ) {
        Canvas(modifier = Modifier.width(190.dp).height(120.dp)) {
            val strokeWidth = 14.dp.toPx()
            // 半圓的圓心放在底邊中央；半徑扣掉線寬一半（再留一點給指針圓點），才不會被畫布裁掉
            val radius = size.width / 2f - strokeWidth
            val center = Offset(size.width / 2f, size.height - strokeWidth / 2f)
            val topLeft = Offset(center.x - radius, center.y - radius)
            val arcSize = Size(radius * 2f, radius * 2f)

            // 漸層：sweepGradient 從 3 點鐘方向順時針算角度（0=右、0.25=下、0.5=左、0.75=上、1=右）。
            // 我們只畫左(180°)→上(270°)→右(360°)這半圈，所以 0.5 綠、0.75 黃、1.0 紅；0~0.5 那半圈看不到，填紅只是讓漸層閉合
            val gradient = Brush.sweepGradient(
                colorStops = arrayOf(
                    0.0f to GAUGE_RED,
                    0.5f to GAUGE_GREEN,
                    0.75f to GAUGE_YELLOW,
                    1.0f to GAUGE_RED
                ),
                center = center
            )

            // 底軌：整個半圓 180 度。有資料時用淡掉的漸層（看得出哪一段是紅區），沒資料時灰色
            if (available) {
                drawArc(
                    brush = gradient,
                    startAngle = 180f,
                    sweepAngle = 180f,
                    useCenter = false,
                    topLeft = topLeft,
                    size = arcSize,
                    alpha = 0.22f,
                    style = Stroke(width = strokeWidth, cap = StrokeCap.Round)
                )
            } else {
                drawArc(
                    color = Color(0xFF26354A),
                    startAngle = 180f,
                    sweepAngle = 180f,
                    useCenter = false,
                    topLeft = topLeft,
                    size = arcSize,
                    style = Stroke(width = strokeWidth, cap = StrokeCap.Round)
                )
            }

            // 進度弧：掃過角度 = 180 * 百分比，顏色沿著同一條漸層走（0 綠 → 50 黃 → 100 紅）
            val sweep = if (available) 180f * (animated / 100f) else 0f
            if (sweep > 0f) {
                drawArc(
                    brush = gradient,
                    startAngle = 180f,
                    sweepAngle = sweep,
                    useCenter = false,
                    topLeft = topLeft,
                    size = arcSize,
                    style = Stroke(width = strokeWidth, cap = StrokeCap.Round)
                )
                // 指針圓點：標在弧線末端，白邊＋等級色，讓目前位置一眼看到
                val rad = Math.toRadians((180f + sweep).toDouble())
                val tip = Offset(
                    center.x + cos(rad).toFloat() * radius,
                    center.y + sin(rad).toFloat() * radius
                )
                drawCircle(color = Color.White, radius = strokeWidth * 0.55f, center = tip)
                drawCircle(color = gaugeColor(animated), radius = strokeWidth * 0.32f, center = tip)
            }
        }

        Column(
            modifier = Modifier.padding(bottom = 2.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Text(
                text = if (available) animated.toInt().toString() else "--",
                color = if (available) gaugeColor(animated) else UNAVAILABLE_GRAY,
                fontSize = 40.sp,
                fontWeight = FontWeight.Bold
            )
            Text(
                // 等級文字用同一個 animated 值判斷，顏色與文字才不會差一拍
                text = when {
                    available -> "疲勞 ${fatigueLevelShort(level)}"
                    state == GaugeState.CALCULATING -> "計算中"
                    else -> "未偵測"
                },
                color = if (available) Color(0xFFD9E2EF) else UNAVAILABLE_GRAY,
                fontSize = 13.sp,
                fontWeight = FontWeight.Medium
            )
        }
    }
}
