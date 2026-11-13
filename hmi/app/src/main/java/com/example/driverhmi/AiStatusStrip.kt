package com.example.driverhmi

import androidx.compose.foundation.background
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxWidth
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

// 2026-10-06新增：AI 狀態列與決策紀錄的畫面元件。
// 設計原則（第二輪駕駛審查）：駕駛掃一眼就懂，所以只放「來源、幾秒、資料從哪來」四個小標籤，
// 不放閉眼比例、模型分數那種工程數字。

/** 一個「標題＋值」的小膠囊 */
@Composable
private fun StatusChip(label: String, value: String, valueColor: Color = Color(0xFFD9E2EF)) {
    Row(
        modifier = Modifier
            .clip(RoundedCornerShape(10.dp))
            .background(Color(0xFF17243A))
            .padding(horizontal = 12.dp, vertical = 6.dp),
        verticalAlignment = Alignment.CenterVertically
    ) {
        Text(text = label, color = Color(0xFF8291A7), fontSize = 12.sp)
        Spacer(modifier = Modifier.width(6.dp))
        Text(text = value, color = valueColor, fontSize = 13.sp, fontWeight = FontWeight.Bold)
    }
}

/**
 * AI 狀態列：回覆來源、最近回覆耗時、休息站資料來源、雲端最後確認。
 * 這一排就是 Hybrid「離線核心、連網增強」的證據：斷網時來源會變橘（本地）、資料來源會變「內建清單」。
 */
@OptIn(ExperimentalLayoutApi::class)
@Composable
fun AiStatusStrip(
    source: String,
    lastReplyMs: Long?,
    poiLabel: String,
    cloudCheckLabel: String,
    modifier: Modifier = Modifier
) {
    val (sourceText, sourceColor) = sourceLabel(source)
    FlowRow(
        modifier = modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.spacedBy(8.dp),
        verticalArrangement = Arrangement.spacedBy(6.dp)
    ) {
        StatusChip("回覆來源", sourceText, sourceColor)
        StatusChip("最近回覆", replyLatencyLabel(lastReplyMs))
        StatusChip("休息站資料", poiLabel)
        StatusChip("雲端確認", cloudCheckLabel)
    }
}

private fun kindColor(kind: DecisionKind): Color = when (kind) {
    DecisionKind.URGENT -> Color(0xFFFF5A5F)
    DecisionKind.NORMAL -> Color(0xFFFFB020)
    DecisionKind.CLOUD -> Color(0xFF62A8FF)
    DecisionKind.LOCAL -> Color(0xFFFFA64D)
    DecisionKind.INFO -> Color(0xFF8291A7)
}

/** 決策紀錄：最新的在最上面，最多 DECISION_LOG_MAX 筆 */
@Composable
fun DecisionLogPanel(entries: List<DecisionEntry>, modifier: Modifier = Modifier) {
    Column(modifier = modifier) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            Text(text = "◉", color = Color(0xFF62A8FF), fontSize = 16.sp)
            Spacer(modifier = Modifier.width(8.dp))
            Text(text = "決策紀錄", color = Color(0xFF62A8FF), fontSize = 17.sp, fontWeight = FontWeight.Bold)
        }
        Spacer(modifier = Modifier.padding(top = 6.dp))  // 2026-10-18改：10→6，省高度
        if (entries.isEmpty()) {
            Text(text = "尚無事件，系統監測中", color = Color(0xFF8291A7), fontSize = 14.sp)
        }
        entries.forEach { entry ->
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(vertical = 2.dp),
                verticalAlignment = Alignment.Top
            ) {
                Spacer(
                    modifier = Modifier
                        .padding(top = 6.dp)
                        .size(8.dp)
                        .clip(CircleShape)
                        .background(kindColor(entry.kind))
                )
                Spacer(modifier = Modifier.width(8.dp))
                Text(text = entry.time, color = Color(0xFF8291A7), fontSize = 12.sp, modifier = Modifier.padding(top = 2.dp))
                Spacer(modifier = Modifier.width(8.dp))
                Text(text = entry.text, color = Color.White, fontSize = 13.sp, fontWeight = FontWeight.Medium)
            }
        }
    }
}
