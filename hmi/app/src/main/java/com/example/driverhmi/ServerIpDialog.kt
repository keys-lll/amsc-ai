package com.example.driverhmi

import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.OutlinedTextField
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp

/**
 * 介面設定後端伺服器 IP 的對話框。
 * 支援輸入純 IP（自動補 http:// 與 :5001）、IP:埠號，或完整 http(s):// 網址。
 */
@Composable
fun ServerIpDialog(
    currentUrl: String,
    defaultUrl: String,
    onDismiss: () -> Unit,
    onConfirm: (String) -> String?,
    onReset: () -> Unit
) {
    var input by remember(currentUrl) { mutableStateOf(formatBaseUrlShort(currentUrl)) }
    var errorText by remember { mutableStateOf<String?>(null) }

    val previewUrl = remember(input) { parseBackendUrl(input) }
    val previewCameraUrl = remember(previewUrl) { previewUrl?.let { deriveCameraEndpoint(it) } }

    AlertDialog(
        onDismissRequest = onDismiss,
        title = { Text("設定後端伺服器 IP") },
        text = {
            Column(
                modifier = Modifier.fillMaxWidth(),
                verticalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                Text(
                    text = "輸入 RK3588 / 判斷端 IP（例如 192.168.1.50，未填埠號預設 5001；相機影像自動使用 5002）",
                    fontSize = 13.sp
                )
                OutlinedTextField(
                    value = input,
                    onValueChange = {
                        input = it
                        errorText = null
                    },
                    modifier = Modifier.fillMaxWidth(),
                    label = { Text("伺服器 IP 或網址") },
                    placeholder = { Text("192.168.1.50 或 192.168.1.50:5001") },
                    singleLine = true,
                    isError = errorText != null,
                    supportingText = errorText?.let { msg -> { Text(msg) } }
                )
                if (previewUrl != null) {
                    Text(
                        text = "判斷端：$previewUrl",
                        fontSize = 12.sp,
                        color = Color(0xFF34D399)
                    )
                    if (previewCameraUrl != null) {
                        Text(
                            text = "相機端：$previewCameraUrl",
                            fontSize = 12.sp,
                            color = Color(0xFF62A8FF)
                        )
                    }
                }
                Text(
                    text = "編譯預設：${formatBaseUrlShort(defaultUrl)}",
                    fontSize = 12.sp,
                    color = Color(0xFF8291A7)
                )
            }
        },
        confirmButton = {
            Button(
                onClick = {
                    val saved = onConfirm(input)
                    if (saved == null) {
                        errorText = "IP 或網址格式不正確，請重新輸入"
                    }
                }
            ) {
                Text("套用")
            }
        },
        dismissButton = {
            Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                TextButton(onClick = onReset) {
                    Text("重設預設")
                }
                TextButton(onClick = onDismiss) {
                    Text("取消")
                }
            }
        }
    )
}
