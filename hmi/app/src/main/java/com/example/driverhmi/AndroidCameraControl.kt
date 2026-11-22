package com.example.driverhmi

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.Matrix
import android.os.SystemClock
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.ImageProxy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.compose.material3.Button
import androidx.compose.material3.Text
import androidx.compose.runtime.*
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import okhttp3.HttpUrl.Companion.toHttpUrl
import java.io.ByteArrayOutputStream
import java.net.DatagramPacket
import java.net.DatagramSocket
import java.net.InetAddress
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean
import java.util.concurrent.atomic.AtomicInteger

private const val CAMERA_MAX_DIM = 320
private const val CAMERA_JPEG_QUALITY = 45
private const val CAMERA_MIN_INTERVAL_MS = 125L // ~8 FPS over UDP: matches board throughput without saturating hotspot
private const val UDP_CHUNK_PAYLOAD = 1200      // MTU-safe payload size (avoids Wi-Fi hotspot fragmentation)
private const val UDP_HEADER_SIZE = 12          // "AMSC"(4) + frameId(4) + chunkIdx(2) + totalChunks(2)

/** Capture only while the activity is visible. Streams compressed JPEG over MTU-safe chunked UDP. */
@Composable
fun AndroidCameraControl(modifier: Modifier = Modifier) {
    val context = LocalContext.current
    val owner = LocalLifecycleOwner.current
    val baseUrl by ApiClient.baseUrlFlow.collectAsState()
    var enabled by remember { mutableStateOf(false) }
    var state by remember { mutableStateOf("相機未啟用") }
    val permission = rememberLauncherForActivityResult(ActivityResultContracts.RequestPermission()) { granted ->
        enabled = granted
        state = if (granted) "相機啟動中" else "未授權相機"
    }
    DisposableEffect(enabled, owner, baseUrl) {
        if (!enabled) return@DisposableEffect onDispose { }
        val executor = Executors.newSingleThreadExecutor()
        val targetHost = baseUrl.toHttpUrl().host
        val socket = DatagramSocket()
        var targetAddr: InetAddress? = null
        val frameSeq = AtomicInteger(0)
        val analysis = ImageAnalysis.Builder()
            .setTargetResolution(android.util.Size(CAMERA_MAX_DIM, 240))
            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST).build()
        val disposed = AtomicBoolean(false)
        var provider: ProcessCameraProvider? = null
        var lastFrame = 0L
        fun report(text: String) {
            ContextCompat.getMainExecutor(context).execute { if (!disposed.get()) state = text }
        }
        analysis.setAnalyzer(executor) { image ->
            try {
                val now = SystemClock.elapsedRealtime()
                if (now - lastFrame >= CAMERA_MIN_INTERVAL_MS) {
                    lastFrame = now
                    val addr = targetAddr ?: InetAddress.getByName(targetHost).also { targetAddr = it }
                    val jpeg = cameraJpeg(image)
                    val fid = frameSeq.incrementAndGet()
                    sendUdpJpeg(socket, addr, DEFAULT_CAMERA_PORT, fid, jpeg)
                    report("相機傳送中 (UDP)")
                }
            } catch (_: Exception) {
                targetAddr = null
                report("影像連線中斷")
            } finally {
                image.close()
            }
        }
        val future = ProcessCameraProvider.getInstance(context)
        future.addListener({
            if (!disposed.get()) {
                try {
                    val cameraProvider = future.get()
                    provider = cameraProvider
                    if (!cameraProvider.hasCamera(CameraSelector.DEFAULT_FRONT_CAMERA)) {
                        report("找不到前鏡頭")
                    } else {
                        cameraProvider.bindToLifecycle(owner, CameraSelector.DEFAULT_FRONT_CAMERA, analysis)
                        report("等待影像連線")
                    }
                } catch (_: Exception) { report("相機啟動失敗") }
            }
        }, ContextCompat.getMainExecutor(context))
        onDispose {
            disposed.set(true)
            analysis.clearAnalyzer()
            provider?.unbind(analysis)
            try { socket.close() } catch (_: Exception) { }
            executor.shutdownNow()
        }
    }
    Button(modifier = modifier, onClick = {
        if (enabled) { enabled = false; state = "相機已停止" }
        else if (ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            enabled = true
        } else permission.launch(Manifest.permission.CAMERA)
    }) { Text(if (enabled) "$state · 停止" else "$state · 開啟") }
}

private fun sendUdpJpeg(
    socket: DatagramSocket,
    address: InetAddress,
    port: Int,
    frameId: Int,
    jpeg: ByteArray
) {
    val totalChunks = (jpeg.size + UDP_CHUNK_PAYLOAD - 1) / UDP_CHUNK_PAYLOAD
    if (totalChunks <= 0 || totalChunks > 128) return
    val packetBuf = ByteArray(UDP_HEADER_SIZE + UDP_CHUNK_PAYLOAD)
    val header = ByteBuffer.wrap(packetBuf, 0, UDP_HEADER_SIZE).order(ByteOrder.BIG_ENDIAN)
    for (chunkIdx in 0 until totalChunks) {
        val offset = chunkIdx * UDP_CHUNK_PAYLOAD
        val len = minOf(UDP_CHUNK_PAYLOAD, jpeg.size - offset)
        header.clear()
        header.put('A'.code.toByte())
        header.put('M'.code.toByte())
        header.put('S'.code.toByte())
        header.put('C'.code.toByte())
        header.putInt(frameId)
        header.putShort(chunkIdx.toShort())
        header.putShort(totalChunks.toShort())
        System.arraycopy(jpeg, offset, packetBuf, UDP_HEADER_SIZE, len)
        socket.send(DatagramPacket(packetBuf, UDP_HEADER_SIZE + len, address, port))
    }
}

/** Fast single-pass native conversion + downscale + JPEG compression for low-latency Wi-Fi streaming. */
private fun cameraJpeg(image: ImageProxy): ByteArray {
    val src = image.toBitmap()
    val w = src.width
    val h = src.height
    val maxSide = maxOf(w, h)
    val scale = if (maxSide > CAMERA_MAX_DIM) CAMERA_MAX_DIM.toFloat() / maxSide else 1f
    val rotation = image.imageInfo.rotationDegrees
    val processed = if (rotation != 0 || scale < 1f) {
        val matrix = Matrix().apply {
            if (scale < 1f) postScale(scale, scale)
            if (rotation != 0) postRotate(rotation.toFloat())
        }
        Bitmap.createBitmap(src, 0, 0, w, h, matrix, true)
    } else {
        src
    }
    return try {
        ByteArrayOutputStream(8192).use { out ->
            check(processed.compress(Bitmap.CompressFormat.JPEG, CAMERA_JPEG_QUALITY, out))
            out.toByteArray()
        }
    } finally {
        if (processed !== src) processed.recycle()
        src.recycle()
    }
}
