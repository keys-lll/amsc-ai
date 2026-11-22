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
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import java.io.ByteArrayOutputStream
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

/** Capture only while the activity is visible. One frame upload at a time, no backlog. */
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
        val client = OkHttpClient.Builder().connectTimeout(2, TimeUnit.SECONDS)
            .readTimeout(2, TimeUnit.SECONDS).writeTimeout(2, TimeUnit.SECONDS)
            .callTimeout(3, TimeUnit.SECONDS).build()
        // Camera receiver runs next to brain1, on the same host as brain2 by default.
        val endpoint = baseUrl.toHttpUrl().newBuilder()
            .port(DEFAULT_CAMERA_PORT).encodedPath("/camera/frame").query(null).build()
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
                    val jpeg = cameraJpeg(image)
                    val request = Request.Builder().url(endpoint)
                        .post(jpeg.toRequestBody("image/jpeg".toMediaType())).build()
                    client.newCall(request).execute().use { response ->
                        report(if (response.isSuccessful) "相機傳送中" else "影像連線錯誤 ${response.code}")
                    }
                }
            } catch (_: Exception) { report("影像連線中斷") }
            finally { image.close() }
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
            client.dispatcher.cancelAll()
            executor.shutdownNow()
            client.connectionPool.evictAll()
        }
    }
    Button(modifier = modifier, onClick = {
        if (enabled) { enabled = false; state = "相機已停止" }
        else if (ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED) {
            enabled = true
        } else permission.launch(Manifest.permission.CAMERA)
    }) { Text(if (enabled) "$state · 停止" else "$state · 開啟") }
}

private const val CAMERA_MAX_DIM = 320
private const val CAMERA_JPEG_QUALITY = 45
private const val CAMERA_MIN_INTERVAL_MS = 100L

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
