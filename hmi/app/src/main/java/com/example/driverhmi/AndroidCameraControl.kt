package com.example.driverhmi

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.ImageFormat
import android.graphics.Matrix
import android.graphics.Rect
import android.graphics.YuvImage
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
            .setTargetResolution(android.util.Size(640, 480))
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
                if (now - lastFrame >= 66) {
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

/** Account for plane row/pixel strides instead of assuming contiguous YUV buffers. */
private fun cameraJpeg(image: ImageProxy): ByteArray {
    val w = image.width
    val h = image.height
    val nv21 = ByteArray(w * h * 3 / 2)
    val y = image.planes[0]
    val u = image.planes[1]
    val v = image.planes[2]
    val yb = y.buffer.duplicate(); val ub = u.buffer.duplicate(); val vb = v.buffer.duplicate()
    val y0 = yb.position(); val u0 = ub.position(); val v0 = vb.position()
    for (row in 0 until h) for (col in 0 until w) {
        nv21[row * w + col] = yb.get(y0 + row * y.rowStride + col * y.pixelStride)
    }
    var offset = w * h
    for (row in 0 until h / 2) for (col in 0 until w / 2) {
        nv21[offset++] = vb.get(v0 + row * v.rowStride + col * v.pixelStride)
        nv21[offset++] = ub.get(u0 + row * u.rowStride + col * u.pixelStride)
    }
    val raw = ByteArrayOutputStream()
    check(YuvImage(nv21, ImageFormat.NV21, w, h, null).compressToJpeg(Rect(0, 0, w, h), 80, raw))
    val rotation = image.imageInfo.rotationDegrees
    if (rotation == 0) return raw.toByteArray()
    val bitmap = requireNotNull(BitmapFactory.decodeByteArray(raw.toByteArray(), 0, raw.size()))
    val rotated = Bitmap.createBitmap(bitmap, 0, 0, w, h, Matrix().apply { postRotate(rotation.toFloat()) }, true)
    return try {
        ByteArrayOutputStream().use { out ->
            check(rotated.compress(Bitmap.CompressFormat.JPEG, 80, out)); out.toByteArray()
        }
    } finally {
        if (rotated !== bitmap) rotated.recycle()
        bitmap.recycle()
    }
}
