package com.example.driverhmi

import android.content.Context
import com.google.gson.Gson
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.currentCoroutineContext
import kotlinx.coroutines.ensureActive
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.withContext
import okhttp3.HttpUrl.Companion.toHttpUrlOrNull
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import java.io.IOException
import java.util.concurrent.TimeUnit
import retrofit2.Retrofit
import retrofit2.converter.gson.GsonConverterFactory
import retrofit2.http.Body
import retrofit2.http.GET
import retrofit2.http.POST


// ========================================
// FastAPI 回傳的 JSON 資料格式
// ========================================

// 2026-10-02修正（T1 審查）：所有欄位都要有預設值，Kotlin 才會產生無參數建構子，
// Gson 才會套用預設值；少一個就全部失效（Gson 改用 Unsafe 配置物件，缺漏欄位會變 null，
// 即使型別是非空也會在使用時 NPE）
data class StatusResponse(

    // 是否有警告
    val has_alert: Boolean = false,

    // AI 顯示訊息
    val message: String = "",

    // 優先程度
    val priority: String = "none",

    // 資料來源
    val source: String = "",

    // 建議內容
    val reference: String = "",

    // 後端透過 Open-Meteo 取得的即時天氣，例如「晴朗，氣溫約29度」
    val weather: String? = null,

    // morning / afternoon / night
    val time_period: String? = null,

    // true 代表背景 AI 還在產生較完整的結果
    val enhancing: Boolean = false,

    // ---- 2026-10-02新增（設計文件§4.2、§2.2、A-3）----
    // 為什麼每個都給預設值：舊後端沒回這些欄位時，Gson 會留下預設值，App 不會崩潰

    // 警示 episode 編號；HMI 用「編號變了且 priority==urgent」判斷要不要唸警示
    val episode_id: Int = 0,

    // 目前訊號類型：drowsiness / yawning / inattention，沒警示時為空字串
    val signal_type: String = "",

    // 視覺端模型信心（0~1），舊版視覺端不帶時為 0
    val confidence: Double = 0.0,

    // 疲勞指數（0~100），舊版視覺端不帶時為 0
    val fatigue_index: Int = 0,

    // 雲端 AI 此刻是否連得到（狀態列顯示用）
    val cloud_available: Boolean = false,

    // 本地 Ollama 此刻是否活著
    val local_llm_available: Boolean = false,

    // 視覺端（大腦①）最後回報距今秒數；從未回報時後端給 JSON null，所以必須是 Double?
    val brain1_last_seen_sec: Double? = null,

    // 最近一次雲端探測時間（ISO 8601），尚未探測為空字串
    val last_cloud_check_at: String = "",

    // 2026-10-03新增（下載即用，審查 M-2）：true＝判斷端地圖查詢斷路器開著、目前用離線種子資料回答；舊後端沒有時為 false
    val poi_fallback_active: Boolean = false,
    // 2026-10-06新增：休息站資料來源（google／overpass／fallback），AI 狀態列顯示用；舊判斷端沒回就是空字串
    val poi_provider: String = "",

    // 2026-10-04新增：視覺端「儀表準備好了沒」。開車前 60 秒或從未算出趨勢時為 false（儀表顯示灰色「計算中」）；
    // 預設 true：舊判斷端沒這欄時照常顯示，行為不變
    val gauge_ready: Boolean = true
)


// ========================================
// 駕駛對話 API 的資料格式
// ========================================

data class RespondRequest(
    val reply: String,
    val lat: Double? = null,
    val lon: Double? = null
)

// 2026-10-02修正（T1 審查）：同 StatusResponse，全部參數都要有預設值，Gson 才會套用
data class RespondResponse(
    val message: String = "",
    val alert_sound: Boolean = false,
    val conversation_over: Boolean = true,

    // ---- 2026-10-02新增（設計文件§4.2）：意圖分類結果，舊後端沒有時用預設值 ----
    // 駕駛回話被判斷成的意圖
    val intent: String = "",

    // 意圖判斷的信心（0~1）
    val intent_confidence: Double = 0.0,

    // 意圖是誰判斷的：local／cloud／safety／local+safety／cloud+safety／nav_rule／ack_rule／template／extended
    val intent_source: String = "",

    // ---- 2026-10-03新增（下載即用，契約對照補漏）：語音辨識錯字糾正後的句子；沒有改動時後端給 JSON null ----
    val intent_normalized: String? = null,

    // ---- 2026-10-03新增（導航）：後端導航指令；沒有導航意圖或舊後端時為 null ----
    val navigation: NavigationInfo? = null,

    // ---- 2026-10-06新增（對話卡片）：這句回覆是誰生的：cloud／local／template（判斷端早就回了，之前沒接） ----
    val source: String = ""
)

// 2026-10-03新增（導航）：/respond 回應裡的 navigation 物件。
// action：propose（提議，等駕駛確認）／start（開始導航）／cancel（取消）／ask_destination（追問去哪）。
// 為什麼全部給預設值：同上，Gson 缺欄位會塞 null 並繞過建構子，預設值才會生效
data class NavigationInfo(
    val action: String = "",
    val destination: NavDestination? = null
)

// 2026-10-03新增（導航）：目的地。六個欄位後端永遠會帶，但沒有的值是 JSON null，所以都必須可為空
data class NavDestination(
    val name: String? = null,
    val lat: Double? = null,
    val lon: Double? = null,
    // 只有地名沒有座標時，交給 Google 地圖自己搜尋用的文字
    val query: String? = null,
    val distance_m: Int? = null,
    val poi_type: String? = null
)

// 2026-10-02新增（設計文件§4.2）：回報駕駛位置 POST /location 的請求內容
data class LocationRequest(
    val lat: Double,
    val lon: Double
)

// 2026-10-02新增：/location 的回應 {"ok": true}；給預設值避免欄位缺漏時出問題
data class OkResponse(
    val ok: Boolean = false
)


// ========================================
// 定義 API
// ========================================

interface ApiService {

    // GET http://IP:5001/status
    @GET("status")
    suspend fun getStatus(): StatusResponse

    // 將駕駛輸入的文字送到 AI 對話端點
    @POST("respond")
    suspend fun respond(@Body request: RespondRequest): RespondResponse

    // 2026-10-02新增（設計文件§4.2）：每 10 秒回報位置，大腦②用它查天氣與附近休息站
    @POST("location")
    suspend fun reportLocation(@Body request: LocationRequest): OkResponse
}


// ========================================
// 建立 Retrofit
// ========================================

object ApiClient {

    private const val PREFS_NAME = "driver_hmi_prefs"
    private const val KEY_BASE_URL = "brain2_base_url"
    private const val KEY_SPEECH_RATE = "tts_speech_rate"

    // 編譯時預設網址：來自 local.properties 的 BRAIN2_BASE_URL（沒設定就退回 local.defaults.properties 的模擬器位址）
    val defaultBaseUrl: String = normalizeBaseUrl(BuildConfig.BRAIN2_BASE_URL)

    // 2026-10-02新增：/status 一秒輪詢一次，連不到時要快點失敗（3 秒）而不是卡 10 秒以上；/respond（含串流）可能等本地 AI 回答，給 150 秒
    private val okHttpClient: OkHttpClient by lazy {
        OkHttpClient.Builder()
            .connectTimeout(3, TimeUnit.SECONDS)
            .readTimeout(3, TimeUnit.SECONDS)
            .addInterceptor { chain ->
                val path = chain.request().url.encodedPath
                val seconds = when {
                    path.endsWith("/respond") || path.endsWith("/respond/stream") -> 150
                    path.endsWith("/asr") -> 20
                    else -> 3
                }
                chain.withReadTimeout(seconds, TimeUnit.SECONDS).proceed(chain.request())
            }
            .build()
    }

    private val gson = Gson()

    @Volatile
    private var currentBaseUrl: String = defaultBaseUrl

    private val _baseUrlFlow = MutableStateFlow(defaultBaseUrl)
    val baseUrlFlow: StateFlow<String> = _baseUrlFlow.asStateFlow()

    @Volatile
    private var currentApi: ApiService? = null

    val BASE_URL: String
        get() = currentBaseUrl

    val api: ApiService
        get() = currentApi ?: synchronized(this) {
            currentApi ?: createApiService(currentBaseUrl).also { currentApi = it }
        }

    /** App 啟動時載入先前於介面儲存的伺服器 IP；若無則使用編譯預設值。 */
    fun init(context: Context) {
        val prefs = context.applicationContext.getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val saved = prefs.getString(KEY_BASE_URL, null)
        val resolved = saved?.let { parseBackendUrl(it) } ?: defaultBaseUrl
        applyBaseUrl(resolved)
    }

    /**
     * 驗證、儲存並即時套用新的後端 IP／網址。
     * 成功回傳正規化後的網址；格式無效回傳 null（不變更現有設定）。
     */
    fun updateBaseUrl(context: Context, rawInput: String): String? {
        val parsed = parseBackendUrl(rawInput) ?: return null
        context.applicationContext
            .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit()
            .putString(KEY_BASE_URL, parsed)
            .apply()
        applyBaseUrl(parsed)
        return parsed
    }

    /** 清除介面自訂 IP，還原成編譯預設值。 */
    fun resetBaseUrl(context: Context): String {
        context.applicationContext
            .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit()
            .remove(KEY_BASE_URL)
            .apply()
        applyBaseUrl(defaultBaseUrl)
        return defaultBaseUrl
    }

    /** 讀取儲存的 TTS 語速倍率（預設 1.4x，避免朗讀落後串流輸出）。 */
    fun loadSpeechRate(context: Context): Float {
        val saved = context.applicationContext
            .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .getFloat(KEY_SPEECH_RATE, DEFAULT_SPEECH_RATE)
        return saved.coerceIn(0.8f, 2.2f)
    }

    /** 儲存 TTS 語速倍率。 */
    fun saveSpeechRate(context: Context, rate: Float): Float {
        val clamped = rate.coerceIn(0.8f, 2.2f)
        context.applicationContext
            .getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
            .edit()
            .putFloat(KEY_SPEECH_RATE, clamped)
            .apply()
        return clamped
    }

    private fun applyBaseUrl(url: String) {
        synchronized(this) {
            if (currentBaseUrl != url || currentApi == null) {
                currentBaseUrl = url
                currentApi = createApiService(url)
                _baseUrlFlow.value = url
            }
        }
    }

    private fun createApiService(baseUrl: String): ApiService =
        Retrofit.Builder()
            .baseUrl(baseUrl)
            .client(okHttpClient)
            .addConverterFactory(GsonConverterFactory.create())
            .build()
            .create(ApiService::class.java)

    /**
     * 串流呼叫 POST /respond/stream：每收到一段文字立刻透過 onDelta 回呼，最後回傳完整 RespondResponse。
     * 若後端為舊版（回 404），自動退回既有的 POST /respond。
     */
    suspend fun streamRespond(
        request: RespondRequest,
        onDelta: suspend (String) -> Unit
    ): RespondResponse {
        val url = "${BASE_URL}respond/stream"
        val jsonBody = gson.toJson(request).toRequestBody("application/json; charset=utf-8".toMediaType())
        val httpRequest = Request.Builder()
            .url(url)
            .post(jsonBody)
            .header("Accept", "application/x-ndjson")
            .build()

        var fallbackToLegacy = false
        val streamedResult = withContext(Dispatchers.IO) {
            val call = okHttpClient.newCall(httpRequest)
            try {
                call.execute().use { response ->
                    if (response.code == 404) {
                        fallbackToLegacy = true
                        return@withContext null
                    }
                    if (!response.isSuccessful) {
                        throw IOException("HTTP ${response.code}")
                    }
                    val body = response.body ?: throw IOException("Empty stream body")
                    val accumulated = StringBuilder()
                    var doneResponse: RespondResponse? = null
                    body.byteStream().bufferedReader(Charsets.UTF_8).use { reader ->
                        while (true) {
                            currentCoroutineContext().ensureActive()
                            val line = reader.readLine() ?: break
                            when (val event = parseRespondStreamLine(line, gson)) {
                                is RespondStreamEvent.Delta -> {
                                    accumulated.append(event.text)
                                    onDelta(event.text)
                                }
                                is RespondStreamEvent.Done -> {
                                    doneResponse = event.response
                                    break
                                }
                                null -> Unit
                            }
                        }
                    }
                    doneResponse ?: if (accumulated.isNotEmpty()) {
                        RespondResponse(
                            message = accumulated.toString().trim(),
                            alert_sound = false,
                            conversation_over = false,
                            intent = "question",
                            source = "local"
                        )
                    } else {
                        throw IOException("Stream ended without response")
                    }
                }
            } catch (e: kotlinx.coroutines.CancellationException) {
                call.cancel()
                throw e
            }
        }
        return if (fallbackToLegacy) {
            api.respond(request)
        } else {
            streamedResult ?: throw IOException("Empty response")
        }
    }

    /**
     * 將錄製的 16kHz 單聲道 WAV 送到開發板 POST /asr（由 RK3588 NPU SenseVoice 辨識），回傳辨識文字。
     */
    suspend fun transcribeAudio(wavBytes: ByteArray): String {
        val url = "${BASE_URL}asr"
        val body = wavBytes.toRequestBody("audio/wav".toMediaType())
        val httpRequest = Request.Builder()
            .url(url)
            .post(body)
            .build()
        return withContext(Dispatchers.IO) {
            val call = okHttpClient.newCall(httpRequest)
            try {
                call.execute().use { response ->
                    if (!response.isSuccessful) {
                        throw IOException("ASR HTTP ${response.code}")
                    }
                    val raw = response.body?.string().orEmpty()
                    val obj = com.google.gson.JsonParser.parseString(raw).asJsonObject
                    obj.get("text")?.asString?.trim().orEmpty()
                }
            } catch (e: kotlinx.coroutines.CancellationException) {
                call.cancel()
                throw e
            }
        }
    }
}


// 2026-10-03新增（導航）：整理 BASE_URL。放在 object 外面的純函式，JUnit 才測得到（不需要初始化 Retrofit）。
// 去掉前後空白；空字串退回模擬器預設；沒有結尾斜線就補上（Retrofit 的硬性要求）
fun normalizeBaseUrl(raw: String): String {
    val trimmed = raw.trim()
    if (trimmed.isEmpty()) return DEFAULT_BASE_URL
    return if (trimmed.endsWith("/")) trimmed else "$trimmed/"
}

/**
 * 解析使用者在介面輸入的 IP 或網址：
 * - "192.168.1.50" -> "http://192.168.1.50:5001/"
 * - "192.168.1.50:8080" -> "http://192.168.1.50:8080/"
 * - "http://192.168.1.50:5001" -> "http://192.168.1.50:5001/"
 * - 格式無效或空白 -> null
 */
fun parseBackendUrl(raw: String, defaultPort: Int = DEFAULT_BRAIN2_PORT): String? {
    val trimmed = raw.trim()
    if (trimmed.isEmpty() || trimmed.any { it.isWhitespace() }) return null

    val hasHttpScheme = trimmed.startsWith("http://", ignoreCase = true) ||
        trimmed.startsWith("https://", ignoreCase = true)

    val candidate = if (hasHttpScheme) {
        trimmed
    } else {
        if (trimmed.contains("://")) return null
        val slashIndex = trimmed.indexOf('/')
        val authority = if (slashIndex >= 0) trimmed.substring(0, slashIndex) else trimmed
        val pathPart = if (slashIndex >= 0) trimmed.substring(slashIndex) else ""
        if (authority.isEmpty()) return null

        val hasPort = if (authority.startsWith("[")) {
            val closing = authority.indexOf(']')
            closing >= 0 && closing + 1 < authority.length && authority[closing + 1] == ':'
        } else {
            authority.contains(':')
        }
        val authorityWithPort = if (hasPort) authority else "$authority:$defaultPort"
        "http://$authorityWithPort$pathPart"
    }

    val httpUrl = candidate.toHttpUrlOrNull() ?: return null
    if (httpUrl.scheme != "http" && httpUrl.scheme != "https") return null
    if (httpUrl.host.isBlank()) return null

    val cleaned = httpUrl.newBuilder()
        .query(null)
        .fragment(null)
        .build()
        .toString()
    return normalizeBaseUrl(cleaned)
}

/** 依目前判斷端網址推導相機接收端點（同主機、預設埠 5002）。 */
fun deriveCameraEndpoint(baseUrl: String, cameraPort: Int = DEFAULT_CAMERA_PORT): String? {
    val httpUrl = baseUrl.toHttpUrlOrNull() ?: return null
    return httpUrl.newBuilder()
        .port(cameraPort)
        .encodedPath("/camera/frame")
        .query(null)
        .fragment(null)
        .build()
        .toString()
}

/** 簡短顯示在頂部連線列的 IP／主機字串（例如 192.168.1.50:5001）。 */
fun formatBaseUrlShort(baseUrl: String): String {
    val trimmed = baseUrl.trim().removeSuffix("/")
    return if (trimmed.startsWith("http://", ignoreCase = true)) {
        trimmed.substring("http://".length)
    } else {
        trimmed
    }
}

// 模擬器眼中的開發機；與 local.defaults.properties 的預設值一致
const val DEFAULT_BASE_URL = "http://10.0.2.2:5001/"
const val DEFAULT_BRAIN2_PORT = 5001
const val DEFAULT_CAMERA_PORT = 5002
const val DEFAULT_SPEECH_RATE = 1.4f
val SPEECH_RATE_PRESETS = listOf(1.0f, 1.25f, 1.4f, 1.6f, 1.8f)

/** 點擊語速按鈕時循環切換下一個預設語速。 */
fun nextSpeechRate(current: Float): Float {
    val idx = SPEECH_RATE_PRESETS.indexOfFirst { kotlin.math.abs(it - current) < 0.05f }
    return if (idx < 0) DEFAULT_SPEECH_RATE else SPEECH_RATE_PRESETS[(idx + 1) % SPEECH_RATE_PRESETS.size]
}

fun formatSpeechRate(rate: Float): String {
    val rounded = kotlin.math.round(rate * 100f) / 100f
    return if (rounded * 10f == kotlin.math.floor(rounded * 10f)) {
        String.format(java.util.Locale.US, "%.1fx", rounded)
    } else {
        String.format(java.util.Locale.US, "%.2fx", rounded)
    }
}
