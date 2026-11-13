package com.example.driverhmi

import okhttp3.OkHttpClient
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

    // 2026-10-03修改（導航）：不再寫死在程式裡。
    // 值來自 BuildConfig.BRAIN2_BASE_URL，由 secrets-gradle-plugin 在編譯時從 local.properties 的
    // BRAIN2_BASE_URL 讀入；沒設定就退回 local.defaults.properties 的 http://10.0.2.2:5001/（模擬器）。
    // 真平板只要改 local.properties 的 IP 再重新編譯，不用動程式碼。
    // normalizeBaseUrl：Retrofit 的網址一定要以 / 結尾，使用者漏打會直接崩潰，所以這裡補上
    val BASE_URL: String = normalizeBaseUrl(BuildConfig.BRAIN2_BASE_URL)


    val api: ApiService by lazy {

        // 2026-10-02新增：/status 一秒輪詢一次，連不到時要快點失敗（3 秒）而不是卡 10 秒以上；/respond 可能等雲端回答，給 30 秒
        val okHttpClient = OkHttpClient.Builder()
            .connectTimeout(3, TimeUnit.SECONDS)
            .readTimeout(3, TimeUnit.SECONDS)
            .addInterceptor { chain ->
                val seconds = if (chain.request().url.encodedPath.endsWith("/respond")) 150 else 3
                chain.withReadTimeout(seconds, TimeUnit.SECONDS).proceed(chain.request())
            }
            .build()

        Retrofit.Builder()

            // FastAPI 的基本網址
            .baseUrl(BASE_URL)

            // 套用上面設定好逾時的 OkHttp
            .client(okHttpClient)

            // 把 JSON 自動轉成 Kotlin StatusResponse
            .addConverterFactory(
                GsonConverterFactory.create()
            )

            .build()

            // 建立 ApiService
            .create(ApiService::class.java)
    }
}


// 2026-10-03新增（導航）：整理 BASE_URL。放在 object 外面的純函式，JUnit 才測得到（不需要初始化 Retrofit）。
// 去掉前後空白；空字串退回模擬器預設；沒有結尾斜線就補上（Retrofit 的硬性要求）
fun normalizeBaseUrl(raw: String): String {
    val trimmed = raw.trim()
    if (trimmed.isEmpty()) return DEFAULT_BASE_URL
    return if (trimmed.endsWith("/")) trimmed else "$trimmed/"
}

// 模擬器眼中的開發機；與 local.defaults.properties 的預設值一致
const val DEFAULT_BASE_URL = "http://10.0.2.2:5001/"
