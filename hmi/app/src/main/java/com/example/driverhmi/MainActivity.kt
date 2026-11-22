package com.example.driverhmi

import androidx.compose.foundation.verticalScroll
import androidx.compose.foundation.rememberScrollState

import android.Manifest
import android.content.ActivityNotFoundException
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.location.Location
import android.location.LocationManager
import android.media.AudioManager
import android.media.ToneGenerator
import android.net.ConnectivityManager
import android.net.Network
import android.net.Uri
import android.os.Bundle
import android.os.Handler
import android.os.Looper
import android.os.SystemClock
import android.view.WindowManager
import android.speech.RecognitionListener
import android.speech.RecognizerIntent
import android.speech.SpeechRecognizer
import android.speech.tts.TextToSpeech
import android.speech.tts.UtteranceProgressListener
import android.widget.Toast
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.layout.*
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.*
import androidx.compose.runtime.*
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.draw.clipToBounds
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.geometry.Size
import androidx.compose.ui.graphics.Brush
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import androidx.compose.foundation.Image
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.res.painterResource
import androidx.core.content.ContextCompat
import androidx.core.location.LocationManagerCompat
import androidx.core.os.CancellationSignal
import com.google.android.gms.maps.CameraUpdateFactory
import com.google.android.gms.maps.model.CameraPosition
import com.google.android.gms.maps.model.LatLng
import com.google.android.gms.maps.model.LatLngBounds
import com.google.maps.android.compose.GoogleMap
import com.google.maps.android.compose.MapProperties
import com.google.maps.android.compose.MapUiSettings
import com.google.maps.android.compose.Marker
import com.google.maps.android.compose.MarkerState
import com.google.maps.android.compose.Polyline
import com.google.maps.android.compose.rememberCameraPositionState
import kotlin.math.cos
import kotlin.math.sin
import kotlinx.coroutines.launch
import java.util.Locale


class MainActivity : ComponentActivity() {

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)

        // 2026-10-03新增（必修2）：App 在前景時螢幕不自動熄滅。
        // 為什麼：車機是被動監看的儀表，駕駛不會碰螢幕；平板閒置逾時熄屏後，警示畫面與輪詢結果就看不到了。
        // 用 window flag 而不用 WAKE_LOCK：不需額外權限，且 Activity 離開前景時系統自動還原，不會耗電
        window.addFlags(WindowManager.LayoutParams.FLAG_KEEP_SCREEN_ON)

        // 載入介面先前儲存的後端伺服器 IP（若無則維持編譯預設值）
        ApiClient.init(applicationContext)

        setContent {
            androidx.compose.foundation.layout.Box {
                CockpitLayout()
                AndroidCameraControl(androidx.compose.ui.Modifier.align(androidx.compose.ui.Alignment.TopEnd))
            }

        }
    }
}

@Composable
fun CockpitLayout() {
    var status by remember {
        mutableStateOf<StatusResponse?>(null)
    }

    var connectionError by remember {
        mutableStateOf(false)
    }

    var conversationInput by remember {
        mutableStateOf("")
    }

    var conversationReply by remember {
        mutableStateOf("")
    }

    var conversationHint by remember {
        mutableStateOf("輸入訊息與駕駛安全助理對話")
    }

    var conversationError by remember {
        mutableStateOf(false)
    }

    var isSendingMessage by remember {
        mutableStateOf(false)
    }

    var isListening by remember {
        mutableStateOf(false)
    }

    var isVoiceConversationActive by remember {
        mutableStateOf(false)
    }

    // 2026-10-02新增（設計文件§3.1、§5）：「判定：…」那一行，顯示後端 /respond 回傳的意圖欄位
    var conversationIntentLine by remember {
        mutableStateOf("")
    }

    // 2026-10-06新增（對話卡片改版）：駕駛剛說／打的那句（畫面顯示「你：…」）與這句回覆是誰生的（cloud／local／template／rule）
    var conversationHeard by remember {
        mutableStateOf("")
    }
    // 2026-10-18新增（使用者指定：像影片那樣，你說的與小安說的都留在卡片裡）：
    // 最近幾句對話（最多 CHAT_LOG_MAX 行），固定高度顯示在對話卡片，不會擠到上面的 AI 建議／決策紀錄
    var chatLog by remember {
        mutableStateOf(listOf<ChatLine>())
    }
    var conversationSource by remember {
        mutableStateOf("")
    }
    // 2026-10-06新增：回覆本身是不是錯誤（只有「連不上判斷端」才是）。
    // 之前用 conversationError 一起判，語音辨識失敗的提示也會把上一句正常回覆染成紅色
    var conversationReplyError by remember {
        mutableStateOf(false)
    }

    // 2026-10-06新增（喚醒詞「小安」）：待命聆聽開關（駕駛可從對話卡片關掉）與「待命辨識正在跑」的畫面旗標
    var standbyEnabled by remember {
        mutableStateOf(true)
    }
    var standbyListening by remember {
        mutableStateOf(false)
    }

    // 2026-10-06新增（第二輪比較：決策紀錄＋AI 狀態列）：車機自己記最近幾筆「系統做了什麼決定」，
    // 以及最近一句回覆花幾秒。prevStatusForLog 是上一筆 /status，拿來比較「有沒有新事件」
    var decisionLog by remember {
        mutableStateOf(listOf<DecisionEntry>())
    }
    var lastReplyMs by remember {
        mutableStateOf<Long?>(null)
    }
    var prevStatusForLog by remember {
        mutableStateOf<StatusResponse?>(null)
    }

    // 2026-10-02新增（設計文件§3.1）：非 Compose 狀態的執行期物件（TTS 目前 utteranceId、進行中的 /respond Job…）
    // 為什麼不用 mutableStateOf：這些值不需要觸發重組，而且 TTS 的 binder 執行緒會讀它
    val voiceRuntime = remember { VoiceRuntime() }
    // 為什麼用 holder：TTS／STT 的 callback 在更早的 effect 裡註冊，但 dispatch 要等 send 定義後才存在；
    // 透過 holder 在每次組合時更新成最新版，callback 永遠呼叫得到
    val dispatchHolder = remember { DispatchHolder() }
    val heardHolder = remember { HeardHolder() }
    // 2026-10-02新增（設計文件§3.1）：語音對話的純狀態機，HMI 不再自己管對話狀態
    // 2026-10-03修改（下載即用）：來源提示開關來自 local.properties 的 SPEAK_SOURCE_CUE（預設 false，見 local.defaults.properties）
    val voiceFlow = remember {
        VoiceFlow(sourceCueEnabled = parseBooleanFlag(BuildConfig.SPEAK_SOURCE_CUE))
    }
    val mainHandler = remember { Handler(Looper.getMainLooper()) }

    // 2026-10-03新增（導航）：目前導航中的目的地名稱；null = 沒在導航（「取消導航」按鈕只在非 null 時顯示）
    // 2026-10-06新增（重錄影片）：判斷端提議／開始導航時，中控地圖先畫路線預覽（OSRM）
    var routePreview by remember {
        mutableStateOf<RoutePreview?>(null)
    }
    var routeDestination by remember {
        mutableStateOf<NavDestination?>(null)
    }
    var navigatingTo by remember {
        mutableStateOf<String?>(null)
    }

    var textToSpeech by remember {
        mutableStateOf<TextToSpeech?>(null)
    }

    var isTextToSpeechReady by remember {
        mutableStateOf(false)
    }

    var ttsSpeechRate by remember {
        mutableStateOf(DEFAULT_SPEECH_RATE)
    }

    var currentLatitude by remember {
        mutableStateOf<Double?>(null)
    }

    // 2026-10-06新增（畫面內導航）：車頭方向（度，北=0）；系統定位有給才用，沒有就 null（鏡頭朝北）
    var currentBearing by remember {
        mutableStateOf<Float?>(null)
    }
    var currentLongitude by remember {
        mutableStateOf<Double?>(null)
    }

    var locationStatus by remember {
        mutableStateOf("尚未取得位置")
    }

    var isLocating by remember {
        mutableStateOf(false)
    }

    // 2026-10-02新增（設計文件§4.1）：HMI 自身的網路狀態（連線面板「網路」燈）
    var networkOnline by remember {
        mutableStateOf(true)
    }

    // 2026-10-02新增（設計文件§7）：雲端切換的一次性提示，3 秒後自動清空
    var cloudBanner by remember {
        mutableStateOf<String?>(null)
    }

    val context = LocalContext.current
    val coroutineScope = rememberCoroutineScope()

    // 2026-10-02新增（設計文件§4.1）：監聽系統預設網路。
    // 為什麼用 callback 而不是輪詢：系統在網路變化的瞬間就通知，面板燈號反應最即時；
    // 一定要在 onDispose 取消註冊，否則畫面銷毀後 callback 還在，會洩漏。
    DisposableEffect(context) {
        val connectivityManager =
            context.getSystemService(Context.CONNECTIVITY_SERVICE) as ConnectivityManager
        val callback = object : ConnectivityManager.NetworkCallback() {
            override fun onAvailable(network: Network) {
                networkOnline = true
            }

            override fun onLost(network: Network) {
                networkOnline = false
            }
        }
        // 先用目前狀態初始化，避免啟動時沒有網路卻還顯示綠燈
        networkOnline = connectivityManager.activeNetwork != null
        connectivityManager.registerDefaultNetworkCallback(callback)

        onDispose {
            connectivityManager.unregisterNetworkCallback(callback)
        }
    }
    val locationManager = remember(context) {
        context.getSystemService(Context.LOCATION_SERVICE) as LocationManager
    }
    var locationCancellationSignal by remember {
        mutableStateOf<CancellationSignal?>(null)
    }
    val speechRecognizer = remember(context) {
        SpeechRecognizer.createSpeechRecognizer(context)
    }
    val npuRecorder = remember { NpuAudioRecorder() }
    // 2026-10-06修改（模擬器實測）：「偏好離線」改成可切換的旗標。
    // 原本一律 PREFER_OFFLINE=true，以為沒有離線包會自動退回線上，實測不會——沒有離線中文包的裝置
    // 直接回錯誤 13（語言包不可用）就結束了。所以第一次用離線，失敗就把旗標關掉、改線上再聽一次
    var sttPreferOffline by remember {
        mutableStateOf(true)
    }
    fun buildSpeechIntent(preferOffline: Boolean): Intent =
        Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH).apply {
            putExtra(
                RecognizerIntent.EXTRA_LANGUAGE_MODEL,
                RecognizerIntent.LANGUAGE_MODEL_FREE_FORM
            )
            putExtra(RecognizerIntent.EXTRA_LANGUAGE, "zh-TW")
            putExtra(RecognizerIntent.EXTRA_LANGUAGE_PREFERENCE, "zh-TW")
            putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, false)
            putExtra(RecognizerIntent.EXTRA_MAX_RESULTS, 3)
            // 有離線中文語言包就用本機辨識（斷網也能聽、延遲低）；沒有的裝置會在 onError 收到 12/13 後改線上重試
            putExtra(RecognizerIntent.EXTRA_PREFER_OFFLINE, preferOffline)
        }

    // 2026-10-06新增（喚醒詞「小安」）：待命聆聽。
    // 比喻：智慧音箱平常也在聽，但只認關鍵字；這裡在狀態機待機（Idle）時讓辨識器一直跑，
    // 聽到「小安」才餵 WakeWord 事件，其他話全部丟掉、不送判斷端。
    // 為什麼不另開一個辨識器：Android 一個 App 同時只能有一個 SpeechRecognizer 在聽，所以共用、用 standbyActive 分辨
    fun stopStandbyListening() {
        voiceRuntime.standbyRestart?.let { mainHandler.removeCallbacks(it) }
        voiceRuntime.standbyRestart = null
        if (voiceRuntime.standbyActive) {
            voiceRuntime.standbyActive = false
            standbyListening = false
            // cancel 不會回 callback（跟 stopListening 不同），所以不用擔心之後跑進 onError
            speechRecognizer.cancel()
        }
    }

    fun startStandbyListening() {
        if (!standbyEnabled || voiceFlow.phase != Phase.Idle) return
        if (voiceRuntime.standbyActive) return
        if (ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) return
        if (!SpeechRecognizer.isRecognitionAvailable(context)) return
        try {
            voiceRuntime.standbyActive = true
            standbyListening = true
            voiceRuntime.sttStartedAt = SystemClock.elapsedRealtime()  // 2026-10-18新增
            speechRecognizer.startListening(buildSpeechIntent(sttPreferOffline))
        } catch (e: Exception) {
            voiceRuntime.standbyActive = false
            standbyListening = false
        }
    }

    // 待命辨識一次只聽幾秒就會結束（沒聲音→錯誤 6／7），要自己排程再聽；錯誤種類不同，間隔不同（見 onError）
    fun scheduleStandbyRestart(delayMs: Long) {
        voiceRuntime.standbyRestart?.let { mainHandler.removeCallbacks(it) }
        val task = Runnable {
            voiceRuntime.standbyRestart = null
            startStandbyListening()
        }
        voiceRuntime.standbyRestart = task
        mainHandler.postDelayed(task, delayMs)
    }

    // 使用 RK3588 NPU（SenseVoice RKNN）進行本地離線語音辨識，不依賴 Google SpeechRecognizer
    fun startFormalListening() {
        if (ContextCompat.checkSelfPermission(context, Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            isListening = false
            conversationHint = "需要麥克風權限才能使用語音輸入"
            conversationError = true
            mainHandler.post { dispatchHolder.fn(VoiceEvent.SttUnavailable) }
            return
        }
        voiceRuntime.asrJob?.cancel()
        val episodeAtListen = voiceFlow.currentEpisode
        conversationHint = "正在聆聽（NPU 語音），請開始說話…"
        conversationError = false
        isListening = true
        voiceRuntime.asrJob = coroutineScope.launch {
            try {
                val wav = withContext(Dispatchers.IO) { npuRecorder.recordWavBlocking() }
                isListening = false
                if (voiceFlow.currentEpisode != episodeAtListen) return@launch
                if (wav == null) {
                    conversationHint = "沒有聽到語音，請再試一次"
                    conversationError = true
                    dispatchHolder.fn(VoiceEvent.HeardNothing)
                    return@launch
                }
                conversationHint = "RK3588 NPU 語音辨識中…"
                val text = ApiClient.transcribeAudio(wav)
                if (voiceFlow.currentEpisode != episodeAtListen) return@launch
                if (text.isNotBlank()) {
                    conversationHint = "語音輸入：$text"
                    conversationError = false
                    heardHolder.fn(text, SaidHow.VOICE)
                } else {
                    conversationHint = "沒有辨識到內容，請再試一次"
                    conversationError = true
                    dispatchHolder.fn(VoiceEvent.HeardNothing)
                }
            } catch (e: CancellationException) {
                isListening = false
                throw e
            } catch (e: Exception) {
                isListening = false
                if (voiceFlow.currentEpisode == episodeAtListen) {
                    conversationHint = "NPU 語音辨識失敗，請確認開發板連線或改用文字輸入"
                    conversationError = true
                    dispatchHolder.fn(VoiceEvent.SttUnavailable)
                }
            }
        }
    }

    // 2026-10-06新增：正式聽之前先把待命辨識停掉（同一個辨識器不能兩邊用）。
    // 剛 cancel 完馬上 startListening 有些裝置會回錯誤 5（ERROR_CLIENT），所以待命剛停時隔 250 ms 再開
    val beginListening = {
        val wasStandby = voiceRuntime.standbyActive
        stopStandbyListening()
        if (wasStandby) {
            mainHandler.postDelayed({ startFormalListening() }, 250)
        } else {
            startFormalListening()
        }
    }

    // 2026-10-02修改（設計文件§3.2）：點🎤時才需要的麥克風權限；允許後直接開始手動聆聽，拒絕就提示
    val microphonePermissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestPermission()
    ) { granted ->
        if (granted) {
            dispatchHolder.fn(VoiceEvent.ManualStart)
        } else {
            conversationHint = "需要麥克風權限才能使用語音輸入"
            conversationError = true
        }
    }

    // 2026-10-02新增（設計文件§3.2、§5）：App 一開啟就一次問完位置＋麥克風權限，
    // 為什麼：警示是自動觸發的，不能等到要聽的那一刻才跳權限視窗
    val startupPermissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestMultiplePermissions()
    ) { /* 結果不用處理：位置迴圈每 10 秒會重新檢查權限，🎤 也會再檢查 */ }

    LaunchedEffect(context) {
        ttsSpeechRate = ApiClient.loadSpeechRate(context)
    }

    LaunchedEffect(textToSpeech, isTextToSpeechReady, ttsSpeechRate) {
        if (isTextToSpeechReady) {
            textToSpeech?.setSpeechRate(ttsSpeechRate)
        }
    }

    DisposableEffect(context) {
        lateinit var engine: TextToSpeech
        engine = TextToSpeech(context) { status ->
            if (status == TextToSpeech.SUCCESS) {
                val languageResult = engine.setLanguage(Locale.TAIWAN)
                val ready = languageResult != TextToSpeech.LANG_MISSING_DATA &&
                        languageResult != TextToSpeech.LANG_NOT_SUPPORTED
                if (ready) {
                    engine.setSpeechRate(ttsSpeechRate)
                }
                isTextToSpeechReady = ready
            } else {
                isTextToSpeechReady = false
            }
        }

        // 2026-10-02修改（設計文件§3.1，T3 審查）：SpeakDone 只由「最近一次開始唸的 utterance」的 onDone 發出。
        // 為什麼：Stop 會中斷舊 utterance，它的 callback 晚到時 id 對不上，必須忽略，
        // 否則舊流程的「唸完」會被當成新流程的「唸完」，狀態機就錯位。
        engine.setOnUtteranceProgressListener(
            object : UtteranceProgressListener() {
                override fun onStart(utteranceId: String?) {
                    mainHandler.post {
                        if (utteranceId != null && (utteranceId == voiceRuntime.currentUtteranceId || utteranceId.startsWith("stream-"))) {
                            conversationHint = "AI 正在語音回覆…"
                        }
                    }
                }

                override fun onDone(utteranceId: String?) {
                    finishUtterance(utteranceId, failed = false)
                }

                @Deprecated("Deprecated in Java")
                override fun onError(utteranceId: String?) {
                    finishUtterance(utteranceId, failed = true)
                }

                override fun onError(utteranceId: String?, errorCode: Int) {
                    finishUtterance(utteranceId, failed = true)
                }

                // 唸完或唸失敗都要往下走（失敗不能讓流程卡住）；binder 執行緒 → 切到主執行緒再碰狀態
                private fun finishUtterance(utteranceId: String?, failed: Boolean) {
                    mainHandler.post {
                        if (utteranceId != null && utteranceId.startsWith("stream-")) {
                            voiceRuntime.completedStreamUtterances.add(utteranceId)
                        }
                        // 2026-10-03新增（必修3）：「好，我查一下」唸完只需清掉旗標，絕不能當成流程的 SpeakDone
                        // （它的 id 本來就不等於 currentUtteranceId，下面的判斷也會擋掉；這裡明確處理讓意圖清楚）
                        if (utteranceId != null && utteranceId == voiceRuntime.ackUtteranceId) {
                            voiceRuntime.ackUtteranceId = null
                            return@post
                        }
                        if (utteranceId != null && utteranceId == voiceRuntime.currentUtteranceId) {
                            voiceRuntime.currentUtteranceId = null
                            if (failed) conversationHint = "AI 語音播放失敗"
                            dispatchHolder.fn(VoiceEvent.SpeakDone)
                        }
                    }
                }
            }
        )

        textToSpeech = engine

        onDispose {
            voiceRuntime.currentUtteranceId = null
            engine.stop()
            engine.shutdown()
            textToSpeech = null
            isTextToSpeechReady = false
        }
    }

    // 2026-10-02新增（設計文件§4.2、§5）：「取得一次位置」與「更新 UI」拆成兩段。
    // 這段只負責向系統要位置；結果用 callback 交給呼叫者（手動按鈕與每 10 秒迴圈共用）。
    // 回傳 CancellationSignal 讓呼叫者可以取消；無法取得時用 onProblem 回報原因並回傳 null。
    fun requestSingleLocation(
        onLocation: (Location?) -> Unit,
        onProblem: (String) -> Unit
    ): CancellationSignal? {
        val hasFineLocation = ContextCompat.checkSelfPermission(
            context,
            Manifest.permission.ACCESS_FINE_LOCATION
        ) == PackageManager.PERMISSION_GRANTED
        val hasCoarseLocation = ContextCompat.checkSelfPermission(
            context,
            Manifest.permission.ACCESS_COARSE_LOCATION
        ) == PackageManager.PERMISSION_GRANTED

        if (!hasFineLocation && !hasCoarseLocation) {
            onProblem("需要位置權限")
            return null
        }

        val provider = when {
            hasFineLocation && locationManager.isProviderEnabled(
                LocationManager.GPS_PROVIDER
            ) -> LocationManager.GPS_PROVIDER

            locationManager.isProviderEnabled(
                LocationManager.NETWORK_PROVIDER
            ) -> LocationManager.NETWORK_PROVIDER

            else -> null
        }
        if (provider == null) {
            onProblem("請先開啟裝置定位功能")
            return null
        }

        val cancellationSignal = CancellationSignal()
        return try {
            LocationManagerCompat.getCurrentLocation(
                locationManager,
                provider,
                cancellationSignal,
                ContextCompat.getMainExecutor(context)
            ) { location ->
                // 2026-10-06修改（模擬器實測）：單次定位回 null 不要直接放棄——
                // 模擬器／室內常常「現在抓不到新的一筆」但系統手上還有最近一次位置，拿它來用（UI 會標「最近位置」）
                onLocation(location ?: lastKnownLocation(locationManager))
            }
            cancellationSignal
        } catch (e: SecurityException) {
            onProblem("沒有位置權限")
            null
        }
    }

    // 把取得的位置寫進 UI 狀態（GPS 燈由 currentLatitude != null 推導）
    fun applyLocationToUi(location: Location?) {
        isLocating = false
        if (location == null) {
            locationStatus = "暫時無法取得位置"
        } else {
            currentLatitude = location.latitude
            currentLongitude = location.longitude
            currentBearing = if (location.hasBearing()) location.bearing else null
            locationStatus = String.format(
                Locale.TAIWAN,
                "已定位 %.4f, %.4f",
                location.latitude,
                location.longitude
            )
        }
    }

    // 手動「更新位置」按鈕：行為與改動前相同，只是改成呼叫上面兩個拆出來的函式
    val fetchCurrentLocation = {
        locationCancellationSignal?.cancel()
        locationStatus = "正在取得位置…"
        isLocating = true
        locationCancellationSignal = requestSingleLocation(
            onLocation = { location -> applyLocationToUi(location) },
            onProblem = { message ->
                locationStatus = message
                isLocating = false
            }
        )
    }

    val locationPermissionLauncher = rememberLauncherForActivityResult(
        contract = ActivityResultContracts.RequestMultiplePermissions()
    ) { permissions ->
        val granted = permissions[Manifest.permission.ACCESS_FINE_LOCATION] == true ||
                permissions[Manifest.permission.ACCESS_COARSE_LOCATION] == true
        if (granted) {
            fetchCurrentLocation()
        } else {
            locationStatus = "未允許位置權限"
            isLocating = false
        }
    }

    // 2026-10-02修改（設計文件§3.1）：辨識結果只是「事件」，餵給狀態機；
    // 拿掉原本 isVoiceConversationActive 的自動續聽（HMI 不自己管對話狀態）
    DisposableEffect(speechRecognizer) {
        speechRecognizer.setRecognitionListener(object : RecognitionListener {
            // 2026-10-06新增：待命辨識的 callback 不碰畫面提示（駕駛不該看到「正在聆聽」一直閃）
            override fun onReadyForSpeech(params: Bundle?) {
                if (voiceRuntime.standbyActive) return
                conversationHint = "正在聆聽，請開始說話…"
            }

            override fun onBeginningOfSpeech() {
                if (voiceRuntime.standbyActive) return
                conversationHint = "辨識中…"
            }

            override fun onRmsChanged(rmsdB: Float) = Unit
            override fun onBufferReceived(buffer: ByteArray?) = Unit

            override fun onEndOfSpeech() {
                if (voiceRuntime.standbyActive) return
                isListening = false
                conversationHint = "正在整理辨識結果…"
            }

            override fun onError(error: Int) {
                // 2026-10-18新增（模擬器實測）：離線模式下 0.6 秒內就報錯（通常是 7），幾乎一定是「沒有離線中文語言包」
                // （真的沒聲音至少要等好幾秒才會回 6/7）。把它跟 12/13 一樣當成「改線上再聽」的訊號
                val failedTooFast = sttPreferOffline &&
                    (SystemClock.elapsedRealtime() - voiceRuntime.sttStartedAt) < STT_QUICK_FAIL_MS
                // 2026-10-06新增（喚醒詞）：待命辨識出錯 → 自己安排再聽，不驚動狀態機也不碰畫面。
                // 6 沒聲音／7 沒辨識出內容：立刻再聽；8 忙碌：等 1 秒；9 沒權限：關掉待命；
                // 離線語言包缺（12/13）：改線上再聽；其他（斷網、伺服器錯）：5 秒後再試，不要狂打
                if (voiceRuntime.standbyActive) {
                    voiceRuntime.standbyActive = false
                    standbyListening = false
                    when {
                        error == SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> standbyEnabled = false
                        shouldRetrySpeechOnline(error, sttPreferOffline) || failedTooFast -> {
                            sttPreferOffline = false
                            scheduleStandbyRestart(300)
                        }
                        isSttUnavailableError(error) -> scheduleStandbyRestart(5000)
                        error == SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> scheduleStandbyRestart(1000)
                        else -> scheduleStandbyRestart(300)
                    }
                    return
                }
                isListening = false
                conversationError = true
                // 2026-10-06新增：離線辨識因「沒有語言包」失敗 → 改線上辨識再聽一次（只重試這一次）
                if (shouldRetrySpeechOnline(error, sttPreferOffline) || failedTooFast) {
                    sttPreferOffline = false
                    conversationHint = "此裝置沒有離線中文語音包，改用線上辨識…"
                    mainHandler.post { beginListening() }
                    return
                }
                if (isSttUnavailableError(error)) {
                    // 2026-10-03新增（必修1）：辨識服務不能用（斷網、伺服器錯…）→ 不重問，退回文字輸入框。
                    // 打字送出走 onSendMessage → ManualSend → 同一條 /respond 流程，回覆照樣被唸
                    conversationHint = speechRecognitionErrorMessage(error) + "，請改用下方文字框輸入後按「送出」"
                    dispatchHolder.fn(VoiceEvent.SttUnavailable)
                } else {
                    conversationHint = speechRecognitionErrorMessage(error)
                    // 沒聽到／沒辨識出內容＝「沒聽到」，由狀態機決定要重問還是結束（重問期間文字框仍可打字送出）
                    dispatchHolder.fn(VoiceEvent.HeardNothing)
                }
            }

            override fun onResults(results: Bundle?) {
                val alternatives = results?.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION).orEmpty()
                // 2026-10-06新增（喚醒詞）：待命辨識只找「小安」。幾個候選句都看，只要有一句叫到就算；
                // 沒叫到就當沒聽見、馬上再聽
                if (voiceRuntime.standbyActive) {
                    voiceRuntime.standbyActive = false
                    standbyListening = false
                    val wake = alternatives.firstNotNullOfOrNull { parseWakeWord(it) }
                    if (wake != null) {
                        conversationHeard = if (wake.command.isBlank()) WAKE_WORD else "$WAKE_WORD，${wake.command}"
                        conversationHint = if (wake.command.isBlank()) "聽到「小安」" else "聽到「小安」，正在處理指令…"
                        conversationError = false
                        heardHolder.fn(wake.command, SaidHow.WAKE)
                    }
                    // 沒叫到、或叫到但狀態機沒接（極少見的競態）→ 都要回到待命，否則麥克風就死了
                    if (voiceFlow.phase == Phase.Idle) scheduleStandbyRestart(200)
                    return
                }
                isListening = false
                val recognizedText = alternatives.firstOrNull()

                if (recognizedText.isNullOrBlank()) {
                    conversationHint = "沒有辨識到語音，請再試一次"
                    conversationError = true
                    dispatchHolder.fn(VoiceEvent.HeardNothing)
                } else {
                    conversationInput = recognizedText
                    conversationHint = "已辨識，正在傳送給 AI…"
                    conversationError = false
                    heardHolder.fn(recognizedText, SaidHow.VOICE)
                }
            }

            override fun onPartialResults(partialResults: Bundle?) = Unit
            override fun onEvent(eventType: Int, params: Bundle?) = Unit
        })

        onDispose {
            locationCancellationSignal?.cancel()
            voiceRuntime.locationSignal?.cancel()
            voiceRuntime.sendJob?.cancel()
            speechRecognizer.cancel()
            speechRecognizer.destroy()
        }
    }

    // API 沒有 speed，先使用模擬值
    var speed by remember {
        mutableIntStateOf(100)
    }

    // API 目前沒有電量欄位，先使用模擬值
    val batteryLevel = 78

    // 2026-10-02新增（設計文件§3.2、§5）：首次進入 App 就請求位置與麥克風權限（只 launch 一次）
    LaunchedEffect(Unit) {
        startupPermissionLauncher.launch(
            arrayOf(
                Manifest.permission.ACCESS_FINE_LOCATION,
                Manifest.permission.ACCESS_COARSE_LOCATION,
                Manifest.permission.RECORD_AUDIO
            )
        )
    }

    // 2026-10-02新增（設計文件§4.2、§5）：每 10 秒取一次位置、更新畫面並 POST /location 給大腦②。
    // 沒權限時 requestSingleLocation 會回報問題然後下一輪再試；POST 失敗一律吞掉（位置只是輔助資料，不能影響主流程）
    LaunchedEffect(Unit) {
        val loopScope = this
        while (true) {
            voiceRuntime.locationSignal = requestSingleLocation(
                onLocation = { location ->
                    applyLocationToUi(location)
                    if (location != null) {
                        loopScope.launch {
                            try {
                                ApiClient.api.reportLocation(
                                    LocationRequest(location.latitude, location.longitude)
                                )
                            } catch (e: CancellationException) {
                                throw e
                            } catch (e: Exception) {
                                // 吞掉：下一個 10 秒會再送
                            }
                        }
                    }
                },
                onProblem = { message ->
                    if (currentLatitude == null) locationStatus = message
                }
            )
            // 2026-10-06改：畫面內導航時 3 秒更新一次（鏡頭跟車、轉彎提示才跟得上），平常 10 秒
            delay(if (navigatingTo != null) 3_000 else 10_000)
        }
    }

    LaunchedEffect(Unit) {
        var consecutiveErrors = 0
        while (true) {
            var latest: StatusResponse? = null
            try {
                val fresh = ApiClient.api.getStatus()
                latest = fresh
                status = fresh
                consecutiveErrors = 0
                connectionError = false
                // 2026-10-06新增：只有「新事件／警示句換來源／警示解除」才記一行，每秒的重複輪詢不記
                statusEntry(prevStatusForLog, fresh, nowClock())?.let { decisionLog = appendEntry(decisionLog, it) }
                prevStatusForLog = fresh
            } catch (e: Exception) {
                consecutiveErrors += 1
                // 容忍熱點偶發單次掉包：連續失敗 3 次（約 1.2 秒）才切連線異常，避免儀表閃成「未偵測」
                if (consecutiveErrors >= 3) {
                    connectionError = true
                }
            }
            // 2026-10-02新增（設計文件§3.1）：每次輪詢都把 Status 餵給狀態機；
            // 它只在「新的 urgent episode」才回傳動作，同一 episode 的重複輪詢會被忽略。
            // 2026-10-02修正（T4 審查）：放在 try 外面，TTS/辨識的例外才不會被誤記成「連線異常」
            if (latest != null) {
                dispatchHolder.fn(
                    VoiceEvent.Status(latest.episode_id, latest.priority, latest.message, latest.source)
                )
            }

            delay(400)
        }
    }

    // 2026-10-02新增（設計文件§7）：雲端狀態翻轉時顯示一次性提示。
    // prevCloud 為 null 代表還沒看過任何值，首次（null→值）不提示，避免一開機就跳訊息。

    // 2026-10-02修改（設計文件§3.1，T3 審查）：/respond 的結果變成事件餵給狀態機，不再直接唸。
    // 為什麼要記 episode：Stop 之後舊 episode 的回覆可能晚到，episode 變了就整個丟掉，不能進狀態機也不能顯示。
    suspend fun sendConversationMessage(reply: String, fromVoice: Boolean) {
        // 語音流程一定要真的送出（否則狀態機會卡在 Sending）；只有手動輸入才用 isSendingMessage 擋連點
        if (reply.isBlank() || (!fromVoice && isSendingMessage)) {
            if (fromVoice) dispatchHolder.fn(VoiceEvent.SendFailed)
            return
        }

        val episodeAtSend = voiceFlow.currentEpisode
        conversationInput = ""
        conversationError = false
        conversationHint = "正在等待 AI 回覆…"
        conversationIntentLine = ""
        isSendingMessage = true

        try {
            val sentAt = System.currentTimeMillis() // 2026-10-06新增：量「送出 → 收到回覆」的秒數給 AI 狀態列
            val streamedText = StringBuilder()
            val speechBuffer = StreamSpeechBuffer()
            var streamedAnyDelta = false
            var streamSpokenAny = false
            var lastStreamUtteranceId: String? = null
            voiceRuntime.completedStreamUtterances.clear()

            fun enqueueStreamSentence(sentence: String): String? {
                val speechText = sentence.toSpeechText()
                val engine = textToSpeech
                if (!isTextToSpeechReady || engine == null || speechText.isBlank()) return null
                voiceRuntime.utteranceCounter += 1
                val id = "stream-${voiceRuntime.utteranceCounter}"
                val queueMode = if (!streamSpokenAny && voiceRuntime.ackUtteranceId == null) {
                    TextToSpeech.QUEUE_FLUSH
                } else {
                    TextToSpeech.QUEUE_ADD
                }
                voiceRuntime.ackUtteranceId = null
                val result = engine.speak(speechText, queueMode, null, id)
                return if (result == TextToSpeech.ERROR) null else id
            }

            val response = ApiClient.streamRespond(
                RespondRequest(
                    reply = reply,
                    lat = currentLatitude,
                    lon = currentLongitude
                )
            ) { delta ->
                withContext(Dispatchers.Main) {
                    if (voiceFlow.currentEpisode != episodeAtSend) return@withContext
                    if (!streamedAnyDelta) {
                        voiceRuntime.ackPending?.let { mainHandler.removeCallbacks(it) }
                        voiceRuntime.ackPending = null
                    }
                    streamedText.append(delta)
                    val partial = streamedText.toString()
                    conversationReply = partial
                    conversationReplyError = false
                    conversationSource = "local"
                    conversationHint = "小安回覆中…"
                    chatLog = updateStreamingChat(chatLog, partial, started = streamedAnyDelta)
                    streamedAnyDelta = true
                    for (sentence in speechBuffer.append(delta)) {
                        enqueueStreamSentence(sentence)?.let { id ->
                            streamSpokenAny = true
                            lastStreamUtteranceId = id
                        }
                    }
                }
            }
            if (voiceFlow.currentEpisode != episodeAtSend) {
                return // 已被新 episode 取代，這則舊回覆作廢
            }
            if (streamedAnyDelta) {
                speechBuffer.flush()?.let { tail ->
                    enqueueStreamSentence(tail)?.let { id ->
                        streamSpokenAny = true
                        lastStreamUtteranceId = id
                    }
                }
                chatLog = updateStreamingChat(chatLog, response.message, started = true)
                voiceRuntime.streamAlreadyHandled = true
                voiceRuntime.streamFinalUtteranceId = lastStreamUtteranceId
            }
            conversationReply = response.message
            conversationReplyError = false
            // 2026-10-06新增：對話卡片的「回覆來源」。導航／安全規則的回覆判斷端不帶 source，
            // 退而用 intent_source（nav_rule／safety／ack_rule…）標出是哪條規則回的，膠囊才不會空白
            conversationSource = response.source.ifBlank { response.intent_source }
            // 2026-10-06新增：這一句的判定結果記進決策紀錄（意圖、信心、誰判的、幾秒）
            val elapsedMs = System.currentTimeMillis() - sentAt
            lastReplyMs = elapsedMs
            decisionLog = appendEntry(
                decisionLog,
                replyEntry(reply, response.intent, response.intent_confidence, response.intent_source, elapsedMs, nowClock())
            )
            navigationEntry(
                response.navigation?.action.orEmpty(),
                response.navigation?.destination?.name,
                nowClock()
            )?.let { decisionLog = appendEntry(decisionLog, it) }
            // 2026-10-06新增：提議或開始導航 → 向 OSRM 要路線畫在中控；取消 → 清掉
            val navAction = response.navigation?.action.orEmpty()
            val navDest = response.navigation?.destination
            if ((navAction == "propose" || navAction == "start") && navDest?.lat != null && navDest.lon != null) {
                routeDestination = navDest
                routePreview = null
                val fromLat = currentLatitude
                val fromLon = currentLongitude
                if (fromLat != null && fromLon != null) {
                    coroutineScope.launch {
                        routePreview = fetchOsrmRoute(fromLat, fromLon, navDest.lat, navDest.lon)
                    }
                }
            } else if (navAction == "cancel") {
                routeDestination = null
                routePreview = null
            }
            conversationIntentLine = buildIntentLine(
                response.intent,
                response.intent_confidence,
                response.intent_source,
                response.intent_normalized
            )
            conversationError = false
            dispatchHolder.fn(
                VoiceEvent.Replied(
                    response.message,
                    response.alert_sound,
                    response.conversation_over,
                    // 2026-10-03新增（導航）：後端的導航指令一起餵給狀態機
                    response.navigation
                )
            )
        } catch (e: CancellationException) {
            throw e // 被 Stop 取消：必須往上丟，否則協程取消會被當成一般錯誤吞掉
        } catch (e: Exception) {
            if (voiceFlow.currentEpisode == episodeAtSend) {
                conversationReply = "目前無法連線到 AI 對話服務"
                conversationReplyError = true
                chatLog = appendChat(chatLog, ChatLine("小安", "目前無法連線到 AI 對話服務", isError = true))  // 2026-10-18新增
                conversationSource = ""
                conversationHint = "請確認後端服務與網路連線"
                conversationError = true
                dispatchHolder.fn(VoiceEvent.SendFailed)
            }
        } finally {
            isSendingMessage = false
        }
    }

    // 2026-10-06改（使用者要求：Google 地圖不要彈出視窗，在我們的畫面內導航）：
    // 不再丟 intent 給 Google 地圖 App；改成「畫面內導航模式」——中控地圖畫 OSRM 路線、鏡頭跟著車、
    // 上方顯示「幾公尺後右轉」、下方顯示剩多遠。比喻：以前是把駕駛交給別人帶路，現在是我們自己當導航員。
    // 回傳是否成功進入導航（目的地沒有座標就不行：OSRM 要座標才能算路線）
    fun launchNavigation(dest: NavDestination): Boolean {
        val toLat = dest.lat
        val toLon = dest.lon
        if (toLat == null || toLon == null) {
            Toast.makeText(context, "目的地沒有座標，無法在畫面內導航", Toast.LENGTH_LONG).show()
            return false
        }
        // 提議階段通常已經畫好同一條路線（含轉彎點），直接沿用；目的地不同才重新要
        val sameDest = routeDestination?.lat == toLat && routeDestination?.lon == toLon
        if (!sameDest || routePreview == null) {
            routeDestination = dest
            routePreview = null
            val fromLat = currentLatitude
            val fromLon = currentLongitude
            if (fromLat != null && fromLon != null) {
                coroutineScope.launch {
                    routePreview = fetchOsrmRoute(fromLat, fromLon, toLat, toLon)
                }
            }
        }
        return true
    }

    // 2026-10-03新增（導航）：清掉導航狀態。由畫面上的「取消導航」按鈕與語音「取消導航」呼叫（後端 cancel 不會呼叫，原因見 VoiceFlow.kt）。
    // 2026-10-06改：導航已在畫面內進行，不再需要把 App 帶回前景
    fun stopNavigationAndReturn() {
        // 2026-10-03修正（審查 Minor）：沒在導航就什麼都不做
        if (navigatingTo == null) return
        navigatingTo = null
        routePreview = null
        routeDestination = null
    }

    // 2026-10-06新增（語音取消導航）：駕駛說「取消導航」時清掉所有導航相關狀態（導航中、路線預覽、提議中的目的地）。
    // 跟 stopNavigationAndReturn 的差別：沒在「導航中」時也要清路線預覽（判斷端提議後畫在地圖上的那條線），
    // 而且是語音觸發、本 App 通常就在前景，不需要再把自己帶回前面
    fun cancelNavigationLocally(): Boolean {
        val hadSomething = navigatingTo != null || routeDestination != null || routePreview != null
        if (navigatingTo != null) {
            stopNavigationAndReturn()
        }
        navigatingTo = null
        routePreview = null
        routeDestination = null
        return hadSomething
    }

    // 2026-10-03新增（必修3）：唸「好，我查一下」。TTS 沒就緒就靜默略過（不能因此卡住流程）；
    // utteranceId 用獨立的 "ack-N"，並記在 ackUtteranceId，不佔用 currentUtteranceId（那個只給狀態機的 SpeakDone 用）
    fun speakAck() {
        val engine = textToSpeech
        if (!isTextToSpeechReady || engine == null) return
        voiceRuntime.utteranceCounter += 1
        val ackId = "ack-${voiceRuntime.utteranceCounter}"
        voiceRuntime.ackUtteranceId = ackId
        val result = engine.speak(ACK_PHRASE, TextToSpeech.QUEUE_ADD, null, ackId)
        if (result == TextToSpeech.ERROR) voiceRuntime.ackUtteranceId = null
    }

    // 2026-10-02新增（設計文件§3.1）：把狀態機吐出的「動作」真正做出來。
    // 所有唸（speak）都只在這裡發生，其他地方不准直接呼叫 TTS。
    fun perform(actions: List<VoiceAction>) {
        for (action in actions) {
            when (action) {
                is VoiceAction.Speak -> {
                    // 2026-10-18新增：要開口了（回覆或新警示），還沒唸出口的「好，我查一下」就不用唸了
                    voiceRuntime.ackPending?.let { mainHandler.removeCallbacks(it) }
                    voiceRuntime.ackPending = null
                    if (voiceRuntime.streamAlreadyHandled) {
                        // 串流回覆已即時更新 chatLog 並分段排進 TTS；這裡只接手等待最後一句唸完再發 SpeakDone
                        voiceRuntime.streamAlreadyHandled = false
                        val finalId = voiceRuntime.streamFinalUtteranceId
                        voiceRuntime.streamFinalUtteranceId = null
                        if (finalId != null && finalId !in voiceRuntime.completedStreamUtterances) {
                            voiceRuntime.currentUtteranceId = finalId
                        } else {
                            voiceRuntime.currentUtteranceId = null
                            mainHandler.post { dispatchHolder.fn(VoiceEvent.SpeakDone) }
                        }
                        continue
                    }
                    // 2026-10-18新增：所有唸出聲的句子都經過這裡，所以在這裡記「小安：…」最不會漏
                    if (action.text.isNotBlank()) chatLog = appendChat(chatLog, ChatLine("小安", action.text))
                    val speechText = action.text.toSpeechText()
                    val engine = textToSpeech
                    if (isTextToSpeechReady && engine != null && speechText.isNotBlank()) {
                        // 每次唸都換新 id，並記為「目前這一句」，callback 才分得出新舊
                        voiceRuntime.utteranceCounter += 1
                        val utteranceId = "voice-${voiceRuntime.utteranceCounter}"
                        voiceRuntime.currentUtteranceId = utteranceId
                        // 2026-10-03新增（必修3）：「好，我查一下」還在唸時，回覆用 QUEUE_ADD 排在後面，
                        // 不用 FLUSH 把它切掉（否則只聽到「好，我…」就被蓋掉＝吃字）。
                        // 警示不受影響：新警示前面一定先有 VoiceAction.Stop（會清掉 ackUtteranceId 與佇列），
                        // 所以警示永遠是 FLUSH，立刻開口、不會排在確認句後面
                        val queueMode = if (voiceRuntime.ackUtteranceId != null) {
                            TextToSpeech.QUEUE_ADD
                        } else {
                            TextToSpeech.QUEUE_FLUSH
                        }
                        voiceRuntime.ackUtteranceId = null
                        val result = engine.speak(
                            speechText,
                            queueMode,
                            null,
                            utteranceId
                        )
                        if (result == TextToSpeech.ERROR) {
                            // 唸不出來也要往下走：下一個主執行緒回合再發 SpeakDone，避免在迴圈裡遞迴
                            voiceRuntime.currentUtteranceId = null
                            conversationHint = "AI 語音播放失敗"
                            mainHandler.post { dispatchHolder.fn(VoiceEvent.SpeakDone) }
                        }
                    } else {
                        // TTS 還沒就緒或沒內容：同樣不能卡住流程
                        voiceRuntime.currentUtteranceId = null
                        conversationHint = "語音播放尚未就緒"
                        mainHandler.post { dispatchHolder.fn(VoiceEvent.SpeakDone) }
                    }
                }

                is VoiceAction.Listen -> beginListening()

                is VoiceAction.Send -> {
                    // 先取消上一個還在飛的請求；Job 存起來，Stop 時才取消得到
                    voiceRuntime.sendJob?.cancel()
                    // 2026-10-03新增（必修3）：送出後唸「好，我查一下」填補等待。
                    // 2026-10-18改（使用者：不要每句都說）：不再「一律立刻唸」，改成排程 ACK_DELAY_MS 後才唸；
                    // 快路徑（導航規則、取消、本地規則，約 0.1 秒）回覆先到會把排程拔掉（見 Speak 動作），駕駛就不會聽到多餘的確認句；
                    // 慢路徑（雲端 3 秒以上）仍會在 0.8 秒時開口，不會面對長時間沉默。
                    // 唸的時候用 QUEUE_ADD：此時在 Sending 階段，佇列通常是空的；萬一有東西在唸也只是排隊，絕不會 FLUSH 掉警示語音
                    voiceRuntime.ackPending?.let { mainHandler.removeCallbacks(it) }
                    val ackTask = Runnable {
                        voiceRuntime.ackPending = null
                        speakAck()
                    }
                    voiceRuntime.ackPending = ackTask
                    mainHandler.postDelayed(ackTask, ACK_DELAY_MS)
                    voiceRuntime.sendJob = coroutineScope.launch {
                        sendConversationMessage(action.reply, fromVoice = true)
                    }
                }

                // 2026-10-06新增：urgent 嗶聲（180 ms）＋ 300 ms 靜音佔位。做法借自隊友版 WarningTone：
                // 靜音佔位用 QUEUE_FLUSH 先排進 TTS，再把它記成 ackUtteranceId，下一個 Speak 就會用 QUEUE_ADD 排在它後面，
                // 嗶聲和語音才不會疊在一起
                is VoiceAction.PlayUrgentTone -> {
                    try {
                        val tone = ToneGenerator(AudioManager.STREAM_ALARM, 100)
                        tone.startTone(ToneGenerator.TONE_PROP_BEEP2, 180)
                        mainHandler.postDelayed({ tone.release() }, 400)
                    } catch (e: Exception) {
                        // 音效失敗不影響流程
                    }
                    val engine = textToSpeech
                    if (isTextToSpeechReady && engine != null) {
                        voiceRuntime.utteranceCounter += 1
                        val gapId = "beep-gap-${voiceRuntime.utteranceCounter}"
                        engine.playSilentUtterance(300, TextToSpeech.QUEUE_FLUSH, gapId)
                        voiceRuntime.ackUtteranceId = gapId
                    }
                }

                is VoiceAction.PlayAlertSound -> {
                    try {
                        val tone = ToneGenerator(AudioManager.STREAM_ALARM, 100)
                        tone.startTone(ToneGenerator.TONE_CDMA_ALERT_CALL_GUARD, 600)
                        // 播完要 release，否則音訊資源會一直佔著
                        mainHandler.postDelayed({ tone.release() }, 800)
                    } catch (e: Exception) {
                        // 音效失敗不影響對話流程
                    }
                }

                // 2026-10-03新增（導航）
                is VoiceAction.StartNavigation -> {
                    if (launchNavigation(action.destination)) {
                        navigatingTo = NavigationHelper.displayName(action.destination)
                    }
                }

                is VoiceAction.Stop -> {
                    // 2026-10-06新增：待命辨識一起停（警示要開口了，麥克風不能還在找「小安」）
                    stopStandbyListening()
                    // 取消進行中的 /respond 與 NPU 錄音辨識
                    npuRecorder.requestStop()
                    voiceRuntime.asrJob?.cancel()
                    voiceRuntime.asrJob = null
                    voiceRuntime.sendJob?.cancel()
                    voiceRuntime.sendJob = null
                    // 讓被打斷的 utterance 之後的 callback 全部對不上 id 而被忽略
                    voiceRuntime.currentUtteranceId = null
                    voiceRuntime.ackUtteranceId = null
                    voiceRuntime.streamAlreadyHandled = false
                    voiceRuntime.streamFinalUtteranceId = null
                    voiceRuntime.completedStreamUtterances.clear()
                    voiceRuntime.ackPending?.let { mainHandler.removeCallbacks(it) }  // 2026-10-18新增
                    voiceRuntime.ackPending = null
                    speechRecognizer.cancel()
                    textToSpeech?.stop()
                    isListening = false
                    isSendingMessage = false
                }
            }
        }
    }

    // 2026-10-02新增（設計文件§3.1）：餵事件 → 執行動作 → 更新 UI 用的旗標。
    // isVoiceConversationActive 現在只反映 voiceFlow.phase != Idle，純顯示用，不再驅動任何流程。
    fun dispatch(event: VoiceEvent) {
        val actions = voiceFlow.handle(event)
        if (event is VoiceEvent.Status && actions.isNotEmpty()) {
            // 新 episode：清掉上一輪的判定行
            conversationIntentLine = ""
            conversationError = false
        }
        perform(actions)
        isVoiceConversationActive = voiceFlow.phase != Phase.Idle
        if (event is VoiceEvent.SpeakDone && voiceFlow.phase == Phase.Idle) {
            conversationHint = "AI 回覆完成"
        }
    }
    SideEffect { dispatchHolder.fn = { event -> dispatch(event) } }

    // 2026-10-06新增：駕駛「說了一句」的統一入口——正式語音辨識、喚醒詞後的指令、文字框送出都走這裡。
    // 先在車機端攔「取消導航」（不等判斷端，斷網也能取消），其他照舊餵狀態機
    fun onDriverSaid(text: String, how: SaidHow) {
        if (text.isNotBlank()) conversationHeard = text
        if (text.isNotBlank()) chatLog = appendChat(chatLog, ChatLine("你", text))  // 2026-10-18新增：記進對話紀錄
        if (text.isNotBlank() && isCancelNavigationCommand(text, navigating = navigatingTo != null || routeDestination != null)) {
            val hadNav = cancelNavigationLocally()
            conversationReply = if (hadNav) CANCEL_NAV_REPLY else "目前沒有進行中的導航"
            conversationReplyError = false
            chatLog = appendChat(chatLog, ChatLine("小安", conversationReply))  // 2026-10-18新增
            conversationSource = "rule"
            conversationIntentLine = "判定：取消導航 ‧ 車機規則"
            conversationHint = "已在車機端處理"
            conversationError = false
            decisionLog = appendEntry(
                decisionLog,
                DecisionEntry(nowClock(), if (hadNav) "語音取消導航，路線已清除" else "語音取消導航（沒有進行中的導航）", DecisionKind.INFO)
            )
            dispatch(VoiceEvent.LocalReply(conversationReply))
            // 也通知判斷端把它那邊「提議中」的目的地清掉（它認得「取消」），回覆不用等也不顯示
            coroutineScope.launch {
                try {
                    ApiClient.api.respond(RespondRequest(reply = text, lat = currentLatitude, lon = currentLongitude))
                } catch (e: Exception) {
                    // 判斷端不在也沒關係：車機端已經取消
                }
            }
            return
        }
        when (how) {
            SaidHow.VOICE -> dispatch(VoiceEvent.Heard(text))
            SaidHow.WAKE -> dispatch(VoiceEvent.WakeWord(text))
            SaidHow.TYPED -> dispatch(VoiceEvent.ManualSend(text))
        }
    }
    SideEffect { heardHolder.fn = { text, how -> onDriverSaid(text, how) } }

    // 2026-10-06新增（喚醒詞）：狀態機待機、沒在送、開關打開 → 稍等一下再開始待命聆聽；一離開待機就停。
    // 為什麼等 400 ms：回覆剛唸完立刻開麥，常會把 TTS 的尾音當成語音
    LaunchedEffect(isVoiceConversationActive, standbyEnabled, isSendingMessage) {
        if (!isVoiceConversationActive && standbyEnabled && !isSendingMessage) {
            delay(400)
            startStandbyListening()
        } else {
            stopStandbyListening()
        }
    }

    val driverStatus = when {
        // 2026-10-06修改（第一輪駕駛審查）：判斷端失聯時不把紅色警示洗掉，保留上一個等級並標明失聯
        connectionError && status?.priority == "urgent" -> "請立即注意（判斷端失聯）"
        connectionError && status?.priority == "normal" -> "需要注意（判斷端失聯）"
        connectionError -> "AI 連線異常"
        status == null -> "資料讀取中"
        // 2026-10-02新增（A-4）：由 priority 推導，不再看 has_alert
        status?.priority == "urgent" -> "請立即注意"
        status?.priority == "normal" -> "需要注意"
        else -> "正常"
    }

    // 2026-10-02新增（設計文件§4.1）：六盞燈每次重組時重新推導
    val hasLocationPermission =
        ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_FINE_LOCATION) ==
                PackageManager.PERMISSION_GRANTED ||
                ContextCompat.checkSelfPermission(context, Manifest.permission.ACCESS_COARSE_LOCATION) ==
                PackageManager.PERMISSION_GRANTED
    val connectionState = deriveConnectionState(
        status = status,
        connectionError = connectionError,
        gpsFix = currentLatitude != null,
        gpsPermission = hasLocationPermission,
        networkOnline = networkOnline
    )

    // 2026-10-06修改：沒有警示時不再寫「目前沒有新的建議」，改成依儀表等級＋夜間／雨天給一句建議
    val currentGaugeState = gaugeState(status, status?.brain1_last_seen_sec, connectionError)
    val aiAdvice = when {
        connectionError -> "目前無法取得 AI 建議"
        status == null -> "正在讀取 AI 資料..."
        !status?.reference.isNullOrBlank() -> status!!.reference
        !status?.message.isNullOrBlank() -> status!!.message
        else -> gaugeAdvice(status?.fatigue_index ?: 0, currentGaugeState, status?.time_period, status?.weather)
    }

    val currentServerUrl by ApiClient.baseUrlFlow.collectAsState()
    var showServerIpDialog by remember {
        mutableStateOf(false)
    }

    // 2026-10-02新增（設計文件§4.1）：最外層改 Column，連線面板置頂橫跨三區
    Column(modifier = Modifier.fillMaxSize()) {
        ConnectionPanel(
            state = connectionState,
            banner = cloudBanner,
            poiFallback = status?.poi_fallback_active == true,
            serverUrl = currentServerUrl,
            onServerUrlClick = { showServerIpDialog = true },
            speechRate = ttsSpeechRate,
            onSpeechRateClick = {
                val next = ApiClient.saveSpeechRate(context, nextSpeechRate(ttsSpeechRate))
                ttsSpeechRate = next
                Toast.makeText(context, "朗讀語速：${formatSpeechRate(next)}", Toast.LENGTH_SHORT).show()
            }
        )

        if (showServerIpDialog) {
            ServerIpDialog(
                currentUrl = currentServerUrl,
                defaultUrl = ApiClient.defaultBaseUrl,
                onDismiss = { showServerIpDialog = false },
                onConfirm = { input ->
                    val saved = ApiClient.updateBaseUrl(context, input)
                    if (saved != null) {
                        showServerIpDialog = false
                        status = null
                        connectionError = false
                        Toast.makeText(
                            context,
                            "已切換伺服器：${formatBaseUrlShort(saved)}",
                            Toast.LENGTH_SHORT
                        ).show()
                    }
                    saved
                },
                onReset = {
                    val reset = ApiClient.resetBaseUrl(context)
                    showServerIpDialog = false
                    status = null
                    connectionError = false
                    Toast.makeText(
                        context,
                        "已重設為預設伺服器：${formatBaseUrlShort(reset)}",
                        Toast.LENGTH_SHORT
                    ).show()
                }
            )
        }

        // 2026-10-06改：「取消導航」按鈕移到中控地圖右下角（CenterConsoleContent），
        // 原本在這裡的整排紅色大按鈕會把駕駛面板往下擠、對話輸入框被切掉（版面已改成不捲動）

        Row(
            modifier = Modifier
                .weight(1f)       // 2026-10-02修正（T2 審查）：面板佔掉頂部後，三區吃掉剩餘高度，不會溢出
                .fillMaxWidth()
                .padding(12.dp),
            horizontalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            // 左側：駕駛主畫面
            Box(
                modifier = Modifier
                    .weight(2f)
                    .fillMaxHeight()
            ) {
                DriverMainScreen(
                    speed = speed,
                    batteryLevel = batteryLevel,
                    driverStatus = driverStatus,
                    aiAdvice = aiAdvice,
                    message = status?.message.orEmpty(),
                    priority = status?.priority.orEmpty(),
                    source = status?.source.orEmpty(),
                    hasAlert = status?.has_alert == true,
                    fatigueIndex = status?.fatigue_index ?: 0,
                    gaugeState = currentGaugeState,
                    conversationInput = conversationInput,
                    conversationReply = conversationReply,
                    conversationIntentLine = conversationIntentLine,
                    conversationHint = conversationHint,
                    conversationError = conversationError,
                    isSendingMessage = isSendingMessage,
                    isListening = isListening,
                    isVoiceConversationActive = isVoiceConversationActive,
                    locationStatus = locationStatus,
                    isLocating = isLocating,
                    conversationHeard = conversationHeard,
                    conversationSource = conversationSource,
                    conversationReplyError = conversationReplyError,
                    chatLog = chatLog,  // 2026-10-18新增
                    standbyEnabled = standbyEnabled,
                    // 2026-10-06改：膠囊看「開關開著且沒在對話」，不看辨識器瞬間狀態（辨識器每幾秒重開一次，跟著顯示會一直閃）
                    standbyListening = standbyEnabled && !isVoiceConversationActive,
                    onStandbyToggle = { standbyEnabled = !standbyEnabled },
                    decisionLog = decisionLog,
                    lastReplyMs = lastReplyMs,
                    poiLabel = poiProviderLabel(status?.poi_provider, status?.poi_fallback_active == true),
                    cloudCheckLabel = cloudCheckLabel(status?.last_cloud_check_at),
                    onConversationInputChange = { conversationInput = it },
                    // 2026-10-02修改（設計文件§3.1）：待機 → ManualStart；進行中 → ManualStop，全部交給狀態機
                    onMicrophoneClick = {
                        if (isListening) {
                            // 正在 NPU 錄音中：再點一次立刻結束錄音並送去辨識
                            npuRecorder.requestStop()
                            conversationHint = "RK3588 NPU 語音辨識中…"
                        } else if (voiceFlow.phase != Phase.Idle) {
                            dispatch(VoiceEvent.ManualStop)
                            conversationHint = "即時語音對話已結束"
                        } else if (
                            ContextCompat.checkSelfPermission(
                                context,
                                Manifest.permission.RECORD_AUDIO
                            ) == PackageManager.PERMISSION_GRANTED
                        ) {
                            dispatch(VoiceEvent.ManualStart)
                        } else {
                            microphonePermissionLauncher.launch(
                                Manifest.permission.RECORD_AUDIO
                            )
                        }
                    },
                    onLocationClick = {
                        val hasFineLocation = ContextCompat.checkSelfPermission(
                            context,
                            Manifest.permission.ACCESS_FINE_LOCATION
                        ) == PackageManager.PERMISSION_GRANTED
                        val hasCoarseLocation = ContextCompat.checkSelfPermission(
                            context,
                            Manifest.permission.ACCESS_COARSE_LOCATION
                        ) == PackageManager.PERMISSION_GRANTED

                        if (hasFineLocation || hasCoarseLocation) {
                            fetchCurrentLocation()
                        } else {
                            locationPermissionLauncher.launch(
                                arrayOf(
                                    Manifest.permission.ACCESS_FINE_LOCATION,
                                    Manifest.permission.ACCESS_COARSE_LOCATION
                                )
                            )
                        }
                    },
                    onSendMessage = {
                        val reply = conversationInput.trim()
                        // 2026-10-02修正（T4）：文字送出也交給狀態機（Idle 才接受），回覆因此會被唸
                        if (reply.isNotEmpty()) {
                            onDriverSaid(reply, SaidHow.TYPED) // 2026-10-06改：先過「取消導航」攔截，再 ManualSend
                        }
                    }
                )
            }

            // 右側：中控與副駕駛畫面
            Column(
                modifier = Modifier
                    .weight(1f)
                    .fillMaxHeight(),
                verticalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                Surface(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth(),
                    color = Color(0xFF151F32),
                    shape = RoundedCornerShape(16.dp)
                ) {
                    CenterConsoleContent(
                        weather = status?.weather.orEmpty(),
                        hasConnectionError = connectionError,
                        // 2026-10-02新增（設計文件§5）：把定位座標傳給真地圖
                        lat = currentLatitude,
                        lon = currentLongitude,
                        route = routePreview,
                        destination = routeDestination,
                        navigating = navigatingTo != null,
                        bearing = currentBearing,
                        onCancelNavigation = { stopNavigationAndReturn() }
                    )
                }

                Surface(
                    modifier = Modifier
                        .weight(1f)
                        .fillMaxWidth(),
                    color = Color(0xFF1D2940),
                    shape = RoundedCornerShape(16.dp)
                ) {
                    PassengerContent(
                        // 2026-10-02新增（§7）：只有 urgent 才紅屏，打哈欠（normal）不觸發
                        isEmergency = status?.priority == "urgent",
                        emergencyMessage = status?.message.orEmpty()
                    )

                }
            }
        }
    }
}

@Composable
fun CenterConsoleContent(
    weather: String,
    hasConnectionError: Boolean,
    // 2026-10-02新增（設計文件§5）：座標為 null 代表還沒定位到，此時退回假地圖
    lat: Double? = null,
    lon: Double? = null,
    // 2026-10-06新增：路線預覽與目的地（判斷端提議導航時出現；取消就消失）
    route: RoutePreview? = null,
    destination: NavDestination? = null,
    // 2026-10-06新增（畫面內導航）：導航中＝鏡頭跟車、顯示轉彎提示；bearing＝車頭方向（鏡頭跟著轉）
    navigating: Boolean = false,
    bearing: Float? = null,
    onCancelNavigation: () -> Unit = {}
) {
    Box(modifier = Modifier.fillMaxSize()) {
        if (lat != null && lon != null) {
            // 2026-10-02新增（設計文件§5）：有座標 → 顯示真 Google Map，以車輛位置為中心
            val carPosition = LatLng(lat, lon)
            // 相機狀態只在第一次組合時用初始位置；之後移動交給下面的 LaunchedEffect 做動畫
            val cameraPositionState = rememberCameraPositionState {
                position = CameraPosition.fromLatLngZoom(carPosition, 15f)
            }
            // 座標變動時平滑移動相機，而不是重建地圖（為什麼：重建會閃爍且重新載入地圖磚）
            LaunchedEffect(lat, lon, route, navigating, bearing) {
                if (navigating) {
                    // 導航中：鏡頭貼著車、拉近、傾斜 50 度、朝車頭方向（像一般導航 App 的視角）
                    cameraPositionState.animate(
                        CameraUpdateFactory.newCameraPosition(
                            CameraPosition.Builder()
                                .target(carPosition)
                                .zoom(16.5f)
                                .tilt(50f)
                                .bearing(bearing ?: 0f)
                                .build()
                        )
                    )
                } else if (route != null && route.points.size >= 2) {
                    // 有路線：鏡頭拉到能同時看到起點與終點
                    val bounds = LatLngBounds.builder().also { b -> route.points.forEach { b.include(it) } }.build()
                    cameraPositionState.animate(CameraUpdateFactory.newLatLngBounds(bounds, 90))
                } else {
                    cameraPositionState.animate(CameraUpdateFactory.newLatLng(carPosition))
                }
            }
            GoogleMap(
                modifier = Modifier.fillMaxSize(),
                cameraPositionState = cameraPositionState,
                // 車輛位置由我們自己的 Marker 畫，不開系統藍點（也免去另外要求定位權限的行為）
                properties = MapProperties(isMyLocationEnabled = false),
                // 中控是觸控螢幕，隱藏縮放按鈕避免遮住角落浮框
                uiSettings = MapUiSettings(zoomControlsEnabled = false)
            ) {
                Marker(
                    state = MarkerState(position = carPosition),
                    title = "車輛位置"
                )
                // 2026-10-06新增：目的地圖釘＋路線折線（判斷端提議導航後出現）
                val destLat = destination?.lat
                val destLon = destination?.lon
                if (destLat != null && destLon != null) {
                    Marker(
                        state = MarkerState(position = LatLng(destLat, destLon)),
                        title = NavigationHelper.displayName(destination)
                    )
                }
                if (route != null && route.points.size >= 2) {
                    Polyline(points = route.points, color = Color(0xFF1E88E5), width = 14f)
                }
            }
        } else {
            // 2026-10-02新增（設計文件§5）：還沒定位 → 保留假地圖當底，疊「定位中」提示
            Image(
                painter = painterResource(id = R.drawable.fake_map),
                contentDescription = "中控假地圖",
                modifier = Modifier.fillMaxSize(),
                contentScale = ContentScale.Crop
            )
            Surface(
                modifier = Modifier.align(Alignment.Center),
                color = Color(0xCC151F32),
                shape = RoundedCornerShape(8.dp)
            ) {
                Text(
                    text = "定位中…",
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 8.dp),
                    color = Color.White,
                    fontSize = 16.sp,
                    fontWeight = FontWeight.Bold
                )
            }
        }

        // 2026-10-06新增：目的地名稱（上中）與「N 分鐘 · N 公里」（下中）兩個浮框。
        // 2026-10-06改（畫面內導航）：導航中上方改成綠色導航條——「導航中 → 目的地」＋「320 公尺後 右轉，進入中山路」；
        // 下方改成「剩 1.2 公里 · 約 5 分鐘」，隨車子位置更新
        val destName = destination?.let { NavigationHelper.displayName(it) }
        if (destName != null) {
            Surface(
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .padding(top = 62.dp, start = 10.dp, end = 10.dp), // 2026-10-06改：避開上方「中控畫面」／天氣那一列
                color = if (navigating) Color(0xE6166534) else Color(0xCC151F32),
                shape = RoundedCornerShape(8.dp)
            ) {
                Column(
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 7.dp),
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    Text(
                        text = if (navigating) "導航中 → $destName" else destName,
                        color = Color.White,
                        fontSize = if (navigating) 13.sp else 15.sp,
                        fontWeight = FontWeight.Bold
                    )
                    if (navigating) {
                        Text(
                            text = if (route != null && lat != null && lon != null) "⬆ ${nextInstruction(route, lat, lon)}" else "⬆ 正在取得路線…",
                            color = Color.White,
                            fontSize = 18.sp,
                            fontWeight = FontWeight.Bold,
                            maxLines = 1
                        )
                    }
                }
            }
            Surface(
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .padding(bottom = 12.dp),
                color = Color(0xCC151F32),
                shape = RoundedCornerShape(8.dp)
            ) {
                Text(
                    text = when {
                        route == null -> "正在取得路線…"
                        navigating && lat != null && lon != null -> remainingLabel(route, lat, lon)
                        else -> routeLabel(route)
                    },
                    modifier = Modifier.padding(horizontal = 12.dp, vertical = 7.dp),
                    color = Color(0xFFFFE9A8),
                    fontSize = 14.sp,
                    fontWeight = FontWeight.Bold
                )
            }
        }

        // 2026-10-06新增（畫面內導航）：導航中右下角的「取消導航」按鈕（也可以用說的）
        if (navigating) {
            Button(
                onClick = onCancelNavigation,
                modifier = Modifier
                    .align(Alignment.BottomEnd)
                    .padding(10.dp)
                    .height(44.dp),
                colors = ButtonDefaults.buttonColors(containerColor = Color(0xFFC62828)),
                shape = RoundedCornerShape(12.dp)
            ) {
                Text(text = "取消導航", fontSize = 16.sp, fontWeight = FontWeight.Bold, color = Color.White)
            }
        }

        // 以下兩個角落浮框在 Box 裡排在地圖之後，所以疊在地圖上方

        Surface(
            modifier = Modifier
                .align(Alignment.TopStart)
                .padding(10.dp),
            color = Color(0xCC151F32),
            shape = RoundedCornerShape(8.dp)
        ) {
            Text(
                text = "中控畫面",
                modifier = Modifier.padding(
                    horizontal = 12.dp,
                    vertical = 7.dp
                ),
                color = Color.White,
                fontSize = 18.sp,
                fontWeight = FontWeight.Bold
            )
        }
        Surface(
            modifier = Modifier
                .align(Alignment.TopEnd)
                .padding(10.dp),
            color = Color(0xCC151F32),
            shape = RoundedCornerShape(8.dp)
        ) {
            Row(
                modifier = Modifier.padding(
                    horizontal = 12.dp,
                    vertical = 7.dp
                ),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                Text(
                    text = weatherIcon(weather),
                    fontSize = 18.sp
                )

                Text(
                    text = when {
                        hasConnectionError -> "天氣連線異常"
                        weather.isBlank() -> "天氣讀取中"
                        else -> weather
                    },
                    color = Color.White,
                    fontSize = 14.sp,
                    fontWeight = FontWeight.Bold
                )
            }
        }
    }
}


@Composable
fun PassengerContent(
    isEmergency: Boolean,
    emergencyMessage: String
) {
    if (isEmergency) {
        Surface(
            modifier = Modifier.fillMaxSize(),
            color = Color(0xFF8B1E1E)
        ) {
            Column(
                modifier = Modifier.padding(20.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.Center
            ) {
                Text(
                    text = "⚠",
                    color = Color.White,
                    fontSize = 40.sp
                )

                Text(
                    text = "緊急通知",
                    color = Color.White,
                    fontSize = 22.sp,
                    fontWeight = FontWeight.Bold
                )

                Spacer(modifier = Modifier.height(8.dp))

                Text(
                    text = emergencyMessage.ifBlank {
                        "系統偵測到緊急狀況"
                    },
                    color = Color.White,
                    fontSize = 14.sp
                )
            }
        }
    } else {
        PassengerVideoScreen()
    }
}
@Composable
fun PassengerVideoScreen() {
    Box(
        modifier = Modifier.fillMaxSize(),
        contentAlignment = Alignment.Center
    ) {
        Column(
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Text(
                text = "▶",
                color = Color.White,
                fontSize = 40.sp
            )

            Text(
                text = "副駕駛娛樂",
                color = Color.White,
                fontSize = 18.sp
            )
        }
    }
}


@Composable
fun DriverMainScreen(
    speed: Int,
    batteryLevel: Int,
    driverStatus: String,
    aiAdvice: String,
    message: String,
    priority: String,
    source: String,
    hasAlert: Boolean,
    fatigueIndex: Int,
    gaugeState: GaugeState = GaugeState.READY,
    conversationInput: String,
    conversationReply: String,
    conversationIntentLine: String,
    conversationHint: String,
    conversationError: Boolean,
    isSendingMessage: Boolean,
    isListening: Boolean,
    isVoiceConversationActive: Boolean,
    locationStatus: String,
    isLocating: Boolean,
    // 2026-10-06新增（對話卡片／喚醒詞）：駕駛剛說的話、回覆來源、待命聆聽狀態與開關
    conversationHeard: String = "",
    conversationSource: String = "",
    conversationReplyError: Boolean = false,
    chatLog: List<ChatLine> = emptyList(),  // 2026-10-18新增：對話紀錄（有預設值，舊呼叫端不用改）
    standbyEnabled: Boolean = true,
    standbyListening: Boolean = false,
    onStandbyToggle: () -> Unit = {},
    // 2026-10-06新增：決策紀錄與 AI 狀態列（都有預設值，舊呼叫端不用改）
    decisionLog: List<DecisionEntry> = emptyList(),
    lastReplyMs: Long? = null,
    poiLabel: String = "—",
    cloudCheckLabel: String = "—",
    onConversationInputChange: (String) -> Unit,
    onMicrophoneClick: () -> Unit,
    onLocationClick: () -> Unit,
    onSendMessage: () -> Unit
) {
    // 2026-10-02新增（A-4）：urgent 紅／normal 黃／none 綠，統一走 priorityColor
    val statusColor = priorityColor(priority)

    val adviceItems = aiAdvice
        .split("\n", "。", "；")
        .map { it.trim() }
        .filter { it.isNotEmpty() }
        .take(4)
        .ifEmpty { listOf("目前沒有新的建議") }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .clip(RoundedCornerShape(16.dp))
            .background(
                Brush.verticalGradient(
                    colors = listOf(
                        Color(0xFF101D30),
                        Color(0xFF0A1220),
                        Color(0xFF05080E)
                    )
                )
            )
    ) {
        Column(
            modifier = Modifier
                .fillMaxSize()
                .padding(horizontal = 32.dp, vertical = 24.dp)
        ) {
            Text(
                text = "駕駛資訊",  // 2026-10-06改：全中文（第二輪駕駛審查）
                color = Color(0xFF8291A7),
                fontSize = 12.sp,
                fontWeight = FontWeight.Bold
            )

            Spacer(modifier = Modifier.height(8.dp))

            // 上方占 1.15（2026-10-18改：原本 1.5，對話卡片有兩行對話時會把「AI 建議／決策紀錄」壓到只剩標題，
            // 儀表區留白多，所以再讓一些高度給下半部）
            Box(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(1.15f)
            ) {
                Column(
                    modifier = Modifier
                        .fillMaxSize(),
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.Center
                ) {
                    Text(
                        text = "車速（示意）",  // 2026-10-06改：示意值要標明，評審問起才站得住
                        color = Color(0xFF62A8FF),
                        fontSize = 13.sp,
                        fontWeight = FontWeight.Bold
                    )

                    Row(
                        verticalAlignment = Alignment.Bottom
                    ) {
                        Text(
                            text = speed.toString(),
                            color = Color.White,
                            fontSize = 72.sp,
                            fontWeight = FontWeight.Bold
                        )

                        Spacer(modifier = Modifier.width(8.dp))

                        Text(
                            text = "km/h",
                            color = Color(0xFFB6C2D4),
                            fontSize = 15.sp,
                            modifier = Modifier.padding(bottom = 16.dp)
                        )
                    }

                    Canvas(
                        modifier = Modifier
                            .width(340.dp)
                            .height(72.dp)
                    ) {
                        val center = Offset(size.width / 2f, size.height * 0.94f)
                        val radius = size.height * 0.78f
                        val arcTopLeft = Offset(center.x - radius, center.y - radius)
                        val arcSize = Size(radius * 2f, radius * 2f)

                        drawArc(
                            color = Color(0xFF26354A),
                            startAngle = 180f,
                            sweepAngle = 180f,
                            useCenter = false,
                            topLeft = arcTopLeft,
                            size = arcSize,
                            style = Stroke(width = 5.dp.toPx(), cap = StrokeCap.Round)
                        )

                        drawArc(
                            color = Color(0xFF4DA3FF),
                            startAngle = 180f,
                            sweepAngle = 180f * (speed.coerceIn(0, 180) / 180f),
                            useCenter = false,
                            topLeft = arcTopLeft,
                            size = arcSize,
                            style = Stroke(width = 5.dp.toPx(), cap = StrokeCap.Round)
                        )

                        repeat(13) { index ->
                            val degrees = 180f + index * 15f
                            val radians = Math.toRadians(degrees.toDouble())
                            val outerRadius = radius + 10.dp.toPx()
                            val innerRadius = outerRadius - if (index % 3 == 0) {
                                10.dp.toPx()
                            } else {
                                6.dp.toPx()
                            }

                            drawLine(
                                color = Color(0xFF8291A7),
                                start = Offset(
                                    x = center.x + cos(radians).toFloat() * innerRadius,
                                    y = center.y + sin(radians).toFloat() * innerRadius
                                ),
                                end = Offset(
                                    x = center.x + cos(radians).toFloat() * outerRadius,
                                    y = center.y + sin(radians).toFloat() * outerRadius
                                ),
                                strokeWidth = if (index % 3 == 0) 2.dp.toPx() else 1.dp.toPx(),
                                cap = StrokeCap.Round
                            )
                        }
                    }
                }

                // 2026-10-18改（使用者：右上太擠）：電量移到左上角，右邊只留疲勞儀表
                Row(
                    modifier = Modifier
                        .align(Alignment.TopStart)
                        .padding(top = 8.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = "🔋 電量（示意）${batteryLevel.coerceIn(0, 100)}%",
                        color = Color.White,
                        fontSize = 17.sp,
                        fontWeight = FontWeight.Bold
                    )
                    Spacer(modifier = Modifier.width(8.dp))
                    LinearProgressIndicator(
                        progress = { batteryLevel.coerceIn(0, 100) / 100f },
                        modifier = Modifier
                            .width(60.dp)
                            .height(4.dp),
                        color = Color(0xFF34D399),
                        trackColor = Color(0xFF26354A)
                    )
                }

                // 2026-10-02新增（設計文件§7）：疲勞指數儀表（2026-10-18改：獨占右側，不再跟電量疊在一起）
                FatigueGauge(
                    value = fatigueIndex,
                    state = gaugeState,
                    modifier = Modifier
                        .align(Alignment.TopEnd)
                        .padding(top = 8.dp)
                )
            }

            Spacer(modifier = Modifier.height(12.dp))

            // 下方占 3.85（2026-10-18改：原 3.5，配合上方縮成 1.15）：狀態、訊息、AI 狀態列、建議／決策紀錄、對話框。
            // 2026-10-06改：使用者不要捲動介面 → 拿掉 verticalScroll，改用較緊的間距＋決策紀錄只留 2 筆、
            // 回覆最多 2 行，讓內容固定放得下
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .weight(3.85f)
                    .padding(horizontal = 8.dp)
            ) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = "●",
                        color = statusColor,
                        fontSize = 13.sp
                    )

                    Spacer(modifier = Modifier.width(8.dp))

                    Text(
                        text = driverStatus,
                        color = Color.White,
                        fontSize = 24.sp,
                        fontWeight = FontWeight.Bold
                    )

                    Spacer(modifier = Modifier.weight(1f))

                    Text(
                        text = "安全等級  ${priorityDisplayName(priority)}",
                        color = statusColor,
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold
                    )
                }

                Spacer(modifier = Modifier.height(8.dp))

                Text(
                    text = message.ifBlank { if (priority.lowercase() == "none" && driverStatus != "AI 連線異常") "目前沒有警示，持續監測中" else "等待判斷端資料…" },
                    color = Color(0xFFD9E2EF),
                    fontSize = 16.sp,
                    fontWeight = FontWeight.Medium,
                    maxLines = 2
                )

                Spacer(modifier = Modifier.height(8.dp))

                // 2026-10-06新增：AI 狀態列（回覆來源／最近回覆秒數／休息站資料來源／雲端確認時間）
                AiStatusStrip(
                    source = source,
                    lastReplyMs = lastReplyMs,
                    poiLabel = poiLabel,
                    cloudCheckLabel = cloudCheckLabel
                )

                Spacer(modifier = Modifier.height(10.dp))

                // 2026-10-06改（第二輪比較）：左「AI 建議」、右「決策紀錄」並排；
                // 決策紀錄是評審要的「推理看得見」，建議最多 3 條免得擠
                // 2026-10-06改（使用者要求：對話那塊一定要在）：這一排用 weight(1f) 吃剩餘高度，
                // 內容多時被壓縮的是這裡，不是下面的對話卡片（回覆、定位、輸入框＋🎤＋送出永遠完整顯示）
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .weight(1f)
                        .clipToBounds(),
                    horizontalArrangement = Arrangement.spacedBy(20.dp)
                ) {
                    Column(modifier = Modifier.weight(1f)) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Text(text = "✦", color = Color(0xFF62A8FF), fontSize = 18.sp)
                            Spacer(modifier = Modifier.width(8.dp))
                            Text(text = "AI 建議", color = Color(0xFF62A8FF), fontSize = 17.sp, fontWeight = FontWeight.Bold)
                        }
                        Spacer(modifier = Modifier.height(6.dp))  // 2026-10-18改：12→6，省高度給決策紀錄
                        adviceItems.take(2).forEach { advice ->
                            Row(
                                modifier = Modifier
                                    .fillMaxWidth()
                                    .padding(vertical = 4.dp),
                                verticalAlignment = Alignment.Top
                            ) {
                                Text(text = "•", color = Color(0xFF62A8FF), fontSize = 18.sp)
                                Spacer(modifier = Modifier.width(9.dp))
                                Text(text = advice, color = Color.White, fontSize = 16.sp, fontWeight = FontWeight.Medium)
                            }
                        }
                    }
                    DecisionLogPanel(entries = decisionLog, modifier = Modifier.weight(1.3f))
                }

                Spacer(modifier = Modifier.height(8.dp))

                ConversationPanel(
                    input = conversationInput,
                    heard = conversationHeard,
                    reply = conversationReply,
                    source = conversationSource,
                    replyError = conversationReplyError,
                    chatLog = chatLog,  // 2026-10-18新增
                    intentLine = conversationIntentLine,
                    hint = conversationHint,
                    hasError = conversationError,
                    isSending = isSendingMessage,
                    isListening = isListening,
                    isVoiceConversationActive = isVoiceConversationActive,
                    standbyEnabled = standbyEnabled,
                    standbyListening = standbyListening,
                    onStandbyToggle = onStandbyToggle,
                    locationStatus = locationStatus,
                    isLocating = isLocating,
                    onInputChange = onConversationInputChange,
                    onMicrophoneClick = onMicrophoneClick,
                    onLocationClick = onLocationClick,
                    onSend = onSendMessage
                )

                // 2026-10-06改：底部的來源標籤移到上方 AI 狀態列（「回覆來源」膠囊），這裡不再重複
            }
        }
    }
}

// 2026-10-06改版（使用者指定：像影片那樣看得到「剛剛講了什麼」）：
// 標題列右邊放「回覆來源」膠囊與「小安待命」開關；內容依序是「你：駕駛的話」（灰白）→ AI 回覆（橘色）→ 判定行 → 提示
@Composable
fun ConversationPanel(
    input: String,
    reply: String,
    intentLine: String,
    hint: String,
    hasError: Boolean,
    isSending: Boolean,
    isListening: Boolean,
    isVoiceConversationActive: Boolean,
    locationStatus: String,
    isLocating: Boolean,
    onInputChange: (String) -> Unit,
    onMicrophoneClick: () -> Unit,
    onLocationClick: () -> Unit,
    onSend: () -> Unit,
    heard: String = "",
    source: String = "",
    replyError: Boolean = false,
    chatLog: List<ChatLine> = emptyList(),  // 2026-10-18新增：對話紀錄
    standbyEnabled: Boolean = true,
    standbyListening: Boolean = false,
    onStandbyToggle: () -> Unit = {}
) {
    Surface(
        modifier = Modifier.fillMaxWidth(),
        color = Color(0xFF111C2C),
        shape = RoundedCornerShape(12.dp)
    ) {
        Column(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp),  // 2026-10-18改：上下 12→8
            verticalArrangement = Arrangement.spacedBy(4.dp)  // 2026-10-18改：6→4，卡片矮一點才不會壓到上面的決策紀錄
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "AI 對話",
                    color = Color(0xFF62A8FF),
                    fontSize = 14.sp,
                    fontWeight = FontWeight.Bold
                )
                Spacer(modifier = Modifier.weight(1f))
                // 回覆來源膠囊：雲端／本地／保底／車機規則
                if (source.isNotBlank()) {
                    val (label, color) = replySourceLabel(source)
                    Text(
                        text = "回覆來源 $label",
                        color = color,
                        fontSize = 11.sp,
                        fontWeight = FontWeight.Bold,
                        modifier = Modifier
                            .clip(RoundedCornerShape(10.dp))
                            .background(color.copy(alpha = 0.16f))
                            .padding(horizontal = 8.dp, vertical = 3.dp)
                    )
                    Spacer(modifier = Modifier.width(8.dp))
                }
                // 小安待命開關：亮綠＝正在找「小安」；灰＝關閉或暫停（對話進行中）
                val standbyColor = when {
                    !standbyEnabled -> Color(0xFF8291A7)
                    standbyListening -> Color(0xFF34D399)
                    else -> Color(0xFFB6C2D4)
                }
                Text(
                    text = when {
                        !standbyEnabled -> "小安待命 關"
                        standbyListening -> "● 小安待命中"
                        else -> "小安待命 暫停"
                    },
                    color = standbyColor,
                    fontSize = 11.sp,
                    fontWeight = FontWeight.Bold,
                    modifier = Modifier
                        .clip(RoundedCornerShape(10.dp))
                        .background(standbyColor.copy(alpha = 0.16f))
                        .clickable(onClick = onStandbyToggle)
                        .padding(horizontal = 8.dp, vertical = 3.dp)
                )
            }

            // 2026-10-18改（使用者指定：像影片那樣，你說的與小安說的都留在卡片裡，最多兩個來回）：
            // 固定高度的對話紀錄區，最新一句在最下面、字最大（橘色）；舊句子小一點、暗一點。
            // 為什麼固定高度：高度不隨內容變，卡片就不會長高去壓到上面的「AI 建議／決策紀錄」
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .height(200.dp)
                    .verticalScroll(rememberScrollState()),
                verticalArrangement = Arrangement.Top
            ) {
                if (chatLog.isEmpty()) {
                    Text(text = "對話會顯示在這裡", color = Color(0xFF4F5F78), fontSize = 13.sp, maxLines = 1)
                }
                val lines = chatLog.takeLast(CHAT_LOG_MAX)
                lines.forEachIndexed { index, line ->
                    val latest = index == lines.lastIndex
                    val isYou = line.who == "你"
                    val big = latest && !isYou  // 最新的小安句子：大字、最多兩行
                    Text(
                        text = "${line.who}：${line.text}",
                        color = when {
                            line.isError -> Color(0xFFFF8A8A)        // 連不上判斷端：紅
                            isYou -> Color(0xFFB6C2D4)               // 你：灰白
                            latest -> Color(0xFFFFA726)              // 最新回覆：橘（使用者指定）
                            else -> Color(0xFFB07A3A)                // 舊回覆：暗橘
                        },
                        fontSize = if (big) 15.sp else 13.sp,
                        fontWeight = if (big) FontWeight.Medium else FontWeight.Normal,
                        maxLines = Int.MAX_VALUE
                    )
                }
            }

            // 2026-10-02新增（設計文件§3.1、§5）：「判定：意圖 ‧ 信心 ‧ 來源」，讓駕駛與評審看得到 AI 怎麼判斷
            // 2026-10-18改：判定與提示併成一行（中間隔兩個全形空白），省一行高度給上面的「AI 建議」；都沒字就不畫
            val metaLine = listOf(intentLine, hint).filter { it.isNotBlank() }.joinToString("　　")
            if (metaLine.isNotBlank()) {
                Text(
                    text = metaLine,
                    color = if (intentLine.isNotBlank()) Color(0xFF62A8FF) else Color(0xFF8291A7),
                    fontSize = 11.sp,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "📍 $locationStatus",
                    modifier = Modifier.weight(1f),
                    color = if (locationStatus.startsWith("已定位")) {
                        Color(0xFF34D399)
                    } else {
                        Color(0xFF8291A7)
                    },
                    fontSize = 11.sp,
                    maxLines = 1
                )

                TextButton(
                    onClick = onLocationClick,
                    enabled = !isLocating,
                    modifier = Modifier.height(28.dp),  // 2026-10-18改：預設最小 40dp，這列只要放一行小字
                    contentPadding = PaddingValues(horizontal = 8.dp, vertical = 0.dp)
                ) {
                    Text(if (isLocating) "定位中" else "更新位置")
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                OutlinedTextField(
                    value = input,
                    onValueChange = onInputChange,
                    modifier = Modifier.weight(1f),
                    enabled = !isSending,
                    singleLine = true,
                    // 2026-10-06新增：鍵盤的 Enter 鍵＝送出（鍵盤蓋住「送出」鈕時也能送）
                    keyboardOptions = androidx.compose.foundation.text.KeyboardOptions(imeAction = androidx.compose.ui.text.input.ImeAction.Send),
                    keyboardActions = androidx.compose.foundation.text.KeyboardActions(onSend = { if (input.isNotBlank() && !isSending) onSend() }),
                    placeholder = {
                        Text(
                            text = "例如：我有點累",
                            color = Color(0xFF8291A7)
                        )
                    },
                    colors = OutlinedTextFieldDefaults.colors(
                        focusedTextColor = Color.White,
                        unfocusedTextColor = Color.White,
                        focusedBorderColor = Color(0xFF62A8FF),
                        unfocusedBorderColor = Color(0xFF3A4B63),
                        cursorColor = Color(0xFF62A8FF)
                    )
                )

                OutlinedButton(
                    onClick = onMicrophoneClick,
                    enabled = !isSending || isVoiceConversationActive,
                    contentPadding = PaddingValues(horizontal = 12.dp)
                ) {
                    Text(
                        text = if (isVoiceConversationActive) "結束" else "🎤",
                        fontSize = if (isVoiceConversationActive) 12.sp else 19.sp
                    )
                }

                Button(
                    onClick = onSend,
                    enabled = input.isNotBlank() && !isSending
                ) {
                    Text(if (isSending) "傳送中" else "送出")
                }
            }
        }
    }
}

/** 2026-10-18新增（對話紀錄）：一行對話。who＝「你」或「小安」；isError＝連不上判斷端的錯誤句（顯示紅字） */
data class ChatLine(val who: String, val text: String, val isError: Boolean = false)

/** 2026-10-18新增：離線辨識啟動後多少毫秒內就報錯，視為「沒有離線語言包」而改線上（真的沒聲音至少要幾秒才會報錯） */
const val STT_QUICK_FAIL_MS = 600L

/** 對話紀錄最多留幾行與紀錄區固定高度（dp）。2026-10-18改（使用者：留兩個就好）：你一句＋小安一句＝2 行；
 *  高度＝1 行小字（約 18dp）＋小安最多兩行大字（約 40dp）≈ 60dp，比原本 4 行省 36dp 還給上面的「AI 建議」 */
const val CHAT_LOG_MAX = 2
const val CHAT_LOG_HEIGHT_DP = 60

/** 2026-10-18新增：加入一行並只留最近 CHAT_LOG_MAX 行；同一句連著出現（例如回覆又被唸一次）不重複記 */
fun appendChat(log: List<ChatLine>, line: ChatLine): List<ChatLine> {
    val last = log.lastOrNull()
    if (last != null && last.who == line.who && last.text == line.text) return log
    return (log + line).takeLast(CHAT_LOG_MAX)
}

/** 2026-10-06新增（對話卡片）：/respond 的 source → 膠囊文字與顏色。rule＝車機自己處理（例如語音取消導航） */
fun replySourceLabel(source: String): Pair<String, Color> = when (source.lowercase()) {
    "cloud", "cloud+safety" -> "雲端" to Color(0xFF62A8FF)
    "local", "local+safety" -> "本地" to Color(0xFFFFA64D)
    "template" -> "保底" to Color(0xFF8291A7)
    "rule" -> "車機規則" to Color(0xFF34D399)
    "nav_rule" -> "導航規則" to Color(0xFF34D399)
    "safety" -> "安全規則" to Color(0xFFFF5A5F)
    "ack_rule" -> "客套規則" to Color(0xFF8291A7)
    "extended" -> "延伸對話" to Color(0xFF62A8FF)
    else -> source to Color(0xFF8291A7)
}

/** 2026-10-06新增：決策紀錄用的時間戳（HH:mm:ss）；minSdk 26 以上可直接用 java.time */
fun nowClock(): String =
    java.time.LocalTime.now().format(java.time.format.DateTimeFormatter.ofPattern("HH:mm:ss"))

/** 2026-10-06新增：GPS／網路／被動三個來源裡最近的一筆已知位置；都沒有就 null（檔案層級，composable 內任何地方都能叫） */
fun lastKnownLocation(manager: LocationManager): Location? = try {
    listOf(LocationManager.GPS_PROVIDER, LocationManager.NETWORK_PROVIDER, LocationManager.PASSIVE_PROVIDER)
        .filter { manager.allProviders.contains(it) }
        .mapNotNull { manager.getLastKnownLocation(it) }
        .maxByOrNull { it.time }
} catch (e: SecurityException) {
    null
}

fun weatherIcon(weather: String): String = when {
    "雷" in weather -> "⛈"
    "雨" in weather -> "🌧"
    "霧" in weather -> "🌫"
    "陰" in weather -> "☁"
    "雲" in weather -> "⛅"
    "晴" in weather -> "☀"
    else -> "🌡"
}

fun speechRecognitionErrorMessage(error: Int): String = when (error) {
    SpeechRecognizer.ERROR_AUDIO -> "無法讀取麥克風音訊"
    SpeechRecognizer.ERROR_INSUFFICIENT_PERMISSIONS -> "沒有麥克風權限"
    SpeechRecognizer.ERROR_NETWORK,
    SpeechRecognizer.ERROR_NETWORK_TIMEOUT -> "語音辨識網路連線異常"
    SpeechRecognizer.ERROR_NO_MATCH -> "沒有辨識到內容，請再試一次"
    SpeechRecognizer.ERROR_RECOGNIZER_BUSY -> "語音辨識忙碌中，請稍後重試"
    SpeechRecognizer.ERROR_SPEECH_TIMEOUT -> "沒有聽到語音，請再試一次"
    SpeechRecognizer.ERROR_SERVER -> "語音辨識伺服器錯誤"
    12, 13 -> "此裝置沒有離線中文語音包"  // ERROR_LANGUAGE_NOT_SUPPORTED／ERROR_LANGUAGE_UNAVAILABLE（API 31 起）
    else -> "語音辨識失敗（代碼 $error），請再試一次"
}

// 2026-10-03整理（下載即用）：後端 2026-10-03 起 message 已是乾淨文字，這裡只是防呆——
// 萬一接到還沒更新的舊版判斷端，才不會把「(雲端語音)」這類字尾唸出來。新版判斷端下這段什麼都不會換
fun String.toSpeechText(): String = cleanForSpeech(this)


// 2026-10-02新增（設計文件§3.1）：非 Compose 狀態的執行期物件
class VoiceRuntime {
    // 目前「最近一次開始唸」的 utteranceId；TTS callback 在 binder 執行緒會讀，所以 @Volatile
    @Volatile
    var currentUtteranceId: String? = null
    var utteranceCounter: Int = 0
    // 2026-10-03新增（必修3）：「好，我查一下」確認句的 utteranceId；null＝沒有確認句在唸或排隊。
    // TTS callback 在 binder 執行緒會讀，所以 @Volatile
    @Volatile
    var ackUtteranceId: String? = null
    // 2026-10-18新增：延遲 ACK_DELAY_MS 才唸「好，我查一下」的排程；回覆先到或被 Stop 就拔掉
    var ackPending: Runnable? = null
    // 2026-10-18新增（模擬器實測）：最近一次 startListening 的時間（elapsedRealtime，毫秒）。
    // 新版 Google 語音服務沒有離線語言包時，不再回 12/13，而是 30 毫秒內就回 7「沒辨識到內容」；
    // 用「離線模式下太快就失敗」當作沒有語言包的訊號，改線上再聽
    @Volatile
    var sttStartedAt: Long = 0L
    // 進行中的 /respond 協程，Stop 時要取消
    var sendJob: Job? = null
    // 進行中的 NPU 錄音＋辨識協程，Stop 時要取消
    var asrJob: Job? = null
    // 每 10 秒位置迴圈的取消訊號
    var locationSignal: CancellationSignal? = null
    // 2026-10-06新增（喚醒詞）：目前這次辨識是不是「待命找小安」（true）而不是狀態機要的「正式聽一句」（false）。
    // 辨識器只有一個，RecognitionListener 靠這個旗標分辨結果要往哪裡送
    @Volatile
    var standbyActive: Boolean = false
    // 待命辨識結束（沒聲音、錯誤）後排程「再聽一次」的工作，停待命時要拔掉
    var standbyRestart: Runnable? = null
    // 串流回覆：已由串流流程即時更新對話卡片並分段送 TTS 的旗標與最後一句 utteranceId
    var streamAlreadyHandled: Boolean = false
    var streamFinalUtteranceId: String? = null
    val completedStreamUtterances: MutableSet<String> = mutableSetOf()
}

/** 2026-10-06新增：駕駛「說了一句」是怎麼來的：正式語音辨識／喚醒詞後的指令／文字框 */
enum class SaidHow { VOICE, WAKE, TYPED }

/** 2026-10-06新增：跟 DispatchHolder 同理——辨識 callback 註冊得早，onDriverSaid 定義得晚，用 holder 接 */
class HeardHolder {
    var fn: (String, SaidHow) -> Unit = { _, _ -> }
}

// 2026-10-02新增：讓早註冊的 callback 呼叫到「最新一次組合」的 dispatch
class DispatchHolder {
    var fn: (VoiceEvent) -> Unit = {}
}
