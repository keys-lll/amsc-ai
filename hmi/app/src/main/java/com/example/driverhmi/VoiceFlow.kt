package com.example.driverhmi

// 2026-10-02新增（設計文件§3.1、§3.2）：把「什麼時候該唸、該問、該聽、該停」寫成純狀態機。
// 為什麼：對話的大腦在後端（brain2），HMI 只負責唸和聽；把流程抽成不碰 Android API 的純 Kotlin，
// 才能用 JUnit 在桌機直接測，MainActivity 只需要「把事件餵進來、把動作做出去」。
// 類比控制：這是一個離散事件的有限狀態機（FSM），事件 = 輸入訊號，動作 = 輸出指令。

// 2026-10-02新增（設計文件§3.1、§3.2）：狀態機要求 UI 層去做的動作（輸出）
sealed class VoiceAction {
    // 唸一段話；thenListen 只是提示 UI 唸完後是否會接著聽，真正的下一步仍由 SpeakDone 事件驅動
    data class Speak(val text: String, val thenListen: Boolean) : VoiceAction()
    // 開始語音辨識（STT）聽一次
    object Listen : VoiceAction()
    // 把駕駛的回答 POST 給後端 /respond
    data class Send(val reply: String) : VoiceAction()
    // 播放警示音效（後端 alert_sound == true 時）
    object PlayAlertSound : VoiceAction()
    // 2026-10-06新增（重錄影片／第一輪駕駛審查）：新的 urgent 先短嗶一聲再講話，風切聲裡才叫得醒人
    object PlayUrgentTone : VoiceAction()
    // 立刻停止目前的 TTS／STT，避免舊流程跟新流程互相蓋話
    object Stop : VoiceAction()
    // 2026-10-03新增（導航）：後端說 start → 請 UI 開 Google 地圖導航；狀態機本身不碰 Android API
    data class StartNavigation(val destination: NavDestination) : VoiceAction()
}

// 2026-10-02新增（設計文件§3.1、§3.2）：UI 層餵進來的事件（輸入）
sealed class VoiceEvent {
    // 2026-10-03修改（下載即用）：多帶 source（cloud／local／template），給「來源提示」用；預設空字串，舊呼叫端不用改
    data class Status(
        val episodeId: Int,
        val priority: String,
        val message: String,
        val source: String = ""
    ) : VoiceEvent()
    object SpeakDone : VoiceEvent()                 // TTS 唸完
    data class Heard(val text: String) : VoiceEvent() // STT 聽到內容
    object HeardNothing : VoiceEvent()              // 辨識失敗／沒聲音
    // 2026-10-03新增（必修1）：辨識服務「根本不能用」（斷網、伺服器錯、語言包缺…）。
    // 與 HeardNothing 的差別：HeardNothing 是「這次沒聽到，再問一次有機會」；SttUnavailable 是「再問也沒用」，
    // 所以不重問（否則斷網時會連唸 5 次「請問您還好嗎」），直接回待機，讓駕駛改用畫面上的文字框打字（走 ManualSend）
    object SttUnavailable : VoiceEvent()
    // 2026-10-03新增（導航）：navigation 給預設 null，舊呼叫端（與舊測試）不用改
    data class Replied(
        val message: String,
        val alertSound: Boolean,
        val conversationOver: Boolean,
        val navigation: NavigationInfo? = null
    ) : VoiceEvent()
    object SendFailed : VoiceEvent()                // POST 失敗
    object ManualStart : VoiceEvent()               // 🎤 按鈕
    object ManualStop : VoiceEvent()
    // 2026-10-02修正（T4）：文字框送出；走跟語音一樣的流程，回覆才會被唸、conversation_over=false 才會接著聽
    data class ManualSend(val text: String) : VoiceEvent()
    // 2026-10-06新增（喚醒詞）：待命時聽到「小安」。command 是喚醒詞後面的指令；
    // 空字串＝只叫了名字 → 回「我在，請說」再聽一句；非空＝「小安，取消導航」這種一句講完 → 直接送
    data class WakeWord(val command: String) : VoiceEvent()
    // 2026-10-06新增（語音取消導航）：車機自己決定回一句話（不經判斷端），例如「好的，已取消導航」。
    // 唸完就回待機；之所以走狀態機而不直接呼叫 TTS，是為了跟其他語音互斥（Stop 先清掉正在聽／唸的東西）
    data class LocalReply(val text: String) : VoiceEvent()
}

// 2026-10-02新增（設計文件§3.1、§3.2）：流程所在階段
// 2026-10-06新增：WakeGreeting＝聽到「小安」後正在唸「我在，請說」，唸完接 ManualListening
enum class Phase { Idle, SpeakingAlert, Asking, ListeningFirst, ListeningFollowup, Sending, SpeakingReply, ManualListening, WakeGreeting }

// 2026-10-03修改（下載即用）：sourceCueEnabled＝是否在唸警示前加一個短的來源提示（「雲端，」「本地，」），預設關。
// 為什麼預設關：後端 message 已是乾淨文字，多數情況不需要；現場想讓駕駛用耳朵分辨來源時才打開（local.properties 的 SPEAK_SOURCE_CUE=true）
class VoiceFlow(
    val askPrompt: String = "請問您還好嗎？",
    val sourceCueEnabled: Boolean = false
) {
    var phase: Phase = Phase.Idle; private set
    var currentEpisode: Int = -1; private set

    // 2026-10-02新增：第一次「還好嗎」已經重問幾次（新 episode 歸零）
    var firstAskRetries: Int = 0; private set
    // 2026-10-02新增：重問超過上限後放棄的旗標（給 UI／除錯看；新 episode 歸零）
    var gaveUp: Boolean = false; private set
    // 為什麼要記：SpeakingReply 唸完時，要靠上一次 Replied 的 conversationOver 決定再聽或結束
    private var lastConversationOver: Boolean = true
    // 2026-10-03新增（下載即用）：後端剛問了導航問題（propose／ask_destination）、正等駕駛回答。
    // 為什麼：後端契約保證這兩種 conversation_over=false，但 HMI 不能賭契約永遠守住——
    // 萬一收到 true，流程就會在「要不要導航？」之後直接結束、再也不聽駕駛回答
    private var awaitingNavAnswer: Boolean = false
    // 2026-10-03新增：等導航回答時「沒聽到」已重聽幾次（每次 Replied／新 episode 歸零）
    var navFollowupRetries: Int = 0; private set

    companion object {
        // 第一次詢問最多重問 5 次；第 6 次還是沒聽到就放棄（避免無限重試）
        const val MAX_FIRST_ASK_RETRIES = 5
        // 2026-10-03新增（下載即用）：等駕駛回答導航提議時，沒聽到最多再聽 2 次（後端提議 90 秒內有效）
        const val MAX_NAV_FOLLOWUP_RETRIES = 2
    }

    // 2026-10-06新增（使用者要求：我在講話時不要被嗶聲和警示句打斷）：
    // 對話進行中（正在聽、送出中、唸回覆中）來的新 urgent 先存起來，等流程回到待機再補發。
    // 比喻：秘書不會在你講電話時衝進來喊，會等你掛了再報告。
    // 期間若判斷端的狀態已經解除（priority 不是 urgent），就把存起來的丟掉，不唸過期的警示
    private var pendingUrgent: VoiceEvent.Status? = null
    val hasPendingUrgent: Boolean get() = pendingUrgent != null

    /** 對話中不打斷的階段；Idle／SpeakingAlert／Asking 仍可被更新的警示直接接手 */
    private val midConversation = setOf(
        Phase.ListeningFirst, Phase.ListeningFollowup, Phase.ManualListening,
        Phase.WakeGreeting, Phase.Sending, Phase.SpeakingReply
    )

    // 單一入口：先照表處理事件；若處理完回到待機而且有延後的警示，接著把警示補發出去（動作接在後面）
    fun handle(event: VoiceEvent): List<VoiceAction> {
        val actions = handleInner(event)
        val pending = pendingUrgent
        if (phase == Phase.Idle && pending != null) {
            pendingUrgent = null
            return actions + handleInner(pending)
        }
        return actions
    }

    // 事件 × 階段的對照表。用一個 when 寫在同一處，好對照設計表
    private fun handleInner(event: VoiceEvent): List<VoiceAction> = when (event) {

        is VoiceEvent.Status ->
            // 只有「新的 urgent episode」才觸發；同一個 episode 的重複 Status（輪詢每秒都會來）一律忽略
            if (event.priority != "urgent") {
                // 警示已解除：延後中的警示也作廢
                pendingUrgent = null
                emptyList()
            } else if (event.episodeId != currentEpisode && phase in midConversation) {
                // 2026-10-06新增：對話中不打斷，先記著（同一個 episode 後續的 Status 會一直覆寫，拿到的是最新句子）
                pendingUrgent = event
                emptyList()
            } else if (event.episodeId != currentEpisode) {
                currentEpisode = event.episodeId
                // 新 episode 重置流程計數，與後端在新 urgent 事件重置對話輪數一致
                firstAskRetries = 0
                gaveUp = false
                lastConversationOver = true
                awaitingNavAnswer = false
                navFollowupRetries = 0
                phase = Phase.SpeakingAlert
                // 無論目前在哪個階段（含導航提議等待中、導航中已回到待機）都先 Stop，才不會舊的 TTS／STT 還在跑就疊上新的警示。
                // 2026-10-03新增（下載即用）：來源提示開關打開時，警示前加「雲端，」「本地，」
                val cue = if (sourceCueEnabled) sourceCuePrefix(event.source) else ""
                listOf(VoiceAction.Stop, VoiceAction.PlayUrgentTone, VoiceAction.Speak(cue + event.message, false))
            } else emptyList()

        is VoiceEvent.SpeakDone -> when (phase) {
            // 警示唸完 → 接著問「還好嗎」
            Phase.SpeakingAlert -> {
                phase = Phase.Asking
                listOf(VoiceAction.Speak(askPrompt, true))
            }
            // 問句唸完 → 開始聽
            Phase.Asking -> {
                phase = Phase.ListeningFirst
                listOf(VoiceAction.Listen)
            }
            // 2026-10-06新增（喚醒詞）：「我在，請說」唸完 → 像按了🎤一樣聽一句
            Phase.WakeGreeting -> {
                phase = Phase.ManualListening
                listOf(VoiceAction.Listen)
            }
            // 回覆唸完 → 後端說還沒結束就再聽一次，否則回到待機
            Phase.SpeakingReply ->
                if (!lastConversationOver) {
                    phase = Phase.ListeningFollowup
                    listOf(VoiceAction.Listen)
                } else {
                    phase = Phase.Idle
                    emptyList()
                }
            else -> emptyList()
        }

        is VoiceEvent.Heard -> when (phase) {
            Phase.ListeningFirst, Phase.ListeningFollowup, Phase.ManualListening -> {
                phase = Phase.Sending
                listOf(VoiceAction.Send(event.text))
            }
            else -> emptyList()
        }

        is VoiceEvent.HeardNothing -> when (phase) {
            // 第一次詢問安全攸關：沒聽到要重問，但設上限避免無限重試
            Phase.ListeningFirst ->
                if (firstAskRetries < MAX_FIRST_ASK_RETRIES) {
                    firstAskRetries++
                    phase = Phase.Asking
                    listOf(VoiceAction.Speak(askPrompt, true))
                } else {
                    gaveUp = true
                    phase = Phase.Idle
                    emptyList()
                }
            // 後續輪／手動：只聽一次，沒聽到就本地結束（駕駛可再按🎤）
            // 2026-10-03修改（下載即用）：但「正在等導航回答」時多給 2 次機會（提議 90 秒內有效，駕駛可能只是慢半拍）
            Phase.ListeningFollowup ->
                if (awaitingNavAnswer && navFollowupRetries < MAX_NAV_FOLLOWUP_RETRIES) {
                    navFollowupRetries++
                    listOf(VoiceAction.Listen) // phase 維持 ListeningFollowup，直接再聽，不重唸
                } else {
                    awaitingNavAnswer = false
                    phase = Phase.Idle
                    emptyList()
                }
            Phase.ManualListening -> {
                phase = Phase.Idle
                emptyList()
            }
            else -> emptyList()
        }

        is VoiceEvent.Replied ->
            // 只在等回覆（Sending）時才接受；否則可能是被新 episode 打斷後遲到的舊回覆，丟掉才不會亂唸
            if (phase == Phase.Sending) {
                // 2026-10-03修改（下載即用）：propose／ask_destination 一定要再聽駕駛回答，
                // 即使後端誤給 conversation_over=true 也強制續聽（契約上本來就是 false，這是保險）
                val action = event.navigation?.action
                val waitingNav = action == "propose" || action == "ask_destination"
                awaitingNavAnswer = waitingNav
                navFollowupRetries = 0
                val over = event.conversationOver && !waitingNav
                lastConversationOver = over
                phase = Phase.SpeakingReply
                buildList {
                    if (event.alertSound) add(VoiceAction.PlayAlertSound)
                    add(VoiceAction.Speak(event.message, !over))
                    // 2026-10-03新增（導航）：排在 Speak 後面，先開口再開地圖。
                    // propose／ask_destination 刻意不處理：後端已設 conversation_over=false，
                    // 由既有的 SpeakingReply → ListeningFollowup 流程再聽駕駛回答
                    val nav = event.navigation
                    when (nav?.action) {
                        "start" -> {
                            val dest = nav?.destination // 2026-10-03修改（審查 M-5）：改成 null-safe，不依賴 smart cast
                            // 資訊不足（沒座標也沒地名）就不開地圖，避免開出一個空搜尋
                            if (dest != null && NavigationHelper.isUsable(dest)) {
                                add(VoiceAction.StartNavigation(dest))
                            }
                        }
                        // 2026-10-03修正（導航，審查 I-2）：cancel 刻意不發任何導航動作。
                        // 為什麼：cancel 也代表「導航中駕駛拒絕了換點提議」，此時 Google 地圖仍在導舊目的地，
                        // 清掉按鈕會讓畫面與實況不符。導航狀態只由畫面上的「取消導航」按鈕，
                        // 或新的 start（換目的地）改變；cancel 只唸話
                        else -> Unit
                    }
                }
            } else emptyList()

        is VoiceEvent.SendFailed ->
            // 同理只處理 Sending；遲到的失敗通知不該把新 episode 的流程踢回 Idle
            if (phase == Phase.Sending) {
                awaitingNavAnswer = false
                phase = Phase.Idle
                emptyList()
            } else emptyList()

        is VoiceEvent.ManualStart ->
            // 只在待機時開放，流程進行中按🎤不打斷（要打斷用 ManualStop）
            if (phase == Phase.Idle) {
                phase = Phase.ManualListening
                listOf(VoiceAction.Listen)
            } else emptyList()

        // 2026-10-03新增（必修1）：辨識不能用 → 只在「正在聽」的階段處理，直接回待機、不重問，等駕駛打字。
        // 回傳空動作：此時辨識器已經出錯結束，沒有東西需要 Stop；其他階段的遲到錯誤一律忽略
        is VoiceEvent.SttUnavailable -> when (phase) {
            Phase.ListeningFirst, Phase.ListeningFollowup, Phase.ManualListening -> {
                awaitingNavAnswer = false
                gaveUp = phase == Phase.ListeningFirst
                phase = Phase.Idle
                emptyList()
            }
            else -> emptyList()
        }

        // 2026-10-02修正（T4）：待機時接受；2026-10-03必修1：「正在聽」的階段也接受（語音辨識一直失敗時，
        // 駕駛在重聽迴圈中改打字也要能送出）。聽的階段要先 Stop 把辨識器關掉，否則文字送出後麥克風還開著、
        // 之後辨識結果又會進來；Asking／SpeakingAlert／Sending／SpeakingReply 仍忽略，避免打斷警示語音或互搶
        is VoiceEvent.ManualSend ->
            if (event.text.isBlank()) emptyList()
            else when (phase) {
                Phase.Idle -> {
                    phase = Phase.Sending
                    listOf(VoiceAction.Send(event.text))
                }
                Phase.ListeningFirst, Phase.ListeningFollowup, Phase.ManualListening -> {
                    awaitingNavAnswer = false
                    phase = Phase.Sending
                    listOf(VoiceAction.Stop, VoiceAction.Send(event.text))
                }
                else -> emptyList()
            }

        // 2026-10-06新增（喚醒詞）：只在待機時理會（流程進行中麥克風本來就在用，不會有待命辨識）
        is VoiceEvent.WakeWord ->
            if (phase == Phase.Idle) {
                if (event.command.isBlank()) {
                    phase = Phase.WakeGreeting
                    listOf(VoiceAction.Speak(WAKE_REPLY, true))
                } else {
                    phase = Phase.Sending
                    listOf(VoiceAction.Send(event.command))
                }
            } else emptyList()

        // 2026-10-06新增（語音取消導航）：待機或「正在聽」時都接受；先 Stop 關掉辨識器再唸，唸完回待機。
        // 唸／送中（SpeakingAlert／Asking／Sending／SpeakingReply）忽略，跟 ManualSend 一樣不打斷警示語音
        is VoiceEvent.LocalReply -> when (phase) {
            Phase.Idle, Phase.ListeningFirst, Phase.ListeningFollowup, Phase.ManualListening, Phase.WakeGreeting -> {
                awaitingNavAnswer = false
                lastConversationOver = true
                phase = Phase.SpeakingReply
                listOf(VoiceAction.Stop, VoiceAction.Speak(event.text, false))
            }
            else -> emptyList()
        }

        is VoiceEvent.ManualStop -> {
            // 任何階段都能停：安全閥
            awaitingNavAnswer = false
            phase = Phase.Idle
            listOf(VoiceAction.Stop)
        }
    }
}

// 2026-10-03新增（必修1）：哪些 SpeechRecognizer 錯誤碼代表「辨識服務不能用、重試沒意義」→ 改請駕駛打字。
// 為什麼用數字不用 SpeechRecognizer.ERROR_*：這個檔案刻意不碰 Android API（才能用 JUnit 在桌機測）；
// 數字取自 Android 官方常數，ERROR_LANGUAGE_*（12、13）、ERROR_CANNOT_CHECK_SUPPORT（14）是 API 33 才有，用數字就不受 minSdk 26 影響。
// 重試有意義的（6 沒聽到聲音、7 沒辨識出內容、8 辨識器忙）刻意不在名單內，仍走 HeardNothing 的重問機制。
// 1=NETWORK_TIMEOUT 2=NETWORK 3=AUDIO(麥克風壞) 4=SERVER 9=INSUFFICIENT_PERMISSIONS 10=TOO_MANY_REQUESTS
// 11=SERVER_DISCONNECTED 12=LANGUAGE_NOT_SUPPORTED 13=LANGUAGE_UNAVAILABLE 14=CANNOT_CHECK_SUPPORT
fun isSttUnavailableError(error: Int): Boolean = error in setOf(1, 2, 3, 4, 9, 10, 11, 12, 13, 14)

// 2026-10-06新增（模擬器實測）：「偏好離線」的那一次失敗在 語言不支援(12)／語言包不可用(13)／伺服器錯(4) 時，
// 不該直接判定「辨識服務壞掉」，而是改成線上辨識再試一次——離線優先、沒有就連網，才是 Hybrid 的意思。
// 只有第一次（preferredOffline=true）才重試，重試後仍失敗就照原本流程退回文字框，不會無限重試
val SPEECH_ERRORS_RETRY_ONLINE = setOf(4, 12, 13)

fun shouldRetrySpeechOnline(error: Int, preferredOffline: Boolean): Boolean =
    preferredOffline && error in SPEECH_ERRORS_RETRY_ONLINE

// 2026-10-03新增（必修3）：送 /respond 前先唸的簡短確認句。放在純 Kotlin 檔案，測試才抓得到
const val ACK_PHRASE = "好，我查一下"
/** 2026-10-18新增（使用者：不要每句都說「我查一下」）：送出後等這麼久還沒回覆才唸確認句（毫秒）。快路徑 0.1 秒就回，不會唸到 */
const val ACK_DELAY_MS = 800L
