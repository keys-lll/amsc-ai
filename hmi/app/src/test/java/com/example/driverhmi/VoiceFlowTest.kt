package com.example.driverhmi

import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test

// 2026-10-02新增（設計文件§3.1、§3.2）：VoiceFlow 純狀態機的單元測試（不需要 Android）
class VoiceFlowTest {

    private val ask = "請問您還好嗎？"
    private fun urgent(ep: Int, msg: String = "警告") = VoiceEvent.Status(ep, "urgent", msg)

    // 把流程推進到「第一次聆聽中」(ListeningFirst)，後面的測試共用
    private fun toListeningFirst(f: VoiceFlow, ep: Int = 1) {
        f.handle(urgent(ep)); f.handle(VoiceEvent.SpeakDone); f.handle(VoiceEvent.SpeakDone)
    }

    // 把流程推進到「回覆唸完」前一刻：Heard → Replied(over=false)
    private fun replyNotOver(f: VoiceFlow) {
        f.handle(VoiceEvent.Heard("我很累"))
        f.handle(VoiceEvent.Replied("要不要休息？", false, false))
    }

    // ① 新 urgent episode：唸警示 → 問 → 聽
    @Test fun newUrgentEpisodeSpeaksAsksListens() {
        val f = VoiceFlow()
        assertEquals(listOf(VoiceAction.Stop, VoiceAction.PlayUrgentTone, VoiceAction.Speak("警告", false)), f.handle(urgent(1)))
        assertEquals(Phase.SpeakingAlert, f.phase)
        assertEquals(listOf(VoiceAction.Speak(ask, true)), f.handle(VoiceEvent.SpeakDone))
        assertEquals(Phase.Asking, f.phase)
        assertEquals(listOf<VoiceAction>(VoiceAction.Listen), f.handle(VoiceEvent.SpeakDone))
        assertEquals(Phase.ListeningFirst, f.phase)
    }

    // ② 同 episode 第二個 Status 不重複觸發；非 urgent 也忽略
    @Test fun sameEpisodeStatusIgnored() {
        val f = VoiceFlow()
        f.handle(urgent(1))
        assertEquals(emptyList<VoiceAction>(), f.handle(urgent(1)))
        assertEquals(emptyList<VoiceAction>(), f.handle(VoiceEvent.Status(2, "normal", "x")))
        assertEquals(Phase.SpeakingAlert, f.phase)
        assertEquals(1, f.currentEpisode)
    }

    // ③ 第一次沒聽到重問 5 次，第 6 次放棄
    @Test fun firstAskRetriesThenGivesUp() {
        val f = VoiceFlow()
        toListeningFirst(f)
        repeat(5) {
            assertEquals(listOf(VoiceAction.Speak(ask, true)), f.handle(VoiceEvent.HeardNothing))
            assertEquals(Phase.Asking, f.phase)
            assertEquals(listOf<VoiceAction>(VoiceAction.Listen), f.handle(VoiceEvent.SpeakDone))
            assertEquals(Phase.ListeningFirst, f.phase)
        }
        assertEquals(emptyList<VoiceAction>(), f.handle(VoiceEvent.HeardNothing))
        assertEquals(Phase.Idle, f.phase)
        assertTrue(f.gaveUp)
    }

    // ④ conversation_over=false 再聽一次；=true 結束
    @Test fun conversationOverControlsFollowup() {
        val f = VoiceFlow()
        toListeningFirst(f)
        assertEquals(listOf<VoiceAction>(VoiceAction.Send("我很累")), f.handle(VoiceEvent.Heard("我很累")))
        assertEquals(Phase.Sending, f.phase)
        assertEquals(listOf<VoiceAction>(VoiceAction.Speak("要不要休息？", true)),
            f.handle(VoiceEvent.Replied("要不要休息？", false, false)))
        assertEquals(Phase.SpeakingReply, f.phase)
        assertEquals(listOf<VoiceAction>(VoiceAction.Listen), f.handle(VoiceEvent.SpeakDone))
        assertEquals(Phase.ListeningFollowup, f.phase)
        // 追問輪聽到 → 送出 → over=true → 唸完回 Idle
        f.handle(VoiceEvent.Heard("好"))
        assertEquals(listOf<VoiceAction>(VoiceAction.Speak("再見", false)),
            f.handle(VoiceEvent.Replied("再見", false, true)))
        assertEquals(emptyList<VoiceAction>(), f.handle(VoiceEvent.SpeakDone))
        assertEquals(Phase.Idle, f.phase)
    }

    // ⑤ 追問輪沒聽到就結束（不重試）
    @Test fun followupHeardNothingEnds() {
        val f = VoiceFlow()
        toListeningFirst(f)
        replyNotOver(f)
        f.handle(VoiceEvent.SpeakDone)
        assertEquals(Phase.ListeningFollowup, f.phase)
        assertEquals(emptyList<VoiceAction>(), f.handle(VoiceEvent.HeardNothing))
        assertEquals(Phase.Idle, f.phase)
    }

    // ⑥ alert_sound=true 多一個 PlayAlertSound（排在 Speak 前面）
    @Test fun alertSoundAddsPlayAlertSound() {
        val f = VoiceFlow()
        toListeningFirst(f)
        f.handle(VoiceEvent.Heard("我想睡"))
        assertEquals(
            listOf(VoiceAction.PlayAlertSound, VoiceAction.Speak("請靠邊停車", false)),
            f.handle(VoiceEvent.Replied("請靠邊停車", true, true))
        )
    }

    // ⑦ 對話中來新 episode：Stop 並重來，且重試計數歸零
    @Test fun newEpisodeInterruptsConversation() {
        val f = VoiceFlow()
        toListeningFirst(f, 1)
        // 2026-10-02修正（T4 審查）：先讓 episode 1 真的重問過一次，之後才驗證「新 episode 會歸零」
        f.handle(VoiceEvent.HeardNothing)          // ListeningFirst → Asking，firstAskRetries = 1
        f.handle(VoiceEvent.SpeakDone)             // Asking → ListeningFirst
        assertEquals(1, f.firstAskRetries)
        replyNotOver(f)
        assertEquals(Phase.SpeakingReply, f.phase)
        // 2026-10-06改：對話中不打斷——新 urgent 先延後，等這輪對話結束（回到待機）才補發
        assertTrue(f.handle(urgent(2, "新警告")).isEmpty())
        assertEquals(Phase.SpeakingReply, f.phase)
        assertEquals(1, f.currentEpisode)
        assertTrue(f.hasPendingUrgent)
        f.handle(VoiceEvent.SpeakDone)              // SpeakingReply → ListeningFollowup（over=false）
        assertEquals(listOf(VoiceAction.Stop, VoiceAction.PlayUrgentTone, VoiceAction.Speak("新警告", false)), f.handle(VoiceEvent.HeardNothing))
        assertEquals(Phase.SpeakingAlert, f.phase)
        assertEquals(2, f.currentEpisode)
        assertFalse(f.hasPendingUrgent)
        // 2026-10-02修正（T4）：新 episode 重置重問計數與放棄旗標
        assertEquals(0, f.firstAskRetries)
        assertFalse(f.gaveUp)
        assertEquals(listOf(VoiceAction.Speak(ask, true)), f.handle(VoiceEvent.SpeakDone))
        // 舊回覆遲到：不在 Sending，被忽略
        assertEquals(emptyList<VoiceAction>(), f.handle(VoiceEvent.Replied("舊", false, false)))
    }

    // ⑧ 手動🎤：Idle 可用；流程中 ManualStop 會停
    @Test fun manualStartAndStop() {
        val f = VoiceFlow()
        assertEquals(listOf<VoiceAction>(VoiceAction.Listen), f.handle(VoiceEvent.ManualStart))
        assertEquals(Phase.ManualListening, f.phase)
        assertEquals(listOf<VoiceAction>(VoiceAction.Send("你好")), f.handle(VoiceEvent.Heard("你好")))
        f.handle(VoiceEvent.SendFailed)
        assertEquals(Phase.Idle, f.phase)
        // 流程進行中：ManualStart 不打斷，ManualStop 停止
        f.handle(urgent(1))
        assertEquals(emptyList<VoiceAction>(), f.handle(VoiceEvent.ManualStart))
        assertEquals(listOf<VoiceAction>(VoiceAction.Stop), f.handle(VoiceEvent.ManualStop))
        assertEquals(Phase.Idle, f.phase)
    }

    // 2026-10-02修正（T4）：文字框送出走同一條流程，回覆被唸、並依 conversation_over 結束
    @Test fun manualSendSpeaksReplyAndFollowsConversationOver() {
        val f = VoiceFlow()
        assertEquals(listOf<VoiceAction>(VoiceAction.Send("我好累")), f.handle(VoiceEvent.ManualSend("我好累")))
        assertEquals(Phase.Sending, f.phase)
        assertEquals(listOf<VoiceAction>(VoiceAction.Speak("建議休息", false)),
            f.handle(VoiceEvent.Replied("建議休息", false, true)))
        assertEquals(Phase.SpeakingReply, f.phase)
        assertEquals(emptyList<VoiceAction>(), f.handle(VoiceEvent.SpeakDone))
        assertEquals(Phase.Idle, f.phase)
    }

    // ---- 2026-10-03新增（導航）----
    private fun toSending(f: VoiceFlow) { f.handle(VoiceEvent.ManualSend("我想休息")) }
    private val rest = NavDestination(name = "國道休息站", lat = 24.1234, lon = 120.5678, poi_type = "rest_area")

    // ⑨ start 帶座標：唸完話後發 StartNavigation(destination)
    @Test fun navigationStartWithCoordinates() {
        val f = VoiceFlow()
        toSending(f)
        assertEquals(
            listOf(VoiceAction.Speak("好的，開始導航", false), VoiceAction.StartNavigation(rest)),
            f.handle(VoiceEvent.Replied("好的，開始導航", false, true, NavigationInfo("start", rest)))
        )
        assertEquals(Phase.SpeakingReply, f.phase)
    }

    // ⑩ start 只有 query（沒座標）：一樣開導航
    @Test fun navigationStartWithQueryOnly() {
        val f = VoiceFlow()
        toSending(f)
        val dest = NavDestination(name = "台中車站", query = "台中車站")
        assertEquals(
            listOf(VoiceAction.Speak("好", false), VoiceAction.StartNavigation(dest)),
            f.handle(VoiceEvent.Replied("好", false, true, NavigationInfo("start", dest)))
        )
    }

    // start 但目的地資訊不足（無座標、無地名）：不開地圖，只唸話
    @Test fun navigationStartWithoutUsableDestinationIsIgnored() {
        val f = VoiceFlow()
        toSending(f)
        assertEquals(
            listOf<VoiceAction>(VoiceAction.Speak("好", false)),
            f.handle(VoiceEvent.Replied("好", false, true, NavigationInfo("start", NavDestination())))
        )
    }

    // ⑪ cancel：只唸話，不發任何導航動作（審查 I-2：cancel 也可能是拒絕換點提議，不能清導航狀態）
    @Test fun navigationCancel() {
        val f = VoiceFlow()
        toSending(f)
        assertEquals(
            listOf<VoiceAction>(VoiceAction.Speak("好的，請注意行車安全。", false)),
            f.handle(VoiceEvent.Replied("好的，請注意行車安全。", false, true, NavigationInfo("cancel", null)))
        )
    }

    // ⑫ propose：不開導航，conversation_over=false → 唸完繼續聽
    @Test fun navigationProposeKeepsListening() {
        val f = VoiceFlow()
        toSending(f)
        assertEquals(
            listOf<VoiceAction>(VoiceAction.Speak("最近的休息站在前方，要導航嗎？", true)),
            f.handle(VoiceEvent.Replied("最近的休息站在前方，要導航嗎？", false, false, NavigationInfo("propose", rest)))
        )
        assertEquals(listOf<VoiceAction>(VoiceAction.Listen), f.handle(VoiceEvent.SpeakDone))
        assertEquals(Phase.ListeningFollowup, f.phase)
    }

    // ask_destination 同 propose：不特別處理，繼續聽
    @Test fun navigationAskDestinationKeepsListening() {
        val f = VoiceFlow()
        toSending(f)
        assertEquals(
            listOf<VoiceAction>(VoiceAction.Speak("好的，要改去哪裡？", true)),
            f.handle(VoiceEvent.Replied("好的，要改去哪裡？", false, false, NavigationInfo("ask_destination", null)))
        )
        assertEquals(listOf<VoiceAction>(VoiceAction.Listen), f.handle(VoiceEvent.SpeakDone))
    }

    // 不在 Sending 時遲到的 start 回覆要丟掉，不能亂開地圖
    @Test fun lateNavigationStartIsDropped() {
        val f = VoiceFlow()
        assertEquals(emptyList<VoiceAction>(),
            f.handle(VoiceEvent.Replied("好", false, true, NavigationInfo("start", rest))))
    }

    // ======== 2026-10-03新增（下載即用）：navigation.action × conversation_over 完整轉移 ========
    private fun reply(f: VoiceFlow, action: String?, over: Boolean, dest: NavDestination? = null, msg: String = "答") =
        f.handle(VoiceEvent.Replied(msg, false, over, action?.let { NavigationInfo(it, dest) }))

    // 一律從 ManualSend 進入 Sending，再餵 Replied；表格逐一驗證「動作清單＋下一階段＋唸完後的下一步」
    @Test fun transitionTableForEveryNavigationActionAndOverFlag() {
        data class Case(val action: String?, val over: Boolean, val dest: NavDestination?,
                        val expectNav: Boolean, val expectListenAfter: Boolean)
        val cases = listOf(
            Case(null, true, null, false, false),
            Case(null, false, null, false, true),
            Case("start", true, rest, true, false),
            Case("start", false, rest, true, true),          // 延伸模式 over=false：仍要續聽
            Case("cancel", true, null, false, false),
            Case("cancel", false, null, false, true),
            Case("propose", false, rest, false, true),
            Case("propose", true, rest, false, true),        // 契約外的 true：保險強制續聽
            Case("ask_destination", false, null, false, true),
            Case("ask_destination", true, null, false, true) // 契約外的 true：保險強制續聽
        )
        for (c in cases) {
            val f = VoiceFlow()
            toSending(f)
            val actions = reply(f, c.action, c.over, c.dest)
            assertEquals("$c nav", c.expectNav, actions.any { it is VoiceAction.StartNavigation })
            assertEquals("$c speak", 1, actions.count { it is VoiceAction.Speak })
            assertEquals("$c phase", Phase.SpeakingReply, f.phase)
            val after = f.handle(VoiceEvent.SpeakDone)
            if (c.expectListenAfter) {
                assertEquals("$c listen", listOf<VoiceAction>(VoiceAction.Listen), after)
                assertEquals(Phase.ListeningFollowup, f.phase)
            } else {
                assertEquals("$c idle", emptyList<VoiceAction>(), after)
                assertEquals(Phase.Idle, f.phase)
            }
        }
    }

    // ask_destination → 唸「要改去哪裡」→ 再聽 → 聽到地名 → 再送出 → start 開導航
    @Test fun askDestinationThenListenThenStart() {
        val f = VoiceFlow()
        toSending(f)
        reply(f, "ask_destination", false, null, "好的，要改去哪裡？")
        f.handle(VoiceEvent.SpeakDone)
        assertEquals(listOf<VoiceAction>(VoiceAction.Send("台中車站")), f.handle(VoiceEvent.Heard("台中車站")))
        val dest = NavDestination(name = "台中車站", query = "台中車站")
        assertEquals(listOf(VoiceAction.Speak("好", false), VoiceAction.StartNavigation(dest)),
            reply(f, "start", true, dest, "好"))
    }

    // 等導航回答時沒聽到：最多再聽 2 次，第 3 次才放棄回待機
    @Test fun navAnswerSilenceRetriesTwiceThenIdle() {
        val f = VoiceFlow()
        toSending(f)
        reply(f, "propose", false, rest)
        f.handle(VoiceEvent.SpeakDone)
        repeat(VoiceFlow.MAX_NAV_FOLLOWUP_RETRIES) {
            assertEquals(listOf<VoiceAction>(VoiceAction.Listen), f.handle(VoiceEvent.HeardNothing))
            assertEquals(Phase.ListeningFollowup, f.phase)
        }
        assertEquals(emptyList<VoiceAction>(), f.handle(VoiceEvent.HeardNothing))
        assertEquals(Phase.Idle, f.phase)
    }

    // 一般追問（沒有導航問題）沒聽到：維持原行為，直接回待機、不重聽
    @Test fun plainFollowupSilenceStillEndsImmediately() {
        val f = VoiceFlow()
        toSending(f)
        reply(f, null, false)
        f.handle(VoiceEvent.SpeakDone)
        assertEquals(emptyList<VoiceAction>(), f.handle(VoiceEvent.HeardNothing))
        assertEquals(Phase.Idle, f.phase)
    }

    // 重聽期間聽到了就正常送出，且重試計數會在下一次 Replied 歸零
    @Test fun navRetryCounterResetsOnNextReply() {
        val f = VoiceFlow()
        toSending(f)
        reply(f, "propose", false, rest)
        f.handle(VoiceEvent.SpeakDone)
        f.handle(VoiceEvent.HeardNothing)
        assertEquals(1, f.navFollowupRetries)
        f.handle(VoiceEvent.Heard("換加油站"))
        reply(f, "propose", false, rest)
        assertEquals(0, f.navFollowupRetries)
    }

    // 送出失敗後：下一輪「一般追問」沒聽到要直接結束（走 ListeningFollowup 路徑，才真的測到 awaitingNavAnswer 被清）
    @Test fun sendFailedClearsAwaitingNav() {
        val f = VoiceFlow()
        toSending(f)
        reply(f, "propose", false, rest)
        f.handle(VoiceEvent.SpeakDone)                 // → ListeningFollowup
        f.handle(VoiceEvent.Heard("好"))                // → Sending
        f.handle(VoiceEvent.SendFailed)                // → Idle，旗標應清掉
        // 重新進入 Sending，拿到「沒有 navigation」的追問回覆，再進 ListeningFollowup
        toSending(f)
        reply(f, null, false)
        f.handle(VoiceEvent.SpeakDone)
        assertEquals(Phase.ListeningFollowup, f.phase)
        assertEquals(emptyList<VoiceAction>(), f.handle(VoiceEvent.HeardNothing)) // 不重聽
        assertEquals(Phase.Idle, f.phase)
    }

    // 導航提議等待中來新 urgent：Stop 並重來；舊回覆遲到被丟掉；重試計數歸零
    @Test fun newUrgentInterruptsPendingProposal() {
        val f = VoiceFlow()
        f.handle(urgent(1)); f.handle(VoiceEvent.SpeakDone); f.handle(VoiceEvent.SpeakDone)
        f.handle(VoiceEvent.Heard("我累了"))
        reply(f, "propose", false, rest)
        f.handle(VoiceEvent.SpeakDone)
        f.handle(VoiceEvent.HeardNothing)
        assertEquals(Phase.ListeningFollowup, f.phase)
        // 2026-10-06改：等導航回答時也不打斷；延後到重聽用完回到待機才補發
        assertTrue(f.handle(urgent(2, "新警告")).isEmpty())
        assertEquals(Phase.ListeningFollowup, f.phase)
        f.handle(VoiceEvent.HeardNothing)           // 第 2 次重聽
        assertEquals(listOf(VoiceAction.Stop, VoiceAction.PlayUrgentTone, VoiceAction.Speak("新警告", false)), f.handle(VoiceEvent.HeardNothing))
        assertEquals(0, f.navFollowupRetries)
        assertEquals(Phase.SpeakingAlert, f.phase)
        // 新 episode 之後的一般追問不能被舊的「等導航回答」影響
        f.handle(VoiceEvent.SpeakDone); f.handle(VoiceEvent.SpeakDone)
        f.handle(VoiceEvent.Heard("沒事")); reply(f, null, false)
        f.handle(VoiceEvent.SpeakDone)
        assertEquals(emptyList<VoiceAction>(), f.handle(VoiceEvent.HeardNothing))
    }

    // 導航中（start 之後回到 Idle）來新 urgent：照常打斷、唸警示、問「還好嗎」
    @Test fun newUrgentWhileNavigatingIdleStartsFreshEpisode() {
        val f = VoiceFlow()
        f.handle(urgent(1)); f.handle(VoiceEvent.SpeakDone); f.handle(VoiceEvent.SpeakDone)
        f.handle(VoiceEvent.Heard("好"))
        reply(f, "start", true, rest)
        f.handle(VoiceEvent.SpeakDone)
        assertEquals(Phase.Idle, f.phase)
        assertEquals(listOf(VoiceAction.Stop, VoiceAction.PlayUrgentTone, VoiceAction.Speak("再次警告", false)), f.handle(urgent(2, "再次警告")))
        assertEquals(listOf(VoiceAction.Speak(ask, true)), f.handle(VoiceEvent.SpeakDone))
    }

    // 導航回覆在 Sending 之外（被取消後遲到）一律丟掉，不開地圖
    @Test fun lateProposeAndAskDestinationAreDropped() {
        val f = VoiceFlow()
        assertEquals(emptyList<VoiceAction>(), reply(f, "propose", false, rest))
        assertEquals(emptyList<VoiceAction>(), reply(f, "ask_destination", false))
        assertEquals(Phase.Idle, f.phase)
    }

    // 等導航回答時按「結束」：Stop 回待機；之後重新走到 ListeningFollowup，沒聽到不能再被舊旗標多重聽
    @Test fun manualStopClearsAwaitingNav() {
        val f = VoiceFlow()
        toSending(f)
        reply(f, "propose", false, rest)
        f.handle(VoiceEvent.SpeakDone)                 // ListeningFollowup，等導航回答
        assertEquals(listOf<VoiceAction>(VoiceAction.Stop), f.handle(VoiceEvent.ManualStop))
        assertEquals(Phase.Idle, f.phase)
        toSending(f)
        reply(f, null, false)
        f.handle(VoiceEvent.SpeakDone)
        assertEquals(emptyList<VoiceAction>(), f.handle(VoiceEvent.HeardNothing))
        assertEquals(Phase.Idle, f.phase)
    }

    // ======== 來源提示（預設關）========
    @Test fun sourceCueOffByDefault() {
        val f = VoiceFlow()
        assertEquals(listOf(VoiceAction.Stop, VoiceAction.PlayUrgentTone, VoiceAction.Speak("警告", false)),
            f.handle(VoiceEvent.Status(1, "urgent", "警告", "cloud")))
    }

    @Test fun sourceCueOnPrefixesCloudAndLocalOnly() {
        val cases = listOf("cloud" to "雲端，警告", "local" to "本地，警告", "template" to "警告", "" to "警告", "???" to "警告")
        for ((src, expected) in cases) {
            val f = VoiceFlow(sourceCueEnabled = true)
            assertEquals(src, listOf(VoiceAction.Stop, VoiceAction.PlayUrgentTone, VoiceAction.Speak(expected, false)),
                f.handle(VoiceEvent.Status(1, "urgent", "警告", src)))
        }
    }

    // 來源提示只影響警示，不影響「請問您還好嗎？」與回覆
    @Test fun sourceCueDoesNotTouchAskPrompt() {
        val f = VoiceFlow(sourceCueEnabled = true)
        f.handle(VoiceEvent.Status(1, "urgent", "警告", "cloud"))
        assertEquals(listOf(VoiceAction.Speak(ask, true)), f.handle(VoiceEvent.SpeakDone))
    }

    // ======== 2026-10-03新增（必修1）：辨識失敗 → 退回文字輸入 ========
    // 辨識服務不能用（斷網等）：不重問、回待機；之後打字送出走同一條 Send 流程
    @Test fun sttUnavailableGoesIdleWithoutReaskThenTypedSendWorks() {
        val f = VoiceFlow()
        toListeningFirst(f)
        assertEquals(Phase.ListeningFirst, f.phase)
        assertEquals(emptyList<VoiceAction>(), f.handle(VoiceEvent.SttUnavailable))
        assertEquals(Phase.Idle, f.phase)
        assertTrue(f.gaveUp)
        assertEquals(0, f.firstAskRetries) // 沒有進入重問迴圈
        assertEquals(listOf<VoiceAction>(VoiceAction.Send("我好累")), f.handle(VoiceEvent.ManualSend("我好累")))
        assertEquals(Phase.Sending, f.phase)
        assertEquals(listOf<VoiceAction>(VoiceAction.Speak("建議休息", false)),
            f.handle(VoiceEvent.Replied("建議休息", false, true)))
    }

    // 後續輪／手動聆聽時遇到不可用，同樣回待機（不論是否在等導航回答）
    @Test fun sttUnavailableInFollowupAndManualListeningGoesIdle() {
        val f = VoiceFlow()
        toListeningFirst(f)
        replyNotOver(f)
        f.handle(VoiceEvent.SpeakDone)
        assertEquals(Phase.ListeningFollowup, f.phase)
        assertEquals(emptyList<VoiceAction>(), f.handle(VoiceEvent.SttUnavailable))
        assertEquals(Phase.Idle, f.phase)
        f.handle(VoiceEvent.ManualStart)
        assertEquals(Phase.ManualListening, f.phase)
        assertEquals(emptyList<VoiceAction>(), f.handle(VoiceEvent.SttUnavailable))
        assertEquals(Phase.Idle, f.phase)
    }

    // 不在「聽」的階段收到遲到的 SttUnavailable：一律忽略（不能把唸警示中的流程踢回待機）
    @Test fun sttUnavailableIgnoredOutsideListening() {
        val f = VoiceFlow()
        f.handle(urgent(1))
        assertEquals(Phase.SpeakingAlert, f.phase)
        assertEquals(emptyList<VoiceAction>(), f.handle(VoiceEvent.SttUnavailable))
        assertEquals(Phase.SpeakingAlert, f.phase)
        assertEquals(emptyList<VoiceAction>(), VoiceFlow().handle(VoiceEvent.SttUnavailable))
    }

    // 重聽迴圈中（辨識一直 NO_MATCH）駕駛改打字：先 Stop 關辨識器再 Send，並進入 Sending
    @Test fun typedSendDuringListeningStopsRecognizerThenSends() {
        for (setup in listOf<(VoiceFlow) -> Unit>(
            { f -> toListeningFirst(f) },
            { f -> toListeningFirst(f); replyNotOver(f); f.handle(VoiceEvent.SpeakDone) },
            { f -> f.handle(VoiceEvent.ManualStart) }
        )) {
            val f = VoiceFlow()
            setup(f)
            assertEquals(listOf(VoiceAction.Stop, VoiceAction.Send("我想休息")), f.handle(VoiceEvent.ManualSend("我想休息")))
            assertEquals(Phase.Sending, f.phase)
        }
    }

    // 打字不得打斷警示語音／問句／等回覆／唸回覆（避免吃字與互搶）；空白不送
    @Test fun typedSendIgnoredWhileSpeakingOrSending() {
        val f = VoiceFlow()
        f.handle(urgent(1))
        assertEquals(emptyList<VoiceAction>(), f.handle(VoiceEvent.ManualSend("我好累")))
        assertEquals(Phase.SpeakingAlert, f.phase)
        f.handle(VoiceEvent.SpeakDone)
        assertEquals(Phase.Asking, f.phase)
        assertEquals(emptyList<VoiceAction>(), f.handle(VoiceEvent.ManualSend("我好累")))
        f.handle(VoiceEvent.SpeakDone)
        assertEquals(emptyList<VoiceAction>(), f.handle(VoiceEvent.ManualSend("   ")))
        assertEquals(Phase.ListeningFirst, f.phase)
        f.handle(VoiceEvent.Heard("累"))
        assertEquals(Phase.Sending, f.phase)
        assertEquals(emptyList<VoiceAction>(), f.handle(VoiceEvent.ManualSend("再一句")))
        f.handle(VoiceEvent.Replied("休息", false, true))
        assertEquals(Phase.SpeakingReply, f.phase)
        assertEquals(emptyList<VoiceAction>(), f.handle(VoiceEvent.ManualSend("再一句")))
    }

    // 錯誤碼分類：網路／伺服器／語言包／麥克風／權限 → 不可用；沒聽到、沒辨識出、忙碌 → 可重試
    @Test fun sttErrorCodeClassification() {
        for (code in listOf(1, 2, 3, 4, 9, 10, 11, 12, 13, 14)) assertTrue("code $code", isSttUnavailableError(code))
        for (code in listOf(5, 6, 7, 8)) assertFalse("code $code", isSttUnavailableError(code))
    }

    // 必修3：確認句固定文字（MainActivity 的 speakAck 唸這個）
    // 2026-10-06新增（喚醒詞）：待機聽到「小安」→ 唸「我在，請說」→ 唸完開始聽 → 聽到就送
    @Test fun wakeWordAloneGreetsThenListens() {
        val f = VoiceFlow()
        assertEquals(listOf<VoiceAction>(VoiceAction.Speak(WAKE_REPLY, true)), f.handle(VoiceEvent.WakeWord("")))
        assertEquals(Phase.WakeGreeting, f.phase)
        assertEquals(listOf<VoiceAction>(VoiceAction.Listen), f.handle(VoiceEvent.SpeakDone))
        assertEquals(Phase.ManualListening, f.phase)
        assertEquals(listOf<VoiceAction>(VoiceAction.Send("我好累")), f.handle(VoiceEvent.Heard("我好累")))
        assertEquals(Phase.Sending, f.phase)
    }

    // 「小安，我好累」一句講完 → 直接送，不再問
    @Test fun wakeWordWithCommandSendsDirectly() {
        val f = VoiceFlow()
        assertEquals(listOf<VoiceAction>(VoiceAction.Send("我好累")), f.handle(VoiceEvent.WakeWord("我好累")))
        assertEquals(Phase.Sending, f.phase)
    }

    // 流程進行中的喚醒詞忽略（警示語音不能被打斷）；喚醒後沒聽到 → 回待機
    @Test fun wakeWordIgnoredOutsideIdleAndSilenceAfterGreetingGoesIdle() {
        val f = VoiceFlow()
        f.handle(urgent(1))
        assertTrue(f.handle(VoiceEvent.WakeWord("")).isEmpty())
        assertEquals(Phase.SpeakingAlert, f.phase)

        val g = VoiceFlow()
        g.handle(VoiceEvent.WakeWord("")); g.handle(VoiceEvent.SpeakDone)
        assertTrue(g.handle(VoiceEvent.HeardNothing).isEmpty())
        assertEquals(Phase.Idle, g.phase)
    }

    // 「我在，請說」期間來的新 urgent 也延後；沒聽到回待機時補發
    @Test fun urgentDuringWakeGreetingIsDeferred() {
        val f = VoiceFlow()
        f.handle(VoiceEvent.WakeWord(""))
        assertTrue(f.handle(urgent(1)).isEmpty())
        assertEquals(Phase.WakeGreeting, f.phase)
        f.handle(VoiceEvent.SpeakDone) // → ManualListening
        assertEquals(listOf(VoiceAction.Stop, VoiceAction.PlayUrgentTone, VoiceAction.Speak("警告", false)), f.handle(VoiceEvent.HeardNothing))
        assertEquals(Phase.SpeakingAlert, f.phase)
    }

    // 2026-10-06新增：延後期間警示解除（priority 變 none）→ 延後的警示作廢，回待機後什麼都不唸
    @Test fun deferredUrgentDroppedWhenCleared() {
        val f = VoiceFlow()
        toListeningFirst(f, 1)
        assertTrue(f.handle(urgent(2, "新警告")).isEmpty())
        assertTrue(f.hasPendingUrgent)
        assertTrue(f.handle(VoiceEvent.Status(2, "none", "")).isEmpty())
        assertFalse(f.hasPendingUrgent)
        f.handle(VoiceEvent.ManualStop)
        assertEquals(Phase.Idle, f.phase)
        assertEquals(1, f.currentEpisode)
    }

    // 2026-10-06新增：送出中／唸回覆中延後；回覆唸完（對話結束）立刻補發，動作接在後面
    @Test fun deferredUrgentFiresRightAfterReplyEnds() {
        val f = VoiceFlow()
        toListeningFirst(f, 1)
        f.handle(VoiceEvent.Heard("我沒事"))
        assertEquals(Phase.Sending, f.phase)
        assertTrue(f.handle(urgent(2, "新警告")).isEmpty())
        f.handle(VoiceEvent.Replied("好的", false, true))
        assertEquals(Phase.SpeakingReply, f.phase)
        assertEquals(listOf(VoiceAction.Stop, VoiceAction.PlayUrgentTone, VoiceAction.Speak("新警告", false)), f.handle(VoiceEvent.SpeakDone))
        assertEquals(Phase.SpeakingAlert, f.phase)
        assertEquals(2, f.currentEpisode)
    }

    // 警示本身（唸警示／問還好嗎）仍可被更新的警示直接接手
    @Test fun newerUrgentStillReplacesAlertInProgress() {
        val f = VoiceFlow()
        f.handle(urgent(1)); f.handle(VoiceEvent.SpeakDone) // Asking
        assertEquals(listOf(VoiceAction.Stop, VoiceAction.PlayUrgentTone, VoiceAction.Speak("更急", false)), f.handle(urgent(2, "更急")))
        assertEquals(2, f.currentEpisode)
    }

    // 2026-10-06新增（語音取消導航）：本機回一句 → Stop＋Speak → 唸完回待機、不再聽
    @Test fun localReplySpeaksThenIdle() {
        val f = VoiceFlow()
        f.handle(VoiceEvent.WakeWord("")); f.handle(VoiceEvent.SpeakDone) // ManualListening
        assertEquals(listOf(VoiceAction.Stop, VoiceAction.Speak(CANCEL_NAV_REPLY, false)), f.handle(VoiceEvent.LocalReply(CANCEL_NAV_REPLY)))
        assertEquals(Phase.SpeakingReply, f.phase)
        assertTrue(f.handle(VoiceEvent.SpeakDone).isEmpty())
        assertEquals(Phase.Idle, f.phase)
    }

    // 等導航回答時說「取消導航」→ 本機回覆並清掉「等導航回答」旗標；唸／送中則忽略
    @Test fun localReplyClearsAwaitingNavAndIgnoredWhileSpeaking() {
        val f = VoiceFlow()
        toListeningFirst(f)
        f.handle(VoiceEvent.Heard("我好累"))
        f.handle(VoiceEvent.Replied("要不要去休息站？", false, false, NavigationInfo("propose", NavDestination("休息站", 1.0, 1.0))))
        assertTrue(f.handle(VoiceEvent.LocalReply("x")).isEmpty()) // SpeakingReply 中忽略
        f.handle(VoiceEvent.SpeakDone) // → ListeningFollowup（等導航回答）
        assertEquals(Phase.ListeningFollowup, f.phase)
        assertEquals(listOf(VoiceAction.Stop, VoiceAction.Speak(CANCEL_NAV_REPLY, false)), f.handle(VoiceEvent.LocalReply(CANCEL_NAV_REPLY)))
        f.handle(VoiceEvent.SpeakDone)
        assertEquals(Phase.Idle, f.phase)
        // 之後沒聽到不會再進導航重聽（旗標已清）
        assertTrue(f.handle(VoiceEvent.HeardNothing).isEmpty())
        assertEquals(Phase.Idle, f.phase)
    }

    @Test fun ackPhraseIsFixed() {
        assertEquals("好，我查一下", ACK_PHRASE)
    }
}


// 2026-10-06新增：離線語音包不可用時改線上重試一次的規則
class SpeechOnlineRetryTest {
    @org.junit.Test fun retriesOnlineOnlyOnceForLanguageOrServerErrors() {
        org.junit.Assert.assertTrue(shouldRetrySpeechOnline(13, preferredOffline = true))
        org.junit.Assert.assertTrue(shouldRetrySpeechOnline(12, preferredOffline = true))
        org.junit.Assert.assertTrue(shouldRetrySpeechOnline(4, preferredOffline = true))
        org.junit.Assert.assertFalse(shouldRetrySpeechOnline(13, preferredOffline = false))  // 已經是線上了，不再重試
        org.junit.Assert.assertFalse(shouldRetrySpeechOnline(7, preferredOffline = true))    // 沒聽到內容：交給重問流程
        org.junit.Assert.assertFalse(shouldRetrySpeechOnline(9, preferredOffline = true))    // 沒權限：不是換線上能解的
    }
}
