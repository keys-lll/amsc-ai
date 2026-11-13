from brain2.conversation_agent import MAX_TURNS, decide_conversation_step


def test_need_rest_intent_includes_stop_info_and_ends_conversation():
    # 情境：意圖明確是「需要休息」，把查到的休息站資訊放進訊息，對話結束
    result = decide_conversation_step("need_rest", turn=1, stop_info="最近的超商是全家便利商店")
    assert "全家便利商店" in result["message"]
    assert result["alert_sound"] is False
    assert result["conversation_over"] is True


def test_need_rest_intent_degrades_gracefully_without_stop_info():
    # 情境：休息站查詢失敗（斷網/鏡像站不穩），還是要正常回應，只是內容變通用建議
    result = decide_conversation_step("need_rest", turn=1, stop_info=None)
    assert len(result["message"]) > 0
    assert result["conversation_over"] is True


def test_fine_intent_still_triggers_alert_sound_as_safety_reminder():
    # 情境：駕駛說「沒關係很好」，但系統剛剛才真的偵測到疲勞徵兆，
    # 不能因為駕駛自己說沒事就完全放鬆戒心，還是要配警示音提醒
    result = decide_conversation_step("fine", turn=1, stop_info=None)
    assert result["alert_sound"] is True
    assert result["conversation_over"] is True
    assert len(result["message"]) > 0


def test_unclear_intent_triggers_followup_without_alert_sound():
    # 情境：駕駛回答含糊、答非所問，agent 要主動追問一次，對話還沒結束
    result = decide_conversation_step("unclear", turn=1, stop_info=None)
    assert result["conversation_over"] is False
    assert result["alert_sound"] is False
    assert len(result["message"]) > 0


def test_unclear_intent_forced_to_end_after_max_turns():
    # 情境：含糊回答已經追問到輪數上限，不能無限問下去，
    # 強制用保底安全訊息結束，並且配警示音（安全優先）
    result = decide_conversation_step("unclear", turn=MAX_TURNS, stop_info=None)
    assert result["conversation_over"] is True
    assert result["alert_sound"] is True
    assert len(result["message"]) > 0


def test_need_rest_with_rest_stop_proposes_navigation_and_keeps_listening():
    # 2026-10-02新增（導航）：查到休息站 → 提議導航，對話不結束
    dest = {"name": "全家", "lat": 23.7, "lon": 120.5, "query": None, "distance_m": 800, "poi_type": "convenience"}
    result = decide_conversation_step("need_rest", turn=1, stop_info="最近的超商是全家", rest_stop=dest)
    assert "要導航過去嗎" in result["message"] and "0.8 公里" in result["message"]
    assert result["conversation_over"] is False and result["alert_sound"] is False
    assert result["navigation"] == {"action": "propose", "destination": dest}


def test_need_rest_without_rest_stop_keeps_old_behaviour():
    result = decide_conversation_step("need_rest", turn=1, stop_info="最近的超商是全家", rest_stop=None)
    assert result["conversation_over"] is True and "navigation" not in result
