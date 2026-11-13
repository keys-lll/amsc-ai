import pytest

from brain2 import navigation as nav


# 2026-10-02新增（導航）：規則分類。每類 ≥5 句台灣口語
@pytest.mark.parametrize("text", ["好", "好啊", "可以", "走吧", "要", "OK", "沒問題", "導航", "帶我去", "好的，麻煩你了"])
def test_confirm_phrases(text):
    assert nav.classify_nav_reply(text)[0] == "confirm"


@pytest.mark.parametrize("text", ["不要", "不用", "不必了", "取消", "算了", "先不要", "不用了，謝謝"])
def test_decline_phrases(text):
    assert nav.classify_nav_reply(text)[0] == "decline"


@pytest.mark.parametrize(
    "text,poi",
    [
        ("換加油站", "fuel"),
        ("我想去超商", "convenience"),
        ("找個廁所", "toilets"),
        ("導航到最近的休息站", "rest_area"),
        ("不要這間，換餐廳", "restaurant"),
        ("我要去藥局", "pharmacy"),
    ],
)
def test_change_type_phrases(text, poi):
    assert nav.classify_nav_reply(text) == ("change_type", poi)


@pytest.mark.parametrize(
    "text,query",
    [
        ("去台中車站", "台中車站"),
        ("我要去逢甲夜市", "逢甲夜市"),
        ("改去高鐵雲林站", "高鐵雲林站"),
        ("換到斗六火車站", "斗六火車站"),
        ("導航到雲科大", "雲科大"),
        ("帶我去彰化基督教醫院", "彰化基督教醫院"),
    ],
)
def test_named_destination_phrases(text, query):
    assert nav.classify_nav_reply(text) == ("named", query)


@pytest.mark.parametrize("text", ["我很累", "好累", "我好想睡", "現在幾點", "去哪裡", "我想去睡覺", "還有多遠", "我想停車休息"])
def test_unrelated_phrases_are_none(text):
    assert nav.classify_nav_reply(text)[0] == "none"


def test_confirm_with_pronoun_destination_is_confirm_not_named():
    assert nav.classify_nav_reply("好，去那邊")[0] == "confirm"


def test_midway_change_detection():
    assert nav.detect_midway_change("換導航到加油站") == ("change_type", "fuel")
    assert nav.detect_midway_change("導航到最近的超商") == ("change_type", "convenience")
    assert nav.detect_midway_change("改去台中車站") == ("named", "台中車站")
    # 沒在等確認時，單獨一句「好」「去超商」不是換點請求
    assert nav.detect_midway_change("好")[0] == "none"
    assert nav.detect_midway_change("附近有超商嗎")[0] == "none"
    assert nav.detect_midway_change("我很累")[0] == "none"


def test_haversine_known_distance():
    # 台北車站到台中車站直線距離約 130 公里
    from brain2.nearby_stops_client import haversine_m

    d = haversine_m(25.0478, 121.5170, 24.1369, 120.6850)
    assert 125_000 < d < 140_000
    assert haversine_m(23.0, 120.0, 23.0, 120.0) == 0


def _dest(name="全家", poi="convenience"):
    return nav.build_destination(name=name, lat=23.7, lon=120.5, distance_m=800, poi_type=poi)


def test_proposal_message_contains_name_distance_and_question():
    msg = nav.rest_stop_proposal_message(_dest())
    assert "全家" in msg and "0.8 公里" in msg and "要導航過去嗎" in msg


def test_waiting_confirm_starts_navigation():
    r = nav.handle_waiting_reply("好", _dest(), 0, lambda t: None)
    assert r["navigation"]["action"] == "start"
    assert r["navigation"]["destination"]["lat"] == 23.7
    assert r["conversation_over"] is True and r["pending"] is None
    assert "開始導航到全家" in r["message"]


def test_waiting_decline_cancels():
    r = nav.handle_waiting_reply("不用了", _dest(), 0, lambda t: None)
    assert r["navigation"]["action"] == "cancel"
    assert r["message"] == "好的，請注意行車安全。" and r["conversation_over"] is True


def test_waiting_change_type_reproposes_and_resets_turns():
    rec = {"name": "中油", "lat": 23.8, "lon": 120.6, "distance_m": 1500, "poi_type": "fuel", "label": "加油站"}
    r = nav.handle_waiting_reply("換加油站", _dest(), 1, lambda t: rec if t == "fuel" else None)
    assert r["navigation"]["action"] == "propose" and r["conversation_over"] is False
    assert "要導航到中油嗎" in r["message"] and r["turns"] == 0 and r["pending"]["name"] == "中油"


def test_waiting_change_type_lookup_miss_keeps_original_proposal():
    pending = _dest()
    r = nav.handle_waiting_reply("換加油站", pending, 0, lambda t: None)
    assert r["navigation"] is None and r["pending"] is pending and r["conversation_over"] is False
    assert "查不到加油站" in r["message"]


def test_waiting_change_type_lookup_exception_is_handled():
    def boom(t):
        raise RuntimeError("net")

    r = nav.handle_waiting_reply("換加油站", _dest(), 0, boom)
    assert r["navigation"] is None and r["pending"] is not None


def test_waiting_named_has_query_and_no_coordinates():
    r = nav.handle_waiting_reply("去台中車站", _dest(), 0, lambda t: None)
    d = r["navigation"]["destination"]
    assert r["navigation"]["action"] == "propose"
    assert d["query"] == "台中車站" and d["lat"] is None and d["lon"] is None
    assert r["message"] == "要導航到『台中車站』嗎？"


def test_waiting_none_not_handled_and_increments_turns():
    # 2026-10-03修正（終審 C-1）：只有「真的聽不懂」（非疲勞）的回話才計輪；原本用「我很累」，
    # 那是把錯誤行為寫成預期
    r = nav.handle_waiting_reply("等一下", _dest(), 0, lambda t: None)
    assert r["handled"] is False and r["turns"] == 1 and r["pending"] is not None


def test_waiting_exceeding_max_turns_ends_with_safe_fallback_and_alarm():
    pending = _dest()
    r1 = nav.handle_waiting_reply("等一下", pending, 0, lambda t: None)
    r2 = nav.handle_waiting_reply("等一下", pending, r1["turns"], lambda t: None)
    assert r2["handled"] is False and r2["turns"] == nav.MAX_NAV_TURNS
    r3 = nav.handle_waiting_reply("等一下", pending, r2["turns"], lambda t: None)
    assert r3["navigation"]["action"] == "cancel" and r3["conversation_over"] is True
    # 收尾是保底安全訊息＋警示音，不是「請注意行車安全」
    assert r3["message"] == nav.SAFE_FALLBACK_MESSAGE and r3["alert_sound"] is True
    assert r3["pending"] is None and r3["turns"] == 0


@pytest.mark.parametrize("text", ["我好睏", "我很累", "撐不住了", "眼皮好重", "我想睡覺", "我不舒服"])
def test_fatigue_replies_never_count_toward_turn_limit(text):
    # C-1：連說很多次疲勞句，輪數不增加、永遠 handled=False（交給意圖／安全路徑）
    turns = 0
    for _ in range(6):
        r = nav.handle_waiting_reply(text, _dest(), turns, lambda t: None)
        assert r["handled"] is False and r["navigation"] is None and r["turns"] == turns
        turns = r["turns"]


def test_midway_change_returns_none_when_not_a_change_request():
    assert nav.handle_midway_change("我很累", lambda t: None) is None


def test_midway_change_type_proposes_and_start_requires_name():
    rec = {"name": "7-11", "lat": 1.0, "lon": 2.0, "distance_m": 300, "poi_type": "convenience", "label": "超商"}
    r = nav.handle_midway_change("導航到最近的超商", lambda t: rec)
    assert r["navigation"]["action"] == "propose" and r["pending"]["name"] == "7-11"
    s = nav.start(nav.destination_from_query("台中車站"))
    assert s["destination"]["name"] and s["destination"]["query"]


def test_find_nearest_poi_record_picks_closest_with_distance(monkeypatch):
    # 2026-10-02新增（導航）：Overpass 回的 5 筆不保證依距離排序，要自己挑最近的；網路全 mock
    from brain2 import nearby_stops_client as client_mod

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"elements": [
                {"lat": 23.80, "lon": 120.60, "tags": {"name": "遠的店"}},
                {"lat": 23.6975, "lon": 120.5225, "tags": {"name": "近的店", "branch": "斗六店"}},
                {"tags": {"name": "沒座標"}},
            ]}

    monkeypatch.setattr(client_mod.requests, "post", lambda *a, **k: FakeResponse())
    client_mod._find_poi_candidates_cached.cache_clear()
    rec = client_mod.find_nearest_poi_record("convenience", lat=23.6969, lon=120.5219)
    assert rec["name"] == "近的店（斗六店）"
    assert 0 < rec["distance_m"] < 200 and rec["poi_type"] == "convenience"
    client_mod._find_poi_candidates_cached.cache_clear()


def test_find_nearest_poi_record_returns_none_when_nothing_nearby(monkeypatch):
    from brain2 import nearby_stops_client as client_mod

    class Empty:
        def raise_for_status(self):
            pass

        def json(self):
            return {"elements": []}

    monkeypatch.setattr(client_mod.requests, "post", lambda *a, **k: Empty())
    client_mod._find_poi_candidates_cached.cache_clear()
    assert client_mod.find_nearest_poi_record("fuel", lat=1.0, lon=2.0) is None
    client_mod._find_poi_candidates_cached.cache_clear()


# ---- 2026-10-02新增（導航 fix round 1）
def test_confirm_accepted_at_round_three_when_proposal_pending():
    r = nav.handle_waiting_reply("好", _dest(), 2, lambda t: None)
    assert r["navigation"]["action"] == "start" and r["conversation_over"] is True


def test_decline_and_change_also_accepted_after_limit_rounds():
    assert nav.handle_waiting_reply("不要", _dest(), 5, lambda t: None)["navigation"]["action"] == "cancel"
    r = nav.handle_waiting_reply("去台中車站", _dest(), 5, lambda t: None)
    assert r["navigation"]["action"] == "propose" and r["turns"] == 0


@pytest.mark.parametrize("text", ["換個目的地", "我要換地方", "改去哪裡", "我想換別的地方"])
def test_bare_change_request_is_ask(text):
    assert nav.classify_nav_reply(text)[0] == "ask"


def test_waiting_bare_change_asks_destination_and_stays_waiting():
    pending = _dest()
    r = nav.handle_waiting_reply("換個目的地", pending, 0, lambda t: None)
    assert r["navigation"] == {"action": "ask_destination", "destination": None}
    assert r["message"] == "好的，要改去哪裡？" and r["conversation_over"] is False
    assert r["asking"] is True and r["pending"] is pending


def test_asking_state_next_reply_parsed_as_type_or_named():
    rec = {"name": "中油", "lat": 1.0, "lon": 2.0, "distance_m": 900, "poi_type": "fuel", "label": "加油站"}
    r = nav.handle_waiting_reply("加油站", _dest(), 1, lambda t: rec, asking=True)
    assert r["navigation"]["action"] == "propose" and r["asking"] is False
    r = nav.handle_waiting_reply("台中車站", _dest(), 1, lambda t: None, asking=True)
    assert r["navigation"]["destination"]["query"] == "台中車站"
    # 問去哪時說「好」沒有可確認的目的地，不能開始導航
    r = nav.handle_waiting_reply("好", _dest(), 0, lambda t: None, asking=True)
    assert r["navigation"]["action"] == "ask_destination"


def test_midway_bare_change_asks_and_next_reply_proposes():
    r = nav.handle_midway_change("我要換地方", lambda t: None)
    assert r["navigation"]["action"] == "ask_destination" and r["asking"] is True and r["pending"] is None
    r2 = nav.handle_waiting_reply("去斗六火車站", None, 0, lambda t: None, asking=True)
    assert r2["navigation"]["destination"]["query"] == "斗六火車站"


def test_named_extraction_runs_normalize_stt(monkeypatch):
    monkeypatch.setattr(nav, "normalize_stt", lambda t: t.replace("鬥六", "斗六"))
    assert nav.classify_nav_reply("去鬥六火車站") == ("named", "斗六火車站")


def test_proposal_wording_matches_found_type():
    rest = nav.build_destination(name="國道服務區", distance_m=500, poi_type="rest_area")
    assert "最近的休息站是國道服務區" in nav.rest_stop_proposal_message(rest)
    assert "最近的超商是全家" in nav.rest_stop_proposal_message(_dest())


# ---- 2026-10-02新增（導航 fix round 2）
@pytest.mark.parametrize("text", ["我不舒服", "我有點頭暈", "眼睛好痠", "我想吐", "看不清楚前面", "我快撐不住了", "有點恍神"])
def test_asking_state_distress_never_becomes_a_place(text):
    r = nav.handle_waiting_reply(text, _dest(), 0, lambda t: None, asking=True)
    assert r["handled"] is False and r["navigation"] is None  # 交回意圖／安全路徑
    assert r["turns"] == 0 and r["asking"] is True  # 疲勞句不計輪


def test_asking_state_toilet_sentence_is_change_type_not_named():
    rec = {"name": "公園廁所", "lat": 1.0, "lon": 2.0, "distance_m": 300, "poi_type": "toilets", "label": "廁所"}
    assert nav.classify_nav_reply("我想去上廁所") == ("change_type", "toilets")
    r = nav.handle_waiting_reply("我想去上廁所", _dest(), 0, lambda t: rec if t == "toilets" else None, asking=True)
    assert r["navigation"]["action"] == "propose" and r["navigation"]["destination"]["poi_type"] == "toilets"


def test_asking_state_unplace_like_reply_asks_again_and_counts_a_round():
    r = nav.handle_waiting_reply("對不起", _dest(), 0, lambda t: None, asking=True)
    assert r["navigation"]["action"] == "ask_destination" and r["message"] == "抱歉，沒聽清楚地點，請再說一次"
    assert r["turns"] == 1 and r["asking"] is True
    r = nav.handle_waiting_reply("我覺得今天天氣真的很不錯對吧", _dest(), 0, lambda t: None, asking=True)
    assert r["message"] == "抱歉，沒聽清楚地點，請再說一次"


def test_looks_like_place():
    assert nav.looks_like_place("台中車站") and nav.looks_like_place("雲科大") and nav.looks_like_place("加油站")
    assert not nav.looks_like_place("我今天想吃牛肉麵很久了")


@pytest.mark.parametrize("text", ["不用擔心我有點睏", "不要緊我只是累", "要不要休息", "不用了但我有點累", "不用擔心"])
def test_decline_is_whole_reply_and_excludes_reassurances(text):
    assert nav.classify_nav_reply(text)[0] != "decline"


@pytest.mark.parametrize("text", ["不用了啦", "嗯，不用", "算了啦", "不要，謝謝", "先不要導航", "不用導航了"])
def test_whole_reply_declines_still_work(text):
    assert nav.classify_nav_reply(text)[0] == "decline"


def test_midway_detection_runs_normalize_stt(monkeypatch):
    monkeypatch.setattr(nav, "normalize_stt", lambda t: t.replace("煥", "換"))
    assert nav.detect_midway_change("煥導航到加油站") == ("change_type", "fuel")


# ---- 2026-10-02新增（導航 fix round 3）
@pytest.mark.parametrize("text", ["我想去睡覺", "好想睡", "去休息一下"])
def test_asking_state_not_a_place_words_route_to_intent_path(text):
    r = nav.handle_waiting_reply(text, _dest(), 0, lambda t: None, asking=True)
    assert r["handled"] is False and r["navigation"] is None and r["asking"] is True


def test_asking_state_my_home_is_unheard_place_not_intent():
    r = nav.handle_waiting_reply("我家", _dest(), 0, lambda t: None, asking=True)
    assert r["handled"] is True and r["message"] == "抱歉，沒聽清楚地點，請再說一次"


@pytest.mark.parametrize("text", ["隨便", "好煩", "要不要"])
def test_asking_state_junk_is_unheard_place(text):
    r = nav.handle_waiting_reply(text, _dest(), 0, lambda t: None, asking=True)
    assert r["message"] == "抱歉，沒聽清楚地點，請再說一次" and r["navigation"]["action"] == "ask_destination"


# ---- 2026-10-03修正（終審 I-2／I-3／I-4）
@pytest.mark.parametrize("text", ["眼皮好重", "不知道", "隨便啦", "都可以", "那邊"])
def test_asking_state_fatigue_and_vague_replies_never_become_place(text):
    r = nav.handle_waiting_reply(text, _dest(), 0, lambda t: None, asking=True)
    assert r["navigation"] is None or r["navigation"]["action"] == "ask_destination"


@pytest.mark.parametrize("text", ["到時候再說", "好，到時候叫我", "到家了", "去你的", "去醫院我胸口好痛", "我要到休息站睡一下"])
def test_absurd_named_places_are_rejected(text):
    assert nav.classify_nav_reply(text)[0] != "named"


def test_distress_sentence_with_destination_goes_to_intent_path():
    r = nav.handle_waiting_reply("去醫院我胸口好痛", _dest(), 0, lambda t: None)
    assert r["handled"] is False


@pytest.mark.parametrize("text", ["我好累，換個地方", "我想換個地方休息", "我換到內線了", "到前面的休息站還有多遠", "我快睡著了去休息站"])
def test_midway_change_does_not_hijack_fatigue_or_non_navigation(text):
    assert nav.detect_midway_change(text)[0] == "none"


def test_midway_change_still_triggers_on_real_requests():
    assert nav.detect_midway_change("去超商")[0] == "change_type"
    assert nav.detect_midway_change("帶我去台中車站") == ("named", "台中車站")
    assert nav.detect_midway_change("換個目的地")[0] == "ask"


# ---- 2026-10-03 fix round 2
@pytest.mark.parametrize("text", ["頭好昏", "有點恍惚", "精神不濟", "一直打哈欠", "眼睛快閉起來了"])
def test_asking_state_new_fatigue_words_go_to_intent_path(text):
    r = nav.handle_waiting_reply(text, _dest(), 0, lambda t: None, asking=True)
    assert r["handled"] is False and r["navigation"] is None


@pytest.mark.parametrize("text", ["都好", "你說呢", "等一下", "沒差", "沒差啦"])
def test_asking_state_vague_replies_ask_again(text):
    r = nav.handle_waiting_reply(text, _dest(), 0, lambda t: None, asking=True)
    assert r["message"] == "抱歉，沒聽清楚地點，請再說一次" and r["navigation"]["action"] == "ask_destination"


def test_place_fallback_removed_only_suffix_or_poi_accepted():
    assert not nav.looks_like_place("都好") and not nav.looks_like_place("下個路口左轉")
    assert nav.looks_like_place("台中車站") and nav.looks_like_place("雲科大") and nav.looks_like_place("加油站")
    assert nav.classify_nav_reply("到下個路口左轉")[0] != "named"
    assert nav.classify_nav_reply("我去店裡買東西")[0] != "named"


@pytest.mark.parametrize("text", ["好，我好累", "好啊，我想休息", "可以，我眼睛快閉起來了", "好，快帶我去休息", "帶我去休息我好睏"])
def test_confirm_first_clause_with_fatigue_starts_with_alarm(text):
    r = nav.handle_waiting_reply(text, _dest(), 0, lambda t: None)
    assert r["navigation"]["action"] == "start" and r["alert_sound"] is True and r["conversation_over"] is True


@pytest.mark.parametrize("text", ["我好累", "好累", "好睏", "好想睡", "我好睏，不要去"])
def test_fatigue_without_confirm_first_clause_still_goes_to_intent(text):
    r = nav.handle_waiting_reply(text, _dest(), 0, lambda t: None)
    assert r["handled"] is False


# ---- 2026-10-03 fix round 2 M-e
@pytest.mark.parametrize("text", ["嗯", "喔", "是喔", "欸", "嗯…", "喔～"])
def test_bare_fillers_reask_and_stay_pending_without_counting(text):
    pending = _dest()
    r = nav.handle_waiting_reply(text, pending, 1, lambda t: None)
    assert r["navigation"]["action"] == "propose" and r["conversation_over"] is False
    assert r["message"] == "請問要導航到全家嗎？說好或不要。"
    assert r["pending"] is pending and r["turns"] == 1


@pytest.mark.parametrize("text", ["嗯好", "好", "好啊", "可以"])
def test_real_confirms_still_start(text):
    r = nav.handle_waiting_reply(text, _dest(), 0, lambda t: None)
    assert r["navigation"]["action"] == "start"


# ---- 2026-10-03 fix round 3
@pytest.mark.parametrize("text", ["好，不用了，我只是有點累", "對，我不想去，好累", "好，算了，我好睏", "好先不要我想休息"])
def test_decline_word_anywhere_blocks_confirm_despite_fatigue(text):
    r = nav.handle_waiting_reply(text, _dest(), 0, lambda t: None)
    assert r["handled"] is False and r["navigation"] is None


@pytest.mark.parametrize("text", ["好我好累", "好啊我想休息", "可以啦我累了", "走吧我很睏", "好那我先休息"])
def test_unpunctuated_confirm_prefix_starts_with_alarm(text):
    r = nav.handle_waiting_reply(text, _dest(), 0, lambda t: None)
    assert r["navigation"]["action"] == "start" and r["alert_sound"] is True


def test_nn_then_fatigue_is_not_a_confirm():
    # 嗯不是確認（M-e），「嗯，我好睏」走意圖流程
    r = nav.handle_waiting_reply("嗯，我好睏", _dest(), 0, lambda t: None)
    assert r["handled"] is False


def test_bare_shi_is_confirm_but_shi_o_is_filler():
    assert nav.handle_waiting_reply("是", _dest(), 0, lambda t: None)["navigation"]["action"] == "start"
    r = nav.handle_waiting_reply("是喔", _dest(), 0, lambda t: None)
    assert r["navigation"]["action"] == "propose" and "說好或不要" in r["message"]


@pytest.mark.parametrize("text", ["精神很差", "精神差", "眼睛好酸", "眼睛酸", "腦袋糊糊的"])
def test_new_strong_fatigue_words_override(text):
    from brain2.intent_safety import safety_override

    assert safety_override(text, "fine", 0.9)[0] == "need_rest"
