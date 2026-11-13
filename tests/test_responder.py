import time

import brain2.responder as responder_module
from brain2.responder import answer_open_question, generate_followup_message, generate_message


def test_none_priority_skips_everything():
    # priority 是 "none" 代表根本沒事，直接跳過、回傳空訊息
    result = generate_message(priority="none", signal_type="drowsiness")
    assert result["message"] == ""
    assert result["source"] == "template"


def test_uses_cloud_when_available():
    # fake_cloud 是我們「假裝」的雲端函式，不會真的連網路，
    # 只是回傳一句固定的話，用來測試「雲端成功時，就直接用雲端的結果」這條路徑
    def fake_cloud(priority, signal_type):
        return "雲端生成的句子"

    result = generate_message(priority="urgent", signal_type="drowsiness", cloud_fn=fake_cloud)
    assert result["message"] == "雲端生成的句子"
    assert result["source"] == "cloud"


def test_falls_back_to_local_when_cloud_fails():
    def broken_cloud(priority, signal_type):
        raise ConnectionError("no internet")

    def fake_local(priority, signal_type):
        return "本地生成的句子"

    result = generate_message(
        priority="urgent", signal_type="drowsiness", cloud_fn=broken_cloud, local_fn=fake_local
    )
    assert result["message"] == "本地生成的句子"
    assert result["source"] == "local"


def test_falls_back_to_local_when_cloud_hangs_past_hard_timeout(monkeypatch):
    # 2026-09-29新增：實測發現雲端SDK自己設定的逾時不可靠（伺服器慢慢回應時
    # 有時候不會準時放棄），所以在 _try_in_order 外層加了一層「硬性等待上限」
    # （HARD_TIMEOUT_SECONDS）。這裡把上限調成0.1秒（測試不想真的等25秒），
    # 讓cloud_fn故意睡超過這個時間，驗證：不管cloud_fn內部卡多久，
    # generate_message都會在硬性上限那一刻就放棄、改用local_fn的結果，
    # 不是傻傻等cloud_fn自己決定要不要回應
    monkeypatch.setattr(responder_module, "HARD_TIMEOUT_SECONDS", 0.1)

    def hanging_cloud(priority, signal_type):
        time.sleep(2)
        return "雲端太慢了，不應該用到這句"

    def fake_local(priority, signal_type):
        return "本地生成的句子"

    start = time.monotonic()
    result = generate_message(
        priority="urgent", signal_type="drowsiness", cloud_fn=hanging_cloud, local_fn=fake_local
    )
    elapsed = time.monotonic() - start

    assert result["message"] == "本地生成的句子"
    assert result["source"] == "local"
    # 一定要遠小於cloud_fn實際卡住的2秒，證明是硬性上限生效、不是真的等它跑完
    assert elapsed < 1.0


def test_falls_back_to_template_when_both_fail():
    def broken_cloud(priority, signal_type):
        raise ConnectionError("no internet")

    def broken_local(priority, signal_type):
        raise ConnectionError("ollama not running")

    result = generate_message(
        priority="urgent", signal_type="drowsiness", cloud_fn=broken_cloud, local_fn=broken_local
    )
    assert "疲勞閉眼" in result["message"]
    assert result["source"] == "template"


def test_falls_back_to_template_when_no_functions_given():
    result = generate_message(priority="urgent", signal_type="drowsiness")
    assert "疲勞閉眼" in result["message"]
    assert result["source"] == "template"


def test_does_not_call_local_when_cloud_succeeds():
    # 2026-09-24 改成單純「照順序試」：先試雲端，雲端成功就直接用，
    # 根本不會去呼叫本地——不再是「兩個同時跑、雲端優先」，是純粹的順序執行，
    # 行為更直覺：雲端沒接，本地才上場
    calls = {"local": 0}

    def fake_cloud(priority, signal_type):
        return "雲端生成的句子"

    def counting_local(priority, signal_type):
        calls["local"] += 1
        return "本地生成的句子"

    result = generate_message(
        priority="urgent", signal_type="drowsiness", cloud_fn=fake_cloud, local_fn=counting_local
    )
    assert result["message"] == "雲端生成的句子"
    assert result["source"] == "cloud"
    assert calls["local"] == 0


def test_followup_uses_cloud_when_available():
    # 2026-09-23新增：多輪對話的追問句一樣走「雲端／本地賽跑」，
    # 跟 generate_message 共用同一套race機制，只是函式簽名是 (reply_text) -> str
    def fake_cloud(reply_text):
        return f"雲端追問：{reply_text}"

    result = generate_followup_message("喔...我不知道耶", cloud_fn=fake_cloud)
    assert result["message"] == "雲端追問：喔...我不知道耶"
    assert result["source"] == "cloud"


def test_followup_falls_back_to_local_when_cloud_fails():
    def broken_cloud(reply_text):
        raise ConnectionError("no internet")

    def fake_local(reply_text):
        return "本地生成的追問"

    result = generate_followup_message(
        "喔...我不知道耶", cloud_fn=broken_cloud, local_fn=fake_local
    )
    assert result["message"] == "本地生成的追問"
    assert result["source"] == "local"


def test_followup_returns_none_when_everything_fails():
    # 跟 generate_message 不一樣：這裡沒有「固定範本」可以兜底生成內容，
    # 全部失敗時回傳 None，呼叫方（app.py）自己決定要用哪句保底文字
    def broken_cloud(reply_text):
        raise ConnectionError("no internet")

    result = generate_followup_message("喔...我不知道耶", cloud_fn=broken_cloud)
    assert result is None


def test_followup_returns_none_when_no_functions_given():
    result = generate_followup_message("喔...我不知道耶")
    assert result is None


def test_open_question_uses_cloud_when_available():
    # 2026-09-23新增：「延伸模式」開放問答一樣走雲端／本地賽跑。
    # 2026-09-29改：cloud_fn/local_fn現在要接受poi_context這個關鍵字參數
    # （app.py用nearby_stops_client查到的真實POI資料，沒查到就是None）
    def fake_cloud(reply_text, poi_context=None):
        return f"雲端回答：{reply_text}"

    result = answer_open_question("休息站還有多遠", cloud_fn=fake_cloud)
    assert result["message"] == "雲端回答：休息站還有多遠"
    assert result["source"] == "cloud"


def test_open_question_passes_poi_context_to_cloud_fn():
    # 2026-09-29新增：驗證app.py查到的真實POI資料真的有轉給cloud_fn，
    # 不是被responder.py吞掉
    captured = {}

    def fake_cloud(reply_text, poi_context=None):
        captured["poi_context"] = poi_context
        return "雲端回答"

    answer_open_question("附近有加油站嗎", cloud_fn=fake_cloud, poi_context="最近的加油站是中油站，地址：中山路1號")
    assert captured["poi_context"] == "最近的加油站是中油站，地址：中山路1號"


def test_open_question_falls_back_to_local_when_cloud_fails():
    def broken_cloud(reply_text, poi_context=None):
        raise ConnectionError("no internet")

    def fake_local(reply_text, poi_context=None):
        return "本地生成的回答"

    result = answer_open_question("休息站還有多遠", cloud_fn=broken_cloud, local_fn=fake_local)
    assert result["message"] == "本地生成的回答"
    assert result["source"] == "local"


def test_open_question_returns_none_when_everything_fails():
    def broken_cloud(reply_text, poi_context=None):
        raise ConnectionError("no internet")

    result = answer_open_question("休息站還有多遠", cloud_fn=broken_cloud)
    assert result is None


# ---- 2026-10-03修正（駕駛實測 D-5a／D-5b）
def test_responder_strips_source_tag_from_ai_message():
    from brain2.responder import generate_message

    result = generate_message("urgent", "drowsiness", cloud_fn=lambda p, s: "請靠邊休息 (雲端語音)")
    assert result == {"message": "請靠邊休息", "source": "cloud"}
    result = generate_message("urgent", "drowsiness", cloud_fn=None, local_fn=lambda p, s: "請靠邊休息（本地語音）")
    assert result["message"] == "請靠邊休息"


def test_responder_uses_template_when_ai_sentence_longer_than_35_chars():
    from brain2.responder import MAX_REPLY_CHARS, generate_message

    long_text = "前" * (MAX_REPLY_CHARS + 1)
    result = generate_message("urgent", "drowsiness", cloud_fn=lambda p, s: long_text)
    assert result["source"] == "template" and long_text not in result["message"]
    ok = "前" * MAX_REPLY_CHARS
    assert generate_message("urgent", "drowsiness", cloud_fn=lambda p, s: ok)["message"] == ok  # 剛好 35 字不算超過


def test_followup_too_long_is_rejected_without_blaming_the_source():
    from brain2.responder import generate_followup_message

    result = generate_followup_message("嗯", cloud_fn=lambda r: "長" * 40)
    assert result["message"] is None and result["source"] == "cloud" and result["rejected"] == "too_long"


def test_environmental_too_long_falls_back_to_rule_message():
    from brain2.responder import generate_environmental_message

    result = generate_environmental_message("夜間請小心", cloud_fn=lambda r: "長" * 40)
    assert result == {"message": "夜間請小心", "source": "template"}


def test_prompts_ask_for_25_chars_and_no_source_tag():
    from brain2 import cloud_client, local_client

    prompts = [
        cloud_client.build_prompt("urgent", "drowsiness"),
        cloud_client.build_followup_prompt("嗯"),
        cloud_client.build_open_question_prompt("附近有什麼"),
        cloud_client.build_environmental_prompt("夜間"),
        local_client.build_prompt("urgent", "drowsiness"),
    ]
    for prompt in prompts:
        assert "25 字以內" in prompt
        assert "(雲端語音)" not in prompt and "(本地語音)" not in prompt
