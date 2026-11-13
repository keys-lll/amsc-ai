import os

import pytest

from brain2.cloud_client import (
    answer_open_question_cloud,
    build_followup_prompt,
    build_intent_prompt,
    build_open_question_prompt,
    build_prompt,
    call_cloud_api,
    classify_reply_cloud,
    generate_followup_cloud,
)


# 跟 test_local_client.py 用同樣的邏輯：沒有金鑰就跳過，不報錯，
# 這樣隊友在自己電腦上沒設定 GEMINI_API_KEY 也能正常跑完整套測試
@pytest.mark.network
@pytest.mark.skipif(
    not os.environ.get("GEMINI_API_KEY"), reason="沒有設定 GEMINI_API_KEY，跳過這個測試"
)
def test_call_cloud_api_returns_nonempty_string():
    # 這是一次「真的」呼叫，會真的打去 Google 的 Gemini 伺服器，
    # 依序試過 CLOUD_MODELS 清單裡的模型，只要有一個成功就算過。
    # 用預設 timeout（20秒／模型）即可——不用像單一模型時代那樣刻意放寬，
    # 因為現在有多個模型接力，單一模型運氣不好也還有後面的機會
    result = call_cloud_api(priority="urgent", signal_type="drowsiness")
    # 只檢查「有沒有真的回傳一段非空文字」，AI 生成的確切內容每次可能不同
    assert isinstance(result, str)
    assert len(result) > 0


def test_build_prompt_includes_time_risk_note_at_night():
    # 傳入 hour=3，不用真的等到凌晨 3 點才能測試「深夜高風險」的文字有沒有被接進去
    prompt = build_prompt(priority="urgent", signal_type="drowsiness", hour=3)
    assert "凌晨疲勞駕駛高風險時段" in prompt


def test_build_prompt_excludes_time_risk_note_during_day():
    # 傳入 hour=14（下午2點），確認白天不會被塞進「凌晨高風險」這句不相關的話
    prompt = build_prompt(priority="urgent", signal_type="drowsiness", hour=14)
    assert "凌晨疲勞駕駛高風險時段" not in prompt


def test_build_followup_prompt_includes_driver_reply():
    # 2026-09-23新增：多輪對話追問句改成AI生成，提示詞裡要把駕駛實際講的話
    # 帶進去，AI才知道要針對「這句含糊的話」去追問，不是憑空亂問
    prompt = build_followup_prompt("喔...我不知道耶")
    assert "喔...我不知道耶" in prompt


@pytest.mark.network
@pytest.mark.skipif(
    not os.environ.get("GEMINI_API_KEY"), reason="沒有設定 GEMINI_API_KEY，跳過這個測試"
)
def test_generate_followup_cloud_returns_nonempty_string():
    # 跟 test_call_cloud_api_returns_nonempty_string 同樣邏輯，這是真的呼叫，
    # 只檢查有沒有真的回傳非空文字
    result = generate_followup_cloud("喔...我不知道耶")
    assert isinstance(result, str)
    assert len(result) > 0


def test_build_intent_prompt_includes_driver_reply():
    prompt = build_intent_prompt("我覺得有點累")
    assert "我覺得有點累" in prompt


def test_build_intent_prompt_offers_question_option():
    # 2026-10-01新增（§3.3）：本地分類器有 question 類，雲端備援也要能答同一套四種結果
    prompt = build_intent_prompt("附近有廁所嗎")
    assert "在問問題" in prompt


def test_classify_reply_cloud_maps_question_wording(monkeypatch):
    import brain2.cloud_client as cloud_module

    monkeypatch.setattr(cloud_module, "_try_cloud_models_in_order", lambda prompt, timeout: "在問問題")
    assert cloud_module.classify_reply_cloud("附近有廁所嗎") == "question"


@pytest.mark.network
@pytest.mark.skipif(
    not os.environ.get("GEMINI_API_KEY"), reason="沒有設定 GEMINI_API_KEY，跳過這個測試"
)
def test_classify_reply_cloud_returns_valid_category():
    # 情境：明確表達累了，雲端版本也應該判斷成 need_rest，
    # 跟本地版本（test_reply_intent.py）驗證的是同一件事，只是換雲端跑
    result = classify_reply_cloud("我覺得有點累，想休息一下")
    assert result in ("need_rest", "fine", "question", "unclear")


def test_build_open_question_prompt_includes_driver_question():
    prompt = build_open_question_prompt("休息站還有多遠")
    assert "休息站還有多遠" in prompt


@pytest.mark.network
@pytest.mark.skipif(
    not os.environ.get("GEMINI_API_KEY"), reason="沒有設定 GEMINI_API_KEY，跳過這個測試"
)
def test_answer_open_question_cloud_returns_nonempty_string():
    result = answer_open_question_cloud("休息站還有多遠")
    assert isinstance(result, str)
    assert len(result) > 0


def test_build_prompt_tells_model_the_time_of_day():
    # 2026-10-17新增（決賽前實測）：晚上 7 點 Gemini 回「陽光暖容易眼皮沉」，因為提示詞只有天氣沒有時段。
    # 現在提示詞永遠帶「現在是夜間／上午／下午 N 點」，白天晚上不能再搞混
    assert "現在是夜間19點" in build_prompt(priority="urgent", signal_type="drowsiness", hour=19)
    assert "現在是上午9點" in build_prompt(priority="normal", signal_type="yawning", hour=9)
    assert "現在是下午14點" in build_prompt(priority="urgent", signal_type="drowsiness", hour=14)
