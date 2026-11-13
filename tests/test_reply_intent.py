import pytest

from brain2 import reply_intent
from brain2.reply_intent import classify_reply, classify_reply_detailed, classify_reply_racing


def test_classify_reply_detailed_wraps_local_classifier(monkeypatch):
    # 2026-10-01新增（§3.3）：意圖判定改用本地分類器，不再問 Ollama；這裡把分類器換成假的
    monkeypatch.setattr(reply_intent, "classify", lambda text: ("need_rest", 0.93))
    assert classify_reply_detailed("我好累") == {
        "intent": "need_rest",
        "confidence": 0.93,
        "normalized_text": None,
        "safety_reason": None,
    }


def test_classify_reply_returns_only_the_label(monkeypatch):
    monkeypatch.setattr(reply_intent, "classify", lambda text: ("fine", 0.8))
    assert classify_reply("沒事") == "fine"


def test_racing_uses_local_result_without_calling_cloud():
    cloud_calls = []

    def cloud(text):
        cloud_calls.append(text)
        return "fine"

    result = classify_reply_racing(
        "我好累", cloud_fn=cloud, local_fn=lambda text: {"intent": "need_rest", "confidence": 0.9}
    )
    assert result == {"message": "need_rest", "source": "local", "confidence": 0.9}
    assert cloud_calls == []


def test_racing_asks_cloud_when_local_is_unclear():
    result = classify_reply_racing(
        "嗯…", cloud_fn=lambda text: "fine", local_fn=lambda text: {"intent": "unclear", "confidence": 0.4}
    )
    assert result["message"] == "fine"
    assert result["source"] == "cloud"


def test_racing_asks_cloud_when_local_raises():
    def broken_local(text):
        raise ConnectionError("Ollama 沒開")

    result = classify_reply_racing("我好累", cloud_fn=lambda text: "need_rest", local_fn=broken_local)
    assert result == {"message": "need_rest", "source": "cloud", "confidence": 1.0}


def test_racing_returns_local_unclear_when_cloud_unavailable():
    # cloud_fn=None 代表 app.py 判斷雲端目前不可用，不該因此丟掉本地的「不確定」
    result = classify_reply_racing("嗯…", cloud_fn=None, local_fn=lambda text: {"intent": "unclear", "confidence": 0.3})
    assert result == {"message": "unclear", "source": "local", "confidence": 0.3}


def test_racing_returns_local_unclear_when_cloud_also_fails():
    def broken_cloud(text):
        raise ConnectionError("no internet")

    result = classify_reply_racing(
        "嗯…", cloud_fn=broken_cloud, local_fn=lambda text: {"intent": "unclear", "confidence": 0.3}
    )
    assert result == {"message": "unclear", "source": "local", "confidence": 0.3}


def test_racing_returns_none_when_everything_fails():
    def broken(text):
        raise ConnectionError("x")

    assert classify_reply_racing("嗯…", cloud_fn=broken, local_fn=broken) is None


def test_cloud_unclear_counts_as_confidence_zero():
    result = classify_reply_racing(
        "嗯…", cloud_fn=lambda text: "unclear", local_fn=lambda text: {"intent": "unclear", "confidence": 0.3}
    )
    # 雲端也說不清楚：來源記雲端（它真的答了），信心 0 讓 HMI 知道這是猜的
    assert result == {"message": "unclear", "source": "cloud", "confidence": 0.0}


@pytest.mark.parametrize("text", ["嗯", "喔…", "嗯嗯啊啊", "好", "  。 "])
def test_filler_and_very_short_replies_are_unclear_without_classifier(monkeypatch, text):
    # I1：極短句／純語助詞直接 unclear，不呼叫分類器
    def must_not_call(t):
        raise AssertionError("不該呼叫分類器")

    monkeypatch.setattr(reply_intent, "classify", must_not_call)
    # 2026-10-03修正（最終體檢 M2）：多一個 rule="filler" 標記，讓 racing 不去問雲端
    assert classify_reply_detailed(text) == {"intent": "unclear", "confidence": 0.0, "rule": "filler"}


def test_normal_sentence_still_goes_to_classifier(monkeypatch):
    called = []
    monkeypatch.setattr(reply_intent, "classify", lambda t: called.append(t) or ("need_rest", 0.9))
    assert classify_reply_detailed("我好累")["intent"] == "need_rest"
    assert called == ["我好累"]


# --- 2026-10-02新增（意圖保險）：糾錯字典＋安全關鍵字覆蓋 ---


def test_detailed_normalizes_before_classifier_and_reports_it(monkeypatch):
    seen = []
    monkeypatch.setattr(reply_intent, "classify", lambda t: seen.append(t) or ("need_rest", 0.9))
    result = classify_reply_detailed("我很壘")
    assert seen == ["我很累"]  # 分類器收到的是糾錯後的句子
    assert result["normalized_text"] == "我很累"


def test_detailed_normalized_text_is_none_when_unchanged(monkeypatch):
    monkeypatch.setattr(reply_intent, "classify", lambda t: ("fine", 0.9))
    assert classify_reply_detailed("沒事")["normalized_text"] is None


def test_detailed_applies_safety_override(monkeypatch):
    monkeypatch.setattr(reply_intent, "classify", lambda t: ("fine", 0.8))
    result = classify_reply_detailed("還好啦，就是有點想睡")
    assert result["intent"] == "need_rest"
    assert result["safety_reason"] == "想睡"


def test_detailed_safety_runs_on_normalized_text(monkeypatch):
    # 「想誰」糾錯成「想睡」之後才會被安全關鍵字抓到
    monkeypatch.setattr(reply_intent, "classify", lambda t: ("unclear", 0.4))
    result = classify_reply_detailed("還好，有點想誰")
    assert result["intent"] == "need_rest"
    assert result["confidence"] == 0.6


def test_racing_marks_source_local_plus_safety():
    result = classify_reply_racing(
        "還好啦，有點想睡",
        cloud_fn=None,
        local_fn=lambda t: {"intent": "need_rest", "confidence": 0.6, "normalized_text": None, "safety_reason": "想睡"},
    )
    assert result == {"message": "need_rest", "source": "local+safety", "confidence": 0.6}


def test_racing_reports_normalized_text_only_when_changed():
    result = classify_reply_racing("我很壘", cloud_fn=None, local_fn=lambda t: {"intent": "need_rest", "confidence": 0.9})
    assert result["normalized_text"] == "我很累"


def test_racing_sends_normalized_text_to_cloud():
    seen = []
    result = classify_reply_racing(
        "我很壘",
        cloud_fn=lambda t: seen.append(t) or "need_rest",
        local_fn=lambda t: {"intent": "unclear", "confidence": 0.3},
    )
    assert seen == ["我很累"]
    assert result["source"] == "cloud"
    assert result["normalized_text"] == "我很累"


def test_racing_cloud_fine_with_strong_fatigue_word_is_overridden():
    result = classify_reply_racing(
        "還好啦，就是有點想睡",
        cloud_fn=lambda t: "fine",
        local_fn=lambda t: {"intent": "unclear", "confidence": 0.3},
    )
    assert result == {"message": "need_rest", "source": "cloud+safety", "confidence": 1.0}


def test_racing_cloud_question_is_not_overridden():
    result = classify_reply_racing(
        "我有點想睡，附近有休息站嗎",
        cloud_fn=lambda t: "question",
        local_fn=lambda t: {"intent": "unclear", "confidence": 0.3},
    )
    assert result["message"] == "question"
    assert result["source"] == "cloud"


def test_racing_cloud_override_works_when_local_raises():
    def broken_local(text):
        raise ConnectionError("Ollama 沒開")

    result = classify_reply_racing("還好，有點想誰", cloud_fn=lambda t: "fine", local_fn=broken_local)
    assert result["message"] == "need_rest"
    assert result["source"] == "cloud+safety"


# ---- 2026-10-03修正（終審 I-1）：分類器掛掉時安全覆蓋仍要執行
def test_racing_safety_override_runs_when_local_and_cloud_both_fail():
    def broken(text):
        raise ReadTimeout_("embedding timeout")

    result = classify_reply_racing("我好想睡", cloud_fn=broken, local_fn=broken)
    assert result["message"] == "need_rest" and result["source"] == "safety"
    assert result["confidence"] >= 0.6


def test_racing_safety_override_runs_when_local_fails_and_no_cloud():
    def broken(text):
        raise ReadTimeout_("embedding timeout")

    result = classify_reply_racing("眼皮好重快撐不住了", cloud_fn=None, local_fn=broken)
    assert result["message"] == "need_rest" and result["source"] == "safety"


def test_racing_without_fatigue_words_still_none_when_everything_fails():
    def broken(text):
        raise ReadTimeout_("x")

    assert classify_reply_racing("嗯…", cloud_fn=broken, local_fn=broken) is None
    assert classify_reply_racing("今天天氣不錯", cloud_fn=None, local_fn=broken) is None


class ReadTimeout_(Exception):
    pass
