import socket

import pytest

from brain2.local_client import (
    answer_open_question_local,
    build_followup_prompt,
    build_open_question_prompt,
    build_prompt,
    call_ollama,
    generate_followup_local,
    get_reference_guideline,
)


def _ollama_is_running() -> bool:
    # 嘗試對 11434 這個埠號建立連線，連得上代表 Ollama 服務有在跑
    try:
        with socket.create_connection(("localhost", 11434), timeout=1):
            return True
    except OSError:
        return False


# 如果 Ollama 沒有在本機執行，就跳過這個測試而不是報錯失敗，
# 這樣隊友在他們自己電腦上跑測試時，不會因為沒裝 Ollama 而卡住整個測試流程
@pytest.mark.skipif(not _ollama_is_running(), reason="Ollama 沒有在本機執行，跳過這個測試")
def test_call_ollama_returns_nonempty_string():
    # 這是一次「真的」呼叫，會真的問本地的 qwen3-vl-2b 一句話
    # 用 timeout=40 給多一點緩衝（跟雲端測試在同一個 pytest 流程裡跑，
    # 偶爾會互相搶資源變慢，這裡刻意放寬，正式的 20 秒設定不受影響）
    result = call_ollama(priority="urgent", signal_type="drowsiness", timeout=40)
    # 只檢查「有沒有真的回傳一段非空文字」，AI 生成的確切內容每次可能不同
    assert isinstance(result, str)
    assert len(result) > 0


@pytest.mark.skipif(not _ollama_is_running(), reason="Ollama 沒有在本機執行，跳過這個測試")
def test_build_prompt_includes_relevant_safety_guideline():
    # 情境：閉眼疲勞訊號，知識庫裡對應的準則是「應立即尋找安全地點停靠休息」
    # 預期：組出來的 prompt 裡要包含這條準則的內容，證明 RAG 查詢真的有接上，
    # 不是只在生成階段憑空亂講
    prompt = build_prompt(priority="urgent", signal_type="drowsiness")
    assert "安全地點停靠休息" in prompt


@pytest.mark.skipif(not _ollama_is_running(), reason="Ollama 沒有在本機執行，跳過這個測試")
def test_get_reference_guideline_returns_matching_guideline():
    # 給展示用的：單獨查出這次配對到的安全準則文字，用來給 API 回應展示證據
    result = get_reference_guideline("drowsiness")
    assert "安全地點停靠休息" in result


def test_build_followup_prompt_includes_driver_reply():
    # 2026-09-23新增：追問句改成AI生成，提示詞要把駕駛實際講的話帶進去
    prompt = build_followup_prompt("喔...我不知道耶")
    assert "喔...我不知道耶" in prompt


@pytest.mark.skipif(not _ollama_is_running(), reason="Ollama 沒有在本機執行，跳過這個測試")
def test_generate_followup_local_returns_nonempty_string():
    result = generate_followup_local("喔...我不知道耶", timeout=40)
    assert isinstance(result, str)
    assert len(result) > 0


def test_build_open_question_prompt_includes_driver_question():
    prompt = build_open_question_prompt("休息站還有多遠")
    assert "休息站還有多遠" in prompt


@pytest.mark.skipif(not _ollama_is_running(), reason="Ollama 沒有在本機執行，跳過這個測試")
def test_answer_open_question_local_returns_nonempty_string():
    result = answer_open_question_local("休息站還有多遠", timeout=40)
    assert isinstance(result, str)
    assert len(result) > 0


def test_generate_and_warmup_carry_keep_alive(monkeypatch):
    """2026-10-05（整合③）：生成與暖機請求都帶 keep_alive，gemma4 才不會每句話都冷啟動。"""
    from brain2 import local_client

    sent = []

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"response": "好"}

    monkeypatch.setattr(local_client.requests, "post", lambda url, json, timeout: sent.append(json) or FakeResponse())
    local_client.call_ollama_generate("你好")
    assert local_client.warm_generate_model() is True
    assert len(sent) == 2
    assert all(payload["keep_alive"] == local_client.OLLAMA_KEEP_ALIVE for payload in sent)
    assert sent[1]["options"] == {"num_predict": 1}


def test_keep_generate_model_warm_sends_keep_alive_without_prompt(monkeypatch):
    """2026-10-05（debug #4）：保溫請求只帶 model＋keep_alive，不帶 prompt（只載入不生成）。"""
    from brain2 import local_client

    sent = []

    class FakeResponse:
        def raise_for_status(self):
            pass

    monkeypatch.setattr(local_client.requests, "post", lambda url, json, timeout: sent.append(json) or FakeResponse())
    assert local_client.keep_generate_model_warm() is True
    assert sent == [{"model": "qwen3-vl-2b", "keep_alive": local_client.OLLAMA_KEEP_ALIVE}]
