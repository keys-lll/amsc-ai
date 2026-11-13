import socket

import pytest

from brain2.local_agent import decide_escalation


def _ollama_is_running() -> bool:
    try:
        with socket.create_connection(("localhost", 11434), timeout=1):
            return True
    except OSError:
        return False


def test_urgent_priority_passes_through_unchanged():
    # 情境：已經是 urgent 了，沒有「升級」的空間，Agent 不需要介入，
    # 這裡不需要真的呼叫 Ollama，函式應該直接短路回傳原本的等級
    result = decide_escalation(priority="urgent", signal_type="drowsiness", duration_sec=10)
    assert result == "urgent"


def test_none_priority_passes_through_unchanged():
    # 情境：根本沒偵測到任何訊號，沒有什麼好升級的
    result = decide_escalation(priority="none", signal_type="drowsiness", duration_sec=0)
    assert result == "none"


@pytest.mark.skipif(not _ollama_is_running(), reason="Ollama 沒有在本機執行，跳過這個測試")
def test_normal_priority_returns_valid_escalation_decision():
    # 情境：normal 才是 Agent 真正要介入判斷的情況，
    # 這裡不檢查「一定要升級」或「一定要維持」（AI 的判斷本身可能因情境而異），
    # 只檢查回傳值必須是這兩個合法值其中之一，不能是別的亂七八糟的字串
    result = decide_escalation(priority="normal", signal_type="yawning", duration_sec=10)
    assert result in ("normal", "urgent")
