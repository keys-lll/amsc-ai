# 2026-10-05新增：開放問題「雲端與本地賽跑」的單元測試（用假的 cloud_fn／local_fn，不連網路）
import time

from brain2.responder import answer_open_question


def _slow(seconds, text):
    def fn(reply_text, poi_context=None):
        time.sleep(seconds)
        return text

    return fn


def _boom(reply_text, poi_context=None):
    raise ConnectionError("cloud down")


def test_cloud_slow_within_limit_local_faster_still_returns_cloud():
    # 雲端優先：雲端慢但在上限內，即使本地更早完成也用雲端
    r = answer_open_question("q", cloud_fn=_slow(0.6, "雲端答"), local_fn=_slow(0.1, "本地答"), timeout=1.5, budget=3.0)
    assert r == {"message": "雲端答", "source": "cloud"}


def test_cloud_over_limit_local_fast_returns_local_within_budget():
    started = time.monotonic()
    r = answer_open_question("q", cloud_fn=_slow(5, "雲端答"), local_fn=_slow(0.3, "本地答"), timeout=0.5, budget=2.0)
    assert r == {"message": "本地答", "source": "local"}
    assert time.monotonic() - started <= 2.0 + 0.3


def test_local_slow_cloud_fast_returns_cloud():
    r = answer_open_question("q", cloud_fn=_slow(0.1, "雲端答"), local_fn=_slow(1.0, "本地答"), budget=3.0)
    assert r == {"message": "雲端答", "source": "cloud"}


def test_cloud_exception_returns_local():
    r = answer_open_question("q", cloud_fn=_boom, local_fn=_slow(0.2, "本地答"), budget=3.0)
    assert r == {"message": "本地答", "source": "local"}


def test_cloud_empty_returns_local():
    r = answer_open_question("q", cloud_fn=_slow(0.0, "  "), local_fn=_slow(0.2, "本地答"), budget=3.0)
    assert r["source"] == "local"


def test_both_slow_returns_none_within_budget():
    started = time.monotonic()
    r = answer_open_question("q", cloud_fn=_slow(3, "c"), local_fn=_slow(3, "l"), timeout=2.5, budget=0.6)
    elapsed = time.monotonic() - started
    assert r is None
    assert elapsed < 0.6 + 0.3


def test_both_fail_returns_none():
    assert answer_open_question("q", cloud_fn=_boom, local_fn=_boom, budget=2.0) is None


def test_cloud_unavailable_only_local_called_with_full_budget():
    calls = []

    def local(reply_text, poi_context=None):
        calls.append(reply_text)
        time.sleep(0.5)
        return "本地答"

    # 單次 timeout 0.2 小於本地耗時；有 budget 時本地可用滿剩餘預算，仍要答得出來
    r = answer_open_question("q", cloud_fn=None, local_fn=local, timeout=0.2, budget=2.0)
    assert r == {"message": "本地答", "source": "local"}
    assert calls == ["q"]


def test_timeout_does_not_fire_hard_timeout_hook(monkeypatch):
    import brain2.responder as responder

    fired = []
    monkeypatch.setattr(responder, "HARD_TIMEOUT_HOOK", lambda s: fired.append(s))
    answer_open_question("q", cloud_fn=_slow(2, "c"), local_fn=None, budget=0.3)
    assert fired == []
