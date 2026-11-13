"""Tests for the detector-to-Agent JSON integration."""

import json
import threading

import pytest

from src.integrations.ai_agent_client import (
    AiAgentClient,
    ContinuousDetectionTimer,
    _payload_signature,
    build_detection_payload,
)
import src.integrations.ai_agent_client as client_module


def test_drowsiness_payload_matches_agent_schema():
    payload = build_detection_payload(
        {"is_drowsy": True, "closed_duration_seconds": 4.2},
        {"is_yawning": False},
        {"is_distracted": False},
    )

    assert payload == {
        "signal_type": "drowsiness",
        "detected": True,
        "duration_sec": 4.2,
    }


class FakeClock:
    def __init__(self):
        self.now = 10.0

    def __call__(self):
        return self.now


def test_continuous_timer_keeps_counting_after_detector_becomes_active():
    clock = FakeClock()
    timer = ContinuousDetectionTimer(clock=clock)
    just_triggered = {
        "signal_type": "drowsiness",
        "detected": True,
        "duration_sec": 0.5,
    }

    assert timer.update(just_triggered)["duration_sec"] == pytest.approx(0.5)
    clock.now += 2.6
    assert timer.update(just_triggered)["duration_sec"] == pytest.approx(3.1)


def test_continuous_timer_resets_when_detection_clears():
    clock = FakeClock()
    timer = ContinuousDetectionTimer(clock=clock)
    active = {
        "signal_type": "inattention",
        "detected": True,
        "duration_sec": 1.0,
    }
    clear = {
        "signal_type": "drowsiness",
        "detected": False,
        "duration_sec": 0.0,
    }

    timer.update(active)
    clock.now += 5.0
    assert timer.update(clear)["duration_sec"] == 0.0
    assert timer.update(active)["duration_sec"] == pytest.approx(1.0)


def test_continuous_timer_uses_configured_trigger_not_recovery_timer():
    clock = FakeClock()
    timer = ContinuousDetectionTimer(
        initial_durations={"yawning": 1.2},
        clock=clock,
    )
    detector_recovery_phase = {
        "signal_type": "yawning",
        "detected": True,
        "duration_sec": 0.4,
    }

    assert timer.update(detector_recovery_phase)["duration_sec"] == pytest.approx(1.2)


def test_client_preserves_urgent_event_while_another_request_is_pending():
    client = AiAgentClient("http://127.0.0.1:5001/detect", enabled=False)
    # Exercise the queue policy without starting its network worker.
    client.enabled = True
    normal = {
        "signal_type": "yawning",
        "detected": True,
        "duration_sec": 1.2,
    }
    urgent = {
        "signal_type": "drowsiness",
        "detected": True,
        "duration_sec": 3.1,
    }

    assert client.publish(normal)
    assert client.publish(urgent)
    assert client._pending.get_nowait() == normal
    assert client._pending.get_nowait() == urgent


def test_signal_priority_prefers_direct_hazards_over_yawning():
    payload = build_detection_payload(
        {"is_drowsy": False},
        {"is_yawning": True, "yawn_duration_seconds": 5.0},
        {"is_distracted": True, "distracted_duration_seconds": 2.0},
    )

    assert payload["signal_type"] == "inattention"
    assert payload["duration_sec"] == 2.0


def test_clear_payload_uses_real_boolean_and_numeric_duration():
    payload = build_detection_payload({}, {}, {})

    assert payload == {
        "signal_type": "drowsiness",
        "detected": False,
        "duration_sec": 0.0,
    }
    assert isinstance(payload["detected"], bool)
    assert isinstance(payload["duration_sec"], float)


def test_unavailable_detector_is_not_reported_as_active():
    payload = build_detection_payload(
        {"is_drowsy": True, "closed_duration_seconds": 4.0},
        {},
        {},
        eye_available=False,
    )
    assert payload["detected"] is False


def test_signature_changes_when_agent_urgent_boundary_is_crossed():
    normal = {
        "signal_type": "drowsiness",
        "detected": True,
        "duration_sec": 2.9,
    }
    urgent = {**normal, "duration_sec": 3.1}
    assert _payload_signature(normal) != _payload_signature(urgent)


def test_payload_validation_rejects_string_boolean():
    with pytest.raises(TypeError):
        AiAgentClient._validate(
            {
                "signal_type": "drowsiness",
                "detected": "true",
                "duration_sec": 4,
            }
        )


def test_background_sender_posts_json_without_blocking(monkeypatch):
    received = {}
    request_seen = threading.Event()

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return b'{"priority":"urgent","source":"offline","message":"ok"}'

    def fake_urlopen(http_request, timeout):
        received["url"] = http_request.full_url
        received["content_type"] = http_request.headers["Content-type"]
        received["payload"] = json.loads(http_request.data.decode("utf-8"))
        received["timeout"] = timeout
        request_seen.set()
        return FakeResponse()

    monkeypatch.setattr(client_module.request, "urlopen", fake_urlopen)
    client = AiAgentClient(
        "http://127.0.0.1:5001/detect", timeout_seconds=12.0
    )
    payload = {
        "signal_type": "drowsiness",
        "detected": True,
        "duration_sec": 4.0,
    }

    try:
        assert client.publish(payload) is True
        assert request_seen.wait(timeout=1.0)
    finally:
        client.close()

    assert received == {
        "url": "http://127.0.0.1:5001/detect",
        "content_type": "application/json",
        "payload": payload,
        "timeout": 12.0,
    }


def test_signature_changes_at_every_whole_second():
    # 2026-10-02新增（設計文件§2.3 A-1）：每跨一個整數秒重送一次
    a = _payload_signature({"signal_type": "drowsiness", "detected": True, "duration_sec": 1.2})
    b = _payload_signature({"signal_type": "drowsiness", "detected": True, "duration_sec": 1.9})
    c = _payload_signature({"signal_type": "drowsiness", "detected": True, "duration_sec": 2.1})
    assert a == b and b != c


def test_validate_accepts_optional_confidence_and_fatigue_index():
    AiAgentClient._validate({"signal_type": "yawning", "detected": True, "duration_sec": 1.0,
                             "confidence": 0.8, "fatigue_index": 42})


def test_validate_rejects_bad_optional_fields():
    base = {"signal_type": "yawning", "detected": True, "duration_sec": 1.0}
    for extra in ({"confidence": 1.5}, {"fatigue_index": 101}, {"fatigue_index": 4.5},
                  {"confidence": True}, {"bogus": 1}):
        with pytest.raises((ValueError, TypeError)):
            AiAgentClient._validate({**base, **extra})


def test_build_payload_from_prediction():
    from src.detectors.fatigue_classifier import Prediction
    from src.integrations.ai_agent_client import build_detection_payload_from_prediction
    p = Prediction("drowsiness", {"normal": 0.1, "drowsiness": 0.8, "yawning": 0.05, "inattention": 0.05}, 0.8, 90)
    payload = build_detection_payload_from_prediction(p)
    assert payload == {"signal_type": "drowsiness", "detected": True, "duration_sec": 0.0, "confidence": 0.8, "fatigue_index": 90}
    n = Prediction("normal", {"normal": 0.9, "drowsiness": 0.1, "yawning": 0.0, "inattention": 0.0}, 0.9, 10)
    assert build_detection_payload_from_prediction(n)["detected"] is False


def test_yawning_signature_is_constant_over_duration():
    # 2026-10-02修正（計畫 3 最終審查 C-1）：大腦② 的哈欠嚴重度是「15 分鐘內幾次」，
    # 同一次哈欠每整數秒重送會被算成多次，所以哈欠整次只送一次
    sig = [_payload_signature({"signal_type": "yawning", "detected": True, "duration_sec": d}) for d in (1.2, 2.0, 3.0)]
    assert sig[0] == sig[1] == sig[2]


def test_drowsiness_and_inattention_still_resend_each_whole_second():
    for kind in ("drowsiness", "inattention"):
        a = _payload_signature({"signal_type": kind, "detected": True, "duration_sec": 1.9})
        b = _payload_signature({"signal_type": kind, "detected": True, "duration_sec": 2.1})
        assert a != b


def test_gauge_resent_only_when_crossing_ten_point_bucket():
    # 2026-10-02（路二審查 I-3）：detected=False 時儀表分桶（//10）進簽章
    def sig(i):
        return _payload_signature({"signal_type": "drowsiness", "detected": False, "duration_sec": 0.0, "fatigue_index": i})
    assert sig(23) == sig(27)      # 同一桶不重送
    assert sig(27) != sig(31)      # 跨 10 邊界重送
    assert _payload_signature({"signal_type": "drowsiness", "detected": False, "duration_sec": 0.0}) == (False, 0)


def test_yawning_signature_ignores_gauge():
    # 哈欠整次只送一次，即使指數一直在變（加桶會讓大腦② 重複計數）
    def sig(i):
        return _payload_signature({"signal_type": "yawning", "detected": True, "duration_sec": 0.3, "fatigue_index": i})
    assert sig(10) == sig(90)


# ---- 2026-10-03必修（P4-1／P4-2）：感測器失效改送 inattention、清醒心跳 ----
from src.integrations.ai_agent_client import (  # noqa: E402
    SENSOR_BLIND_SECONDS,
    SensorBlindnessTracker,
    build_sensor_blind_payload,
)


def test_blindness_tracker_counts_and_resets_when_face_returns():
    t = {"now": 0.0}
    tracker = SensorBlindnessTracker(clock=lambda: t["now"])
    assert tracker.update(False) == 0.0
    t["now"] = 2.9
    assert tracker.update(False) == pytest.approx(2.9)
    t["now"] = 3.0
    assert tracker.update(False) >= SENSOR_BLIND_SECONDS
    t["now"] = 3.1
    assert tracker.update(True) == 0.0          # 臉回來 -> 歸零
    t["now"] = 4.0
    assert tracker.update(False) == 0.0          # 重新開始累計


def test_blind_payload_is_valid_inattention_contract():
    payload = build_sensor_blind_payload(3.4)
    assert payload == {"signal_type": "inattention", "detected": True, "duration_sec": 3.4}
    AiAgentClient._validate(payload)             # 沿用既有契約，驗證不丟例外
    assert build_sensor_blind_payload(0.5)["duration_sec"] == SENSOR_BLIND_SECONDS


def test_detected_false_resent_every_two_seconds_as_heartbeat():
    t = {"now": 100.0}
    client = AiAgentClient("http://127.0.0.1:1/detect", clock=lambda: t["now"], timeout_seconds=0.1)
    client._stop.set()   # 不真的送，只看 publish 的去重
    calm = {"signal_type": "drowsiness", "detected": False, "duration_sec": 0.0, "fatigue_index": 23}
    try:
        assert client.publish(calm) is True       # 第一次
        t["now"] = 100.5
        assert client.publish(calm) is False      # 同一個 2 秒桶內去重
        t["now"] = 102.1
        assert client.publish(calm) is True       # 跨桶 -> 心跳
        t["now"] = 102.9
        assert client.publish(calm) is False
        t["now"] = 104.2
        assert client.publish(calm) is True
    finally:
        client.close()


def test_heartbeat_does_not_change_detected_event_dedup():
    t = {"now": 0.0}
    client = AiAgentClient("http://127.0.0.1:1/detect", clock=lambda: t["now"], timeout_seconds=0.1)
    client._stop.set()
    ev = {"signal_type": "drowsiness", "detected": True, "duration_sec": 1.2}
    try:
        assert client.publish(ev) is True
        t["now"] = 50.0
        assert client.publish(ev) is False        # 事件簽章沒有時間桶，行為不變
    finally:
        client.close()


# 2026-10-05新增（第二輪比較 debug #5）：傳輸韌性
def test_queue_is_bounded_and_drops_oldest_when_full():
    client = AiAgentClient("http://127.0.0.1:5001/detect", enabled=False)
    client.enabled = True
    for i in range(client_module.QUEUE_MAX_SIZE + 3):
        # 每筆 duration 跨一個整數秒，簽章都不同，才會真的排進去
        client.publish({"signal_type": "drowsiness", "detected": True, "duration_sec": float(i)})
    assert client._pending.qsize() == client_module.QUEUE_MAX_SIZE
    assert client._pending.get_nowait()["duration_sec"] == 3.0  # 最舊的 0、1、2 被請出去


def test_stale_payload_is_not_sent(monkeypatch):
    sent = []
    now = {"t": 100.0}
    monkeypatch.setattr(client_module.request, "urlopen", lambda req, timeout: sent.append(req) or _ok_response())
    client = AiAgentClient("http://127.0.0.1:5001/detect", enabled=False, clock=lambda: now["t"])
    client.enabled = True
    client.publish({"signal_type": "drowsiness", "detected": True, "duration_sec": 2.0})
    now["t"] += client_module.MAX_EVENT_AGE_SECONDS + 1  # 事件在佇列裡放到過期
    client.publish({"signal_type": "drowsiness", "detected": True, "duration_sec": 6.0})
    client._stop.clear()
    worker = threading.Thread(target=client._run, daemon=True)
    worker.start()
    client._pending.join()
    client.close()
    assert [json.loads(r.data)["duration_sec"] for r in sent] == [6.0]


def test_network_failure_drains_backlog(monkeypatch):
    def boom(req, timeout):
        raise client_module.error.URLError("down")

    monkeypatch.setattr(client_module.request, "urlopen", boom)
    client = AiAgentClient("http://127.0.0.1:5001/detect", enabled=False)
    client.enabled = True
    for i in range(5):
        client.publish({"signal_type": "drowsiness", "detected": True, "duration_sec": float(i)})
    client._stop.clear()
    worker = threading.Thread(target=client._run, daemon=True)
    worker.start()
    client._pending.join()
    client.close()
    assert client._pending.qsize() == 0


class _ok_response:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False

    def read(self):
        return b'{"priority":"none","source":"template","message":""}'
