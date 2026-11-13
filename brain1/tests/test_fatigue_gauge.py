"""疲勞儀表合成器（2026-10-04）：60 秒閉眼趨勢 + 事件峰值（快升慢降）。"""
import numpy as np
import pytest

from config.settings import AppConfig
from src.detectors.fatigue_gauge import FatigueGauge, piecewise_linear
from src.integrations.ai_agent_client import _payload_signature
from src.monitoring import driver_monitor as dm
from src.utils import drawing


class Clock:
    """可撥的假時鐘：測試自己決定現在幾秒。"""
    def __init__(self, now=0.0):
        self.now = now

    def __call__(self):
        return self.now


def _feed(g, clock, seconds, fps, *, closed_frac=0.0, available=True, start=0.0):
    """以 fps 餵 seconds 秒；closed_frac 比例的幀閉眼（均勻交錯，不是集中一段）。"""
    n = int(round(seconds * fps))
    closed_every = int(round(1 / closed_frac)) if closed_frac > 0 else 0
    for i in range(n):
        t = start + i / fps
        clock.now = t
        closed = bool(closed_every) and i % closed_every == 0
        g.push(t, 0.5 if closed else 1.0, available)
    return start + n / fps


# ---- 分段線性換算 ----
@pytest.mark.parametrize("perclos,expected", [
    (0.0, 0), (0.05, 40), (0.10, 70), (0.20, 100), (0.30, 100), (0.025, 20), (0.075, 55), (0.15, 85),
])
def test_piecewise_endpoints_and_midpoints(perclos, expected):
    cfg = AppConfig().fatigue_gauge
    assert piecewise_linear(perclos, cfg.perclos_points, cfg.score_points) == pytest.approx(expected)


def test_defaults_copied_from_brief():
    c = AppConfig().fatigue_gauge
    assert (c.window_seconds, c.closed_ear_norm, c.min_available_ratio) == (60.0, 0.70, 0.70)
    assert c.perclos_points == (0.0, 0.05, 0.10, 0.20) and c.score_points == (0.0, 40.0, 70.0, 100.0)
    assert (c.peak_half_life_seconds, c.drowsiness_peak, c.yawning_peak) == (20.0, 100.0, 50.0)


# ---- 趨勢值 ----
def test_trend_none_until_60s_then_value_equals_peak():
    clock = Clock()
    g = FatigueGauge(clock=clock)
    g.note_event("yawning", True)               # 峰值 50
    _feed(g, clock, 30, 30, closed_frac=0.1)
    assert g.trend is None and g.perclos is None and g.warming_up is True
    assert g.ready is False
    assert g.value == round(50 * 0.5 ** (clock.now / 20))   # 未滿 60 秒：value 就是（衰減中的）peak，不是把趨勢當 0 之外的任何東西
    assert g.value > 0
    _feed(g, clock, 40, 30, closed_frac=0.1, start=30.0)
    assert g.trend is not None and g.warming_up is False and g.ready is True


def test_perclos_counts_only_available_frames_and_closed_below_070():
    clock = Clock()
    g = FatigueGauge(clock=clock)
    end = _feed(g, clock, 61, 30, closed_frac=0.10)
    assert g.perclos == pytest.approx(0.10, abs=0.01)
    assert g.trend == pytest.approx(70, abs=3)
    # 剛好 0.70 不算閉眼（嚴格小於）
    g2 = FatigueGauge(clock=clock)
    for i in range(61 * 10):
        g2.push(i / 10, 0.70, True)
    assert g2.perclos == 0.0


def test_eye_unavailable_is_not_counted_as_closed():
    clock = Clock()
    g = FatigueGauge(clock=clock)
    for i in range(61 * 30):
        t = i / 30
        clock.now = t
        # 30% 的幀眼睛不可用（ear_norm 給很小的值也不能算閉眼）；可用幀全睜眼
        avail = (i % 10) >= 3
        g.push(t, 0.1 if not avail else 1.0, avail)
    assert g.perclos == 0.0 and g.trend == 0.0


def test_23fps_and_30fps_same_input_same_result():
    results = []
    for fps in (23.0, 30.0):
        clock = Clock()
        g = FatigueGauge(clock=clock)
        # 同一個時間函數：每 10 秒裡前 0.8 秒閉眼（8% 閉眼），與 fps 無關
        n = int(70 * fps)
        for i in range(n):
            t = i / fps
            clock.now = t
            g.push(t, 0.4 if (t % 10) < 0.8 else 1.0, True)
        results.append((g.value, g.trend, g.perclos))
    (v23, t23, p23), (v30, t30, p30) = results
    assert abs(v23 - v30) <= 1      # 取樣點不同造成的量化誤差（<1 分），不是 fps 偏差
    assert p23 == pytest.approx(p30, abs=0.015) and t23 == pytest.approx(t30, abs=2.5)


def test_window_slides_by_timestamp_old_closures_drop_out():
    clock = Clock()
    g = FatigueGauge(clock=clock)
    end = _feed(g, clock, 61, 30, closed_frac=0.2)       # 閉眼很多 -> 高趨勢
    assert g.trend > 90
    _feed(g, clock, 61, 30, closed_frac=0.0, start=end)  # 再睜眼 61 秒，閉眼幀全部滑出視窗
    assert g.perclos == 0.0 and g.trend == 0.0


def test_low_availability_reuses_last_trend():
    clock = Clock()
    g = FatigueGauge(clock=clock)
    end = _feed(g, clock, 61, 30, closed_frac=0.1)
    last = g.trend
    assert last == pytest.approx(70, abs=3)
    # 接著 60 秒眼睛全不可用：可用率 < 70%，沿用上一次（不歸零、不重算）
    _feed(g, clock, 60, 30, available=False, start=end)
    assert g.trend == last


def test_low_availability_without_previous_trend_stays_none():
    clock = Clock()
    g = FatigueGauge(clock=clock)
    _feed(g, clock, 65, 30, available=False)
    assert g.trend is None and g.warming_up is True and g.value == 0


# ---- 事件峰值 ----
def test_peak_half_life_20s():
    clock = Clock()
    g = FatigueGauge(clock=clock)
    g.note_event("drowsiness", True)
    assert g.peak == pytest.approx(100)
    clock.now = 20.0
    assert g.peak == pytest.approx(50)
    clock.now = 40.0
    assert g.peak == pytest.approx(25)


def test_peak_rises_fast_never_lowered_by_smaller_event():
    clock = Clock()
    g = FatigueGauge(clock=clock)
    g.note_event("drowsiness", True)
    clock.now = 1.0
    g.note_event("yawning", True)       # 50 比衰減後的峰值小：不降
    assert g.peak == pytest.approx(100 * 0.5 ** (1 / 20))
    clock.now = 30.0
    g.note_event("yawning", True)       # 此時衰減後 < 50：立刻升到 50
    assert g.peak == pytest.approx(50)


def test_model_only_yawning_label_raises_peak():
    clock = Clock()
    g = FatigueGauge(clock=clock)
    for label in ("normal", "drowsiness", "inattention"):
        g.note_prediction(label)        # 模型的睏與一般判斷不再進 max
    assert g.peak == 0.0 and g.value == 0
    g.note_prediction("yawning")
    assert g.peak == pytest.approx(50)


def test_rule_events_set_floors_and_inattention_does_not_raise():
    clock = Clock()
    g = FatigueGauge(clock=clock)
    g.note_event("inattention", True)
    assert g.peak == 0.0
    g.note_event("drowsiness", False)          # detected=False 不推高
    assert g.peak == 0.0
    g.note_event("yawning", True)
    assert g.peak == pytest.approx(50)
    g.note_event("drowsiness", True)
    assert g.peak == pytest.approx(100)
    g.note_event("yawning", True)              # 50 < 100：不拉低
    assert g.peak == pytest.approx(100)


def test_value_is_max_of_trend_and_peak_clamped():
    clock = Clock()
    g = FatigueGauge(clock=clock)
    end = _feed(g, clock, 61, 30, closed_frac=0.1)      # trend ≈ 70
    assert g.value == round(g.trend)
    clock.now = end
    g.note_event("drowsiness", True)
    assert g.value == 100                                 # peak 大於 trend
    clock.now = end + 200                                 # peak 衰減殆盡 -> 回到 trend
    assert g.value == round(g.trend)


def test_reset_clears_everything():
    clock = Clock()
    g = FatigueGauge(clock=clock)
    _feed(g, clock, 61, 30, closed_frac=0.1)
    g.note_event("drowsiness", True)
    g.reset()
    assert g.trend is None and g.perclos is None and g.peak == 0.0 and g.value == 0 and g.warming_up


# ---- driver_monitor 整合 ----
_SHARED = {}


def _monitor(clock=None):
    """整個檔案共用一個 DriverMonitor（每次呼叫只重置儀表／計時狀態）。
    為什麼不每個測試新建：每個 DriverMonitor 內有 MediaPipe 的 FaceLandmarker，其 __del__ 在垃圾回收時會 close，
    若剛好發生在別的測試 import sympy 的途中會死結（實測整套測試卡住）；減少實例數就避開。"""
    if "m" not in _SHARED:
        config = AppConfig()
        config.ai_agent.enabled = False
        config.alerts.enable_audio = False
        _SHARED["clock"] = Clock()
        _SHARED["m"] = dm.DriverMonitor(config, headless=True, clock=_SHARED["clock"])
    m, clock = _SHARED["m"], _SHARED["clock"]
    clock.now = 0.0
    m._gauge = FatigueGauge(m.config.fatigue_gauge, clock=clock)
    m._blind_tracker.reset()
    m._agent_detection_timer.reset()
    m._calibrator = m._create_calibrator()
    m._stats.total_frames = 0
    return m, clock


class _Pred:
    def __init__(self, idx, conf=0.8, label="normal"):
        self.fatigue_index, self.confidence, self.label = idx, conf, label


_AVAIL = type("A", (), {"eye": True, "mouth": True, "head_pose": True})()
_EYE = {"is_drowsy": False, "closed_duration_seconds": 0.0, "closure_trigger_seconds": 0.5}
_MOUTH = {"is_yawning": False, "yawn_duration_seconds": 0.0, "yawn_trigger_seconds": 1.2}
_POSE = {"is_distracted": False, "distracted_duration_seconds": 0.0, "distraction_trigger_seconds": 1.0}


def test_payload_fatigue_index_equals_gauge_value_with_model_confidence():
    m, clock = _monitor()
    p = m._choose_agent_payload(_Pred(42, 0.77, "yawning"), _EYE, _MOUTH, _POSE, _AVAIL)
    assert p["fatigue_index"] == m._gauge.value == 50 and p["confidence"] == 0.77   # 模型判哈欠 -> 峰值 50
    m2, _ = _monitor()
    p2 = m2._choose_agent_payload(_Pred(90, 0.9, "drowsiness"), _EYE, _MOUTH, _POSE, _AVAIL)
    assert p2["fatigue_index"] == 0 and p2["confidence"] == 0.9                     # 模型的睏／高指數不墊高儀表
    assert isinstance(p["fatigue_index"], int)


def test_payload_rule_drowsiness_sets_peak_100_even_without_model(monkeypatch):
    m, clock = _monitor()
    monkeypatch.setattr(m, "_fatigue_classifier", type("NoModel", (), {"available": False, "fallback_reason": "off"})())
    eye = {**_EYE, "is_drowsy": True, "closed_duration_seconds": 0.6}
    p = m._choose_agent_payload(None, eye, _MOUTH, _POSE, _AVAIL)
    assert p["signal_type"] == "drowsiness" and p["detected"] is True
    assert p["fatigue_index"] == 100 and "confidence" not in p       # 模型不可用：儀表照常，沒有 confidence


def test_payload_inattention_does_not_raise_gauge():
    m, clock = _monitor()
    pose = {**_POSE, "is_distracted": True, "distracted_duration_seconds": 1.2}
    p = m._choose_agent_payload(None, _EYE, _MOUTH, pose, _AVAIL)
    assert p["signal_type"] == "inattention" and p["fatigue_index"] == 0
    blind = m._apply_sensor_blindness({"signal_type": "drowsiness", "detected": False, "duration_sec": 0.0,
                                      "fatigue_index": m._gauge.value}, 5.0)
    assert blind["signal_type"] == "inattention" and m._gauge.value == 0


def test_payload_yawning_sets_peak_50():
    m, clock = _monitor()
    mouth = {**_MOUTH, "is_yawning": True, "yawn_duration_seconds": 1.3}
    p = m._choose_agent_payload(None, _EYE, mouth, _POSE, _AVAIL)
    assert p["signal_type"] == "yawning" and p["fatigue_index"] == 50


def test_new_driver_resets_gauge():
    m, clock = _monitor()
    m._gauge.note_event("drowsiness", True)
    assert m._gauge.value == 100
    m._reset_for_new_driver()
    assert m._gauge.value == 0 and m._gauge.warming_up


class _NoFaces:
    face_landmarks = []
    hand_landmarks = []


def _run_no_face(monkeypatch, m, clock, frames, calibrated):
    left = {"n": frames}

    def fake_read():
        if left["n"] <= 0:
            return False, None
        left["n"] -= 1
        clock.now += 0.5
        return True, np.zeros((720, 1280, 3), dtype=np.uint8)

    monkeypatch.setattr(m._camera, "initialize", lambda: True)
    monkeypatch.setattr(m._camera, "read_frame", fake_read)
    monkeypatch.setattr(m._camera, "release", lambda: None)
    monkeypatch.setattr(m._face_landmarker, "detect", lambda image: _NoFaces())
    monkeypatch.setattr(m._hand_landmarker, "detect", lambda image: _NoFaces())
    if calibrated:
        monkeypatch.setattr(type(m._calibrator), "is_complete", property(lambda self: True))
    m.run()


def test_no_face_frames_fed_as_unavailable(monkeypatch):
    m, clock = _monitor()
    _run_no_face(monkeypatch, m, clock, 6, calibrated=True)
    assert m._gauge._n_total == 6 and m._gauge._n_avail == 0 and m._gauge._n_closed == 0   # 沒臉＝總幀，不算可用、不算閉眼


def test_calibrating_frames_not_fed(monkeypatch):
    m2, clock2 = _monitor()
    _run_no_face(monkeypatch, m2, clock2, 6, calibrated=False)
    assert m2._gauge._n_total == 0                                                          # 校正中不 push


def test_sent_payload_carries_gauge_value_end_to_end(monkeypatch):
    """_choose_agent_payload -> publish：有 Prediction 時，送出的 fatigue_index == gauge.value，且帶 gauge_ready。
    （_emit_features 的餵入由 test_no_face_frames_fed_as_unavailable 涵蓋。）"""
    m, clock = _monitor()
    sent = []
    monkeypatch.setattr(type(m._calibrator), "is_complete", property(lambda self: True))
    monkeypatch.setattr(m._ai_agent, "publish", lambda p: sent.append(dict(p)) or True)
    p = m._choose_agent_payload(_Pred(61, label="yawning"), _EYE, _MOUTH, _POSE, _AVAIL)
    m._ai_agent.publish(m._agent_detection_timer.update(p))
    assert sent[-1]["fatigue_index"] == m._gauge.value == 50
    assert sent[-1]["gauge_ready"] is False       # 剛開始：趨勢還沒就緒


def test_blind_inattention_payload_keeps_gauge_value_and_ready(monkeypatch):
    """審查 I-1：完全沒臉滿 3 秒送 inattention 時，不能丟掉儀表值（否則 HMI 缺鍵當 0＝綠色）。"""
    m, clock = _monitor()
    m._gauge.note_event("drowsiness", True)          # 剛睏過：儀表 100
    sent = []
    monkeypatch.setattr(m._ai_agent, "publish", lambda p: sent.append(dict(p)) or True)
    _run_no_face(monkeypatch, m, clock, 10, calibrated=True)   # 每幀 +0.5 秒，共 5 秒無臉
    blind = [p for p in sent if p["signal_type"] == "inattention"]
    assert blind, "沒臉 3 秒後應送 inattention"
    assert all(p["detected"] is True and 0 < p["fatigue_index"] <= 100 and p["gauge_ready"] is False for p in blind)
    assert blind[-1]["fatigue_index"] < 100          # 峰值有衰減，但沒掉到 0


def test_payload_gauge_ready_flag_in_all_paths():
    m, clock = _monitor()
    p = m._choose_agent_payload(None, _EYE, _MOUTH, _POSE, _AVAIL)
    assert p["gauge_ready"] is False
    kept = m._apply_sensor_blindness(p, 5.0)         # 眼睛連續不可用 -> inattention，仍保留儀表兩鍵
    assert kept["signal_type"] == "inattention" and kept["gauge_ready"] is False and "fatigue_index" in kept
    for i in range(61 * 10):                          # 餵滿 60 秒 -> ready
        clock.now = i / 10
        m._gauge.push(clock.now, 1.0, True)
    assert m._choose_agent_payload(None, _EYE, _MOUTH, _POSE, _AVAIL)["gauge_ready"] is True


def test_validate_accepts_gauge_ready_and_rejects_non_bool():
    from src.integrations.ai_agent_client import AiAgentClient
    base = {"signal_type": "drowsiness", "detected": False, "duration_sec": 0.0, "fatigue_index": 30}
    AiAgentClient._validate({**base, "gauge_ready": True})
    AiAgentClient._validate({**base, "gauge_ready": False, "confidence": 0.5})
    with pytest.raises(TypeError):
        AiAgentClient._validate({**base, "gauge_ready": 1})


def test_gauge_ready_flip_is_sent_immediately_and_within_heartbeat():
    from src.integrations.ai_agent_client import AiAgentClient
    t = {"now": 0.0}
    client = AiAgentClient("http://127.0.0.1:1/detect", enabled=False, clock=lambda: t["now"])
    client.enabled = True
    calm = lambda ready: {**_calm(20), "gauge_ready": ready}   # noqa: E731
    assert client.publish(calm(False)) is True
    assert client.publish(calm(False)) is False       # 沒變：不重送
    assert client.publish(calm(True)) is True         # ready 翻轉：立刻送（不必等心跳）
    # 即使簽章沒帶 ready（舊路徑），2 秒心跳也一定會把新狀態送出
    t["now"] = 2.1
    assert client.publish(calm(True)) is True


# ---- ai_agent_client：儀表更新一定會被送出 ----
def _calm(v):
    return {"signal_type": "drowsiness", "detected": False, "duration_sec": 0.0, "fatigue_index": v}


def test_gauge_bucket_change_changes_signature_so_update_is_sent():
    assert _payload_signature(_calm(39)) != _payload_signature(_calm(40))     # 跨 10 的邊界（3 -> 4）重送
    assert _payload_signature(_calm(41)) == _payload_signature(_calm(48))     # 同桶不洗版


def test_gauge_heartbeat_resends_every_2_seconds_even_if_bucket_unchanged():
    s = lambda now: _payload_signature(_calm(25), now)   # noqa: E731
    assert s(10.0) == s(10.9)
    assert s(10.0) != s(12.1)                              # 2 秒心跳：儀表停在同一桶也會重送


def test_publish_queues_gauge_updates():
    from src.integrations.ai_agent_client import AiAgentClient
    t = {"now": 0.0}
    client = AiAgentClient("http://127.0.0.1:1/detect", enabled=False, clock=lambda: t["now"])
    client.enabled = True            # 不啟動背景執行緒，只驗 publish 的去重邏輯
    assert client.publish(_calm(10)) is True
    assert client.publish(_calm(12)) is False       # 同桶、同 2 秒桶：不重送
    assert client.publish(_calm(25)) is True         # 跨桶：送
    t["now"] = 2.5
    assert client.publish(_calm(25)) is True         # 心跳


# ---- 本機畫面 ----
def test_stats_panel_draws_gauge_lines_without_crashing():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    drawing.draw_stats_panel(frame, {}, {}, {}, gauge={"value": 55, "perclos": 0.08, "warming_up": False})
    drawing.draw_stats_panel(frame, {}, {}, {}, gauge={"value": 0, "perclos": None, "warming_up": True})
    drawing.draw_stats_panel(frame, {}, {}, {})   # 舊呼叫方式仍可用
