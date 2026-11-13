import numpy as np

from config.settings import AppConfig
from src.detectors.fatigue_features import FrameFeatures
from src.monitoring import driver_monitor as dm


class _NoFaces:
    face_landmarks = []
    hand_landmarks = []


def _make_monitor(monkeypatch, frames: int, sink):
    config = AppConfig()
    config.ai_agent.enabled = False
    config.alerts.enable_audio = False
    monitor = dm.DriverMonitor(config, headless=True, clock=lambda: 0.0, feature_sink=sink)

    remaining = {"n": frames}

    def fake_read():
        if remaining["n"] <= 0:
            return False, None
        remaining["n"] -= 1
        return True, np.zeros((720, 1280, 3), dtype=np.uint8)

    monkeypatch.setattr(monitor._camera, "initialize", lambda: True)
    monkeypatch.setattr(monitor._camera, "read_frame", fake_read)
    monkeypatch.setattr(monitor._camera, "release", lambda: None)
    monkeypatch.setattr(monitor._face_landmarker, "detect", lambda image: _NoFaces())
    monkeypatch.setattr(monitor._hand_landmarker, "detect", lambda image: _NoFaces())
    return monitor


def test_headless_run_stops_at_end_of_video_and_calls_sink_per_frame(monkeypatch):
    seen = []
    monitor = _make_monitor(monkeypatch, frames=3, sink=seen.append)
    processed = monitor.run()
    assert processed == 3
    assert len(seen) == 3
    assert all(isinstance(f, FrameFeatures) for f in seen)
    assert seen[0].face_found == 0.0 and seen[0].vector() == [0.0] * 9


def test_headless_run_never_touches_the_display(monkeypatch):
    import cv2

    def boom(*args, **kwargs):
        raise AssertionError("headless 不該呼叫 cv2.imshow")

    monkeypatch.setattr(cv2, "imshow", boom)
    monitor = _make_monitor(monkeypatch, frames=1, sink=lambda f: None)
    assert monitor.run() == 1


def test_clock_is_injected_into_every_time_dependent_component():
    # 2026-10-02修正（T2 審查）：一個測試釘住整條時鐘注入，漏一個就會有 training/serving skew
    def fake():
        return 0.0

    config = AppConfig()
    config.ai_agent.enabled = False
    config.alerts.enable_audio = False
    m = dm.DriverMonitor(config, headless=True, clock=fake)
    assert m._driver_face_tracker._clock is fake
    assert m._eye_visibility._left_gate._clock is fake
    assert m._eye_visibility._right_gate._clock is fake
    assert m._eye_det._both_eye_gate._clock is fake
    assert m._eye_det._single_eye_gate._clock is fake
    assert m._mouth_det._duration_gate._clock is fake
    assert m._head_det._duration_gate._clock is fake
    assert m._calibrator._clock is fake
    assert m._agent_detection_timer._clock is fake
    assert m._fatigue_fusion._clock is fake
    assert m._stats.clock is fake
    assert m._face_occlusion._gate._clock is fake  # 2026-10-02合併（0924加強版）審查：新加入的遮擋偵測也要接時鐘


# ---- 2026-10-03新增（路六A）：blendshape 眨眼係數 ----
class _Cat:
    def __init__(self, name, score):
        self.category_name, self.score = name, score


def test_blink_scores_picks_left_and_right_by_name():
    import math
    left, right = dm.blink_scores([_Cat("jawOpen", 0.5), _Cat("eyeBlinkLeft", 0.8), _Cat("eyeBlinkRight", 0.1)])
    assert (left, right) == (0.8, 0.1)
    left, right = dm.blink_scores([_Cat("jawOpen", 0.5)])      # 找不到 -> NaN
    assert math.isnan(left) and math.isnan(right)
    left, right = dm.blink_scores(None)                          # 沒輸出 blendshapes（舊 mediapipe／模型）-> NaN
    assert math.isnan(left) and math.isnan(right)


def test_face_landmarker_is_created_with_blendshapes_on(monkeypatch):
    seen = {}
    real = dm.mp_vision.FaceLandmarkerOptions

    def spy(**kw):
        seen.update(kw)
        return real(**kw)

    monkeypatch.setattr(dm.mp_vision, "FaceLandmarkerOptions", spy)
    config = AppConfig()
    config.ai_agent.enabled = False
    config.alerts.enable_audio = False
    dm.DriverMonitor(config, headless=True, clock=lambda: 0.0)
    assert seen.get("output_face_blendshapes") is True


def test_face_landmarker_falls_back_when_blendshape_kwarg_unsupported(monkeypatch, caplog):
    """2026-10-03修正（路六A fix1）：舊版 mediapipe 的 Options 不認 output_face_blendshapes 會 TypeError；
    系統要退回不帶該參數、記警告，而不是啟動就崩潰。"""
    import logging
    seen = []
    real = dm.mp_vision.FaceLandmarkerOptions

    def fake_options(**kw):
        if "output_face_blendshapes" in kw:
            raise TypeError("unexpected keyword argument 'output_face_blendshapes'")
        seen.append(kw)
        return real(**kw)

    monkeypatch.setattr(dm.mp_vision, "FaceLandmarkerOptions", fake_options)
    config = AppConfig()
    config.ai_agent.enabled = False
    config.alerts.enable_audio = False
    with caplog.at_level(logging.WARNING):
        dm.DriverMonitor(config, headless=True, clock=lambda: 0.0)
    assert len(seen) == 1 and "output_face_blendshapes" not in seen[0]
    assert any("blendshape" in r.message for r in caplog.records)


def test_sink_gets_nan_blink_when_no_face(monkeypatch):
    import math
    seen = []
    monitor = _make_monitor(monkeypatch, frames=2, sink=seen.append)
    monitor.run()
    assert all(math.isnan(f.blink_left) and math.isnan(f.blink_right) for f in seen)


# ---- 2026-10-03必修（P4-1）：臉連續消失 ≥3 秒 -> 送 inattention，臉回來恢復 ----
def test_face_missing_three_seconds_publishes_inattention_then_recovers(monkeypatch):
    t = {"now": 0.0}
    config = AppConfig()
    config.ai_agent.enabled = False
    config.alerts.enable_audio = False
    monitor = dm.DriverMonitor(config, headless=True, clock=lambda: t["now"])
    sent = []
    monkeypatch.setattr(monitor._ai_agent, "publish", lambda p: sent.append(dict(p)) or True)
    monkeypatch.setattr(monitor._calibrator, "_complete", True, raising=False)
    # 直接測兩個 helper，繞過 MediaPipe：校正完成的狀態用 calibrating=False 傳入
    for sec in (0.0, 1.0, 2.0, 2.9):
        t["now"] = sec
        monitor._publish_blind_if_needed(False)
    assert sent == []                              # 不到 3 秒：維持舊行為，什麼都不送
    t["now"] = 3.2
    monitor._publish_blind_if_needed(False)
    assert sent and sent[-1]["signal_type"] == "inattention" and sent[-1]["detected"] is True
    assert sent[-1]["duration_sec"] >= 3.0
    # 臉回來（眼睛可用）：看門狗歸零，不再覆蓋成 inattention
    assert monitor._blind_tracker.update(True) == 0.0
    clear = {"signal_type": "drowsiness", "detected": False, "duration_sec": 0.0}
    assert monitor._apply_sensor_blindness(clear, 0.0) == clear


def test_eye_unavailable_three_seconds_overrides_clear_but_keeps_other_events_and_gauge():
    config = AppConfig()
    config.ai_agent.enabled = False
    config.alerts.enable_audio = False
    monitor = dm.DriverMonitor(config, headless=True, clock=lambda: 0.0)
    clear = {"signal_type": "drowsiness", "detected": False, "duration_sec": 0.0,
             "confidence": 0.8, "fatigue_index": 40}
    assert monitor._apply_sensor_blindness(clear, 2.0) == clear
    out = monitor._apply_sensor_blindness(clear, 3.5)
    assert out["signal_type"] == "inattention" and out["detected"] is True
    assert out["fatigue_index"] == 40 and out["confidence"] == 0.8   # 儀表兩鍵保留
    yawn = {"signal_type": "yawning", "detected": True, "duration_sec": 1.3}
    assert monitor._apply_sensor_blindness(yawn, 9.0) == yawn         # 既有事件不被覆蓋


def test_no_face_frames_end_to_end_send_inattention_after_three_seconds(monkeypatch):
    # 端到端：整條 run() 迴圈、完全沒臉；時鐘每幀 +0.5 秒，校正在無臉下不會完成，
    # 所以先把校正器標成完成再跑
    t = {"now": 0.0}
    config = AppConfig()
    config.ai_agent.enabled = False
    config.alerts.enable_audio = False
    monitor = dm.DriverMonitor(config, headless=True, clock=lambda: t["now"])
    remaining = {"n": 10}

    def fake_read():
        if remaining["n"] <= 0:
            return False, None
        remaining["n"] -= 1
        t["now"] += 0.5
        return True, np.zeros((720, 1280, 3), dtype=np.uint8)

    sent = []
    monkeypatch.setattr(monitor._camera, "initialize", lambda: True)
    monkeypatch.setattr(monitor._camera, "read_frame", fake_read)
    monkeypatch.setattr(monitor._camera, "release", lambda: None)
    monkeypatch.setattr(monitor._face_landmarker, "detect", lambda image: _NoFaces())
    monkeypatch.setattr(monitor._hand_landmarker, "detect", lambda image: _NoFaces())
    monkeypatch.setattr(type(monitor._calibrator), "is_complete", property(lambda self: True))
    monkeypatch.setattr(monitor._ai_agent, "publish", lambda p: sent.append(dict(p)) or True)
    monitor.run()
    assert sent, "沒臉 3 秒後應該有送出 inattention"
    assert all(p["signal_type"] == "inattention" and p["detected"] for p in sent)
    assert sent[0]["duration_sec"] >= 3.0
