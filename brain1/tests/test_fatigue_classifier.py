"""2026-10-02新增（設計文件§2.1）：即時推論模組與安全網的測試。"""

from pathlib import Path

from src.detectors.fatigue_classifier import FatigueClassifier, Prediction
from src.detectors.fatigue_features import CLASSES, FEATURE_COLUMNS, FrameFeatures, STRIDE_FRAMES, WINDOW_FRAMES
from src.detectors.fatigue_model import FatigueCNN, save_bundle


def _bundle(tmp_path: Path, **overrides):
    model = FatigueCNN()
    meta = {"feature_columns": list(FEATURE_COLUMNS), "classes": list(CLASSES), "window_frames": WINDOW_FRAMES,
            "stride_frames": STRIDE_FRAMES, "norm_mean": [0.0] * 9, "norm_std": [1.0] * 9}
    meta.update(overrides)
    save_bundle(model, meta, tmp_path / "m.pt", tmp_path / "m.json")
    return tmp_path / "m.pt", tmp_path / "m.json"


def _frame(t, flags=(1.0, 1.0, 1.0)):
    return FrameFeatures(t, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, *flags, 0.3, 0.3, 0.24, 0.3, 0.24, 1.0)


def test_unavailable_when_model_file_missing(tmp_path):
    clf = FatigueClassifier(tmp_path / "nope.pt", tmp_path / "nope.json")
    assert clf.available is False
    assert "nope.pt" in clf.fallback_reason
    assert clf.push(_frame(0.0)) is None


def test_meta_mismatch_makes_classifier_unavailable(tmp_path):
    # 2026-10-02修正（T5 審查 2）：類別順序與程式常數不符 -> 不可用
    clf = FatigueClassifier(*_bundle(tmp_path, classes=list(reversed(CLASSES))))
    assert clf.available is False
    assert "classes" in clf.fallback_reason
    assert clf.push(_frame(0.0)) is None


def test_window_frames_mismatch_makes_classifier_unavailable(tmp_path):
    clf = FatigueClassifier(*_bundle(tmp_path, window_frames=WINDOW_FRAMES + 1))
    assert clf.available is False
    assert "window_frames" in clf.fallback_reason


def test_predicts_every_stride_after_window_fills(tmp_path):
    clf = FatigueClassifier(*_bundle(tmp_path))
    assert clf.available
    outputs = [clf.push(_frame(i / 30)) for i in range(WINDOW_FRAMES + 2 * STRIDE_FRAMES)]
    assert all(o is None for o in outputs[:WINDOW_FRAMES - 1])
    assert outputs[WINDOW_FRAMES - 1] is not None   # 2026-10-02修正（T5 審查 2）：視窗剛滿的第 90 幀必須預測
    predictions = [o for o in outputs if o is not None]
    assert len(predictions) == 3                      # 第 90 幀、第 98、第 106
    p = predictions[0]
    assert isinstance(p, Prediction) and p.label in CLASSES
    assert abs(sum(p.probabilities.values()) - 1.0) < 1e-5
    assert 0 <= p.fatigue_index <= 100 and 0.0 <= p.confidence <= 1.0


def test_untrustworthy_window_falls_back(tmp_path):
    clf = FatigueClassifier(*_bundle(tmp_path))
    for i in range(WINDOW_FRAMES):
        flags = (0.0, 1.0, 1.0) if i < 40 else (1.0, 1.0, 1.0)
        out = clf.push(_frame(i / 30, flags))
    assert out is None
    assert "unavailable" in clf.fallback_reason or "不可信" in clf.fallback_reason


def test_window_time_span_mismatch_falls_back(tmp_path):
    # 2026-10-02修正（計畫 3 最終審查 I-4）：視窗是用幀數定義的（90 幀＝3 秒只在 30 fps 成立），
    # 即時相機若只有 15 fps，90 幀其實是 6 秒，模型的輸入分佈就不對了 -> 退回門檻路徑
    clf = FatigueClassifier(*_bundle(tmp_path))
    out = None
    for i in range(WINDOW_FRAMES):
        out = clf.push(_frame(i / 15))
    assert out is None
    assert "spans" in clf.fallback_reason and "fps" in clf.fallback_reason
    # 25 fps（跨度 3.56 秒）仍在容許範圍
    ok = FatigueClassifier(*_bundle(tmp_path))
    outs = [ok.push(_frame(i / 25)) for i in range(WINDOW_FRAMES)]
    assert outs[-1] is not None


def test_missing_files_skip_torch_import(tmp_path):
    # 2026-10-02修正（計畫 3 最終審查 Minor）：檔案不存在就直接 fallback，不必先 import torch（省 1~2 秒與記憶體）
    clf = FatigueClassifier(tmp_path / "nope.pt", tmp_path / "nope.json")
    assert clf._torch is None and "nope.pt" in clf.fallback_reason


def test_fail_log_is_throttled_to_once_per_60_seconds(tmp_path, caplog):
    # 2026-10-02修正（計畫 3 最終審查 Minor）：同一個原因 60 秒內不重印
    now = [0.0]
    clf = FatigueClassifier(*_bundle(tmp_path), clock=lambda: now[0])
    caplog.set_level("WARNING")
    clf._fail("boom")
    clf.fallback_reason = ""          # 模擬中間恢復正常，又再失敗同一原因
    now[0] = 30.0
    clf._fail("boom")
    assert sum("boom" in r.message for r in caplog.records) == 1
    clf.fallback_reason = ""
    now[0] = 61.0
    clf._fail("boom")
    assert sum("boom" in r.message for r in caplog.records) == 2


def test_inference_exception_falls_back_and_keeps_running(tmp_path, monkeypatch):
    clf = FatigueClassifier(*_bundle(tmp_path))

    def boom(x):
        raise RuntimeError("tensor exploded")

    monkeypatch.setattr(clf, "_model", boom)
    out = None
    for i in range(WINDOW_FRAMES):
        out = clf.push(_frame(i / 30))
    assert out is None
    assert "tensor exploded" in clf.fallback_reason


# ---- 2026-10-02修正（T5 審查）：driver_monitor 三選一 payload 的測試 ----
def _monitor_with(fake_clf):
    from config.settings import AppConfig
    from src.monitoring.driver_monitor import DriverMonitor
    from src.monitoring.hand_occlusion import DetectionAvailability
    c = AppConfig()
    c.ai_agent.enabled = False
    c.alerts.enable_audio = False
    m = DriverMonitor(c, headless=True)
    m._fatigue_classifier = fake_clf
    return m, DetectionAvailability()


class _FakeClf:
    def __init__(self, available=True, reason=""):
        self.available, self.fallback_reason = available, reason


def test_choose_payload_three_paths():
    # 2026-10-02改寫（路二）：規則永遠決定 signal_type／detected；模型只加 confidence／fatigue_index 兩鍵
    clf = _FakeClf()
    m, av = _monitor_with(clf)
    eye = {"is_drowsy": True, "closed_duration_seconds": 2.0}
    mouth, pose = {"is_yawning": False}, {"is_distracted": False}
    pred = Prediction("yawning", {"normal": 0.2, "yawning": 0.8, "drowsiness": 0.0, "inattention": 0.0}, 0.8, 80)
    # (i) 有預測 -> 規則 payload（drowsiness）＋兩鍵
    p1 = m._choose_agent_payload(pred, eye, mouth, pose, av)
    assert p1["signal_type"] == "drowsiness" and p1["detected"] is True
    # 2026-10-04：fatigue_index 改為儀表合成值＝規則睏事件下限 100（模型的一般指數不進儀表）；confidence 仍來自模型
    assert p1["fatigue_index"] == 100 and p1["confidence"] == 0.8
    # (ii) 無預測、模型正常 -> 沿用上一次的兩鍵
    p2 = m._choose_agent_payload(None, eye, mouth, pose, av)
    assert p2["fatigue_index"] == 100 and p2["signal_type"] == "drowsiness"
    # (iii) 出現 fallback 原因 -> 無 confidence（儀表兩鍵 fatigue_index／gauge_ready 仍在）
    clf.fallback_reason = "inference error: boom"
    p3 = m._choose_agent_payload(None, eye, mouth, pose, av)
    assert p3["signal_type"] == "drowsiness" and p3["detected"] is True and "confidence" not in p3
    assert p3["fatigue_index"] == 100 and p3["gauge_ready"] is False   # 模型退回時儀表仍送出（2026-10-04）
    assert m._last_ml_payload is None
    # 模型不可用分支
    clf.fallback_reason = ""
    m._choose_agent_payload(pred, eye, mouth, pose, av)
    assert m._last_ml_payload is not None
    clf.available = False
    p4 = m._choose_agent_payload(None, eye, mouth, pose, av)
    assert "confidence" not in p4 and m._last_ml_payload is None


def test_note_path_log_is_throttled_per_reason(caplog):
    # 2026-10-02修正（計畫 3 最終審查 Minor）：路徑來回切換時，同一原因 60 秒內不重印
    from config.settings import AppConfig
    from src.monitoring.driver_monitor import DriverMonitor
    now = [0.0]
    c = AppConfig()
    c.ai_agent.enabled = False
    c.alerts.enable_audio = False
    m = DriverMonitor(c, headless=True, clock=lambda: now[0])
    caplog.set_level("INFO")
    for name in ("ml", "threshold (x)", "ml", "threshold (x)"):
        m._note_path(name)
        now[0] += 5
    assert sum("path -> threshold" in r.message for r in caplog.records) == 1
    now[0] += 61
    m._note_path("ml")
    m._note_path("threshold (x)")
    assert sum("path -> threshold" in r.message for r in caplog.records) == 2


def test_effective_fps_logged_every_10_seconds_only_when_not_headless(caplog):
    # 2026-10-02修正（計畫 3 最終審查 I-4）：即時 fps 沒有紀錄就無法事後判斷視窗跨度是否合理
    from config.settings import AppConfig
    from src.monitoring.driver_monitor import DriverMonitor
    now = [0.0]
    c = AppConfig()
    c.ai_agent.enabled = False
    c.alerts.enable_audio = False
    m = DriverMonitor(c, headless=True, clock=lambda: now[0])
    caplog.set_level("INFO")
    for _ in range(100):
        now[0] += 0.1
        m._tick_fps()
    assert not any("Effective fps" in r.message for r in caplog.records)   # headless 不印
    m._headless = False
    m._fps_started_at, m._fps_frames = now[0], 0
    for _ in range(101):
        now[0] += 0.1                                                      # 10 fps
        m._tick_fps()
    msgs = [r.message for r in caplog.records if "Effective fps" in r.message]
    assert len(msgs) == 1 and "10.0" in msgs[0]


def test_dead_last_features_attribute_is_gone():
    from config.settings import AppConfig
    from src.monitoring.driver_monitor import DriverMonitor
    c = AppConfig()
    c.ai_agent.enabled = False
    c.alerts.enable_audio = False
    assert not hasattr(DriverMonitor(c, headless=True), "_last_features")


def test_span_upper_limit_widened_to_4_5_seconds(tmp_path):
    # 2026-10-03必修（P1-3）：23.3 fps 時 90 幀 = 3.86 s，舊上限 3.9 s 太緊；放寬到 4.5 s
    from src.detectors.fatigue_classifier import MAX_SPAN_SECONDS
    assert MAX_SPAN_SECONDS == 4.5
    ok = FatigueClassifier(*_bundle(tmp_path))
    outs = [ok.push(_frame(i / 20.0)) for i in range(WINDOW_FRAMES)]   # 20 fps -> 4.45 s
    assert outs[-1] is not None
