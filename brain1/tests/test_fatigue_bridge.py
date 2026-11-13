"""2026-10-06新增：隊友判斷端規格的 fatigue 物件（fatigue_bridge）測試。"""

from types import SimpleNamespace

from config.settings import FatigueGaugeConfig
from src.detectors.fatigue_gauge import FatigueGauge
from src.integrations.ai_agent_client import AiAgentClient
from src.integrations.fatigue_bridge import (
    TEAMMATE_MODEL_NAME,
    build_teammate_fatigue,
    validate_teammate_fatigue,
)


def _classifier(available=True, fallback=""):
    return SimpleNamespace(available=available, fallback_reason=fallback)


def _gauge_after(seconds: float, closed_ratio: float = 0.0):
    """用假時鐘餵 seconds 秒、每秒 10 幀的可用眼睛資料。"""
    now = {"t": 1000.0}
    gauge = FatigueGauge(FatigueGaugeConfig(), clock=lambda: now["t"])
    frames = int(seconds * 10)
    for i in range(frames):
        now["t"] = 1000.0 + i / 10
        ear = 0.5 if (closed_ratio and i % 10 < closed_ratio * 10) else 1.0
        gauge.push(now["t"], ear, True)
    return gauge


def test_warming_up_object_is_valid_and_not_ready():
    gauge = _gauge_after(20)
    data = build_teammate_fatigue(gauge, None, _classifier(fallback="warming up"),
                                  eye_valid=True, calibrating=False, model_enabled=True)
    assert data is not None and validate_teammate_fatigue(data)
    assert data["ready"] is False and data["perclos"] is None and data["trend"] is None
    assert 19.0 <= data["elapsed_seconds"] <= 20.0
    assert data["model_state"] == "warming_up" and data["model_name"] == TEAMMATE_MODEL_NAME


def test_ready_after_sixty_seconds_with_prediction():
    gauge = _gauge_after(65, closed_ratio=0.1)
    prediction = SimpleNamespace(label="yawning", confidence=0.83)
    data = build_teammate_fatigue(gauge, prediction, _classifier(),
                                  eye_valid=True, calibrating=False, model_enabled=True)
    assert data is not None and validate_teammate_fatigue(data)
    assert data["ready"] is True and data["elapsed_seconds"] == 60
    assert 0.09 <= data["perclos"] <= 0.11 and data["trend"] is not None
    assert data["model_state"] == "ready" and data["model_label"] == "yawning" and data["model_confidence"] == 0.83
    assert type(data["value"]) is int


def test_model_states():
    gauge = _gauge_after(5)
    assert build_teammate_fatigue(gauge, None, _classifier(), eye_valid=True, calibrating=False, model_enabled=False)["model_state"] == "disabled"
    assert build_teammate_fatigue(gauge, None, _classifier(available=False), eye_valid=True, calibrating=False, model_enabled=True)["model_state"] == "unavailable"
    assert build_teammate_fatigue(gauge, None, _classifier(), eye_valid=True, calibrating=True, model_enabled=True)["model_state"] == "calibrating"
    assert build_teammate_fatigue(gauge, None, _classifier(fallback="model unavailable (x)"), eye_valid=True, calibrating=False, model_enabled=True)["model_state"] == "input_unreliable"


def test_unknown_label_is_dropped_not_rejected():
    gauge = _gauge_after(5)
    prediction = SimpleNamespace(label="distraction", confidence=0.9)  # 對方不認得的類別
    data = build_teammate_fatigue(gauge, prediction, _classifier(), eye_valid=True, calibrating=False, model_enabled=True)
    assert data is not None and data["model_label"] is None and data["model_confidence"] is None


def test_validator_mirrors_teammate_rules():
    gauge = _gauge_after(65)
    data = build_teammate_fatigue(gauge, None, _classifier(), eye_valid=True, calibrating=False, model_enabled=True)
    assert validate_teammate_fatigue(data)
    bad = dict(data, window_seconds=30)
    assert not validate_teammate_fatigue(bad)
    bad = dict(data, value=12.5)
    assert not validate_teammate_fatigue(bad)
    bad = dict(data, ready=True, perclos=None)
    assert not validate_teammate_fatigue(bad)
    bad = dict(data); bad.pop("eye_valid")
    assert not validate_teammate_fatigue(bad)


def test_gauge_validity_properties():
    gauge = _gauge_after(30)
    assert gauge.available_ratio == 1.0 and gauge.trend_stale is False
    assert 29.0 <= gauge.elapsed_seconds <= 30.0
    assert FatigueGauge().elapsed_seconds == 0.0 and FatigueGauge().available_ratio == 0.0


def test_agent_client_accepts_fatigue_object():
    payload = {"signal_type": "drowsiness", "detected": False, "duration_sec": 0.0, "fatigue": {"value": 1}}
    AiAgentClient._validate(payload)  # 不丟例外
    try:
        AiAgentClient._validate({**payload, "fatigue": "x"})
    except TypeError:
        pass
    else:
        raise AssertionError("fatigue 不是物件應該被拒")
