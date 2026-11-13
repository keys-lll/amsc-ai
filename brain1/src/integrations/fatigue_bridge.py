"""把我們的疲勞儀表狀態，翻譯成隊友版判斷端（Yu3632 整合版）看得懂的 `fatigue` 物件。

2026-10-06新增（使用者裁定）：隊友的判斷端只認 `fatigue` 這個物件（欄位固定、驗證嚴格），
不認我們的 `fatigue_index`／`gauge_ready`。為了讓我們的攝影機也能餵他的儀表，payload 多帶一份 `fatigue`；
我們自己的判斷端會忽略這個多出來的欄位，所以兩邊都通。

比喻：同一份儀表讀數，多印一張「對方規格的報表」一起寄出去。內容一樣，只是表格格式照對方的。

重要：對方的驗證規則一失敗會整筆退回 400（連警示一起丟），所以這裡自帶一份同樣嚴格的檢查
（validate_teammate_fatigue）：組不出合格的物件時寧可不帶，也不要讓對方拒收整筆安全事件。
"""

from __future__ import annotations

import math
from typing import Any

# 對方的契約常數（抄自 Yu3632 版 fatigue_schema.validate_fatigue，不要改）
TEAMMATE_MODEL_NAME = "gary_stats_lr"
TEAMMATE_WINDOW_SECONDS = 60
TEAMMATE_MODEL_STATES = {"disabled", "unavailable", "calibrating", "ready", "warming_up", "input_unreliable"}
TEAMMATE_MODEL_LABELS = {None, "normal", "drowsiness", "yawning", "inattention"}
_NUMERIC_MAX = {
    "value": 100, "perclos": 1, "trend": 100, "peak": 100, "available_ratio": 1,
    "window_seconds": 60, "elapsed_seconds": 60, "model_confidence": 1,
}
_FLAGS = {"ready", "trend_stale", "eye_valid", "calibrating"}
_FIELDS = set(_NUMERIC_MAX) | _FLAGS | {"model_name", "model_state", "model_label"}


def _clamp(x: float, lo: float, hi: float) -> float:
    return min(hi, max(lo, float(x)))


def build_teammate_fatigue(
    gauge,
    prediction,
    classifier,
    *,
    eye_valid: bool,
    calibrating: bool,
    model_enabled: bool,
) -> dict[str, Any] | None:
    """組出對方規格的 fatigue 物件；組不出合格的就回 None（呼叫端就不帶這個欄位）。

    gauge：我們的 FatigueGauge；prediction：最新一次模型 Prediction（可為 None）；
    classifier：我們的分類器（看 available／fallback_reason 決定 model_state）。
    """
    perclos = gauge.perclos
    trend = gauge.trend
    elapsed = _clamp(gauge.elapsed_seconds, 0.0, TEAMMATE_WINDOW_SECONDS)
    # 對方規定：ready 時 perclos／trend 一定要有值、且累積滿 60 秒；達不到就誠實說還沒 ready
    ready = bool(gauge.ready and perclos is not None and trend is not None and elapsed >= TEAMMATE_WINDOW_SECONDS)

    if not model_enabled:
        model_state = "disabled"
    elif not classifier.available:
        model_state = "unavailable"
    elif calibrating:
        model_state = "calibrating"
    elif prediction is not None:
        model_state = "ready"
    elif getattr(classifier, "fallback_reason", "") in {"", "warming up"}:
        model_state = "warming_up"
    else:
        model_state = "input_unreliable"

    label = prediction.label if prediction is not None else None
    if label not in TEAMMATE_MODEL_LABELS:
        label = None  # 對方不認得的標籤一律不送，免得整筆被拒
    confidence = None
    if prediction is not None and label is not None:
        confidence = round(_clamp(prediction.confidence, 0.0, 1.0), 4)

    data = {
        "value": int(gauge.value),
        "perclos": None if perclos is None else round(_clamp(perclos, 0.0, 1.0), 4),
        "trend": None if trend is None else round(_clamp(trend, 0.0, 100.0), 2),
        "peak": round(_clamp(gauge.peak, 0.0, 100.0), 2),
        "available_ratio": round(_clamp(gauge.available_ratio, 0.0, 1.0), 4),
        "window_seconds": TEAMMATE_WINDOW_SECONDS,
        "elapsed_seconds": round(elapsed, 2),
        "model_confidence": confidence,
        "ready": ready,
        "trend_stale": bool(gauge.trend_stale),
        "eye_valid": bool(eye_valid),
        "calibrating": bool(calibrating),
        "model_name": TEAMMATE_MODEL_NAME,
        "model_state": model_state,
        "model_label": label,
    }
    return data if validate_teammate_fatigue(data) else None


def validate_teammate_fatigue(data: Any) -> bool:
    """對方 validate_fatigue 的逐條翻版，回 True／False 而不是丟例外。"""
    if not isinstance(data, dict) or set(data) != _FIELDS:
        return False
    for key, maximum in _NUMERIC_MAX.items():
        value = data[key]
        if value is None and key in {"perclos", "trend", "model_confidence"}:
            continue
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= maximum:
            return False
    if any(type(data[key]) is not bool for key in _FLAGS):
        return False
    if data["window_seconds"] != TEAMMATE_WINDOW_SECONDS or type(data["value"]) is not int:
        return False
    if data["model_name"] != TEAMMATE_MODEL_NAME or data["model_state"] not in TEAMMATE_MODEL_STATES:
        return False
    if data["model_label"] not in TEAMMATE_MODEL_LABELS:
        return False
    if data["ready"] and (data["perclos"] is None or data["trend"] is None or data["elapsed_seconds"] < TEAMMATE_WINDOW_SECONDS):
        return False
    return True
