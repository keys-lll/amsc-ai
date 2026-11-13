"""2026-10-02新增（路二）：StatsLRClassifier 與 payload 合成的測試。"""
import json
import math

import numpy as np

from src.detectors.fatigue_classifier import FatigueClassifier, StatsLRClassifier, load_classifier
from src.detectors.fatigue_features import FEATURE_COLUMNS, FrameFeatures, STRIDE_FRAMES, WINDOW_FRAMES
from src.detectors.window_stats import FEATURE_NAMES, window_features


def _model(tmp_path, **over):
    m = {"type": "stats_lr", "feature_names": FEATURE_NAMES, "feature_columns": list(FEATURE_COLUMNS),
         "classes": ["normal", "drowsiness"], "window_frames": WINDOW_FRAMES, "stride_frames": STRIDE_FRAMES,
         "scaler_mean": [0.0] * 10, "scaler_scale": [1.0] * 10,
         "coef": [[2.0] + [0.0] * 9], "intercept": [-1.0]}   # logit = 2*perclos - 1
    m.update(over)
    p = tmp_path / "fatigue_stats_lr.json"
    p.write_text(json.dumps(m))
    return p


def _frame(t, ear=1.0, flags=(1.0, 1.0, 1.0)):
    return FrameFeatures(t, ear, ear, 0.1, 0.0, 0.0, 0.0, *flags, 0.3, 0.3, 0.24, 0.3, 0.24, 1.0)


def _run(clf, ear, n=WINDOW_FRAMES):
    out = None
    for i in range(n):
        out = clf.push(_frame(i / 30, ear))
    return out


def test_known_weights_sigmoid_and_index(tmp_path):
    clf = StatsLRClassifier(_model(tmp_path))
    assert clf.available
    p = _run(clf, ear=0.3)                      # 全閉眼：PERCLOS=1 -> logit=1
    expected = 1 / (1 + math.exp(-1.0))
    assert abs(p.probabilities["drowsiness"] - expected) < 1e-6
    assert p.fatigue_index == round(100 * expected) and p.label == "drowsiness"
    assert abs(p.confidence - expected) < 1e-6
    q = _run(StatsLRClassifier(_model(tmp_path)), ear=1.0)   # PERCLOS=0 -> logit=-1
    assert q.label == "normal"
    assert q.fatigue_index == round(100 / (1 + math.exp(1.0)))
    assert abs(q.confidence - max(q.probabilities.values())) < 1e-9


def test_scaler_applied(tmp_path):
    clf = StatsLRClassifier(_model(tmp_path, scaler_mean=[1.0] + [0.0] * 9, scaler_scale=[0.5] + [1.0] * 9))
    p = _run(clf, ear=0.3)                      # (1-1)/0.5=0 -> logit=-1
    assert abs(p.probabilities["drowsiness"] - 1 / (1 + math.exp(1.0))) < 1e-6


def test_predicts_at_window_fill_and_every_stride(tmp_path):
    clf = StatsLRClassifier(_model(tmp_path))
    outs = [clf.push(_frame(i / 30)) for i in range(WINDOW_FRAMES + 2 * STRIDE_FRAMES)]
    assert outs[WINDOW_FRAMES - 1] is not None and sum(o is not None for o in outs) == 3


def test_meta_mismatch_unavailable(tmp_path):
    for over, word in ((dict(feature_columns=list(reversed(FEATURE_COLUMNS))), "feature_columns"),
                       (dict(window_frames=60), "window_frames"),
                       (dict(classes=["drowsiness", "normal"]), "classes"),
                       (dict(coef=[[1.0] * 3]), "coef")):
        clf = StatsLRClassifier(_model(tmp_path, **over))
        assert clf.available is False and word in clf.fallback_reason
        assert clf.push(_frame(0.0)) is None


def test_untrustworthy_and_span_fall_back(tmp_path):
    clf = StatsLRClassifier(_model(tmp_path))
    out = None
    for i in range(WINDOW_FRAMES):
        out = clf.push(_frame(i / 30, flags=(0.0, 1.0, 1.0) if i < 40 else (1.0, 1.0, 1.0)))
    assert out is None and clf.fallback_reason
    clf = StatsLRClassifier(_model(tmp_path))
    for i in range(WINDOW_FRAMES):
        out = clf.push(_frame(i / 15))
    assert out is None and "spans" in clf.fallback_reason


def test_load_classifier_prefers_stats_json_then_cnn_then_unavailable(tmp_path):
    p = _model(tmp_path)
    assert isinstance(load_classifier(models_dir=tmp_path), StatsLRClassifier)
    p.unlink()
    c = load_classifier(models_dir=tmp_path)
    assert isinstance(c, FatigueClassifier) and not c.available
    assert load_classifier(models_dir=tmp_path, enabled=False).fallback_reason == "disabled by --no-ml"


def test_choose_payload_model_high_but_rules_quiet_stays_not_detected():
    # 2026-10-02（M-3）反向案例：模型說 drowsiness 且機率高，但規則什麼都沒偵測 -> detected 仍 False，只多兩個儀表鍵。
    # （規則偵測到、模型說 normal 的正向案例與 fallback 路徑見 test_fatigue_classifier.test_choose_payload_three_paths）
    from config.settings import AppConfig
    from src.monitoring.driver_monitor import DriverMonitor
    from src.monitoring.hand_occlusion import DetectionAvailability
    from src.detectors.fatigue_classifier import Prediction
    c = AppConfig()
    c.ai_agent.enabled = False
    c.alerts.enable_audio = False
    m = DriverMonitor(c, headless=True)

    class Fake:
        available, fallback_reason = True, ""
    m._fatigue_classifier = Fake()
    eye = {"is_drowsy": False, "closed_duration_seconds": 0.0}
    mouth, pose = {"is_yawning": False}, {"is_distracted": False}
    pred = Prediction("drowsiness", {"normal": 0.05, "drowsiness": 0.95}, 0.95, 95)
    p = m._choose_agent_payload(pred, eye, mouth, pose, DetectionAvailability())
    assert p["detected"] is False and p["duration_sec"] == 0.0
    # 2026-10-04：fatigue_index 改為儀表合成值；模型的 drowsiness（95）不再進儀表，規則沒事件、趨勢未就緒 -> 0；confidence 仍來自模型
    assert p["fatigue_index"] == 0 and p["confidence"] == 0.95
    # 規則沒偵測時的中性值是 "drowsiness"（build_detection_payload 的預設回傳），模型不能偷偷改掉它
    assert p["signal_type"] == "drowsiness"


def test_extreme_logit_does_not_overflow(tmp_path):
    import warnings
    clf = StatsLRClassifier(_model(tmp_path, coef=[[1e6] + [0.0] * 9], intercept=[-1e6]))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = _run(clf, ear=1.0)          # logit=-1e6
    assert p.fatigue_index == 0


# ---- 2026-10-02新增（路三）：N 類 softmax 推論 ----
def _softmax_model(tmp_path, classes=("normal", "drowsiness", "yawning"), **over):
    k = len(classes)
    coef = [[0.0] * 10 for _ in range(k)]
    coef[1][0] = 3.0                      # drowsiness 的 logit 隨 PERCLOS 上升
    m = {"classes": list(classes), "coef": coef, "intercept": [0.0] * k}
    m.update(over)
    return _model(tmp_path, **m)


def test_softmax_three_class_probabilities_and_index_formula(tmp_path):
    clf = StatsLRClassifier(_softmax_model(tmp_path, intercept=[0.0, 0.0, 0.5]))
    assert clf.available
    p = _run(clf, ear=0.3)                # PERCLOS=1：logits = [0, 3, 0.5]
    e = np.exp([0.0, 3.0, 0.5])
    e /= e.sum()
    assert abs(p.probabilities["normal"] - e[0]) < 1e-9 and abs(p.probabilities["yawning"] - e[2]) < 1e-9
    assert abs(sum(p.probabilities.values()) - 1.0) < 1e-9
    assert p.label == "drowsiness" and abs(p.confidence - e[1]) < 1e-9
    assert p.fatigue_index == round(100 * (e[1] + 0.5 * e[2]))     # 疲勞指數＝P(drowsiness)+0.5·P(yawning)


def test_softmax_argmax_can_be_yawning(tmp_path):
    clf = StatsLRClassifier(_softmax_model(tmp_path, intercept=[0.0, 0.0, 5.0]))
    p = _run(clf, ear=1.0)                # PERCLOS=0：yawning 偏置最大
    assert p.label == "yawning" and p.fatigue_index == round(100 * (p.probabilities["drowsiness"] + 0.5 * p.probabilities["yawning"]))


def test_softmax_extreme_logits_stay_finite(tmp_path):
    clf = StatsLRClassifier(_softmax_model(tmp_path, intercept=[1e6, 0.0, -1e6]))
    p = _run(clf, ear=1.0)
    assert p.label == "normal" and np.isfinite(p.confidence) and p.fatigue_index == 0


def test_softmax_coef_shape_must_match_classes(tmp_path):
    clf = StatsLRClassifier(_softmax_model(tmp_path, coef=[[0.0] * 10] * 2))
    assert clf.available is False and "coef" in clf.fallback_reason
    clf = StatsLRClassifier(_softmax_model(tmp_path, intercept=[0.0, 0.0]))
    assert clf.available is False


def test_classes_must_be_ordered_subset_of_code_classes(tmp_path):
    for bad in (["normal", "yawning", "drowsiness"], ["normal", "sleepy"], ["drowsiness", "yawning"]):
        clf = StatsLRClassifier(_softmax_model(tmp_path, classes=bad))
        assert clf.available is False and "classes" in clf.fallback_reason


def test_two_class_softmax_file_without_yawning_still_works(tmp_path):
    # 兩類但寫成 softmax 形狀（2 列 coef）也要能載入；yawning 不存在視為 0 機率
    clf = StatsLRClassifier(_softmax_model(tmp_path, classes=("normal", "drowsiness")))
    p = _run(clf, ear=0.3)
    assert clf.available and set(p.probabilities) == {"normal", "drowsiness"}
    assert p.fatigue_index == round(100 * p.probabilities["drowsiness"])


# ---- 2026-10-02新增（路四）：四類（含 inattention）----
def test_four_class_softmax_inattention_does_not_add_to_fatigue_index(tmp_path):
    classes = ("normal", "drowsiness", "yawning", "inattention")
    clf = StatsLRClassifier(_softmax_model(tmp_path, classes=classes, intercept=[0.0, 0.0, 0.5, 2.0]))
    assert clf.available
    p = _run(clf, ear=0.3)                # PERCLOS=1：logits = [0, 3, 0.5, 2]
    e = np.exp([0.0, 3.0, 0.5, 2.0])
    e /= e.sum()
    assert set(p.probabilities) == set(classes) and abs(sum(p.probabilities.values()) - 1.0) < 1e-9
    assert p.label == "drowsiness" and abs(p.confidence - e.max()) < 1e-9
    assert p.fatigue_index == round(100 * (e[1] + 0.5 * e[2]))      # inattention 的機率不算疲勞


def test_four_class_argmax_can_be_inattention_with_zero_fatigue(tmp_path):
    classes = ("normal", "drowsiness", "yawning", "inattention")
    clf = StatsLRClassifier(_softmax_model(tmp_path, classes=classes, intercept=[0.0, -50.0, -50.0, 50.0]))
    p = _run(clf, ear=1.0)
    assert p.label == "inattention" and p.fatigue_index == 0


def test_stats_classes_constant_is_four_and_old_three_class_file_still_loads(tmp_path):
    from src.detectors.fatigue_classifier import STATS_CLASSES
    assert STATS_CLASSES == ["normal", "drowsiness", "yawning", "inattention"]
    clf = StatsLRClassifier(_softmax_model(tmp_path))      # 三類舊檔
    assert clf.available and set(_run(clf, ear=0.3).probabilities) == {"normal", "drowsiness", "yawning"}
