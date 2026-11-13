"""只測純函式，不碰真資料。"""
import numpy as np

from ml.experiment_stats_lr import FEATURE_NAMES, baseline_rule, person_baseline, window_features


def test_person_baseline_percentiles_and_floor():
    ear = np.concatenate([np.full(80, 0.30), np.full(20, 0.10)])
    open_ref, closed_ref = person_baseline(ear, np.ones(100), np.full(100, 0.001), np.ones(100))
    assert abs(open_ref - 0.30) < 1e-9
    assert closed_ref == 0.05          # 下限，防分母爆掉


def test_person_baseline_ignores_unavailable_frames():
    ear = np.array([0.3] * 50 + [0.0] * 50)
    open_ref, _ = person_baseline(ear, np.array([1] * 50 + [0] * 50), np.full(100, 0.2), np.ones(100))
    assert abs(open_ref - 0.3) < 1e-9


def _feats(ear):
    n = len(ear)
    z, o = np.zeros(n), np.ones(n)
    return dict(zip(FEATURE_NAMES, window_features(ear, z, z, z, z, o, o, o)))


def test_window_features_perclos_and_events():
    ear = np.ones(300)
    ear[10:25] = 0.5      # 15 幀閉眼 = 0.5 秒
    ear[100:102] = 0.5    # 2 幀 = 剛好算一次
    ear[200] = 0.5        # 單幀 = 不算事件，但算 PERCLOS
    f = _feats(ear)
    assert abs(f["perclos"] - 18 / 300) < 1e-9
    assert abs(f["closure_per_min"] - 2 / (300 / 30 / 60)) < 1e-9   # 2 次 / (10秒=1/6 分)
    assert abs(f["max_closure_s"] - 0.5) < 1e-9
    assert abs(f["mean_closure_s"] - (17 / 2) / 30) < 1e-9


def test_window_features_no_closure():
    f = _feats(np.ones(90))
    assert f["perclos"] == 0 and f["closure_per_min"] == 0 and f["max_closure_s"] == 0


def test_flag_zero_frames_not_counted_as_closed():
    ear = np.full(90, 0.1)
    z, o = np.zeros(90), np.ones(90)
    f = dict(zip(FEATURE_NAMES, window_features(ear, z, z, z, z, z, o, o)))  # eye 旗標全 0
    assert f["perclos"] == 0


def test_baseline_rule():
    a, b = np.zeros(10), np.zeros(10)
    a[FEATURE_NAMES.index("max_closure_s")] = 0.5
    b[FEATURE_NAMES.index("max_closure_s")] = 0.4
    assert baseline_rule(np.stack([a, b])).tolist() == [1, 0]
