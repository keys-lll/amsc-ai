"""2026-10-02新增（路二）：視窗統計量共用模組的測試（合成序列，不碰真資料）。"""
import numpy as np

from src.detectors.fatigue_features import FEATURE_COLUMNS
from src.detectors.window_stats import FEATURE_NAMES, window_features

COL = {n: i for i, n in enumerate(FEATURE_COLUMNS)}


def _win(ear=1.0, mar=0.0, n=90, flags=(1, 1, 1)):
    w = np.zeros((n, len(FEATURE_COLUMNS)))
    w[:, COL["left_ear_norm"]] = ear
    w[:, COL["right_ear_norm"]] = ear
    w[:, COL["mar_norm"]] = mar
    for name, v in zip(("eye_available", "mouth_available", "pose_available"), flags):
        w[:, COL[name]] = v
    return w


def _f(w):
    out = window_features(w)
    assert out.shape == (10,)
    return dict(zip(FEATURE_NAMES, out))


def test_perclos_and_events():
    w = _win(n=300)
    w[10:25, [COL["left_ear_norm"], COL["right_ear_norm"]]] = 0.5   # 15 幀 = 0.5 秒
    w[100:102, [COL["left_ear_norm"], COL["right_ear_norm"]]] = 0.5  # 2 幀算一次事件
    w[200, [COL["left_ear_norm"], COL["right_ear_norm"]]] = 0.5      # 單幀不算事件但算 PERCLOS
    f = _f(w)
    assert abs(f["perclos"] - 18 / 300) < 1e-9
    assert abs(f["closure_per_min"] - 2 / (300 / 30 / 60)) < 1e-9
    assert abs(f["max_closure_s"] - 0.5) < 1e-9
    assert abs(f["mean_closure_s"] - (17 / 2) / 30) < 1e-9


def test_flag_zero_not_closed_and_mar_open_frac():
    assert _f(_win(ear=0.1, flags=(0, 1, 1)))["perclos"] == 0
    w = _win(mar=3.0)
    w[:45, COL["mar_norm"]] = 0.1
    assert abs(_f(w)["mar_open_frac"] - 0.5) < 1e-9


def test_pose_std_only_pose_ok_frames():
    w = _win()
    w[:, COL["pitch"]] = np.tile([0.0, 10.0], 45)
    assert abs(_f(w)["pitch_std"] - 5.0) < 1e-9
    assert _f(_win(flags=(1, 1, 0)))["pitch_std"] == 0.0
