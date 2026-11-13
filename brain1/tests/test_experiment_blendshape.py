"""2026-10-03新增（路六A）：blendshape 實驗的純函式（視窗統計量、閉眼中位數比較）。"""
import numpy as np

from ml.experiment_blendshape import BLINK_FEATURE_NAMES, blink_window_features, closed_vs_open_median


def test_blink_window_features_counts_closure_runs():
    n = 90
    blink = np.zeros(n)
    blink[10:40] = 0.9            # 30 幀（1 秒）連續閉眼
    blink[60] = 0.9               # 單幀雜訊，不算事件
    eye_ok = np.ones(n)
    f = dict(zip(BLINK_FEATURE_NAMES, blink_window_features(blink, eye_ok)))
    assert abs(f["perclos_b"] - 31 / 90) < 1e-9
    assert abs(f["max_closure_s_b"] - 1.0) < 1e-9
    assert abs(f["closure_per_min_b"] - 1 / (90 / 30 / 60)) < 1e-9


def test_blink_window_features_ignores_unavailable_frames():
    blink = np.full(90, 0.9)
    eye_ok = np.zeros(90)          # 全部旗標 0：不可信訊號不算閉眼
    f = dict(zip(BLINK_FEATURE_NAMES, blink_window_features(blink, eye_ok)))
    assert f["perclos_b"] == 0.0 and f["max_closure_s_b"] == 0.0


def test_closed_vs_open_median():
    blink = np.array([0.1, 0.1, 0.8, 0.9, 0.1])
    closed = np.array([0, 0, 1, 1, 0], bool)
    ok = np.ones(5, bool)
    c, o = closed_vs_open_median(blink, closed, ok)
    assert abs(c - 0.85) < 1e-9 and abs(o - 0.1) < 1e-9


# ---- 2026-10-03修正（路六A fix1）----
def _synthetic_raw(n=400, nan_blink=False):
    """合成 raw dict（欄位同 multi_dataset.load_raw），閉眼段 EAR 低、blink 高。"""
    t = (np.arange(n) + 1) / 30.0
    one = np.ones(n)
    ear = np.full(n, 0.27)
    blink = np.full(n, 0.1)
    ear[200:260] = 0.05
    blink[200:260] = 0.9
    if nan_blink:
        blink[:] = np.nan
    return {"t": t, "left_ear": ear, "right_ear": ear, "mar": np.full(n, 0.05), "pitch": 0 * one, "yaw": 0 * one,
            "roll": 0 * one, "eye_available": one, "mouth_available": one, "pose_available": one,
            "blink_left": blink, "blink_right": blink}


def test_windows_both_matches_multi_dataset_windows():
    """與 MD._windows 比：視窗數、標籤、EAR 特徵必須完全一致（同一批視窗）。標籤用「起點 s 的奇偶」混出兩類並丟掉部分視窗。"""
    import ml.multi_dataset as MD
    from ml.experiment_blendshape import _windows_both
    raw, ref = _synthetic_raw(), (0.27, 0.05)

    def label_fn(s, e, w):
        return None if (s // 8) % 5 == 0 else ("drowsiness" if s >= 200 else "normal")

    feats, labs, _ = MD._windows(raw, ref, label_fn)
    fe, fb, labs2 = _windows_both(raw, ref, label_fn)
    assert len(labs) > 5 and labs2 == labs
    assert len(fe) == len(fb) == len(labs)
    assert np.allclose(np.array(fe), feats)
    assert max(f[0] for f in fb) > 0.2          # 閉眼段的視窗 blink perclos 確實有抓到


def test_nan_blink_with_eye_available_is_unknown_not_open():
    blink = np.full(90, np.nan)
    f = dict(zip(BLINK_FEATURE_NAMES, blink_window_features(blink, np.ones(90))))
    assert f["perclos_b"] == 0.0 and f["blink_mean"] == 0.0
    # 一半 NaN、一半 0.9：perclos 分母只算有值的幀，所以是 1.0 而不是 0.5
    blink[:45] = 0.9
    f = dict(zip(BLINK_FEATURE_NAMES, blink_window_features(blink, np.ones(90))))
    assert abs(f["perclos_b"] - 1.0) < 1e-9
