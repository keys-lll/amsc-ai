import numpy as np

from ml.windowing import baseline_label, make_windows, resample_to_target_fps, window_is_trustworthy


def _frames(n, **override):
    X = np.zeros((n, 9))
    X[:, 0] = X[:, 1] = 1.0   # 睜眼
    X[:, 2] = 1.0             # 閉嘴
    X[:, 6:9] = 1.0           # 三旗標都可信
    for col, value in override.items():
        X[:, col] = value
    return X


def test_resample_interpolates_10fps_to_30fps_and_keeps_flags_binary():
    t = np.arange(0, 1.0, 0.1)           # 10 fps、1 秒
    X = _frames(10)
    X[:, 0] = np.linspace(1.0, 0.0, 10)
    X[5:, 6] = 0.0
    out = resample_to_target_fps(t, X, target_fps=30)
    assert out.shape[0] in (27, 28)      # 0.9 秒 × 30 ≈ 27 幀
    assert 0.0 <= out[:, 0].min() and out[:, 0].max() <= 1.0
    assert set(np.unique(out[:, 6])) <= {0.0, 1.0}


def test_make_windows_shapes():
    X = _frames(200)
    windows = make_windows(X, window=90, stride=8)
    assert windows.shape == ((200 - 90) // 8 + 1, 90, 9)
    assert make_windows(_frames(50), window=90, stride=8).shape == (0, 90, 9)


def test_window_is_trustworthy_rejects_mostly_unavailable():
    good = _frames(90)
    assert window_is_trustworthy(good)
    bad = _frames(90)
    bad[:40, 6] = 0.0        # 44% 的幀眼睛不可信
    assert not window_is_trustworthy(bad)


def test_baseline_label_detects_each_class_with_duration():
    normal = _frames(90)
    assert baseline_label(normal) == "normal"

    drowsy = _frames(90)
    drowsy[30:50, 0] = drowsy[30:50, 1] = 0.5   # 20 幀 ≈ 0.67 秒閉眼
    assert baseline_label(drowsy) == "drowsiness"

    blink = _frames(90)
    blink[30:38, 0] = blink[30:38, 1] = 0.5     # 8 幀 ≈ 0.27 秒只是眨眼
    assert baseline_label(blink) == "normal"

    yawn = _frames(90)
    yawn[10:50, 2] = 3.0                        # 40 幀 ≈ 1.33 秒張嘴
    assert baseline_label(yawn) == "yawning"

    turned = _frames(90)
    turned[0:40, 4] = 45.0                      # yaw 45 度 1.33 秒
    assert baseline_label(turned) == "inattention"

    both = _frames(90)
    both[0:40, 4] = 45.0
    both[30:50, 0] = both[30:50, 1] = 0.5
    assert baseline_label(both) == "drowsiness"  # 優先序同 build_detection_payload


def test_baseline_ignores_frames_whose_flag_is_down():
    # 2026-10-02修正（計畫 3 最終審查 I-2）：即時路徑在該訊號不可信時是「暫停判斷」，不是當成閉眼
    drowsy = _frames(90)
    drowsy[30:50, 0] = drowsy[30:50, 1] = 0.5
    drowsy[30:50, 6] = 0.0                        # 眼睛旗標 0 -> 這 20 幀不算閉眼
    assert baseline_label(drowsy) == "normal"
    turned = _frames(90)
    turned[0:40, 4] = 45.0
    turned[0:40, 8] = 0.0                         # 姿態旗標 0
    assert baseline_label(turned) == "normal"
    yawn = _frames(90)
    yawn[10:50, 2] = 3.0
    yawn[10:50, 7] = 0.0                          # 嘴巴旗標 0
    assert baseline_label(yawn) == "normal"


def test_baseline_mar_uses_raw_threshold_clamped_like_realtime():
    # 2026-10-02修正（計畫 3 最終審查 I-2）：即時門檻是 clamp(ref*2.5, 0.35, 0.80) 的「原始 MAR」
    w = _frames(90)
    w[10:50, 2] = 3.0          # mar_norm 3.0
    # ref=0.05 -> raw MAR=0.15 < 下限 0.35 -> 不算張嘴（只用 mar_norm 規則會誤判為 yawning）
    assert baseline_label(w, mar_ref=0.05) == "normal"
    # ref=0.24 -> raw=0.72 > 門檻 0.60 -> 張嘴
    assert baseline_label(w, mar_ref=0.24) == "yawning"
    # ref=0.5 -> 門檻被上限夾在 0.80；raw=1.5 > 0.80
    assert baseline_label(w, mar_ref=0.5) == "yawning"
    # 沒給 mar_ref -> 退回 mar_norm > 2.5 規則
    assert baseline_label(w) == "yawning"
