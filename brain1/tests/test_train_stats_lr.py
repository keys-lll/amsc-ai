"""2026-10-02新增（路二）：train_stats_lr 純函式測試。"""
import json

import numpy as np

from ml.train_stats_lr import normal_reference, segment_windows
from src.detectors.fatigue_features import STRIDE_FRAMES, WINDOW_FRAMES


def _raw(n=400, ref=(0.27, 0.0742), ear=0.27):
    t = np.arange(n) / 30.0
    one = np.ones(n)
    return {"t": t, "left_ear": np.full(n, ear), "right_ear": np.full(n, ear), "mar": np.full(n, 0.2),
            "pitch": 0 * one, "yaw": 0 * one, "roll": 0 * one,
            "eye_available": one, "mouth_available": one, "pose_available": one,
            "open_eye_ear": np.r_[0.3, np.full(n - 1, ref[0])], "closed_mouth_mar": np.r_[0.24, np.full(n - 1, ref[1])]}


def test_reference_is_calibrated_value_not_pre_calibration_default():
    # CSV 開頭幾幀還沒校正完是預設 0.30／0.24，校正後才是真基準；取最後一幀
    assert normal_reference(_raw()) == (0.27, 0.0742)


def test_reference_floors_closed_mar():
    assert normal_reference(_raw(ref=(0.28, 0.001)))[1] == 0.05


def test_both_segments_use_the_given_reference():
    # 睜眼 EAR=0.27、基準 0.27 -> ear_n=1 -> PERCLOS 0；同段若用基準 0.60 -> ear_n=0.45 -> 全閉眼
    x_ok = segment_windows(_raw(), 0.27, 0.0742)
    x_bad = segment_windows(_raw(), 0.60, 0.0742)
    assert x_ok.shape[1] == 10 and len(x_ok) > 0
    assert x_ok[:, 0].max() == 0.0 and x_bad[:, 0].min() == 1.0


def test_untrustworthy_windows_dropped_and_skip_frames():
    r = _raw(n=65 + WINDOW_FRAMES + STRIDE_FRAMES + 8)  # 重取樣會少 1 幀，多留餘裕
    assert len(segment_windows(r, 0.27, 0.1)) == 2          # 跳前 65 幀後，90 幀窗 + 一個 stride
    r["eye_available"][:] = 0
    assert len(segment_windows(r, 0.27, 0.1)) == 0


def test_reference_refuses_uncalibrated_defaults():
    # 2026-10-02修正（路二審查 I-2）：整段 normal 都停在未校正預設 0.30／0.24 -> 不能當個人基準，要明確報錯並點名受試者
    import pytest
    from ml.train_stats_lr import normal_reference
    for ref in ((0.30, 0.0742), (0.27, 0.24)):
        with pytest.raises(ValueError, match="person 99"):
            normal_reference(_raw(ref=ref), person="99")


def test_loso_subset_scaler_fit_on_train_folds_only():
    # 2026-10-02修正（M-4；路三 fix1 改測 loso_subset，舊 loso 已刪）：留一人時測試者不進訓練（含 scaler）
    from ml.train_stats_lr import fit_lr, loso_subset
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 10))
    y = (X[:, 0] > 0).astype(int)
    g = np.repeat(["a", "b", "c"], 40)
    r = loso_subset(X, y, g, fit_lr, 2)
    assert set(r["per_group_acc"]) == {"a", "b", "c"} and r["metrics"]["balanced_acc"] > 0.8
    assert r["metrics"]["n_windows"] == 120


# ---- 2026-10-02新增（路三）：三類、分組交叉驗證、兩種模型、匯出 ----
def _toy(n_per=40, groups=("a", "b", "c", "d")):
    rng = np.random.default_rng(1)
    X, y, g, ds = [], [], [], []
    for gi, name in enumerate(groups):
        for c in range(3):
            m = rng.normal(size=(n_per, 10)) * 0.3
            m[:, c] += 3.0                         # 每類在不同特徵上明顯偏移
            X.append(m); y += [c] * n_per; g += [name] * n_per; ds += ["dmd" if gi < 2 else "uta"] * n_per
    return np.vstack(X), np.array(y), np.array(g), np.array(ds)


def test_grouped_cv_pooled_and_per_dataset_metrics():
    from ml.train_stats_lr import grouped_cv, fit_lr, fit_gbt
    X, y, g, ds = _toy()
    for factory in (fit_lr, fit_gbt):
        r = grouped_cv(X, y, g, ds, factory, n_classes=3)
        assert r["all"]["balanced_acc"] > 0.9 and r["all"]["n_windows"] == len(y)
        assert set(r["by_dataset"]) == {"dmd", "uta"} and r["by_dataset"]["dmd"]["n_windows"] == 240
        assert np.array(r["all"]["confusion"]).shape == (3, 3) and 0 <= r["all"]["macro_f1"] <= 1


def test_grouped_cv_never_trains_on_the_test_group():
    # 某人的標籤跟特徵完全反過來（別人學不到）：若測試者洩漏進訓練，準確率會異常高
    from ml.train_stats_lr import grouped_cv, fit_lr
    X, y, g, ds = _toy()
    mask = g == "a"
    y2 = y.copy()
    y2[mask] = (y[mask] + 1) % 3
    r = grouped_cv(X, y2, g, ds, fit_lr, n_classes=3)
    assert r["per_group_acc"]["a"] < 0.2


def test_lr_export_is_full_softmax_even_when_a_class_is_absent():
    from ml.train_stats_lr import fit_lr, softmax_params
    X, y, g, ds = _toy()
    keep = y != 2                                        # 訓練資料沒有第 3 類（yawning）
    sc, clf = fit_lr(X[keep], y[keep])
    mean, scale, coef, bias = softmax_params(sc, clf, n_classes=3)
    assert coef.shape == (3, 10) and bias.shape == (3,)
    z = (X[:5] - mean) / scale
    logits = z @ coef.T + bias
    pred = logits.argmax(1)
    assert (pred == clf.predict(sc.transform(X[:5]))).all() and (pred != 2).all()   # 缺的類別永遠不會被選


def test_exported_json_loads_in_onboard_classifier_and_matches_sklearn(tmp_path):
    from ml.train_stats_lr import fit_lr, model_dict
    from src.detectors.fatigue_classifier import StatsLRClassifier
    from src.detectors.window_stats import window_features
    X, y, g, ds = _toy()
    sc, clf = fit_lr(X, y)
    m = model_dict(sc, clf, ["normal", "drowsiness", "yawning"], {"all": {}}, ["a"], {})
    p = tmp_path / "m.json"
    p.write_text(json.dumps(m))
    c = StatsLRClassifier(p)
    assert c.available and c.fallback_reason == ""
    probs = clf.predict_proba(sc.transform(X[:3]))
    z = (X[:3] - np.array(m["scaler_mean"])) / np.array(m["scaler_scale"])
    lg = z @ np.array(m["coef"]).T + np.array(m["intercept"])
    e = np.exp(lg - lg.max(1, keepdims=True))
    assert np.allclose(e / e.sum(1, keepdims=True), probs, atol=1e-9)


# ---- 2026-10-02新增（路三 fix1）：樣本權重、GBT 輸出規則、輸出路徑 ----
def _two_datasets():
    ds = np.array(["big"] * 1000 + ["small"] * 50)
    y = np.array(([0] * 500 + [1] * 500) + ([0] * 25 + [1] * 25))     # 兩個資料集類別比例相同
    return y, ds


def test_sample_weights_power_1_equalises_dataset_totals():
    from ml.train_stats_lr import compute_sample_weights
    y, ds = _two_datasets()
    w = compute_sample_weights(y, ds, 2, power=1.0)
    assert abs(w[ds == "big"].sum() - w[ds == "small"].sum()) < 1e-9
    assert abs(w.mean() - 1.0) < 1e-9                       # 平均權重 1：不改變 LR 正則化相對強度
    assert w[ds == "small"][0] > w[ds == "big"][0] * 10    # 小資料集單窗權重大很多


def test_sample_weights_power_half_gives_sqrt_ratio_and_zero_disables():
    from ml.train_stats_lr import DEFAULT_DATASET_WEIGHT_POWER, compute_sample_weights
    y, ds = _two_datasets()
    assert DEFAULT_DATASET_WEIGHT_POWER == 0.5
    w = compute_sample_weights(y, ds, 2, power=0.5)
    assert abs(w[ds == "small"].sum() / w[ds == "big"].sum() - (50 / 1000) ** 0.5) < 1e-9   # 總權重比＝√(視窗數比)
    assert abs(w.mean() - 1.0) < 1e-9
    w0 = compute_sample_weights(y, ds, 2, power=0.0)
    assert np.allclose(w0, 1.0)                              # 類別比例相同、不加權 -> 全 1


def test_sample_weights_class_balance_within_dataset():
    from ml.train_stats_lr import compute_sample_weights
    ds = np.array(["a"] * 100)
    y = np.array([0] * 90 + [1] * 10)
    w = compute_sample_weights(y, ds, 2)
    assert abs(w[y == 0].sum() - w[y == 1].sum()) < 1e-9    # 單一資料集時＝sklearn balanced：各類總權重相等


def test_fit_functions_use_sample_weight_not_class_weight():
    # sklearn 的 class_weight 與 sample_weight 會相乘；我們自己算權重，所以模型本身必須是 class_weight=None
    from ml.train_stats_lr import fit_gbt, fit_lr
    X, y, g, ds = _toy()
    w = np.ones(len(y))
    sc, lr = fit_lr(X, y, w)
    assert lr.class_weight is None
    _, gb = fit_gbt(X, y, w)
    assert gb.class_weight is None


def test_grouped_cv_applies_weights_in_every_fold(monkeypatch):
    import ml.train_stats_lr as T
    X, y, g, ds = _toy()
    seen = []

    def spy(Xtr, ytr, w=None):
        seen.append(w)
        return T.fit_lr(Xtr, ytr, w)
    T.grouped_cv(X, y, g, ds, spy, 3)
    assert len(seen) >= 2 and all(w is not None and len(w) > 0 for w in seen)


def test_gbt_export_rule_needs_three_dmd_groups_and_two_classes():
    from ml.train_stats_lr import gbt_export_decision
    ok, _ = gbt_export_decision(lr_acc=0.5, gbt_acc=0.6, n_groups=3, n_classes=2)
    assert ok
    for kw in (dict(n_groups=2, n_classes=3), dict(n_groups=1, n_classes=3), dict(n_groups=5, n_classes=1)):
        ok, text = gbt_export_decision(lr_acc=0.5, gbt_acc=0.9, **kw)
        assert not ok and "insufficient" in text
    ok, text = gbt_export_decision(lr_acc=0.5, gbt_acc=0.54, n_groups=4, n_classes=3)
    assert not ok and "4" in text                            # 報告要寫出判斷依據的 group 數


def test_model_output_path_default_is_staging_unless_deploy(tmp_path):
    from ml.train_stats_lr import model_output_path
    assert model_output_path(tmp_path, deploy=False).name == "fatigue_stats_lr.candidate.json"
    assert model_output_path(tmp_path, deploy=True).name == "fatigue_stats_lr.json"


def test_dead_legacy_helpers_are_gone():
    import ml.train_stats_lr as T
    for name in ("build_dataset", "loso", "_fit", "LABELS", "load_raw", "make_lr", "make_gbt"):
        assert not hasattr(T, name), name


# ---- 2026-10-02新增（路四）----
def test_class_precision_recall_from_confusion():
    from ml.train_stats_lr import class_precision_recall
    cm = [[8, 1, 1], [0, 5, 0], [2, 0, 3]]           # 列＝真實、欄＝預測
    p, r = class_precision_recall(cm, 2)
    assert abs(p - 3 / 4) < 1e-12 and abs(r - 3 / 5) < 1e-12
    assert class_precision_recall([[0, 0], [0, 0]], 1) == (None, None)     # 沒出現就不報數字


def test_training_classes_constant_is_four():
    from ml.train_stats_lr import CLASSES
    assert CLASSES == ["normal", "drowsiness", "yawning", "inattention"]


def test_report_has_inattention_pr_action_table_and_two_dmd_subsets(tmp_path):
    from ml.train_stats_lr import metrics, write_report_multi
    classes = ["normal", "drowsiness", "yawning", "inattention"]
    # 合成預測：inattention(3) 真實 10 窗、預測對 6、被當 normal 4；另有 2 個 normal 被誤判成 inattention
    y = np.array([0] * 20 + [3] * 10)
    pred = np.array([0] * 18 + [3] * 2 + [3] * 6 + [0] * 4)
    ds = np.array(["dmd_distraction"] * 30)
    groups = np.array(["dmd-subject:gA-1"] * 30)
    m = metrics(y, pred, 4)
    res = {n: {"all": m, "by_dataset": {"dmd_distraction": m}, "per_group_acc": {"dmd-subject:gA-1": 0.8}} for n in ("lr", "gbt")}
    meta = {"missing_sources": [], "dropped_windows": {}, "nan_rows_dropped": 0, "skipped": [],
            "used": [{"dataset": "dmd_distraction", "file": "f.csv"}],
            "distraction_action_frames": {"driver_actions/texting_right": {"inattention": 123, "normal": 45}}}
    out = tmp_path / "r.md"
    write_report_multi(out, classes=classes, meta=meta, y=y, groups=groups, datasets=ds, results=res, loso_uta=None,
                       dmd_only=res, gbt_decision="x", model_path="m.json", coef=np.zeros((4, 10)),
                       argv_sources=["dmd", "dmd_distraction"], dmd_final={"all": m, "by_group": {"dmd-subject:gA-1": m}})
    t = out.read_text()
    assert "precision 0.750 / recall 0.600" in t                         # inattention：TP6／預測 8、TP6／真實 10
    assert "| driver_actions/texting_right | 45 | 0 | 0 | 123 |" in t     # driver_action -> 類別幀數表
    assert "只計通過可信濾除" in t and "65 幀" in t                        # 表頭註明統計範圍
    assert "dmd_distraction" in t and "兩個子集" in t                      # 兩個 DMD 子集的說明


def test_sample_weights_treat_dmd_distraction_as_its_own_dataset():
    from ml.train_stats_lr import compute_sample_weights
    y = np.array([0] * 100 + [1] * 100 + [0] * 25 + [3] * 25)
    ds = np.array(["dmd"] * 200 + ["dmd_distraction"] * 50)
    w = compute_sample_weights(y, ds, 4, power=0.5)
    # 同一類別權重下，總權重比依各自視窗數開根號分配：dmd_distraction 單窗權重比 dmd 大
    assert w[ds == "dmd_distraction"].mean() > w[ds == "dmd"].mean()
    assert abs(w.mean() - 1.0) < 1e-9


# ---------------------------------------------------------------------------
# 2026-10-03新增（路六B）：整支影片百分位基準
# ---------------------------------------------------------------------------
def test_whole_clip_reference_uses_percentiles_over_trusted_frames_only():
    from ml.train_stats_lr import whole_clip_reference
    r = _raw(n=400)
    r["eye_available"] = np.asarray(r["eye_available"]).copy()          # _raw 的旗標陣列彼此共用，先複製再改眼睛旗標，免得連嘴巴旗標一起變 0
    r["left_ear"] = r["right_ear"] = np.linspace(0.10, 0.30, 400)       # EAR 第 80 百分位 ≈ 0.26
    r["mar"] = np.linspace(0.10, 0.50, 400)                             # MAR 第 20 百分位 ≈ 0.18
    r["eye_available"][:50] = 0
    r["left_ear"][:50] = r["right_ear"][:50] = 9.0                      # 不可信幀的垃圾值不能影響百分位
    ear, mar = whole_clip_reference(r)
    ok = np.linspace(0.10, 0.30, 400)[50:]
    assert abs(ear - np.percentile(ok, 80)) < 1e-9 and abs(mar - np.percentile(np.linspace(0.10, 0.50, 400), 20)) < 1e-9


def test_whole_clip_reference_floors_mar_and_refuses_too_few_samples():
    import pytest
    from ml.train_stats_lr import whole_clip_reference
    r = _raw()
    r["mar"][:] = 0.001
    assert whole_clip_reference(r)[1] == 0.05
    r = _raw(n=400)
    r["eye_available"][:] = 0
    with pytest.raises(ValueError, match="trusted"):
        whole_clip_reference(r, person="p")
