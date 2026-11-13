"""2026-10-03新增（路九）：awake2s 基準（模仿上車「校正時駕駛清醒」）、三模式並列評估、guard-band／事件級附錄、上車路徑檢查。"""
import json

import numpy as np
import pytest

from ml.multi_dataset import REFERENCE_MODES, build_windows
from src.detectors.fatigue_features import CSV_COLUMNS
from src.detectors.window_stats import FEATURE_NAMES
from tests.test_multi_dataset import _dmd_annotation, _write
from tests.test_fl3d_annotations import _ann


def _patch(path, **cols):
    """改寫合成 CSV 的某些欄（{欄名: (起, 止, 值) 的 list 或 整欄陣列}）。"""
    arr = np.genfromtxt(path, delimiter=",", skip_header=1)
    for name, spans in cols.items():
        for a, b, v in spans:
            arr[a:b, CSV_COLUMNS.index(name)] = v
    np.savetxt(path, arr, delimiter=",", header=",".join(CSV_COLUMNS), comments="")


# ---------------------------------------------------------------- 標註 -> 清醒幀
def test_dmd_awake_frames_is_open_and_not_closed_and_not_yawning():
    from ml.dmd_annotations import dmd_awake_frames
    n = 100
    z = lambda a, b: np.r_[np.zeros(a), np.ones(b - a), np.zeros(n - b)].astype(np.uint8)
    lab = {"eyes_state/open": z(0, 80), "eyes_state/close": z(60, 70), "yawning/Yawning with hand": z(20, 30)}
    aw = dmd_awake_frames(lab, n)
    assert aw[:20].all() and not aw[20:30].any() and aw[30:60].all() and not aw[60:70].any() and aw[70:80].all() and not aw[80:].any()


def test_dmd_awake_frames_distraction_subset_is_all_awake_and_missing_open_is_never_awake():
    from ml.dmd_annotations import dmd_awake_frames
    assert dmd_awake_frames({}, 50, mode="distraction").all()
    assert not dmd_awake_frames({"eyes_state/close": np.ones(50, np.uint8)}, 50).any()    # 沒有 open 標註 -> 沒有任何清醒幀


def test_fl3d_awake_frames_fills_blink_gaps_but_not_gaps_next_to_events_or_long_gaps():
    from ml.fl3d_annotations import fl3d_awake_frames, frame_label_arrays
    st = {i: "alert" for i in range(0, 50)}
    st.update({i: "alert" for i in range(60, 100)})          # 50..59 未標（眨眼幀被移除，10 幀 <=15）-> 補成清醒
    st.update({i: "microsleep" for i in range(100, 120)})
    st.update({i: "alert" for i in range(150, 200)})         # 120..149 未標 30 幀 >15 且前面是 microsleep -> 不補
    aw = fl3d_awake_frames(frame_label_arrays(st, 220))
    assert aw[0:100].all() and not aw[100:150].any() and aw[150:200].all() and not aw[200:].any()


# ---------------------------------------------------------------- 基準函式
def _raw(n=600):
    from tests.test_train_stats_lr import _raw as base
    r = base(n=n)
    r["t"] = (np.arange(n) + 1) / 30.0
    r["left_ear"] = np.full(n, 0.15)
    r["right_ear"] = np.full(n, 0.15)
    r["mar"] = np.full(n, 0.30)
    return r


def test_awake2s_reference_uses_first_two_seconds_of_first_long_enough_awake_run():
    from ml.train_stats_lr import awake2s_reference
    r = _raw()
    aw = np.zeros(600, bool)
    aw[50:100] = True                                   # 50 幀（<2 秒）的清醒段：不夠長，要忽略
    aw[200:400] = True                                  # 第一段夠長的清醒段
    r["left_ear"][50:100] = r["right_ear"][50:100] = 0.50
    r["left_ear"][200:260] = r["right_ear"][200:260] = 0.30    # 前 2 秒（60 幀）
    r["left_ear"][260:400] = r["right_ear"][260:400] = 0.20    # 2 秒之後不算
    r["mar"][200:260] = 0.04
    ear, mar, seg = awake2s_reference(r, aw)
    assert ear == pytest.approx(0.30) and mar == pytest.approx(0.05)    # MAR 0.04 低於下限 0.05
    assert seg == (pytest.approx(201 / 30.0), pytest.approx(261 / 30.0))   # (起點秒, 終點秒)：t = (列號+1)/30


def test_awake2s_reference_refuses_without_two_second_awake_run_or_trusted_frames():
    from ml.train_stats_lr import awake2s_reference
    r = _raw()
    aw = np.zeros(600, bool)
    aw[10:60] = aw[100:150] = True                      # 兩段都只有 50 幀 < 60
    with pytest.raises(ValueError, match="無清醒校正段"):
        awake2s_reference(r, aw, person="p")
    aw[:] = False
    aw[200:300] = True
    r["eye_available"] = np.zeros(600)                  # 清醒段內可信幀為 0
    with pytest.raises(ValueError, match="無清醒校正段"):
        awake2s_reference(r, aw)


# ---------------------------------------------------------------- loader
def _dmd_clip(tmp_path, *, open_span=(120, 210), yawn_span=(0, 119), close_span=(300, 600), n=600):
    r, ann = tmp_path / "dmd", tmp_path / "ann"
    _write(r / "gA-1", "normal_s1", n=n, ref=(0.27, 0.5), ear=0.15)
    _patch(r / "gA-1" / "normal_s1.csv", left_ear=[(120, 210, 0.30)], right_ear=[(120, 210, 0.30)])
    acts = [("eyes_state/close", [close_span])]
    if open_span:
        acts.append(("eyes_state/open", [open_span]))
    if yawn_span:
        acts.append(("yawning/Yawning with hand", [yawn_span]))
    _dmd_annotation(ann, "gA-1", "s1", acts)
    return r, ann


def test_reference_modes_and_default_is_awake2s():
    assert REFERENCE_MODES == ("awake2s", "whole", "first2s")
    import inspect
    assert inspect.signature(build_windows).parameters["reference"].default == "awake2s"


def test_dmd_awake2s_calibrates_on_annotated_awake_rows_with_warmup_aware_mapping(tmp_path):
    r, ann = _dmd_clip(tmp_path)
    X, y, g, meta = build_windows(["dmd"], roots={"dmd": r}, annotations_dir=ann, reference="awake2s")
    cal = list(meta["calibration"].values())[0]
    # 標註（含暖機位移）說清醒段從 CSV 第 120 列起 -> t=(120+1)/30；若沒套暖機對應，起點會差 5 幀
    assert cal["t_start"] == pytest.approx(121 / 30.0) and cal["t_end"] == pytest.approx(181 / 30.0)
    assert cal["reference"][0] == pytest.approx(0.30)
    assert meta["reference_mode"] == "awake2s" and meta["awake_excluded"] == []
    # 睏視窗（EAR 0.15）：awake2s 基準 0.30 -> ear_mean ≈ 0.5；whole 基準（整片 80 百分位 0.15）-> ≈ 1.0
    Xw, yw, _, mw = build_windows(["dmd"], roots={"dmd": r}, annotations_dir=ann, reference="whole")
    ear = FEATURE_NAMES.index("ear_mean")
    assert X[y == "drowsiness"][:, ear].mean() == pytest.approx(0.5, abs=0.02)
    assert Xw[yw == "drowsiness"][:, ear].mean() == pytest.approx(1.0, abs=0.02)


def test_dmd_awake2s_excludes_clip_without_awake_segment_and_lists_it(tmp_path):
    r, ann = _dmd_clip(tmp_path, open_span=(120, 150))          # 清醒段只有 30 幀
    X, y, g, meta = build_windows(["dmd"], roots={"dmd": r}, annotations_dir=ann, reference="awake2s")
    assert len(y) == 0
    assert len(meta["awake_excluded"]) == 1 and meta["awake_excluded"][0].endswith("normal_s1.csv")
    assert any("無清醒校正段" in s["reason"] for s in meta["skipped"])
    Xw, yw, _, mw = build_windows(["dmd"], roots={"dmd": r}, annotations_dir=ann, reference="whole")
    assert len(yw) > 0 and mw["awake_excluded"] == []           # whole 不受影響（它用整片資訊）


def test_window_starts_and_grid_masks_are_recorded_for_event_eval(tmp_path):
    r, ann = _dmd_clip(tmp_path)
    X, y, g, meta = build_windows(["dmd"], roots={"dmd": r}, annotations_dir=ann, reference="awake2s")
    assert len(meta["window_start"]) == len(y) and meta["window_start"][0] == 65
    m = list(meta["grid_masks"].values())[0]
    assert set(m) == {"close", "yawn", "alert_ok"} and m["close"].dtype == bool


def test_fl3d_awake2s_skips_video_starting_mid_event(tmp_path):
    root = tmp_path / "nit"
    _write(root / "n_V1_720", "drowsiness_V1_720", n=600, ref=(0.27, 0.05))
    st = {**{i: "yawning" for i in range(0, 100)}, **{i: "alert" for i in range(100, 600)}}
    ann = _ann(tmp_path, {"V1_720": st})
    X, y, g, meta = build_windows(["nitymed_fl3d"], roots={"nitymed_fl3d": root}, fl3d_annotations=ann, reference="awake2s")
    cal = list(meta["calibration"].values())[0]
    from src.utils.camera import CameraManager as CM
    assert cal["t_start"] == pytest.approx((100 - CM.OPENCV_WARMUP_FRAMES + 1) / 30.0) and meta["awake_excluded"] == []     # 標籤幀 100（含暖機位移）起才清醒 -> 校正段在事件之後，不是開頭
    st2 = {i: ("yawning" if i % 40 < 30 else "alert") for i in range(600)}           # 清醒段永遠 <2 秒
    ann2 = _ann(tmp_path, {"V1_720": st2}, "annotations2.json")
    X, y, g, meta = build_windows(["nitymed_fl3d"], roots={"nitymed_fl3d": root}, fl3d_annotations=ann2, reference="awake2s")
    assert len(y) == 0 and len(meta["awake_excluded"]) == 1


def test_uta_awake2s_uses_first_two_seconds_of_normal_clip(tmp_path):
    root = tmp_path / "uta"
    _write(root / "p1", "0", n=300, ref=(0.27, 0.0742), ear=0.27)
    _write(root / "p1", "10", n=300, ref=(0.27, 0.0742), ear=0.20)
    X, y, g, meta = build_windows(["uta"], roots={"uta": root}, reference="awake2s")
    cal = list(meta["calibration"].values())[0]
    assert cal["t_start"] == pytest.approx(1 / 30.0) and cal["t_end"] == pytest.approx(61 / 30.0)
    assert {"normal", "drowsiness"} == set(y)


# ---------------------------------------------------------------- 評估：機率、holdout 逐支、三模式
def _toy(n_per=40, groups=("a", "b", "c", "d")):
    rng = np.random.default_rng(0)
    X = rng.normal(0, 1, (n_per * len(groups) * 2, 10))
    y = np.array([0, 1] * (n_per * len(groups)))
    X[:, 0] += y * 4
    g = np.repeat(groups, n_per * 2)
    return X, y, g, np.array(["ds"] * len(y))


def test_grouped_cv_returns_oof_probabilities_that_sum_to_one():
    from ml.train_stats_lr import fit_lr, grouped_cv
    X, y, g, ds = _toy()
    r = grouped_cv(X, y, g, ds, fit_lr, 4)
    assert r["proba"].shape == (len(y), 4) and np.allclose(r["proba"].sum(1), 1) and (r["proba"].argmax(1) == r["pred"]).all()


def test_holdout_eval_reports_every_holdout_video_separately():
    from ml.train_stats_lr import fl3d_holdout_eval
    X, y, g, _ = _toy(groups=("V0", "V1", "V2", "V3"))
    g = np.array([f"nitymed_fl3d:{v}" for v in g])
    ds = np.array(["nitymed_fl3d"] * len(y))
    r = fl3d_holdout_eval(X, y, g, ds, {"V0", "V1"}, 4)
    assert set(r["per_video"]) == {"V0", "V1"}
    assert r["per_video"]["V0"]["n_windows"] == 80 and 0.0 <= r["per_video"]["V0"]["balanced_acc"] <= 1.0


def test_evaluate_reference_mode_gives_cv_dmd_fl3d_parts_and_holdout_with_interval():
    from ml.train_stats_lr import evaluate_reference_mode
    X, y, g, _ = _toy(groups=("V0", "V1", "V2", "V3", "V4", "V5"))
    g = np.array([f"nitymed_fl3d:{v}" if v < "V4" else f"dmd-subject:{v}" for v in g])
    ds = np.array(["nitymed_fl3d" if x.startswith("nitymed") else "dmd" for x in g])
    r = evaluate_reference_mode(X, y, g, ds, {"V0", "V1"}, 4, power=1.0)
    assert 0 <= r["cv_all"]["balanced_acc"] <= 1 and set(r["cv_by_dataset"]) == {"dmd", "nitymed_fl3d"}
    assert r["holdout"]["lr"]["ci90"] is not None and len(r["holdout"]["per_video"]) == 2 and r["n_windows"] == len(y)


# ---------------------------------------------------------------- 附錄：guard-band、事件級
def test_guard_band_excludes_three_windows_each_side_of_label_change():
    from ml.route9_eval import guard_band_mask
    files = np.array(["f"] * 12 + ["g"] * 3)
    starts = np.r_[65 + 8 * np.arange(12), 65 + 8 * np.arange(3)]
    y = np.array([0] * 6 + [1] * 6 + [0] * 3)                  # f 檔在第 6 個視窗換標籤；g 檔沒有變化
    keep = guard_band_mask(files, starts, y)
    assert keep[:3].all() and not keep[3:9].any() and keep[9:].all()      # 變化點前 3 窗＋後 3 窗被排除，剛好 6 個


def test_event_eval_hits_events_and_counts_clean_quiet_segments():
    from ml.route9_eval import event_eval
    n_grid = 1200
    close = np.zeros(n_grid, bool)
    close[500:530] = True                                           # 一個 30 幀閉眼事件
    masks = {"f": {"close": close, "yawn": np.zeros(n_grid, bool), "alert_ok": np.ones(n_grid, bool)}}
    starts = 65 + 8 * np.arange(130)
    files = np.array(["f"] * len(starts))
    P = np.zeros((len(starts), 4)); P[:, 0] = 1.0                    # 全部判 normal
    res = event_eval(P, files, starts, masks, 1, 2, [0.5])
    assert res[0.5]["drowsy_hit"] == 0.0 and res[0.5]["n_drowsy"] == 1
    hit = (starts + 90 >= 530 - 90) & (starts + 90 <= 530)
    P[hit, 1], P[hit, 0] = 0.9, 0.1                                  # 事件結束前 3 秒內的視窗判睏 -> 命中
    res = event_eval(P, files, starts, masks, 1, 2, [0.5])
    assert res[0.5]["drowsy_hit"] == 1.0
    # 清醒段（>=300 幀無事件）：事件前 [0,500) 內的視窗只有命中視窗外的那些是安靜的；它們 P(睏)=0 -> 無誤報
    assert res[0.5]["n_alert"] >= 1


# ---------------------------------------------------------------- 報告與出處
def test_report_states_three_modes_and_that_whole_is_not_available_on_car(tmp_path):
    from ml.train_stats_lr import write_mode_comparison
    one = {"cv_all": {"balanced_acc": 0.8, "macro_f1": 0.7, "n_windows": 100},
           "cv_by_dataset": {"dmd": {"balanced_acc": 0.7, "macro_f1": 0.6, "n_windows": 40},
                             "nitymed_fl3d": {"balanced_acc": 0.9, "macro_f1": 0.8, "n_windows": 60}},
           "holdout": {"lr": {"balanced_acc": 0.75, "macro_f1": 0.7, "n_windows": 30, "ci90": (0.6, 0.85)}, "videos": {"holdout": 5, "train": 39, "official_holdout": 5},
                       "per_video": {"V0": {"balanced_acc": 0.7, "macro_f1": 0.6, "n_windows": 6}}},
           "n_windows": 100, "n_groups": 20, "excluded": ["x.csv"]}
    lines = write_mode_comparison({"awake2s": one, "whole": one, "first2s": one}, primary="awake2s")
    text = "\n".join(lines)
    for k in ("awake2s", "whole", "first2s", "非上車可得", "[0.600, 0.850]", "V0", "x.csv", "上車可得"):
        assert k in text


# ---------------------------------------------------------------- 上車路徑檢查
def test_onboard_check_feeds_live_classifier_and_groups_index_by_window_label(tmp_path):
    from ml.multi_dataset import load_raw
    from ml.route9_eval import onboard_check
    from src.detectors.fatigue_features import FEATURE_COLUMNS
    from src.detectors.window_stats import FEATURE_NAMES as FN
    _write(tmp_path / "v", "c", n=400)
    raw = load_raw(tmp_path / "v" / "c.csv")
    classes = ["normal", "drowsiness", "yawning", "inattention"]
    coef = np.zeros((4, len(FN)))
    model = {"type": "stats_lr", "feature_names": list(FN), "feature_columns": list(FEATURE_COLUMNS), "classes": classes,
             "window_frames": 90, "stride_frames": 8, "fps": 30, "scaler_mean": [0.0] * len(FN), "scaler_scale": [1.0] * len(FN),
             "coef": coef.tolist(), "intercept": [0.0, 10.0, -50.0, -50.0]}      # 幾乎恆判 drowsiness -> 指數 ≈ 100
    mp = tmp_path / "m.json"
    mp.write_text(json.dumps(model))
    W = raw["_warmup"]
    res = onboard_check(mp, raw, lambda lo, hi: "normal" if lo < 200 + W else "drowsiness")
    assert set(res) == {"normal", "drowsiness"} and res["normal"]["mean_index"] > 95 and res["drowsiness"]["n"] > 5
    # 標籤視窗的幀號必須是原始幀號（列號＋暖機）：第一個推論在第 90 列，涵蓋原始幀 [W, W+90) -> lo = W < 200+W -> normal
    assert res["normal"]["n"] >= 1


def test_provenance_meta_adds_git_head_and_no_awake_exclusions_only_when_given():
    from ml.train_stats_lr import provenance_meta
    gate = {"validation_sha256": "abc", "skipped": False, "review_sha256": None}
    base = provenance_meta(gate, {}, "awake2s", ["dmd"])
    assert "git_head" not in base and "excluded_no_awake_segment" not in base
    m = provenance_meta(gate, {}, "awake2s", ["dmd"], git_head="deadbeef", awake_excluded=["/x/a.csv"])
    assert m["git_head"] == "deadbeef" and m["excluded_no_awake_segment"] == ["/x/a.csv"] and m["reference_mode"] == "awake2s"


def test_appendix_lines_define_guard_band_and_event_level_and_use_oof_predictions():
    from ml.route9_eval import appendix_lines
    from ml.train_stats_lr import evaluate_reference_mode
    classes = ["normal", "drowsiness", "yawning", "inattention"]
    rng = np.random.default_rng(1)
    n, per = 6, 130
    files = np.repeat([f"f{i}" for i in range(n)], per)
    starts = np.tile(65 + 8 * np.arange(per), n)
    y = np.tile(np.r_[np.zeros(60, int), np.ones(70, int)], n)          # 每支影片前 60 窗 normal、後 70 窗 drowsiness
    X = rng.normal(0, 1, (n * per, 10))
    X[:, 0] += y * 3
    g = np.array([f"dmd-subject:{f}" for f in files])
    ds = np.array(["dmd"] * len(y))
    res = evaluate_reference_mode(X, y, g, ds, set(), 4, power=1.0, mode="awake2s")
    close = np.zeros(65 + 8 * per + 90, bool)
    close[65 + 8 * 60:] = True                                          # 閉眼事件從第 60 窗起到結尾
    masks = {f: {"close": close, "yawn": np.zeros_like(close), "alert_ok": np.ones_like(close)} for f in set(files.tolist())}
    meta = {"file": files, "window_start": starts, "grid_masks": masks}
    text = "\n".join(appendix_lines(res, (X, y, g, ds, meta), classes))
    assert "附錄 A" in text and "±3" in text and "附錄 B" in text and "事件級" in text and "out-of-fold" in text
    assert f"排除視窗 {6 * n} / {n * per}" in text          # 每支影片 1 個變化點 × 6 個視窗


# ---------------------------------------------------------------- fix round 1
def test_awake2s_searches_forward_when_first_awake_segment_has_no_trusted_frames():
    from ml.train_stats_lr import awake2s_reference
    r = _raw()
    aw = np.zeros(600, bool)
    aw[20:120] = True                                   # 第一段夠長但眼睛完全不可信
    aw[200:300] = True                                  # 第二段正常
    r["eye_available"] = np.ones(600)
    r["eye_available"][20:120] = 0
    r["left_ear"][200:260] = r["right_ear"][200:260] = 0.30
    ear, mar, seg = awake2s_reference(r, aw)
    assert ear == pytest.approx(0.30) and seg[0] == pytest.approx(201 / 30.0)       # 用後面那段
    aw[200:300] = False                                 # 後面也沒有 -> 整支排除
    with pytest.raises(ValueError, match="無清醒校正段"):
        awake2s_reference(r, aw)


def test_loader_awake2s_uses_later_segment_and_excludes_only_when_none_anywhere(tmp_path):
    r, ann = _dmd_clip(tmp_path, open_span=(120, 210))
    _patch(r / "gA-1" / "normal_s1.csv", eye_available=[(120, 150, 0)])      # 第一段清醒的前 30 列眼睛不可信 -> 2 秒內只剩 30 個？（需 >=15）
    # 清醒段 120..210 共 91 列，前 60 列（120..179）中 30 列眼睛不可信、30 列可信 >= 15：仍可用，不應排除
    X, y, g, meta = build_windows(["dmd"], roots={"dmd": r}, annotations_dir=ann, reference="awake2s")
    assert len(y) > 0 and meta["awake_excluded"] == []
    _patch(r / "gA-1" / "normal_s1.csv", eye_available=[(120, 210, 0)])      # 整段清醒區間都不可信 -> 整支排除
    X, y, g, meta = build_windows(["dmd"], roots={"dmd": r}, annotations_dir=ann, reference="awake2s")
    assert len(y) == 0 and len(meta["awake_excluded"]) == 1


def test_awake2s_first2s_fallback_is_opt_in_and_recorded(tmp_path):
    r, ann = _dmd_clip(tmp_path, open_span=(120, 150))                         # 沒有 >=2 秒清醒段
    X0, y0, _, m0 = build_windows(["dmd"], roots={"dmd": r}, annotations_dir=ann, reference="awake2s")
    X1, y1, _, m1 = build_windows(["dmd"], roots={"dmd": r}, annotations_dir=ann, reference="awake2s", awake_fallback_first2s=True)
    assert len(y0) == 0 and len(y1) > 0 and len(m1["awake_fallback"]) == 1 and m1["awake_excluded"] == []
    assert list(m1["calibration"].values())[0]["mode"] == "first2s(後備)"


def test_git_state_deploy_block_and_training_files_digest(tmp_path):
    import hashlib
    from ml.train_stats_lr import check_deploy_allowed, git_state, provenance_meta, training_files_digest
    head, dirty, sha = git_state()
    assert isinstance(dirty, bool) and len(sha) == 64 and (head is None or len(head) == 40)
    check_deploy_allowed(False, True)
    check_deploy_allowed(True, False)
    with pytest.raises(SystemExit, match="未 commit"):
        check_deploy_allowed(True, True)
    (tmp_path / "a.csv").write_text("x")
    (tmp_path / "b.csv").write_text("y")
    d1 = training_files_digest([tmp_path / "b.csv", tmp_path / "a.csv"], tmp_path)
    assert d1 == training_files_digest([tmp_path / "a.csv", tmp_path / "b.csv"], tmp_path)       # 與順序無關
    (tmp_path / "b.csv").write_text("z")
    assert training_files_digest([tmp_path / "a.csv", tmp_path / "b.csv"], tmp_path) != d1          # 內容變了 hash 就變
    gate = {"validation_sha256": "a", "skipped": False, "review_sha256": None}
    m = provenance_meta(gate, {}, "awake2s", ["dmd"], git_dirty=True, code_diff_sha256="d", training_files_sha256=d1)
    assert m["git_dirty"] is True and m["code_diff_sha256"] == "d" and m["training_files_sha256"] == d1


def test_comparison_report_has_selection_bias_note_sensitivity_row_and_dmd_subject_count():
    from ml.train_stats_lr import write_mode_comparison
    base = {"cv_all": {"balanced_acc": 0.8, "macro_f1": 0.7, "n_windows": 100}, "cv_by_dataset": {}, "holdout": None,
            "n_windows": 100, "n_groups": 54, "n_dmd_subjects": 12, "excluded": []}
    sens = {**base, "n_groups": 57, "mode": "awake2s+first2s後備", "sensitivity": True}
    text = "\n".join(write_mode_comparison({"awake2s": base, "awake2s＋first2s 後備（全部 57 組；僅評估、不訓練）": sens}, primary="awake2s"))
    for k in ("選擇偏差", "54 組", "全部 57 組", "12 人", "偏樂觀", "不進訓練"):
        assert k in text
