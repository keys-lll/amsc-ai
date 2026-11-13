"""疲勞程度層：用合成 CSV 測特徵、校正、視窗丟棄規則與 GroupKFold 隔離。"""
import json

import numpy as np
import pytest

from ml.fatigue_level_features import (
    FEATURE_NAMES, compute_reference, load_video, norm_signals, runs, sec_to_frames, video_windows, window_features,
)
from ml import train_fatigue_level as T
from ml.train_fatigue_level import group_folds, load_dataset, oof_proba
from src.detectors.fatigue_features import CSV_COLUMNS


def make_raw(n, fps, ear=0.30, mar=0.10, avail=1.0):
    """合成一支影片的欄位 dict（跟 load_video 回傳格式一樣）。"""
    raw = {c: np.zeros(n) for c in CSV_COLUMNS}
    raw["left_ear"] = np.full(n, ear)
    raw["right_ear"] = np.full(n, ear)
    raw["mar"] = np.full(n, mar)
    for c in ("eye_available", "mouth_available", "pose_available", "face_found"):
        raw[c] = np.full(n, avail)
    raw["left_ear_norm"] = raw["left_ear"] / 0.30
    raw["right_ear_norm"] = raw["right_ear"] / 0.30
    raw["mar_norm"] = raw["mar"] / 0.10
    raw["t"] = np.arange(n) / fps
    raw["_meta"] = {"source_fps": fps}
    return raw


def write_video(d, stem, raw, label, sha="x"):
    cols = list(CSV_COLUMNS)
    lines = [",".join(cols)] + [",".join(repr(float(raw[c][i])) for c in cols) for i in range(len(raw["t"]))]
    (d / f"{stem}.csv").write_text("\n".join(lines))
    (d / f"{stem}.json").write_text(json.dumps({"label": label, "source_fps": raw["_meta"]["source_fps"],
                                                "warmup_frames_skipped": 5, "video_sha256": sha}))


def test_fps_conversion():
    assert sec_to_frames(60, 30) == 1800
    assert sec_to_frames(60, 24) == 1440
    assert sec_to_frames(10, 29.97) == 300
    # 視窗幀數跟著 fps：24 fps 下 130 秒影片 -> 切點用 1440/240 幀
    raw = make_raw(65 + 24 * 130, 24)
    feats, total, dropped, _ = video_windows(raw, "own2s")
    assert total == 8 and dropped == 0   # (130-60)/10+1


def test_perclos_and_events():
    fps = 10.0
    n = 600
    ear = np.ones(n)
    ear[100:105] = 0.5      # 0.5 秒（不算 >0.5）
    ear[400] = 0.5          # 單幀雜訊：不算事件（最短 2 幀）
    ear[200:220] = 0.5      # 2.0 秒
    ear[300:303] = 0.75     # 只 < 0.8
    f = window_features(ear, np.zeros(n), np.zeros(n), np.ones(n, bool), np.ones(n, bool), np.ones(n, bool), fps)
    assert f["perclos"] == pytest.approx(26 / 600)
    assert f["perclos_08"] == pytest.approx(29 / 600)
    assert f["closures_per_min"] == pytest.approx(2.0)      # 60 秒內 2 次
    assert f["mean_closure_s"] == pytest.approx(1.25)
    assert f["max_closure_s"] == pytest.approx(2.0)
    assert f["long_closures"] == 1.0
    assert f["unusable_ratio"] == 0.0


def test_unusable_frames_break_events_and_counted():
    ear = np.full(100, 0.5)
    use = np.ones(100, bool)
    use[50] = False
    f = window_features(ear, np.zeros(100), np.zeros(100), np.ones(100, bool), use, np.ones(100, bool), 10.0)
    assert f["unusable_ratio"] == pytest.approx(0.01)
    assert f["closures_per_min"] == pytest.approx(2 / (100 / 10 / 60))   # 被切成兩段


def test_yawn_needs_one_second():
    fps = 10.0
    mar = np.zeros(600)
    mar[0:9] = 3.0     # 0.9 秒不算
    mar[100:115] = 3.0  # 1.5 秒算
    f = window_features(np.ones(600), mar, np.zeros(600), np.ones(600, bool), np.ones(600, bool), np.ones(600, bool), fps)
    assert f["yawns_per_min"] == pytest.approx(1.0)
    assert runs([1, 1, 0, 1]) == [2, 1]


def test_cross_reference_uses_kss0(tmp_path):
    # kss0 睜眼 EAR=0.40；kss10 的 CSV 自帶 norm 以為基準 0.30。cross 必須用 kss0 的 0.40 重算
    fps = 10.0
    n = 65 + 700
    s = tmp_path / "p1"
    s.mkdir()
    write_video(s, "0", make_raw(n, fps, ear=0.40), "kss0")
    write_video(s, "10", make_raw(n, fps, ear=0.30), "kss10")
    raw0 = load_video(s / "0.csv")
    ref = compute_reference(raw0, fps)
    assert ref[0] == pytest.approx(0.40)
    raw10 = load_video(s / "10.csv")
    ear_cross, _ = norm_signals(raw10, "cross", ref)
    assert ear_cross[0] == pytest.approx(0.75)           # 0.30/0.40，不是 1.0
    ear_own, _ = norm_signals(raw10, "own2s")
    assert ear_own[0] == pytest.approx(1.0)
    # 缺 kss0 的人在 cross 被排除，own2s 保留
    s2 = tmp_path / "p2"
    s2.mkdir()
    write_video(s2, "10", make_raw(n, fps), "kss10")
    wins, info = load_dataset(tmp_path, "cross")
    assert "p2" in info["excluded"] and {w["subject"] for w in wins} == {"p1"}
    wins2, _ = load_dataset(tmp_path, "own2s")
    assert {w["subject"] for w in wins2} == {"p1", "p2"}


def test_reference_only_first_60_seconds():
    fps = 10.0
    raw = make_raw(65 + 2000, fps, ear=0.30)
    raw["left_ear"][65 + 600:] = 0.9   # 60 秒之後的值不該影響基準
    raw["right_ear"][65 + 600:] = 0.9
    assert compute_reference(raw, fps)[0] == pytest.approx(0.30)


def test_window_drop_rule_and_warmup():
    fps = 10.0
    raw = make_raw(65 + 700, fps)          # 丟 65 幀後剩 700 幀＝70 秒 -> 2 個視窗
    raw["eye_available"][65:65 + 200] = 0   # 第 1 視窗(0-600)有 200 幀不可用＝66.7% 可用 -> 丟；第 2 視窗(100-700)只含 100 幀＝83% -> 留
    feats, total, dropped, _ = video_windows(raw, "own2s")
    assert (total, dropped, len(feats)) == (2, 1, 1)
    # 暖機：前 65 幀的不可用不影響
    raw2 = make_raw(65 + 600, fps)
    raw2["eye_available"][:65] = 0
    assert video_windows(raw2, "own2s")[1:] == (1, 0, 0)


def test_group_kfold_no_subject_leak():
    groups = np.array([f"s{i}" for i in range(6) for _ in range(5)])
    for tr, te in group_folds(groups, 3):
        assert not set(groups[tr]) & set(groups[te])
    # oof 也要完整跑完：6 人、3 類、每人各 6 個視窗
    rng = np.random.default_rng(0)
    y = np.tile([0, 1, 2], 10)
    X = rng.normal(size=(30, 2)) + y[:, None]
    P = oof_proba(X, y, groups)
    assert not np.isnan(P).any()
    assert len(FEATURE_NAMES) == 11


def test_eye_and_mouth_flags_independent():
    # 嘴不可用不該丟掉閉眼資訊；眼不可用不該影響哈欠
    n = 600
    ear = np.full(n, 0.5)
    mar = np.full(n, 3.0)
    f = window_features(ear, mar, np.zeros(n), np.ones(n, bool), np.ones(n, bool), np.zeros(n, bool), 10.0)
    assert f["perclos"] == 1.0 and f["yawns_per_min"] == 0.0 and f["unusable_ratio"] == 1.0
    f = window_features(ear, mar, np.zeros(n), np.ones(n, bool), np.zeros(n, bool), np.ones(n, bool), 10.0)
    assert f["perclos"] == 0.0 and f["yawns_per_min"] == pytest.approx(1.0)


def test_single_frame_closure_not_event():
    ear = np.ones(600)
    ear[10] = 0.1
    f = window_features(ear, np.zeros(600), np.zeros(600), np.ones(600, bool), np.ones(600, bool), np.ones(600, bool), 10.0)
    assert f["closures_per_min"] == 0.0 and f["perclos"] == pytest.approx(1 / 600)


def test_own60s_excludes_reference_segment():
    fps = 10.0
    raw = make_raw(65 + 1300, fps)   # 130 秒 -> 起點 0..70 秒共 8 個視窗，起點 < 60 秒的 6 個在基準段內
    feats, total, dropped, nref = video_windows(raw, "own60s", (0.30, 0.10), exclude_ref_segment=True)
    assert (total, nref, len(feats)) == (8, 6, 2)


def _make_subject(root, name, fps=10.0, scales=(0.40, 0.30, 0.30)):
    d = root / name
    d.mkdir()
    for stem, sc in zip(("0", "5", "10"), scales):
        write_video(d, stem, make_raw(65 + 1300, fps, ear=sc), "kss" + stem, "sha" + stem)


def test_load_dataset_cross_ref_from_kss0(tmp_path):
    _make_subject(tmp_path, "p1")
    wins, _ = load_dataset(tmp_path, "cross")
    by = {}
    for w in wins:
        by.setdefault(w["video"], []).append(w["feats"]["ear_norm_mean"])
    assert np.allclose(by["p1/kss10"], 0.75) and np.allclose(by["p1/kss5"], 0.75)   # 0.30/0.40，不是 1.0
    assert np.allclose(by["p1/kss0"], 1.0)
    assert len(by["p1/kss0"]) == 2           # kss0 的基準段視窗不評估（8 個中丟 6 個）
    wins60, _ = load_dataset(tmp_path, "own60s")
    assert all(np.allclose([w["feats"]["ear_norm_mean"] for w in wins60 if w["video"] == v], 1.0) for v in ("p1/kss0", "p1/kss10"))


def test_label_stem_mismatch_excluded(tmp_path):
    _make_subject(tmp_path, "p1")
    meta = json.loads((tmp_path / "p1" / "5.json").read_text())
    meta["label"] = "kss10"
    (tmp_path / "p1" / "5.json").write_text(json.dumps(meta))
    wins, info = load_dataset(tmp_path, "own2s")
    assert "p1/kss5" in info["excluded"] and "p1/kss5" not in {w["video"] for w in wins}


def _synthetic_xy(n_subj=6):
    rng = np.random.default_rng(0)
    g = np.array([f"s{i}" for i in range(n_subj) for _ in range(9)])
    y = np.tile(np.repeat([0, 1, 2], 3), n_subj)
    return rng.normal(size=(len(y), 2)) + y[:, None] * 0.5, y, g


def test_scaler_fit_only_on_train_fold(monkeypatch):
    X, y, g = _synthetic_xy()
    sizes = []
    orig = T.StandardScaler.fit

    def spy(self, Xf, *a, **k):
        sizes.append(len(Xf))
        return orig(self, Xf, *a, **k)

    monkeypatch.setattr(T.StandardScaler, "fit", spy)
    oof_proba(X, y, g)
    folds = group_folds(g, 5)
    assert sizes == [len(tr) for tr, _ in folds] and all(s < len(y) for s in sizes)


def test_baseline_and_model_share_folds(monkeypatch):
    calls = []
    orig = T.group_folds
    monkeypatch.setattr(T, "group_folds", lambda g, k: calls.append([tuple(te) for _, te in orig(g, k)]) or orig(g, k))
    wins = [{"subject": f"s{i}", "video": f"s{i}/kss{[0, 5, 10][j]}", "level": j, "feats": {n: float(i + j) + 0.1 * r for n in FEATURE_NAMES}}
            for i in range(6) for j in range(3) for r in range(3)]
    T.evaluate_pair(wins, boot_n=5)
    assert len(calls) == 2 and calls[0] == calls[1]


def test_bootstrap_resamples_subjects():
    # 2 個受試者：一個全對、一個全錯 -> 以受試者重抽，視窗 bacc 區間必須很寬（含 0 與 1 兩端），不是視窗層級的窄區間
    def unit(correct):
        P = np.tile([1.0, 0, 0] if correct else [0, 0, 1.0], (50, 1))
        return {"y": np.zeros(50, int), "P": P, "videos": [(0, P[0])], "m0": 0.0, "m10": None}
    ci, _, diff = T.bootstrap_pair([unit(True), unit(False)], [unit(True), unit(False)], n=300)
    assert ci["win_bacc"][0] == 0.0 and ci["win_bacc"][1] == 1.0
    assert diff == (0.0, 0.0)


def _write_null(root, n_subj=12, sd=0.12, seed=2):
    """監督者零訊號合成：三等級眨眼統計完全相同，只有各錄影段 EAR 尺度（對數常態 sd）不同。"""
    rng = np.random.default_rng(seed)
    for s in range(n_subj):
        fps = [24.0, 30.0, 29.97][s % 3]
        base = rng.uniform(0.25, 0.35)
        d = root / f"s{s:02d}"
        d.mkdir()
        for stem in ("0", "5", "10"):
            n = int(fps * 300)
            scale = np.exp(rng.normal(0, sd))
            ear = rng.normal(base * scale, 0.015, n)
            t = 0.0
            while True:
                t += rng.exponential(60 / 15)
                i = int(t * fps)
                if i >= n:
                    break
                ear[i:i + max(1, int(rng.exponential(0.2) * fps))] = base * scale * 0.3
            raw = make_raw(n, fps)
            raw["left_ear"] = ear
            raw["right_ear"] = ear
            raw["mar"] = np.abs(rng.normal(0.1, 0.01, n))
            raw["pitch"] = rng.normal(0, 2, n)
            ref = np.percentile(ear[:int(2 * fps)], 80)
            raw["left_ear_norm"] = raw["right_ear_norm"] = ear / ref
            raw["mar_norm"] = raw["mar"] / 0.1
            write_video(d, stem, raw, "kss" + stem, f"{s}{stem}")


def test_null_signal_fails_gate(tmp_path):
    _write_null(tmp_path)
    results, _, _ = T.run_all(tmp_path, boot_n=20)
    verdict = T.stop_loss(results, smoke=False)
    assert verdict["overall"] == "fail"
    assert not all(p for _, _, p in verdict["own60s"])   # own60s 不被尺度偏差騙過


def test_smoke_verdict_undetermined():
    r = {"model": {"metrics": {}, "ci": {}}, "baseline": {"metrics": {}, "ci": {}}, "diff_ci": (float("nan"),) * 2}
    assert T.stop_loss({"cross": r, "own60s": r}, smoke=True)["overall"] == "undetermined"
