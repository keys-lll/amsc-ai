"""2026-10-02新增（路五）：FL3D 逐幀標籤解析、視窗規則、nitymed_fl3d 載入、holdout 分割、來源互斥。"""
import json

import numpy as np
import pytest

from ml.fl3d_annotations import frame_label_arrays, load_fl3d_frame_labels, window_label_fl3d
from tests.test_multi_dataset import _write


def _ann(tmp_path, d, name="annotations_all.json"):
    p = tmp_path / name
    p.write_text(json.dumps({f"./classification_frames/{v}/frame{n}.jpg": {"driver_state": s, "landmarks": [1, 2]}
                             for v, fr in d.items() for n, s in fr.items()}))
    return p


def test_parse_groups_by_video_and_int_frame(tmp_path):
    p = _ann(tmp_path, {"P1_720": {5: "alert", 7: "yawning"}, "P2_720": {0: "microsleep"}})
    out = load_fl3d_frame_labels(p)
    assert out == {"P1_720": {5: "alert", 7: "yawning"}, "P2_720": {0: "microsleep"}}


def test_frame_arrays_zero_one_and_out_of_range_ignored():
    a = frame_label_arrays({0: "alert", 2: "microsleep", 3: "yawning", 99: "alert"}, 5)
    assert set(a) == {"alert", "microsleep", "yawning", "labeled"}
    assert a["alert"].tolist() == [1, 0, 0, 0, 0] and a["microsleep"].tolist() == [0, 0, 1, 0, 0]
    assert a["yawning"].tolist() == [0, 0, 0, 1, 0] and a["labeled"].tolist() == [1, 0, 1, 1, 0]


def _arr(n=90, alert=(), micro=(), yawn=()):
    a = {k: np.zeros(n, np.uint8) for k in ("alert", "microsleep", "yawning", "labeled")}
    for k, rs in (("alert", alert), ("microsleep", micro), ("yawning", yawn)):
        for lo, hi in rs:
            a[k][lo:hi] = 1
            a["labeled"][lo:hi] = 1
    return a


def test_window_yawning_needs_15_frames_and_beats_microsleep():
    assert window_label_fl3d(_arr(alert=[(0, 70)], yawn=[(70, 85)]), 0, 90) == "yawning"
    assert window_label_fl3d(_arr(alert=[(0, 60)], micro=[(60, 90)], yawn=[(10, 24)]), 0, 90) != "yawning"   # 14 幀不夠
    assert window_label_fl3d(_arr(micro=[(0, 30)], yawn=[(40, 55)]), 0, 90) == "yawning"


def test_window_drowsiness_needs_15_consecutive_microsleep():
    assert window_label_fl3d(_arr(alert=[(0, 50)], micro=[(50, 65)]), 0, 90) == "drowsiness"
    # 兩段各 10 幀（共 20）不連續 -> 不是 drowsiness；有 microsleep 幀所以也不是 normal -> 跳過
    assert window_label_fl3d(_arr(alert=[(0, 40)], micro=[(40, 50), (60, 70)]), 0, 90) is None


def test_window_normal_needs_half_alert_and_no_bad_frames():
    assert window_label_fl3d(_arr(alert=[(0, 60)]), 0, 90) == "normal"           # 有標籤幀 100% alert
    assert window_label_fl3d(_arr(alert=[(0, 5)]), 0, 90) == "normal"            # 少量標籤但全 alert（>=50% 規則）
    assert window_label_fl3d(_arr(alert=[(0, 60)], micro=[(60, 63)]), 0, 90) is None   # 混了 3 幀 microsleep -> 跳過
    assert window_label_fl3d(_arr(alert=[(0, 60)], yawn=[(60, 62)]), 0, 90) is None


def test_window_unlabeled_is_skipped():
    assert window_label_fl3d(_arr(), 0, 90) is None


def _csv_tree(root, video, **kw):
    _write(root / f"n_{video}", f"drowsiness_{video}", **kw)


def test_loader_labels_windows_and_ignores_extra_frames(tmp_path):
    from ml.multi_dataset import build_windows
    root = tmp_path / "nit"
    _csv_tree(root, "V1_720", n=400, closed=(200, 400))
    # 重取樣 30 fps 且 source 30 fps：視窗 0 = 重取樣幀 [65,155)；前 200 幀 alert、之後 microsleep 到結尾，幀號超界(403，差 3 列在容許內)忽略
    ann = _ann(tmp_path, {"V1_720": {**{i: "alert" for i in range(0, 200)}, **{i: "microsleep" for i in range(200, 399)}, 403: "alert"}})
    X, y, g, meta = build_windows(["nitymed_fl3d"], roots={"nitymed_fl3d": root}, fl3d_annotations=ann)
    assert len(y) > 0 and set(g) == {"nitymed_fl3d:V1_720"} and set(meta["dataset"]) == {"nitymed_fl3d"}
    assert "normal" in set(y) and "drowsiness" in set(y)
    assert meta["dropped_windows"].get("nitymed_fl3d", 0) >= 1                    # 跨界的混雜視窗被跳過並計數


def test_loader_skips_video_when_labels_run_beyond_video(tmp_path):
    from ml.multi_dataset import build_windows
    root = tmp_path / "nit"
    _csv_tree(root, "V2_720", n=400)
    ann = _ann(tmp_path, {"V2_720": {i: "alert" for i in range(0, 420)}})        # max N=419 > 400+10：標籤跑到影片外
    X, y, g, meta = build_windows(["nitymed_fl3d"], roots={"nitymed_fl3d": root}, fl3d_annotations=ann)
    assert len(y) == 0 and any("V2_720" in s["what"] and "mismatch" in s["reason"] for s in meta["skipped"])


def test_labels_ending_early_are_fine_and_unverifiable_video_is_kept(tmp_path):
    from ml.multi_dataset import build_windows
    root = tmp_path / "nit"
    _csv_tree(root, "V4_720", n=400)
    ann = _ann(tmp_path, {"V4_720": {i: "alert" for i in range(0, 300)}})        # 標籤提早結束、沒有 microsleep／yawning -> 無法驗證但保留
    X, y, g, meta = build_windows(["nitymed_fl3d"], roots={"nitymed_fl3d": root}, fl3d_annotations=ann)
    assert len(y) > 0 and meta["alignment_unverified"] == ["V4_720"]


def _aligned_video(tmp_path, name, ear_closed, **ann_kw):
    from ml.multi_dataset import build_windows
    root = tmp_path / f"nit_{name}"
    _write(root / f"n_{name}", f"drowsiness_{name}", n=400, closed=(200, 300))   # 第 200-299 列閉眼：EAR 0.05 vs 0.27
    states = {i: "alert" for i in range(0, 200)}
    states.update({i: "microsleep" for i in range(*ear_closed)})
    ann = _ann(tmp_path, {name: states}, f"a_{name}.json")
    return build_windows(["nitymed_fl3d"], roots={"nitymed_fl3d": root}, fl3d_annotations=ann)


def test_alignment_check_passes_when_microsleep_labels_match_closed_eyes(tmp_path):
    X, y, g, meta = _aligned_video(tmp_path, "OK_720", (200, 300))
    assert len(y) > 0 and not any("alignment" in s["reason"] for s in meta["skipped"])


def test_alignment_check_fails_when_labels_are_shifted(tmp_path):
    X, y, g, meta = _aligned_video(tmp_path, "BAD_720", (300, 400))               # 標籤落在睜眼的幀 -> EAR 比約 1.0
    # 2026-10-03（路八 fix round 1）：EAR 比值只記錄、不再自動跳過（排除只來自驗證 FAIL 與人工裁定）
    assert len(y) > 0 and meta["alignment_failed"] and meta["alignment_failed"][0][0] == "BAD_720"


def test_loader_missing_annotation_file_is_recorded(tmp_path):
    from ml.multi_dataset import build_windows
    root = tmp_path / "nit"
    _csv_tree(root, "V3_720")
    X, y, g, meta = build_windows(["nitymed_fl3d"], roots={"nitymed_fl3d": root}, fl3d_annotations=tmp_path / "none.json")
    assert len(y) == 0 and meta["skipped"]


def test_holdout_videos_and_mask(tmp_path):
    from ml.train_stats_lr import fl3d_holdout_mask, load_fl3d_holdout_videos
    _ann(tmp_path, {"A_720": {1: "alert"}}, "annotations_all.json")
    _ann(tmp_path, {"B_720": {1: "alert"}, "C_720": {2: "alert"}}, "annotations_holdout.json")
    hv = load_fl3d_holdout_videos(tmp_path / "annotations_all.json")
    assert hv == {"B_720", "C_720"}
    g = np.array(["nitymed_fl3d:A_720", "nitymed_fl3d:B_720", "dmd-subject:x", "nitymed_fl3d:C_720"])
    assert fl3d_holdout_mask(g, hv).tolist() == [False, True, False, True]


def test_fl3d_holdout_eval_trains_on_train_videos_only():
    from ml.train_stats_lr import fit_lr, fl3d_holdout_eval
    rng = np.random.default_rng(0)
    n = 40
    X = np.vstack([rng.normal(0, 1, (n * 4, 10))])
    y = np.array([0, 1] * (n * 2))
    X[:, 0] += y * 4
    g = np.array([f"nitymed_fl3d:V{i // 20}" for i in range(n * 4)])
    ds = np.array(["nitymed_fl3d"] * (n * 4))
    r = fl3d_holdout_eval(X, y, g, ds, {"V99"}, 4)               # 沒有 holdout 片 -> None
    assert r is None
    r = fl3d_holdout_eval(X, y, g, ds, {"V0", "V1"}, 4)
    assert r["videos"] == {"official_holdout": 2, "holdout": 2, "train": 6}
    assert r["lr"]["n_windows"] == 40 and r["gbt"]["n_windows"] == 40 and r["lr"]["balanced_acc"] > 0.8


def test_sources_mutually_exclusive():
    from ml.multi_dataset import DEFAULT_SOURCES, validate_sources
    assert DEFAULT_SOURCES == ("uta", "nitymed_fl3d", "dmd", "dmd_distraction")
    validate_sources(["uta", "nitymed_fl3d"])
    validate_sources(["nitymed", "yawdd"])
    with pytest.raises(ValueError, match="nitymed"):
        validate_sources(["nitymed", "nitymed_fl3d"])


def _mar_video(tmp_path, name, mar_open):
    from ml.multi_dataset import build_windows
    root = tmp_path / f"nit_{name}"
    _write(root / f"n_{name}", f"yawning_{name}", n=400, mar_open=mar_open)      # 嘴張大的列 mar=0.2，其餘 0.02（地板 0.02）
    states = {i: "alert" for i in range(0, 200)}
    states.update({i: "yawning" for i in range(200, 300)})
    ann = _ann(tmp_path, {name: states}, f"a_{name}.json")
    return build_windows(["nitymed_fl3d"], roots={"nitymed_fl3d": root}, fl3d_annotations=ann)


def test_alignment_check_yawning_branch_pass_and_fail(tmp_path):
    X, y, g, meta = _mar_video(tmp_path, "YP_720", (200, 300))                    # 比值 0.2/0.02 = 10 >= 2
    assert len(y) > 0 and meta["alignment_failed"] == []
    X, y, g, meta = _mar_video(tmp_path, "YF_720", (300, 400))                    # 標籤落在閉嘴幀：比值 1 < 2
    assert len(y) > 0 and meta["alignment_failed"] and meta["alignment_failed"][0][0] == "YF_720"


def test_build_windows_itself_rejects_both_nitymed_sources(tmp_path):
    from ml.multi_dataset import build_windows
    with pytest.raises(ValueError, match="nitymed"):
        build_windows(["nitymed", "nitymed_fl3d"], roots={}, fl3d_annotations=tmp_path / "x.json")
