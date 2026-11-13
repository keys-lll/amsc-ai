"""2026-10-03新增（路八）：訓練前資料驗證 ml/validate_dataset 與訓練閘門 ml/validation_gate 的合成案例。

每個檢查至少一個 PASS 與一個 FAIL（或 WARN）案例；重點重現昨晚的真實事故：
同一人 s5 兩段錄影，json／mp4 時間戳被 staging 配錯。
"""
import json
import os
import time

import cv2
import numpy as np
import pytest

from ml import validate_dataset as vd
from ml import validation_gate as _vg0
_ORIG_EXTRACTION_RUNNING = _vg0.extraction_running
_REAL_FRAME_COUNT = vd.video_frame_count
from ml.multi_dataset import build_windows
from ml.validation_gate import apply_gate
from src.detectors.fatigue_features import CSV_COLUMNS
from src.utils.camera import CameraManager
from tests.test_multi_dataset import _write

TS1, TS2 = "20190312T103520", "20190313T141728"


def _target_name(prefix, ts, suffix):
    """真實 DMD 檔名：gB_10_s5_2019-03-12T10;35;20+01;00_rgb_face.mp4"""
    d, t = ts.split("T")
    return f"{prefix}_{d[:4]}-{d[4:6]}-{d[6:]}T{t[:2]};{t[2:4]};{t[4:]}+01;00_{suffix}"


def _make_video(path, n=300, size=(64, 48)):
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, size)
    for i in range(n):
        vw.write(np.full((size[1], size[0], 3), i % 255, np.uint8))
    vw.release()


def _make_dmd(tmp, subject="gB-10", ts=TS1, mp4_ts=None, ann_ts=None, n=300, total=None, actions=None, sidecar_video=None,
              video=False, root="dmd", annroot="ann", kind="drowsiness", **wkw):
    """合成一筆 DMD 錄影：特徵 CSV＋sidecar、staged 的標註 symlink 與 mp4 symlink（指向像真的長檔名的實體檔）。
    mp4_ts／ann_ts 可以故意錯開，重現 staging 配錯。"""
    W = CameraManager.OPENCV_WARMUP_FRAMES
    actions = [(t, [(a + W, b + W) for a, b in iv]) for t, iv in (actions or [])]     # 測試用「CSV 列號」表示標註，這裡換成影片幀號
    pre = subject.replace("-", "_") + "_s5"
    stem = f"{pre}_{ts}"
    feat = tmp / root / subject
    _write(feat, f"normal_{stem}", n=n, **wkw)
    sc = json.loads((feat / f"normal_{stem}.json").read_text())
    stage = tmp / annroot / subject
    stage.mkdir(parents=True, exist_ok=True)
    sc["video"] = sidecar_video or str(stage / f"normal_{stem}.mp4")
    (feat / f"normal_{stem}.json").write_text(json.dumps(sc))
    real = tmp / "real"
    real.mkdir(exist_ok=True)
    # uri＝標註自己宣告的臉部影片（真實 DMD 的格式：gB/10/s5/<檔名>），永遠指向「這份標註自己那段錄影」的 mp4
    uri = f"{subject.replace('-', '/')}/s5/{_target_name(pre, ann_ts or ts, 'rgb_face.mp4')}"
    doc = {"openlabel": {"streams": {"face_camera": {"uri": uri, "stream_properties": {"total_frames": n + W if total is None else total}}},
                         "actions": {str(i): {"name": "", "type": t, "frame_intervals": [{"frame_start": a, "frame_end": b} for a, b in iv]}
                                     for i, (t, iv) in enumerate(actions)}}}
    ann_real = real / _target_name(pre, ann_ts or ts, f"rgb_ann_{kind}.json")
    ann_real.write_text(json.dumps(doc))
    mp4_real = real / _target_name(pre, mp4_ts or ts, "rgb_face.mp4")
    if video:
        _make_video(mp4_real, n)
    else:
        mp4_real.write_bytes(b"not a video")
    for link, tgt in ((stage / f"{stem}.json", ann_real), (stage / f"normal_{stem}.mp4", mp4_real)):
        if link.is_symlink() or link.exists():
            link.unlink()
        link.symlink_to(tgt)
    return stem


def _cfg(tmp, **kw):
    return vd.Config(roots={"dmd": tmp / "dmd", "dmd_distraction": tmp / "dd", "nitymed_fl3d": tmp / "nity", "uta": tmp / "uta"},
                     dmd_ann=tmp / "ann", dd_ann=tmp / "ddann", fl3d_ann=tmp / "fl3d" / "annotations_all.json",
                     nitymed_staged=tmp / "nstaged", sheets_dir=tmp / "sheets", sheets=kw.pop("sheets", False), identity=kw.pop("identity", False), **kw)


def _rec(doc, stem=None, source=None):
    rs = [r for r in doc["recordings"] if (stem is None or stem in r["csv"]) and (source is None or r["source"] == source)]
    assert len(rs) == 1, [r["csv"] for r in doc["recordings"]]
    return rs[0]


def _st(doc, check, **kw):
    return _rec(doc, **kw)["checks"][check]["status"]


_REAL_EXTRACTION_RUNNING = vg_orig = None


@pytest.fixture(autouse=True)
def _no_real_video_probe(monkeypatch):
    monkeypatch.setattr(vd.vg, "extraction_running", lambda roots=None: False)     # 預設：沒有抽特徵程序在跑
    # 合成 mp4 多半是假檔：預設讓 cv2 幀數探測回 300（合成 CSV 的列數），需要時各測試自己改
    monkeypatch.setattr(vd, "video_frame_count", lambda p: 300)


# ---------------- 1 pairing ----------------
def test_pairing_pass_when_stem_and_timestamps_agree(tmp_path):
    _make_dmd(tmp_path)
    doc = vd.validate(["dmd"], _cfg(tmp_path))
    c = _rec(doc)["checks"]["pairing"]
    assert c["status"] == "PASS" and c["reason"]


def test_pairing_fail_when_mp4_timestamp_differs_from_annotation(tmp_path):
    # 昨晚事故：同一人 s5 兩段錄影，影片抓到另一段
    _make_dmd(tmp_path, mp4_ts=TS2)
    doc = vd.validate(["dmd"], _cfg(tmp_path))
    c = _rec(doc)["checks"]["pairing"]
    assert c["status"] == "FAIL" and "20190313" in c["reason"] and "20190312" in c["reason"]


def test_pairing_fail_when_annotation_timestamp_differs_from_csv_stem(tmp_path):
    _make_dmd(tmp_path, ann_ts=TS2)
    assert _st(vd.validate(["dmd"], _cfg(tmp_path)), "pairing") == "FAIL"


def test_pairing_fail_when_sidecar_video_stem_differs(tmp_path):
    # 昨天的狀態：sidecar 還寫著沒有時間戳的舊檔名
    _make_dmd(tmp_path, sidecar_video=str(tmp_path / "ann" / "gB-10" / "normal_gB_10_s5.mp4"))
    c = _rec(vd.validate(["dmd"], _cfg(tmp_path)))["checks"]["pairing"]
    assert c["status"] == "FAIL" and "sidecar" in c["reason"]


def test_pairing_fail_when_mp4_missing(tmp_path):
    stem = _make_dmd(tmp_path)
    (tmp_path / "ann" / "gB-10" / f"normal_{stem}.mp4").unlink()
    assert _st(vd.validate(["dmd"], _cfg(tmp_path)), "pairing") == "FAIL"


# ---------------- 2 frames ----------------
def test_frames_pass_within_ten(tmp_path):
    _make_dmd(tmp_path, total=308)
    assert _st(vd.validate(["dmd"], _cfg(tmp_path)), "frames") == "PASS"


def test_frames_fail_when_annotation_total_differs_more_than_ten(tmp_path):
    _make_dmd(tmp_path, total=330)
    c = _rec(vd.validate(["dmd"], _cfg(tmp_path)))["checks"]["frames"]
    assert c["status"] == "FAIL" and "330" in c["reason"] and "300" in c["reason"]


def test_frames_warn_when_cv2_count_differs(tmp_path, monkeypatch):
    _make_dmd(tmp_path)
    monkeypatch.setattr(vd, "video_frame_count", lambda p: 350)
    c = _rec(vd.validate(["dmd"], _cfg(tmp_path)))["checks"]["frames"]
    assert c["status"] == "WARN" and "350" in c["reason"]


def test_frames_warn_when_cv2_cannot_open_video(tmp_path, monkeypatch):
    _make_dmd(tmp_path)
    monkeypatch.setattr(vd, "video_frame_count", lambda p: None)
    assert _st(vd.validate(["dmd"], _cfg(tmp_path)), "frames") == "WARN"


def test_frames_warn_when_annotation_has_no_total(tmp_path):
    stem = _make_dmd(tmp_path)
    ann = tmp_path / "ann" / "gB-10" / f"{stem}.json"
    d = json.loads(ann.read_text())
    del d["openlabel"]["streams"]
    ann.resolve().write_text(json.dumps(d))
    assert _st(vd.validate(["dmd"], _cfg(tmp_path)), "frames") == "WARN"


# ---------------- 3 label_vs_measure ----------------
CLOSE_ACTIONS = [("eyes_state/open", [(0, 199), (241, 299)]), ("eyes_state/close", [(200, 240)])]


def test_label_vs_measure_pass_when_closed_eyes_have_lower_ear(tmp_path):
    _make_dmd(tmp_path, actions=CLOSE_ACTIONS, closed=(200, 241))
    c = _rec(vd.validate(["dmd"], _cfg(tmp_path)))["checks"]["label_vs_measure"]
    assert c["status"] == "PASS" and "EAR" in c["reason"]


def test_label_vs_measure_fail_when_closed_label_but_ear_does_not_drop(tmp_path):
    # 標註說 200..240 閉眼，但量到的 EAR 沒降＝標籤與影片對不上
    _make_dmd(tmp_path, actions=CLOSE_ACTIONS)
    r = _rec(vd.validate(["dmd"], _cfg(tmp_path)))
    c = r["checks"]["label_vs_measure"]
    # 2026-10-03（監督者修正）：這項最差只到 WARN 並標「需人工裁定」，不會讓錄影變 FAIL
    assert c["status"] == "WARN" and "需人工裁定" in c["reason"] and r["status"] == "WARN"


def test_label_vs_measure_na_without_events(tmp_path):
    _make_dmd(tmp_path, actions=[("eyes_state/open", [(0, 299)])])
    assert _st(vd.validate(["dmd"], _cfg(tmp_path)), "label_vs_measure") == "N/A"


def test_label_vs_measure_warn_manual_when_yawn_label_but_mouth_closed(tmp_path):
    _make_dmd(tmp_path, actions=[("eyes_state/open", [(0, 299)]), ("yawning/Yawning with hand", [(100, 160)])])
    doc = vd.validate(["dmd"], _cfg(tmp_path))
    assert _st(doc, "label_vs_measure") == "WARN" and len(doc["manual_review"]) == 1


def test_label_vs_measure_pass_when_yawn_label_and_mouth_open(tmp_path):
    _make_dmd(tmp_path, actions=[("eyes_state/open", [(0, 299)]), ("yawning/Yawning with hand", [(100, 160)])], mar_open=(100, 161), ref=(0.27, 0.05))
    assert _st(vd.validate(["dmd"], _cfg(tmp_path)), "label_vs_measure") == "PASS"


def test_ratio_threshold_bands():
    assert vd.ear_ratio_status(0.5) == "PASS" and vd.ear_ratio_status(0.6) == "WARN" and vd.ear_ratio_status(0.7) == "WARN"
    assert vd.ear_ratio_status(0.71) == "FAIL"
    assert vd.mar_ratio_status(2.0) == "PASS" and vd.mar_ratio_status(1.7) == "WARN" and vd.mar_ratio_status(1.49) == "FAIL"


# ---------------- 4 reference ----------------
def test_reference_pass_for_normal_values(tmp_path):
    _make_dmd(tmp_path, mar_open=(0, 1))   # 嘴幾乎全程閉（mar 0.02）-> 基準 EAR 0.27、MAR 0.05 在範圍內
    assert _st(vd.validate(["dmd"], _cfg(tmp_path)), "reference") == "PASS"


def test_reference_warn_when_open_eye_ear_out_of_range(tmp_path):
    _make_dmd(tmp_path, ear=0.6, ref=(0.6, 0.0742))
    c = _rec(vd.validate(["dmd"], _cfg(tmp_path)))["checks"]["reference"]
    assert c["status"] == "WARN" and "open_eye_ear" in c["reason"]


def test_reference_warn_when_clip_starts_with_yawn(tmp_path):
    # 開頭 2 秒校正值（CSV 欄位 closed_mouth_mar=0.2）比整片值（嘴多半閉、0.05）大 4 倍：開頭即事件
    _make_dmd(tmp_path, ref=(0.27, 0.2), mar_open=(0, 60))
    c = _rec(vd.validate(["dmd"], _cfg(tmp_path)))["checks"]["reference"]
    assert c["status"] == "WARN" and "開頭即事件" in c["reason"]


# ---------------- 5 availability ----------------
def _set_col(csv, col, frac_zero):
    arr = np.genfromtxt(csv, delimiter=",", skip_header=1)
    j = CSV_COLUMNS.index(col)
    arr[: int(len(arr) * frac_zero), j] = 0
    np.savetxt(csv, arr, delimiter=",", header=",".join(CSV_COLUMNS), comments="")


def test_availability_pass_and_fail_and_warn(tmp_path):
    _make_dmd(tmp_path)
    assert _st(vd.validate(["dmd"], _cfg(tmp_path)), "availability") == "PASS"
    csv = next((tmp_path / "dmd").rglob("*.csv"))
    _set_col(csv, "eye_available", 0.5)       # 0.5 -> WARN
    assert _st(vd.validate(["dmd"], _cfg(tmp_path)), "availability") == "WARN"
    _set_col(csv, "eye_available", 0.7)       # 0.3 -> FAIL
    doc = vd.validate(["dmd"], _cfg(tmp_path))
    r = _rec(doc)
    # fix round 1（I3）：可用率過低最差只到 WARN＋需人工裁定，不會讓錄影變 FAIL
    assert r["checks"]["availability"]["status"] == "WARN" and "需人工裁定" in r["checks"]["availability"]["reason"] and r["status"] == "WARN"


def test_availability_warn_for_odd_fps_and_short_clip(tmp_path):
    _make_dmd(tmp_path, fps=20.0)
    c = _rec(vd.validate(["dmd"], _cfg(tmp_path)))["checks"]["availability"]
    assert c["status"] == "WARN" and "fps" in c["reason"]
    t2 = tmp_path / "b"
    _make_dmd(t2, n=200)    # 200 幀／30fps ≈ 6.7 秒 < 10 秒
    assert "10" in _rec(vd.validate(["dmd"], _cfg(t2)))["checks"]["availability"]["reason"]
    assert _st(vd.validate(["dmd"], _cfg(t2)), "availability") == "WARN"


# ---------------- 6 labels ----------------
def test_labels_counts_and_change_points(tmp_path):
    _make_dmd(tmp_path, n=500, actions=[("eyes_state/open", [(0, 499)]), ("yawning/Yawning with hand", [(100, 130)]),
                                        ("eyes_state/close", [(200, 240)])], mar_open=(100, 131), ref=(0.27, 0.05), closed=(200, 241), total=500)
    r = _rec(vd.validate(["dmd"], _cfg(tmp_path)))
    d = r["detail"]["labels"]
    assert d["windows"]["yawning"] >= 5 and d["windows"]["drowsiness"] >= 5 and d["windows"]["normal"] >= 1
    assert 0 < d["change_frac"] <= 1
    assert r["checks"]["labels"]["status"] == "PASS"


def test_labels_warn_when_class_has_fewer_than_five_windows(tmp_path):
    _make_dmd(tmp_path, actions=[("eyes_state/open", [(0, 299)]), ("yawning/Yawning with hand", [(65, 79)])])
    c = _rec(vd.validate(["dmd"], _cfg(tmp_path)))["checks"]["labels"]
    assert c["status"] == "WARN" and "yawning" in c["reason"]


# ---------------- 7 integrity ----------------
def test_integrity_fail_for_duplicate_csv_content(tmp_path):
    _make_dmd(tmp_path, subject="gB-10", ts=TS1)
    _make_dmd(tmp_path, subject="gZ-33", ts=TS1)    # _write 是確定性的：兩個 CSV 內容完全相同
    doc = vd.validate(["dmd"], _cfg(tmp_path))
    assert all(r["checks"]["integrity"]["status"] == "FAIL" and "sha256" in r["checks"]["integrity"]["reason"] for r in doc["recordings"])


def test_integrity_fail_when_sidecar_missing(tmp_path):
    stem = _make_dmd(tmp_path)
    (tmp_path / "dmd" / "gB-10" / f"normal_{stem}.json").unlink()
    c = _rec(vd.validate(["dmd"], _cfg(tmp_path)))["checks"]["integrity"]
    assert c["status"] == "FAIL" and "sidecar" in c["reason"]


def test_integrity_fail_when_sidecar_person_not_folder(tmp_path):
    stem = _make_dmd(tmp_path)
    p = tmp_path / "dmd" / "gB-10" / f"normal_{stem}.json"
    d = json.loads(p.read_text())
    d["person"] = "gZ-33"
    p.write_text(json.dumps(d))
    assert _st(vd.validate(["dmd"], _cfg(tmp_path)), "integrity") == "FAIL"


def test_integrity_pass_dmd_group_key_shared_across_subsets(tmp_path):
    _make_dmd(tmp_path, subject="gA-1", ts=TS1)
    _make_dmd(tmp_path, subject="gA-1", ts=TS2, root="dd", annroot="ddann", kind="distraction", ear=0.28, ref=(0.28, 0.0742))
    doc = vd.validate(["dmd", "dmd_distraction"], _cfg(tmp_path))
    assert {r["detail"]["group"] for r in doc["recordings"]} == {"dmd-subject:gA-1"}
    assert all(r["checks"]["integrity"]["status"] == "PASS" for r in doc["recordings"])


def _make_fl3d(tmp, video="V1", states=None, mp4_video=None, n=300, holdout=(), train=None, **wkw):
    feat = tmp / "nity" / f"n_{video}"
    _write(feat, f"drowsiness_{video}", n=n, **wkw)
    sc = json.loads((feat / f"drowsiness_{video}.json").read_text())
    st = tmp / "nstaged" / f"n_{video}"
    st.mkdir(parents=True, exist_ok=True)
    sc["video"] = str(st / f"drowsiness_{video}.mp4")
    (feat / f"drowsiness_{video}.json").write_text(json.dumps(sc))
    real = tmp / "nreal"
    real.mkdir(exist_ok=True)
    (real / f"{mp4_video or video}.mp4").write_bytes(b"x")
    link = st / f"drowsiness_{video}.mp4"
    if link.is_symlink():
        link.unlink()
    link.symlink_to(real / f"{mp4_video or video}.mp4")
    ann = tmp / "fl3d"
    ann.mkdir(exist_ok=True)

    def add(path, vid, ss):
        p = ann / path
        d = json.loads(p.read_text()) if p.exists() else {}
        for s, a, b in ss:
            for k in range(a, b + 1):
                d[f"./classification_frames/{vid}/frame{k}.jpg"] = {"driver_state": s}
        p.write_text(json.dumps(d))
    W = CameraManager.OPENCV_WARMUP_FRAMES       # 測試用「CSV 列號」表示標註，換成影片幀號（列號＋暖機）
    add("annotations_all.json", video, [(s_, a + W, b + W) for s_, a, b in (states or [("alert", 0, 299)])])
    for v in holdout:
        add("annotations_holdout.json", v, [("alert", 0, 5)])
    if train is not None:
        for v in train:
            add("annotations_train.json", v, [("alert", 0, 5)])
    elif not (ann / "annotations_holdout.json").exists():
        (ann / "annotations_holdout.json").write_text("{}")
    return video


def test_fl3d_pairing_pass_and_fail(tmp_path):
    _make_fl3d(tmp_path)
    assert _st(vd.validate(["nitymed_fl3d"], _cfg(tmp_path)), "pairing") == "PASS"
    _make_fl3d(tmp_path, mp4_video="OTHER")      # staged mp4 指向別支影片
    assert _st(vd.validate(["nitymed_fl3d"], _cfg(tmp_path)), "pairing") == "FAIL"


def test_fl3d_frames_fail_when_label_frame_beyond_rows(tmp_path):
    _make_fl3d(tmp_path, states=[("alert", 0, 299), ("alert", 311, 311)])    # 最大幀號 311 > 300 + 10
    assert _st(vd.validate(["nitymed_fl3d"], _cfg(tmp_path)), "frames") == "FAIL"
    t2 = tmp_path / "ok"
    _make_fl3d(t2, states=[("alert", 0, 299), ("alert", 309, 309)])
    assert _st(vd.validate(["nitymed_fl3d"], _cfg(t2)), "frames") == "PASS"


def test_fl3d_label_vs_measure_microsleep(tmp_path):
    _make_fl3d(tmp_path, states=[("alert", 0, 199), ("microsleep", 200, 240), ("alert", 241, 299)], closed=(200, 241))
    assert _st(vd.validate(["nitymed_fl3d"], _cfg(tmp_path)), "label_vs_measure") == "PASS"
    t2 = tmp_path / "bad"
    _make_fl3d(t2, states=[("alert", 0, 199), ("microsleep", 200, 240), ("alert", 241, 299)])    # EAR 沒降
    doc2 = vd.validate(["nitymed_fl3d"], _cfg(t2))
    assert _st(doc2, "label_vs_measure") == "WARN" and "需人工裁定" in _rec(doc2)["checks"]["label_vs_measure"]["reason"]
    # loader 的對齊檢查會在訓練時跳過它：列入需人工裁定清單，且 holdout 名單／驗證總評都不是 FAIL（驗證不自行排除）
    assert _rec(doc2)["status"] != "FAIL" and doc2["manual_review"] and _rec(doc2)["detail"]["loader_alignment"] == "fail"


def test_integrity_fail_when_holdout_video_is_in_train_list(tmp_path):
    _make_fl3d(tmp_path, holdout=["V1"], train=["V1", "V2"])
    c = _rec(vd.validate(["nitymed_fl3d"], _cfg(tmp_path)))["checks"]["integrity"]
    assert c["status"] == "FAIL" and "holdout" in c["reason"]


def test_integrity_pass_for_holdout_not_in_train(tmp_path):
    _make_fl3d(tmp_path, holdout=["V1"], train=["V2"])
    r = _rec(vd.validate(["nitymed_fl3d"], _cfg(tmp_path)))
    assert r["checks"]["integrity"]["status"] == "PASS" and r["detail"]["holdout"] is True


# ---------------- UTA ----------------
def test_uta_checks_label_na_and_windows(tmp_path):
    _write(tmp_path / "uta" / "50", "0", n=300)
    _write(tmp_path / "uta" / "50", "10", n=300, ref=(0.27, 0.0742))
    doc = vd.validate(["uta"], _cfg(tmp_path))
    assert len(doc["recordings"]) == 2
    for r in doc["recordings"]:
        assert r["checks"]["label_vs_measure"]["status"] == "N/A" and r["checks"]["pairing"]["status"] == "N/A"
        assert r["checks"]["labels"]["status"] in ("PASS", "WARN")
    d = _rec(doc, stem="10.csv")["detail"]["labels"]["windows"]
    assert d["drowsiness"] > 0


# ---------------- 8 visual ----------------
def test_visual_contact_sheet_written(tmp_path):
    stem = _make_dmd(tmp_path, actions=CLOSE_ACTIONS, closed=(200, 241), video=True)
    doc = vd.validate(["dmd"], _cfg(tmp_path, sheets=True))
    c = _rec(doc)["checks"]["visual"]
    p = tmp_path / "sheets" / "dmd" / f"{stem}.png"
    assert c["status"] == "PASS" and p.exists() and str(p) in c["reason"]
    img = cv2.imread(str(p))
    assert img.shape[0] == vd.SHEET_HEADER_H + 2 * 144 and img.shape[1] == 3 * 256      # 頂端資訊列＋3x2 格、每格 256x144
    top = cv2.imread(str(p))[: vd.SHEET_HEADER_H]
    assert top.max() > 200                                              # 資訊列有印字（白字）


def test_visual_na_with_no_sheets_and_warn_when_video_unreadable(tmp_path):
    _make_dmd(tmp_path, actions=CLOSE_ACTIONS, closed=(200, 241))
    assert _st(vd.validate(["dmd"], _cfg(tmp_path)), "visual") == "N/A"
    assert _st(vd.validate(["dmd"], _cfg(tmp_path, sheets=True)), "visual") == "WARN"


# ---------------- 輸出 ----------------
def test_main_writes_markdown_and_json(tmp_path, monkeypatch):
    _make_dmd(tmp_path, total=330)
    cfg = _cfg(tmp_path)
    out = tmp_path / "out" / "dataset_validation.md"
    doc = vd.run(["dmd"], cfg, out)
    js = json.loads((tmp_path / "out" / "dataset_validation.json").read_text())
    assert js["summary"]["FAIL"] == 1 and js["recordings"][0]["status"] == "FAIL"
    md = out.read_text()
    assert "FAIL" in md and "frames" in md and "330" in md
    assert doc["sources"] == ["dmd"]


# ---------------- 訓練閘門 ----------------
def test_build_windows_excludes_validation_failed_files(tmp_path):
    r = tmp_path / "uta"
    _write(r / "50", "0")
    _write(r / "50", "10", ref=(0.27, 0.0742))
    X, y, g, meta = build_windows(["uta"], roots={"uta": r}, exclude_files={str(r / "50" / "10.csv"): "frames mismatch"})
    assert set(y) == {"normal"}
    assert any("排除（路八）" in s["reason"] and "frames mismatch" in s["reason"] for s in meta["skipped"])


# ---------------- 2026-10-03（監督者修正）新增 ----------------
def test_incident_two_recordings_json_a_paired_with_mp4_b_fails_pairing_with_uri_reason(tmp_path):
    """重現 2026-10-02 事故：同一人 s5 有兩段錄影（同一個原始資料夾），staging 把 A 段的 json 配上 B 段的 mp4。
    原始資料夾一對一、每個 json 的 uri 都有對應 mp4——只有「標註 uri vs staged mp4 實體檔」這一道能抓到。"""
    a = _make_dmd(tmp_path, ts=TS1)
    b = _make_dmd(tmp_path, ts=TS2)
    stage = tmp_path / "ann" / "gB-10"
    link = stage / f"normal_{a}.mp4"
    link.unlink()
    link.symlink_to((stage / f"normal_{b}.mp4").resolve())      # A 的影片連結改指 B 段的實體 mp4
    doc = vd.validate(["dmd"], _cfg(tmp_path))
    ra, rb = _rec(doc, stem=a), _rec(doc, stem=b)
    assert ra["checks"]["pairing"]["status"] == "FAIL" and "uri" in ra["checks"]["pairing"]["reason"]
    assert rb["checks"]["pairing"]["status"] == "PASS"
    assert ra["status"] == "FAIL"


def test_pairing_fail_when_raw_folder_has_orphan_mp4(tmp_path):
    _make_dmd(tmp_path)
    (tmp_path / "real" / _target_name("gB_10_s5", TS2, "rgb_face.mp4")).write_bytes(b"x")     # 沒有任何 json 指向它
    c = _rec(vd.validate(["dmd"], _cfg(tmp_path)))["checks"]["pairing"]
    assert c["status"] == "FAIL" and "一對一" in c["reason"] and "孤兒" in c["reason"]


def test_pairing_fail_when_annotation_has_no_uri(tmp_path):
    stem = _make_dmd(tmp_path)
    ann = (tmp_path / "ann" / "gB-10" / f"{stem}.json").resolve()
    d = json.loads(ann.read_text())
    del d["openlabel"]["streams"]["face_camera"]["uri"]
    ann.write_text(json.dumps(d))
    assert "uri" in _rec(vd.validate(["dmd"], _cfg(tmp_path)))["checks"]["pairing"]["reason"]


def _noise_frame(i, size=(160, 120)):
    return (np.random.default_rng(i).random((size[1], size[0], 3)) * 255).astype(np.uint8)


def _fl3d_with_images(tmp, jpg_shift=0, video="V1"):
    """真影片（每幀不同的雜訊）＋ frame<N>.jpg（影片第 N+jpg_shift 幀的臉部裁切）。jpg_shift!=0＝標籤與影片錯位。"""
    _make_fl3d(tmp, video=video)
    mp4 = tmp / "nreal" / f"{video}.mp4"
    vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (160, 120))
    for i in range(300):
        vw.write(_noise_frame(i))
    vw.release()
    d = tmp / "fl3d" / video
    d.mkdir(parents=True, exist_ok=True)
    for n in (40, 80, 120, 160, 200, 240):
        cv2.imwrite(str(d / f"frame{n}.jpg"), _noise_frame(n + jpg_shift)[20:80, 30:130], [cv2.IMWRITE_JPEG_QUALITY, 98])


def test_frame_alignment_fail_when_labels_shifted(tmp_path):
    _fl3d_with_images(tmp_path, jpg_shift=2)
    r = _rec(vd.validate(["nitymed_fl3d"], _cfg(tmp_path)))
    assert r["checks"]["frame_alignment"]["status"] == "FAIL" and "+2" in r["checks"]["frame_alignment"]["reason"] and r["status"] == "FAIL"


def test_frame_alignment_na_for_dmd_and_warn_without_images(tmp_path):
    _make_dmd(tmp_path)
    assert _st(vd.validate(["dmd"], _cfg(tmp_path)), "frame_alignment") == "N/A"
    t2 = tmp_path / "f"
    _make_fl3d(t2)
    assert _st(vd.validate(["nitymed_fl3d"], _cfg(t2)), "frame_alignment") == "WARN"      # 沒有 frame<N>.jpg：無法判定，不假裝 PASS


def test_holdout_listing_and_missing_video(tmp_path):
    _make_fl3d(tmp_path, holdout=["V1", "V9"], train=["V2"])
    h = {x["video"]: x for x in vd.validate(["nitymed_fl3d"], _cfg(tmp_path))["holdout"]}
    assert h["V1"]["will_evaluate"] is True and h["V9"]["will_evaluate"] is False and "沒有特徵 CSV" in h["V9"]["reason"]


def test_mixed_extractor_columns_warn_on_minority(tmp_path):
    _make_dmd(tmp_path, subject="gA-1", ts=TS1)
    _make_dmd(tmp_path, subject="gA-5", ts=TS1, ear=0.28, ref=(0.28, 0.0742))
    _make_dmd(tmp_path, subject="gC-13", ts=TS1, ear=0.26, ref=(0.26, 0.0742))
    old = next((tmp_path / "dmd" / "gA-5").glob("*.csv"))
    rows = [ln.split(",")[:16] for ln in old.read_text().splitlines()]          # 改成舊的 16 欄
    old.write_text("\n".join(",".join(r) for r in rows) + "\n")
    doc = vd.validate(["dmd"], _cfg(tmp_path))
    r = _rec(doc, stem="gA_5")
    assert r["detail"]["columns"] == 16 and r["checks"]["integrity"]["status"] == "WARN" and "mixed extractor versions" in r["checks"]["integrity"]["reason"]
    # 2026-10-05：CSV_COLUMNS 加了 gaze 五欄（18 → 23），多數版本的欄數跟著現行定義走
    from src.detectors.fatigue_features import CSV_COLUMNS
    assert _rec(doc, stem="gA_1")["detail"]["columns"] == len(CSV_COLUMNS) and _st(doc, "integrity", stem="gA_1") == "PASS"
    assert r["detail"]["sidecar"]["keys"]


def test_integrity_fail_when_two_csv_share_one_mp4(tmp_path):
    _make_dmd(tmp_path, ts=TS1)
    b = _make_dmd(tmp_path, ts=TS2, ear=0.28, ref=(0.28, 0.0742))
    stage = tmp_path / "ann" / "gB-10"
    a_real = (stage / f"normal_gB_10_s5_{TS1}.mp4").resolve()
    (stage / f"normal_{b}.mp4").unlink()
    (stage / f"normal_{b}.mp4").symlink_to(a_real)
    doc = vd.validate(["dmd"], _cfg(tmp_path))
    assert "共用" in _rec(doc, stem=b)["checks"]["integrity"]["reason"]


def test_run_refuses_while_extraction_running(tmp_path, monkeypatch):
    _make_dmd(tmp_path)
    monkeypatch.setattr(vd.vg, "extraction_running", lambda roots=None: True)
    with pytest.raises(SystemExit) as e:
        vd.run(["dmd"], _cfg(tmp_path), tmp_path / "o.md")
    assert "extract_features" in str(e.value)


def test_markdown_has_manual_review_holdout_and_definitions(tmp_path):
    _make_fl3d(tmp_path, states=[("alert", 0, 199), ("microsleep", 200, 240), ("alert", 241, 299)], holdout=["V1"], train=["V2"])
    vd.run(["nitymed_fl3d"], _cfg(tmp_path), tmp_path / "o" / "r.md")
    md = (tmp_path / "o" / "r.md").read_text()
    assert "需人工裁定" in md and "官方 holdout" in md and "數字定義" in md and "frame_alignment" in md


# ---------------- 閘門（監督者修正） ----------------
def test_train_main_rejects_skip_validation_with_deploy(monkeypatch):
    import sys
    from ml import train_stats_lr as t
    monkeypatch.setattr(sys, "argv", ["x", "--skip-validation", "--deploy"])
    with pytest.raises(SystemExit) as e:
        t.main()
    assert e.value.code == 2


def test_holdout_missing_reasons_lists_every_unevaluated_video():
    from ml.train_stats_lr import holdout_missing_reasons
    meta = {"skipped": [{"what": "/x/n_A/yawning_A.csv", "reason": "alignment check failed (ratio=0.91)"}]}
    r = holdout_missing_reasons({"A", "B", "C"}, np.array(["nitymed_fl3d:C", "uta:50"]), meta)
    assert set(r) == {"A", "B"} and "alignment" in r["A"] and "沒有可用視窗" in r["B"]




# ---------------- fix round 1：C1 影像對齊（真實感案例） ----------------
def _static_frame(i, seed=0, size=(160, 120)):
    """接近真實車內：固定背景（雜訊紋理）＋一塊每幀右移 1 px 的『人臉』紋理＋極小的感測器雜訊。"""
    bg = (np.random.default_rng(1000 + seed).random((size[1], size[0], 3)) * 255).astype(np.uint8)
    face = (np.random.default_rng(2000 + seed).random((40, 40, 3)) * 255).astype(np.uint8)
    x = 20 + (i % 90)
    bg[40:80, x:x + 40] = face
    noise = np.random.default_rng(i).normal(0, 2, bg.shape)
    return np.clip(bg + noise, 0, 255).astype(np.uint8)


def _static_clip(tmp, label_shift=0, video_seed=0, jpg_seed=0, video="V1"):
    _make_fl3d(tmp, video=video)
    mp4 = tmp / "nreal" / f"{video}.mp4"
    vw = cv2.VideoWriter(str(mp4), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (160, 120))
    for i in range(300):
        vw.write(_static_frame(i, video_seed))
    vw.release()
    d = tmp / "fl3d" / video
    d.mkdir(parents=True, exist_ok=True)
    for n in (40, 80, 120, 160, 200, 240):
        cv2.imwrite(str(d / f"frame{n}.jpg"), _static_frame(n + label_shift, jpg_seed)[20:100, 10:150], [cv2.IMWRITE_JPEG_QUALITY, 98])


def test_frame_alignment_static_background_pass_at_zero(tmp_path):
    _static_clip(tmp_path)
    c = _rec(vd.validate(["nitymed_fl3d"], _cfg(tmp_path)))["checks"]["frame_alignment"]
    assert c["status"] == "PASS", c["reason"]


@pytest.mark.parametrize("shift", [5, 30, -30])
def test_frame_alignment_static_background_fails_when_labels_shifted(tmp_path, shift):
    _static_clip(tmp_path, label_shift=shift)
    c = _rec(vd.validate(["nitymed_fl3d"], _cfg(tmp_path)))["checks"]["frame_alignment"]
    assert c["status"] == "FAIL", c["reason"]


def test_frame_alignment_fails_for_wrong_video(tmp_path):
    _static_clip(tmp_path, video_seed=0, jpg_seed=7)       # jpg 來自另一支影片（不同背景與臉）
    c = _rec(vd.validate(["nitymed_fl3d"], _cfg(tmp_path)))["checks"]["frame_alignment"]
    assert c["status"] == "FAIL" and "不像" in c["reason"]


def test_frame_alignment_no_tolerance_trick_fails_plus_two(tmp_path):
    _static_clip(tmp_path, label_shift=2)
    assert _st(vd.validate(["nitymed_fl3d"], _cfg(tmp_path)), "frame_alignment") == "FAIL"


def test_frame_alignment_real_data_plus_30_fails_smoke(monkeypatch):
    """本機有 FL3D 時：真實影片、標籤人為位移 +30 必須 FAIL；不位移必須 PASS。"""
    import os
    from pathlib import Path
    v = "P1043106_720"
    mp4 = Path.home() / "Downloads" / "staged" / "nitymed" / f"n_{v}"
    ann = Path.home() / "Downloads" / "FL3D" / "classification_frames" / "annotations_all.json"
    if not (mp4.is_dir() and ann.exists() and any(mp4.glob("*.mp4"))):
        pytest.skip("本機沒有 FL3D 資料")
    monkeypatch.setattr(vd, "video_frame_count", _REAL_FRAME_COUNT)
    rec = vd.Rec("nitymed_fl3d", v, "x", mp4, "fl3d", None, sorted(mp4.glob("*.mp4"))[0], video=v)
    cfg = vd.Config(fl3d_ann=ann)
    ctx = type("C", (), {"detail": {}})()
    assert vd.check_frame_alignment(rec, ctx, cfg, shift=0)[0] == "PASS"
    assert vd.check_frame_alignment(rec, ctx, cfg, shift=30)[0] == "FAIL"


# ---------------- fix round 1：I4 source_identity ----------------
def test_source_identity_pass_fail_and_warn(tmp_path, monkeypatch):
    _make_dmd(tmp_path, video=True)
    csv = next((tmp_path / "dmd").rglob("*.csv"))
    arr = np.genfromtxt(csv, delimiter=",", skip_header=1)
    L, R, M = (CSV_COLUMNS.index(c) for c in ("left_ear", "right_ear", "mar"))

    def replay(delta, none=False, off=0):
        def f(video, rows, warmup=25, max_offset=8):
            out = {}
            for r in rows:
                seq = [(9.0, 9.0, 9.0)] * (max_offset + 1)
                seq[off] = (arr[r, L] + delta, arr[r, R], arr[r, M])        # 第 off 個位移才是 CSV 該列
                out[r] = None if none else seq
            return out
        return f
    monkeypatch.setattr(vd, "replay_ear_mar", replay(0.0, off=5))
    c = _rec(vd.validate(["dmd"], _cfg(tmp_path, identity=True)))["checks"]["source_identity"]
    assert c["status"] == "PASS"
    monkeypatch.setattr(vd, "replay_ear_mar", replay(0.01))        # 差 0.01 > 1e-3：不是從這支影片抽的
    r = _rec(vd.validate(["dmd"], _cfg(tmp_path, identity=True)))
    assert r["checks"]["source_identity"]["status"] == "FAIL" and r["status"] == "FAIL"
    monkeypatch.setattr(vd, "replay_ear_mar", replay(0.0, off=0))       # 實測位移 0 ≠ loader 假設的暖機 5：標註會錯位 -> FAIL
    assert _st(vd.validate(["dmd"], _cfg(tmp_path, identity=True)), "source_identity") == "FAIL"
    monkeypatch.setattr(vd, "replay_ear_mar", replay(0.0, off=5))
    r5 = _rec(vd.validate(["dmd"], _cfg(tmp_path, identity=True)))
    assert r5["checks"]["source_identity"]["status"] == "PASS" and r5["detail"]["source_identity"]["frame_offset"] == CameraManager.OPENCV_WARMUP_FRAMES
    monkeypatch.setattr(vd, "replay_ear_mar", replay(0.0, none=True))   # 偵測不到單一臉：無法驗證，不假裝 PASS
    assert _st(vd.validate(["dmd"], _cfg(tmp_path, identity=True)), "source_identity") == "WARN"


def test_source_identity_na_when_video_missing_and_off_by_default(tmp_path):
    _make_dmd(tmp_path)
    assert _st(vd.validate(["dmd"], _cfg(tmp_path)), "source_identity") == "N/A"


def test_pairing_uses_sidecar_video_identity_fields_when_present(tmp_path):
    stem = _make_dmd(tmp_path)
    p = tmp_path / "dmd" / "gB-10" / f"normal_{stem}.json"
    d = json.loads(p.read_text())
    d["video_sha256"] = "0" * 64
    p.write_text(json.dumps(d))
    c = _rec(vd.validate(["dmd"], _cfg(tmp_path)))["checks"]["pairing"]
    assert c["status"] == "FAIL" and "sha256" in c["reason"]


def test_extractor_identity_helpers(tmp_path):
    from ml.extract_features import extractor_fingerprint, video_identity
    v = tmp_path / "a.mp4"
    v.write_bytes(b"hello video")
    i = video_identity(v)
    assert i["video_realpath"] == str(v.resolve()) and i["video_size"] == 11 and len(i["video_sha256"]) == 64
    assert len(extractor_fingerprint()) == 64


# ---------------- fix round 1：閘門（C2／I1／I2） ----------------
import ml.validation_gate as vg


def _vdoc(tmp, sources, recs, inputs=(), review=None, holdout=(), manual=(), identity=True):
    """合成驗證 json：root_csv_hashes 取自目前的 CSV；recs 給 [(csv 路徑, 狀態, 失敗理由)]。"""
    roots = {s: tmp / s for s in sources}
    snap = vg.snapshot(roots, sources)
    out = [{"source": s, "stem": Path(c).stem, "csv": str(Path(c).resolve()), "csv_sha256": vg.sha256_file(c), "status": st,
            "checks": {"pairing": {"status": st, "reason": why}}} for s, c, st, why in recs]
    p = tmp / "v.json"
    p.write_text(json.dumps({"generated_at": "t", "sources": list(sources), "recordings": out, "inputs": list(map(str, inputs)),
                             "root_csv_hashes": snap["csv"], "root_sidecar_hashes": snap["sidecar"], "identity": identity,
                             "manual_review": list(manual), "holdout": list(holdout)}))
    return p, roots


from pathlib import Path


def _fresh(p, delta=100):
    t = time.time() + delta
    os.utime(p, (t, t))


def test_gate_refuses_when_json_missing(tmp_path):
    with pytest.raises(SystemExit) as e:
        apply_gate(tmp_path / "none.json", ["dmd"], {"dmd": tmp_path / "dmd"}, code_files=[])
    assert "validate_dataset" in str(e.value)


def test_gate_refuses_when_csv_set_differs_even_if_old_mtime(tmp_path):
    _write(tmp_path / "dmd" / "a", "normal_x")
    p, roots = _vdoc(tmp_path, ["dmd"], [])
    _fresh(p)
    _write(tmp_path / "dmd" / "b", "normal_y", ear=0.3)                      # 驗證後新增的 CSV
    os.utime(tmp_path / "dmd" / "b" / "normal_y.csv", (1, 1))                  # 即使 mtime 很舊（cp -p／mv）也要擋
    with pytest.raises(SystemExit) as e:
        apply_gate(p, ["dmd"], roots, code_files=[])
    assert "stale or tampered" in str(e.value)


def test_gate_exclusion_is_keyed_by_hash_reported_by_path_and_rename_is_refused(tmp_path):
    _write(tmp_path / "uta" / "50", "10")
    _write(tmp_path / "uta" / "50", "0", ear=0.3)
    bad = tmp_path / "uta" / "50" / "10.csv"
    p, roots = _vdoc(tmp_path, ["uta"], [("uta", bad, "FAIL", "pairing broken")])
    _fresh(p)
    ex, note = apply_gate(p, ["uta"], roots, code_files=[])
    assert list(ex) == [str(bad.resolve())] and "pairing broken" in ex[str(bad.resolve())] and "驗證結構性 FAIL" in ex[str(bad.resolve())]
    os.makedirs(tmp_path / "uta" / "57")
    os.rename(bad, tmp_path / "uta" / "57" / "10.csv")                         # 改名搬移：整張對照表對不上，直接拒絕（C3）
    os.rename(bad.with_suffix(".json"), tmp_path / "uta" / "57" / "10.json")
    with pytest.raises(SystemExit) as e:
        apply_gate(p, ["uta"], roots, code_files=[])
    assert "stale or tampered" in str(e.value)


def test_gate_refuses_when_sidecar_or_input_or_code_newer(tmp_path):
    _write(tmp_path / "dmd" / "a", "normal_x")
    ann = tmp_path / "ann.json"
    ann.write_text("{}")
    code = tmp_path / "multi_dataset.py"
    code.write_text("x")
    p, roots = _vdoc(tmp_path, ["dmd"], [], inputs=[ann])
    now = time.time()
    for f in (ann, code, tmp_path / "dmd" / "a" / "normal_x.json", tmp_path / "dmd" / "a" / "normal_x.csv"):
        os.utime(f, (now - 50, now - 50))
    os.utime(p, (now - 10, now - 10))
    assert apply_gate(p, ["dmd"], roots, code_files=[code])[0] == {}
    for f, key in ((ann, "標註"), (code, "程式碼"), (tmp_path / "dmd" / "a" / "normal_x.json", "sidecar")):
        os.utime(f, (now, now))
        with pytest.raises(SystemExit) as e:
            apply_gate(p, ["dmd"], roots, code_files=[code])
        assert "過期" in str(e.value), key
        os.utime(f, (now - 50, now - 50))


def test_gate_default_code_files_cover_dependencies():
    names = {c.name for c in vg.CODE_FILES}
    assert {"train_stats_lr.py", "windowing.py", "window_stats.py", "fatigue_features.py", "validation_gate.py", "multi_dataset.py",
            "dmd_annotations.py", "fl3d_annotations.py", "validate_dataset.py"} <= names
    assert not hasattr(vd, "CODE_FILES")


def test_gate_review_file_excludes_only_on_exclude_and_keep_cannot_override_fail(tmp_path):
    _write(tmp_path / "uta" / "54", "10")
    _write(tmp_path / "uta" / "56", "10", ear=0.3)
    _write(tmp_path / "uta" / "58", "10", ear=0.31)
    a, b, c = (tmp_path / "uta" / n / "10.csv" for n in ("54", "56", "58"))
    p, roots = _vdoc(tmp_path, ["uta"], [("uta", a, "WARN", ""), ("uta", b, "WARN", ""), ("uta", c, "FAIL", "pairing mismatch")])
    _fresh(p)
    rv = tmp_path / "review.json"
    rv.write_text(json.dumps([{"file": str(a), "decision": "exclude", "reason": "avail 0.05", "who": "g", "date": "d"},
                              {"file": str(b), "decision": "keep", "reason": "ok", "who": "g", "date": "d"},
                              {"file": str(c), "decision": "keep", "reason": "try override", "who": "g", "date": "d"}]))
    g = vg.apply_gate_full(p, ["uta"], roots, code_files=[], review_path=rv)
    ex = {Path(k) for k in g["exclude"]}
    assert ex == {a.resolve(), c.resolve()} and "人工裁定排除" in g["exclude"][str(a.resolve())] and "validation FAIL" not in g["exclude"][str(a.resolve())]
    assert any("不可由裁定覆蓋" in n for n in g["note"]) and g["review_sha256"] == vg.sha256_file(rv)


def test_gate_label_vs_measure_warn_never_excludes(tmp_path):
    _write(tmp_path / "dmd" / "a", "normal_x")
    c = tmp_path / "dmd" / "a" / "normal_x.csv"
    p, roots = _vdoc(tmp_path, ["dmd"], [("dmd", c, "WARN", "")], manual=[{"source": "dmd", "stem": "normal_x", "why": "EAR 0.91"}])
    _fresh(p)
    ex, note = apply_gate(p, ["dmd"], roots, code_files=[], review_path=tmp_path / "no_review.json")
    assert ex == {} and any("需人工裁定" in n for n in note)


def test_gate_refuses_uncovered_source_and_while_extraction_running(tmp_path, monkeypatch):
    _write(tmp_path / "dmd" / "a", "normal_x")
    p, roots = _vdoc(tmp_path, ["dmd"], [])
    _fresh(p)
    with pytest.raises(SystemExit):
        apply_gate(p, ["dmd", "yawdd"], {**roots, "yawdd": tmp_path / "y"}, code_files=[])
    monkeypatch.setattr(vg, "extraction_running", lambda roots=None: True)
    with pytest.raises(SystemExit) as e:
        apply_gate(p, ["dmd"], roots, skip=True)
    assert "extract_features" in str(e.value)


def test_gate_skip_validation_marks_report(tmp_path):
    g = vg.apply_gate_full(tmp_path / "none.json", ["dmd"], {}, skip=True)
    assert g["exclude"] == {} and g["skipped"] is True and "未驗證" in "".join(g["note"])


def test_seed_review_file_is_valid_and_matches_adjudication(tmp_path):
    items = vg.load_review(vg.DEFAULT_REVIEW_JSON)
    d = {i["file"]: i["decision"] for i in items}
    assert d["drowsiness_P1043106_720.csv"] == "keep" and d["54_10.csv"] == "exclude" and d["56_10.csv"] == "exclude" \
        and d["drowsiness_P1042757_720.csv"] == "keep"
    assert all(i["reason"] and i["who"] and i["date"] for i in items)


def test_extraction_running_ignores_unrelated_output(monkeypatch):
    class R:
        stdout = ".venv/bin/python -m ml.extract_features --input x --output /tmp/elsewhere --label-from filename\n"
    monkeypatch.setattr(vg.subprocess, "run", lambda *a, **k: R())
    assert _ORIG_EXTRACTION_RUNNING() is True
    assert _ORIG_EXTRACTION_RUNNING(["/Users/x/brain1/ml/data/features_dmd"]) is False
    assert _ORIG_EXTRACTION_RUNNING(["/tmp/elsewhere"]) is True


def test_build_windows_keeps_fl3d_video_with_failed_ear_ratio(tmp_path):
    """C2：EAR 比值未過只記錄不跳過（含 holdout 片），holdout_missing_reasons 為空。"""
    from ml.train_stats_lr import holdout_missing_reasons
    _make_fl3d(tmp_path, video="V1", states=[("alert", 0, 199), ("microsleep", 200, 240), ("alert", 241, 299)])       # EAR 沒降
    X, y, g, meta = build_windows(["nitymed_fl3d"], roots={"nitymed_fl3d": tmp_path / "nity"}, fl3d_annotations=tmp_path / "fl3d" / "annotations_all.json")
    assert len(y) > 0 and meta["alignment_failed"] and not meta["skipped"]
    assert holdout_missing_reasons({"V1"}, g, meta) == {}


# ---------------- fix round 1：I5 bootstrap 與模型 meta ----------------
def test_group_bootstrap_ci_is_by_video_and_deterministic():
    from ml.train_stats_lr import group_bootstrap_ci
    y = np.array([0] * 20 + [1] * 20 + [0] * 20 + [1] * 20)
    pred = y.copy()
    pred[:10] = 1                                           # 第一支影片全部預測錯一半
    g = np.array(["a"] * 40 + ["b"] * 40)
    lo, hi = group_bootstrap_ci(y, pred, g, 2)
    assert (lo, hi) == group_bootstrap_ci(y, pred, g, 2) and 0 <= lo <= hi <= 1 and hi > lo       # 只有 2 支影片：區間必然寬
    assert group_bootstrap_ci(y, pred, np.array(["a"] * 80), 2) is None                              # 單一影片不能 bootstrap


def test_holdout_eval_returns_ci_and_model_meta_fields(tmp_path):
    from ml.train_stats_lr import fl3d_holdout_eval
    rng = np.random.default_rng(0)
    X = rng.normal(size=(120, 10))
    y = np.tile([0, 1, 0, 1], 30)
    X[:, 0] += y * 3
    groups = np.array([f"nitymed_fl3d:V{i % 6}" for i in range(120)])
    datasets = np.array(["nitymed_fl3d"] * 120)
    r = fl3d_holdout_eval(X, y, groups, datasets, {"V0", "V1", "V2"}, 2)
    assert len(r["lr"]["ci90"]) == 2 and r["videos"]["holdout"] == 3


# ---------------- fix round 2：暖機幀（CSV 第 i 列＝影片第 i+WARMUP 幀） ----------------
W5 = CameraManager.OPENCV_WARMUP_FRAMES


def test_warmup_constant_is_used_by_camera_loop():
    import inspect
    from src.utils import camera
    assert CameraManager.OPENCV_WARMUP_FRAMES == 5
    assert "OPENCV_WARMUP_FRAMES" in inspect.getsource(camera.CameraManager._initialize_opencv)


def test_labels_align_only_after_warmup_shift(tmp_path):
    """閉眼在 CSV 第 200..240 列＝影片第 205..245 幀。標註寫影片幀號：用暖機＋5 對得上（EAR 比 PASS，視窗標 drowsiness）；
    sidecar 宣告 warmup_frames_skipped=0 時（等於舊的『列號＝幀號』）對不上。"""
    stem = _make_dmd(tmp_path, actions=CLOSE_ACTIONS, closed=(200, 241), n=500, total=505)
    ok = _rec(vd.validate(["dmd"], _cfg(tmp_path)))
    assert ok["checks"]["label_vs_measure"]["status"] == "PASS"
    ratio_ok = ok["detail"]["labels"]["windows"]["drowsiness"]
    p = tmp_path / "dmd" / "gB-10" / f"normal_{stem}.json"
    d = json.loads(p.read_text())
    d["warmup_frames_skipped"] = 0
    p.write_text(json.dumps(d))
    bad = _rec(vd.validate(["dmd"], _cfg(tmp_path)))
    assert bad["detail"]["labels"]["windows"].get("drowsiness", 0) != ratio_ok or bad["checks"]["label_vs_measure"]["status"] != "PASS"


def test_loader_maps_labels_with_warmup_and_sidecar_override(tmp_path):
    r, ann = tmp_path / "dmd", tmp_path / "ann"
    _write(r / "s", "normal_a", n=300, ref=(0.27, 0.0742))
    from tests.test_multi_dataset import _dmd_annotation
    _dmd_annotation(ann, "s", "a", [("yawning/Yawning with hand", [(100, 130)])], total=300 + W5)     # 列號 100..130＝影片幀 105..135
    X, y, g, meta = build_windows(["dmd"], roots={"dmd": r}, annotations_dir=ann, reference="whole")
    n_ok = int((y == "yawning").sum())
    p = r / "s" / "normal_a.json"
    d = json.loads(p.read_text())
    d["warmup_frames_skipped"] = 0
    p.write_text(json.dumps(d))
    _dmd_annotation(ann, "s", "a", [("yawning/Yawning with hand", [(100, 130)])], total=300 + W5)
    X2, y2, g2, meta2 = build_windows(["dmd"], roots={"dmd": r}, annotations_dir=ann, reference="whole")
    assert n_ok > 0 and list(y2) != list(y)          # 同一份標註，sidecar 宣告暖機 0 時視窗標籤整體偏移


def test_frames_check_expects_warmup_difference(tmp_path):
    _make_dmd(tmp_path)                                   # total = rows + WARMUP -> PASS
    c = _rec(vd.validate(["dmd"], _cfg(tmp_path)))["checks"]["frames"]
    assert c["status"] == "PASS" and f"暖機 {W5}" in c["reason"]
    t2 = tmp_path / "x"
    _make_dmd(t2, total=300 + W5 + 20)                    # 差 20 > 10 -> FAIL
    assert _st(vd.validate(["dmd"], _cfg(t2)), "frames") == "FAIL"


def test_extraction_sidecar_records_warmup(tmp_path):
    import inspect
    from ml import extract_features
    assert "warmup_frames_skipped" in inspect.getsource(extract_features.extract_one)


# ---------------- fix round 3：C3 路徑→hash 對照表、I6、I7、minors ----------------
def _two_pass_csvs(tmp):
    _write(tmp / "dmd" / "a", "normal_x")
    _write(tmp / "dmd" / "b", "normal_y", ear=0.3)
    p, roots = _vdoc(tmp, ["dmd"], [])
    _fresh(p)
    return p, roots


def _refused(p, roots, **kw):
    with pytest.raises(SystemExit) as e:
        apply_gate(p, ["dmd"], roots, code_files=[], **kw)
    assert "stale or tampered" in str(e.value)
    return str(e.value)


def test_gate_refuses_swapped_csv_names_with_and_without_sidecars(tmp_path):
    p, roots = _two_pass_csvs(tmp_path)
    a, b = tmp_path / "dmd" / "a", tmp_path / "dmd" / "b"
    assert apply_gate(p, ["dmd"], roots, code_files=[])[0] == {}
    # 只互換 CSV（sidecar 留原位）
    os.rename(a / "normal_x.csv", a / "t.csv"); os.rename(b / "normal_y.csv", a / "normal_x.csv"); os.rename(a / "t.csv", b / "normal_y.csv")
    _refused(p, roots)
    # 連 sidecar 一起互換
    os.rename(a / "normal_x.json", a / "t.json"); os.rename(b / "normal_y.json", a / "normal_x.json"); os.rename(a / "t.json", b / "normal_y.json")
    _refused(p, roots)


def test_gate_refuses_copy_of_pass_csv_under_new_name_and_sidecar_change(tmp_path):
    import shutil
    p, roots = _two_pass_csvs(tmp_path)
    shutil.copy2(tmp_path / "dmd" / "a" / "normal_x.csv", tmp_path / "dmd" / "b" / "copy.csv")      # 複製已驗證的 PASS 檔到新名字
    shutil.copy2(tmp_path / "dmd" / "a" / "normal_x.json", tmp_path / "dmd" / "b" / "copy.json")
    _refused(p, roots)
    os.remove(tmp_path / "dmd" / "b" / "copy.csv"); os.remove(tmp_path / "dmd" / "b" / "copy.json")
    assert apply_gate(p, ["dmd"], roots, code_files=[])[0] == {}
    sc = tmp_path / "dmd" / "a" / "normal_x.json"
    old = sc.stat().st_mtime
    d = json.loads(sc.read_text()); d["warmup_frames_skipped"] = 0
    sc.write_text(json.dumps(d))
    os.utime(sc, (old, old))                           # 把 mtime 改回去也繞不過（比的是內容 hash）
    _refused(p, roots)


def test_gate_stale_when_camera_module_touched(tmp_path):
    cam = next(c for c in vg.CODE_FILES if c.name == "camera.py")
    assert any(c.name == "extract_features.py" for c in vg.CODE_FILES)
    _write(tmp_path / "dmd" / "a", "normal_x")
    p, roots = _vdoc(tmp_path, ["dmd"], [])
    now = time.time()
    os.utime(tmp_path / "dmd" / "a" / "normal_x.csv", (now - 90, now - 90)); os.utime(tmp_path / "dmd" / "a" / "normal_x.json", (now - 90, now - 90))
    os.utime(p, (now - 10, now - 10))
    old = cam.stat().st_mtime
    others = [c for c in vg.CODE_FILES if c != cam]
    try:
        os.utime(cam, (now - 50, now - 50))
        assert apply_gate(p, ["dmd"], roots, code_files=[cam])[0] == {}
        os.utime(cam, (now, now))                       # 改了 camera.py（暖機常數所在）：驗證視為過期
        with pytest.raises(SystemExit) as e:
            apply_gate(p, ["dmd"], roots, code_files=[cam])
        assert "過期" in str(e.value)
    finally:
        os.utime(cam, (old, old))


def test_gate_refuses_validation_without_identity(tmp_path):
    _write(tmp_path / "dmd" / "a", "normal_x")
    p, roots = _vdoc(tmp_path, ["dmd"], [], identity=False)
    _fresh(p)
    with pytest.raises(SystemExit) as e:
        apply_gate(p, ["dmd"], roots, code_files=[])
    assert "source_identity" in str(e.value)
    assert vg.apply_gate_full(tmp_path / "x.json", ["dmd"], roots, skip=True)["skipped"]       # 強制跳過仍是另一條路（報告標未驗證）


def test_validation_json_records_identity_and_sheets_flags(tmp_path):
    _make_dmd(tmp_path)
    doc = vd.validate(["dmd"], _cfg(tmp_path))
    assert doc["identity"] is False and doc["sheets"] is False and doc["root_sidecar_hashes"]["dmd"]


def test_distraction_without_not_looking_annotation_fails_like_loader(tmp_path):
    _make_dmd(tmp_path, root="dd", annroot="ddann", kind="distraction", actions=[("gaze_on_road/looking_road", [(0, 299)])])
    r = _rec(vd.validate(["dmd_distraction"], _cfg(tmp_path)))
    assert r["checks"]["labels"]["status"] == "FAIL" and "loader" in r["checks"]["labels"]["reason"]
    X, y, g, meta = build_windows(["dmd_distraction"], roots={"dmd_distraction": tmp_path / "dd"}, distraction_annotations_dir=tmp_path / "ddann")
    assert len(y) == 0 and any("not_looking_road" in s_["reason"] for s_ in meta["skipped"])      # 兩邊一致


def test_model_provenance_fields_written():
    from ml.train_stats_lr import provenance_meta
    gate = {"validation_sha256": "abc", "skipped": False, "review_sha256": "def"}
    m = provenance_meta(gate, {"/x/a.csv": "人工裁定排除（g）"}, "whole", ["dmd"])
    assert m == {"validation_sha256": "abc", "validation_skipped": False, "adjudication_sha256": "def", "reference_mode": "whole",
                 "sources": ["dmd"], "excluded_csv": [{"file": "/x/a.csv", "reason": "人工裁定排除（g）"}]}
