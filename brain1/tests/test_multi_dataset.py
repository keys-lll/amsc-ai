"""2026-10-02新增（路三）：multi_dataset 各來源 loader 的基準規則與容錯（合成 CSV）。"""
import json

import numpy as np

from ml.multi_dataset import DEFAULT_ROOTS, DEFAULT_SOURCES, build_windows
from src.detectors.fatigue_features import CSV_COLUMNS
from src.detectors.window_stats import FEATURE_NAMES

EAR = FEATURE_NAMES.index("ear_mean")


def _write(folder, name, *, n=300, ear=0.27, ref=(0.27, 0.0742), label="x", sidecar=True, fps=30.0, closed=None,
           mar_open=None):
    """合成一段影片的特徵 CSV：校正值前幾幀是預設 0.30／0.24，之後是 ref（跟真實抽特徵一樣）。"""
    folder.mkdir(parents=True, exist_ok=True)
    t = (np.arange(n) + 1) / fps
    one = np.ones(n)
    e = np.full(n, ear)
    mar = np.full(n, 0.2)
    if mar_open:
        mar[:] = 0.02                                   # 嘴閉：mar_norm = 0.02/ref < 2.5
        mar[mar_open[0]:mar_open[1]] = 0.2              # 嘴張大：mar_norm = 0.2/0.05 = 4 >= 2.5
    if closed:
        e[closed[0]:closed[1]] = 0.05
    cols = {"t": t, "left_ear_norm": e / ref[0], "right_ear_norm": e / ref[0], "mar_norm": mar / ref[1],
            "pitch": 0 * one, "yaw": 0 * one, "roll": 0 * one, "eye_available": one, "mouth_available": one,
            "pose_available": one, "left_ear": e, "right_ear": e, "mar": mar,
            "open_eye_ear": np.r_[0.3, np.full(n - 1, ref[0])], "closed_mouth_mar": np.r_[0.24, np.full(n - 1, ref[1])],
            "face_found": one,
            "blink_left": np.full(n, np.nan), "blink_right": np.full(n, np.nan),   # 2026-10-03（路六A）：blink 欄可以全是 NaN
            # 2026-10-05（視線規則）：gaze 五欄接在最後，dx／dy 可為 NaN（還沒校正基準）
            "gaze_h": np.full(n, 0.5), "gaze_v": np.full(n, 0.5), "gaze_dx": np.full(n, np.nan),
            "gaze_dy": np.full(n, np.nan), "gaze_available": one}
    arr = np.column_stack([cols[c] for c in CSV_COLUMNS])
    np.savetxt(folder / f"{name}.csv", arr, delimiter=",", header=",".join(CSV_COLUMNS), comments="")
    if sidecar:
        (folder / f"{name}.json").write_text(json.dumps({"person": folder.name, "label": label, "source_fps": fps}))


def test_missing_folders_tolerated_and_listed(tmp_path):
    X, y, g, meta = build_windows(["uta", "nitymed", "yawdd", "dmd"], roots={s: tmp_path / s for s in DEFAULT_ROOTS},
                                  annotations_dir=tmp_path / "ann")
    assert X.shape == (0, 10) and len(y) == len(g) == 0
    assert set(meta["missing_sources"]) == {"uta", "nitymed", "yawdd", "dmd"}


def test_uta_labels_and_normal_reference_shared(tmp_path):
    r = tmp_path / "uta"
    _write(r / "50", "0", ref=(0.27, 0.0742), ear=0.27)
    _write(r / "50", "10", ref=(0.20, 0.0742), ear=0.27)       # 10 段自己的校正值不該被用
    X, y, g, meta = build_windows(["uta"], roots={"uta": r})
    assert set(y) == {"normal", "drowsiness"} and set(g) == {"uta:50"}
    assert np.allclose(X[:, EAR], 1.0)                          # 兩段都除以 normal 段的 0.27
    assert set(meta["dataset"]) == {"uta"} and set(meta["person"]) == {"50"}
    assert any(f.endswith("10.csv") for f in meta["file"])


def test_uta_person_without_normal_is_skipped_and_recorded(tmp_path):
    r = tmp_path / "uta"
    _write(r / "7", "10")
    X, y, g, meta = build_windows(["uta"], roots={"uta": r})
    assert len(y) == 0 and any("7" in s["what"] for s in meta["skipped"])


# 2026-10-03（路六B）：以下三個測試驗證的是「開頭 2 秒校正值」的行為，所以明確指定 reference="first2s"；預設 whole 不依賴 CSV 校正值
def test_nitymed_own_reference_label_from_filename_and_default_skip(tmp_path):
    r = tmp_path / "nitymed"
    _write(r / "n_a", "yawning_a", ref=(0.2, 0.05), ear=0.27)
    _write(r / "n_b", "drowsiness_b", ref=(0.30, 0.24), ear=0.27)   # 仍是預設 -> 跳過該片
    X, y, g, meta = build_windows(["nitymed"], roots={"nitymed": r}, reference="first2s")
    assert set(y) == {"yawning"} and set(g) == {"nitymed:n_a"}
    assert np.allclose(X[:, EAR], 0.27 / 0.2)
    assert any("n_b" in s["what"] and "calib" in s["reason"] for s in meta["skipped"])


def test_yawdd_uses_persons_first_normal_reference_else_own(tmp_path):
    r = tmp_path / "yawdd"
    _write(r / "y_1", "normal_clip1", ref=(0.27, 0.0742), ear=0.27)
    _write(r / "y_1", "yawning_clip2", ref=(0.20, 0.0742), ear=0.27)  # 用人的 normal 基準 0.27
    _write(r / "y_2", "yawning_clip3", ref=(0.20, 0.0742), ear=0.27)  # 沒 normal 片 -> 自己的 0.20
    X, y, g, meta = build_windows(["yawdd"], roots={"yawdd": r}, reference="first2s")
    f = np.array(meta["file"])
    assert np.allclose(X[(g == "yawdd:y_1") & (y == "yawning"), EAR], 1.0)
    assert np.allclose(X[g == "yawdd:y_2", EAR], 0.27 / 0.2)
    assert set(y[g == "yawdd:y_1"]) == {"normal", "yawning"}
    assert any("clip2" in x for x in f)


def test_partial_files_without_sidecar_are_skipped(tmp_path):
    r = tmp_path / "nitymed"
    _write(r / "n_a", "yawning_a", ref=(0.2, 0.05), sidecar=False)       # 還在寫入中：沒有 .json
    (r / "n_c").mkdir()
    (r / "n_c" / "yawning_c.csv").write_text("t,left_ear\n1,2\n")           # 半截 csv 也沒 json
    X, y, g, meta = build_windows(["nitymed"], roots={"nitymed": r})
    assert len(y) == 0 and len(meta["skipped"]) >= 1


def test_corrupt_csv_with_sidecar_is_skipped_not_crash(tmp_path):
    r = tmp_path / "yawdd"
    (r / "y_9").mkdir(parents=True)
    (r / "y_9" / "yawning_bad.csv").write_text("t,left_ear\n1,2\n")
    (r / "y_9" / "yawning_bad.json").write_text("{}")
    X, y, g, meta = build_windows(["yawdd"], roots={"yawdd": r})
    assert len(y) == 0 and any("bad" in s["what"] for s in meta["skipped"])


def _dmd_annotation(ann, subject, stem, actions, total=None):
    """actions 的幀區間用「CSV 列號」表示，這裡加上暖機幀（路八 fix round 2：標註幀號＝列號＋CameraManager.OPENCV_WARMUP_FRAMES）。"""
    from src.utils.camera import CameraManager
    W = CameraManager.OPENCV_WARMUP_FRAMES
    actions = [(t, [(a + W, b + W) for a, b in iv]) for t, iv in actions]
    (ann / subject).mkdir(parents=True, exist_ok=True)
    doc = {"openlabel": {"actions": {str(i): {"name": "", "type": t, "frame_intervals":
                                              [{"frame_start": a, "frame_end": b} for a, b in iv]}
                                     for i, (t, iv) in enumerate(actions)}}}
    (ann / subject / f"{stem}.json").write_text(json.dumps(doc))


def test_dmd_window_labels_from_frame_annotations(tmp_path):
    r, ann = tmp_path / "dmd", tmp_path / "ann"
    # 300 幀（30 fps，t=(i+1)/30）。跳前 65 幀後視窗從 65 起、每 8 幀一個、長 90：
    # 哈欠幀 100..130（31 幀）-> 蓋到它的視窗 yawning；閉眼 200..240 -> drowsiness；其餘 normal
    _write(r / "gA-1", "normal_s1", n=300, ref=(0.27, 0.0742))
    _dmd_annotation(ann, "gA-1", "s1", [("yawning/Yawning with hand", [(100, 130)]),
                                       ("eyes_state/close", [(200, 240)])])
    X, y, g, meta = build_windows(["dmd"], roots={"dmd": r}, annotations_dir=ann, reference="whole")
    assert set(y) == {"normal", "drowsiness", "yawning"} and set(g) == {"dmd-subject:gA-1"}
    # 第 k 個視窗涵蓋 [65+8k, 155+8k)：k=0 -> [65,155) 含哈欠 100..130 共 31 幀 -> yawning
    assert y[0] == "yawning"
    # k=18 -> [209,299)：閉眼 209..240 共 32 幀連續、無哈欠 -> drowsiness
    assert y[18] == "drowsiness"
    assert (np.array(meta["file"]) == meta["file"][0]).all()


def test_dmd_without_annotation_is_skipped(tmp_path):
    r = tmp_path / "dmd"
    _write(r / "gA-1", "normal_s9", n=300)
    X, y, g, meta = build_windows(["dmd"], roots={"dmd": r}, annotations_dir=tmp_path / "ann")
    assert len(y) == 0 and any("annotation" in s["reason"] for s in meta["skipped"])


def test_dmd_labels_follow_time_when_source_fps_is_not_30(tmp_path):
    # 25 fps 影片：標註是「原始幀號」（只標 100..130 這一小段），重取樣到 30 fps 後標籤要跟「時間」對上。
    # 重取樣幀 k 對應原始幀 rint(k*25/30)，所以被標到的是 k≈120..156；視窗 j 涵蓋 [65+8j, 155+8j)，
    # 重疊 >=15 幀的是 j=0..9。若錯用索引（把標註當成 30 fps 幀號）會變成只有 j=0..6 -> j=7..9 會錯成 normal。
    r, ann = tmp_path / "dmd", tmp_path / "ann"
    _write(r / "s", "normal_a", n=250, fps=25.0, ref=(0.27, 0.0742))
    _dmd_annotation(ann, "s", "a", [("yawning/Yawning with hand", [(100, 130)])])
    X, y, g, meta = build_windows(["dmd"], roots={"dmd": r}, annotations_dir=ann, reference="whole")
    assert len(y) == 19
    assert list(y[:10]) == ["yawning"] * 10 and list(y[10:]) == ["normal"] * 9


def test_nitymed_yawning_clip_keeps_only_windows_with_open_mouth_and_drops_others(tmp_path):
    # 2026-10-02（路三 fix1 裁定 C）：整片標 yawning，但只有嘴真的張大（mar_norm>=2.5 累計 >=15 幀）的視窗保留；
    # 其餘視窗丟掉（不是改標 normal，因為不知道它們真實是什麼）
    r = tmp_path / "nitymed"
    _write(r / "n_a", "yawning_a", n=300, ref=(0.27, 0.05), mar_open=(100, 140))
    X, y, g, meta = build_windows(["nitymed"], roots={"nitymed": r}, reference="whole")
    assert set(y) == {"yawning"}
    # 重取樣後約 299 幀；視窗 j 涵蓋 [65+8j, 155+8j)；嘴張大在原幀 100..139（30 fps，同索引）-> 重疊 >=15 的視窗才留
    assert 0 < len(y) < 19
    used = meta["used"][0]
    assert used["dropped"] == 19 - len(y) and used["windows"] == len(y)
    assert meta["dropped_windows"] == {"nitymed": used["dropped"]}


def test_nitymed_drowsiness_clip_not_filtered_by_mouth(tmp_path):
    r = tmp_path / "nitymed"
    _write(r / "n_b", "drowsiness_b", n=300, ref=(0.27, 0.0742))
    X, y, g, meta = build_windows(["nitymed"], roots={"nitymed": r}, reference="whole")
    assert len(y) == 19 and set(y) == {"drowsiness"}


def test_uta_unreadable_segment_skips_only_that_segment(tmp_path):
    r = tmp_path / "uta"
    _write(r / "1", "0", ref=(0.27, 0.0742))
    (r / "1").joinpath("10.csv").write_text("t,left_ear\n1,2\n")          # 壞掉的 drowsiness 段
    (r / "1").joinpath("10.json").write_text("{}")
    X, y, g, meta = build_windows(["uta"], roots={"uta": r})
    assert set(y) == {"normal"} and len(y) > 0                            # normal 段仍被使用
    assert any(s["what"].endswith("10.csv") for s in meta["skipped"])


def test_uta_unreadable_normal_skips_person_with_reason(tmp_path):
    r = tmp_path / "uta"
    (r / "2").mkdir(parents=True)
    (r / "2" / "0.csv").write_text("t,left_ear\n1,2\n")
    (r / "2" / "0.json").write_text("{}")
    _write(r / "2", "10")
    X, y, g, meta = build_windows(["uta"], roots={"uta": r})
    assert len(y) == 0 and any("0.csv" in s["what"] for s in meta["skipped"]) \
        and any("reference" in s["reason"] for s in meta["skipped"])


def test_nan_rows_are_dropped_and_counted_not_whole_file(tmp_path):
    r = tmp_path / "yawdd"
    _write(r / "y_1", "yawning_a", n=300, ref=(0.2, 0.05))
    csv = r / "y_1" / "yawning_a.csv"
    lines = csv.read_text().splitlines()
    cells = lines[150].split(",")
    cells[1] = "nan"
    lines[150] = ",".join(cells)
    csv.write_text("\n".join(lines) + "\n")
    X, y, g, meta = build_windows(["yawdd"], roots={"yawdd": r}, reference="whole")
    assert len(y) > 0 and meta["used"][0]["nan_rows_dropped"] == 1 and meta["nan_rows_dropped"] == 1


def test_dmd_labels_stay_aligned_after_a_nan_row_is_dropped(tmp_path):
    # 丟掉一列 NaN 後，「第 i 列＝第 i 幀」不再成立；必須用原始列號對標註，否則之後的標籤會整體前移一幀
    r, ann = tmp_path / "dmd", tmp_path / "ann"
    _write(r / "s", "normal_a", n=300, ref=(0.27, 0.0742))
    csv = r / "s" / "normal_a.csv"
    lines = csv.read_text().splitlines()
    cells = lines[11].split(",")                       # 第 10 列資料（lines[0] 是表頭）
    cells[1] = "nan"
    lines[11] = ",".join(cells)
    csv.write_text("\n".join(lines) + "\n")
    _dmd_annotation(ann, "s", "a", [("yawning/Yawning with hand", [(100, 130)])])
    X, y, g, meta = build_windows(["dmd"], roots={"dmd": r}, annotations_dir=ann, reference="whole")
    assert y[0] == "yawning" and meta["nan_rows_dropped"] == 1


# ---- 2026-10-02新增（路四）：dmd_distraction ----
NL = "gaze_on_road/not_looking_road"


def test_dmd_distraction_in_default_sources_and_missing_folder_skipped(tmp_path):
    assert "dmd_distraction" in DEFAULT_SOURCES
    X, y, g, meta = build_windows(["dmd_distraction"], roots={"dmd_distraction": tmp_path / "nope"},
                                  distraction_annotations_dir=tmp_path / "ann")
    assert len(y) == 0 and meta["missing_sources"] == ["dmd_distraction"]


def test_dmd_distraction_labels_group_by_subject_and_action_stats(tmp_path):
    r, ann = tmp_path / "dd", tmp_path / "ann"
    # 視窗 k 涵蓋 [65+8k, 155+8k)。not_looking 100..130（31 幀）-> 蓋到的視窗 inattention；其餘 normal（含遠處的閉眼標註也不影響）
    for stem in ("s1", "s2"):                                    # 同一受試者兩個 session -> 同一 group
        _write(r / "gA-1", f"normal_{stem}", n=300, ref=(0.27, 0.0742))
        _dmd_annotation(ann, "gA-1", stem, [(NL, [(100, 130)]), ("driver_actions/texting_right", [(100, 130)]),
                                            ("driver_actions/safe_drive", [(150, 190)])])
    X, y, g, meta = build_windows(["dmd_distraction"], roots={"dmd_distraction": r}, distraction_annotations_dir=ann)
    assert set(y) == {"normal", "inattention"} and set(g) == {"dmd-subject:gA-1"}    # 兩個 session 同一 group
    assert y[0] == "inattention" and y[-1] == "normal"
    assert set(meta["dataset"]) == {"dmd_distraction"}
    # 每個 driver_action 被分到哪一類的幀數：texting_right 的 31 幀全落在 inattention 視窗
    st = meta["distraction_action_frames"]
    assert st["driver_actions/texting_right"].get("inattention", 0) > 0
    assert st["driver_actions/safe_drive"].get("normal", 0) > 0


def test_dmd_distraction_uses_own_calibration_and_skips_uncalibrated(tmp_path):
    r, ann = tmp_path / "dd", tmp_path / "ann"
    _write(r / "gB-2", "normal_s1", n=300, ref=(0.30, 0.24))     # 沒校正（維持預設值）
    _dmd_annotation(ann, "gB-2", "s1", [(NL, [(100, 130)])])
    X, y, g, meta = build_windows(["dmd_distraction"], roots={"dmd_distraction": r}, distraction_annotations_dir=ann, reference="first2s")
    assert len(y) == 0 and any("calibration" in s["reason"] for s in meta["skipped"])


def test_dmd_drowsiness_subset_never_yields_inattention(tmp_path):
    r, ann = tmp_path / "dmd", tmp_path / "ann"
    _write(r / "gA-1", "normal_s1", n=300, ref=(0.27, 0.0742))
    _dmd_annotation(ann, "gA-1", "s1", [(NL, [(0, 299)])])
    X, y, g, meta = build_windows(["dmd"], roots={"dmd": r}, annotations_dir=ann)
    assert "inattention" not in set(y)


def test_same_subject_in_both_dmd_subsets_gets_identical_group_key(tmp_path):
    # 同一人（gA-1）同時有 drowsiness 與 distraction session：group 必須同字串，分組 CV 才不會跨子集洩漏；
    # 但 dataset 名稱要分開（分資料集報告與樣本權重用）
    rd, rdd, a1, a2 = tmp_path / "d", tmp_path / "dd", tmp_path / "a1", tmp_path / "a2"
    _write(rd / "gA-1", "normal_s1", n=300, ref=(0.27, 0.0742))
    _write(rdd / "gA-1", "normal_s1", n=300, ref=(0.27, 0.0742))
    _dmd_annotation(a1, "gA-1", "s1", [("yawning/Yawning with hand", [(100, 130)])])
    _dmd_annotation(a2, "gA-1", "s1", [(NL, [(100, 130)])])
    X, y, g, meta = build_windows(["dmd", "dmd_distraction"], roots={"dmd": rd, "dmd_distraction": rdd},
                                  annotations_dir=a1, distraction_annotations_dir=a2, reference="whole")   # 2026-10-03（路九）：合成標註沒有 eyes_state/open，awake2s 會排除，這裡只測分組鍵
    assert set(meta["dataset"]) == {"dmd", "dmd_distraction"}
    assert set(g) == {"dmd-subject:gA-1"}


def test_dmd_distraction_annotation_without_gaze_key_is_skipped_not_all_normal(tmp_path):
    r, ann = tmp_path / "dd", tmp_path / "ann"
    _write(r / "gA-1", "normal_s1", n=300, ref=(0.27, 0.0742))
    _dmd_annotation(ann, "gA-1", "s1", [("eyes_state/close", [(100, 130)])])        # 錯放成 drowsiness 格式的標註
    X, y, g, meta = build_windows(["dmd_distraction"], roots={"dmd_distraction": r}, distraction_annotations_dir=ann)
    assert len(y) == 0 and any("not_looking_road" in s["reason"] for s in meta["skipped"])


def test_dmd_distraction_labels_stay_aligned_after_a_nan_row_is_dropped(tmp_path):
    r, ann = tmp_path / "dd", tmp_path / "ann"
    _write(r / "s", "normal_a", n=300, ref=(0.27, 0.0742))
    csv = r / "s" / "normal_a.csv"
    lines = csv.read_text().splitlines()
    cells = lines[11].split(",")
    cells[1] = "nan"
    lines[11] = ",".join(cells)
    csv.write_text("\n".join(lines) + "\n")
    _dmd_annotation(ann, "s", "a", [(NL, [(100, 130)])])
    X, y, g, meta = build_windows(["dmd_distraction"], roots={"dmd_distraction": r}, distraction_annotations_dir=ann)
    assert y[0] == "inattention" and meta["nan_rows_dropped"] == 1


# ---- 2026-10-03新增（路六A）：blink 欄位的讀取容忍 ----
def test_load_raw_tolerates_old_csv_without_blink_columns(tmp_path):
    from ml.multi_dataset import load_raw
    _write(tmp_path, "a")
    p = tmp_path / "a.csv"
    old = np.genfromtxt(p, delimiter=",", skip_header=1)[:, :16]       # 舊格式：16 欄（2026-10-05 起 CSV_COLUMNS 多了 gaze 五欄，改寫死 16）
    np.savetxt(p, old, delimiter=",", header=",".join(CSV_COLUMNS[:16]), comments="")
    raw = load_raw(p)
    assert len(raw["t"]) == 300 and np.isnan(raw["blink_left"]).all() and np.isnan(raw["blink_right"]).all()


def test_load_raw_keeps_rows_whose_only_nan_is_blink(tmp_path):
    from ml.multi_dataset import load_raw
    _write(tmp_path, "b")
    raw = load_raw(tmp_path / "b.csv")                       # 合成檔 blink 全 NaN，但 16 個舊欄位都是有限值
    assert raw["_nan_dropped"] == 0 and len(raw["t"]) == 300


# ---------------------------------------------------------------------------
# 2026-10-03新增（路六B）：整片百分位基準（whole）vs 開頭 2 秒校正（first2s）；DMD 標註幀數與影片不符則跳過
# ---------------------------------------------------------------------------
def _write_yawn_start(folder, name, n=600, fps=30.0):
    """合成「一開始就在打哈欠」的片：前 90 幀（3 秒）嘴張大（mar 0.5），之後嘴閉（mar 0.05）。
    CSV 內的校正值（開頭 2 秒的 20 百分位）因此被污染成 0.5（模擬真實 FL3D 問題片）。"""
    _write(folder, name, n=n, ref=(0.27, 0.5), ear=0.27)
    p = folder / f"{name}.csv"
    arr = np.genfromtxt(p, delimiter=",", skip_header=1)
    mi = CSV_COLUMNS.index("mar")
    arr[:, mi] = 0.05
    arr[:90, mi] = 0.5
    arr[:, CSV_COLUMNS.index("mar_norm")] = arr[:, mi] / 0.5
    np.savetxt(p, arr, delimiter=",", header=",".join(CSV_COLUMNS), comments="")


def test_whole_reference_fixes_clip_that_starts_mid_yawn_first2s_does_not(tmp_path):
    r = tmp_path / "nitymed"
    _write_yawn_start(r / "n_a", "yawning_a")
    Xw, yw, _, mw = build_windows(["nitymed"], roots={"nitymed": r}, reference="whole")
    Xf, yf, _, mf = build_windows(["nitymed"], roots={"nitymed": r}, reference="first2s")
    # whole：閉嘴基準 = 該片 20 百分位 = 0.05 -> 哈欠幀 mar_norm = 10，有視窗看得到張嘴；
    # first2s：基準被哈欠污染成 0.5 -> 哈欠幀 mar_norm = 1，永遠看不到張嘴（錯）
    mo = FEATURE_NAMES.index("mar_open_frac")
    assert len(Xw) > 0 and Xw[:, mo].max() > 0
    # first2s：基準被哈欠污染成 0.5 -> 哈欠幀 mar_norm = 1，NITYMED 哈欠片的「mar_norm>=2.5 才保留」規則把視窗全部丟掉
    # （這正是真實 FL3D 那 5 支的失敗方式：整支片貢獻 0 個視窗或全是錯標）
    assert len(Xf) == 0 and any("no usable windows" in sk["reason"] for sk in mf["skipped"])
    assert mw["reference_mode"] == "whole" and mf["reference_mode"] == "first2s"


def test_default_reference_is_awake2s_and_whole_still_selectable(tmp_path):
    # 2026-10-03（路九）：預設改為 awake2s（主評估）；whole 仍可用 reference="whole" 選（對照用）
    r = tmp_path / "nitymed"
    _write_yawn_start(r / "n_a", "yawning_a")
    Xd, _, _, md = build_windows(["nitymed"], roots={"nitymed": r})
    Xw, _, _, mw = build_windows(["nitymed"], roots={"nitymed": r}, reference="whole")
    assert md["reference_mode"] == "awake2s" and mw["reference_mode"] == "whole" and len(Xw) > 0
    assert len(Xd) == 0 and md["awake_excluded"]        # yawning 整片標籤沒有清醒標註 -> 無清醒校正段，排除

def test_unknown_reference_mode_rejected(tmp_path):
    import pytest
    with pytest.raises(ValueError):
        build_windows(["uta"], roots={"uta": tmp_path}, reference="bogus")


def _dmd_annotation_with_total(ann, subject, stem, total):
    _dmd_annotation(ann, subject, stem, [("eyes_state/close", [(200, 240)])])
    p = ann / subject / f"{stem}.json"
    doc = json.loads(p.read_text())
    doc["openlabel"]["streams"] = {"face_camera": {"stream_properties": {"total_frames": total}}}
    p.write_text(json.dumps(doc))


def test_dmd_skips_session_when_annotation_frame_count_mismatches_csv(tmp_path):
    r, ann = tmp_path / "dmd", tmp_path / "ann"
    _write(r / "gB-10", "normal_s5", n=600)
    _dmd_annotation_with_total(ann, "gB-10", "s5", 540)        # 差 60 > max(10, 2%*600=12)
    X, y, g, meta = build_windows(["dmd"], roots={"dmd": r}, annotations_dir=ann)
    assert len(y) == 0
    assert any("annotation/video frame count mismatch (json 540 vs csv 605)" in s["reason"] for s in meta["skipped"])


def test_dmd_loads_session_when_frame_counts_agree_or_nearly(tmp_path):
    r, ann = tmp_path / "dmd", tmp_path / "ann"
    _write(r / "gA-1", "normal_s1", n=600)
    _dmd_annotation_with_total(ann, "gA-1", "s1", 603)         # 差 3 <= 10：載入
    _write(r / "gA-5", "normal_s2", n=600)
    _dmd_annotation_with_total(ann, "gA-5", "s2", 600)
    X, y, g, meta = build_windows(["dmd"], roots={"dmd": r}, annotations_dir=ann, reference="whole")
    assert set(g) == {"dmd-subject:gA-1", "dmd-subject:gA-5"}
    assert not any("mismatch" in s["reason"] for s in meta["skipped"])


def test_dmd_without_stream_total_frames_is_not_skipped(tmp_path):
    # 舊測試的合成標註沒有 streams 區塊：沒有可比對的幀數就不能判斷，維持載入（只有「確定不符」才跳過）
    r, ann = tmp_path / "dmd", tmp_path / "ann"
    _write(r / "gA-1", "normal_s1", n=600)
    _dmd_annotation(ann, "gA-1", "s1", [("eyes_state/close", [(200, 240)])])
    X, y, g, meta = build_windows(["dmd"], roots={"dmd": r}, annotations_dir=ann, reference="whole")
    assert len(y) > 0


# ---- 2026-10-05新增（視線規則）：gaze 五欄的讀取相容 ----
def test_load_raw_tolerates_18_column_csv_without_gaze(tmp_path):
    from ml.multi_dataset import load_raw
    _write(tmp_path, "g18")
    p = tmp_path / "g18.csv"
    old = np.genfromtxt(p, delimiter=",", skip_header=1)[:, :18]       # 2026-10-03～10-04 的 18 欄格式
    np.savetxt(p, old, delimiter=",", header=",".join(CSV_COLUMNS[:18]), comments="")
    raw = load_raw(p)
    assert len(raw["t"]) == 300
    assert np.isnan(raw["gaze_h"]).all() and np.isnan(raw["gaze_dx"]).all()
    assert (raw["gaze_available"] == 0).all()


def test_load_raw_keeps_rows_whose_only_nan_is_gaze(tmp_path):
    from ml.multi_dataset import load_raw
    _write(tmp_path, "g23")
    raw = load_raw(tmp_path / "g23.csv")   # gaze_dx／dy 全 NaN 也不能丟列（會讓 DMD 標註錯位）
    assert len(raw["t"]) == 300 and raw["_nan_dropped"] == 0
    assert (raw["gaze_h"] == 0.5).all()
