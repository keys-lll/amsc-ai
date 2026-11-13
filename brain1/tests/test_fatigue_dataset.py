import json

import numpy as np

from ml.dataset import build_window_dataset, load_recordings, split_by_person
from src.detectors.fatigue_features import CLASSES, CSV_COLUMNS


def _write_recording(folder, person, label, seconds=5, fps=30, unavailable_ratio=0.0, mar=0.0, closed_mouth_mar=0.0):
    folder = folder / person
    folder.mkdir(parents=True, exist_ok=True)
    n = seconds * fps
    rows = np.zeros((n, len(CSV_COLUMNS)))
    rows[:, 0] = np.arange(n) / fps
    rows[:, 1:4] = 1.0
    rows[:, 7:10] = 1.0
    rows[:, CSV_COLUMNS.index("mar")] = mar
    rows[:, CSV_COLUMNS.index("closed_mouth_mar")] = closed_mouth_mar
    rows[: int(n * unavailable_ratio), 7] = 0.0   # 前面一段幀眼睛旗標 0
    header = ",".join(CSV_COLUMNS)
    np.savetxt(folder / f"{label}_01.csv", rows, delimiter=",", header=header, comments="")
    (folder / f"{label}_01.json").write_text(json.dumps({"person": person, "label": label, "source_fps": fps}))


def test_load_and_window_dataset(tmp_path):
    _write_recording(tmp_path, "a", "normal")
    _write_recording(tmp_path, "a", "drowsiness")
    recordings = load_recordings(tmp_path)
    assert {(r.person, r.label) for r in recordings} == {("a", "normal"), ("a", "drowsiness")}

    X, y, groups, _ = build_window_dataset(recordings, window=90, stride=8, skip_first_frames=0)
    assert X.shape[1:] == (90, 9)
    assert X.shape[0] == 2 * ((150 - 90) // 8 + 1)
    assert set(y.tolist()) == {CLASSES.index("normal"), CLASSES.index("drowsiness")}
    assert set(groups.tolist()) == {"a"}


def test_build_window_dataset_skips_leading_frames(tmp_path):
    # 2026-10-02新增（T2 審查）：校正完成前約 65 幀的正規化基準是預設值，不當訓練資料
    _write_recording(tmp_path, "a", "normal", seconds=5, fps=30)
    recordings = load_recordings(tmp_path)

    # 5 秒 × 30 fps = 150 幀，跳掉前 65 幀，剩 85 幀，無法湊滿一個視窗（90 幀）
    X_skip, y_skip, _, _ = build_window_dataset(recordings, window=90, stride=8, skip_first_frames=65)
    expected_windows_skip = (150 - 65 - 90) // 8 + 1  # (150 - 65 - 90) // 8 + 1 = 0
    assert X_skip.shape[0] == expected_windows_skip, f"Expected {expected_windows_skip} windows, got {X_skip.shape[0]}"

    # 不跳任何幀，150 幀應該能產出 (150-90)//8+1 = 8 個視窗
    X_no_skip, y_no_skip, _, _ = build_window_dataset(recordings, window=90, stride=8, skip_first_frames=0)
    expected_windows_no_skip = (150 - 90) // 8 + 1
    assert X_no_skip.shape[0] == expected_windows_no_skip, f"Expected {expected_windows_no_skip} windows, got {X_no_skip.shape[0]}"


def test_split_by_person_never_mixes_a_person_across_splits():
    groups = np.array(["a"] * 10 + ["b"] * 10 + ["c"] * 10 + ["d"] * 10 + ["e"] * 10)
    train, val, test = split_by_person(groups, test_ratio=0.2, val_ratio=0.2, seed=0)
    assert len(train) + len(val) + len(test) == 50
    people = lambda idx: set(groups[idx].tolist())
    assert people(train).isdisjoint(people(test))
    assert people(train).isdisjoint(people(val))
    assert people(test) and people(val)


def test_untrustworthy_windows_are_filtered_by_default(tmp_path, capsys):
    # 2026-10-02修正（計畫 3 最終審查 I-6）：即時路徑不會把不可信視窗交給模型，訓練也不該用
    _write_recording(tmp_path, "a", "normal", seconds=10, unavailable_ratio=0.4)
    recordings = load_recordings(tmp_path)
    kept = build_window_dataset(recordings, window=90, stride=8, skip_first_frames=0)
    everything = build_window_dataset(recordings, window=90, stride=8, skip_first_frames=0, trustworthy_only=False)
    assert 0 < len(kept[0]) < len(everything[0])
    assert len(kept[0]) == len(kept[1]) == len(kept[2]) == len(kept[3])   # X / y / groups / mar_ref 同步過濾
    assert "濾掉" in capsys.readouterr().out


def test_mar_norm_is_recomputed_from_raw_columns_with_floor(tmp_path):
    # 2026-10-02修正（計畫 3 最終審查 I-3）：CSV 的 mar_norm 是舊版（分母太小）算的；載入時用原始 mar 與 0.05 下限重算
    _write_recording(tmp_path, "a", "normal", mar=0.10, closed_mouth_mar=0.004)
    X, _, _, mar_ref = build_window_dataset(load_recordings(tmp_path), window=90, stride=8, skip_first_frames=0)
    assert np.allclose(X[:, :, 2], 2.0)        # 0.10 / 0.05
    assert np.allclose(mar_ref, 0.05)          # 每個視窗帶出實際用的分母，baseline 還原原始 MAR 用
