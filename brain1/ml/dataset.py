"""CSV → 視窗資料集；切分一律照人。"""

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ml.windowing import make_windows, resample_to_target_fps, window_is_trustworthy
from src.detectors.fatigue_features import (
    CLASSES, CSV_COLUMNS, FEATURE_COLUMNS, MIN_CLOSED_MOUTH_MAR, STRIDE_FRAMES, WINDOW_FRAMES,
)

FEATURE_INDEX = [CSV_COLUMNS.index(name) for name in FEATURE_COLUMNS]
TIME_INDEX = CSV_COLUMNS.index("t")
MAR_NORM_COL = FEATURE_COLUMNS.index("mar_norm")


@dataclass
class Recording:
    person: str
    label: str
    X: np.ndarray  # (n, 9)
    t: np.ndarray  # (n,)
    mar_ref: np.ndarray = field(default=None)  # (n,) 每幀 mar_norm 實際用的分母（已套 0.05 下限）


def load_recordings(features_dir: Path) -> list[Recording]:
    recordings = []
    for meta_path in sorted(Path(features_dir).rglob("*.json")):
        csv_path = meta_path.with_suffix(".csv")
        if not csv_path.exists():
            continue
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("label") not in CLASSES:
            continue
        table = np.loadtxt(csv_path, delimiter=",", skiprows=1, ndmin=2)
        if table.shape[0] == 0:
            continue
        X = table[:, FEATURE_INDEX].copy()
        # 2026-10-02修正（計畫 3 最終審查 I-3）：舊 CSV 的 mar_norm 分母太小（0.001~0.015），
        # CSV 有存原始 mar 與 closed_mouth_mar，載入時直接重算，不必重抽影片
        mar_ref = np.maximum(table[:, CSV_COLUMNS.index("closed_mouth_mar")], MIN_CLOSED_MOUTH_MAR)
        X[:, MAR_NORM_COL] = table[:, CSV_COLUMNS.index("mar")] / mar_ref
        recordings.append(Recording(meta["person"], meta["label"], X, table[:, TIME_INDEX], mar_ref))
    return recordings


def build_window_dataset(recordings, window: int = WINDOW_FRAMES, stride: int = STRIDE_FRAMES,
                         skip_first_frames: int = 65, trustworthy_only: bool = True):
    # 2026-10-02新增（T2 審查）：校正完成前約 65 幀的正規化基準是預設值，不當訓練資料
    # 2026-10-02修正（計畫 3 最終審查 I-6）：trustworthy_only=True 時濾掉不可信視窗——
    # 即時路徑遇到這種視窗會退回門檻路徑、根本不會交給模型，訓練時也不該學它
    # 回傳 (X, y, groups, mar_ref)：mar_ref 是每個視窗的 MAR 分母，評估 baseline 時還原原始 MAR 用
    xs, ys, gs, rs = [], [], [], []
    for rec in recordings:
        # 先重取樣到 30 fps；把 mar_ref 當第 10 欄一起內插，視窗與特徵才會對齊
        ref = rec.mar_ref if rec.mar_ref is not None else np.full(len(rec.t), 0.24)
        resampled = resample_to_target_fps(rec.t, np.column_stack([rec.X, ref]))
        X, ref = resampled[:, :-1], resampled[:, -1]
        # 再跳掉前 skip_first_frames 幀（校正期間的不可信幀）
        X, ref = X[skip_first_frames:], ref[skip_first_frames:]
        windows = make_windows(X, window, stride)
        if len(windows) == 0:
            continue
        starts = np.arange(0, len(X) - window + 1, stride)
        refs = np.array([np.median(ref[s:s + window]) for s in starts])
        if trustworthy_only:
            keep = np.array([window_is_trustworthy(w) for w in windows])
            dropped = int((~keep).sum())
            print(f"  {rec.person}/{rec.label}: 濾掉 {dropped}/{len(windows)} 個不可信視窗（{dropped / len(windows):.0%}）")
            windows, refs = windows[keep], refs[keep]
            if len(windows) == 0:
                continue
        xs.append(windows)
        rs.append(refs)
        # 一段影片只演一種狀態，整段一個標籤（§2.1）：每個視窗都繼承這個標籤
        ys.append(np.full(len(windows), CLASSES.index(rec.label)))
        gs.append(np.full(len(windows), rec.person))
    if not xs:
        return (np.zeros((0, window, len(FEATURE_COLUMNS))), np.zeros(0, dtype=int), np.zeros(0, dtype=str), np.zeros(0))
    return np.concatenate(xs), np.concatenate(ys).astype(int), np.concatenate(gs), np.concatenate(rs)


def split_by_person(groups: np.ndarray, test_ratio=0.2, val_ratio=0.2, seed=42):
    # 教授必查：重疊視窗高度相關，隨機切會讓同一個人的相鄰視窗同時出現在訓練與測試（洩漏）。
    # 所以先把「人」洗牌切成三份，再把每個人的視窗整批分過去
    people = np.array(sorted(set(groups.tolist())))
    rng = np.random.default_rng(seed)
    rng.shuffle(people)
    n = len(people)
    n_test = max(1, int(round(n * test_ratio)))
    n_val = max(1, int(round(n * val_ratio)))
    if n < 3:
        test_people = val_people = people[:1]
        train_people = people[1:] if n > 1 else people
    else:
        test_people = people[:n_test]
        val_people = people[n_test:n_test + n_val]
        train_people = people[n_test + n_val:]
    idx = np.arange(len(groups))
    return (idx[np.isin(groups, train_people)], idx[np.isin(groups, val_people)], idx[np.isin(groups, test_people)])
