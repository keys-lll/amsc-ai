"""實驗 B：視窗統計量 + 同人清醒基準 + 邏輯迴歸 + 留一人交叉驗證（LOSO）。

目的是診斷「資料裡有沒有可學的疲勞訊號」，不是上線用。不碰任何即時程式碼。
用法：python -m ml.experiment_stats_lr [--window-sec 30] [--stride-sec 5]
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score
from sklearn.preprocessing import StandardScaler

from src.detectors.fatigue_features import CSV_COLUMNS, FEATURE_COLUMNS
from src.detectors.window_stats import (EAR_CLOSED, FEATURE_NAMES, FPS, MAR_OPEN, MIN_RUN,  # noqa: F401
                                        window_features as _shared_window_features)

SKIP_FRAMES = 65          # 跳過每段前 65 幀（與既有管線一致：校正／暖機期）
DATA_DIR = Path(__file__).parent / "data" / "features"
LABELS = {"0": 0, "10": 1}   # 0=normal, 10=drowsiness


def person_baseline(avg_ear, eye_ok, mar, mouth_ok):
    """同人清醒基準：只用 normal 段。睜眼取 80 百分位（抗眨眼拉低）、閉嘴取 20 百分位（下限 0.05 防分母爆掉）。"""
    avg_ear, mar = np.asarray(avg_ear, float), np.asarray(mar, float)
    e = avg_ear[np.asarray(eye_ok) == 1]
    m = mar[np.asarray(mouth_ok) == 1]
    open_ref = float(np.percentile(e, 80)) if len(e) else 0.30
    closed_ref = max(float(np.percentile(m, 20)), 0.05) if len(m) else 0.24
    return open_ref, closed_ref


def window_features(ear_n, mar_n, pitch, yaw, roll, eye_ok, mouth_ok, pose_ok, fps=FPS):
    """2026-10-02（路二）：特徵程式已抽到 src/detectors/window_stats.py（上車與訓練共用）；
    這裡只把舊的分欄位參數組成 (幀數, 9) 視窗再轉呼叫，避免兩份實作。"""
    cols = {"left_ear_norm": ear_n, "right_ear_norm": ear_n, "mar_norm": mar_n, "pitch": pitch, "yaw": yaw,
            "roll": roll, "eye_available": eye_ok, "mouth_available": mouth_ok, "pose_available": pose_ok}
    w = np.column_stack([np.asarray(cols[c], float) for c in FEATURE_COLUMNS])
    return _shared_window_features(w, fps)


def baseline_rule(feats):
    """規則：最長閉眼 >= 0.5 秒 -> drowsy(1)，否則 normal(0)。feats 為 (N,10) 或 (10,)。"""
    f = np.atleast_2d(feats)
    return (f[:, FEATURE_NAMES.index("max_closure_s")] >= 0.5).astype(int)


def load_raw(person, label_key):
    """讀原始 CSV（不用 load_recordings，因為它的 X 已被每段自己的校正正規化，會抹掉我們要的跨段差異）。"""
    path = DATA_DIR / person / f"{label_key}.csv"
    arr = np.genfromtxt(path, delimiter=",", skip_header=1)
    return {c: arr[:, i] for i, c in enumerate(CSV_COLUMNS) if i < arr.shape[1]}   # 2026-10-03（路六A）：舊 16 欄 CSV 沒有 blink 兩欄


def resample(d):
    """用時間軸把需要的欄位內插到 30 fps；旗標內插後拉回 0/1。"""
    t = d["t"]
    grid = np.arange(t[0], t[-1], 1.0 / FPS)
    out = {"avg_ear": np.interp(grid, t, (d["left_ear"] + d["right_ear"]) / 2),
           "mar": np.interp(grid, t, d["mar"])}
    for k in ("pitch", "yaw", "roll"):
        out[k] = np.interp(grid, t, d[k])
    for k in ("eye_available", "mouth_available", "pose_available"):
        out[k] = (np.interp(grid, t, d[k]) >= 0.5).astype(float)
    return out


def build_windows(window_sec, stride_sec):
    """回傳 X, y, groups(人)，以及每人 PERCLOS/事件數表。兩段影片都用「該人 normal 段」的基準。"""
    persons = sorted(p.name for p in DATA_DIR.iterdir() if p.is_dir())
    W, S = int(window_sec * FPS), int(stride_sec * FPS)
    X, y, g, kept = [], [], [], {}
    for p in persons:
        segs = {k: resample(load_raw(p, k)) for k in LABELS}
        n = segs["0"]
        open_ref, closed_ref = person_baseline(n["avg_ear"], n["eye_available"], n["mar"], n["mouth_available"])
        for k, lab in LABELS.items():
            s = segs[k]
            ear_n, mar_n = s["avg_ear"] / open_ref, s["mar"] / closed_ref
            total = ok_cnt = 0
            for st in range(SKIP_FRAMES, len(ear_n) - W + 1, S):
                sl = slice(st, st + W)
                flags = [s[f][sl] for f in ("eye_available", "mouth_available", "pose_available")]
                total += 1
                if (np.stack(flags) == 0).any(axis=0).mean() > 0.3:   # 可信視窗：任一旗標 0 的幀 <= 30%
                    continue
                ok_cnt += 1
                X.append(window_features(ear_n[sl], mar_n[sl], s["pitch"][sl], s["yaw"][sl], s["roll"][sl], *flags))
                y.append(lab)
                g.append(p)
            kept[(p, lab)] = (ok_cnt, total)
    return np.array(X), np.array(y), np.array(g), kept


def metrics(y, pred):
    return {"bacc": balanced_accuracy_score(y, pred),
            "f1": f1_score(y, pred, average="macro", labels=[0, 1], zero_division=0),
            "cm": confusion_matrix(y, pred, labels=[0, 1])}


def run(window_sec, stride_sec):
    X, y, g, kept = build_windows(window_sec, stride_sec)
    persons = sorted(set(g))
    pred = np.zeros_like(y)
    coefs = []
    for p in persons:                               # LOSO：每折留一個人當測試，避免同一人洩漏到訓練
        te = g == p
        sc = StandardScaler().fit(X[~te])           # scaler 只在訓練折 fit，不偷看測試者
        clf = LogisticRegression(class_weight="balanced", max_iter=2000).fit(sc.transform(X[~te]), y[~te])
        pred[te] = clf.predict(sc.transform(X[te]))
        coefs.append(clf.coef_[0])
    base = baseline_rule(X)
    per_person = {p: {"n": int((g == p).sum()), "model": float((pred[g == p] == y[g == p]).mean()),
                      "base": float((base[g == p] == y[g == p]).mean())} for p in persons}
    # 每人 normal vs drowsy 的 PERCLOS / 閉眼事件數平均
    table = {}
    for p in persons:
        row = {}
        for lab in (0, 1):
            m = (g == p) & (y == lab)
            row[lab] = (X[m, 0].mean(), X[m, 1].mean(), int(m.sum())) if m.any() else (np.nan, np.nan, 0)
        table[p] = row
    return {"X": X, "y": y, "g": g, "model": metrics(y, pred), "base": metrics(y, base),
            "per_person": per_person, "coef": np.mean(coefs, axis=0), "table": table, "kept": kept,
            "window_sec": window_sec, "stride_sec": stride_sec}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--window-sec", type=float, default=30)
    ap.add_argument("--stride-sec", type=float, default=5)
    ap.add_argument("--features", default=None, help="特徵資料夾（預設 ml/data/features；全長抽取用 ml/data/features_full）")
    a = ap.parse_args()
    if a.features:
        # 2026-10-02：同一支腳本可對不同抽取結果（150 秒版／全長版）跑，方便前後對照
        global DATA_DIR
        DATA_DIR = Path(a.features)
    r = run(a.window_sec, a.stride_sec)
    out = {k: v for k, v in r.items() if k in ("window_sec", "stride_sec")}
    print(f"== window {a.window_sec}s stride {a.stride_sec}s, windows={len(r['y'])} (normal {int((r['y']==0).sum())}/drowsy {int((r['y']==1).sum())})")
    print("person  PERCLOS(n/d)  events/min(n/d)  nwin(n/d)")
    for p, row in r["table"].items():
        print(f"{p}  {row[0][0]:.3f}/{row[1][0]:.3f}  {row[0][1]:.2f}/{row[1][1]:.2f}  {row[0][2]}/{row[1][2]}")
    for name in ("model", "base"):
        m = r[name]
        print(f"{name}: bacc={m['bacc']:.3f} macroF1={m['f1']:.3f} cm={m['cm'].tolist()}")
    print("per-person acc:", {p: (round(v['model'], 2), round(v['base'], 2)) for p, v in r["per_person"].items()})
    print("coef:", {n: round(float(c), 2) for n, c in zip(FEATURE_NAMES, r["coef"])})
    print(json.dumps({"kept": {f"{p}-{l}": v for (p, l), v in r["kept"].items()}}))


if __name__ == "__main__":
    main()
