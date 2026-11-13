"""路七實驗：平滑／眼皮速度／多時間尺度／事件級評估，同一批乾淨資料（dmd + nitymed_fl3d）對照。
執行：cd brain1 && .venv/bin/python -m ml.experiments.route7_compare
不動上車程式：只複用 multi_dataset／train_stats_lr，用「攔截 multi_dataset 內部呼叫」的方式拿到每個視窗的
原始幀與位置（不重寫切窗規則，規則與基線完全一致）。"""
import sys
import warnings
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ml.multi_dataset as MD  # noqa: E402
from ml.train_stats_lr import CLASSES, SKIP_FRAMES, compute_sample_weights, fit_lr, grouped_cv  # noqa: E402
from src.detectors.fatigue_features import FEATURE_COLUMNS  # noqa: E402
from src.detectors.window_stats import EAR_CLOSED, FPS, MIN_RUN, window_features  # noqa: E402

warnings.filterwarnings("ignore")
C = {n: i for i, n in enumerate(FEATURE_COLUMNS)}
K = len(CLASSES)
DROWSY, YAWN = CLASSES.index("drowsiness"), CLASSES.index("yawning")
HIST_FRAMES = 30 * FPS
REPORT = Path(__file__).resolve().parents[1] / "reports" / "route7_compare.md"


# ---------------------------------------------------------------- 攔截：取得每個視窗的原始資料
REC = []            # 每個保留視窗一筆：(s, X_full, on_grid)
_state = {}
_orig = dict(wl=MD.window_label, wf=MD.window_label_fl3d, wfeat=MD.window_features, rm=MD.resampled_matrix)


def _wl(labels, start, end, mode="drowsiness"):
    _state.update(s=start, g=labels)
    return _orig["wl"](labels, start, end, mode=mode)


def _wf(arrays, start, end):
    _state.update(s=start, g=arrays)
    return _orig["wf"](arrays, start, end)


def _rm(raw, o, c):
    out = _orig["rm"](raw, o, c)
    _state["X"] = out[0]
    return out


def _wfeat(w, *a, **k):
    REC.append((_state["s"], _state["X"], _state["g"]))
    return _orig["wfeat"](w, *a, **k)


def build():
    MD.window_label, MD.window_label_fl3d, MD.window_features, MD.resampled_matrix = _wl, _wf, _wfeat, _rm
    try:
        X, y, g, meta = MD.build_windows(["dmd", "nitymed_fl3d"], classes=tuple(CLASSES))
    finally:
        MD.window_label, MD.window_label_fl3d = _orig["wl"], _orig["wf"]
        MD.window_features, MD.resampled_matrix = _orig["wfeat"], _orig["rm"]
    assert len(REC) == len(y), (len(REC), len(y))
    return X, np.array([CLASSES.index(c) for c in y]), g, np.array(meta["dataset"]), np.array(meta["file"])


# ---------------------------------------------------------------- 新特徵
def ear_of(w):
    ear = (w[:, C["left_ear_norm"]] + w[:, C["right_ear_norm"]]) / 2
    return ear, w[:, C["eye_available"]] == 1


def velocity_feats(w):
    """ear_n 一階差分的 min（最快閉）、max（最快睜）、|差分|平均、平均閉合時間（秒）。只用相鄰兩幀都有效的差分。
    閉合時間＝每次閉眼事件（ear_n<門檻連續>=MIN_RUN 幀）從事件起點往回數、ear_n 仍 <1.0 的幀數（1.0→<門檻 所花幀數）。"""
    ear, ok = ear_of(w)
    d = np.diff(ear)
    dv = d[ok[1:] & ok[:-1]]
    if len(dv) == 0:
        return np.zeros(4)
    closed = (ear < EAR_CLOSED) & ok
    times, i, n = [], 0, len(closed)
    while i < n:
        if closed[i]:
            j = i
            while j < n and closed[j]:
                j += 1
            if j - i >= MIN_RUN:
                b, cnt = i - 1, 0
                while b >= 0 and ok[b] and ear[b] < 1.0:
                    cnt += 1
                    b -= 1
                times.append((cnt + 1) / FPS)   # +1：含跨過門檻的那一幀
            i = j
        else:
            i += 1
    return np.array([dv.min(), dv.max(), np.abs(dv).mean(), float(np.mean(times)) if times else 0.0])


def multiscale_feats(Xfull, s):
    """該視窗結束點往前最多 30 秒（不含前 65 幀暖機）：PERCLOS、閉眼事件數、ear_n 均值。"""
    e = s + 90
    h = window_features(Xfull[max(SKIP_FRAMES, e - HIST_FRAMES):e])
    n = min(HIST_FRAMES, e - SKIP_FRAMES)
    return np.array([h[0], h[1] * n / FPS / 60.0, h[4]])


# ---------------------------------------------------------------- 模型／評估
def oof_proba(X, y, groups, datasets, folds=5):
    """分組 CV 的out-of-fold 機率（同 grouped_cv：GroupKFold(5)＋compute_sample_weights＋fit_lr）。
    folds=None → 留一組（LOSO）。回 (N,K)。"""
    P = np.zeros((len(y), K))
    if folds is None:
        splits = [(np.flatnonzero(groups != g), np.flatnonzero(groups == g)) for g in sorted(set(groups))]
    else:
        splits = GroupKFold(n_splits=min(folds, len(set(groups)))).split(X, y, groups)
    for tr, te in splits:
        w = compute_sample_weights(y[tr], datasets[tr], K)
        sc, clf = fit_lr(X[tr], y[tr], w)
        P[np.ix_(te, clf.classes_)] = clf.predict_proba(sc.transform(X[te]))
    return P


def smooth(P, files, k):
    """依影片時間順序的因果移動平均（過去 k 個視窗含當前）。視窗在 build_windows 中本來就依時間排。"""
    if k <= 1:
        return P
    out = P.copy()
    for f in set(files):
        idx = np.flatnonzero(files == f)
        c = np.cumsum(np.vstack([np.zeros(P.shape[1]), P[idx]]), 0)
        for j in range(len(idx)):
            lo = max(0, j - k + 1)
            out[idx[j]] = (c[j + 1] - c[lo]) / (j + 1 - lo)
    return out


def scores(P, y, groups=None):
    pred = P.argmax(1)
    present = sorted(set(y.tolist()))
    r = {"bacc": float(balanced_accuracy_score(y, np.where(np.isin(pred, present), pred, -1)))}
    for nm, c in (("auc_drowsy", DROWSY), ("auc_yawn", YAWN)):
        b = (y == c).astype(int)
        r[nm] = float(roc_auc_score(b, P[:, c])) if 0 < b.sum() < len(b) else float("nan")
    return r


# ---------------------------------------------------------------- 事件級
def runs(mask):
    """回傳 [(起, 止(不含))]。"""
    out, i, n = [], 0, len(mask)
    while i < n:
        if mask[i]:
            j = i
            while j < n and mask[j]:
                j += 1
            out.append((i, j))
            i = j
        else:
            i += 1
    return out


def frame_masks(g):
    """on_grid 標籤 -> (閉眼幀, 哈欠幀, 清醒可用幀)。DMD：labels 字典；FL3D：alert／microsleep／yawning／labeled 陣列。"""
    if "microsleep" in g:
        return g["microsleep"] > 0, g["yawning"] > 0, g["alert"] > 0
    close = g.get("eyes_state/close")
    n = len(close) if close is not None else len(next(iter(g.values())))
    close = (close > 0) if close is not None else np.zeros(n, bool)
    yawn = np.zeros(n, bool)
    for k, v in g.items():
        if k.startswith("yawning/"):
            yawn |= v > 0
    return close, yawn, np.ones(n, bool)


def event_eval(P, files, thresholds):
    """回 {門檻: {...}}。事件＝連續>=15幀閉眼（哈欠同）；命中＝事件結束前3秒內任一視窗（窗末在 [end-90, end]）P>=thr。
    清醒段＝連續>=300幀（10秒）無閉眼／哈欠幀（FL3D 另須標為 alert）；無誤報＝段內完整視窗的 P(睏) 全 < thr。
    沒有任何可用視窗（被可信度濾掉）的事件／清醒段不計。"""
    by_file = {}
    for i, f in enumerate(files):
        by_file.setdefault(f, []).append(i)
    ev = {"drowsy": [], "yawn": [], "alert": []}     # 每項 = 該事件窗口的機率最大值（命中判定用 max>=thr）
    for f, idx in by_file.items():
        s0, _, g = REC[idx[0]]
        close, yawn, alert_ok = frame_masks(g)
        starts = np.array([REC[i][0] for i in idx])
        ends = starts + 90
        for kind, mask, col in (("drowsy", close, DROWSY), ("yawn", yawn, YAWN)):
            for a, b in runs(mask):
                if b - a < 15:
                    continue
                sel = (ends >= b - 90) & (ends <= b)
                if sel.any():
                    ev[kind].append(P[np.array(idx)[sel], col].max())
        quiet = alert_ok & ~close & ~yawn
        for a, b in runs(quiet):
            if b - a < 300:
                continue
            sel = (starts >= a) & (ends <= b)
            if sel.any():
                ev["alert"].append(P[np.array(idx)[sel], DROWSY].max())
    res = {}
    for t in thresholds:
        r = {}
        for kind in ("drowsy", "yawn"):
            v = np.array(ev[kind])
            r[kind + "_hit"] = float((v >= t).mean()) if len(v) else float("nan")
            r["n_" + kind] = len(v)
        v = np.array(ev["alert"])
        r["alert_clean"] = float((v < t).mean()) if len(v) else float("nan")
        r["n_alert"] = len(v)
        res[round(t, 2)] = r
    return res


# ---------------------------------------------------------------- 主流程
def main():
    print("建立視窗…", flush=True)
    X10, y, groups, datasets, files = build()
    print("視窗", len(y), {d: int((datasets == d).sum()) for d in sorted(set(datasets))}, "類別", np.bincount(y, minlength=K).tolist(), flush=True)
    vel = np.array([velocity_feats(Xf[s:s + 90]) for s, Xf, _ in REC])
    ms = np.array([multiscale_feats(Xf, s) for s, Xf, _ in REC])
    feats = {"baseline": X10, "velocity": np.hstack([X10, vel]), "multiscale": np.hstack([X10, ms]),
             "combined": np.hstack([X10, vel, ms])}
    dm = datasets == "dmd"
    out = {}   # (評估集, 方法) -> (scores, P, 對應 files)
    # 基準一致性檢查：與 train_stats_lr.grouped_cv 的 balanced acc 對照
    chk = grouped_cv(X10, y, groups, datasets, fit_lr, K)["all"]["balanced_acc"]
    P_cv, P_loso = {}, {}
    for nm, Xf in feats.items():
        P_cv[nm] = oof_proba(Xf, y, groups, datasets)
        P_loso[nm] = oof_proba(Xf[dm], y[dm], groups[dm], datasets[dm], folds=None)
        print("done", nm, flush=True)
    rows = []   # (標籤, 特徵集, 平滑k)
    for lab, fs, k in (("基線 10 維", "baseline", 1), ("平滑 k=3", "baseline", 3), ("平滑 k=5", "baseline", 5),
                       ("眼皮速度 14 維", "velocity", 1), ("多尺度 13 維", "multiscale", 1),
                       ("組合 17 維＋平滑 k=3", "combined", 3), ("組合 17 維＋平滑 k=5", "combined", 5)):
        sm = scores(smooth(P_cv[fs], files, k), y)
        sd = scores(smooth(P_loso[fs], files[dm], k), y[dm])
        rows.append((lab, fs, k, sm, sd))
    # 每人（DMD LOSO）
    people = sorted(set(groups[dm]))
    def per_person(P):
        return {p: float((P[groups[dm] == p].argmax(1) == y[dm][groups[dm] == p]).mean()) for p in people}
    pp_base, pp_comb = per_person(P_loso["baseline"]), per_person(smooth(P_loso["combined"], files[dm], 3))
    # 事件級
    ths = [0.3, 0.4, 0.5, 0.6, 0.7]
    ev_base = event_eval(P_cv["baseline"], files, ths)
    ev_comb = event_eval(smooth(P_cv["combined"], files, 3), files, ths)
    ev_smooth = event_eval(smooth(P_cv["baseline"], files, 3), files, ths)

    # ---------------- 報告
    L = ["# 路七對照實驗（平滑／眼皮速度／多時間尺度／事件級）", "",
         f"資料：dmd＋nitymed_fl3d（乾淨標籤），視窗 {len(y)}（{ {d: int((datasets == d).sum()) for d in sorted(set(datasets))} }），"
         f"類別視窗數 { {CLASSES[i]: int((y == i).sum()) for i in range(K) if (y == i).any()} }。",
         f"合併集＝GroupKFold(5)（同 train_stats_lr，樣本權重 √資料集），out-of-fold 機率；DMD LOSO＝只用 DMD、留一受試者（{len(people)} 人）。",
         f"一致性檢查：本腳本基線 bacc 與 `grouped_cv` 直接算的 {chk:.3f} 對照（下表基線合併集應相同）。",
         "平滑＝依影片時間順序的因果移動平均（過去 k 個視窗含當前）再 argmax；AUC＝one-vs-rest 的機率排序（平滑後機率）。", "",
         "## 1. 對照表", "",
         "| 方法 | 合併集 bacc | 合併集 AUC睏 | 合併集 AUC哈欠 | DMD LOSO bacc | DMD LOSO AUC睏 | DMD LOSO AUC哈欠 |", "|---|---|---|---|---|---|---|"]
    for lab, fs, k, sm, sd in rows:
        L.append(f"| {lab} | {sm['bacc']:.3f} | {sm['auc_drowsy']:.3f} | {sm['auc_yawn']:.3f} | {sd['bacc']:.3f} | {sd['auc_drowsy']:.3f} | {sd['auc_yawn']:.3f} |")
    L += ["", "## 2. DMD LOSO 每人準確率（基線 vs 組合＋平滑 k=3）", "", "| 受試者 | 基線 | 組合 |", "|---|---|---|"]
    for p in people:
        L.append(f"| {p} | {pp_base[p]:.3f} | {pp_comb[p]:.3f} |")
    L += ["", "## 3. 事件級評估（合併集 out-of-fold 機率）", "",
          "事件＝連續 ≥15 幀閉眼（DMD eyes_state/close／FL3D microsleep）；命中＝事件結束前 3 秒內任一視窗 P(睏)≥門檻。"
          "哈欠事件同理用 P(哈欠)。清醒段＝連續 ≥10 秒無閉眼／哈欠幀（FL3D 另須標 alert）；無誤報＝段內完整視窗 P(睏) 全 < 門檻。"
          "（無可用視窗的事件不計。）", ""]
    for nm, ev in (("基線", ev_base), ("基線＋平滑 k=3", ev_smooth), ("組合＋平滑 k=3", ev_comb)):
        n = ev[0.5]
        L += [f"### {nm}（事件數：睏 {n['n_drowsy']}、哈欠 {n['n_yawn']}、清醒段 {n['n_alert']}）", "",
              "| 門檻 | 閉眼事件命中率 | 哈欠事件命中率 | 清醒段無誤報率 |", "|---|---|---|---|"]
        for t in ths:
            r = ev[t]
            L.append(f"| {t:.1f} | {r['drowsy_hit']:.3f} | {r['yawn_hit']:.3f} | {r['alert_clean']:.3f} |")
        L.append("")
    L += ["## 4. 結論與建議（2026-10-03 跑出的數字；重跑後數字會變，結論需重讀）", "",
          "- 全部差異都小（bacc 多在 ±0.01 內，DMD 只有 13 人），沒有任何一項是大幅改善；不必為此大改上車程式。",
          "- 平滑：因果移動平均在合併集上 bacc 反而下降（k=3 -0.011、k=5 -0.031），DMD LOSO 持平（+0.006）；AUC 幾乎不變。"
          "原因：視窗標籤本身就是短事件（閉眼 0.5 秒即算睏），平均會把短事件抹平。"
          "事件級上平滑同門檻命中率更低（0.5 時 0.761 -> 0.686），清醒段無誤報率也沒變好，不建議為提升準確率接進上車；"
          "若要用只當「警報去抖動」（連續 N 次才響）而不是改機率。",
          "- 眼皮速度 4 維：合併集 bacc +0.007、AUC睏 +0.004；DMD LOSO 幾乎持平。增益在雜訊範圍，成本低（只多 4 個數字）但需要改 window_stats 與模型格式，可選。",
          "- 多時間尺度 3 維：AUC哈欠 +0.008，其餘持平，不值得（需上車保存 30 秒歷史）。",
          "- 組合：AUC睏／AUC哈欠 合併集略升（0.913／0.882 vs 0.912／0.868），bacc 因平滑而降。事件級在高門檻（0.6-0.7）清醒段無誤報率最好"
          "（0.6：0.803 vs 基線 0.742；0.7：0.848 vs 0.803），代價是命中率略低（0.6：0.656 vs 0.701）。",
          "- 建議：唯一值得考慮的是「眼皮速度 4 維」（便宜、方向正確），其餘（平滑改機率、30 秒尺度）不接。"
          "事件級指標本身建議納入簡報：基線門檻 0.5 時閉眼事件命中率 76%、清醒段無誤報率 67%，且門檻可在命中率與誤報率之間調。",
          "- 注意：對齊檢查失敗的 FL3D 影片 P1043106_720 被 build_windows 跳過（與基線相同）；清醒段只有 66 段，誤報率估計區間很寬。", ""]
    REPORT.write_text("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
