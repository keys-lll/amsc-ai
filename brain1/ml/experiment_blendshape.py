"""路六A（2026-10-03新增）：MediaPipe blendshape 眨眼係數當閉眼量測的驗證實驗（不影響上車契約）。

比喻：DMD 有三位受試者，關鍵點算出的 EAR（眼睛開合比）在標註閉眼時幾乎沒變——像「尺」量不到；
blendshape 的 eyeBlinkLeft／Right 是另一個網路頭直接估的「眼皮閉合度」，像換一支「卡尺」。
本實驗看：換卡尺（只用 blink）或兩支一起用，留一人交叉驗證（LOSO）會不會更準、那 3 人有沒有被救回來。

規則與 multi_dataset 完全一致：重取樣 30 fps -> 跳前 65 幀 -> 90 幀視窗／stride 8 -> 濾掉不可信視窗 -> 標籤同 dmd_annotations／fl3d_annotations。
唯一差別：EAR 相關 6 個統計量另有 blink 版（closure = max(blink_left, blink_right)，>0.5 視為閉眼）。
三組對照使用「完全相同的視窗」，差異只來自特徵。
用法：.venv/bin/python -m ml.experiment_blendshape [--out ml/reports/blendshape_experiment.md]
"""
import argparse
import glob
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

import ml.multi_dataset as MD
from ml.dmd_annotations import load_frame_labels, window_label
from ml.fl3d_annotations import frame_label_arrays, load_fl3d_frame_labels, window_label_fl3d
from ml.train_stats_lr import resampled_matrix
from src.detectors.fatigue_features import FEATURE_COLUMNS, WINDOW_FRAMES
from src.detectors.window_stats import FEATURE_NAMES, FPS, MIN_RUN, _runs, window_features

BLINK_CLOSED = 0.5   # blink 係數 > 0.5 視為閉眼（模型輸出已是 0~1 的閉合度，不另做個人基準；這是第一版假設）
BLINK_FEATURE_NAMES = ["perclos_b", "closure_per_min_b", "mean_closure_s_b", "max_closure_s_b", "blink_mean", "blink_std"]
CLASSES = ("normal", "drowsiness", "yawning")
DATA = Path(__file__).parent / "data"
DMD_ANN = Path.home() / "Downloads" / "staged" / "dmd"
BAD3 = ("gB-10", "gF-23", "gZ-33")   # EAR 量不到閉眼的三位受試者


def blink_window_features(blink: np.ndarray, eye_ok: np.ndarray, fps: float = FPS) -> np.ndarray:
    """blink: (幀數,) 閉合度；eye_ok: (幀數,) 0/1 旗標。回 6 維，順序同 BLINK_FEATURE_NAMES，
    定義與 window_stats.window_features 的前 6 個 EAR 統計量一一對應（旗標 0 的幀不算、會切斷 run）。"""
    blink = np.asarray(blink, float)
    # 2026-10-03修正（路六A fix1）：旗標=1 但 blink 是 NaN（沒有 blendshape 輸出）＝未知，不算睜眼也不算閉眼，整幀排除
    ok = (np.asarray(eye_ok) == 1) & np.isfinite(blink)
    closed = (np.nan_to_num(blink, nan=0.0) > BLINK_CLOSED) & ok
    runs = [r for r in _runs(closed) if r >= MIN_RUN]
    n_eye = max(int(ok.sum()), 1)
    v = blink[ok]
    return np.array([
        float(closed.sum()) / n_eye,
        len(runs) / (len(blink) / fps / 60.0),
        float(np.mean(runs)) / fps if runs else 0.0,
        float(max(runs)) / fps if runs else 0.0,
        float(v.mean()) if len(v) else 0.0,
        float(v.std()) if len(v) > 1 else 0.0,
    ])


def closed_vs_open_median(signal, closed_mask, ok_mask):
    """標註閉眼幀 vs 其餘睜眼幀（都只看旗標可信的幀）的訊號中位數；任一邊沒幀回 NaN。"""
    signal, closed_mask, ok_mask = np.asarray(signal, float), np.asarray(closed_mask, bool), np.asarray(ok_mask, bool)
    c, o = signal[closed_mask & ok_mask], signal[~closed_mask & ok_mask]
    return (float(np.median(c)) if len(c) else float("nan"), float(np.median(o)) if len(o) else float("nan"))


class Acc:
    def __init__(self):
        self.Xe, self.Xb, self.y, self.g, self.ds, self.diag, self.skipped = [], [], [], [], [], [], []


def _windows_both(raw, ref, label_fn):
    """2026-10-03修正（路六A fix1）：直接呼叫 multi_dataset._windows 取 EAR 版視窗與標籤，不再自己重寫切窗。
    為什麼：multi_dataset 的規則（跳幀、可信視窗濾除）若被別人改了，這裡自動跟著變，A/B/C 三組才永遠是同一批視窗。
    做法：_windows 對「通過可信度檢查」的視窗依序呼叫 label_fn；我們在 label_fn 裡偷記每個視窗的起點 s，
    標籤不是 None 的才會被 _windows 收進結果，所以用同樣條件對齊挑出 s，再去算 blink 版統計量。
    回 (EAR 版 list、blink 版 list、標籤 list)。"""
    starts = []

    def tap(s, e, w):
        lab = label_fn(s, e, w)
        starts.append((s, lab))
        return lab

    feats, labs, _ = MD._windows(raw, ref, tap)
    _, grid = resampled_matrix(raw, *ref)
    # 不 nan_to_num：NaN 代表「沒有 blendshape 輸出」，要保持未知，交給 blink_window_features 排除
    b = np.interp(grid, raw["t"], np.maximum(raw["blink_left"], raw["blink_right"]))
    X, _g = resampled_matrix(raw, *ref)
    eye_col = FEATURE_COLUMNS.index("eye_available")   # 2026-10-03修正：不寫死 6，欄位順序變了才不會默默錯位
    fb = []
    for s, lab in starts:
        if lab is None:
            continue
        fb.append(blink_window_features(b[s:s + WINDOW_FRAMES], X[s:s + WINDOW_FRAMES, eye_col]))
    return list(feats), fb, labs


def load_dmd(root: Path, acc: Acc):
    for pdir in sorted(d for d in Path(root).iterdir() if d.is_dir()):
        for c in sorted(pdir.glob("*.csv")):
            stem = c.stem[len("normal_"):] if c.stem.startswith("normal_") else c.stem
            ann = DMD_ANN / pdir.name / f"{stem}.json"
            try:
                raw = MD.load_raw(c)
                ref = MD._reference(raw, pdir.name)
                labels = load_frame_labels(ann, raw["_n_frames"])
            except (MD._Skip, OSError, KeyError, ValueError, json.JSONDecodeError) as e:
                acc.skipped.append((str(c), str(e)))
                continue
            # 閉眼 vs 睜眼診斷（原始幀、不重取樣）：blink 與 EAR（除以睜眼基準）的中位數
            closed = labels["eyes_state/close"][raw["_frame_idx"]] == 1 if "eyes_state/close" in labels else np.zeros(len(raw["t"]), bool)
            ok = raw["eye_available"] == 1
            ear = (raw["left_ear"] + raw["right_ear"]) / 2 / ref[0]
            blink = np.maximum(raw["blink_left"], raw["blink_right"])
            ok_b = ok & np.isfinite(blink)
            acc.diag.append({"subject": pdir.name, "n_closed": int((closed & ok).sum()),
                             "blink": closed_vs_open_median(blink, closed, ok_b), "ear": closed_vs_open_median(ear, closed, ok)})
            _, grid = resampled_matrix(raw, *ref)
            src = np.clip(np.rint(np.interp(grid, raw["t"], raw["_frame_idx"])).astype(int), 0, raw["_n_frames"] - 1)
            on_grid = {k: v[src] for k, v in labels.items()}
            fe, fb, labs = _windows_both(raw, ref, lambda s, e, w, og=on_grid: (lambda l: l if l in CLASSES else None)(window_label(og, s, e)))
            _add(acc, fe, fb, labs, f"dmd:{pdir.name}", "dmd")


def load_fl3d(root: Path, ann_path: Path, acc: Acc):
    videos = load_fl3d_frame_labels(ann_path)
    for video in sorted(videos):
        csvs = sorted((Path(root) / f"n_{video}").glob("*.csv"))
        if not csvs:
            continue
        try:
            raw = MD.load_raw(csvs[0])
            ref = MD._reference(raw, video)
        except MD._Skip as e:
            acc.skipped.append((str(csvs[0]), str(e)))
            continue
        states = videos[video]
        if max(states) > raw["_n_frames"] + MD.FL3D_MAX_FRAME_OVERRUN:
            acc.skipped.append((video, "frame mismatch"))
            continue
        arrays = frame_label_arrays(states, raw["_n_frames"])
        status, ratio = MD.fl3d_alignment_check(raw, arrays)
        # fix round 3（與 C2 一致）：EAR／MAR 比值只記錄、不自動跳過（量測盲點會讓它誤判難樣本）
        if status == "fail":
            acc.skipped.append((video, f"（僅記錄，仍納入）EAR／MAR 對齊比值未過 ratio={ratio:.3f}"))
        _, grid = resampled_matrix(raw, *ref)
        src = np.clip(np.rint(np.interp(grid, raw["t"], raw["_frame_idx"])).astype(int), 0, raw["_n_frames"] - 1)
        on_grid = {k: v[src] for k, v in arrays.items()}
        fe, fb, labs = _windows_both(raw, ref, lambda s, e, w, og=on_grid: (lambda l: l if l in CLASSES else None)(window_label_fl3d(og, s, e)))
        _add(acc, fe, fb, labs, f"fl3d:{video}", "fl3d")


def _add(acc, fe, fb, labs, group, ds):
    if not labs:
        return
    acc.Xe.append(np.array(fe)); acc.Xb.append(np.array(fb)); acc.y += labs; acc.g += [group] * len(labs); acc.ds += [ds] * len(labs)


def loso(X, yi, groups, n_classes):
    """留一組（人／影片）CV：標準化＋平衡類別權重的邏輯迴歸（與 dmd_exp3 同）。回逐視窗機率 (N, n_classes)。"""
    proba = np.zeros((len(yi), n_classes))
    for s in sorted(set(groups)):
        te = groups == s
        sc = StandardScaler().fit(X[~te])
        clf = LogisticRegression(max_iter=3000, class_weight="balanced").fit(sc.transform(X[~te]), yi[~te])
        full = np.zeros((te.sum(), n_classes)); full[:, clf.classes_] = clf.predict_proba(sc.transform(X[te]))
        proba[te] = full
    return proba


def evaluate(X_by_cfg: dict, y, groups, keep=None):
    keep = np.ones(len(y), bool) if keep is None else keep
    present = [c for c in CLASSES if (y[keep] == c).any()]
    yk, gk = np.array([present.index(c) for c in y[keep]]), groups[keep]
    out = {"present": present, "n": int(keep.sum()), "counts": {c: int((y[keep] == c).sum()) for c in present}, "cfg": {}}
    for name, X in X_by_cfg.items():
        p = loso(X[keep], yk, gk, len(present)); pred = p.argmax(1)
        aucs = {c: float(roc_auc_score((yk == i).astype(int), p[:, i])) for i, c in enumerate(present) if 0 < (yk == i).sum() < len(yk)}
        per = {g: float((pred[gk == g] == yk[gk == g]).mean()) for g in sorted(set(gk))}
        rec = {}                                                      # 每人 drowsiness 召回率（該人有 drowsiness 視窗才算）
        if "drowsiness" in present:
            d = present.index("drowsiness")
            for g in sorted(set(gk)):
                m = (gk == g) & (yk == d)
                if m.any():
                    rec[g] = float((pred[m] == d).mean())
        out["cfg"][name] = {"bacc": float(balanced_accuracy_score(yk, pred)), "auc": aucs, "per": per, "drowsy_recall": rec}
    return out


def fmt(res, title, focus=()):
    L = [f"### {title}", f"視窗 {res['n']}，類別 {res['counts']}", "",
         "| 設定 | balanced acc | " + " | ".join(f"AUC {c}" for c in res["present"]) + " |", "|---|---|" + "---|" * len(res["present"])]
    for name, r in res["cfg"].items():
        L.append(f"| {name} | {r['bacc']:.3f} | " + " | ".join(f"{r['auc'].get(c, float('nan')):.3f}" for c in res["present"]) + " |")
    groups = sorted(next(iter(res["cfg"].values()))["per"])
    L += ["", "每人準確率（括號內＝該人 drowsiness 召回率）：", "", "| 受試者 | " + " | ".join(res["cfg"]) + " |", "|---|" + "---|" * len(res["cfg"])]
    for g in groups:
        mark = " **(問題人)**" if any(g.endswith(s) for s in focus) else ""
        cells = []
        for r in res["cfg"].values():
            rc = r["drowsy_recall"].get(g)
            cells.append(f"{r['per'][g]:.2f}" + (f" ({rc:.2f})" if rc is not None else ""))
        L.append(f"| {g}{mark} | " + " | ".join(cells) + " |")
    return L + [""]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dmd", default=str(DATA / "features_dmd_bs"))
    ap.add_argument("--fl3d", default=str(DATA / "features_nitymed_bs"))
    ap.add_argument("--out", default=str(Path(__file__).parent / "reports" / "blendshape_experiment.md"))
    ap.add_argument("--no-fl3d", action="store_true")
    a = ap.parse_args()
    acc = Acc()
    load_dmd(Path(a.dmd), acc)
    n_dmd = len(acc.y)
    fl3d_done = len(glob.glob(str(Path(a.fl3d) / "*" / "*.json")))
    use_fl3d = (not a.no_fl3d) and fl3d_done >= 44 and Path(a.fl3d).is_dir()
    if use_fl3d:
        load_fl3d(Path(a.fl3d), MD.DEFAULT_FL3D_ANNOTATIONS, acc)
    Xe, Xb = np.vstack(acc.Xe), np.vstack(acc.Xb)
    y, g, ds = np.array(acc.y), np.array(acc.g), np.array(acc.ds)
    cfgs = {"A 原 EAR（10 維）": Xe, "B 只用 blink（EAR 6 項換成 blink 6 項，10 維）": np.hstack([Xb, Xe[:, 6:]]),
            "C EAR＋blink（16 維）": np.hstack([Xe, Xb])}
    L = ["# 路六A：blendshape 眨眼係數驗證實驗", "",
         "（由 `ml/experiment_blendshape.py` 產生；LOSO＝留一人／留一支影片；標準化＋平衡權重邏輯迴歸；A／B／C 使用完全相同的視窗。）", "",
         f"DMD 視窗 {n_dmd}（{len(set(g[ds == 'dmd']))} 人）；FL3D 視窗 {int((ds == 'fl3d').sum())}"
         + ("" if use_fl3d else f"（FL3D 抽特徵未完成：{fl3d_done}/44，未納入）"), "",
         f"blink 閉眼門檻：closure=max(左,右) > {BLINK_CLOSED}；C 組是 10 + 6 = 16 維（交辦單寫 15 維，6 個 blink 統計量對應 6 個 EAR 統計量，故為 16）。", ""]
    L += ["## 1. 標註閉眼 vs 睜眼的中位數（DMD，旗標可信幀）", "",
          "| 受試者 | 閉眼幀 | blink 閉眼 | blink 睜眼 | EAR/基準 閉眼 | EAR/基準 睜眼 | EAR 閉眼/睜眼 |", "|---|---|---|---|---|---|---|"]
    for d in acc.diag:
        (bc, bo), (ec, eo) = d["blink"], d["ear"]
        L.append(f"| {d['subject']}{' **(問題人)**' if d['subject'] in BAD3 else ''} | {d['n_closed']} | {bc:.3f} | {bo:.3f} | {ec:.3f} | {eo:.3f} | {ec / eo:.2f} |")
    L.append("")
    dm = ds == "dmd"
    L += ["## 2. DMD 留一人 CV", ""] + fmt(evaluate(cfgs, y, g, dm), "DMD 全部受試者", BAD3)
    ok_subj = ~np.isin(g, [f"dmd:{s}" for s in BAD3])
    L += fmt(evaluate(cfgs, y, g, dm & ok_subj), "DMD 排除三位問題人（對照 dmd_exp3 的做法）", BAD3)
    if use_fl3d:
        L += ["## 3. 合併子集（DMD＋FL3D，FL3D 以影片為組）", ""]
        L += fmt(evaluate(cfgs, y, g), "DMD 全部＋FL3D", BAD3)
        L += fmt(evaluate(cfgs, y, g, ok_subj), "DMD 排除三位問題人＋FL3D", BAD3)
        L += fmt(evaluate(cfgs, y, g, ds == "fl3d"), "只看 FL3D（影片為組）", BAD3)
    if acc.skipped:
        L += ["## 跳過", ""] + [f"- {w}: {r}" for w, r in acc.skipped] + [""]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
