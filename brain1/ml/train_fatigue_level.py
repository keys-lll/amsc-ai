"""疲勞程度層（KSS 等級）離線訓練與評估。只做離線評估，不接上車程式。

用法：.venv/bin/python -m ml.train_fatigue_level --data ml/data/features_uta_kss
比喻：像控制裡「用歷史資料辨識模型，再用沒看過的受試者驗證」——GroupKFold 保證同一個人不會同時當教材與考卷。
三種校正模式並列：cross（主）、own60s（防 cross 的錄影段尺度混淆）、own2s（參考）。
"""

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from ml import fatigue_level_features as F
from ml.fatigue_level_features import (
    FEATURE_NAMES, LABEL_TO_LEVEL, LEVEL_NAMES, VIDEO_STEMS, compute_reference, load_video, video_windows,
)

MIN_SUBJECTS_DEFAULT = 10
BOOT_N, BOOT_SEED = 1000, 0
CALIB_MODES = ("cross", "own60s", "own2s")
GATE_MODES = ("cross", "own60s")     # 停損：這兩個模式「都」通過才算通過；own2s 只當參考
METRIC_KEYS = ("win_bacc", "vid_bacc", "auc", "spearman", "subj_frac")
HIGH_FPS = 32.5                       # 超過此 fps，固定丟 65 幀不到 2 秒，own2s 的校正期尚未結束
BIAS_SD_WARN = 0.05


def level_index(proba: np.ndarray) -> np.ndarray:
    """疲勞程度指數＝round(100×(0.5×P(有點累)+P(很睏)))，0~100。"""
    return np.round(100 * (0.5 * proba[:, 1] + proba[:, 2]))


def load_dataset(data: Path, mode: str):
    """讀所有受試者。回 (windows 清單, info)。
    windows：每筆 {subject, video(受試者/stem), level, feats}。
    排除規則（都記錄在 info['excluded']）：sidecar label 與檔名 stem 不一致的影片（M7）；
    cross：沒有 kss0 或 kss0 基準算不出的受試者整個排除；own60s：自己前 60 秒基準算不出的影片排除。"""
    wins = []
    info = {"excluded": {}, "dropped": [], "sha": {}, "fps": {}, "own_ref": {}}
    for sdir in sorted(p for p in Path(data).iterdir() if p.is_dir()):
        subj = sdir.name
        vids = {}
        for stem in VIDEO_STEMS:
            c = sdir / f"{stem}.csv"
            if not (c.exists() and c.with_suffix(".json").exists()):
                continue
            try:
                raw = load_video(c)
            except Exception as e:  # 壞檔不要讓整支程式倒掉，記下來
                info["excluded"][f"{subj}/kss{stem}"] = f"讀檔失敗：{e}"
                continue
            lab = raw["_meta"].get("label")
            if lab != f"kss{stem}":   # 依「同 stem 配對」原則：不一致就不信任這支
                info["excluded"][f"{subj}/kss{stem}"] = f"sidecar label（{lab}）與檔名 stem 不一致"
                continue
            vids[stem] = raw
            info["fps"][f"{subj}/kss{stem}"] = float(raw["_meta"]["source_fps"])
            try:   # 診斷用：每支影片自己的基準（C1 診斷表）
                info["own_ref"][f"{subj}/kss{stem}"] = compute_reference(raw, float(raw["_meta"]["source_fps"]))
            except ValueError:
                pass
        if not vids:
            info["excluded"].setdefault(subj, "沒有可用的 CSV＋json")
            continue
        cross_ref = None
        if mode == "cross":
            if "0" not in vids:
                info["excluded"][subj] = "沒有 kss0（清醒）影片，cross 校正不可行"
                continue
            try:
                cross_ref = compute_reference(vids["0"], float(vids["0"]["_meta"]["source_fps"]))
            except ValueError as e:
                info["excluded"][subj] = f"kss0 基準算不出：{e}"
                continue
        for stem, raw in vids.items():
            if mode == "cross":
                ref, excl = cross_ref, (stem == "0")      # kss0 的基準段自己校正自己，不評分
            elif mode == "own60s":
                ref, excl = info["own_ref"].get(f"{subj}/kss{stem}"), True
                if ref is None:
                    info["excluded"][f"{subj}/kss{stem}"] = "own60s：自己前 60 秒可信幀不足，基準算不出"
                    continue
            else:
                ref, excl = None, False
            feats, total, dropped, nref = video_windows(raw, mode, ref, exclude_ref_segment=excl)
            info["dropped"].append((subj, stem, total, dropped, nref))
            info["sha"][f"{subj}/kss{stem}"] = raw["_meta"].get("video_sha256", "")
            for f in feats:
                wins.append({"subject": subj, "video": f"{subj}/kss{stem}", "level": LABEL_TO_LEVEL[f"kss{stem}"], "feats": f})
    return wins, info


def to_xy(wins, names):
    X = np.array([[w["feats"][n] for n in names] for w in wins], float).reshape(len(wins), len(names))
    return X, np.array([w["level"] for w in wins]), np.array([w["subject"] for w in wins])


def fit_lr(X, y):
    """StandardScaler＋multinomial LogisticRegression（class_weight=balanced）。scaler 只看傳進來的訓練資料。"""
    sc = StandardScaler().fit(X)
    lr = LogisticRegression(class_weight="balanced", max_iter=2000)  # lbfgs 預設即 multinomial
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lr.fit(sc.transform(X), y)
    return sc, lr


def predict_proba3(sc, lr, X):
    """補成固定 3 欄（訓練集缺某一類時，該類機率＝0）。"""
    p = lr.predict_proba(sc.transform(X))
    out = np.zeros((len(X), 3))
    out[:, lr.classes_] = p
    return out


def group_folds(groups, k):
    """GroupKFold 切法（同一受試者只會在同一側）；不洗牌，所以模型與 baseline 的折完全相同。"""
    return list(GroupKFold(n_splits=k).split(np.zeros(len(groups)), groups=groups))


def oof_proba(X, y, groups):
    """GroupKFold 折外（out-of-fold）機率：每個視窗的機率來自沒看過該受試者的模型。"""
    k = min(5, len(set(groups)))
    P = np.full((len(y), 3), np.nan)
    if k < 2:
        return P
    for tr, te in group_folds(groups, k):
        if set(groups[tr]) & set(groups[te]):
            raise RuntimeError("同一受試者同時出現在訓練與測試")
        if len(set(y[tr])) < 2:
            continue
        sc, lr = fit_lr(X[tr], y[tr])
        P[te] = predict_proba3(sc, lr, X[te])
    return P


def _safe(fn):
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            v = fn()
        return float(v)
    except Exception:
        return float("nan")


def metrics_from_units(units):
    """units＝受試者清單，每個含 y、P、videos[(等級, 平均機率)]、m0／m10。回五個指標。"""
    y = np.concatenate([u["y"] for u in units])
    P = np.vstack([u["P"] for u in units])
    idx = level_index(P) if len(P) else np.array([])
    vl = [(l, p) for u in units for l, p in u["videos"]]
    sel = (y == 0) | (y == 2)
    sub_ok = [u["m10"] > u["m0"] for u in units if u["m0"] is not None and u["m10"] is not None]
    return {
        "win_bacc": _safe(lambda: balanced_accuracy_score(y, P.argmax(1))),
        "vid_bacc": _safe(lambda: balanced_accuracy_score([l for l, _ in vl], [int(np.argmax(p)) for _, p in vl])),
        "auc": _safe(lambda: roc_auc_score(y[sel] == 2, idx[sel])),
        "spearman": _safe(lambda: spearmanr(idx, y).statistic),
        "subj_frac": float(np.mean(sub_ok)) if sub_ok else float("nan"),
    }


def build_units(y, groups, vids, P):
    units = []
    for s in sorted(set(groups)):
        m = (groups == s) & ~np.isnan(P).any(axis=1)
        if not m.any():
            continue
        idx = level_index(P[m])
        ys = y[m]
        vlist = []
        for v in sorted(set(vids[m])):
            mv = vids[m] == v
            vlist.append((int(ys[mv][0]), P[m][mv].mean(0)))
        units.append({"y": ys, "P": P[m], "videos": vlist,
                      "m0": float(idx[ys == 0].mean()) if (ys == 0).any() else None,
                      "m10": float(idx[ys == 2].mean()) if (ys == 2).any() else None})
    return units


def _pct(a):
    return (_safe(lambda: np.nanpercentile(a, 5)), _safe(lambda: np.nanpercentile(a, 95)))


def bootstrap_pair(units_m, units_b, n=BOOT_N, seed=BOOT_SEED):
    """以「受試者」為單位重抽樣（有放回）n 次、seed 固定；模型與 baseline 用同一組抽樣（配對），
    回 {指標: (5%, 95%)} 兩份，以及視窗 3 類 balanced accuracy「模型−baseline」差值的 90% 區間。"""
    nan2 = (float("nan"), float("nan"))
    if len(units_m) < 2 or len(units_m) != len(units_b):
        return {k: nan2 for k in METRIC_KEYS}, {k: nan2 for k in METRIC_KEYS}, nan2
    rng = np.random.default_rng(seed)
    am = {k: [] for k in METRIC_KEYS}
    ab = {k: [] for k in METRIC_KEYS}
    diff = []
    for _ in range(n):
        ix = rng.integers(0, len(units_m), len(units_m))
        mm = metrics_from_units([units_m[i] for i in ix])
        mb = metrics_from_units([units_b[i] for i in ix])
        for k in METRIC_KEYS:
            am[k].append(mm[k])
            ab[k].append(mb[k])
        diff.append(mm["win_bacc"] - mb["win_bacc"])
    return {k: _pct(v) for k, v in am.items()}, {k: _pct(v) for k, v in ab.items()}, _pct(diff)


def evaluate_pair(wins, boot_n=BOOT_N):
    """同一批視窗、同一組折：模型（全部特徵）與 baseline（只 PERCLOS）並列評估。"""
    vids = np.array([w["video"] for w in wins])
    out = {}
    units = {}
    for tag, names in (("model", FEATURE_NAMES), ("baseline", ["perclos"])):
        X, y, g = to_xy(wins, names)
        P = oof_proba(X, y, g)
        units[tag] = build_units(y, g, vids, P)
        out[tag] = {"metrics": metrics_from_units(units[tag]) if units[tag] else {}, "n_units": len(units[tag])}
    cm, cb, cd = bootstrap_pair(units["model"], units["baseline"], boot_n)
    out["model"]["ci"], out["baseline"]["ci"], out["diff_ci"] = cm, cb, cd
    return out


def stop_loss(results, smoke):
    """停損判定。每個閘門模式（cross、own60s）三條件各自判定；整體＝兩模式六條「都」通過。
    smoke（人數不足）→ 不判定。NaN 一律不通過。回 {mode: [(條件, 實測字串, 通過bool)], 'overall': 'pass'|'fail'|'undetermined'}。"""
    out = {}
    for mode in GATE_MODES:
        r = results[mode]
        m, b = r["model"]["metrics"], r["baseline"]["metrics"]
        d = m.get("win_bacc", float("nan")) - b.get("win_bacc", float("nan"))
        out[mode] = [
            ("kss0 vs kss10 視窗 AUC ≥ 0.75", fmt(m.get("auc")), bool(m.get("auc", float("nan")) >= 0.75)),
            ("視窗 3 類 balanced acc 比 baseline 高 ≥ 0.05",
             f"模型 {fmt(m.get('win_bacc'))} − baseline {fmt(b.get('win_bacc'))} = {fmt(d, r['diff_ci'])}", bool(d >= 0.05)),
            ("≥70% 受試者 kss10 平均指數 > kss0", fmt(m.get("subj_frac")), bool(m.get("subj_frac", float("nan")) >= 0.70)),
        ]
    ok = all(p for mode in GATE_MODES for _, _, p in out[mode])
    out["overall"] = "undetermined" if smoke else ("pass" if ok else "fail")
    return out


def fmt(v, ci=None):
    s = "n/a" if v is None or np.isnan(v) else f"{v:.3f}"
    if ci is not None and not np.isnan(ci[0]):
        s += f"（90% 區間 {ci[0]:.3f}–{ci[1]:.3f}）"
    return s


def run_all(data: Path, boot_n=BOOT_N):
    """讀資料、三模式評估。三模式限定同一群影片（M5）：取各模式都有的影片，確保並列欄是同一群人。"""
    loaded = {m: load_dataset(data, m) for m in CALIB_MODES}
    for m, (w, inf) in loaded.items():
        if not w:
            raise SystemExit(f"{m}：沒有任何可用視窗，無法評估（排除原因：{inf['excluded']}）")
    common = set.intersection(*[{w["video"] for w in loaded[m][0]} for m in CALIB_MODES])
    # 一個受試者只要有任何一支影片不在交集，其餘仍保留；但 cross 要求受試者整體有效，已由 cross 的影片集合保證
    results, infos, final = {}, {}, {}
    for m in CALIB_MODES:
        wins = [w for w in loaded[m][0] if w["video"] in common]
        infos[m], final[m] = loaded[m][1], wins
        results[m] = {"n_subjects": len({w["subject"] for w in wins}), "n_windows": len(wins), **evaluate_pair(wins, boot_n)}
    return results, infos, final


def ref_ratio_table(info, subjects):
    """C1 診斷：每人 kss5／kss10 的 EAR 80 百分位 ÷ kss0 的同一數值（各影片自己前 60 秒）。回 {5: [...], 10: [...]}。"""
    out = {"5": [], "10": []}
    for s in subjects:
        r0 = info["own_ref"].get(f"{s}/kss0")
        for k in out:
            rk = info["own_ref"].get(f"{s}/kss{k}")
            if r0 and rk:
                out[k].append(rk[0] / r0[0])
    return out


def write_report(path, results, infos, args, n_subj, smoke, final):
    sl = stop_loss(results, smoke)
    L = []
    if smoke:
        L += [f"> **人數不足（{n_subj} 人 < {args.min_subjects}），僅供煙霧測試**，數字不可當結論；停損欄不判定。", ""]
    verdict = {"pass": "通過", "fail": "不通過", "undetermined": "不判定（人數不足）"}[sl["overall"]]
    L += ["# 疲勞程度層（KSS）離線評估報告", "",
          f"資料夾：`{args.data}`；三模式同一群影片，受試者數：{n_subj}；視窗數：cross {results['cross']['n_windows']}、own60s {results['own60s']['n_windows']}、own2s {results['own2s']['n_windows']}。", "",
          f"## 停損判定：**{verdict}**（cross 與 own60s 兩模式的六條「都」通過才算通過；own2s 僅參考）", ""]
    for mode in GATE_MODES:
        L += [f"### {mode}", "", "| # | 條件 | 實測 | 判定 |", "|---|---|---|---|"]
        for i, (name, val, ok) in enumerate(sl[mode], 1):
            L.append(f"| {i} | {name} | {val} | {'不判定（人數不足）' if smoke else ('通過' if ok else '不通過')} |")
        L.append("")
    L += ["NaN／n/a（例如人數太少無法分折）一律判「不通過」。", "",
          "## 重要警語：cross 有「錄影段尺度」混淆偏差", "",
          "UTA 的 kss0／kss5／kss10 是**三段不同的錄影**（光線、鏡頭角度、坐姿可能不同）。cross 用 kss0 自己的前 60 秒當基準，"
          "所以 kss0 是「自己校正自己」，EAR_norm 恰好落在 1 附近，另兩支則帶著跨錄影段的尺度差；模型只要學會「這支是不是基準影片」就能拿高分，不需要看到疲勞。"
          "上車時基準與後續疲勞是同一段行車，沒有此偏差，所以 cross 的離線分數會偏樂觀，**不可單獨用來判定**。因此停損要求 own60s（每支影片用自己的前 60 秒當基準，沒有跨段偏差）也通過。", "",
          "監督者的零訊號重現（12 人；三等級眨眼統計完全相同，只讓各錄影段 EAR 尺度隨機差異；表中 cross 為舊版單看 cross 的結果）：",
          "", "| 錄影段尺度 sd | cross 視窗 AUC | cross 3 類 bacc（baseline） | 受試者比例 | 舊判定 |", "|---|---|---|---|---|",
          "| 0 | 0.504 | 0.306（0.350） | 0.50 | 全不通過 |", "| 0.06 | 0.693 | 0.480（0.350） | 0.917 | 第 2、3 條過 |",
          "| 0.12 | 0.822 | 0.571（0.449） | 1.00 | 三條全過（假通過） |", "| 0.20 | 0.913 | 0.684（0.412） | 1.00 | 三條全過（假通過） |", "",
          "同方法已做成測試 `tests/test_fatigue_level.py::test_null_signal_fails_gate`：零訊號、尺度 sd=0.12 時，own60s 的停損必須「不通過」（整體不通過）。", ""]
    rt = ref_ratio_table(infos["cross"], sorted({w["subject"] for w in final["cross"]}))
    L += ["### 診斷：各影片自己前 60 秒的 EAR 80 百分位 ÷ 同人 kss0", ""]
    for k in ("5", "10"):
        v = np.array(rt[k])
        if len(v):
            sd = float(v.std())
            L.append(f"- kss{k}／kss0：n={len(v)}，平均 {v.mean():.3f}，標準差 {sd:.3f}" + ("　**標準差 > 0.05，cross 結果視為被尺度偏差污染**" if sd > BIAS_SD_WARN else ""))
        else:
            L.append(f"- kss{k}／kss0：無資料")
    L.append("")
    L += ["## 結果總表", "",
          "指標定義：視窗層 3 類 balanced accuracy（win_bacc）＝折外預測視窗的 3 類召回率平均；影片層（vid_bacc）＝同一支影片視窗機率平均後 argmax 的 3 類 balanced accuracy；"
          "AUC＝只取 kss0 與 kss10 視窗，用疲勞程度指數區分 kss10 的 ROC AUC；Spearman＝指數與等級（0/1/2）的等級相關；"
          "受試者比例＝同時有 kss0 與 kss10 的受試者中，kss10 平均指數 > kss0 平均指數的比例。"
          "全部為 GroupKFold（group＝受試者，k=min(5,人數)）折外結果；括號為以受試者為單位 bootstrap 1000 次（seed 0）的 90% 區間（模型與 baseline 用同一組抽樣，差值為配對區間）。", ""]
    for mode in CALIB_MODES:
        rr = results[mode]
        L += [f"### 校正模式 {mode}{'（參考，不入停損）' if mode == 'own2s' else ''}（{rr['n_subjects']} 人、{rr['n_windows']} 視窗；折數 k={min(5, rr['n_subjects'])}）", "",
              "| 指標 | 模型（11 特徵 LR） | baseline（只 PERCLOS） |", "|---|---|---|"]
        for key, name in (("win_bacc", "視窗 3 類 balanced acc"), ("vid_bacc", "影片 3 類 balanced acc"), ("auc", "kss0 vs kss10 視窗 AUC"),
                          ("spearman", "指數與等級 Spearman"), ("subj_frac", "kss10>kss0 受試者比例")):
            mm, bb = rr["model"], rr["baseline"]
            L.append(f"| {name} | {fmt(mm['metrics'].get(key), mm['ci'].get(key))} | {fmt(bb['metrics'].get(key), bb['ci'].get(key))} |")
        d = rr["model"]["metrics"].get("win_bacc", float("nan")) - rr["baseline"]["metrics"].get("win_bacc", float("nan"))
        L += [f"| 視窗 bacc 差（模型−baseline） | {fmt(d, rr['diff_ci'])} | |", ""]
    L += ["## 校正假設與定義", "",
          "- **cross（主模式）**：每位受試者基準取自其「清醒影片 kss0」丟掉暖機 65 幀後前 60 秒的可信幀，EAR（左右平均）第 80 百分位、MAR 第 20 百分位（下限 0.05）；三支影片都用此基準重算。"
          "kss0 中起點落在該 60 秒基準段內的視窗不進評估。沒有 kss0 或可信幀 < 15 的人排除。",
          "- **own60s**：每支影片用自己暖機後前 60 秒的可信幀算 80／20 百分位當基準；該影片起點在這 60 秒內的視窗不進評估。",
          "- **own2s（參考）**：每支影片用 CSV 原本的 *_norm（各自開頭 2 秒校正）；開頭 2 秒若已疲勞，基準被污染。",
          "- 三模式限定同一群影片（取各模式都有效的交集），因此並列欄比較的是同一群人。",
          "- 標籤：kss0→0 清醒、kss5→1 有點累、kss10→2 很睏（UTA：0＝KSS1–3、5＝KSS6–7、10＝KSS8–9）。sidecar label 與檔名 stem 不一致的影片排除並記錄。",
          "- 視窗 60 秒、步長 10 秒，幀數一律由 sidecar 的 source_fps 換算；每支 CSV 先丟前 65 幀。",
          "- 可用幀定義：眼睛特徵（PERCLOS、閉眼事件、EAR 統計）只用 eye_available（及 face_found）為 1 的幀；哈欠只用 mouth_available 為 1 的幀；"
          "**視窗丟棄規則**用「總可用率」＝眼與嘴都可用的幀比例，< 70% 的視窗丟掉；unusable_ratio 特徵＝1−總可用率。pitch_std 只算眼可用且頭姿可用的幀。",
          "- 特徵：" + "、".join(FEATURE_NAMES) + "。EAR_norm＝左右眼正規化後平均；閉眼＝EAR_norm<0.7（perclos_08 為 <0.8）；"
          f"**閉眼事件＝連續可用且閉眼的幀，最短 {F.MIN_CLOSURE_FRAMES} 幀**（1 幀視為雜訊；本任務自定假設，無遲滯雙門檻）；PERCLOS 分母＝眼睛可用幀；"
          "哈欠＝MAR_norm>2.5 連續 ≥1 秒（2.5 沿用既有 settings 預設，本任務未指定）。",
          "- 模型：StandardScaler＋LogisticRegression（multinomial、class_weight=balanced）；指數＝round(100×(0.5×P(有點累)+P(很睏)))。baseline：只 PERCLOS、同一套 LR 與同一組折。", ""]
    fps = infos["cross"]["fps"]
    if fps:
        from collections import Counter
        L += ["## 影片 fps 分布", "", "、".join(f"{k:g} fps：{v} 支" for k, v in sorted(Counter(fps.values()).items())), ""]
        hi = sorted(k for k, v in fps.items() if v > HIGH_FPS)
        L.append(f"**fps > {HIGH_FPS:g} 的影片（固定丟 65 幀不到 2 秒，own2s 校正期可能未結束）**：" + ("、".join(hi) if hi else "無") + "")
        L.append("")
    for mode in CALIB_MODES:
        inf = infos[mode]
        L += [f"## 資料狀況（{mode}，排除名單為載入階段）", ""]
        if inf["excluded"]:
            L += ["被排除："] + [f"- {k}：{v}" for k, v in inf["excluded"].items()]
        tot = sum(t for _, _, t, _, _ in inf["dropped"])
        dr = sum(d for _, _, _, d, _ in inf["dropped"])
        nr = sum(n for _, _, _, _, n in inf["dropped"])
        L += [f"- 視窗：總計 {tot}，因基準段重疊不評估 {nr}，因總可用率 < 70% 丟掉 {dr}，保留 {tot - dr - nr}（交集前）。"]
        for s, v, t, d, n in inf["dropped"]:
            L.append(f"  - {s}/kss{v}：{t} 個視窗，基準段 {n}、可用率丟 {d}")
        L.append("")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def repro_params():
    """候選 JSON 的重現參數：上車端要照這些重做特徵，缺一個都對不上。"""
    return {"window_seconds": F.WINDOW_SECONDS, "stride_seconds": F.STRIDE_SECONDS, "warmup_skip_frames": F.WARMUP_SKIP_FRAMES,
            "min_usable_ratio": F.MIN_USABLE_RATIO, "closed_ear_norm_threshold": F.CLOSED_THR,
            "closed_ear_norm_threshold_loose": F.CLOSED_THR_LOOSE, "min_closure_frames": F.MIN_CLOSURE_FRAMES,
            "long_closure_seconds": F.LONG_CLOSURE_SECONDS, "yawn_mar_norm": F.YAWN_MAR_NORM, "yawn_seconds": F.YAWN_SECONDS,
            "reference_seconds": F.REF_SECONDS, "reference_ear_percentile": 80, "reference_mar_percentile": 20,
            "reference_min_samples": F.REF_MIN_SAMPLES, "mar_floor": F.MIN_CLOSED_MOUTH_MAR,
            "ear_norm": "mean of left/right ear / reference EAR", "bootstrap_n": BOOT_N, "bootstrap_seed": BOOT_SEED}


def main():
    ap = argparse.ArgumentParser(description="疲勞程度層（KSS）訓練與評估")
    ap.add_argument("--data", default="ml/data/features_uta_kss")
    ap.add_argument("--report", default="ml/reports/fatigue_level_eval.md")
    ap.add_argument("--out", default="models/fatigue_level.candidate.json")
    ap.add_argument("--min-subjects", type=int, default=MIN_SUBJECTS_DEFAULT)
    args = ap.parse_args()
    data = Path(args.data)
    if not data.is_dir():
        raise SystemExit(f"找不到資料夾：{data}（特徵還沒抽出來？）")
    results, infos, final = run_all(data)
    n_subj = results["cross"]["n_subjects"]
    smoke = n_subj < args.min_subjects
    write_report(args.report, results, infos, args, n_subj, smoke, final)
    X, y, _ = to_xy(final["cross"], FEATURE_NAMES)
    if len(set(y)) >= 2:   # 候選模型：全部資料、cross 校正訓練（純 JSON，不碰線上載入的模型檔）
        sc, lr = fit_lr(X, y)
        cand = {"features": FEATURE_NAMES, "classes": list(LEVEL_NAMES), "class_levels": [int(c) for c in lr.classes_],
                "scaler_mean": sc.mean_.tolist(), "scaler_scale": sc.scale_.tolist(),
                "coef": lr.coef_.tolist(), "intercept": lr.intercept_.tolist(),
                "index_formula": "round(100*(0.5*P(1)+P(2)))", "calibration_mode": "cross",
                "n_train_subjects": n_subj, "smoke_test_only": smoke, "params": repro_params(),
                "stop_loss_overall": stop_loss(results, smoke)["overall"],
                "data_sha256": sorted(f"{k}:{v}" for k, v in infos["cross"]["sha"].items()
                                     if k in {w["video"] for w in final["cross"]})}
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(cand, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"報告：{args.report}；候選模型：{args.out}；人數 {n_subj}")


if __name__ == "__main__":
    main()
