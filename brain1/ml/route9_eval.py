"""路九（2026-10-03新增）：評估附錄與上車路徑檢查。

比喻：主評估像「期末考總分」；這裡是兩份補充成績單——
(1) guard-band：把「答案卷上標籤剛換的那幾格」（邊界附近最容易判錯、標註也最模糊）撕掉再算分；
(2) 事件級：不問每個視窗對不對，問「真正發生的閉眼／哈欠事件，系統有沒有在事件結束前 3 秒內響」（路七的定義）。
上車路徑檢查：用即時分類器 StatsLRClassifier 逐幀餵 CSV（CSV 的 9 欄正規化特徵就是上車即時算出的那 9 欄），看正常／睏視窗的平均指數。
"""
import numpy as np

from ml.experiments.route7_compare import runs     # 路七的連續區間函式，不重寫
from src.detectors.fatigue_features import STRIDE_FRAMES, WINDOW_FRAMES

GUARD_WINDOWS = 3        # 標籤變化點兩側各排除幾個視窗
EVENT_MIN_FRAMES = 15    # 事件＝連續 >= 15 幀閉眼（哈欠同）
QUIET_MIN_FRAMES = 300   # 清醒段＝連續 >= 300 幀（10 秒）無事件


def guard_band_mask(files, starts, y, n_guard: int = GUARD_WINDOWS) -> np.ndarray:
    """回「保留」布林（True＝留下評估）。定義：同一支影片裡，依視窗起點排序，相鄰兩個視窗標籤不同＝一個變化點；
    變化點前面最後 n_guard 個視窗（含）與後面最前 n_guard 個視窗（含）都排除。不同影片之間不算變化點。
    只用在評估（訓練不排除），所以是「邊界附近的視窗不計分」，不是改資料。"""
    files, starts, y = np.asarray(files), np.asarray(starts), np.asarray(y)
    keep = np.ones(len(y), bool)
    for f in sorted(set(files.tolist())):
        idx = np.flatnonzero(files == f)
        idx = idx[np.argsort(starts[idx], kind="stable")]
        for a in range(1, len(idx)):
            if y[idx[a]] != y[idx[a - 1]]:
                keep[idx[max(0, a - n_guard):a + n_guard]] = False
    return keep


def event_eval(P, files, starts, masks: dict, drowsy_col: int, yawn_col: int, thresholds) -> dict:
    """事件級（路七定義）。事件＝連續 >= 15 幀閉眼（哈欠同）；命中＝事件結束前 3 秒內（視窗末端在 [結束-90, 結束]）任一視窗的機率 >= 門檻。
    清醒段＝連續 >= 300 幀無閉眼／哈欠幀（FL3D 另須標為 alert）；無誤報＝段內完整視窗的 P(睏) 全 < 門檻。
    沒有任何可用視窗（被可信度濾掉）的事件／清醒段不計。masks＝{影片: {close, yawn, alert_ok}}（重取樣座標的逐幀布林）。"""
    P, files, starts = np.asarray(P), np.asarray(files), np.asarray(starts)
    ev = {"drowsy": [], "yawn": [], "alert": []}
    for f in sorted(set(files.tolist())):
        if f not in masks:
            continue
        idx = np.flatnonzero(files == f)
        m = masks[f]
        st = starts[idx]
        ends = st + WINDOW_FRAMES
        for kind, mask, col in (("drowsy", m["close"], drowsy_col), ("yawn", m["yawn"], yawn_col)):
            for a, b in runs(mask):
                if b - a < EVENT_MIN_FRAMES:
                    continue
                sel = (ends >= b - WINDOW_FRAMES) & (ends <= b)
                if sel.any():
                    ev[kind].append(P[idx[sel], col].max())
        for a, b in runs(m["alert_ok"] & ~m["close"] & ~m["yawn"]):
            if b - a < QUIET_MIN_FRAMES:
                continue
            sel = (st >= a) & (ends <= b)
            if sel.any():
                ev["alert"].append(P[idx[sel], drowsy_col].max())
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
        res[round(float(t), 2)] = r
    return res


# ---------------------------------------------------------------- 上車路徑檢查
def fit_temp_model(X, y, datasets, train_mask, n_classes: int, power: float, out_path, classes):
    """用 train_mask 的視窗（例如排除 FL3D holdout 片）重新 fit 一個暫時 LR，寫成上車格式 JSON，供 onboard_check 載入。
    為什麼要另 fit：正式候選模型用了全部資料（含 holdout 片）；要檢查「沒見過的錄影」，模型就不能看過它們。"""
    import json
    from ml.train_stats_lr import compute_sample_weights, fit_lr, model_dict
    X, y, datasets = np.asarray(X)[train_mask], np.asarray(y)[train_mask], np.asarray(datasets)[train_mask]
    sc, clf = fit_lr(X, y, compute_sample_weights(y, datasets, n_classes, power))
    from pathlib import Path
    Path(out_path).write_text(json.dumps(model_dict(sc, clf, classes, {}, [], {}), ensure_ascii=False))
    return Path(out_path)


def onboard_check(model_path, raw: dict, label_fn) -> dict:
    """2026-10-03新增（路九）：用「即時分類器」StatsLRClassifier 把一支錄影的 CSV 逐幀餵進去（window 90、stride 8、跨度檢查、可信檢查全走上車程式），
    對每次推論出的指數，用該視窗涵蓋的原始幀號 [lo, hi) 呼叫 label_fn(lo, hi) 取得標籤（None＝不計），回 {標籤: {"n": 次數, "mean_index": 平均指數}}。
    CSV 的 9 欄正規化特徵是抽特徵時用上車的 StartupCalibrator（開頭 2 秒校正）即時算的，所以餵 CSV＝走上車路徑（校正方式＝錄影開頭 2 秒）。"""
    from src.detectors.fatigue_classifier import StatsLRClassifier
    from src.detectors.fatigue_features import CSV_COLUMNS, FrameFeatures
    clf = StatsLRClassifier(model_path)
    if not clf.available:
        raise RuntimeError(f"on-car classifier unavailable: {clf.fallback_reason}")
    n = len(raw["t"])
    fidx = np.asarray(raw["_frame_idx"])
    out: dict = {}
    for j in range(n):
        ff = FrameFeatures(**{c: float(raw[c][j]) for c in CSV_COLUMNS if c in raw})
        pred = clf.push(ff)
        if pred is None or j < WINDOW_FRAMES - 1:
            continue
        lab = label_fn(int(fidx[j - WINDOW_FRAMES + 1]), int(fidx[j]) + 1)
        if lab is None:
            continue
        d = out.setdefault(lab, {"n": 0, "sum": 0.0})
        d["n"] += 1
        d["sum"] += pred.fatigue_index
    return {k: {"n": v["n"], "mean_index": v["sum"] / v["n"]} for k, v in out.items()}


# ---------------------------------------------------------------- 三模式並列（組裝）
CLEAN_SOURCES = ("dmd", "nitymed_fl3d")     # 乾淨合併集：兩者都是逐幀標籤、都能做 awake2s


def run_mode_comparison(sources, classes, build_kwargs: dict, holdout_videos, n_classes: int, power: float,
                        modes=("awake2s", "whole", "first2s"), primary="awake2s"):
    """對乾淨合併集（dmd＋nitymed_fl3d）依序用每個基準模式建視窗並評估（同一函式 evaluate_reference_mode，數字可比）。
    回 (results, built)：results 依序 {名稱: evaluate 結果＋excluded}；非 primary 的模式另加一列「同 primary 片集」（在 primary 實際用到的同一批檔案上重算）。
    built＝{模式: (X, y, groups, datasets, meta)}，附錄用。"""
    from pathlib import Path
    from ml.multi_dataset import build_windows
    from ml.train_stats_lr import evaluate_reference_mode
    src = [s for s in sources if s in CLEAN_SOURCES]
    results, built = {}, {}
    for mode in modes:
        X, yn, g, meta = build_windows(src, classes=classes, reference=mode, **build_kwargs)
        y = np.array([list(classes).index(c) for c in yn], dtype=int)
        ds = np.array(meta["dataset"])
        built[mode] = (X, y, g, ds, meta)
        if len(y) == 0:
            continue
        r = evaluate_reference_mode(X, y, g, ds, holdout_videos, n_classes, power, mode=mode)
        r["excluded"] = [f"{Path(sk['what']).name}：{sk['reason']}" for sk in meta["skipped"]]
        results[mode] = r
    # 2026-10-03（路九 fix round 1）：敏感度列「全部組」——找不到清醒段的片用 first2s 後備基準（只評估、不訓練；主模型只用 primary 的視窗）
    if primary in built and primary == "awake2s":
        X, yn, g, meta = build_windows(src, classes=classes, reference="awake2s", awake_fallback_first2s=True, **build_kwargs)
        if len(yn):
            y = np.array([list(classes).index(c) for c in yn], dtype=int)
            r = evaluate_reference_mode(X, y, g, np.array(meta["dataset"]), holdout_videos, n_classes, power, mode="awake2s+first2s後備")
            r["excluded"] = [f"{Path(sk['what']).name}：{sk['reason']}" for sk in meta["skipped"]]
            r["sensitivity"] = True
            r["fallback_files"] = [Path(f).name for f in meta["awake_fallback"]]
            results[f"awake2s＋first2s 後備（全部 {r['n_groups']} 組；僅評估、不訓練）"] = r
    if primary in built and len(built[primary][1]):
        pf = set(built[primary][4]["file"].tolist())
        for mode in modes:
            if mode == primary or mode not in built or not len(built[mode][1]):
                continue
            X, y, g, ds, meta = built[mode]
            m = np.isin(meta["file"], list(pf))
            if m.all() and m.sum() == len(y) and len(pf) == len(set(meta["file"].tolist())):
                continue          # 片集本來就相同，不重複列
            if m.any():
                r = evaluate_reference_mode(X[m], y[m], g[m], ds[m], holdout_videos, n_classes, power, mode=mode)
                r["excluded"] = [f"（片集限定為 {primary} 實際用到的 {len(pf)} 支）"]
                results[f"{mode}（同 {primary} 片集）"] = r
    return results, built


def appendix_lines(result: dict, built_entry, classes, thresholds=(0.3, 0.4, 0.5, 0.6, 0.7)) -> list[str]:
    """附錄 A（guard-band）與附錄 B（事件級），都用 result['cv'] 的 out-of-fold 預測／機率（沒見過該 group 的模型），
    built_entry＝(X, y, groups, datasets, meta)（與 result 同一批視窗，順序一致）。各自標定義。"""
    from ml.train_stats_lr import metrics
    X, y, g, ds, meta = built_entry
    cv = result["cv"]
    K = len(classes)
    files, starts = np.asarray(meta["file"]), np.asarray(meta["window_start"])
    f = lambda m: f"{m['balanced_acc']:.3f} / {m['macro_f1']:.3f}（{m['n_windows']} 窗）"
    keep = guard_band_mask(files, starts, y)
    L = ["## 附錄 A：guard-band 評估（標籤變化點 ±3 窗排除）", "",
         f"- 定義：同一支影片內依視窗起點排序，相鄰視窗標籤不同＝標籤變化點；變化點前面 {GUARD_WINDOWS} 個、後面 {GUARD_WINDOWS} 個視窗（共 {2 * GUARD_WINDOWS} 個）不計分。"
         "只影響評估（訓練與預測不變），用的是主評估同一份 out-of-fold 預測。基準模式＝" + str(result.get("mode")) + "。",
         f"- 排除視窗 {int((~keep).sum())} / {len(y)}（{(~keep).mean():.1%}）", "",
         "| 範圍 | 全部視窗 | guard-band 後 |", "|---|---|---|",
         f"| 合併 CV | {f(cv['all'])} | {f(metrics(y[keep], cv['pred'][keep], K))} |"]
    for d in sorted(set(ds.tolist())):
        m = ds == d
        L.append(f"| 其中 {d} | {f(cv['by_dataset'][d])} | {f(metrics(y[m & keep], cv['pred'][m & keep], K))} |")
    drowsy, yawn = list(classes).index("drowsiness"), list(classes).index("yawning")
    ev = event_eval(cv["proba"], files, starts, meta["grid_masks"], drowsy, yawn, thresholds)
    L += ["", "## 附錄 B：事件級評估（路七的定義）", "",
          f"- 定義：事件＝連續 >= {EVENT_MIN_FRAMES} 幀閉眼（DMD eyes_state/close；FL3D microsleep）或哈欠；命中＝事件結束前 3 秒內（視窗末端落在事件結束前 90 幀內）任一視窗的對應機率 >= 門檻。"
          f"清醒段＝連續 >= {QUIET_MIN_FRAMES} 幀（10 秒）沒有閉眼／哈欠幀（FL3D 另須標 alert）；無誤報＝段內完整視窗的 P(睏) 全部 < 門檻。"
          "機率＝合併 CV 的 out-of-fold 機率；沒有任何可用視窗的事件／清醒段不計；基準模式＝" + str(result.get("mode")) + "。", "",
          "| 門檻 | 閉眼事件命中率（n） | 哈欠事件命中率（n） | 清醒段無誤報率（n） |", "|---|---|---|---|"]
    for t, r in ev.items():
        L.append(f"| {t} | {r['drowsy_hit']:.3f}（{r['n_drowsy']}） | {r['yawn_hit']:.3f}（{r['n_yawn']}） | {r['alert_clean']:.3f}（{r['n_alert']}） |")
    return L


def onboard_lines(built_entry, classes, holdout_videos, fl3d_annotations, n_classes: int, power: float) -> list[str]:
    """附錄 C：上車路徑檢查。暫時模型＝合併集排除 FL3D holdout 片後重 fit（所以 holdout 錄影是「沒見過的」）；
    對每支 holdout 錄影用即時分類器逐幀推論，報正常／睏視窗的平均指數。校正＝錄影開頭 2 秒（CSV 就是上車算出來的）。"""
    from pathlib import Path
    from ml.fl3d_annotations import fl3d_awake_frames, frame_label_arrays, load_fl3d_frame_labels, window_label_fl3d
    from ml.multi_dataset import load_raw
    from ml.train_stats_lr import fl3d_holdout_mask
    X, y, g, ds, meta = built_entry
    ho = fl3d_holdout_mask(g, holdout_videos)
    import tempfile
    tmp = tempfile.TemporaryDirectory()      # 暫時模型放系統暫存區，離開函式就自動清掉，不污染 models/
    mp = fit_temp_model(X, y, ds, ~ho, n_classes, power, Path(tmp.name) / "onboard_check_temp_model.json", classes)
    states = load_fl3d_frame_labels(fl3d_annotations)
    L = ["## 附錄 C：上車路徑檢查（即時分類器、開頭 2 秒校正、未參與訓練的錄影）", "",
         "- 方法：合併集排除 FL3D 官方 holdout 片後重 fit 一個暫時 LR（資料集權重 p=" + f"{power:g}" + "），"
         "對每支 holdout 錄影的特徵 CSV（抽特徵時用上車 StartupCalibrator 在錄影開頭 2 秒校正）逐幀餵進 `StatsLRClassifier`（視窗 90、stride 8、跨度與可信檢查全走上車程式），"
         "視窗標籤用 FL3D 逐幀標註（與訓練同一規則、列號＋暖機對應）。指數＝round(100×(P(睏)+0.5×P(哈欠)))。",
         "- 校正＝上車校正器在錄影開頭取的第一個乾淨 2 秒（CSV 是它即時算的）；「開頭清醒」＝錄影前 2 秒（以時間算）每一幀都是清醒標註（不是的話，上車校正會被污染——這是真實限制）。", "",
         "| 影片 | 開頭 2 秒清醒？ | 正常視窗平均指數（n） | 睏視窗平均指數（n） | 哈欠視窗平均指數（n） |", "|---|---|---|---|---|"]
    used = {u["person"]: u["file"] for u in meta["used"] if u["dataset"] == "nitymed_fl3d"}
    tot = {"normal": [0, 0.0], "drowsiness": [0, 0.0], "yawning": [0, 0.0]}
    for v in sorted(holdout_videos):
        if v not in used:
            L.append(f"| {v} | n/a | 沒有進評估（無可用視窗／被排除） | | |")
            continue
        raw = load_raw(Path(used[v]))
        arrays = frame_label_arrays(states[v], raw["_n_frames"])
        awake = fl3d_awake_frames(arrays)
        w = raw["_warmup"]
        n2 = int(np.sum(np.asarray(raw["t"]) < raw["t"][0] + 2.0))      # 以時間算 2 秒（FL3D 25 fps＝50 幀、DMD ≈30 fps）
        start_ok = bool(awake[w:w + n2].all()) if len(awake) >= w + n2 else False
        res = onboard_check(mp, raw, lambda lo, hi: window_label_fl3d(arrays, lo, hi))
        cell = lambda k: f"{res[k]['mean_index']:.1f}（{res[k]['n']}）" if k in res else "n/a"
        for k in tot:
            if k in res:
                tot[k][0] += res[k]["n"]
                tot[k][1] += res[k]["mean_index"] * res[k]["n"]
        L.append(f"| {v} | {'是' if start_ok else '否'} | {cell('normal')} | {cell('drowsiness')} | {cell('yawning')} |")
    tmp.cleanup()
    L.append("| 全部（依視窗數加權） | | " + " | ".join(f"{tot[k][1] / tot[k][0]:.1f}（{tot[k][0]}）" if tot[k][0] else "n/a" for k in ("normal", "drowsiness", "yawning")) + " | |")
    return L
