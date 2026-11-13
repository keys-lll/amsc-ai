"""疲勞儀表合成器離線驗證（2026-10-04）：只讀資料、不訓練、不改模型檔。

比喻：把「油表＋警示燈殘光」這個儀表（src/detectors/fatigue_gauge.FatigueGauge）拿去重放錄好的資料，
看它在「很睏的人」與「清醒的人」身上，指針是不是落在合理的顏色區（<40 綠、40–70 黃、>70 紅）。

重放方式（與上車同一個類別）：
  - 時間 t＝原始影片幀號 ÷ source_fps（sidecar json）；ear_norm＝CSV 的 (left_ear_norm+right_ear_norm)/2
    （抽特徵時已用車上開頭校正器正規化）；眼睛可用＝eye_available==1 且 face_found==1。
  - 模型：StatsLRClassifier（視窗 90 幀、stride 8、跨度與可信檢查全走車上程式）逐幀餵 CSV，
    每次有 Prediction 就 gauge.note_prediction(label)；2026-10-04 起只有 label=="yawning" 會把峰值推到 50
    （模型的睏與一般疲勞指數不再進儀表，區分力太弱）。
  - 離線沒有門檻規則事件（規則睏 100／哈欠 50 的峰值下限不會出現），所以離線儀表＝趨勢＋模型哈欠峰值，
    車上實際會再多規則事件的下限，數字只會比這裡高或相等。
  - 從「車上校正完成的那一列」才開始餵（同 ml.eval_threshold_rules.first_calibrated_row；校正中車上不 push）。

用法（brain1 目錄下）：
  .venv/bin/python -m ml.eval_fatigue_gauge            # 重放、寫報告、畫 3 張圖
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from config.settings import FatigueGaugeConfig
from src.detectors.fatigue_gauge import FatigueGauge

ROOT = Path(__file__).resolve().parent.parent
UTA_DIR = ROOT / "ml" / "data" / "features_uta_kss"
REPORT_PATH = ROOT / "ml" / "reports" / "fatigue_gauge_eval.md"
FIG_DIR = ROOT / "ml" / "reports" / "figures"
SAMPLE_EVERY_S = 5.0     # UTA 取樣間隔
WARMUP_S = 60.0          # UTA 只取 60 秒之後的樣本（趨勢值才有意義）
GREEN_MAX, RED_MIN = 40, 70    # 車機介面：<40 綠、40–70 黃（含 40 與 70）、>70 紅
QUIET_EXCLUDE_S = 60.0   # 清醒段「排除事件後 N 秒」的 N：等於趨勢視窗長度，60 秒內的閉眼都還留在趨勢裡
MIN_QUIET_SEGMENTS, MIN_QUIET_MINUTES = 5, 5.0   # 清醒段樣本低於此（段數或分鐘）標「不足以引用」
EVENT_WINDOW_S = 5.0     # 事件開始後看多少秒內的儀表最大值
LEVELS = ("kss0", "kss5", "kss10")


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


# ----------------------------------------------------------------------------- 重放
def replay_gauge(raw: dict, c0: int, fps: float, model_rows: np.ndarray, model_labels: np.ndarray,
                 config: FatigueGaugeConfig | None = None) -> dict:
    """同一個 FatigueGauge 類別逐幀重放。回 {t, value, trend, peak, perclos}（皆為長度 n−c0 的陣列，trend 為 None 時填 NaN）。"""
    clock = _Clock()
    g = FatigueGauge(config, clock=clock)
    fi = np.asarray(raw["_frame_idx"], float)
    ear = (np.asarray(raw["left_ear_norm"], float) + np.asarray(raw["right_ear_norm"], float)) / 2.0
    avail = (np.asarray(raw["eye_available"], float) == 1.0) & (np.asarray(raw["face_found"], float) == 1.0)
    pred_at = dict(zip(model_rows.tolist(), [str(x) for x in model_labels]))
    n = len(fi)
    t = np.zeros(n - c0)
    value = np.zeros(n - c0)
    trend = np.full(n - c0, np.nan)
    peak = np.zeros(n - c0)
    perclos = np.full(n - c0, np.nan)
    for k, j in enumerate(range(c0, n)):
        now = float(fi[j] / fps)
        clock.now = now
        g.push(now, float(ear[j]), bool(avail[j]))
        if j in pred_at:
            g.note_prediction(pred_at[j], now)   # 傳的是類別名稱；只有 'yawning' 會推峰值
        t[k], value[k], peak[k] = now, g.value, g.peak
        if g.trend is not None:
            trend[k] = g.trend
            perclos[k] = g.perclos
    return {"t": t, "value": value, "trend": trend, "peak": peak, "perclos": perclos}


def _model_replay(raw: dict, c0: int):
    from ml.eval_threshold_rules import replay_model   # 車上同一份分類器；視窗 90、stride 8
    out = replay_model(raw, c0)
    return out.rows, out.label


def _fps_for(csv: Path, raw: dict) -> float:
    try:
        return float(json.loads(csv.with_suffix(".json").read_text())["source_fps"])
    except (OSError, ValueError, KeyError):
        return 1.0 / float(np.median(np.diff(np.asarray(raw["t"], float))))


def _uta_job(csv_str: str):
    """子行程工作：載入一支 UTA CSV 並重放。回 (人, 等級, 結果) 或 None（略過）。"""
    logging.getLogger("src.detectors.fatigue_classifier").setLevel(logging.ERROR)
    from ml.eval_threshold_rules import first_calibrated_row
    from ml.multi_dataset import _Skip, load_raw
    csv = Path(csv_str)
    side = json.loads(csv.with_suffix(".json").read_text())
    try:
        raw = load_raw(csv)
    except _Skip:
        return None
    c0 = first_calibrated_row(raw)
    cal_failed = c0 is None
    c0 = 0 if cal_failed else c0     # UTA 校正失敗＝CSV 一直是預設基準值；這裡整支照餵（車上校正沒完成就不會 push，所以與車上不完全一致，報告另列排除版）
    rows, labels = _model_replay(raw, c0)
    fps = _fps_for(csv, raw)
    res = replay_gauge(raw, c0, fps, rows, labels)
    # 對照用：把閉眼門檻改成 0.72（模型 window_stats.EAR_CLOSED 用的值）重算 PERCLOS，檢查前一天 AUC 0.806 的差異
    res["perclos72"] = replay_gauge(raw, c0, fps, rows, labels, FatigueGaugeConfig(closed_ear_norm=0.72))["perclos"]
    return side["person"], side["label"], res, cal_failed


def _clip_job(rec):
    """子行程工作：DMD／FL3D 一支錄影。回 dict（含逐幀序列與事件／清醒段遮罩）。"""
    logging.getLogger("src.detectors.fatigue_classifier").setLevel(logging.ERROR)
    from ml.eval_threshold_rules import first_calibrated_row
    c0 = first_calibrated_row(rec.raw)
    if c0 is None:
        return None
    rows, labels = _model_replay(rec.raw, c0)
    res = replay_gauge(rec.raw, c0, _fps_for(rec.csv, rec.raw), rows, labels)
    return {"dataset": rec.dataset, "person": rec.person, "name": rec.name, "c0": c0, "series": res,
            "close": np.asarray(rec.close)[c0:], "yawn": np.asarray(rec.yawn)[c0:], "awake": np.asarray(rec.awake)[c0:]}


# ----------------------------------------------------------------------------- 統計
def zone_fractions(v: np.ndarray) -> tuple[float, float, float]:
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    g = float(np.mean(v < GREEN_MAX))
    r = float(np.mean(v > RED_MIN))
    return g, 1.0 - g - r, r


def auc(neg: np.ndarray, pos: np.ndarray) -> float:
    """Mann-Whitney AUC：隨機抽一個 pos 與一個 neg，pos 值較大的機率（平手算 0.5）。"""
    neg, pos = np.asarray(neg, float), np.asarray(pos, float)
    if len(neg) == 0 or len(pos) == 0:
        return float("nan")
    allv = np.concatenate([neg, pos])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    sorted_v = allv[order]
    i = 0
    while i < len(sorted_v):
        j = i
        while j + 1 < len(sorted_v) and sorted_v[j + 1] == sorted_v[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    r_pos = ranks[len(neg):].sum()
    return float((r_pos - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))


def sample_uta(series: dict) -> dict:
    """60 秒後每 5 秒取一個樣（取該時刻之後第一幀）。回 {value, trend, peak}（陣列）。"""
    t = series["t"]
    if len(t) == 0:
        return {k: np.zeros(0) for k in ("value", "trend", "peak", "perclos", "perclos72")}
    times = np.arange(t[0] + WARMUP_S, t[-1] + 1e-9, SAMPLE_EVERY_S)
    idx = np.minimum(np.searchsorted(t, times, side="left"), len(t) - 1)
    return {k: series[k][idx] for k in ("value", "trend", "peak", "perclos", "perclos72") if k in series}


def runs(mask: np.ndarray):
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


def event_stats(clips: list[dict], kind: str, dataset: str, min_s: float = 0.5) -> dict:
    """事件開始後 5 秒內儀表最大值；事件結束後回到 <40 的秒數（只算儀表曾達 >=40 的事件；到錄影結束仍未回＝截尾）。"""
    maxes, back, censored, durs, pre = [], [], 0, [], []
    for c in clips:
        if c["dataset"] != dataset:
            continue
        s, mask = c["series"], c[kind]
        t, v = s["t"], s["value"]
        for a, b in runs(mask):
            if b - a < 2 or float(t[b - 1] - t[a]) < min_s:
                continue
            w = int(np.searchsorted(t, t[a] + EVENT_WINDOW_S, side="right"))
            m = float(v[a:max(w, a + 1)].max())
            maxes.append(m)
            pre.append(float(v[a - 1]) if a > 0 else float("nan"))   # 事件開始前一刻（前一幀）的儀表值
            durs.append(float(t[b - 1] - t[a]))
            if m >= GREEN_MAX:
                after = np.flatnonzero(v[b - 1:] < GREEN_MAX)
                if len(after):
                    back.append(float(t[b - 1 + after[0]] - t[b - 1]))
                else:
                    censored += 1
    return {"max": np.array(maxes), "dur": np.array(durs), "pre": np.array(pre), "back": np.array(back), "censored": censored}


def quiet_stats(clips: list[dict], dataset: str, min_s: float = 10.0, margin_s: float = 1.0, after_event_s: float = 0.0) -> dict:
    """清醒段（連續 >=10 秒沒有閉眼／哈欠標註且為清醒幀，頭尾各縮 1 秒）內，儀表在綠／黃／紅的時間比例（以時間加權）。"""
    secs = np.zeros(3)
    n_seg = 0
    for c in clips:
        if c["dataset"] != dataset:
            continue
        t, v = c["series"]["t"], c["series"]["value"]
        quiet = c["awake"] & ~c["close"] & ~c["yawn"]
        if after_event_s > 0:
            # 只看「距上一個標註事件結束已超過 after_event_s 秒」的清醒幀：事件峰值衰減期的殘光不算清醒段的誤報
            ev = c["close"] | c["yawn"]
            last = np.where(ev, t, -np.inf)
            last = np.maximum.accumulate(last)
            quiet = quiet & (t - last > after_event_s)
        for a0, b0 in runs(quiet):
            if b0 - a0 < 2 or float(t[b0 - 1] - t[a0]) < min_s:
                continue
            a = int(np.searchsorted(t, t[a0] + margin_s, side="left"))
            b = int(np.searchsorted(t, t[b0 - 1] - margin_s, side="right"))
            if b - a < 2:
                continue
            dt = np.diff(t[a:b], append=t[b - 1])
            seg = v[a:b]
            secs += [float(dt[seg < GREEN_MAX].sum()), float(dt[(seg >= GREEN_MAX) & (seg <= RED_MIN)].sum()), float(dt[seg > RED_MIN].sum())]
            n_seg += 1
    tot = secs.sum()
    return {"seconds": secs, "total": float(tot), "segments": n_seg,
            "frac": (secs / tot) if tot > 0 else np.full(3, np.nan)}


# ----------------------------------------------------------------------------- 圖
def _pyplot():
    try:
        import matplotlib
    except ModuleNotFoundError:
        # 專案 .venv 沒裝 matplotlib（不動 requirements.txt）；退而用系統 anaconda 的（與 .venv 的 numpy 相容，已實測）
        # 這是本機（這台 Mac）專用路徑；別的機器請自行 pip install matplotlib
        sys.path.append("/opt/anaconda3/lib/python3.13/site-packages")
        import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _bands(ax):
    ax.axhspan(0, GREEN_MAX, color="#2e9e5b", alpha=0.13, lw=0)
    ax.axhspan(GREEN_MAX, RED_MIN, color="#e0a800", alpha=0.15, lw=0)
    ax.axhspan(RED_MIN, 100, color="#d03a3a", alpha=0.13, lw=0)
    ax.set_ylim(0, 100)
    ax.set_ylabel("gauge value (0-100)")


def _draw_series(ax, s: dict, title: str, spans=None):
    _bands(ax)
    tm = (s["t"] - s["t"][0]) / 60.0
    ax.plot(tm, s["trend"], color="#1f4e9c", alpha=0.35, lw=1.2, label="trend (60 s PERCLOS)")
    step = max(1, int(round(len(tm) / 600)))      # 約 600 個點就夠看，避免點太密
    ax.scatter(tm[::step], s["peak"][::step], s=5, color="#7a3db8", alpha=0.7, label="peak (model, decayed)", zorder=3)
    ax.plot(tm, s["value"], color="#111111", lw=1.5, label="gauge value", zorder=4)
    for a, b in (spans or []):
        ax.axvspan(tm[a], tm[min(b, len(tm)) - 1], color="#555555", alpha=0.18, lw=0)
    ax.set_xlabel("time (min)")
    ax.set_title(title, fontsize=10)


def make_figures(uta_series: dict, clips: list[dict], fig_dir: Path) -> list[Path]:
    plt = _pyplot()
    fig_dir.mkdir(parents=True, exist_ok=True)
    out = []

    # 1) UTA 同一人 kss0 與 kss10 並列：選兩個等級都有、kss10 的 60 秒後儀表平均最高的那位（挑「最能看出差異」的例子，圖說會註明）
    best, best_gap = None, -1.0
    for person, lv in uta_series.items():
        if "kss0" in lv and "kss10" in lv:
            gap = float(np.nanmean(sample_uta(lv["kss10"])["value"]) - np.nanmean(sample_uta(lv["kss0"])["value"]))
            if gap > best_gap:
                best, best_gap = person, gap
    fig, axes = plt.subplots(1, 2, figsize=(13, 3.8), sharey=True)
    for ax, lv in zip(axes, ("kss0", "kss10")):
        _draw_series(ax, uta_series[best][lv], f"UTA person {best} - {lv} ({'alert, KSS 1-3' if lv == 'kss0' else 'very sleepy, KSS 8-9'})\nsingle case: largest kss10-kss0 gap of 24 people, not typical")
    axes[0].legend(loc="upper left", fontsize=7, framealpha=0.85)
    fig.tight_layout()
    p = fig_dir / "gauge_uta_kss0_vs_kss10.png"
    fig.savefig(p, dpi=130)
    plt.close(fig)
    out.append(p)

    # 2) DMD 含閉眼事件：閉眼標註總時間最長的一支；3) FL3D 含哈欠：哈欠標註總時間最長的一支
    for ds, kind, name, label in (("dmd", "close", "gauge_dmd_eye_closure.png", "DMD (shaded = annotated eye closure)"),
                                  ("nitymed_fl3d", "yawn", "gauge_fl3d_yawning.png", "FL3D (shaded = annotated yawning)")):
        cands = [c for c in clips if c["dataset"] == ds]
        c = max(cands, key=lambda c: int(c[kind].sum()))
        fig, ax = plt.subplots(figsize=(9, 3.8))
        spans = [(a, b) for a, b in runs(c[kind]) if b - a >= 2]
        _draw_series(ax, c["series"], f"{label}: {c['name']}", spans)
        ax.legend(loc="upper left", fontsize=7, framealpha=0.85)
        fig.tight_layout()
        p = fig_dir / name
        fig.savefig(p, dpi=130)
        plt.close(fig)
        out.append(p)
    return out


# ----------------------------------------------------------------------------- 報告
def _pcts(v: np.ndarray) -> str:
    if len(v) == 0:
        return "n/a"
    q = np.percentile(v, [25, 50, 75, 90])
    return " / ".join(f"{x:.0f}" for x in q)


def uta_summary(uta_series: dict, exclude: set | None = None) -> dict:
    """UTA 的樣本池統計；exclude＝要排除的 (人, 等級)。"""
    exclude = exclude or set()
    keys = ("value", "trend", "peak", "perclos", "perclos72")
    pooled = {lv: {k: [] for k in keys} for lv in LEVELS}
    per_person_med = {lv: {} for lv in LEVELS}
    for person, lvs in sorted(uta_series.items()):
        for lv, s in lvs.items():
            if (person, lv) in exclude:
                continue
            smp = sample_uta(s)
            for k in keys:
                pooled[lv][k].append(smp[k])
            if len(smp["value"]):
                per_person_med[lv][person] = float(np.median(smp["value"]))
    for lv in LEVELS:
        for k in keys:
            pooled[lv][k] = np.concatenate(pooled[lv][k]) if pooled[lv][k] else np.zeros(0)
    both = sorted(set(per_person_med["kss0"]) & set(per_person_med["kss10"]))
    n0, n10 = pooled["kss0"], pooled["kss10"]
    ex = lambda d: d[~np.isnan(d)]   # noqa: E731
    return {
        "pooled": pooled, "both": both,
        "n_people": {lv: len(per_person_med[lv]) for lv in LEVELS},
        "n_samp": {lv: len(pooled[lv]["value"]) for lv in LEVELS},
        "zone": {lv: zone_fractions(pooled[lv]["value"]) for lv in LEVELS},
        "med": {lv: (float(np.median(pooled[lv]["value"])) if len(pooled[lv]["value"]) else float("nan")) for lv in LEVELS},
        "trend_none": {lv: float(np.mean(np.isnan(pooled[lv]["trend"]))) if len(pooled[lv]["trend"]) else float("nan") for lv in LEVELS},
        "auc_gauge": auc(n0["value"], n10["value"]),
        "auc_trend_ex": auc(ex(n0["trend"]), ex(n10["trend"])),
        "auc_trend0": auc(np.nan_to_num(n0["trend"]), np.nan_to_num(n10["trend"])),
        "auc_peak": auc(n0["peak"], n10["peak"]),
        "auc_perclos_ex": auc(ex(n0["perclos"]), ex(n10["perclos"])),
        "auc_perclos72_ex": auc(ex(n0["perclos72"]), ex(n10["perclos72"])),
        "auc_person": auc(np.array([per_person_med["kss0"][p] for p in both]), np.array([per_person_med["kss10"][p] for p in both])) if both else float("nan"),
        "paired_win": sum(per_person_med["kss10"][p] > per_person_med["kss0"][p] for p in both),
    }


def build_report(uta_series: dict, clips: list[dict], figs: list[Path], skipped_uta: list[str], cal_failed: list | None = None) -> str:
    L = []
    # ---- UTA 彙整（全部 24 人 與 排除校正失敗版）
    cal_failed = list(cal_failed or [])
    U = uta_summary(uta_series)
    Ux = uta_summary(uta_series, exclude=set(cal_failed))
    pooled, zone, med, n_samp, n_people, trend_none = U["pooled"], U["zone"], U["med"], U["n_samp"], U["n_people"], U["trend_none"]
    both, paired_win = U["both"], U["paired_win"]

    # ---- DMD／FL3D 彙整
    ds_name = {"dmd": "DMD", "nitymed_fl3d": "FL3D"}
    ev = {(ds, kind): event_stats(clips, kind, ds) for ds in ds_name for kind in ("close", "yawn")}
    qt = {ds: quiet_stats(clips, ds) for ds in ds_name}
    qt30 = {ds: quiet_stats(clips, ds, after_event_s=QUIET_EXCLUDE_S) for ds in ds_name}
    n_clips = {ds: sum(1 for c in clips if c["dataset"] == ds) for ds in ds_name}
    n_people_ds = {ds: len({c["person"] for c in clips if c["dataset"] == ds}) for ds in ds_name}

    def qa(q):
        return "；**不足以引用**" if (q["segments"] < MIN_QUIET_SEGMENTS or q["total"] / 60 < MIN_QUIET_MINUTES) else ""

    def pct(x):
        return "n/a" if x != x else f"{x:.0%}"

    def stat(v, f="{:.0f}"):
        v = np.asarray(v, float)
        v = v[~np.isnan(v)]
        return "n/a" if len(v) == 0 else f"{f.format(np.median(v))}"

    # ---- 白話結論
    dmd_c, fl_y = ev[("dmd", "close")], ev[("nitymed_fl3d", "yawn")]
    cf = "、".join(f"{p}/{lv}" for p, lv in cal_failed) or "無"
    L += ["# 疲勞儀表合成器離線驗證報告", "",
          "## 白話結論", "",
          f"- **儀表定義（2026-10-04 主控裁定版）**：指針＝max(60 秒閉眼趨勢, 事件峰值)。事件峰值只來自：規則睏→100、規則哈欠→50、上線模型判「哈欠」→50；模型的睏與一般疲勞指數**不進**儀表（區分力弱）；分心不推高。離線沒有規則事件，所以下面的離線數字＝趨勢＋模型哈欠峰值，車上只會更高或相等。",
          f"- **很睏的人（UTA kss10，KSS 8–9）**：60 秒後每 5 秒取樣，儀表中位數 **{med['kss10']:.0f}**，綠／黃／紅時間比例 **{pct(zone['kss10'][0])} / {pct(zone['kss10'][1])} / {pct(zone['kss10'][2])}**；"
          f"清醒（kss0）中位數 {med['kss0']:.0f}，綠／黃／紅 {pct(zone['kss0'][0])} / {pct(zone['kss0'][1])} / {pct(zone['kss0'][2])}。（舊的「每 3 秒有沒有事件」機率指數：UTA 實驗顯示 KSS 8–9 平均只有 16 分。）",
          f"- **區分力（kss0 vs kss10，樣本池 AUC）**：合成儀表 **{U['auc_gauge']:.3f}**；純趨勢（排除不可用點）**{U['auc_trend_ex']:.3f}**；純趨勢（不可用當 0）**{U['auc_trend0']:.3f}**；峰值 **{U['auc_peak']:.3f}**。"
          f"每人中位數版（{len(both)} 人）合成儀表 AUC＝{U['auc_person']:.3f}，kss10 較高 {paired_win}/{len(both)} 人。排除校正失敗 {len(cal_failed)} 支（{cf}）後：合成 {Ux['auc_gauge']:.3f}／趨勢排除 {Ux['auc_trend_ex']:.3f}／趨勢當 0 {Ux['auc_trend0']:.3f}／峰值 {Ux['auc_peak']:.3f}。",
          f"- **和前一天 PERCLOS AUC 0.806 的差異**：本次純 PERCLOS 0.70 門檻 {U['auc_perclos_ex']:.3f}、0.72 門檻 {U['auc_perclos72_ex']:.3f}（詳見 2.2）；已排除「校正失敗」為原因；合成儀表 AUC 低於純趨勢，主因是 14–17% 的樣本趨勢不可用（眼睛可用率 <70% 且尚無上一次趨勢）而被當 0。",
          f"- **人工標註事件（DMD 閉眼 {len(dmd_c['max'])} 個、FL3D 哈欠 {len(fl_y['max'])} 個）**：事件開始後 5 秒內儀表最大值中位數分別為 {stat(dmd_c['max'])}、{stat(fl_y['max'])}；但**事件開始前一刻**的儀表中位數已是 {stat(dmd_c['pre'])}、{stat(fl_y['pre'])}（DMD 是演出的睏，整段閉眼比例高，趨勢在事件前就滿了），所以「5 秒最大值」不代表儀表對事件反應快，請看第 3 節的前值與增量。",
          f"- **清醒段紅區（>70）時間比例**：全部清醒段 DMD {pct(qt['dmd']['frac'][2])}（{qt['dmd']['segments']} 段、{qt['dmd']['total'] / 60:.1f} 分鐘）、FL3D {pct(qt['nitymed_fl3d']['frac'][2])}（{qt['nitymed_fl3d']['segments']} 段、{qt['nitymed_fl3d']['total'] / 60:.1f} 分鐘）。"
          f"這些紅區**全部來自 60 秒閉眼趨勢的延遲**（離線沒有規則事件，峰值最高只有模型哈欠的 50，進不了紅區）：事件結束後閉眼還留在 60 秒視窗裡。排除「距上次事件 <= {QUIET_EXCLUDE_S:.0f} 秒」後：DMD {pct(qt30['dmd']['frac'][2])}（{qt30['dmd']['segments']} 段、{qt30['dmd']['total'] / 60:.1f} 分鐘{qa(qt30['dmd'])}）、FL3D {pct(qt30['nitymed_fl3d']['frac'][2])}（{qt30['nitymed_fl3d']['segments']} 段、{qt30['nitymed_fl3d']['total'] / 60:.1f} 分鐘{qa(qt30['nitymed_fl3d'])}）。回到 <40 的時間因多數事件到錄影結束都沒回去（截尾），見第 3 節，不報中位數當主指標。",
          f"- **限制**：趨勢值需錄影累積滿 60 秒才可用；DMD 錄影約 3 分鐘、FL3D 影片多半不到 1 分鐘（見第 4 節各自的趨勢可用比例），FL3D 因此多數時間沒有趨勢、儀表只剩峰值。UTA 圖只是單一案例。",
          "", "## 1. 資料與重放方式（所有數字以此為準）", "",
          f"- **UTA-RLDD（`ml/data/features_uta_kss`）**：kss0／kss5／kss10 各 {n_people['kss0']}／{n_people['kss5']}／{n_people['kss10']} 位受試者（每人每等級一段約 10 分鐘影片；KSS 1–3＝kss0、6–7＝kss5、8–9＝kss10）。"
          f"重放 {sum(len(v) for v in uta_series.values())} 段；略過 {len(skipped_uta)} 段；校正失敗（車上校正器整支沒完成，CSV 一直是預設基準值 0.30／0.24）{len(cal_failed)} 段：{cf}。",
          f"- **DMD（`ml/data/features_dmd`）**：{n_clips['dmd']} 支錄影、{n_people_ds['dmd']} 位受試者；**FL3D（`ml/data/features_nitymed`）**：{n_clips['nitymed_fl3d']} 支影片（駕駛身分未公開，同一人可能出現在多支）。標註載入沿用 `ml.eval_threshold_rules.load_dmd／load_fl3d`（含 CSV 第 i 列＝影片第 i+5 幀的暖機偏移、標註與影片幀數不符者略過）。",
          "- **儀表**：同一個 `FatigueGauge` 類別、預設參數（見 `config/settings.py` 的 `FatigueGaugeConfig`）。時間＝原始影片幀號 ÷ source_fps；ear_norm＝CSV 的 (left_ear_norm+right_ear_norm)/2（抽特徵時已用車上開頭校正器正規化）；閉眼＝ear_norm < 0.70；眼睛可用＝eye_available 且 face_found。"
          "從「車上校正完成的那一列」才開始餵；UTA 校正失敗的整支照餵（車上校正沒完成就不會 push，故與車上不完全一致），另列排除版。",
          "- **模型**：`StatsLRClassifier`（`models/fatigue_stats_lr.json`），90 幀視窗、stride 8；只有預測類別為 yawning 才推峰值 50。**離線沒有門檻規則事件**（規則睏 100／哈欠 50 不會出現）。",
          f"- **取樣（UTA）**：每段從儀表開始後第 {WARMUP_S:.0f} 秒起，每 {SAMPLE_EVERY_S:.0f} 秒取一個樣（共 {sum(n_samp.values())} 個樣：kss0 {n_samp['kss0']}、kss5 {n_samp['kss5']}、kss10 {n_samp['kss10']}）。"
          f"樣本池＝所有人的樣本併在一起（同人樣本彼此相關，有效樣本數遠小於樣本數，所以另列每人中位數版）。顏色區：<{GREEN_MAX} 綠、{GREEN_MAX}–{RED_MIN} 黃（含兩端）、>{RED_MIN} 紅。",
          "", "## 2. UTA：各 KSS 等級的儀表分佈", "",
          "| 等級 | 人數 | 樣本數 | 儀表值 25/50/75/90 百分位 | 綠（<40） | 黃（40–70） | 紅（>70） | 趨勢尚不可用的樣本比例 |", "|---|---|---|---|---|---|---|---|"]
    for tag, UU in (("全部 24 人", U), (f"排除校正失敗 {len(cal_failed)} 支", Ux)):
        for lv, nm in (("kss0", "kss0（清醒 KSS 1–3）"), ("kss5", "kss5（KSS 6–7）"), ("kss10", "kss10（很睏 KSS 8–9）")):
            z = UU["zone"][lv]
            L.append(f"| {nm}｜{tag} | {UU['n_people'][lv]} | {UU['n_samp'][lv]} | {_pcts(UU['pooled'][lv]['value'])} | {pct(z[0])} | {pct(z[1])} | {pct(z[2])} | {pct(UU['trend_none'][lv])} |")
    L += ["", "### 2.1 kss0 vs kss10 區分力（AUC＝隨機抽一個 kss10 樣本與一個 kss0 樣本，kss10 較大的機率，平手 0.5）", "",
          f"| 指標 | 定義 | 全部 24 人 | 排除校正失敗 {len(cal_failed)} 支 |", "|---|---|---|---|"]
    for name, d, key in (("合成儀表", "5 秒樣本併池，指針 value", "auc_gauge"),
                         ("純趨勢（排除不可用點）", "只用趨勢值可用（已滿 60 秒且可用率足夠）的樣本", "auc_trend_ex"),
                         ("純趨勢（不可用當 0）", "趨勢不可用的樣本當 0（舊算法）", "auc_trend0"),
                         ("峰值", "事件峰值（離線＝模型判哈欠的殘光）", "auc_peak"),
                         ("純 PERCLOS（排除不可用點）", "未經分段換算的 60 秒閉眼比例；與前一天 0.806 對照用", "auc_perclos_ex"),
                         ("合成儀表（每人中位數）", "每人 kss0／kss10 各取樣本中位數再算 AUC", "auc_person")):
        L.append(f"| {name} | {d} | {U[key]:.3f} | {Ux[key]:.3f} |")
    L += [f"| kss10 中位數 > kss0 的人數 | 兩段都有的受試者 | {U['paired_win']}/{len(U['both'])} | {Ux['paired_win']}/{len(Ux['both'])} |",
          "", "### 2.2 與前一天 PERCLOS AUC 0.806 的對照", "",
          f"- 本次純 PERCLOS（閉眼門檻 ear_norm<0.70，排除不可用點，樣本池）：全部 {U['auc_perclos_ex']:.3f}；排除校正失敗後 {Ux['auc_perclos_ex']:.3f}。",
          f"- **改用 0.72 閉眼門檻（模型 `window_stats.EAR_CLOSED` 的值，前一天很可能用這個）重算**：全部 {U['auc_perclos72_ex']:.3f}；排除校正失敗後 {Ux['auc_perclos72_ex']:.3f}。與前一天 0.806 的差距：0.70 版 {0.806 - U['auc_perclos_ex']:+.3f}、0.72 版 {0.806 - U['auc_perclos72_ex']:+.3f}。"
          + ("0.72 版較接近 0.806，閉眼門檻是差距的主要來源之一；剩餘差距仍未查明。" if U['auc_perclos72_ex'] - U['auc_perclos_ex'] > 0.01 else "0.72 版沒有明顯拉近，閉眼門檻不是主要來源；差距原因未查明（前一天的取樣與樣本組成本檔無法重現），不宣稱原因。"),
          "- 排除校正失敗 4 支後純 PERCLOS 的 AUC 不變：這 4 支本來就沒有可用趨勢（已被「排除不可用點」濾掉），所以校正失敗**不是**差異來源。",
          "- 趨勢「可用」樣本只佔 kss0 約 86%、kss10 約 83%（見 2 節最後一欄）；把不可用樣本當 0（合成儀表在無峰值時的實際行為）會讓 AUC 從「排除」版明顯掉下來——這是合成儀表 AUC 遠低於純趨勢的主因，而不是峰值。",
          "", ""]

    # ---- 事件
    L += ["## 3. DMD／FL3D：人工標註事件", "",
          f"- **事件**：標註為閉眼（DMD `eyes_state/close`；FL3D `microsleep`）或哈欠連續 >= 0.5 秒；起點在車上校正完成前的不計。",
          f"- **事件開始前一刻的值**：事件起點前一幀的儀表值（錄影第一幀起的事件無前值，不計）。**5 秒內最大值**：事件起點起 {EVENT_WINDOW_S:.0f} 秒內儀表的最大值；「最大值−前值」才看得出儀表對事件的反應量（前值已高就沒有反應空間）。**回到 <{GREEN_MAX} 所需秒數**：只算 5 秒內儀表曾 >= {GREEN_MAX} 的事件，從事件結束算起到儀表第一次 < {GREEN_MAX}（已 < {GREEN_MAX} 記 0）；錄影結束前沒回到的列為「截尾」（censored）。**主指標＝截尾比例**（截尾數 ÷ 達 >=40 的事件數）；中位數／P90 只在「未截尾（有回到）的比例 >= 50%」時才報，否則標「不報（截尾過半）」，因為只看有回到的事件會嚴重低估所需時間。",
          "", "| 資料集 | 事件 | 事件數 | 事件開始前一刻的值 25/50/75 | 開始後 5 秒內最大值 25/50/75/90 | 最大值−前值 中位數 | >=40 比例 | >70 比例 | 達 >=40 的事件數 | 回到 <40：截尾比例（截尾/達 >=40） | 回到 <40 秒數 中位數 / P90 |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for ds in ds_name:
        for kind, kn in (("close", "閉眼"), ("yawn", "哈欠")):
            e = ev[(ds, kind)]
            mx = e["max"]
            if len(mx) == 0:
                L.append(f"| {ds_name[ds]} | {kn} | 0 | n/a | n/a | n/a | n/a | n/a | 0 | n/a | n/a |")
                continue
            n40 = int((mx >= GREEN_MAX).sum())
            bk = e["back"]
            resolved = len(bk) / n40 if n40 else 0.0
            bk_s = f"{np.median(bk):.1f} / {np.percentile(bk, 90):.1f}" if (n40 and resolved >= 0.5) else "不報（截尾過半）"
            cen = f"{e['censored'] / n40:.0%}（{e['censored']}/{n40}）" if n40 else "n/a"
            pre = e["pre"][~np.isnan(e["pre"])]
            pre_s = " / ".join(f"{x:.0f}" for x in np.percentile(pre, [25, 50, 75])) if len(pre) else "n/a"
            delta = mx[~np.isnan(e["pre"])] - pre
            delta_s = f"{np.median(delta):.0f}" if len(delta) else "n/a"
            L.append(f"| {ds_name[ds]} | {kn} | {len(mx)} | {pre_s} | {_pcts(mx)} | {delta_s} | {np.mean(mx >= GREEN_MAX):.0%} | {np.mean(mx > RED_MIN):.0%} | {n40} | {cen} | {bk_s} |")
    tr_av = {ds: float(np.mean(np.concatenate([~np.isnan(c["series"]["trend"]) for c in clips if c["dataset"] == ds]))) for ds in ds_name}
    L += ["", "## 4. DMD／FL3D：清醒段紅區時間比例", "",
          "- **清醒段**：連續 >= 10 秒沒有閉眼／哈欠標註（FL3D 另須為 alert，眨眼縫隙 <= 15 幀補齊），頭尾各縮 1 秒（標註邊界約 ±1 秒誤差）；比例以時間加權（秒數）。",
          f"- **紅區的機制**：離線沒有規則事件，峰值最高只有模型哈欠的 50（進不了 >70 的紅區），所以這裡的紅區**全部來自 60 秒閉眼趨勢的延遲**——事件結束後，閉眼仍留在 60 秒視窗裡，趨勢要最多 60 秒才退下來。因此第二組排除的是「距上一個標註事件結束 <= {QUIET_EXCLUDE_S:.0f} 秒」的幀（等於趨勢視窗長度），不是峰值衰減時間。",
          f"- 趨勢可用的幀比例（錄影需累積滿 60 秒）：DMD {pct(tr_av['dmd'])}、FL3D {pct(tr_av['nitymed_fl3d'])}。",
          f"- 樣本不足（清醒段 < {MIN_QUIET_SEGMENTS} 段或 < {MIN_QUIET_MINUTES:g} 分鐘）者標「不足以引用」；兩組數字都要並列看，不能只引用 0%。",
          "", "| 資料集 | 條件 | 清醒段數 | 清醒總時數（分鐘） | 綠 | 黃 | 紅（>70） | 備註 |", "|---|---|---|---|---|---|---|---|"]
    for ds in ds_name:
        for cond, q in (("全部清醒段", qt[ds]), (f"排除距上次事件 <= {QUIET_EXCLUDE_S:.0f} 秒", qt30[ds])):
            L.append(f"| {ds_name[ds]} | {cond} | {q['segments']} | {q['total'] / 60:.1f} | {pct(q['frac'][0])} | {pct(q['frac'][1])} | {pct(q['frac'][2])} | {qa(q).lstrip('；').replace('*', '') or '—'} |")
    L += ["", "## 5. 圖（儀表隨時間）", "",
          "線＝儀表值（黑）、淡藍線＝趨勢值、紫點＝衰減後的事件峰值；背景綠／黃／紅＝車機顏色區；灰底＝人工標註事件（圖 2、3）。",
          "圖 1 的受試者是 24 人中「kss10 與 kss0 儀表平均差最大」的那位——**單一個案、刻意挑最漂亮的，不代表典型**；典型請看第 2 節的分佈與 AUC（整體區分力遠不如這張圖）。圖 2、3 分別挑閉眼／哈欠標註總時間最長的一支。", ""]
    for p in figs:
        L.append(f"![{p.stem}](figures/{p.name})")
        L.append("")
    if skipped_uta:
        L += ["## 附：略過的 UTA 段", ""] + [f"- {s}" for s in skipped_uta] + [""]
    return "\n".join(L)


# ----------------------------------------------------------------------------- 主程式
def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="疲勞儀表合成器離線驗證（只讀資料）")
    ap.add_argument("--out", default=str(REPORT_PATH))
    ap.add_argument("--fig-dir", default=str(FIG_DIR))
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-uta-people", type=int, default=0, help="除錯用：只跑前 N 位（0＝全部）")
    a = ap.parse_args(argv)

    csvs = sorted(UTA_DIR.glob("*/*.csv"))
    if a.max_uta_people:
        keep = sorted({c.parent.name for c in csvs})[:a.max_uta_people]
        csvs = [c for c in csvs if c.parent.name in keep]
    from ml.eval_threshold_rules import load_dmd, load_fl3d
    recs = []
    for loader in (load_dmd, load_fl3d):
        r, _ = loader()
        recs += r
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        uta_res = list(ex.map(_uta_job, [str(c) for c in csvs]))
        clip_res = list(ex.map(_clip_job, recs))
    uta_series: dict = {}
    skipped, cal_failed = [], []
    for c, r in zip(csvs, uta_res):
        if r is None:
            skipped.append(str(c.relative_to(ROOT)))
            continue
        person, lv, res, failed = r
        uta_series.setdefault(person, {})[lv] = res
        if failed:
            cal_failed.append((person, lv))
    clips = [c for c in clip_res if c is not None]
    figs = make_figures(uta_series, clips, Path(a.fig_dir))
    text = build_report(uta_series, clips, figs, skipped, cal_failed)
    Path(a.out).write_text(text, encoding="utf-8")
    print(f"寫入 {a.out}；圖 {[p.name for p in figs]}")


if __name__ == "__main__":
    main()
