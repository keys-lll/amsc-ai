"""視線離開路面規則（虹膜）離線評估：DMD 分心 19 段，留一人（LOSO）選門檻。2026-10-05 新增。

定義沿用 .superpowers/sdd/2026-10-04-panel2/inatt_rule.py：
- 事件：not_looking_road 連續 >= 1 秒（round(fps) 幀）。
- 命中：事件期間（[開始, 結束)）任一幀規則成立；延遲＝事件開始到規則第一次成立的秒數（只算命中的事件）。
- 看路段：looking road（not_looking_road=0）連續 >= 10 秒，頭尾各縮 1 秒。
- 誤報：看路段內規則「由無轉有」的次數（段開頭若是前面延續下來的成立，不算）；每小時誤報＝誤報 / 看路段總時數。

三種規則：
- 舊頭轉：pose 可用且 |pitch|>20 或 |yaw|>30 或 |roll|>20，連續 >= round(1.0×fps) 幀（同 inatt_rule.py）。
- 新視線：上車同款 GazeDistractionRule（src/detectors/gaze.py）用 CSV 的時間戳逐幀重播；看路基準＝抽特徵時
  StartupCalibrator 開機 2 秒的中位數（由 CSV 的 gaze_h − gaze_dx 還原）。
- 兩者 OR。另列「舊頭轉＋看不到眼 >=3 秒」與它再 OR 視線，對應上車實際會送 inattention 的全部路徑。

門檻掃描 |dx| 0.08/0.10/0.12/0.15 × dy 0.06/0.08/0.10/0.12 × 持續 0.5/1.0/1.5 秒（48 組）。
LOSO：6 人輪流留一人；在其餘 5 人上選「頭轉 OR 視線」事件層 F1 最高的一組（F1＝2·命中/(2·命中+漏報+誤報)，
同分取誤報少者），只在留下那人上算成績。上車預設＝6 次選擇中最常被選中的那組。

用法：.venv/bin/python -m ml.eval_gaze_rule [--features ml/data/features_dmd_distraction_gaze]
"""

from __future__ import annotations

import argparse
import csv
import itertools
import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ml.dmd_annotations import NOT_LOOKING_TYPE, face_total_frames, load_frame_labels
from src.detectors.gaze import GazeDistractionRule, GazeSample

DX_GRID = (0.08, 0.10, 0.12, 0.15)
DY_GRID = (0.06, 0.08, 0.10, 0.12)
DUR_GRID = (0.5, 1.0, 1.5)
DEFAULT_CFG = (0.12, 0.10, 1.0)   # brief 給的起始值
HEAD_PITCH, HEAD_YAW, HEAD_ROLL = 20.0, 30.0, 20.0
BLIND_SECONDS = 3.0
ANN_ROOT = Path.home() / "Downloads/staged/dmd_distraction"


# ---------- 遮罩小工具（同 inatt_rule.py） ----------
def runs(mask) -> list[tuple[int, int]]:
    """連續 True 的區段 [(開始, 結束)]，結束不含。"""
    out, s = [], None
    for i, v in enumerate(mask):
        if v and s is None:
            s = i
        if not v and s is not None:
            out.append((s, i))
            s = None
    if s is not None:
        out.append((s, len(mask)))
    return out


def flag_frames(mask, n: int) -> np.ndarray:
    """連續 >= n 幀之後才成立（成立點＝第 n 幀）。"""
    f = np.zeros(len(mask), bool)
    for a, b in runs(mask):
        if b - a >= n:
            f[a + n - 1:b] = True
    return f


@dataclass
class Recording:
    person: str
    stem: str
    fps: float
    t: np.ndarray
    not_looking: np.ndarray
    head: np.ndarray          # 舊頭轉規則
    blind: np.ndarray         # 看不到眼 >= 3 秒
    gaze_h: np.ndarray
    gaze_v: np.ndarray
    gaze_ok: np.ndarray
    yaw: np.ndarray
    pose_ok: np.ndarray
    baseline: tuple | None    # 第一個有基準的列還原出的 (h, v)，只供報告顯示
    base_h: np.ndarray = None  # 逐列基準（NaN＝這列還沒有基準或看不到視線）
    base_v: np.ndarray = None
    events: list = field(default_factory=list)
    quiet: list = field(default_factory=list)


def segments(nl: np.ndarray, fps: float) -> tuple[list, list]:
    """回 (事件, 看路段)。事件＝not_looking 連續 >= round(1×fps) 幀；看路段＝looking 連續 >= int(10×fps) 幀，頭尾各縮 int(fps)。"""
    events = [(a, b) for a, b in runs(nl) if b - a >= int(round(1.0 * fps))]
    quiet = []
    for a, b in runs(~nl):
        if b - a < int(10 * fps):
            continue
        quiet.append((a + int(fps), b - int(fps)))
    return events, quiet


def score(rule: np.ndarray, events: list, quiet: list, fps: float) -> dict:
    """單支錄影的命中、延遲、誤報。"""
    hits, delays, fa, quiet_s = 0, [], 0, 0.0
    for a, b in events:
        seg = rule[a:b]
        if seg.any():
            hits += 1
            delays.append(int(np.argmax(seg)) / fps)
    for a2, b2 in quiet:
        quiet_s += (b2 - a2) / fps
        for x, _ in runs(rule[a2:b2]):
            if not (x == 0 and a2 > 0 and rule[a2 - 1]):
                fa += 1
    return {"events": len(events), "hits": hits, "delays": delays, "fa": fa, "quiet_s": quiet_s}


def merge_scores(parts) -> dict:
    out = {"events": 0, "hits": 0, "delays": [], "fa": 0, "quiet_s": 0.0}
    for p in parts:
        out["events"] += p["events"]
        out["hits"] += p["hits"]
        out["delays"] += list(p["delays"])
        out["fa"] += p["fa"]
        out["quiet_s"] += p["quiet_s"]
    return out


def summarize(s: dict) -> dict:
    hours = s["quiet_s"] / 3600.0
    return {
        "events": s["events"], "hits": s["hits"],
        "hit_rate": s["hits"] / s["events"] if s["events"] else float("nan"),
        "delay_median": float(np.median(s["delays"])) if s["delays"] else float("nan"),
        "fa": s["fa"], "quiet_h": hours, "fa_per_h": s["fa"] / hours if hours > 0 else float("nan"),
    }


def event_f1(s: dict) -> float:
    tp, fn, fp = s["hits"], s["events"] - s["hits"], s["fa"]
    return 2 * tp / (2 * tp + fn + fp) if (2 * tp + fn + fp) else 0.0


# ---------- 讀資料 ----------
def _col(rows, k) -> np.ndarray:
    return np.array([float(r[k]) if r.get(k, "") not in ("", None) else np.nan for r in rows])


def load_recording(csv_path: Path, ann_root: Path = ANN_ROOT) -> Recording | None:
    csv_path = Path(csv_path)
    stem = csv_path.stem.replace("normal_", "")
    person = csv_path.parent.name
    js = ann_root / person / f"{stem}.json"
    side = csv_path.with_suffix(".json")
    if not js.exists() or not side.exists():
        return None
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    if not rows or "gaze_h" not in rows[0]:
        return None
    meta = json.loads(side.read_text(encoding="utf-8"))
    w = int(meta.get("warmup_frames_skipped", 5))
    fps = float(meta["source_fps"])
    total = face_total_frames(js) or (len(rows) + w)
    lab = load_frame_labels(js, total)
    if NOT_LOOKING_TYPE not in lab:
        return None
    nl = np.asarray(lab[NOT_LOOKING_TYPE])[w:w + len(rows)] > 0
    n = min(len(nl), len(rows))
    rows, nl = rows[:n], nl[:n]
    pitch, yaw, roll = _col(rows, "pitch"), _col(rows, "yaw"), _col(rows, "roll")
    pose_ok = _col(rows, "pose_available") == 1
    eye_ok = _col(rows, "eye_available") == 1
    turned = pose_ok & ((np.abs(pitch) > HEAD_PITCH) | (np.abs(yaw) > HEAD_YAW) | (np.abs(roll) > HEAD_ROLL))
    gh, gv, gdx = _col(rows, "gaze_h"), _col(rows, "gaze_v"), _col(rows, "gaze_dx")
    gdy = _col(rows, "gaze_dy")
    gok = (_col(rows, "gaze_available") == 1) & np.isfinite(gh) & np.isfinite(gv)
    both = np.isfinite(gdx) & np.isfinite(gdy) & gok
    baseline = None
    if both.any():
        j = int(np.argmax(both))
        baseline = (float(gh[j] - gdx[j]), float(gv[j] - gdy[j]))
    rec = Recording(person, stem, fps, _col(rows, "t"), nl,
                    flag_frames(turned, int(round(1.0 * fps))), flag_frames(~eye_ok, int(round(BLIND_SECONDS * fps))),
                    gh, gv, gok, yaw, pose_ok, baseline)
    rec.base_h = np.where(both, gh - gdx, np.nan)
    rec.base_v = np.where(both, gv - gdy, np.nan)
    rec.events, rec.quiet = segments(nl, fps)
    return rec


def gaze_mask(rec: Recording, dx: float, dy: float, dur: float) -> np.ndarray:
    """用上車同款 GazeDistractionRule 以 CSV 時間戳逐幀重播。
    基準逐列由 CSV 還原（gaze_h − gaze_dx）：抽特徵時校正完成前 dx 是 NaN＝還沒有基準，規則不作用（同上車）；
    萬一中途重新校正（換人），基準改變時跟著 set_baseline（同上車 _apply_calibration）。"""
    out = np.zeros(len(rec.t), bool)
    if rec.baseline is None:
        return out
    clock = {"now": 0.0}
    rule = GazeDistractionRule(dx, dy, dur, clock=lambda: clock["now"])
    for j in range(len(rec.t)):
        clock["now"] = float(rec.t[j])
        bh, bv = rec.base_h[j], rec.base_v[j]
        cur = rule.baseline
        if np.isfinite(bh) and np.isfinite(bv) and (cur is None or abs(cur[0] - bh) > 1e-6 or abs(cur[1] - bv) > 1e-6):
            rule.set_baseline(float(bh), float(bv))
        g = GazeSample(float(rec.gaze_h[j]), float(rec.gaze_v[j]), 2) if rec.gaze_ok[j] else None
        out[j] = rule.update(g, yaw=float(rec.yaw[j]) if np.isfinite(rec.yaw[j]) else 0.0,
                             pose_available=bool(rec.pose_ok[j]))["is_distracted"]
    return out


# ---------- 主流程 ----------
def evaluate(recs: list[Recording], grid=None) -> dict:
    grid = list(grid or itertools.product(DX_GRID, DY_GRID, DUR_GRID))
    persons = sorted({r.person for r in recs})
    # 每組門檻 × 每支錄影的分數（視線、頭轉 OR 視線、頭轉＋看不到眼 OR 視線）
    per_cfg: dict = {}
    for cfg in grid:
        per_cfg[cfg] = {}
        for r in recs:
            g = gaze_mask(r, *cfg)
            per_cfg[cfg][(r.person, r.stem)] = {
                "gaze": score(g, r.events, r.quiet, r.fps),
                "or": score(r.head | g, r.events, r.quiet, r.fps),
                "or_blind": score(r.head | r.blind | g, r.events, r.quiet, r.fps),
            }
    base = {(r.person, r.stem): {"head": score(r.head, r.events, r.quiet, r.fps),
                                 "head_blind": score(r.head | r.blind, r.events, r.quiet, r.fps)} for r in recs}

    def pooled(cfg, kind, who):
        return merge_scores(per_cfg[cfg][(r.person, r.stem)][kind] for r in recs if r.person in who)

    def pooled_base(kind, who):
        return merge_scores(base[(r.person, r.stem)][kind] for r in recs if r.person in who)

    loso = []
    for p in persons:
        train = set(persons) - {p}
        best = max(grid, key=lambda c: (event_f1(pooled(c, "or", train)), -pooled(c, "or", train)["fa"]))
        loso.append({"person": p, "cfg": best,
                     "train_f1": event_f1(pooled(best, "or", train)),
                     "head": pooled_base("head", {p}), "head_blind": pooled_base("head_blind", {p}),
                     "gaze": pooled(best, "gaze", {p}), "or": pooled(best, "or", {p}),
                     "or_blind": pooled(best, "or_blind", {p})})
    counts = Counter(x["cfg"] for x in loso)
    top = max(counts.values())
    # 最常被選中的那組；同票時取在全部人上 F1 較高者（報告註明）
    chosen = max((c for c, k in counts.items() if k == top), key=lambda c: event_f1(pooled(c, "or", set(persons))))
    every = set(persons)
    return {
        "persons": persons, "n_recordings": len(recs), "grid": grid, "loso": loso, "counts": counts, "chosen": chosen,
        "loso_pooled": {k: merge_scores(x[k] for x in loso) for k in ("head", "head_blind", "gaze", "or", "or_blind")},
        "default_all": {k: pooled(DEFAULT_CFG, k, every) for k in ("gaze", "or", "or_blind")} if DEFAULT_CFG in per_cfg else None,
        "chosen_all": {k: pooled(chosen, k, every) for k in ("gaze", "or", "or_blind")},
        "head_all": pooled_base("head", every), "head_blind_all": pooled_base("head_blind", every),
        "grid_all": {c: {k: summarize(pooled(c, k, every)) for k in ("gaze", "or")} for c in grid},
    }


def diagnostics(recs: list[Recording]) -> dict:
    """逐幀診斷：事件幀 vs 看路幀的視線可用比例、|dx|／dy 分布（相對開機基準），以及看路段的基準漂移（看路時 dx／dy 中位數應接近 0）。"""
    out = {}
    for name in ("event", "quiet"):
        ok_all, dx_all, dy_all, n_all = [], [], [], 0
        for r in recs:
            m = np.zeros(len(r.t), bool)
            for a, b in (r.events if name == "event" else r.quiet):
                m[a:b] = True
            n_all += int(m.sum())
            ok = m & r.gaze_ok & np.isfinite(r.base_h)
            ok_all.append(int((m & r.gaze_ok).sum()))
            dx_all.append(r.gaze_h[ok] - r.base_h[ok])
            dy_all.append(r.gaze_v[ok] - r.base_v[ok])
        dx, dy = np.concatenate(dx_all), np.concatenate(dy_all)
        out[name] = {"frames": n_all, "gaze_ok": sum(ok_all) / n_all if n_all else float("nan"),
                     "absdx_p50": float(np.median(np.abs(dx))) if len(dx) else float("nan"),
                     "absdx_p90": float(np.percentile(np.abs(dx), 90)) if len(dx) else float("nan"),
                     "dx_p50": float(np.median(dx)) if len(dx) else float("nan"),
                     "dy_p50": float(np.median(dy)) if len(dy) else float("nan"),
                     "dy_p90": float(np.percentile(dy, 90)) if len(dy) else float("nan")}
    # 每支錄影看路段的 dx／dy 中位數＝開機基準跟「之後真正看路」差多少（基準漂移）
    drift = []
    for r in recs:
        m = np.zeros(len(r.t), bool)
        for a, b in r.quiet:
            m[a:b] = True
        ok = m & r.gaze_ok & np.isfinite(r.base_h)
        if ok.any():
            drift.append((r.stem, float(np.median(r.gaze_h[ok] - r.base_h[ok])), float(np.median(r.gaze_v[ok] - r.base_v[ok]))))
    out["drift"] = drift
    return out


def _fmt(s: dict) -> str:
    m = summarize(s)
    d = "—" if np.isnan(m["delay_median"]) else f"{m['delay_median']:.2f}"
    return f"{m['hits']}/{m['events']} ({m['hit_rate']:.1%}) | {d} | {m['fa']} 次 / {m['quiet_h']:.2f} h = {m['fa_per_h']:.0f}/h"


def render_report(res: dict, recs: list[Recording], features_dir: str, missing: list[str]) -> str:
    L = []
    lp = res["loso_pooled"]
    head, gz, orr = summarize(lp["head"]), summarize(lp["gaze"]), summarize(lp["or"])
    hb, orb = summarize(lp["head_blind"]), summarize(lp["or_blind"])
    dx, dy, dur = res["chosen"]
    better = orr["hit_rate"] > head["hit_rate"] and orr["fa_per_h"] <= head["fa_per_h"]
    L += ["# 視線（虹膜）分心規則離線評估（DMD 分心，留一人）", "",
          "## 白話結論", ""]
    if better:
        verdict = "新規則（頭轉 OR 視線）比舊頭轉規則好：命中率較高，且每小時誤報沒有增加。"
    elif orr["hit_rate"] > head["hit_rate"]:
        verdict = (f"新規則（頭轉 OR 視線）抓到更多分心（命中率 {head['hit_rate']:.0%} → {orr['hit_rate']:.0%}），"
                   f"但誤報也變多（{head['fa_per_h']:.0f} → {orr['fa_per_h']:.0f} 次／小時）；是取捨，不是全面變好。")
    else:
        verdict = "新規則沒有比舊頭轉規則好（命中率沒有提高）。"
    dg0 = diagnostics(recs)
    ev, qu = dg0["event"], dg0["quiet"]
    from config.settings import DetectionThresholds
    if not DetectionThresholds().gaze_rule_enabled:
        L += ["- **未上線（預設關閉，`gaze_rule_enabled=False`）。** 主控依事先約定「新規則沒有比較好就不上線」裁定："
              f"命中只多 {100 * (orr['hit_rate'] - head['hit_rate']):.1f} 點，每小時誤報 {head['fa_per_h']:.0f} → {orr['fa_per_h']:.0f}"
              f"（含看不到眼：{hb['fa_per_h']:.0f} → {orb['fa_per_h']:.0f}）。視線五欄仍照常計算並寫進 CSV，供日後研究；"
              "下方 LOSO 選出的門檻保留在 settings，但不會推 inattention。"]
    L += [f"- {verdict}",
          f"- 對照現行上車（頭轉＋看不到眼 3 秒）：命中 {hb['hit_rate']:.1%} → 加上視線 {orb['hit_rate']:.1%}；"
          f"誤報 {hb['fa_per_h']:.0f} → {orb['fa_per_h']:.0f} 次／小時。",
          f"- 為什麼視線幫不上：分心事件中視線可用 {ev['gaze_ok']:.0%}，但 |dx| 的 90 百分位事件 {ev['absdx_p90']:.3f}、看路 {qu['absdx_p90']:.3f}"
          f"（幾乎一樣），dy 90 百分位事件 {ev['dy_p90']:+.3f}、看路 {qu['dy_p90']:+.3f}；且開機基準與之後看路的偏差（漂移）可達 ±0.1，"
          "跟門檻同一個量級——在這批 DMD 影片上，水平比例幾乎分不開「看路」與「沒看路」，往下的 dy 只有部分差異。",
          f"- 留一人（LOSO）成績：舊頭轉 命中 {head['hit_rate']:.1%}、誤報 {head['fa_per_h']:.0f}/h；"
          f"只用視線 命中 {gz['hit_rate']:.1%}、誤報 {gz['fa_per_h']:.0f}/h；頭轉 OR 視線 命中 {orr['hit_rate']:.1%}、誤報 {orr['fa_per_h']:.0f}/h。",
          f"- 門檻預設值（{len(res['loso'])} 次留一人選擇中最常被選中；規則本身預設關閉）：|gaze_dx| > {dx:g}、gaze_dy > {dy:g}、持續 {dur:g} 秒"
          f"（被選中 {res['counts'][res['chosen']]}/{len(res['loso'])} 次），保留在 config/settings.py，日後開啟規則時沿用。",
          "- 數字定義：命中率＝命中事件／事件（事件＝not_looking_road 連續 ≥1 秒，事件期間規則任一幀成立＝命中）；"
          "延遲＝事件開始到規則第一次成立（只算命中）；每小時誤報＝看路段（looking 連續 ≥10 秒、頭尾各縮 1 秒）內規則由無轉有的次數 ÷ 看路段時數。"
          "詳見下節「資料與定義」。",
          "- 注意：誤報的分母是 DMD「標註為看路」的時段（受試者在停著的車／模擬情境依指示做動作），"
          "每小時誤報適合拿來跨規則比較，不等於上路實際誤報率。", "",
          "## 限制", "",
          "- 虹膜索引命名：MediaPipe 的 468 實際落在專案 RIGHT_EYE_IDX（33…133）眼眶內、473 落在 LEFT_EYE_IDX（362…263）內；"
          "brief 寫「左虹膜 468」是影像左側的命名。程式依幾何配對（LEFT_EYE_IDX↔473、RIGHT_EYE_IDX↔468），有回歸測試鎖住。",
          "- 抽取器指紋不一致：抽特徵時 settings 的視線門檻還是 0.12／0.10／1.0、gaze_rule_enabled=True，之後改成 LOSO 值並預設關閉；"
          "這些設定不影響 CSV 內容（五欄是原始比例與偏移），但 extractor_fingerprint 含 config/settings.py，驗證工具可能報「抽取器版本不同」。",
          "- gB_10_s3_20190312T104046 有納入：它在先前資料驗證被判為排除（單幀重算差 0.00116>1e-3），但 inatt_rule.py 的舊數字也有算它，為了與舊數字對齊沒有排除。",
          "- gA_1_s3_20190314T143108 被略過：沒有分心（not_looking_road）標註，同 inatt_rule.py。", ""]
    L += ["## 資料與定義", "",
          f"- 特徵：`{features_dir}`（ml.extract_features 重抽，含 gaze 五欄），錄影 {res['n_recordings']} 支、受試者 {len(res['persons'])} 人：{', '.join(res['persons'])}。",
          f"- 標註：`~/Downloads/staged/dmd_distraction/<人>/<段>.json` 的 `{NOT_LOOKING_TYPE}`，CSV 第 i 列＝影片第 i+暖機幀。",
          "- 事件＝not_looking_road 連續 ≥ 1 秒；命中＝事件期間規則成立；延遲＝事件開始到規則第一次成立（只算命中）；"
          "看路段＝looking road 連續 ≥ 10 秒、頭尾各縮 1 秒；誤報＝看路段內規則由無轉有。每小時誤報＝誤報 ÷ 看路段總時數。",
          "- 舊頭轉：|pitch|>20 或 |yaw|>30 或 |roll|>20 連續 ≥ round(fps) 幀（同 inatt_rule.py）。"
          "看不到眼：eye_available=0 連續 ≥ 3 秒（上車的 sensor-blind inattention）。",
          "- 新視線：上車同款 GazeDistractionRule 以 CSV 時間戳重播；|dx|>門檻 或 dy>門檻（往下）連續 ≥ 持續秒數；"
          "|yaw|>30 時交給頭轉規則；看不到視線 ≤0.4 秒暫停計時、超過歸零；基準＝開機 2 秒校正中位數（校正完成前規則不作用）。",
          "- LOSO：每次留 1 人，在其餘 5 人上選「頭轉 OR 視線」事件層 F1（2·命中／(2·命中＋漏報＋誤報)）最高的門檻，同分取誤報少者；"
          "只用留下那人的成績彙總。舊頭轉沒有可調參數，直接算。", ""]
    if missing:
        L += [f"- 略過（缺標註／缺 sidecar／舊 CSV 無 gaze 欄）：{', '.join(missing)}", ""]
    L += [f"## LOSO 彙總（{len(res['loso'])} 人各留一次的成績加總）", "",
          "| 規則 | 命中 | 延遲中位數（秒） | 誤報 |", "|---|---|---|---|",
          f"| 舊頭轉 | {_fmt(lp['head'])} |",
          f"| 新視線（只用視線） | {_fmt(lp['gaze'])} |",
          f"| 頭轉 OR 視線 | {_fmt(lp['or'])} |",
          f"| 舊頭轉＋看不到眼 3 秒（現行上車） | {_fmt(lp['head_blind'])} |",
          f"| 頭轉＋看不到眼 OR 視線（新上車） | {_fmt(lp['or_blind'])} |", ""]
    L += ["## 逐人（LOSO：門檻由其他 5 人選出）", "",
          "| 留下的人 | 選出門檻 (dx, dy, 秒) | 訓練 F1 | 舊頭轉 | 只用視線 | 頭轉 OR 視線 |", "|---|---|---|---|---|---|"]
    for x in res["loso"]:
        L.append(f"| {x['person']} | {x['cfg']} | {x['train_f1']:.3f} | {_fmt(x['head'])} | {_fmt(x['gaze'])} | {_fmt(x['or'])} |")
    L += ["", "格式：命中數/事件數（命中率） | 延遲中位數秒 | 誤報次數 / 看路時數 = 每小時誤報。", ""]
    dg = diagnostics(recs)
    L += ["## 診斷：視線訊號本身分不分得開（逐幀，相對開機基準）", "",
          "| 時段 | 幀數 | 視線可用比例 | \\|dx\\| 中位數 | \\|dx\\| 90 百分位 | dx 中位數 | dy 中位數 | dy 90 百分位 |",
          "|---|---|---|---|---|---|---|---|"]
    for name, label in (("event", "分心事件（not_looking ≥1 秒）"), ("quiet", "看路段")):
        d = dg[name]
        L.append(f"| {label} | {d['frames']} | {d['gaze_ok']:.1%} | {d['absdx_p50']:.3f} | {d['absdx_p90']:.3f} | "
                 f"{d['dx_p50']:+.3f} | {d['dy_p50']:+.3f} | {d['dy_p90']:+.3f} |")
    L += ["", "看路段的基準漂移（每支錄影看路時 dx／dy 中位數；理想是 0，偏離越大代表開機 2 秒的基準越不代表之後的「看路」）：", ""]
    L += [f"- {stem}：dx {dx:+.3f}、dy {dy:+.3f}" for stem, dx, dy in dg["drift"]] + [""]
    L += ["## 門檻選擇次數", ""] + [f"- {c}：{k} 次" for c, k in res["counts"].most_common()] + [""]
    L += ["## 參考（非 LOSO，全部 6 人同批選同批評，僅供對照，會偏樂觀）", "",
          "| 規則 | 命中 | 延遲中位數 | 誤報 |", "|---|---|---|---|",
          f"| 舊頭轉 | {_fmt(res['head_all'])} |",
          f"| 舊頭轉＋看不到眼 | {_fmt(res['head_blind_all'])} |"]
    if res["default_all"]:
        L += [f"| 視線 brief 起始值 {DEFAULT_CFG} | {_fmt(res['default_all']['gaze'])} |",
              f"| 頭轉 OR 視線 起始值 {DEFAULT_CFG} | {_fmt(res['default_all']['or'])} |"]
    L += [f"| 視線 上車預設 {res['chosen']} | {_fmt(res['chosen_all']['gaze'])} |",
          f"| 頭轉 OR 視線 上車預設 {res['chosen']} | {_fmt(res['chosen_all']['or'])} |", ""]
    L += ["### 全部 48 組（全部人，頭轉 OR 視線）", "", "| dx | dy | 秒 | 命中率 | 每小時誤報 | 只視線命中率 | 只視線誤報/h |",
          "|---|---|---|---|---|---|---|"]
    for c in res["grid"]:
        g, o = res["grid_all"][c]["gaze"], res["grid_all"][c]["or"]
        L.append(f"| {c[0]:g} | {c[1]:g} | {c[2]:g} | {o['hit_rate']:.1%} | {o['fa_per_h']:.0f} | {g['hit_rate']:.1%} | {g['fa_per_h']:.0f} |")
    L += ["", "## 逐支錄影基本資料", "", "| 人 | 段 | fps | 事件數 | 看路段（分） | 視線基準 (h, v) | 視線可用比例 |", "|---|---|---|---|---|---|---|"]
    for r in recs:
        qs = sum(b - a for a, b in r.quiet) / r.fps / 60
        b = "無（校正未完成）" if r.baseline is None else f"({r.baseline[0]:.3f}, {r.baseline[1]:.3f})"
        L.append(f"| {r.person} | {r.stem} | {r.fps:.2f} | {len(r.events)} | {qs:.1f} | {b} | {r.gaze_ok.mean():.1%} |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description="視線分心規則 LOSO 離線評估")
    ap.add_argument("--features", default="ml/data/features_dmd_distraction_gaze")
    ap.add_argument("--annotations", default=str(ANN_ROOT))
    ap.add_argument("--report", default="ml/reports/gaze_rule_eval.md")
    ap.add_argument("--json", default="ml/reports/gaze_rule_eval.json")
    args = ap.parse_args()
    recs, missing = [], []
    for p in sorted(Path(args.features).glob("*/*.csv")):
        r = load_recording(p, Path(args.annotations))
        (recs.append(r) if r is not None else missing.append(p.stem))
    if not recs:
        raise SystemExit("沒有可用的錄影")
    res = evaluate(recs)
    Path(args.report).write_text(render_report(res, recs, args.features, missing), encoding="utf-8")
    lp = res["loso_pooled"]
    Path(args.json).write_text(json.dumps({
        "chosen": res["chosen"], "counts": {str(k): v for k, v in res["counts"].items()},
        "loso_pooled": {k: summarize(v) for k, v in lp.items()},
        "loso": [{"person": x["person"], "cfg": x["cfg"], **{k: summarize(x[k]) for k in ("head", "gaze", "or", "or_blind", "head_blind")}}
                 for x in res["loso"]],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    for k in ("head", "gaze", "or", "head_blind", "or_blind"):
        print(k, _fmt(lp[k]))
    print("chosen", res["chosen"], dict(res["counts"]))


if __name__ == "__main__":
    main()
