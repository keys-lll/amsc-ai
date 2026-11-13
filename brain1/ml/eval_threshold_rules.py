"""離線評估「實際上車的門檻規則」（2026-10-03 必修 4，批判報告 P1-1）。

比喻：上車的警示器其實是「規則」（EAR 低於門檻連續 0.5 秒＝睏、MAR 高於門檻連續 1.2 秒＝哈欠），
疲勞指數模型只是儀表上的指針。過去只給指針考過試；這支腳本讓警示器也坐下來考一次，
考卷是已經抽好、標籤乾淨的 DMD 與 FL3D 特徵 CSV，逐幀把規則重放一遍，再和已部署模型（同一份 CSV）並列。

只讀資料：不訓練、不抽特徵、不改模型檔。標籤一律用現成載入函式（ml.dmd_annotations／ml.fl3d_annotations／
ml.multi_dataset.load_raw），含「CSV 第 i 列＝影片第 i+5 幀」的暖機偏移（raw["_frame_idx"]）。

用法：  python -m ml.eval_threshold_rules            # 寫 ml/reports/threshold_rules_eval.md
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from config.settings import CalibrationConfig, DetectionThresholds
from ml.dmd_annotations import CLOSE_TYPE, YAWN_PREFIX, face_total_frames, load_frame_labels
from ml.fl3d_annotations import fl3d_awake_frames, frame_label_arrays, load_fl3d_frame_labels
from ml.multi_dataset import (DEFAULT_DMD_ANNOTATIONS, DEFAULT_FL3D_ANNOTATIONS, DEFAULT_ROOTS,
                              FL3D_MAX_FRAME_OVERRUN, _Skip, load_raw)
from ml.route9_eval import EVENT_MIN_FRAMES, QUIET_MIN_FRAMES
from ml.experiments.route7_compare import runs
from src.detectors.duration_gate import TemporalHysteresisGate
from src.detectors.fatigue_features import CSV_COLUMNS, DEFAULT_CLOSED_MOUTH_MAR, DEFAULT_OPEN_EYE_EAR, FrameFeatures, WINDOW_FRAMES
from src.integrations.ai_agent_client import SENSOR_BLIND_SECONDS  # noqa: F401  （報告註記用：感測器失效規則不在本評估範圍）

REPORT_PATH = Path(__file__).parent / "reports" / "threshold_rules_eval.md"
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "fatigue_stats_lr.json"

# 事件／清醒段定義（與 route9_eval 附錄 B 同一組幀數常數，但改用「秒」計，因為 DMD 29.76 fps、FL3D 25 fps）
EVENT_MIN_S = 0.5        # 事件＝連續 >= 0.5 秒（約 15 幀）閉眼／哈欠標註
QUIET_MIN_S = 10.0       # 清醒段＝連續 >= 10 秒（約 300 幀）沒有閉眼／哈欠標註
URGENT_DURATION_S = 2.0  # 判斷端 brain2/decision.py：duration_sec > 2 才升 urgent
EAR_REOPEN_MARGIN = DetectionThresholds().ear_reopen_margin
STRATA = ((0.5, 1.0), (1.0, 2.0), (2.0, math.inf))   # 事件長度分層（秒）
INDEX_ALARM = 50       # 模型「疲勞指數 >= 50」當另一種警示定義
QUIET_MARGIN_S = 1.0   # 清醒段頭尾各縮 1 秒再計誤報：標註邊界有 ±1 秒的誤差，邊界附近的警示多半是標註時間差，不是真誤報


# ----------------------------------------------------------------------------- 規則重放
def first_calibrated_row(raw: dict) -> int | None:
    """上車校正完成後第一列的列號；整支都沒校正成功回 None。
    為什麼用這個判斷：抽特徵時，校正完成前 CSV 的 open_eye_ear／closed_mouth_mar 是預設值 0.30／0.24，
    校正完成後（StartupCalibrator 取開頭乾淨 2 秒）才換成這位駕駛的值；上車時校正期間不送任何警示，
    且校正完成當下偵測器與分類器都會 reset，所以重放從這一列才開始。"""
    changed = (np.abs(np.asarray(raw["open_eye_ear"]) - DEFAULT_OPEN_EYE_EAR) > 1e-9) | \
              (np.abs(np.asarray(raw["closed_mouth_mar"]) - DEFAULT_CLOSED_MOUTH_MAR) > 1e-9)
    idx = np.flatnonzero(changed)
    return int(idx[0]) if len(idx) else None


def row_thresholds(raw: dict, j: int, th: DetectionThresholds | None = None, cal: CalibrationConfig | None = None):
    """第 j 列使用的 (EAR 門檻, MAR 門檻)。與 StartupCalibrator._build_result 同一式：
    EAR 門檻 = clip(open_eye_ear × 0.72, 0.10, 0.35)；MAR 門檻 = clip(closed_mouth_mar × 2.5, 0.35, 0.80)；
    該項沒校正成功（CSV 仍是預設值）就用 settings 的預設門檻 0.25／0.60。
    近似：CSV 只存「左右眼平均」的睜眼 EAR，上車實際是左右眼各自一個門檻。"""
    th = th or DetectionThresholds()
    cal = cal or CalibrationConfig()
    oe, cm = float(raw["open_eye_ear"][j]), float(raw["closed_mouth_mar"][j])
    ear = th.ear_threshold if abs(oe - DEFAULT_OPEN_EYE_EAR) <= 1e-9 else float(np.clip(oe * cal.ear_threshold_ratio, cal.ear_threshold_min, cal.ear_threshold_max))
    mar = th.mar_threshold if abs(cm - DEFAULT_CLOSED_MOUTH_MAR) <= 1e-9 else float(np.clip(cm * cal.mar_threshold_ratio, cal.mar_threshold_min, cal.mar_threshold_max))
    return ear, mar


@dataclass
class RuleOutput:
    drowsy: np.ndarray      # is_drowsy 旗標（眼睛可用且閘門啟動）；對應 payload 的 drowsiness detected=True
    urgent: np.ndarray      # 旗標連續成立使 duration_sec > 2（判斷端升 urgent 的條件）
    yawn: np.ndarray        # is_yawning 旗標（嘴可用且閘門啟動）


def replay_rules(raw: dict, c0: int, th: DetectionThresholds | None = None, cal: CalibrationConfig | None = None) -> RuleOutput:
    """把上車的兩條門檻規則逐幀重放（同一個 TemporalHysteresisGate、同一組時間參數，時鐘用 CSV 的 t）。
    眼睛：兩眼 EAR 都 < 門檻連續 0.5 s 觸發；兩眼都 > 門檻 + 0.03 連續 0.3 s 才解除。眼睛不可用（eye_available=0 或沒臉）→ 閘門暫停（超過 0.4 s 重置），旗標視為 False。
    嘴：MAR > 門檻連續 1.2 s 觸發；< 門檻 − 0.05 連續 0.4 s 解除。
    urgent：drowsy 旗標連續成立，duration_sec = 0.5 + 已持續秒數（ContinuousDetectionTimer 的語意）> 2 s。
    近似（寫進報告）：沒有單眼模式（CSV 沒存左右眼各自可用旗標）、沒有頭姿規則（inattention）。"""
    th = th or DetectionThresholds()
    t = np.asarray(raw["t"], float)
    n = len(t)
    now = [0.0]
    clock = lambda: now[0]  # noqa: E731
    eye_gate = TemporalHysteresisGate(th.ear_duration_seconds, th.ear_recovery_seconds, clock)
    mouth_gate = TemporalHysteresisGate(th.mar_duration_seconds, th.mar_recovery_seconds, clock)
    drowsy, urgent, yawn = np.zeros(n, bool), np.zeros(n, bool), np.zeros(n, bool)
    run_start = None
    for j in range(c0, n):
        now[0] = float(t[j])
        face = float(raw["face_found"][j]) == 1.0
        ear_thr, mar_thr = row_thresholds(raw, j, th, cal)
        if face and float(raw["eye_available"][j]) == 1.0:
            le, re_ = float(raw["left_ear"][j]), float(raw["right_ear"][j])
            drowsy[j] = eye_gate.update(le < ear_thr and re_ < ear_thr,
                                        le > ear_thr + EAR_REOPEN_MARGIN and re_ > ear_thr + EAR_REOPEN_MARGIN)
        else:
            eye_gate.pause(th.observation_gap_reset_seconds)
        if face and float(raw["mouth_available"][j]) == 1.0:
            mar = float(raw["mar"][j])
            yawn[j] = mouth_gate.update(mar > mar_thr, mar < mar_thr - th.mar_close_margin)
        else:
            mouth_gate.pause(th.observation_gap_reset_seconds)
        # urgent：旗標「連續」成立才累計（detected=False 一幀就讓 ContinuousDetectionTimer 歸零）
        if drowsy[j]:
            if run_start is None:
                run_start = float(t[j])
            urgent[j] = th.ear_duration_seconds + (float(t[j]) - run_start) > URGENT_DURATION_S
        else:
            run_start = None
    return RuleOutput(drowsy=drowsy, urgent=urgent, yawn=yawn)


@dataclass
class ModelOutput:
    rows: np.ndarray        # 有輸出預測的列號
    label: np.ndarray       # 該次預測的類別（字串）
    index: np.ndarray       # fatigue_index（0–100）


def replay_model(raw: dict, c0: int, model_path: Path = MODEL_PATH) -> ModelOutput:
    """已部署模型（StatsLRClassifier，視窗 90、stride 8、跨度與可信檢查全走上車程式）逐幀餵 CSV。
    CSV 的 9 欄正規化特徵就是上車即時算的（抽特徵時用上車校正器）；從 c0 起餵（校正完成時上車會 reset 分類器）。"""
    from src.detectors.fatigue_classifier import StatsLRClassifier
    clf = StatsLRClassifier(model_path)
    if not clf.available:
        raise RuntimeError(f"on-car classifier unavailable: {clf.fallback_reason}")
    rows, labels, idx = [], [], []
    for j in range(c0, len(raw["t"])):
        pred = clf.push(FrameFeatures(**{c: float(raw[c][j]) for c in CSV_COLUMNS}))
        if pred is not None:
            rows.append(j)
            labels.append(pred.label)
            idx.append(pred.fatigue_index)
    return ModelOutput(np.array(rows, int), np.array(labels, dtype=object), np.array(idx, float))


# ----------------------------------------------------------------------------- 錄影載入（沿用現成標籤函式）
@dataclass
class Recording:
    dataset: str
    person: str
    name: str
    csv: Path
    raw: dict
    close: np.ndarray       # 逐列：閉眼標註（DMD eyes_state/close；FL3D microsleep）
    yawn: np.ndarray        # 逐列：哈欠標註
    awake: np.ndarray       # 逐列：可算清醒段（DMD 全 True；FL3D＝alert，眨眼縫隙補齊）
    c0: int | None = None
    rules: RuleOutput | None = None
    model: ModelOutput | None = None
    in_training: bool | None = None


def load_dmd(root: Path | None = None, ann_dir: Path | None = None):
    """DMD 逐幀標註＋特徵 CSV。略過規則與 ml.multi_dataset._load_dmd 相同（沒標註、標註幀數與影片差太多）。回 (錄影清單, 略過清單)。"""
    root = Path(root or DEFAULT_ROOTS["dmd"])
    ann_dir = Path(ann_dir or DEFAULT_DMD_ANNOTATIONS)
    out, skipped = [], []
    if not root.is_dir():
        return out, [(str(root), "資料夾不存在")]
    for pdir in sorted(d for d in root.iterdir() if d.is_dir()):
        for c in sorted(pdir.glob("*.csv")):
            stem = c.stem[len("normal_"):] if c.stem.startswith("normal_") else c.stem
            ann = ann_dir / pdir.name / f"{stem}.json"
            try:
                raw = load_raw(c)
                if not ann.exists():
                    raise _Skip(f"沒有標註 {ann}")
                total = face_total_frames(ann)
                n_rows = int(raw["_n_frames"])
                if total is not None and abs(total - n_rows) > max(10, 0.02 * n_rows):
                    raise _Skip(f"標註與影片幀數不符（json {total} vs csv {n_rows}）")
                labels = load_frame_labels(ann, raw["_n_frames"])
            except _Skip as e:
                skipped.append((str(c), str(e)))
                continue
            except (KeyError, ValueError) as e:
                skipped.append((str(c), f"標註讀取失敗 {type(e).__name__}: {e}"))
                continue
            fi = raw["_frame_idx"]            # CSV 第 i 列＝影片原始第 i+暖機 幀；標籤用原始幀號
            n = len(fi)
            close = labels[CLOSE_TYPE][fi] > 0 if CLOSE_TYPE in labels else np.zeros(n, bool)
            yawn = np.zeros(n, bool)
            for k, v in labels.items():
                if k.startswith(YAWN_PREFIX):
                    yawn |= np.asarray(v)[fi] > 0
            out.append(Recording("dmd", pdir.name, stem, c, raw, close, yawn, np.ones(n, bool)))
    return out, skipped


def load_fl3d(root: Path | None = None, ann_path: Path | None = None):
    """FL3D（NITYMED 影片）逐幀標註＋特徵 CSV；略過規則同 ml.multi_dataset._load_nitymed_fl3d。回 (錄影清單, 略過清單)。"""
    root = Path(root or DEFAULT_ROOTS["nitymed_fl3d"])
    ann_path = Path(ann_path or DEFAULT_FL3D_ANNOTATIONS)
    out, skipped = [], []
    try:
        videos = load_fl3d_frame_labels(ann_path)
    except (OSError, ValueError) as e:
        return out, [(str(ann_path), f"FL3D 標註讀取失敗 {type(e).__name__}: {e}")]
    for video in sorted(videos):
        csvs = sorted((root / f"n_{video}").glob("*.csv"))
        if not csvs:
            skipped.append((video, "沒有特徵 CSV"))
            continue
        c = csvs[0]
        try:
            raw = load_raw(c)
        except _Skip as e:
            skipped.append((str(c), str(e)))
            continue
        if max(videos[video]) > raw["_n_frames"] + FL3D_MAX_FRAME_OVERRUN:
            skipped.append((str(c), "標註幀號超出影片幀數"))
            continue
        arrays = frame_label_arrays(videos[video], raw["_n_frames"])
        fi = raw["_frame_idx"]
        awake = fl3d_awake_frames(arrays)
        out.append(Recording("nitymed_fl3d", video, video, c, raw, arrays["microsleep"][fi] > 0, arrays["yawning"][fi] > 0, awake[fi]))
    return out, skipped


# ----------------------------------------------------------------------------- 事件／清醒段計分
def _runs_min(mask: np.ndarray, t: np.ndarray, min_s: float, c0: int):
    """連續 True 的區間 (起, 止不含)，長度 >= min_s 秒；起點在 c0 之前的丟掉（上車校正期間不會有警示）。"""
    out = []
    for a, b in runs(mask):
        if a < c0 or b - a < 2:
            continue
        if float(t[b - 1] - t[a]) >= min_s:
            out.append((a, b))
    return out


def _first_true(flag: np.ndarray, a: int, b: int):
    hit = np.flatnonzero(flag[a:b])
    return a + int(hit[0]) if len(hit) else None


def _edges(flag: np.ndarray, a: int, b: int) -> int:
    """區間 [a,b) 內「由 False 轉 True」的次數（區間起點之前已經是 True 的延續不算新誤報）。"""
    prev = np.concatenate([[False if a == 0 else bool(flag[a - 1])], flag[a:b - 1]]) if b > a else np.zeros(0, bool)
    return int(np.sum(flag[a:b] & ~prev))


def score_events(rec: Recording, grace_s: float = 0.0) -> list[dict]:
    """每個閉眼／哈欠事件一筆：各方法有沒有命中（事件期間內，容許事件結束後 grace_s 秒）、延遲秒數。
    命中＝事件 [起, 止] 內任一列警示成立；延遲＝第一次成立的時間 − 事件起點（旗標在事件開始前已經是 True 時延遲記 0）。"""
    t, raw = np.asarray(rec.raw["t"], float), rec.raw
    assert rec.c0 is not None and rec.rules is not None and rec.model is not None
    r, m = rec.rules, rec.model
    mrow_t = t[m.rows] if len(m.rows) else np.zeros(0)
    res = []
    for kind, mask, avail_col in (("drowsy", rec.close, "eye_available"), ("yawn", rec.yawn, "mouth_available")):
        for a, b in _runs_min(mask, t, EVENT_MIN_S, rec.c0):
            t_end = float(t[b - 1]) + grace_s
            b_g = int(np.searchsorted(t, t_end, side="right"))
            dur = float(t[b - 1] - t[a])
            ev = {"dataset": rec.dataset, "person": rec.person, "name": rec.name, "kind": kind, "duration_s": dur,
                  "avail_frac": float(np.mean(np.asarray(raw[avail_col])[a:b]) if b > a else 0.0), "methods": {}}

            def rule_hit(flag):
                j = _first_true(flag, a, b_g)
                return (j is not None, max(0.0, float(t[j] - t[a])) if j is not None else None)

            if kind == "drowsy":
                ev["methods"]["rule"] = rule_hit(r.drowsy)
                ev["methods"]["rule_urgent"] = rule_hit(r.urgent)
                lab, other = "drowsiness", None
            else:
                ev["methods"]["rule"] = rule_hit(r.yawn)
                ev["methods"]["rule_payload"] = rule_hit(r.yawn & ~r.drowsy)   # 一次只送一個訊號：同時閉眼時 drowsiness 優先，哈欠被蓋掉
                lab = "yawning"
            sel = (mrow_t >= t[a]) & (mrow_t <= t_end)
            idx = np.flatnonzero(sel)

            def model_hit(cond):
                k = [i for i in idx if cond(i)]
                return (bool(k), max(0.0, float(mrow_t[k[0]] - t[a])) if k else None)

            ev["n_model_preds"] = int(len(idx))
            ev["methods"]["model_label"] = model_hit(lambda i: m.label[i] == lab)
            ev["methods"]["model_index"] = model_hit(lambda i: m.index[i] >= INDEX_ALARM)
            res.append(ev)
    return res


def score_quiet(rec: Recording) -> list[dict]:
    """每段清醒段：長度（秒）與各方法的誤報次數（警示由 False 轉 True 的次數）。
    模型只算「視窗完整落在清醒段內」的預測（視窗＝最近 90 列），否則事件剛結束的 3 秒會被算成清醒段誤報。"""
    t = np.asarray(rec.raw["t"], float)
    assert rec.c0 is not None and rec.rules is not None and rec.model is not None
    r, m = rec.rules, rec.model
    quiet = rec.awake & ~rec.close & ~rec.yawn
    res = []
    for a0, b0 in _runs_min(quiet, t, QUIET_MIN_S, rec.c0):
        a = int(np.searchsorted(t, t[a0] + QUIET_MARGIN_S, side="left"))
        b = int(np.searchsorted(t, t[b0 - 1] - QUIET_MARGIN_S, side="right"))
        if b - a < 2:
            continue
        inside = (m.rows - (WINDOW_FRAMES - 1) >= a) & (m.rows < b)
        labs, idxs = m.label[inside], m.index[inside]

        def model_edges(flag):
            f = np.asarray(flag, bool)
            return int(np.sum(f & ~np.concatenate([[False], f[:-1]]))) if len(f) else 0

        res.append({"dataset": rec.dataset, "person": rec.person, "name": rec.name, "seconds": float(t[b - 1] - t[a]),
                    "fa": {"rule": _edges(r.drowsy, a, b), "rule_urgent": _edges(r.urgent, a, b),
                           "rule_yawn": _edges(r.yawn, a, b),
                           "model_label": model_edges(labs == "drowsiness"),
                           "model_label_yawn": model_edges(labs == "yawning"),
                           "model_index": model_edges(idxs >= INDEX_ALARM)}})
    return res


# ----------------------------------------------------------------------------- 統計與報告
def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """二項比例的 Wilson 95% 區間；n=0 回 (nan, nan)。小樣本時比「k/n ± 誤差」誠實。"""
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def hit_stats(events: list[dict], kind: str, method: str) -> dict:
    ev = [e for e in events if e["kind"] == kind and method in e["methods"]]
    hits = [e["methods"][method] for e in ev]
    k = sum(1 for h in hits if h[0])
    delays = np.array([h[1] for h in hits if h[0]], float)
    lo, hi = wilson(k, len(ev))
    return {"n": len(ev), "k": k, "rate": k / len(ev) if ev else float("nan"), "ci": (lo, hi),
            "delay_med": float(np.median(delays)) if len(delays) else float("nan"),
            "delay_p90": float(np.percentile(delays, 90)) if len(delays) else float("nan")}


def fa_stats(quiet: list[dict], key: str) -> dict:
    hours = sum(q["seconds"] for q in quiet) / 3600.0
    n = sum(q["fa"][key] for q in quiet)
    return {"count": n, "hours": hours, "per_hour": n / hours if hours > 0 else float("nan"), "segments": len(quiet)}


def _pct(s: dict) -> str:
    if not s["n"]:
        return "n/a（0）"
    return f"{s['rate']:.1%}（{s['k']}/{s['n']}；95% [{s['ci'][0]:.0%}, {s['ci'][1]:.0%}]）"


def _delay(s: dict) -> str:
    return "n/a" if math.isnan(s["delay_med"]) else f"{s['delay_med']:.2f} / {s['delay_p90']:.2f}"


def build_report(recs: list[Recording], skipped: list, uncalibrated: list, in_training_known: bool, grace_s: float) -> str:
    events = [e for r in recs for e in score_events(r, grace_s)]
    quiet = [q for r in recs for q in score_quiet(r)]
    datasets = [("dmd", "DMD"), ("nitymed_fl3d", "FL3D")]
    L = ["# 門檻規則離線評估（實際上車規則 ＋ TemporalHysteresisGate 逐幀重放，與已部署模型並列）", "",
         "- 產生：`python -m ml.eval_threshold_rules`（只讀資料；不訓練、不抽特徵、不改模型檔）。批判報告 P1-1：過去只評過疲勞指數模型，警示本身（門檻規則）在乾淨標籤上沒有任何成績。",
         f"- 重放的模型：`models/fatigue_stats_lr.json`（已部署的三＋一類統計量 LR，經 `StatsLRClassifier` 逐幀餵 CSV，視窗 90／stride 8，與上車同一份程式）。", ""]

    # ---- 資料與定義
    L += ["## 1. 資料與單位（所有數字都以此為準）", "",
          "| 資料集 | 錄影數 | 人數 | 錄影總長（小時） | 逐幀標籤來源 |", "|---|---|---|---|---|"]
    for key, name in datasets:
        rs = [r for r in recs if r.dataset == key]
        hrs = sum(float(r.raw["t"][-1] - r.raw["t"][r.c0]) for r in rs) / 3600.0
        who = f"{len({r.person for r in rs})} 位受試者" if key == "dmd" else f"{len(rs)} 支影片（駕駛身分未公開，同一人可能出現在多支）"
        src = "DMD 標註 json：eyes_state/close、yawning/*" if key == "dmd" else "FL3D annotations_all.json：microsleep、yawning、alert"
        L.append(f"| {name} | {len(rs)} | {who} | {hrs:.2f}（校正完成後） | {src} |")
    L += ["", f"- 略過／無法使用：{len(skipped)} 支（標註缺、幀數不符、CSV 壞）" + "".join(f"；`{Path(w).name}`：{why}" for w, why in skipped[:12])
          + f"；上車校正整支都沒完成：{len(uncalibrated)} 支" + "".join(f"（`{n}`）" for n in uncalibrated[:12]),
          "", "**定義**", "",
          f"- **事件（event）**：標註為閉眼（DMD `eyes_state/close`；FL3D `microsleep`）或哈欠（`yawning/*`／FL3D `yawning`）連續 >= {EVENT_MIN_S} 秒（約 {EVENT_MIN_FRAMES} 幀，同 route9 附錄 B 的 15 幀，改用秒計因為 DMD 29.76 fps、FL3D 25 fps）。起點在上車校正完成之前的事件不計（校正期間上車本來就不送警示）。",
          f"- **命中（hit）**：事件 [起, 止] 期間（+{grace_s:g} 秒寬限）內任一幀警示成立。**延遲（delay）**＝第一次成立的時間 − 事件起點，單位秒，只算有命中的事件，表中為 中位數 / 第 90 百分位。",
          f"- **清醒段（quiet segment）**：連續 >= {QUIET_MIN_S:g} 秒（約 {QUIET_MIN_FRAMES} 幀）沒有閉眼／哈欠標註；FL3D 另須為 alert（眨眼被移除造成的 <= 15 幀未標註縫隙用 `fl3d_awake_frames` 補齊，比附錄 B 只認 alert 幀寬鬆）。計誤報時頭尾各縮 {QUIET_MARGIN_S:g} 秒（標註邊界約有 ±1 秒時間差，邊界附近的警示多半是標註時間差而非真誤報），所以清醒總時數比標註長度少。",
          "- **誤報（false alarm）**：清醒段內警示由「無」轉「有」的次數（延續自清醒段之前的警示不算）；**每小時誤報次數**＝總次數 ÷ 清醒段總時數（小時）。",
          "- **規則 rule**：重放 `EyeDetector`／`MouthDetector` 的門檻規則。睏旗標＝兩眼 EAR 都 < 門檻連續 0.5 秒（解除：都 > 門檻+0.03 連續 0.3 秒）；哈欠旗標＝MAR > 門檻連續 1.2 秒（解除：< 門檻−0.05 連續 0.4 秒）；門檻＝clip(睜眼 EAR×0.72, 0.10, 0.35)／clip(閉嘴 MAR×2.5, 0.35, 0.80)，睜眼 EAR／閉嘴 MAR 取 CSV 內上車校正器在錄影開頭 2 秒量到的值。眼睛（嘴）不可用時閘門暫停、旗標視為無。",
          "- **規則 urgent（睏 ≥ 2 s）**：睏旗標連續成立使 `duration_sec`（＝0.5＋已持續秒數）> 2，即判斷端 `brain2/decision.py:36` 升 urgent 的條件。",
          "- **哈欠（含 payload）**：「payload 層」＝哈欠旗標成立且當下睏旗標不成立，因為大腦①一次只送一個訊號（睏優先於哈欠）。",
          "- **模型 model_label**：預測類別 == drowsiness（哈欠事件用 yawning）；**model_index**：疲勞指數 >= 50（指數＝100×(P睏＋0.5×P哈欠)，上車只當儀表指針，不觸發警示——這裡把它當警示只是為了並列）。模型預測每 8 幀一次、視窗 90 幀；事件命中看事件期間內的預測；清醒段誤報只算視窗完整落在清醒段內的預測。", ""]

    # ---- 主表：事件命中
    L += ["## 2. 事件層級命中率與延遲", "",
          "| 資料集 | 事件 | 方法 | 命中率（命中/事件數；95% Wilson 區間） | 延遲 中位數 / P90（秒） |", "|---|---|---|---|---|"]
    for key, name in datasets + [(None, "合併")]:
        evs = [e for e in events if key is None or e["dataset"] == key]
        for kind, kname, methods in (("drowsy", "睏（閉眼）", (("rule", "規則：EAR 0.5 s 旗標"), ("rule_urgent", "規則：持續 > 2 s（urgent）"), ("model_label", "模型：判睏"), ("model_index", "模型：指數≥50"))),
                                     ("yawn", "哈欠", (("rule", "規則：MAR 1.2 s 旗標"), ("rule_payload", "規則：旗標且未被睏蓋掉"), ("model_label", "模型：判哈欠"), ("model_index", "模型：指數≥50")))):
            for mkey, mname in methods:
                s = hit_stats(evs, kind, mkey)
                L.append(f"| {name} | {kname} | {mname} | {_pct(s)} | {_delay(s)} |")
    L += ["", "### 2.1 睏事件命中率依事件長度分層（規則旗標 vs 模型判睏）", "",
          "規則要 0.5 秒才觸發，所以剛好 0.5–1 秒的短事件本來就接近規則的反應極限；長事件才是真正的微睡眠。", "",
          "| 事件長度（秒） | 事件數 | 規則旗標 | 規則 urgent | 模型判睏 |", "|---|---|---|---|---|"]
    for lo, hi in STRATA:
        evs = [e for e in events if e["kind"] == "drowsy" and lo <= e["duration_s"] < hi]
        name = f"[{lo:g}, {hi:g})" if hi != math.inf else f">= {lo:g}"
        cells = [_pct(hit_stats(evs, "drowsy", m)) for m in ("rule", "rule_urgent", "model_label")]
        L.append(f"| {name} | {len(evs)} | " + " | ".join(cells) + " |")
    nopred = [e for e in events if e["n_model_preds"] == 0]
    L += ["", f"- **模型在事件期間完全沒有輸出**（視窗預熱、或視窗內不可用幀太多被可信檢查擋掉）：{len(nopred)}/{len(events)} 個事件（睏 {sum(1 for e in nopred if e['kind'] == 'drowsy')}、哈欠 {sum(1 for e in nopred if e['kind'] == 'yawn')}）；這些事件在模型欄一律算沒命中，這是上車實際行為（模型不可信時儀表退回只靠規則）。"]
    blind = [e for e in events if e["kind"] == "drowsy" and e["avail_frac"] < 0.5]
    if blind:
        bh = hit_stats(blind, "drowsy", "rule")
        L += ["", f"- **感測器看不到的睏事件**：{len(blind)}/{sum(1 for e in events if e['kind'] == 'drowsy')} 個睏事件期間「眼睛可用」的幀不到一半（低頭、頭轉太大、手遮、量測盲點），規則在這些事件的命中率為 {_pct(bh)}；"
              f"這類事件由本輪必修 1（臉／眼連續不可用 >= {SENSOR_BLIND_SECONDS:g} 秒改送 inattention）處理，不在本表的 drowsiness 規則範圍。"]

    # ---- 清醒段誤報
    L += ["", "## 3. 清醒段誤報（每小時誤報次數）", "",
          "| 資料集 | 清醒段數 | 清醒總時數（小時） | 規則：睏旗標 | 規則：睏 > 2 s（urgent） | 規則：哈欠旗標 | 模型：判睏 | 模型：判哈欠 | 模型：指數≥50 |", "|---|---|---|---|---|---|---|---|---|"]
    for key, name in datasets + [(None, "合併")]:
        qs = [q for q in quiet if key is None or q["dataset"] == key]
        cells = []
        for k in ("rule", "rule_urgent", "rule_yawn", "model_label", "model_label_yawn", "model_index"):
            s = fa_stats(qs, k)
            cells.append("n/a" if math.isnan(s["per_hour"]) else f"{s['per_hour']:.1f}（{s['count']} 次）")
        s0 = fa_stats(qs, "rule")
        L.append(f"| {name} | {s0['segments']} | {s0['hours']:.2f} | " + " | ".join(cells) + " |")
    L += ["", "- 單位：次／小時（括號內為總次數）。清醒段是「標註上沒有閉眼／哈欠」的片段，DMD 的清醒段包含講話、轉頭、伸手等真實駕駛動作，所以誤報不只來自 EAR 雜訊。",
          "- 誤報次數集中在少數錄影時，每小時數字會被拉高；請搭配下面的逐人／逐片數字判讀。", ""]
    per = {}
    for q in quiet:
        d = per.setdefault((q["dataset"], q["person"]), [0.0, 0, 0])
        d[0] += q["seconds"]
        d[1] += q["fa"]["rule"]
        d[2] += q["fa"]["rule_yawn"]
    top = sorted(per.items(), key=lambda kv: -(kv[1][1] / max(kv[1][0], 1)))[:5]
    L += ["| 誤報率最高的 5 位／支（規則睏旗標） | 清醒時數（小時） | 睏旗標誤報（次） | 哈欠旗標誤報（次） |", "|---|---|---|---|"]
    for (ds, who), (sec, fa, fy) in top:
        L.append(f"| {ds}:{who} | {sec / 3600:.2f} | {fa} | {fy} |")

    # ---- 限制
    L += ["", "## 4. 這份評估的限制（請連同數字一起講）", ""]
    if in_training_known:
        tr = [r for r in recs if r.in_training]
        L.append(f"- **模型在這批資料上是「訓練內（in-sample）」成績**：已部署模型就是用這批 DMD＋FL3D 訓練的（本評估的 {len(tr)}/{len(recs)} 支錄影有進訓練），"
                 "所以模型欄偏樂觀；規則沒有訓練參數（門檻來自上車校正與固定比例 0.72／2.5），不受此影響。因此「規則 vs 模型」的並列對模型有利；規則即使輸給樂觀的模型也不代表規則不能用，反過來規則贏才有意義。")
    else:
        L.append("- **模型在這批資料上是「訓練內」成績**（已部署模型用 DMD＋FL3D 訓練；本次未能重建訓練檔清單，無法逐支標示）。")
    L += ["- 校正：CSV 的睜眼 EAR／閉嘴 MAR 是上車校正器在錄影開頭取「第一個乾淨 2 秒」量到的；若錄影開頭駕駛已經在閉眼或打哈欠，上車也會被污染，這個真實限制已包含在數字裡。校正完成前的幀不計。",
          "- 近似 1：CSV 只存左右眼平均的睜眼 EAR，上車實際是左右眼各自一個門檻；也沒有單眼模式（一眼被遮時 1.5 倍時間）。近似 2：沒有重放頭姿規則（inattention），所以「哈欠被頭姿訊號蓋掉」沒有算進 payload 層。",
          "- 事件與人不獨立：同一位受試者的多個事件、同一支影片的多個清醒段彼此相關；FL3D 同一位駕駛可能出現在多支影片。區間只是粗略參考，不是跨駕駛保證。",
          "- 標籤本身的限制：FL3D 的眨眼幀被移除（沒標籤）；載入時標註與影片幀數不符的錄影會依 `ml.multi_dataset` 的規則略過（本次略過數見第 1 節）。**清醒段誤報有一部分其實是「量測確實閉眼、但標註沒標閉眼」**（例如 DMD gZ-33 某段 EAR 0.03 卻沒有 close 標註，疑為標註缺漏或時間錯位）——規則旗標成立的定義就是兩眼 EAR 連續低於門檻，所以每一次誤報都是量測與標註不一致，無法單靠這份資料分辨是規則誤報還是標註缺漏；請把誤報率當成「上限」。",
          "- 清醒段很短：兩個資料集合計只有約 0.2 小時（十幾分鐘）（來源是以事件為主的疲勞資料，不是長時間清醒駕駛），每小時誤報次數是由少數幾十次外推而來，**不能當成實車長途的誤報率**；它的用途是相對比較（規則 vs 模型）與找出誤報集中在哪些受試者，不是實車誤報率的保證。",
          "- 本評估不含 DMD distraction 子集與 UTA；也不評判斷端（brain2）的整體警示，只評大腦①送出的 drowsiness／yawning 訊號。", ""]
    return "\n".join(L)


# ----------------------------------------------------------------------------- 主程式
def training_files() -> set[str] | None:
    """已部署模型實際用到的 CSV（重建：以部署時的來源與基準模式讀取，只讀資料、不訓練）。失敗回 None。"""
    try:
        import json
        from ml.multi_dataset import build_windows
        meta = json.loads(MODEL_PATH.read_text())["meta"]
        _, _, _, m = build_windows(meta["sources"], reference=meta["reference_mode"])
        return {str(Path(u["file"]).resolve()) for u in m["used"]}
    except Exception as e:  # noqa: BLE001 重建失敗不能擋住主評估
        print(f"（無法重建訓練檔清單：{type(e).__name__}: {e}）")
        return None


def evaluate_all(grace_s: float = 0.0, mark_training: bool = True):
    recs, skipped = [], []
    for loader in (load_dmd, load_fl3d):
        r, s = loader()
        recs += r
        skipped += s
    import logging
    logging.getLogger("src.detectors.fatigue_classifier").setLevel(logging.ERROR)   # 視窗不可信的警告每幀都會印，離線評估不需要
    train = training_files() if mark_training else None
    usable, uncal = [], []
    for r in recs:
        r.c0 = first_calibrated_row(r.raw)
        if r.c0 is None:
            uncal.append(r.name)
            continue
        r.rules = replay_rules(r.raw, r.c0)
        r.model = replay_model(r.raw, r.c0)
        r.in_training = (str(r.csv.resolve()) in train) if train is not None else None
        usable.append(r)
    return usable, skipped, uncal, train is not None


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="門檻規則（上車）離線評估，與已部署模型並列")
    ap.add_argument("--out", default=str(REPORT_PATH))
    ap.add_argument("--grace-s", type=float, default=0.0, help="事件結束後多容許幾秒內的警示算命中（預設 0）")
    ap.add_argument("--no-training-mark", action="store_true", help="不重建訓練檔清單（較快；報告不逐支標示 in-sample）")
    a = ap.parse_args(argv)
    recs, skipped, uncal, known = evaluate_all(a.grace_s, not a.no_training_mark)
    text = build_report(recs, skipped, uncal, known, a.grace_s)
    Path(a.out).write_text(text, encoding="utf-8")
    print(f"寫入 {a.out}（{len(recs)} 支錄影）")


if __name__ == "__main__":
    main()
