"""疲勞程度層（KSS 等級）的特徵與校正：全部是純函式，方便測試。

比喻：把一支 60 秒的臉部訊號錄影，濃縮成一張「體檢表」（PERCLOS、閉眼次數…），
再交給分類器判斷「清醒／有點累／很睏」。這個檔只負責「做體檢表」與「定基準」，不碰模型。
所有「秒」都用 sidecar 的 source_fps 換成幀數，不寫死 30。
"""

import csv
import json
from pathlib import Path

import numpy as np

from src.detectors.fatigue_features import MIN_CLOSED_MOUTH_MAR

WARMUP_SKIP_FRAMES = 65        # 丟掉每支 CSV 開頭的 65 幀（校正／暖機期，與既有管線一致）
WINDOW_SECONDS = 60.0
STRIDE_SECONDS = 10.0
MIN_USABLE_RATIO = 0.7         # 可用幀 < 70% 的視窗丟掉
REF_SECONDS = 60.0             # cross 校正：取清醒影片前 60 秒
REF_MIN_SAMPLES = 15           # 可信幀少於這個數就不算基準（同 train_stats_lr.WHOLE_REF_MIN_SAMPLES）
MIN_CLOSURE_FRAMES = 2         # 閉眼事件最短 2 幀（1 幀的跳動視為雜訊，不算一次閉眼）
CLOSED_THR = 0.7               # EAR_norm < 0.7 視為閉眼（PERCLOS 主版）
CLOSED_THR_LOOSE = 0.8         # PERCLOS 寬鬆版
LONG_CLOSURE_SECONDS = 0.5     # 「長閉眼」門檻（秒）
YAWN_MAR_NORM = 2.5            # MAR_norm 超過此值視為嘴張大（同 settings 預設 mar_ratio；本任務未指定，沿用既有值）
YAWN_SECONDS = 1.0             # 嘴張大持續 >= 1 秒才算一次哈欠
LABEL_TO_LEVEL = {"kss0": 0, "kss5": 1, "kss10": 2}
LEVEL_NAMES = ("清醒", "有點累", "很睏")
VIDEO_STEMS = ("0", "5", "10")

FEATURE_NAMES = [
    "perclos", "perclos_08", "closures_per_min", "mean_closure_s", "max_closure_s", "long_closures",
    "ear_norm_mean", "ear_norm_std", "yawns_per_min", "pitch_std", "unusable_ratio",
]


def sec_to_frames(seconds: float, fps: float) -> int:
    """秒 -> 幀數（四捨五入、至少 1）。為什麼：手機影片 fps 常是 24／29.97，不能寫死 30。"""
    return max(1, int(round(seconds * fps)))


def runs(mask) -> list[int]:
    """布林序列中，每一段連續 True 的長度（幀數）。"""
    out, cur = [], 0
    for v in np.asarray(mask, bool):
        if v:
            cur += 1
        elif cur:
            out.append(cur)
            cur = 0
    if cur:
        out.append(cur)
    return out


def load_video(csv_path: Path) -> dict:
    """讀 CSV＋同名 json sidecar，回 {欄位名: ndarray, '_meta': sidecar dict}。空字串補 NaN（舊 CSV 缺欄）。"""
    csv_path = Path(csv_path)
    with csv_path.open(newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [[float(x) if x != "" else float("nan") for x in r] for r in reader if r]
    arr = np.asarray(rows, float).reshape(len(rows), len(header))
    data = {name: arr[:, i] for i, name in enumerate(header)}
    meta = json.loads(csv_path.with_suffix(".json").read_text(encoding="utf-8"))
    data["_meta"] = meta
    return data


def sensor_masks(raw: dict) -> tuple[np.ndarray, np.ndarray]:
    """回 (眼睛可用, 嘴巴可用)：各自只看自己的旗標（eye_available／mouth_available），有 face_found 欄就也要為 1。
    為什麼分開：眼睛可用但嘴被手遮住時，閉眼資訊不該被一起丟掉（打哈欠常伴隨手遮嘴）。沿用既有管線的可信旗標，不自己發明。"""
    eye = np.asarray(raw["eye_available"]) == 1
    mouth = np.asarray(raw["mouth_available"]) == 1
    if "face_found" in raw:
        ff = np.asarray(raw["face_found"]) == 1
        eye, mouth = eye & ff, mouth & ff
    return eye, mouth


def usable_mask(raw: dict) -> np.ndarray:
    """總可用幀＝眼睛可用且嘴巴可用。只用在「視窗丟棄規則」與 unusable_ratio 特徵（可用率 < 70% 的視窗丟掉）。"""
    eye, mouth = sensor_masks(raw)
    return eye & mouth


def compute_reference(raw: dict, fps: float, seconds: float = REF_SECONDS, skip: int = WARMUP_SKIP_FRAMES) -> tuple[float, float]:
    """cross 校正的基準：清醒影片「丟掉暖機後的前 seconds 秒」可信幀的 EAR 第 80 百分位、MAR 第 20 百分位（MAR 設下限）。
    為什麼 80／20：睜眼時 EAR 偏高、閉嘴時 MAR 偏低，百分位比最大最小值耐雜訊（算法同 StartupCalibrator）。
    可信幀不足 -> ValueError（呼叫端排除該受試者）。"""
    n = sec_to_frames(seconds, fps)
    sl = slice(skip, skip + n)
    eye = (np.asarray(raw["eye_available"])[sl] == 1)
    mouth = (np.asarray(raw["mouth_available"])[sl] == 1)
    if "face_found" in raw:
        ff = np.asarray(raw["face_found"])[sl] == 1
        eye, mouth = eye & ff, mouth & ff
    if eye.sum() < REF_MIN_SAMPLES or mouth.sum() < REF_MIN_SAMPLES:
        raise ValueError(f"可信幀不足（眼 {int(eye.sum())}、嘴 {int(mouth.sum())}，需 >= {REF_MIN_SAMPLES}）")
    ear = (np.asarray(raw["left_ear"])[sl][eye] + np.asarray(raw["right_ear"])[sl][eye]) / 2
    mar = np.asarray(raw["mar"])[sl][mouth]
    return float(np.percentile(ear, 80)), max(float(np.percentile(mar, 20)), MIN_CLOSED_MOUTH_MAR)


def norm_signals(raw: dict, mode: str, ref: tuple[float, float] | None = None) -> tuple[np.ndarray, np.ndarray]:
    """回 (EAR_norm, MAR_norm)。cross／own60s：基準由外部給（cross＝該受試者清醒影片的，own60s＝該影片自己的前 60 秒）；cross：用外部給的基準（該受試者清醒影片）重算；own2s：用 CSV 原本的 *_norm（各自開頭 2 秒校正）。
    EAR_norm＝左右眼各自正規化後取平均。"""
    if mode in ("cross", "own60s"):
        if ref is None:
            raise ValueError(f"{mode} 模式必須給基準 ref")
        open_ref, mar_ref = ref
        ear = ((np.asarray(raw["left_ear"]) + np.asarray(raw["right_ear"])) / 2) / open_ref
        return ear, np.asarray(raw["mar"]) / mar_ref
    if mode == "own2s":
        return (np.asarray(raw["left_ear_norm"]) + np.asarray(raw["right_ear_norm"])) / 2, np.asarray(raw["mar_norm"], float)
    raise ValueError(f"未知校正模式：{mode}")


def window_features(ear_norm, mar_norm, pitch, pose_ok, eye_ok, mouth_ok, fps: float) -> dict:
    """一個視窗的體檢表（純函式）。所有輸入長度相同＝視窗幀數。
    眼睛特徵只看 eye_ok 的幀、哈欠只看 mouth_ok 的幀；不可用的幀不計入任何事件（會把連續閉眼切斷）。
    PERCLOS 分母＝眼睛可用幀數；每分鐘次數的分母＝視窗實際秒數。unusable_ratio＝眼或嘴任一不可用的幀比例。
    閉眼事件最短 MIN_CLOSURE_FRAMES 幀。"""
    ear = np.asarray(ear_norm, float)
    mar = np.asarray(mar_norm, float)
    eye = np.asarray(eye_ok, bool)
    mouth = np.asarray(mouth_ok, bool)
    n = len(ear)
    minutes = n / fps / 60.0
    n_eye = int(eye.sum())
    closed = eye & (ear < CLOSED_THR)
    closed_loose = eye & (ear < CLOSED_THR_LOOSE)
    ev = [r / fps for r in runs(closed) if r >= MIN_CLOSURE_FRAMES]   # 每次閉眼的秒數
    yawn = [r / fps for r in runs(mouth & (mar > YAWN_MAR_NORM)) if r / fps >= YAWN_SECONDS]
    ear_u = ear[eye]
    pose_use = eye & np.asarray(pose_ok, bool) & np.isfinite(np.asarray(pitch, float))
    return {
        "perclos": float(closed.sum() / n_eye) if n_eye else 0.0,
        "perclos_08": float(closed_loose.sum() / n_eye) if n_eye else 0.0,
        "closures_per_min": len(ev) / minutes,
        "mean_closure_s": float(np.mean(ev)) if ev else 0.0,
        "max_closure_s": float(max(ev)) if ev else 0.0,
        "long_closures": float(sum(1 for d in ev if d > LONG_CLOSURE_SECONDS)),
        "ear_norm_mean": float(ear_u.mean()) if n_eye else 0.0,
        "ear_norm_std": float(ear_u.std()) if n_eye else 0.0,
        "yawns_per_min": len(yawn) / minutes,
        "pitch_std": float(np.asarray(pitch, float)[pose_use].std()) if pose_use.sum() >= 2 else 0.0,
        "unusable_ratio": float(1.0 - (eye & mouth).sum() / n),
    }


def video_windows(raw: dict, mode: str, ref: tuple[float, float] | None = None, *,
                  skip: int = WARMUP_SKIP_FRAMES, window_s: float = WINDOW_SECONDS,
                  stride_s: float = STRIDE_SECONDS, min_usable: float = MIN_USABLE_RATIO,
                  exclude_ref_segment: bool = False):
    """一支影片 -> (特徵 dict 清單, 總視窗數, 可用幀不足丟掉數, 因落在基準段而不評估的視窗數)。幀數由 sidecar 的 source_fps 換算。
    exclude_ref_segment：起點落在「基準段（暖機後前 REF_SECONDS 秒）」內的視窗不進評估（自己校正自己的那段不能自己評分）。
    cross 只對 kss0 設 True；own60s 對每支影片都設 True。"""
    fps = float(raw["_meta"]["source_fps"])
    wf, sf = sec_to_frames(window_s, fps), sec_to_frames(stride_s, fps)
    ref_frames = sec_to_frames(REF_SECONDS, fps)
    ear, mar = norm_signals(raw, mode, ref)
    eye, mouth = sensor_masks(raw)
    pitch = np.asarray(raw["pitch"], float) if "pitch" in raw else np.full(len(ear), np.nan)
    pose = np.asarray(raw["pose_available"]) == 1 if "pose_available" in raw else np.zeros(len(ear), bool)
    ear, mar, eye, mouth, pitch, pose = (a[skip:] for a in (ear, mar, eye, mouth, pitch, pose))
    feats, total, dropped, excl = [], 0, 0, 0
    for s in range(0, len(ear) - wf + 1, sf):
        total += 1
        if exclude_ref_segment and s < ref_frames:
            excl += 1
            continue
        sl = slice(s, s + wf)
        if (eye[sl] & mouth[sl]).mean() < min_usable:
            dropped += 1
            continue
        feats.append(window_features(ear[sl], mar[sl], pitch[sl], pose[sl], eye[sl], mouth[sl], fps))
    return feats, total, dropped, excl
