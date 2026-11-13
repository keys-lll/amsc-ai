"""視窗統計量（路二，2026-10-02新增）：訓練腳本與即時推論共用的唯一定義。

比喻：把 3 秒的逐幀訊號「壓縮成 10 個體檢數字」（像對訊號算 RMS、事件計數），
再交給簡單的線性模型。訓練與上車必須用同一份程式，數字才對得上，所以抽到這裡。
"""

import numpy as np

from src.detectors.fatigue_features import FEATURE_COLUMNS

FPS = 30
EAR_CLOSED = 0.72   # ear_n 低於此值視為閉眼
MAR_OPEN = 2.5      # mar_n 高於此值視為嘴張大
MIN_RUN = 2         # 連續閉眼 >= 2 幀才算一次事件（濾掉單幀雜訊）
FEATURE_NAMES = ["perclos", "closure_per_min", "mean_closure_s", "max_closure_s",
                 "ear_mean", "ear_std", "mar_open_frac", "pitch_std", "yaw_std", "roll_std"]

_C = {n: i for i, n in enumerate(FEATURE_COLUMNS)}


def _runs(mask):
    """回傳 mask 中每段連續 True 的長度。"""
    out, run = [], 0
    for v in mask:
        if v:
            run += 1
        else:
            if run:
                out.append(run)
            run = 0
    if run:
        out.append(run)
    return out


def window_features(window: np.ndarray, fps: float = FPS) -> np.ndarray:
    """window: (幀數, 9)，欄位依 FEATURE_COLUMNS。統計量只在旗標為 1 的幀上算（旗標 0 的值是垃圾）。回 10 維。"""
    window = np.asarray(window, float)
    ear_n = (window[:, _C["left_ear_norm"]] + window[:, _C["right_ear_norm"]]) / 2
    mar_n = window[:, _C["mar_norm"]]
    eye_ok = window[:, _C["eye_available"]] == 1
    mouth_ok = window[:, _C["mouth_available"]] == 1
    pose_ok = window[:, _C["pose_available"]] == 1
    closed = (ear_n < EAR_CLOSED) & eye_ok          # 旗標 0 的幀不算閉眼，也會切斷 run
    runs = [r for r in _runs(closed) if r >= MIN_RUN]
    n_eye = max(int(eye_ok.sum()), 1)
    ear_v = ear_n[eye_ok]

    def std(col):  # 只用「視窗內標準差」：平均值帶著駕駛坐姿資訊，會變成個人捷徑
        a = window[:, _C[col]][pose_ok]
        return float(a.std()) if len(a) > 1 else 0.0

    return np.array([
        float(closed.sum()) / n_eye,                                   # PERCLOS
        len(runs) / (len(ear_n) / fps / 60.0),                          # 閉眼事件數/分鐘
        float(np.mean(runs)) / fps if runs else 0.0,                    # 平均閉眼長度(秒)
        float(max(runs)) / fps if runs else 0.0,                        # 最長閉眼(秒)
        float(ear_v.mean()) if len(ear_v) else 0.0,
        float(ear_v.std()) if len(ear_v) > 1 else 0.0,
        float(((mar_n > MAR_OPEN) & mouth_ok).sum()) / max(int(mouth_ok.sum()), 1),
        std("pitch"), std("yaw"), std("roll"),
    ])
