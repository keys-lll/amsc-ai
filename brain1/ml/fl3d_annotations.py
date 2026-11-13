"""FL3D 逐幀標籤解析（2026-10-02新增（路五））。

比喻：NITYMED 原本是「整支影片貼一張標籤」（像整本書只寫一句書評）；FL3D 是有人逐頁劃重點
（每一幀標 alert／microsleep／yawning）。有逐頁標註就不再用那句書評。
FL3D 的眨眼幀被移除＝那些幀沒有標籤；所以「沒標籤」不等於 alert，視窗規則要把它當「未知」。
鍵格式：./classification_frames/<video>/frame<N>.jpg，N＝影片原始幀號＝我們 CSV 的列號。
"""
import json
import re
from pathlib import Path

import numpy as np

from ml.windowing import _longest_run   # 與 DMD、門檻 baseline 共用同一份最長連續計算

STATES = ("alert", "microsleep", "yawning")
YAWN_MIN_FRAMES = 15        # 視窗內 yawning 幀「總數」>= 15（0.5 秒），同 DMD
MICRO_MIN_RUN = 15          # microsleep「最長連續」>= 15 幀，同 DMD 閉眼規則
NORMAL_MIN_ALERT_FRAC = 0.5  # 有標籤的幀中 alert 佔比 >= 50% 且沒有任何 microsleep／yawning 幀才算 normal
_KEY = re.compile(r"/([^/]+)/frame(\d+)\.jpg$")


def load_fl3d_frame_labels(json_path) -> dict[str, dict[int, str]]:
    """讀 annotations json -> {video: {幀號: state}}。landmarks 用不到，直接忽略。
    不符格式的鍵略過（不讓一筆壞資料中斷整批）；state 不是三種之一也略過。"""
    out: dict[str, dict[int, str]] = {}
    for key, v in json.loads(Path(json_path).read_text()).items():
        m = _KEY.search(key)
        state = v.get("driver_state") if isinstance(v, dict) else None
        if m and state in STATES:
            out.setdefault(m.group(1), {})[int(m.group(2))] = state
    return out


def frame_label_arrays(states: dict[int, str], n_rows: int) -> dict[str, np.ndarray]:
    """把 {幀號: state} 攤成長度 n_rows 的 0/1 陣列（uint8）：alert／microsleep／yawning／labeled。
    labeled＝有任何標籤。幀號 >= n_rows（或負數）的忽略，因為 CSV 沒有那一列。"""
    out = {k: np.zeros(n_rows, np.uint8) for k in (*STATES, "labeled")}
    for n, s in states.items():
        if 0 <= n < n_rows:
            out[s][n] = 1
            out["labeled"][n] = 1
    return out


def window_label_fl3d(arrays: dict[str, np.ndarray], start: int, end: int) -> str | None:
    """視窗 [start, end) 的標籤：yawning 幀 >= 15 -> yawning；否則 microsleep 最長連續 >= 15 -> drowsiness；
    否則有標籤幀中 alert >= 50% 且 microsleep＋yawning 幀 = 0 -> normal；其他回 None（跳過，不猜）。
    為什麼不把混雜視窗硬標 normal：裡面有真的 microsleep／yawning 幀，標 normal 是在教模型錯的答案。"""
    yawn = int(np.sum(arrays["yawning"][start:end]))
    if yawn >= YAWN_MIN_FRAMES:
        return "yawning"
    micro = arrays["microsleep"][start:end]
    if _longest_run(micro) >= MICRO_MIN_RUN:
        return "drowsiness"
    labeled = int(np.sum(arrays["labeled"][start:end]))
    alert = int(np.sum(arrays["alert"][start:end]))
    if labeled > 0 and alert / labeled >= NORMAL_MIN_ALERT_FRAC and int(micro.sum()) + yawn == 0:
        return "normal"
    return None


AWAKE_MAX_GAP = 15   # alert 與 alert 之間最多容許這麼多個「沒標籤」幀（FL3D 把眨眼幀移除，那些幀不是狀態改變）


def fl3d_awake_frames(arrays: dict[str, np.ndarray], max_gap: int = AWAKE_MAX_GAP) -> np.ndarray:
    """2026-10-03新增（路九）：逐幀「清醒」布林陣列（原始幀軸）。裁定：alert。
    但 FL3D 的眨眼幀被移除（沒標籤），若嚴格要求每幀都是 alert，連續 2 秒幾乎找不到；
    所以「兩端都是 alert、中間只有 <= max_gap 個未標幀」的縫隙補成清醒。
    microsleep／yawning 幀絕不是清醒，也不補；開頭／結尾的未標幀（一邊沒有 alert）不補。"""
    alert = np.asarray(arrays["alert"]) > 0
    labeled = np.asarray(arrays["labeled"]) > 0
    awake = alert.copy()
    idx = np.flatnonzero(alert)
    for a, b in zip(idx[:-1], idx[1:]):
        gap = b - a - 1
        if 0 < gap <= max_gap and not labeled[a + 1:b].any():
            awake[a + 1:b] = True
    return awake
