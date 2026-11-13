"""視窗化與 baseline 規則：全部是純 numpy 函式，訓練與評估共用。"""

import numpy as np

from src.detectors.fatigue_features import FEATURE_COLUMNS, STRIDE_FRAMES, TARGET_FPS, WINDOW_FRAMES

FLAG_COLUMNS = [FEATURE_COLUMNS.index(n) for n in ("eye_available", "mouth_available", "pose_available")]
LEFT, RIGHT, MAR, PITCH, YAW, ROLL = (FEATURE_COLUMNS.index(n) for n in
                                      ("left_ear_norm", "right_ear_norm", "mar_norm", "pitch", "yaw", "roll"))


def resample_to_target_fps(t: np.ndarray, X: np.ndarray, target_fps: int = TARGET_FPS) -> np.ndarray:
    # 2026-10-02新增（設計文件§2.1）：訓練影片的 fps 不一定是 30（手機影片常見 24/29.97），
    # 模型視窗是「90 幀＝3 秒」這個假設，所以先把每一欄用時間軸線性內插到 30 fps
    t = np.asarray(t, dtype=float)
    X = np.asarray(X, dtype=float)
    if len(t) < 2:
        return X.copy()
    grid = np.arange(t[0], t[-1], 1.0 / target_fps)
    out = np.column_stack([np.interp(grid, t, X[:, col]) for col in range(X.shape[1])])
    for col in FLAG_COLUMNS:
        out[:, col] = (out[:, col] >= 0.5).astype(float)  # 旗標內插後變小數，拉回 0/1
    return out


def make_windows(X: np.ndarray, window: int = WINDOW_FRAMES, stride: int = STRIDE_FRAMES) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if len(X) < window:
        return np.zeros((0, window, X.shape[1]))
    starts = range(0, len(X) - window + 1, stride)
    return np.stack([X[s:s + window] for s in starts])


def window_is_trustworthy(window: np.ndarray, max_unavailable_ratio: float = 0.3) -> bool:
    # 安全網的一條：有太多幀「某個訊號不可信」，模型沒學過這種輸入，寧可退回門檻路徑
    unavailable = (window[:, FLAG_COLUMNS] == 0).any(axis=1)
    return float(unavailable.mean()) <= max_unavailable_ratio


def _longest_run(mask: np.ndarray) -> int:
    best = run = 0
    for value in mask:
        run = run + 1 if value else 0
        best = max(best, run)
    return best


def baseline_label(window: np.ndarray, *, mar_ref: float | None = None, ear_ratio=0.72, mar_ratio=2.5,
                   pitch_deg=20.0, yaw_deg=30.0, roll_deg=20.0, ear_seconds=0.5, mar_seconds=1.2,
                   pose_seconds=1.0, fps=TARGET_FPS, mar_min=0.35, mar_max=0.80) -> str:
    # 把現有「門檻＋計時」（settings.py 預設值）重現成純函式，當作模型要打敗的 baseline。
    # 優先序同 ai_agent_client.build_detection_payload：drowsiness > inattention > yawning
    # 2026-10-02修正（計畫 3 最終審查 I-2）：baseline 要與即時門檻路徑一致，否則比較不公平：
    # (1) 該訊號旗標為 0 的幀不算（即時路徑是「暫停判斷」，不是當成閉眼）
    eye_ok = window[:, FLAG_COLUMNS[0]] == 1
    mouth_ok = window[:, FLAG_COLUMNS[1]] == 1
    pose_ok = window[:, FLAG_COLUMNS[2]] == 1
    eyes_closed = (np.minimum(window[:, LEFT], window[:, RIGHT]) < ear_ratio) & eye_ok
    if _longest_run(eyes_closed) >= int(round(ear_seconds * fps)):
        return "drowsiness"
    turned = ((np.abs(window[:, PITCH]) > pitch_deg) | (np.abs(window[:, YAW]) > yaw_deg)
              | (np.abs(window[:, ROLL]) > roll_deg)) & pose_ok
    if _longest_run(turned) >= int(round(pose_seconds * fps)):
        return "inattention"
    # (2) 即時的 MAR 門檻是「原始 MAR」> clamp(閉嘴基準×2.5, 0.35, 0.80)；
    # 有 mar_ref（視窗用的分母）就還原成原始 MAR 比較，沒有才退回 mar_norm > 2.5
    if mar_ref is not None:
        mouth_open = (window[:, MAR] * mar_ref > min(max(mar_ref * mar_ratio, mar_min), mar_max)) & mouth_ok
    else:
        mouth_open = (window[:, MAR] > mar_ratio) & mouth_ok
    if _longest_run(mouth_open) >= int(round(mar_seconds * fps)):
        return "yawning"
    return "normal"
