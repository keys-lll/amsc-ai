"""疲勞儀表合成器（2026-10-04，負責人裁定）。

比喻：汽車儀表板上有兩個東西疊在一起——
  1. 趨勢值 trend＝「油表」：看最近 60 秒眼睛閉了多少比例（PERCLOS，百分比閉眼時間），慢慢升、慢慢降；
  2. 事件峰值 peak＝「警示燈殘光」：門檻規則抓到睏（100）／哈欠（50），或模型判哈欠（50），立刻亮到該亮度，之後半衰期 20 秒慢慢暗。
儀表指針 value＝兩者取大。欄位名 fatigue_index 不變，判斷端與車機介面都不用改。
本檔只算「顯示用的數字」；警示何時送出完全由門檻規則決定，與這裡無關。
"""

import time
from collections import deque
from typing import Callable

from config.settings import FatigueGaugeConfig


def piecewise_linear(x: float, xs, ys) -> float:
    """分段線性換算：x 落在 xs 的哪一段就在 ys 對應段內線性內插；超過最後端點＝ys 的最後一個值（夾住）。
    為什麼自己寫：只有四個端點，不需要為此依賴 numpy；行為（含邊界）也更容易單元測試。"""
    if x <= xs[0]:
        return float(ys[0])
    for i in range(1, len(xs)):
        if x <= xs[i]:
            frac = (x - xs[i - 1]) / (xs[i] - xs[i - 1])
            return float(ys[i - 1] + frac * (ys[i] - ys[i - 1]))
    return float(ys[-1])


class FatigueGauge:
    def __init__(self, config: FatigueGaugeConfig | None = None, clock: Callable[[], float] = time.monotonic) -> None:
        self._cfg = config or FatigueGaugeConfig()
        self._clock = clock  # 可注入：即時用 monotonic，離線重放／測試用自己撥的時鐘
        self.reset()

    def reset(self) -> None:
        """換駕駛重新校正時清空：舊駕駛的閉眼歷史與事件峰值都不屬於新駕駛。"""
        self._frames: deque = deque()   # (t, available, closed)；只保留最近 window_seconds 秒
        self._n_total = 0               # 視窗內總幀數（含眼睛不可用的幀）
        self._n_avail = 0               # 視窗內眼睛可用幀
        self._n_closed = 0              # 視窗內閉眼幀（必定是可用幀）
        self._t_first: float | None = None   # 重置後收到的第一幀時間，用來判斷「累積資料有沒有滿 60 秒」
        self._t_last: float | None = None
        self._trend: float | None = None     # 最近一次有效的趨勢值（可用率不足時沿用）
        self._perclos: float | None = None
        self._peak0 = 0.0               # 峰值在 _peak_t0 那一刻的值
        self._peak_t0: float | None = None
        self._open_streak = 0           # 連續睜眼幀數（睜眼恢復時加速清除閉眼累積）
        self._smoothed = 0.0            # 非對稱 EMA 平滑器（上升慢、下降快）

    # ---- 趨勢值 ----
    def push(self, t: float, ear_norm: float, eye_available: bool) -> None:
        """每個「可信、非校正中」的幀呼叫一次。沒臉／不可信幀以 eye_available=False 餵（算總幀、不算可用）。"""
        cfg = self._cfg
        available = bool(eye_available) and ear_norm == ear_norm  # ear_norm 是 NaN 時也當不可用（NaN != NaN）
        closed = available and ear_norm < cfg.closed_ear_norm
        if self._t_first is None:
            self._t_first = t
        self._t_last = t
        self._frames.append((t, available, closed))
        self._n_total += 1
        self._n_avail += int(available)
        self._n_closed += int(closed)
        # 連續睜眼恢復時，額外加速淘汰視窗最舊的閉眼幀，避免睜眼後趨勢卡在 100
        if available and not closed:
            self._open_streak += 1
            if self._open_streak >= 3 and self._n_closed > 0:
                for idx in range(len(self._frames)):
                    ft, fa, fc = self._frames[idx]
                    if fc:
                        self._frames[idx] = (ft, fa, False)
                        self._n_closed -= 1
                        break
        elif closed:
            self._open_streak = 0
        # 以時間戳修剪：超過 window_seconds 的舊幀丟掉
        cutoff = t - cfg.window_seconds
        while self._frames and self._frames[0][0] < cutoff:
            _, a, c = self._frames.popleft()
            self._n_total -= 1
            self._n_avail -= int(a)
            self._n_closed -= int(c)
        self._update_trend(t)
        raw_target = max(self._trend or 0.0, self.peak)
        alpha = 0.12 if raw_target > self._smoothed else 0.30
        self._smoothed += alpha * (raw_target - self._smoothed)

    def _update_trend(self, t: float) -> None:
        cfg = self._cfg
        if t - self._t_first < min(3.0, cfg.window_seconds):
            return  # 累積滿 3 秒即可輸出趨勢
        if self._n_total > 0 and self._n_avail >= min(0.3, cfg.min_available_ratio) * self._n_total and self._n_avail > 0:
            self._perclos = self._n_closed / self._n_avail
            self._trend = piecewise_linear(self._perclos, cfg.perclos_points, cfg.score_points)
        # 否則可用幀不足 70%：沿用上一次（沒有上一次就維持 None）。perclos 同樣維持上一次值

    # ---- 事件峰值（快升慢降）----
    def _peak_at(self, now: float) -> float:
        if self._peak_t0 is None:
            return 0.0
        dt = max(0.0, now - self._peak_t0)
        return self._peak0 * 0.5 ** (dt / self._cfg.peak_half_life_seconds)

    def _raise_peak(self, level: float, now: float | None) -> None:
        now = self._clock() if now is None else now
        self._peak0 = max(self._peak_at(now), float(level))
        self._peak_t0 = now

    def note_prediction(self, label: str, now: float | None = None) -> None:
        """上線模型每次有 Prediction：只有 label=="yawning" 才推高到 yawning_peak（50）。
        2026-10-04 主控裁定：模型抓遮嘴哈欠比規則好（72% vs 47%）；但模型的 drowsiness 與一般疲勞指數
        區分力太弱（AUC 0.60），不再進 max（會墊高清醒者）。"""
        if label == "yawning":
            self._raise_peak(self._cfg.yawning_peak, now)

    def note_event(self, signal_type: str, detected: bool, now: float | None = None) -> None:
        """門檻規則送出的 payload。只有 detected=True 的 drowsiness／yawning 會推高；
        inattention（含看不到臉的 sensor-blind）不推高——分心不是疲勞，警示另有顯示。"""
        if not detected:
            return
        if signal_type == "drowsiness":
            self._raise_peak(self._cfg.drowsiness_peak, now)
        elif signal_type == "yawning":
            self._raise_peak(self._cfg.yawning_peak, now)

    # ---- 輸出 ----
    @property
    def trend(self) -> float | None:
        return self._trend

    @property
    def perclos(self) -> float | None:
        return self._perclos

    @property
    def peak(self) -> float:
        return self._peak_at(self._clock())

    @property
    def ready(self) -> bool:
        """true＝趨勢值已可用（累積滿 60 秒且曾有足夠的眼睛可用率）；false 時 value 只反映事件峰值，畫面顯示「計算中」。"""
        return self._trend is not None

    @property
    def warming_up(self) -> bool:
        return not self.ready

    # 2026-10-06新增（借自隊友版 fatigue_gauge，隊友判斷端的 fatigue 契約要用）：三個「有效性」輸出
    @property
    def available_ratio(self) -> float:
        """視窗內眼睛可用幀的比例；低於 min_available_ratio 時趨勢沿用上一次（trend_stale）。"""
        return self._n_avail / self._n_total if self._n_total else 0.0

    @property
    def trend_stale(self) -> bool:
        return self.ready and self.available_ratio < self._cfg.min_available_ratio

    @property
    def elapsed_seconds(self) -> float:
        """重置後累積了幾秒資料（最多算到 window_seconds）；車機可顯示「計算中 37/60 秒」。"""
        if self._t_first is None:
            return 0.0
        return min(self._cfg.window_seconds, max(0.0, (self._t_last or 0.0) - self._t_first))

    @property
    def value(self) -> int:
        """儀表值 = round(平滑後數值)，夾在 0–100。"""
        return int(min(100, max(0, round(self._smoothed))))
