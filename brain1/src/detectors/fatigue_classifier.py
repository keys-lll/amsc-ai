"""即時推論：滑動視窗餵 1D-CNN，任何不對勁都退回門檻路徑（安全網是硬規則）。

2026-10-02新增（設計文件§2.1）。比喻：這個模組像「副駕駛的第二意見」——
它每 8 幀（約 0.27 秒）看一次最近 90 幀（約 3 秒）的駕駛狀態；
但只要它自己沒把握（模型壞了、輸入怪、算出 NaN），就閉嘴，讓原本的門檻規則（老駕駛）接手。
"""

import json
import logging
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ml.windowing import window_is_trustworthy
from src.detectors.fatigue_features import (
    CLASSES, FEATURE_COLUMNS, STRIDE_FRAMES, WINDOW_FRAMES, FrameFeatures,
)

from src.detectors.window_stats import FEATURE_NAMES, window_features  # noqa: E402  只依賴 numpy

logger = logging.getLogger(__name__)
MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"
MODEL_PATH = MODELS_DIR / "fatigue_cnn.pt"
META_PATH = MODELS_DIR / "fatigue_cnn.json"
# 2026-10-02修正（計畫 3 最終審查 I-4）：90 幀應該約 3 秒；跨度超出 [2.4, 4.5] 秒代表即時 fps 與訓練的 30 fps 差太多
# 2026-10-03必修（P1-3）：上限由 3.9 放寬到 4.5——筆電即時 23.3 fps 時 90 幀 = 3.86 s，離 3.9 只剩 0.04 s，
# fps 再掉一點儀表就停擺。（window_stats 的 fps 不動，會改變特徵分佈，留待經 gate 的重訓。）
MIN_SPAN_SECONDS, MAX_SPAN_SECONDS = 2.4, 4.5
LOG_THROTTLE_SECONDS = 60.0


@dataclass(frozen=True)
class Prediction:
    label: str
    probabilities: dict
    confidence: float
    fatigue_index: int


class FatigueClassifier:
    def __init__(self, model_path: Path = MODEL_PATH, meta_path: Path = META_PATH, *, enabled: bool = True,
                 clock=time.monotonic):
        # deque(maxlen=90)：滿了自動丟最舊的一幀，就是「滑動視窗」，不用自己管索引
        self._window = deque(maxlen=WINDOW_FRAMES)
        # 2026-10-02修正（I-4）：同步存每幀時間戳，推論前檢查視窗的真實時間跨度
        self._times = deque(maxlen=WINDOW_FRAMES)
        # 2026-10-02修正（Minor）：log 節流用的時鐘（注入，測試與離線影片時間才一致）與「各原因上次寫 log 的時間」
        self._clock = clock
        self._last_logged = {}
        # 為什麼設成 STRIDE-1：視窗剛滿的那一幀（第 90 幀）+1 後剛好到 STRIDE，必須立刻推論一次，
        # 之後才每 8 幀一次（第 98、106…）。視窗沒滿時不累加（見 push）
        self._since_last = STRIDE_FRAMES - 1
        self.fallback_reason = ""
        self._model = None
        self._meta = None
        self._torch = None
        if not enabled:
            self.fallback_reason = "disabled by --no-ml"
            return
        # 2026-10-02修正（計畫 3 最終審查 Minor）：先檢查兩個檔案在不在，不在就直接 fallback，
        # 不必為了一定會失敗的載入先 import torch（省 1~2 秒與數百 MB 記憶體）
        missing = [str(path) for path in (Path(model_path), Path(meta_path)) if not Path(path).exists()]
        if missing:
            self.fallback_reason = f"model unavailable ({model_path}): FileNotFoundError: {', '.join(missing)}"
            logger.warning("Fatigue classifier unavailable, threshold path only: %s", self.fallback_reason)
            self._last_logged[self.fallback_reason] = self._clock()
            return
        try:
            # 2026-10-02修正（T5 審查 2）：torch 與模型模組延後到這裡才 import，
            # 沒裝 torch 或用 --no-ml 時，即時主迴圈照樣能啟動（import 失敗也被下面的 except 接住）
            import torch
            from src.detectors.fatigue_model import load_bundle
            self._torch = torch
            model, meta = load_bundle(Path(model_path), Path(meta_path))
            # 2026-10-02修正（T5 審查 2）：meta 必須跟程式常數一致，否則模型與特徵對不上，
            # 寧可不可用也不能亂猜（安全網是硬規則）
            if list(meta["classes"]) != list(CLASSES):
                raise ValueError(f"meta classes {meta['classes']} != code CLASSES {list(CLASSES)}")
            if list(meta["feature_columns"]) != list(FEATURE_COLUMNS):
                raise ValueError("meta feature_columns != code FEATURE_COLUMNS")
            if int(meta["window_frames"]) != WINDOW_FRAMES:
                raise ValueError(f"meta window_frames {meta['window_frames']} != code WINDOW_FRAMES {WINDOW_FRAMES}")
            if not (len(meta["norm_mean"]) == len(meta["norm_std"]) == len(FEATURE_COLUMNS)):
                raise ValueError("meta norm_mean/norm_std length != number of feature columns")
            self._model, self._meta = model, meta
            self._mean = np.array(self._meta["norm_mean"], dtype=np.float32)
            self._std = np.array(self._meta["norm_std"], dtype=np.float32)
            logger.info("Fatigue classifier loaded (%s)", model_path)
        except Exception as error:  # 模型檔缺、格式錯、torch 版本不合……全部當「不可用」，絕不讓啟動失敗
            self._model = None
            # 原因裡明確寫出模型路徑，方便現場一眼看出是哪個檔案缺
            self.fallback_reason = f"model unavailable ({model_path}): {type(error).__name__}: {error}"
            logger.warning("Fatigue classifier unavailable, threshold path only: %s", self.fallback_reason)

    @property
    def available(self) -> bool:
        return self._model is not None

    def reset(self) -> None:
        # 換駕駛／重新校正時，舊視窗屬於「另一個人」，必須清掉，否則會拿前一個人的資料判這個人
        self._window.clear()
        self._times.clear()
        self._since_last = STRIDE_FRAMES - 1

    def _fail(self, reason: str, key: str | None = None) -> None:
        # 2026-10-02修正（計畫 3 最終審查 Minor）：同一個原因 60 秒內不重印（原本「原因改變才寫」，
        # 但兩個原因交替出現時仍會每 8 幀洗版）。key 讓「數字會微變的原因」（如跨度秒數）視為同一個
        now = self._clock()
        key = key or reason
        last = self._last_logged.get(key)
        if last is None or now - last >= LOG_THROTTLE_SECONDS:
            logger.warning("Fatigue classifier falling back to thresholds: %s", reason)
            self._last_logged[key] = now
        self.fallback_reason = reason

    def _infer(self, window: np.ndarray) -> "Prediction | None":
        """CNN 路徑的推論（回 None 代表輸出含 NaN）。2026-10-02（路二）：抽成可覆寫的 hook，統計量模型覆寫它。"""
        window = window.astype(np.float32)
        with self._torch.no_grad():
            logits = self._model(self._torch.tensor(((window - self._mean) / self._std)[None]))
            probs = self._torch.softmax(logits, dim=1)[0].numpy()
        if not np.all(np.isfinite(probs)):
            return None
        # 2026-10-02修正（T5 審查 2）：後處理也放進 try（呼叫端），任何例外都變成 fallback，不會漏出 push()
        classes = self._meta["classes"]
        best = int(probs.argmax())
        p_normal = float(probs[classes.index("normal")])
        return Prediction(
            label=str(classes[best]),
            probabilities={name: float(p) for name, p in zip(classes, probs)},
            confidence=float(probs[best]),
            fatigue_index=int(round(100 * (1 - p_normal))),
        )

    def push(self, features: FrameFeatures) -> Prediction | None:
        if not self.available:
            return None
        self._window.append(features.vector())
        self._times.append(features.t)
        if len(self._window) < WINDOW_FRAMES:
            self.fallback_reason = "warming up"
            return None
        self._since_last += 1
        if self._since_last < STRIDE_FRAMES:
            return None  # 還沒到下一個 stride；呼叫端沿用上一次 ML 結果（fallback_reason 此時維持上次狀態）
        self._since_last = 0
        # 2026-10-02修正（I-4）：視窗以幀數定義，fps 不是 30 時 90 幀不是 3 秒，模型沒看過這種時間尺度
        span = self._times[-1] - self._times[0]
        if not (MIN_SPAN_SECONDS <= span <= MAX_SPAN_SECONDS):
            self._fail(f"window spans {span:.1f} s, expected ~3 s（fps 不符）", key="window span")
            return None
        window = np.array(self._window, dtype=np.float64)  # 2026-10-02（路二）：float64，統計量與訓練端一致；CNN 在 _infer 轉 float32
        if not window_is_trustworthy(window):
            self._fail("window untrustworthy: too many unavailable frames（視窗不可信）")
            return None
        try:
            prediction = self._infer(window)
            if prediction is None:
                self._fail("inference produced NaN")
                return None
        except Exception as error:  # 推論任何例外都不能讓主迴圈掛掉
            self._fail(f"inference error: {type(error).__name__}: {error}")
            return None
        self.fallback_reason = ""
        return prediction


# ---------------------------------------------------------------------------
# 2026-10-02新增（路二）：視窗統計量 + 邏輯迴歸。純 numpy，不 import torch／sklearn。
# 比喻：把 3 秒訊號壓成 10 個體檢數字，再做「標準化 -> 線性組合 -> sigmoid」，
# 就像控制裡先做增益正規化，再過一個飽和函數，輸出 0~1 的疲勞機率。
# 這個模型只負責疲勞指數（儀表）；硬警示仍由門檻規則決定。
# ---------------------------------------------------------------------------
STATS_MODEL_PATH = MODELS_DIR / "fatigue_stats_lr.json"
# 2026-10-02新增（路三／路四）：類別清單驅動（載入時不寫死類別數）。路四加第四類 inattention（視線離開路面），
# 它不算疲勞，fatigue_index 公式不變。舊的兩類（classes=["normal","drowsiness"]、coef 一列，走 sigmoid）
# 與三類模型檔因「依序子集」檢查仍可載入。
STATS_CLASSES = ["normal", "drowsiness", "yawning", "inattention"]
LEGACY_STATS_CLASSES = ["normal", "drowsiness"]
YAWN_WEIGHT = 0.5       # fatigue_index = 100 × (P(drowsiness) + 0.5 × P(yawning))：打哈欠算半個疲勞


class StatsLRClassifier(FatigueClassifier):
    """沿用父類的視窗、stride、跨度檢查、可信檢查與節流 log，只換掉載入與推論。"""

    def __init__(self, model_path: Path = STATS_MODEL_PATH, *, clock=time.monotonic):
        super().__init__(model_path, model_path, enabled=False, clock=clock)  # 先建好視窗等狀態（enabled=False 不載 CNN）
        self.fallback_reason = ""
        self._available = False
        try:
            meta = json.loads(Path(model_path).read_text())
            if meta.get("type") != "stats_lr":
                raise ValueError(f"meta type {meta.get('type')!r} != 'stats_lr'")
            # 2026-10-02（路三）：classes 必須是程式常數 CLASSES 的「依序子集」且含 normal（順序錯＝係數對錯類別，必須擋）
            classes = [str(c) for c in meta["classes"]]
            ordered = [c for c in CLASSES if c in classes]
            if classes != ordered or "normal" not in classes or len(classes) < 2:
                raise ValueError(f"meta classes {meta['classes']} not an ordered subset of code {list(CLASSES)} with normal")
            if list(meta["feature_columns"]) != list(FEATURE_COLUMNS):
                raise ValueError("meta feature_columns != code FEATURE_COLUMNS")
            if int(meta["window_frames"]) != WINDOW_FRAMES:
                raise ValueError(f"meta window_frames {meta['window_frames']} != code WINDOW_FRAMES {WINDOW_FRAMES}")
            if list(meta["feature_names"]) != list(FEATURE_NAMES):
                raise ValueError("meta feature_names != code FEATURE_NAMES")
            n = len(FEATURE_NAMES)
            self._mean = np.array(meta["scaler_mean"], float)
            self._scale = np.array(meta["scaler_scale"], float)
            coef = np.array(meta["coef"], float)
            bias = np.array(meta["intercept"], float).reshape(-1)
            # 舊兩類檔：coef 形狀 (1, n)、一個截距 -> sigmoid；其餘：(K, n)、K 個截距 -> softmax
            self._legacy = classes == LEGACY_STATS_CLASSES and coef.ndim == 2 and coef.shape[0] == 1
            rows = 1 if self._legacy else len(classes)
            if not (len(self._mean) == len(self._scale) == n and coef.shape == (rows, n) and len(bias) == rows):
                raise ValueError(f"meta scaler/coef shape != ({rows}, {n}) (coef)")
            self._classes = classes
            self._coef2d, self._bias_vec = coef, bias
            self._available = True
            logger.info("Stats-LR fatigue gauge loaded (%s)", model_path)
        except Exception as error:  # 檔缺、JSON 壞、欄位不符：一律不可用，不讓啟動失敗
            self.fallback_reason = f"model unavailable ({model_path}): {type(error).__name__}: {error}"
            logger.warning("Fatigue gauge unavailable: %s", self.fallback_reason)
            self._last_logged[self.fallback_reason] = self._clock()

    @property
    def available(self) -> bool:
        return self._available

    def _infer(self, window: np.ndarray) -> Prediction | None:
        z = (window_features(window) - self._mean) / self._scale     # 標準化：跟訓練的 StandardScaler 同一式
        if not self._legacy:
            # 2026-10-02（路三）：N 類 softmax。減去最大值再 exp（數值穩定；極端 logit 不溢位），為什麼：softmax 對平移不變
            logits = self._coef2d @ z + self._bias_vec
            if not np.all(np.isfinite(logits)):
                return None
            e = np.exp(logits - logits.max())
            probs = e / e.sum()
            named = {c: float(p) for c, p in zip(self._classes, probs)}
            best = int(probs.argmax())
            index = 100 * (named.get("drowsiness", 0.0) + YAWN_WEIGHT * named.get("yawning", 0.0))
            return Prediction(label=self._classes[best], probabilities=named, confidence=float(probs[best]),
                              fatigue_index=int(round(min(max(index, 0.0), 100.0))))
        logit = float(z @ self._coef2d[0] + self._bias_vec[0])
        if not np.isfinite(logit):
            return None
        # sigmoid 把任意實數壓成 0~1 的機率；clip 避免極端值讓 exp 溢位警告
        p_drowsy = 1.0 / (1.0 + np.exp(-np.clip(logit, -500.0, 500.0)))
        probs = {"normal": float(1.0 - p_drowsy), "drowsiness": float(p_drowsy)}
        return Prediction(
            label="drowsiness" if p_drowsy >= 0.5 else "normal",
            probabilities=probs,
            confidence=float(max(probs.values())),
            fatigue_index=int(round(100 * p_drowsy)),
        )


def load_classifier(*, models_dir: Path = MODELS_DIR, enabled: bool = True):
    """2026-10-02新增（路二）：有 fatigue_stats_lr.json -> StatsLRClassifier；否則走原 CNN bundle 路徑；都沒有 -> 不可用。"""
    stats_path = Path(models_dir) / "fatigue_stats_lr.json"
    if not enabled:
        return FatigueClassifier(enabled=False)
    if stats_path.exists():
        return StatsLRClassifier(stats_path)
    return FatigueClassifier(Path(models_dir) / "fatigue_cnn.pt", Path(models_dir) / "fatigue_cnn.json")
