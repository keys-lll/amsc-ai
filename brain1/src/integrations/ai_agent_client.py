"""Non-blocking bridge from vision detections to the Hybrid AI agent."""

import json
import logging
import queue
import threading
import time
from typing import Any, Callable, Dict
from urllib import error, request

logger = logging.getLogger(__name__)

VALID_SIGNAL_TYPES = {"drowsiness", "yawning", "inattention"}

# 2026-10-03必修（批判報告 P4-1）：臉／眼連續看不到幾秒就視為「感測器失效」，改送 inattention
SENSOR_BLIND_SECONDS = 3.0
# 2026-10-03必修（P4-2）：detected=False 的心跳間隔（秒）；讓判斷端／HMI 知道大腦①還活著
HEARTBEAT_SECONDS = 2.0
# 2026-10-05新增（第二輪比較 debug #5，做法借自隊友版本）：傳輸韌性三個常數。
# 比喻：排隊買票的隊伍——隊伍最多 16 人（超過就把最前面那個舊的請走），票（事件）超過 3 秒就過期不送，
# 窗口 2 秒沒回應就放棄。這樣判斷端卡住再恢復時，不會一次補送一長串「幾分鐘前的閉眼」。
QUEUE_MAX_SIZE = 16
MAX_EVENT_AGE_SECONDS = 3.0
DEFAULT_TIMEOUT_SECONDS = 2.0


class _QueuedPayload(dict):
    """排進佇列的事件：內容就是 payload（跟一般 dict 相等、可 json.dumps），多記一個入隊時間供過期判斷。"""

    captured_at: float = 0.0


class SensorBlindnessTracker:
    """累計「臉／眼連續不可用」的秒數；一幀可用就歸零。

    比喻：看門狗計時器（watchdog）——感測器每回報一次「我看得到」就餵一次狗，
    狗餓超過 3 秒就叫（送 inattention），避免「看不到＝沒事」的 fail-silent。
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._since: float | None = None

    def update(self, available: bool) -> float:
        """回傳目前已連續不可用的秒數（可用時為 0.0）。"""
        if available:
            self._since = None
            return 0.0
        now = self._clock()
        if self._since is None:
            self._since = now
        return max(0.0, now - self._since)

    def reset(self) -> None:
        self._since = None


def build_sensor_blind_payload(blind_seconds: float) -> Dict[str, Any]:
    """臉／眼連續不可用 ≥ SENSOR_BLIND_SECONDS 時的 payload（沿用既有 inattention 契約）。"""
    return {
        "signal_type": "inattention",
        "detected": True,
        "duration_sec": float(max(blind_seconds, SENSOR_BLIND_SECONDS)),
    }


def build_detection_payload(
    eye_result: Dict[str, Any],
    mouth_result: Dict[str, Any],
    pose_result: Dict[str, Any],
    *,
    eye_available: bool = True,
    mouth_available: bool = True,
    pose_available: bool = True,
) -> Dict[str, Any]:
    """Convert detector results to the exact JSON schema expected by /detect.

    Only one signal can be sent per request. When several signals are active,
    direct hazards take precedence: drowsiness, then inattention, then yawning.
    """
    if eye_available and bool(eye_result.get("is_drowsy", False)):
        return {
            "signal_type": "drowsiness",
            "detected": True,
            "duration_sec": max(
                float(eye_result.get("closed_duration_seconds", 0.0)),
                float(eye_result.get("closure_trigger_seconds", 0.0)),
            ),
        }

    if pose_available and bool(pose_result.get("is_distracted", False)):
        return {
            "signal_type": "inattention",
            "detected": True,
            "duration_sec": max(
                float(pose_result.get("distracted_duration_seconds", 0.0)),
                float(pose_result.get("distraction_trigger_seconds", 0.0)),
            ),
        }

    if mouth_available and bool(mouth_result.get("is_yawning", False)):
        return {
            "signal_type": "yawning",
            "detected": True,
            "duration_sec": max(
                float(mouth_result.get("yawn_duration_seconds", 0.0)),
                float(mouth_result.get("yawn_trigger_seconds", 0.0)),
            ),
        }

    # Any detected=false request clears the agent's latest alert. Drowsiness is
    # used as the neutral signal type because the API still requires the field.
    return {
        "signal_type": "drowsiness",
        "detected": False,
        "duration_sec": 0.0,
    }


# 2026-10-02（路二）：driver_monitor 已不再使用本函式（payload 改成「規則為主、模型只加儀表兩鍵」）；
# 保留是為了舊測試與日後想讓模型直接決定類別時可用。
def build_detection_payload_from_prediction(prediction) -> Dict[str, Any]:
    # 2026-10-02新增（§2.1）：ML 路徑的 payload。duration_sec 先給 0，交給 ContinuousDetectionTimer
    # 累積「模型連續說非 normal 多久」，跟門檻路徑的語意一致
    base = {"confidence": float(prediction.confidence), "fatigue_index": int(prediction.fatigue_index)}
    if prediction.label == "normal":
        return {"signal_type": "drowsiness", "detected": False, "duration_sec": 0.0, **base}
    return {"signal_type": prediction.label, "detected": True, "duration_sec": 0.0, **base}


class ContinuousDetectionTimer:
    """Track total active time after detector hysteresis switches phase."""

    def __init__(
        self,
        initial_durations: Dict[str, float] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._initial_durations = initial_durations or {}
        self._clock = clock
        self._active_signal: str | None = None
        self._started_at: float | None = None

    def update(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        result = dict(payload)
        if not result["detected"]:
            self.reset()
            result["duration_sec"] = 0.0
            return result

        now = self._clock()
        signal_type = result["signal_type"]
        detector_duration = max(
            0.0,
            float(result["duration_sec"]),
            float(self._initial_durations.get(signal_type, 0.0)),
        )
        if signal_type != self._active_signal or self._started_at is None:
            self._active_signal = signal_type
            # Include the detector's debounce time that elapsed before its
            # is_* flag first became true.
            self._started_at = now - detector_duration

        result["duration_sec"] = max(
            detector_duration,
            now - self._started_at,
        )
        return result

    def reset(self) -> None:
        self._active_signal = None
        self._started_at = None


def _payload_signature(payload: Dict[str, Any], now: float | None = None) -> tuple:
    """Return the meaningful state so per-frame duplicates are not transmitted.

    now：2026-10-03必修（P4-2）。給了時間，detected=False 的簽章會多一個 2 秒時間桶，
    使「清醒」狀態每 2 秒至少重送一次（心跳）；不給則維持舊行為（測試／相容用）。
    """
    detected = bool(payload["detected"])
    if not detected:
        if now is not None:
            sig = (False, int(payload.get("fatigue_index", 0) or 0) // 10, int(now // HEARTBEAT_SECONDS))
            # 2026-10-05：gauge_ready 翻轉要立刻重送（不用等心跳）；舊 payload 沒這個鍵時簽章形狀不變
            return sig + (bool(payload["gauge_ready"]),) if "gauge_ready" in payload else sig
        # 2026-10-02修正（路二審查 I-3）：detected=False 時把疲勞指數分桶（每 10 分一桶）放進簽章，
        # 指數跨過 10 的邊界才重送，儀表才會更新、又不會每幀洗版。大腦② 對 detected=False 只是轉傳指數、
        # 無副作用；但 detected=True 的哈欠簽章若加桶，會被大腦② 重複計數，所以那邊不動。
        sig = (False, int(payload.get("fatigue_index", 0) or 0) // 10)
        return sig + (bool(payload["gauge_ready"]),) if "gauge_ready" in payload else sig

    signal_type = payload["signal_type"]
    # 2026-10-02改寫（設計文件§2.3 A-1）：原本寫死「> 3.0 秒才重送」是把大腦②的升級門檻
    # 偷藏在大腦①（大腦②其實 2 秒就升 urgent，晚了 1 秒）。改成每跨一個整數秒重送一次，
    # 大腦①不再知道任何門檻，大腦②要幾秒升級都拿得到即時的 duration
    if signal_type == "yawning":
        # 2026-10-02修正（計畫 3 最終審查 C-1）：哈欠在大腦② 的嚴重度是「15 分鐘內發生幾次」，
        # 不是持續秒數；若每整數秒重送，同一次哈欠會被當成 2～3 次而誤升級。所以哈欠整次只送一次
        return (signal_type, True)
    return (signal_type, True, int(float(payload["duration_sec"])))


class AiAgentClient:
    """Send the newest detection in a daemon thread without blocking video FPS."""

    def __init__(
        self,
        endpoint: str,
        *,
        enabled: bool = True,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.endpoint = endpoint
        self._clock = clock  # 2026-10-03必修：心跳時間桶用（可注入，測試才不用真的等）
        self.enabled = enabled
        self.timeout_seconds = timeout_seconds
        # 判斷端 /detect 是毫秒級回應（AI 在它背景跑），所以逾時只要 2 秒；
        # 佇列保留每個狀態轉換（urgent 不會被後來的低階事件蓋掉），但有上限，滿了丟最舊的
        self._pending: queue.Queue[_QueuedPayload] = queue.Queue(maxsize=QUEUE_MAX_SIZE)
        self._stop = threading.Event()
        self._last_signature: tuple | None = None
        self._worker: threading.Thread | None = None

        if enabled:
            self._worker = threading.Thread(
                target=self._run,
                name="ai-agent-reporter",
                daemon=True,
            )
            self._worker.start()

    def publish(self, payload: Dict[str, Any]) -> bool:
        """Queue a changed detection state and return whether it was queued."""
        if not self.enabled:
            return False
        self._validate(payload)

        signature = _payload_signature(payload, self._clock())
        if signature == self._last_signature:
            return False
        self._last_signature = signature
        queued_payload = _QueuedPayload(payload)
        queued_payload.captured_at = self._clock()
        # 2026-10-05（debug #5）：滿了就把最舊的請出去，絕不讓判斷端停機期間的事件無限累積
        if self._pending.full():
            try:
                self._pending.get_nowait()
                self._pending.task_done()
            except queue.Empty:
                pass
        self._pending.put_nowait(queued_payload)
        logger.info(
            "AI agent queued payload: %s",
            json.dumps(queued_payload, ensure_ascii=False),
        )
        return True

    def close(self) -> None:
        """Ask the daemon reporter to stop; an in-flight HTTP call may finish later."""
        self._stop.set()

    def _drain_pending(self) -> None:
        while True:
            try:
                self._pending.get_nowait()
                self._pending.task_done()
            except queue.Empty:
                break

    @staticmethod
    def _validate(payload: Dict[str, Any]) -> None:
        required = {"signal_type", "detected", "duration_sec"}
        # 2026-10-02改（§2.1）：允許 ML 路徑附帶的兩個選填欄位；三個必要鍵仍一個都不能少
        # 2026-10-05：gauge_ready＝疲勞儀表趨勢是否已可用；2026-10-06：fatigue＝隊友判斷端規格的儀表物件（選填）
        optional = {"confidence", "fatigue_index", "gauge_ready", "fatigue"}
        if not required.issubset(payload) or not set(payload).issubset(required | optional):
            raise ValueError(f"AI agent payload must contain {sorted(required)} (+ optional {sorted(optional)})")
        if payload["signal_type"] not in VALID_SIGNAL_TYPES:
            raise ValueError(f"Unsupported signal_type: {payload['signal_type']}")
        if not isinstance(payload["detected"], bool):
            raise TypeError("detected must be a bool")
        if isinstance(payload["duration_sec"], bool) or not isinstance(
            payload["duration_sec"], (int, float)
        ):
            raise TypeError("duration_sec must be a number")
        if "confidence" in payload:
            c = payload["confidence"]
            if isinstance(c, bool) or not isinstance(c, (int, float)) or not 0.0 <= c <= 1.0:
                raise ValueError("confidence must be a number in [0, 1]")
        if "gauge_ready" in payload and not isinstance(payload["gauge_ready"], bool):
            raise TypeError("gauge_ready must be a bool")
        if "fatigue_index" in payload:
            f = payload["fatigue_index"]
            if isinstance(f, bool) or not isinstance(f, int) or not 0 <= f <= 100:
                raise ValueError("fatigue_index must be an integer in [0, 100]")
        if "fatigue" in payload and not isinstance(payload["fatigue"], dict):
            raise TypeError("fatigue must be an object")

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                payload = self._pending.get(timeout=0.2)
            except queue.Empty:
                continue

            try:
                # 2026-10-05（debug #5）：超過 3 秒的舊事件不送——判斷端恢復後只該看到「現在」的駕駛狀態
                if self._clock() - getattr(payload, "captured_at", self._clock()) > MAX_EVENT_AGE_SECONDS:
                    logger.info("AI agent dropped stale payload (>%.0fs)", MAX_EVENT_AGE_SECONDS)
                    continue
                logger.info(
                    "AI agent sending payload: %s",
                    json.dumps(payload, ensure_ascii=False),
                )
                body = json.dumps(payload).encode("utf-8")
                http_request = request.Request(
                    self.endpoint,
                    data=body,
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with request.urlopen(
                    http_request, timeout=self.timeout_seconds
                ) as response:
                    result = json.loads(response.read().decode("utf-8"))
                logger.info(
                    "AI agent result: priority=%s source=%s message=%s",
                    result.get("priority", ""),
                    result.get("source", ""),
                    result.get("message", ""),
                )
            except (error.URLError, TimeoutError, OSError) as exc:
                logger.warning("AI agent request failed: %s", exc)
                # 2026-10-05（debug #5）：連不上就把排隊的全清掉，重連後從新的攝影機資料開始，不補送舊事件
                self._drain_pending()
            except (ValueError, UnicodeDecodeError) as exc:
                logger.warning("AI agent returned invalid JSON: %s", exc)
            finally:
                self._pending.task_done()
