from datetime import datetime, timedelta

# 「記事本」本體：一份清單，每筆是 (訊號類型, 發生時間) 這樣的組合。
# 存在模組層級（不是放進函式裡），這樣不同次的 /detect 呼叫才能共用同一份記憶，
# 這也是跟 decision.py／local_agent.py 那些「純函式」最大的不同——這裡故意要有記憶
_event_log: list[tuple[str, datetime]] = []


def record_event(signal_type: str, timestamp: datetime | None = None) -> None:
    # timestamp 沒傳的話才用真實的現在時間；測試時可以直接指定，
    # 不用真的等一分鐘、十五分鐘才能驗證邏輯（跟其他模組同一套設計原則）
    if timestamp is None:
        timestamp = datetime.now()
    _event_log.append((signal_type, timestamp))


# 2026-10-03修正（最終體檢 M4）：「記一次事件」要等於「發生一個新事件」，不是「收到一次 POST」。
# 為什麼：大腦①對閉眼這類持續性訊號每過一個整數秒就重送一次（duration 1,2,3…），
# 原本每收到一次就記一筆，一次 2.2 秒的哈欠就變 3 筆 → 湊滿「15 分鐘 3 次」→ 誤升 urgent。
# 現在每種訊號各記住「上一筆回報」，只有「新一段開始」才算：
#   (a) 這種訊號之前沒回報過；(b) 中間收到 detected=False（事件結束）；
#   (c) duration_sec 比上一筆還小（代表重新計時，是新的一次）；(d) 距上一筆超過 RESEND_GAP_SECONDS
#       沒有任何回報（持續事件最多每秒重送，隔這麼久代表前一段早就結束了、只是沒收到 False）。
RESEND_GAP_SECONDS = 5
_active_episodes: dict[str, tuple[float, datetime]] = {}


def record_detection(
    signal_type: str, detected: bool, duration_sec: float, timestamp: datetime | None = None
) -> bool:
    """依「新事件才算」規則記錄；回傳這次有沒有真的新增一筆（給測試／log 用）。"""
    if timestamp is None:
        timestamp = datetime.now()
    if not detected:
        # 任何 detected=False 都代表視覺端回到正常，所有進行中的事件都結束了
        _active_episodes.clear()
        return False
    previous = _active_episodes.get(signal_type)
    _active_episodes[signal_type] = (float(duration_sec), timestamp)
    is_new = (
        previous is None
        or float(duration_sec) < previous[0]
        or (timestamp - previous[1]).total_seconds() > RESEND_GAP_SECONDS
    )
    if is_new:
        record_event(signal_type, timestamp)
    return is_new


def count_recent_events(signal_type: str, window_seconds: int, now: datetime | None = None) -> int:
    if now is None:
        now = datetime.now()

    # cutoff 之前發生的事件太舊了，不該被算進「最近」這個範圍
    cutoff = now - timedelta(seconds=window_seconds)
    return sum(
        1
        for recorded_signal_type, timestamp in _event_log
        if recorded_signal_type == signal_type and timestamp > cutoff
    )


def clear_history() -> None:
    # 主要給測試使用：清空記事本，避免測試之間互相干擾
    _event_log.clear()
    _active_episodes.clear()
