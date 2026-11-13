from datetime import datetime, timedelta

import pytest

from brain2.event_history import clear_history, count_recent_events, record_event


@pytest.fixture(autouse=True)
def reset_history():
    # 每個測試開始前、結束後都清空記事本，避免測試之間互相干擾
    clear_history()
    yield
    clear_history()


def test_recent_event_is_counted_within_window():
    now = datetime(2026, 9, 22, 12, 0, 0)
    record_event("drowsiness", timestamp=now)
    result = count_recent_events("drowsiness", window_seconds=60, now=now)
    assert result == 1


def test_old_event_outside_window_is_not_counted():
    # 情境：兩分鐘前記過一筆，但這次只問「過去1分鐘」，這筆太舊了不該被算進去
    now = datetime(2026, 9, 22, 12, 0, 0)
    old_time = now - timedelta(seconds=120)
    record_event("drowsiness", timestamp=old_time)
    result = count_recent_events("drowsiness", window_seconds=60, now=now)
    assert result == 0


def test_multiple_events_within_window_are_all_counted():
    # 情境：過去1分鐘內，每10秒閉眼一次，總共5次，都該被算進去
    now = datetime(2026, 9, 22, 12, 0, 0)
    for i in range(5):
        record_event("drowsiness", timestamp=now - timedelta(seconds=i * 10))
    result = count_recent_events("drowsiness", window_seconds=60, now=now)
    assert result == 5


def test_different_signal_types_are_counted_separately():
    # 情境：同一個時間點，記了一次閉眼、一次打哈欠，查閉眼次數不該把打哈欠也算進去
    now = datetime(2026, 9, 22, 12, 0, 0)
    record_event("drowsiness", timestamp=now)
    record_event("yawning", timestamp=now)
    result = count_recent_events("drowsiness", window_seconds=60, now=now)
    assert result == 1


def test_no_events_returns_zero():
    now = datetime(2026, 9, 22, 12, 0, 0)
    result = count_recent_events("drowsiness", window_seconds=60, now=now)
    assert result == 0


# ---------------------------------------------------------------------------
# 2026-10-03修正（最終體檢 M4）：只在「新事件開始」時才記一筆
# ---------------------------------------------------------------------------
from brain2.event_history import record_detection


def test_resends_within_one_event_count_once():
    # 一次 2.2 秒的哈欠，大腦①每個整數秒重送一次（0.4 / 1.3 / 2.2）→ 只算一次
    t0 = datetime(2026, 10, 3, 12, 0, 0)
    assert record_detection("yawning", True, 0.4, t0) is True
    assert record_detection("yawning", True, 1.3, t0 + timedelta(seconds=1)) is False
    assert record_detection("yawning", True, 2.2, t0 + timedelta(seconds=2)) is False
    assert count_recent_events("yawning", 900, now=t0 + timedelta(seconds=3)) == 1


def test_three_separate_yawns_count_three_times():
    t0 = datetime(2026, 10, 3, 12, 0, 0)
    for i in range(3):
        base = t0 + timedelta(seconds=i * 20)
        record_detection("yawning", True, 1.0, base)
        record_detection("yawning", False, 0, base + timedelta(seconds=2))  # 中間回到正常 → 事件結束
    assert count_recent_events("yawning", 900, now=t0 + timedelta(seconds=70)) == 3


def test_duration_reset_or_long_gap_starts_a_new_event():
    t0 = datetime(2026, 10, 3, 12, 0, 0)
    record_detection("drowsiness", True, 5.0, t0)
    assert record_detection("drowsiness", True, 1.0, t0 + timedelta(seconds=1)) is True  # 秒數倒退＝重新計時
    assert record_detection("drowsiness", True, 2.0, t0 + timedelta(seconds=60)) is True  # 太久沒回報＝前一段早結束
    assert count_recent_events("drowsiness", 900, now=t0 + timedelta(seconds=61)) == 3


def test_continuous_closed_eyes_for_25_seconds_counts_once():
    t0 = datetime(2026, 10, 3, 12, 0, 0)
    for second in range(1, 26):
        record_detection("drowsiness", True, float(second), t0 + timedelta(seconds=second))
    assert count_recent_events("drowsiness", 60, now=t0 + timedelta(seconds=26)) == 1
