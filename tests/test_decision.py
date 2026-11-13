import pytest
from datetime import datetime, timedelta

from brain2.decision import check_frequency_urgent, get_environmental_message, judge
from brain2.event_history import clear_history, record_event


def test_drowsiness_over_new_threshold_is_urgent():
    # 情境：閉眼、持續3秒——新門檻是「超過2秒」，3秒符合
    assert judge(signal_type="drowsiness", detected=True, duration_sec=3) == "urgent"


def test_drowsiness_at_new_threshold_boundary_is_normal():
    # 情境：閉眼剛好2秒，「超過2秒」不成立（2不大於2），還不到緊急
    assert judge(signal_type="drowsiness", detected=True, duration_sec=2) == "normal"


def test_inattention_over_new_threshold_is_urgent():
    # 情境：分心、持續3秒——新門檻也是「超過2秒」
    assert judge(signal_type="inattention", detected=True, duration_sec=3) == "urgent"


def test_yawning_short_duration_is_normal_regardless_of_weather():
    # 情境：打哈欠只有2秒，沒超過3秒門檻，不管天氣如何都還是normal
    result = judge(
        signal_type="yawning", detected=True, duration_sec=2,
        weather="大雨，氣溫約18度", hour=3,
    )
    assert result == "normal"


# 2026-10-03必修（判斷端 6）：「哈欠 >3 秒＋雨／霧／凌晨 → urgent」是死規則（大腦①的哈欠不會送 >3 秒的封包），
# 已從 judge() 刪除。下面四個測試改成「不管哈欠多久、天氣多差、幾點，單次哈欠都只是 normal」，
# 哈欠升級只剩頻率規則（15 分鐘 3 次，見 TestFrequency 那組測試）
@pytest.mark.parametrize(
    "weather,hour",
    [("大雨，氣溫約18度", 14), ("起霧，氣溫約15度", 14), ("晴朗，氣溫約20度", 3), ("晴朗，氣溫約25度", 14)],
)
def test_single_long_yawn_is_only_normal_regardless_of_weather_and_hour(weather, hour):
    assert judge(signal_type="yawning", detected=True, duration_sec=4, weather=weather, hour=hour) == "normal"


def test_judge_yawning_does_not_look_up_weather_anymore(monkeypatch):
    # 規則刪掉後 judge 不該為了哈欠再去查天氣（那是一次網路請求）
    import brain2.decision as decision

    def boom():
        raise AssertionError("judge 不應該查天氣")

    monkeypatch.setattr(decision, "get_weather_context", boom)
    assert decision.judge(signal_type="yawning", detected=True, duration_sec=5) == "normal"


def test_nothing_detected_is_none():
    # 情境：根本沒偵測到任何疲勞訊號，不管其他欄位是什麼，一律回傳none
    assert judge(signal_type="unknown", detected=False, duration_sec=0) == "none"


# get_environmental_message 是獨立於 judge() 之外的另一條路徑：
# 不管有沒有偵測到疲勞訊號，都會回傳 (訊息文字, 是否算警示) 這個組合，
# 依「夜間」「天氣不好」兩個條件各自獨立判斷，訊息內容要對應到實際觸發的原因
def test_night_only_returns_night_specific_message():
    message, is_alert = get_environmental_message(weather="晴朗，氣溫約20度", hour=22)
    assert "夜間" in message
    assert is_alert is True


def test_bad_weather_only_returns_weather_specific_message():
    message, is_alert = get_environmental_message(weather="大雨，氣溫約18度", hour=14)
    assert "天候不佳" in message
    assert is_alert is True


def test_night_and_bad_weather_together_mentions_both():
    message, is_alert = get_environmental_message(weather="大雨，氣溫約18度", hour=22)
    assert "夜間" in message
    assert "天候不佳" in message
    assert is_alert is True


def test_daytime_good_weather_returns_pleasant_greeting():
    message, is_alert = get_environmental_message(weather="晴朗，氣溫約25度", hour=14)
    assert "一路平安" in message
    assert is_alert is False


# check_frequency_urgent 是另一條獨立路徑：就算單次持續時間沒有超過門檻，
# 只要「累積次數」在指定時間範圍內超標，也該判定成 urgent
class TestCheckFrequencyUrgent:
    def setup_method(self):
        # 每個測試開始前清空記事本，避免測試之間互相干擾
        clear_history()

    def teardown_method(self):
        clear_history()

    def test_drowsiness_twenty_times_within_one_minute_is_urgent(self):
        now = datetime(2026, 9, 22, 12, 0, 0)
        for i in range(20):
            record_event("drowsiness", timestamp=now - timedelta(seconds=i))
        assert check_frequency_urgent("drowsiness", now=now) is True

    def test_drowsiness_under_twenty_times_is_not_urgent(self):
        now = datetime(2026, 9, 22, 12, 0, 0)
        for i in range(19):
            record_event("drowsiness", timestamp=now - timedelta(seconds=i))
        assert check_frequency_urgent("drowsiness", now=now) is False

    def test_yawning_three_times_within_fifteen_minutes_is_urgent(self):
        now = datetime(2026, 9, 22, 12, 0, 0)
        for i in range(3):
            record_event("yawning", timestamp=now - timedelta(minutes=i * 5))
        assert check_frequency_urgent("yawning", now=now) is True

    def test_yawning_under_three_times_is_not_urgent(self):
        now = datetime(2026, 9, 22, 12, 0, 0)
        for i in range(2):
            record_event("yawning", timestamp=now - timedelta(minutes=i * 5))
        assert check_frequency_urgent("yawning", now=now) is False

    def test_inattention_has_no_frequency_rule(self):
        # 分心目前只有單次時間門檻，沒有定義頻率規則，不該被誤判成urgent
        now = datetime(2026, 9, 22, 12, 0, 0)
        for i in range(50):
            record_event("inattention", timestamp=now - timedelta(seconds=i))
        assert check_frequency_urgent("inattention", now=now) is False
