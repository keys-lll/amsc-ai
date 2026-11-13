from brain2.time_context import get_time_period, get_time_risk_note, is_night


def test_deep_night_hour_returns_nonempty_note():
    # 情境：凌晨 3 點，落在高風險時段（2點到6點）中間
    result = get_time_risk_note(hour=3)
    assert len(result) > 0


def test_boundary_hour_two_is_included():
    # 情境：剛好 2 點整，邊界應該算在高風險時段內
    result = get_time_risk_note(hour=2)
    assert len(result) > 0


def test_boundary_hour_six_is_excluded():
    # 情境：剛好 6 點整，邊界應該算已經脫離高風險時段
    result = get_time_risk_note(hour=6)
    assert result == ""


def test_afternoon_hour_returns_empty_note():
    # 情境：下午 2 點，正常時段，不該有任何提示
    result = get_time_risk_note(hour=14)
    assert result == ""


# is_night 是獨立於 get_time_risk_note 的另一個時間判斷：
# 「黑夜」定義是晚上6點到早上6點，範圍比「高風險時段」（凌晨2-6點）更寬，
# 用途也不同（判斷天色暗不暗，不是疲勞駕駛統計風險），兩者刻意分開、不互相取代
def test_evening_hour_is_night():
    # 情境：晚上6點整，邊界應該算進黑夜
    assert is_night(hour=18) is True


def test_early_morning_hour_is_night():
    # 情境：凌晨5點，還在黑夜範圍內
    assert is_night(hour=5) is True


def test_six_am_is_not_night():
    # 情境：早上6點整，邊界應該算脫離黑夜
    assert is_night(hour=6) is False


def test_afternoon_hour_is_not_night():
    # 情境：下午2點，白天，不是黑夜
    assert is_night(hour=14) is False


# 2026-09-23新增：get_time_period 把一天分成三段，給HMI獨立顯示用
# （不像 get_time_risk_note／is_night 只回傳「有沒有風險」，這個回傳的是類別本身）
def test_morning_hour_returns_morning():
    assert get_time_period(hour=8) == "morning"


def test_boundary_hour_six_is_morning():
    # 情境：早上6點整，跟 is_night 用同一個邊界（6點脫離黑夜），應該算早上
    assert get_time_period(hour=6) == "morning"


def test_boundary_hour_twelve_is_afternoon():
    # 情境：中午12點整，邊界算進下午
    assert get_time_period(hour=12) == "afternoon"


def test_afternoon_hour_returns_afternoon():
    assert get_time_period(hour=15) == "afternoon"


def test_boundary_hour_eighteen_is_night():
    # 情境：晚上6點整，跟 is_night 用同一個邊界，應該算夜間
    assert get_time_period(hour=18) == "night"


def test_late_night_hour_returns_night():
    assert get_time_period(hour=23) == "night"


def test_early_morning_hour_before_six_returns_night():
    assert get_time_period(hour=3) == "night"
