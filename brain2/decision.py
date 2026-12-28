from datetime import datetime

from brain2.event_history import count_recent_events
from brain2.time_context import is_night
from brain2.weather_client import get_weather_context

# 各訊號類型的頻率門檻：(時間範圍秒數, 次數門檻)。
# inattention 沒有列在這裡，代表它目前沒有定義頻率規則，只有單次時間門檻
FREQUENCY_THRESHOLDS = {
    "drowsiness": (60, 20),  # 一分鐘內20次
    "yawning": (15 * 60, 3),  # 15分鐘內3次
}


def judge(
    signal_type: str,
    detected: bool,
    duration_sec: int,
    weather: str | None = None,
    hour: int | None = None,
) -> str:
    # 沒有偵測到任何疲勞訊號，代表駕駛狀態正常，回傳「none」
    if not detected:
        return "none"

    # 閉眼（drowsiness）持續達 1.2 秒立即判定為緊急，避免駕駛真的閉眼卻未出現紅屏與語音警示；
    # 分心（inattention）維持超過 2 秒才緊急，避免短暫看後照鏡誤報
    if signal_type == "drowsiness" and duration_sec >= 1.2:
        return "urgent"
    if signal_type == "inattention" and duration_sec > 2:
        return "urgent"

    # 2026-10-03必修（判斷端 6，批判報告）：原本這裡有一條「打哈欠 >3 秒＋雨／霧／凌晨 → urgent」，
    # 已刪除。為什麼是死規則：大腦①的哈欠每次只送一次、時長最多約 2–3 秒（為了避免「15 分鐘 3 次」被
    # 重送灌水，不能每秒重送），所以 duration_sec>3 的哈欠封包實際上永遠不會出現，demo 也演不出來。
    # 哈欠升級只剩「頻率規則」（FREQUENCY_THRESHOLDS：15 分鐘 3 次）這一條路。
    # weather／hour 參數保留（呼叫端與舊測試仍會傳），但 judge 不再使用它們。

    # 其他情況（哈欠、輕微閉眼／分心）都還不到最高警戒
    return "normal"


def get_environmental_message(weather: str | None = None, hour: int | None = None) -> tuple[str, bool]:
    # 這是獨立於 judge() 之外的另一條路徑：不管有沒有偵測到疲勞訊號，
    # 都要回傳 (訊息文字, 是否算警示)，讓 app.py 據此決定要不要顯示警示、
    # 還是單純顯示一句問候——跟「有沒有偵測到疲勞」完全無關
    if weather is None:
        try:
            weather = get_weather_context()
        except Exception:
            weather = ""
    if hour is None:
        hour = datetime.now().hour

    night = is_night(hour)
    weather_is_bad = ("雨" in weather) or ("霧" in weather)

    # 夜間、天氣不好是兩個獨立的判斷，訊息內容要對應到實際觸發的原因，
    # 兩者都符合時就把兩句話合併，不要只講其中一個、漏掉另一個真正的風險
    if night and weather_is_bad:
        return "現在是夜間，且天候不佳，請特別小心駕駛", True
    if night:
        return "現在是夜間，請小心駕駛", True
    if weather_is_bad:
        return "外面天候不佳（下雨或起霧），請小心駕駛", True

    # 兩個風險因素都沒有，代表路況良好，給一句正向的問候，
    # 不要讓使用者在「什麼都正常」時看到的畫面是一片空白
    return "路況良好，祝您一路平安！", False


def check_frequency_urgent(signal_type: str, now: datetime | None = None) -> bool:
    # 就算單次持續時間沒超過門檻，只要「累積次數」在指定時間範圍內超標，
    # 也代表風險真實存在，該判定成urgent——這是獨立於 judge() 單次判斷之外的另一條路徑
    if signal_type not in FREQUENCY_THRESHOLDS:
        return False

    window_seconds, threshold_count = FREQUENCY_THRESHOLDS[signal_type]
    return count_recent_events(signal_type, window_seconds=window_seconds, now=now) >= threshold_count
