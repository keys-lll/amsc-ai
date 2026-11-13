def get_time_risk_note(hour: int) -> str:
    # 凌晨2點到6點（不含6點）是我們知識庫裡也提到的疲勞駕駛高風險時段，
    # 這裡用同一個門檻，讓「即時資訊」跟「知識庫」的判斷標準保持一致
    if 2 <= hour < 6:
        return "現在是凌晨疲勞駕駛高風險時段，應提高警覺"
    return ""


def is_night(hour: int) -> bool:
    # 「黑夜」跟上面的「高風險時段」是兩個不同概念，範圍也不一樣：
    # 這裡是晚上6點到早上6點（不含6點），單純判斷天色暗不暗（能見度問題），
    # 不是疲勞駕駛統計上的風險時段，兩者刻意分開、互不取代
    return hour >= 18 or hour < 6


def get_time_period(hour: int) -> str:
    # 2026-09-23新增：把一天分成三段給HMI獨立顯示用（例如畫時鐘圖示），
    # 跟 is_night 用同一個邊界（6點、18點），不重新定義一次，避免兩邊標準兜不起來
    if is_night(hour):
        return "night"
    return "morning" if hour < 12 else "afternoon"
