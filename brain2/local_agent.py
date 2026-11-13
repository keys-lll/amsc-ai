from datetime import datetime

from brain2.local_client import SIGNAL_NAMES, call_ollama_generate
from brain2.time_context import get_time_risk_note
from brain2.weather_client import get_weather_context


def decide_escalation(
    priority: str,
    signal_type: str,
    duration_sec: int,
    weather: str | None = None,
    hour: int | None = None,
    model: str = "gemma4:e2b",
    timeout: int = 20,
) -> str:
    # 只有 normal 才有「升級」的意義：none 沒有偵測到任何東西、urgent 已經是最高等級，
    # 這兩種情況直接短路回傳，不用浪費一次 AI 呼叫去問一個沒有意義的問題
    if priority != "normal":
        return priority

    signal_name = SIGNAL_NAMES.get(signal_type, signal_type)

    # weather/hour 沒傳的話才真的去查即時資料；測試時可以直接指定，
    # 不用依賴當下真實的天氣或時間才能驗證邏輯
    if weather is None:
        try:
            weather = get_weather_context()
        except Exception:
            weather = "未知"

    if hour is None:
        hour = datetime.now().hour
    time_note = get_time_risk_note(hour) or "非高風險時段"

    prompt = (
        "你是駕駛安全判斷助理。根據以下資訊，判斷這次的警戒等級是否需要"
        "從「normal（正常）」升級為「urgent（緊急）」。"
        "只能回答「升級」或「維持」這兩個詞其中一個，不要加任何解釋。\n\n"
        f"訊號類型：{signal_name}\n"
        f"持續時間：{duration_sec}秒\n"
        f"目前天氣：{weather}\n"
        f"時段風險：{time_note}\n\n"
        "判斷："
    )

    try:
        answer = call_ollama_generate(prompt, model=model, timeout=timeout)
    except Exception:
        # Agent 出錯就保守維持原本規則算出來的等級，不能因為這個加值功能
        # 掛掉，就反而讓使用者收到錯誤或更糟的判斷
        return priority

    if "升級" in answer:
        return "urgent"
    return priority
