import requests

# 雲科大（雲林縣斗六市）附近座標，先寫死不做成參數——
# 這次的重點是「證明能查到即時資訊」，不是做成通用的多地點系統
LATITUDE = 23.6969
LONGITUDE = 120.5219

# Open-Meteo 用數字代碼代表天氣狀況（WMO 標準），
# 這張表只挑跟開車風險有關的幾種，翻成中文描述
_WEATHER_CODE_DESCRIPTIONS = {
    0: "晴朗",
    1: "晴時多雲",
    2: "多雲",
    3: "陰天",
    45: "起霧",
    48: "起霧",
    51: "小雨",
    53: "中雨",
    55: "大雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    80: "陣雨",
    81: "陣雨",
    82: "強陣雨",
    95: "雷雨",
}


def get_weather_context(timeout: int = 3, lat: float | None = None, lon: float | None = None) -> str:
    # Open-Meteo 不用金鑰、不用登入，直接打這個網址、帶座標跟想要的欄位就好。
    # 2026-10-01新增（設計文件§6）：可以傳真實座標；沒傳就維持原本寫死的雲科大座標。
    # 之前天氣永遠查雲科大，HMI明明有GPS卻用不到，現在由呼叫端決定
    response = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": lat if lat is not None else LATITUDE,
            "longitude": lon if lon is not None else LONGITUDE,
            "current": "temperature_2m,weather_code",
        },
        timeout=timeout,
    )
    response.raise_for_status()

    current = response.json()["current"]
    temperature = current["temperature_2m"]
    # .get(..., "天氣狀況不明")：查到不在對照表裡的代碼時的防呆，
    # 不讓程式因為遇到沒列進去的天氣代碼而整個報錯
    description = _WEATHER_CODE_DESCRIPTIONS.get(current["weather_code"], "天氣狀況不明")

    return f"{description}，氣溫約{temperature}度"
