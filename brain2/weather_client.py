import time
import requests

# 雲科大（雲林縣斗六市）附近座標，未提供 GPS 時的預設值
LATITUDE = 23.6969
LONGITUDE = 120.5219

_CACHE_TTL_SEC = 300.0       # 5 分鐘內直接用快取，避免頻繁打外部 API 逾時
_STALE_MAX_SEC = 3600.0      # 網路抖動失敗時，最長沿用 1 小時內最後一次成功的天氣
_weather_cache: dict[tuple[float, float], tuple[float, str]] = {}
_last_success: tuple[float, str] | None = None

# Open-Meteo WMO 天氣代碼對照表
_WEATHER_CODE_DESCRIPTIONS = {
    0: "晴朗",
    1: "晴時多雲",
    2: "多雲",
    3: "陰天",
    45: "起霧",
    48: "起霧",
    51: "毛毛雨",
    53: "小雨",
    55: "中雨",
    56: "凍毛雨",
    57: "凍雨",
    61: "小雨",
    63: "中雨",
    65: "大雨",
    66: "凍雨",
    67: "強凍雨",
    71: "小雪",
    73: "中雪",
    75: "大雪",
    77: "雪粒",
    80: "陣雨",
    81: "陣雨",
    82: "強陣雨",
    85: "陣雪",
    86: "強陣雪",
    95: "雷雨",
    96: "雷雨伴冰雹",
    99: "強雷雨",
}


def get_weather_context(timeout: int = 6, lat: float | None = None, lon: float | None = None) -> str:
    global _last_success
    use_lat = lat if lat is not None else LATITUDE
    use_lon = lon if lon is not None else LONGITUDE
    key = (round(use_lat, 2), round(use_lon, 2))
    now = time.monotonic()

    cached = _weather_cache.get(key)
    if cached and (now - cached[0]) < _CACHE_TTL_SEC:
        return cached[1]

    try:
        response = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": use_lat,
                "longitude": use_lon,
                "current": "temperature_2m,weather_code",
            },
            timeout=max(timeout, 6),
        )
        response.raise_for_status()

        current = response.json()["current"]
        temperature = current["temperature_2m"]
        description = _WEATHER_CODE_DESCRIPTIONS.get(current["weather_code"], "多雲")
        result = f"{description}，氣溫約{temperature}度"
        _weather_cache[key] = (now, result)
        _last_success = (now, result)
        return result
    except Exception:
        if cached and (now - cached[0]) < _STALE_MAX_SEC:
            return cached[1]
        if _last_success and (now - _last_success[0]) < _STALE_MAX_SEC:
            return _last_success[1]
        raise
