import socket

import pytest

from brain2.weather_client import get_weather_context


def _internet_is_reachable() -> bool:
    # 嘗試連上 Open-Meteo 的伺服器，連得上代表網路是通的
    try:
        with socket.create_connection(("api.open-meteo.com", 443), timeout=2):
            return True
    except OSError:
        return False


# 沒有網路的話跳過，不要讓隊友在斷網環境下跑測試整套失敗
@pytest.mark.skipif(not _internet_is_reachable(), reason="連不上網路，跳過這個測試")
def test_get_weather_context_returns_nonempty_string():
    result = get_weather_context()
    assert isinstance(result, str)
    assert len(result) > 0
