import brain2.weather_client as wc


class _FakeResponse:
    def raise_for_status(self):
        pass

    def json(self):
        return {"current": {"temperature_2m": 27.5, "weather_code": 2}}


def _capture_get(captured):
    def fake_get(url, params, timeout):
        captured.update(params)
        return _FakeResponse()

    return fake_get


def test_get_weather_context_uses_provided_coordinates(monkeypatch):
    # 設計文件§6：HMI有真實GPS，天氣不該永遠查寫死的雲科大
    captured = {}
    monkeypatch.setattr(wc.requests, "get", _capture_get(captured))
    assert wc.get_weather_context(lat=24.148, lon=120.674) == "多雲，氣溫約27.5度"
    assert captured["latitude"] == 24.148
    assert captured["longitude"] == 120.674


def test_get_weather_context_defaults_to_fixed_coordinates(monkeypatch):
    # 沒給座標時維持舊行為，既有呼叫端不用改
    captured = {}
    monkeypatch.setattr(wc.requests, "get", _capture_get(captured))
    wc.get_weather_context()
    assert captured["latitude"] == wc.LATITUDE
    assert captured["longitude"] == wc.LONGITUDE
