# 2026-10-05新增：Google Places 優先、OSM 備援、內建清單保底。全部 mock requests，不連網、不需要真金鑰。
import json

import pytest
import requests

from brain2 import google_places as gp
from brain2 import nearby_stops_client as nsc

LAT, LON = 23.6969, 120.5219
FAKE_KEY = "test-key-not-real"


class _GoogleResp:
    def __init__(self, places=None, status_code=200, bad_json=False):
        self.status_code = status_code
        self._places = places
        self._bad_json = bad_json

    def json(self):
        if self._bad_json:
            raise ValueError("not json")
        return {} if self._places is None else {"places": self._places}


class _OsmResp:
    status_code = 200

    def __init__(self, elements):
        self._elements = elements

    def raise_for_status(self):
        pass

    def json(self):
        return {"elements": self._elements}


def _place(name, lat, lon, open_now=None, address="雲林縣斗六市某路1號"):
    p = {"id": f"id-{name}", "displayName": {"text": name, "languageCode": "zh-TW"},
         "formattedAddress": address, "location": {"latitude": lat, "longitude": lon}}
    if open_now is not None:
        p["currentOpeningHours"] = {"openNow": open_now}
    return p


PLACES = [
    _place("遠的全家", 23.7100, 120.5400, open_now=True),
    _place("近的7-11", 23.6975, 120.5225, open_now=True),
]
OSM_ELEMENTS = [{"lat": 23.6980, "lon": 120.5230, "tags": {"name": "OSM超商"}}]


@pytest.fixture(autouse=True)
def _clean():
    nsc._poi_cache.cache_clear()
    yield
    nsc._poi_cache.cache_clear()


def _router(google=None, osm=None, calls=None):
    # 依網址把 requests.post 分流到「假 Google」或「假 Overpass」；google/osm 可以是回應物件或例外
    def fake_post(url, *args, **kwargs):
        provider = "google" if url == gp.GOOGLE_PLACES_URL else "osm"
        if calls is not None:
            calls.append((provider, url, kwargs))
        result = google if provider == "google" else osm
        if isinstance(result, Exception):
            raise result
        if result is None:
            raise AssertionError(f"不該打 {provider}")
        return result

    return fake_post


# ---- 1. 類型對照、FieldMask、body ----
def test_type_mapping_matches_brief():
    assert gp.GOOGLE_TYPES == {
        "fuel": "gas_station", "rest_area": "rest_stop", "toilets": "public_bathroom",
        "convenience": "convenience_store", "restaurant": "restaurant", "fast_food": "fast_food_restaurant",
        "cafe": "cafe", "clothes": "clothing_store", "pharmacy": "pharmacy", "supermarket": "supermarket",
    }
    # 每個 Google 類型都是判斷端認得的 POI 類型
    assert set(gp.GOOGLE_TYPES) <= set(nsc._POI_QUERIES)


def test_request_headers_and_body(monkeypatch):
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", FAKE_KEY)
    calls = []
    monkeypatch.setattr(gp.requests, "post", _router(google=_GoogleResp(PLACES), calls=calls))
    gp.search_nearby("toilets", 23.697, 120.522, timeout=2)
    (_, url, kwargs), = calls
    assert url == "https://places.googleapis.com/v1/places:searchNearby"
    assert kwargs["headers"]["X-Goog-Api-Key"] == FAKE_KEY
    assert kwargs["headers"]["X-Goog-FieldMask"] == (
        "places.id,places.displayName,places.formattedAddress,places.location,places.currentOpeningHours.openNow"
    )
    assert kwargs["timeout"] == 2
    body = kwargs["json"]
    assert body["includedTypes"] == ["public_bathroom"]
    assert body["maxResultCount"] == 5
    assert body["rankPreference"] == "DISTANCE"
    assert body["languageCode"] == "zh-TW"
    circle = body["locationRestriction"]["circle"]
    assert circle["center"] == {"latitude": 23.697, "longitude": 120.522} and circle["radius"] == 3000


# ---- 2. 解析與距離排序 ----
def test_parse_and_sort_by_distance(monkeypatch):
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", FAKE_KEY)
    monkeypatch.setattr(gp.requests, "post", _router(google=_GoogleResp(PLACES + [{"id": "no-loc"}])))
    result = gp.search_nearby("convenience", LAT, LON, timeout=2)
    assert result.origin == "google" and result.provider == "google"
    assert [c["name"] for c in result] == ["近的7-11", "遠的全家"]  # 沒座標的被丟掉、依距離排序
    first = result[0]
    assert first["address"] == "雲林縣斗六市某路1號" and first["open_now"] is True
    assert first["lat"] == 23.6975 and first["lon"] == 120.5225


def test_rest_area_drops_places_not_named_like_rest_stops(monkeypatch):
    # 2026-10-05實測：Google rest_stop 在台中回了三溫暖，不能唸給駕駛聽
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", FAKE_KEY)
    places = [_place("青葉東京男士三溫暖", 23.6975, 120.5225), _place("國道三號古坑服務區", 23.70, 120.53)]
    monkeypatch.setattr(gp.requests, "post", _router(google=_GoogleResp(places)))
    assert [c["name"] for c in gp.search_nearby("rest_area", LAT, LON, timeout=2)] == ["國道三號古坑服務區"]


def test_empty_google_response_is_empty_candidates(monkeypatch):
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", FAKE_KEY)
    monkeypatch.setattr(gp.requests, "post", _router(google=_GoogleResp(None)))
    assert len(gp.search_nearby("rest_area", LAT, LON, timeout=2)) == 0


def test_record_and_text_use_google_first(monkeypatch):
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", FAKE_KEY)
    calls = []
    monkeypatch.setattr(nsc.requests, "post", _router(google=_GoogleResp(PLACES), calls=calls))
    record = nsc.find_nearest_poi_record("convenience", lat=LAT, lon=LON)
    assert record["name"] == "近的7-11" and record["provider"] == "google" and record["origin"] == "live"
    assert record["source"] == "google" and record["open_now"] is True
    text = nsc.find_nearest_poi("convenience", lat=LAT, lon=LON)
    assert text.startswith("最近的超商是近的7-11") and "距離約" in text and "未營業" not in text
    assert text.origin == "cache" and text.provider == "google"
    assert [c[0] for c in calls] == ["google"]  # 第二次走快取


def test_closed_store_sentence_says_not_open(monkeypatch):
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", FAKE_KEY)
    closed = [_place("打烊的店", 23.6975, 120.5225, open_now=False)]
    monkeypatch.setattr(nsc.requests, "post", _router(google=_GoogleResp(closed)))
    text = nsc.find_nearest_poi("restaurant", lat=LAT, lon=LON)
    assert text.endswith("，目前未營業") and "距離約" in text


# ---- 3. 失敗 → 退回 OSM（驗證順序）----
@pytest.mark.parametrize(
    "google_result",
    [_GoogleResp(status_code=429), requests.exceptions.Timeout("slow"), _GoogleResp(status_code=500),
     _GoogleResp(status_code=403), _GoogleResp(bad_json=True)],
    ids=["429", "timeout", "500", "403", "bad-json"],
)
def test_google_failure_falls_back_to_osm(monkeypatch, google_result):
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", FAKE_KEY)
    calls = []
    monkeypatch.setattr(nsc.requests, "post", _router(google=google_result, osm=_OsmResp(OSM_ELEMENTS), calls=calls))
    record = nsc.find_nearest_poi_record("convenience", lat=LAT, lon=LON)
    assert record["name"] == "OSM超商" and record["provider"] == "osm"
    assert [c[0] for c in calls] == ["google", "osm"]  # 先 Google、後 OSM
    assert gp.breaker_open()


def test_missing_key_skips_google_silently(monkeypatch):
    monkeypatch.delenv("GOOGLE_PLACES_API_KEY", raising=False)
    calls = []
    monkeypatch.setattr(nsc.requests, "post", _router(osm=_OsmResp(OSM_ELEMENTS), calls=calls))
    record = nsc.find_nearest_poi_record("convenience", lat=LAT, lon=LON)
    assert record["provider"] == "osm" and [c[0] for c in calls] == ["osm"]
    assert not gp.breaker_open()  # 沒金鑰不是故障，不開斷路器
    with pytest.raises(gp.GooglePlacesUnavailable):
        gp.search_nearby("convenience", LAT, LON, timeout=1)


def test_google_and_osm_down_uses_builtin_list(monkeypatch):
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", FAKE_KEY)
    calls = []
    monkeypatch.setattr(
        nsc.requests, "post",
        _router(google=_GoogleResp(status_code=429), osm=requests.exceptions.ConnectionError("down"), calls=calls),
    )
    record = nsc.find_nearest_poi_record("convenience", lat=LAT, lon=LON)
    assert record["provider"] == "fallback" and record["origin"] == "fallback"
    assert calls[0][0] == "google" and all(c[0] == "osm" for c in calls[1:]) and len(calls) > 1
    assert nsc.last_provider() == "fallback"


def test_type_without_google_mapping_goes_straight_to_osm(monkeypatch):
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", FAKE_KEY)
    calls = []
    monkeypatch.setattr(nsc.requests, "post", _router(osm=_OsmResp(OSM_ELEMENTS), calls=calls))
    nsc.find_nearest_poi("atm", lat=LAT, lon=LON)
    assert [c[0] for c in calls] == ["osm"]


def test_http_400_does_not_trip_google_breaker(monkeypatch):
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", FAKE_KEY)
    monkeypatch.setattr(nsc.requests, "post", _router(google=_GoogleResp(status_code=400), osm=_OsmResp(OSM_ELEMENTS)))
    assert nsc.find_nearest_poi_record("rest_area", lat=LAT, lon=LON)["provider"] == "osm"
    assert not gp.breaker_open()


# ---- 4. 斷路器 120 秒（與 OSM 分開）----
def test_google_breaker_120_seconds_and_separate_from_osm(monkeypatch):
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", FAKE_KEY)
    now = [1000.0]
    monkeypatch.setattr(gp.time, "monotonic", lambda: now[0])
    calls = []
    monkeypatch.setattr(nsc.requests, "post", _router(google=_GoogleResp(status_code=429), osm=_OsmResp(OSM_ELEMENTS), calls=calls))
    nsc.find_nearest_poi_record("fuel", lat=LAT, lon=LON)
    assert gp.breaker_open() and not nsc.breaker_open()  # Google 開，OSM 沒事
    assert gp.BREAKER_SECONDS == 120

    calls.clear()
    now[0] += 119
    nsc.find_nearest_poi_record("pharmacy", lat=LAT, lon=LON)
    assert [c[0] for c in calls] == ["osm"]  # 120 秒內不再打 Google

    calls.clear()
    now[0] += 2  # 過了 120 秒
    monkeypatch.setattr(nsc.requests, "post", _router(google=_GoogleResp(PLACES), calls=calls))
    assert nsc.find_nearest_poi_record("cafe", lat=LAT, lon=LON)["provider"] == "google"
    assert [c[0] for c in calls] == ["google"]


def test_osm_breaker_open_does_not_block_google(monkeypatch):
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", FAKE_KEY)
    nsc.trip_breaker("測試")
    monkeypatch.setattr(nsc.requests, "post", _router(google=_GoogleResp(PLACES)))
    assert nsc.find_nearest_poi_record("convenience", lat=LAT, lon=LON)["provider"] == "google"


# ---- 5. 快取 key 含來源 ----
def test_cache_keys_are_per_provider(monkeypatch):
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", FAKE_KEY)
    monkeypatch.setattr(nsc.requests, "post", _router(google=_GoogleResp(PLACES)))
    nsc.find_nearest_poi_record("convenience", lat=LAT, lon=LON)
    assert nsc._poi_cache.get(("google", "convenience", 23.697, 120.522)) is not None
    assert nsc._poi_cache.get(("osm", "convenience", 23.697, 120.522)) is None

    # Google 斷了（斷路器開）→ OSM 查到的結果存在 osm key，不會蓋掉 google key
    gp.trip_breaker("測試")
    nsc._poi_cache._data.pop(("google", "convenience", 23.697, 120.522))
    monkeypatch.setattr(nsc.requests, "post", _router(osm=_OsmResp(OSM_ELEMENTS)))
    assert nsc.find_nearest_poi_record("convenience", lat=LAT, lon=LON)["provider"] == "osm"
    assert nsc._poi_cache.get(("osm", "convenience", 23.697, 120.522))[0]["tags"]["name"] == "OSM超商"


def test_google_cache_hit_used_even_when_breaker_open(monkeypatch):
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", FAKE_KEY)
    monkeypatch.setattr(nsc.requests, "post", _router(google=_GoogleResp(PLACES)))
    nsc.find_nearest_poi_record("convenience", lat=LAT, lon=LON)
    gp.trip_breaker("測試")
    monkeypatch.setattr(nsc.requests, "post", _router())  # 任何網路都不該打
    record = nsc.find_nearest_poi_record("convenience", lat=LAT, lon=LON)
    assert record["origin"] == "cache" and record["provider"] == "google" and record["name"] == "近的7-11"


# ---- 6. /status poi_provider 與決策 log ----
def test_status_poi_provider(monkeypatch):
    from brain2 import app as app_module

    client = app_module.app.test_client()
    assert client.get("/status").get_json()["poi_provider"] == "none"
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", FAKE_KEY)
    monkeypatch.setattr(nsc.requests, "post", _router(google=_GoogleResp(PLACES)))
    nsc.find_nearest_poi("convenience", lat=LAT, lon=LON)
    body = client.get("/status").get_json()
    assert body["poi_provider"] == "google" and body["poi_fallback_active"] is False

    monkeypatch.setattr(nsc.requests, "post", _router(google=_GoogleResp(status_code=429), osm=_OsmResp(OSM_ELEMENTS)))
    nsc.find_nearest_poi("fuel", lat=LAT, lon=LON)
    assert client.get("/status").get_json()["poi_provider"] == "osm"


def test_decision_log_value_shows_provider():
    from brain2.app import _poi_log_value

    text = nsc._PoiText("最近的超商是X")
    text.origin, text.provider = "cache", "google"
    assert _poi_log_value(text) == "google/cache"
    assert _poi_log_value({"provider": "fallback", "origin": "fallback"}) == "fallback/fallback"
    assert _poi_log_value(None) == "none"


# ---- 7. 內建清單產生工具 ----
def test_build_tool_skips_without_key(monkeypatch, capsys):
    import tools.build_poi_fallback as tool

    monkeypatch.delenv("GOOGLE_PLACES_API_KEY", raising=False)
    monkeypatch.setattr(tool, "backup_old_file", lambda *a, **k: pytest.fail("沒金鑰不該備份"))
    assert tool.main() == 0
    assert "沒有金鑰，跳過" in capsys.readouterr().out


def test_build_tool_output_format_and_keeps_old_on_failure():
    import tools.build_poi_fallback as tool

    old = {"23.697,120.522": {"fuel": [{"name": "舊加油站", "lat": 1, "lon": 2, "type": "fuel"}], "rest_area": []}}

    def fake_search(poi_type, lat, lon):
        assert (lat, lon) == (23.697, 120.522)
        if poi_type == "fuel":
            raise gp.GooglePlacesUnavailable("429")
        return [{"name": f"G-{poi_type}", "lat": 23.7 + i * 0.001, "lon": 120.5, "tags": {}} for i in range(20)]

    new, ok = tool.build(old, search=fake_search)
    entry = new["23.697,120.522"]
    assert entry["fuel"] == old["23.697,120.522"]["fuel"]  # 失敗保留舊資料
    assert len(entry["convenience"]) == 15  # 每類最多 15 筆
    assert entry["convenience"][0] == {"name": "G-convenience", "lat": 23.7, "lon": 120.5,
                                       "type": "convenience", "provider": "google"}
    assert ok == len(gp.GOOGLE_TYPES) - 1
    json.dumps(new, ensure_ascii=False)  # 可序列化


def test_build_tool_backup_never_overwrites(tmp_path):
    import tools.build_poi_fallback as tool

    src = tmp_path / "poi_fallback.json"
    backup = tmp_path / "poi_fallback.osm-backup.json"
    src.write_text('{"osm": 1}', encoding="utf-8")
    assert tool.backup_old_file(str(src), str(backup)) == str(backup)  # 第一次：OSM 版 → osm-backup
    assert json.loads(backup.read_text(encoding="utf-8")) == {"osm": 1}

    src.write_text('{"google": 1}', encoding="utf-8")
    second = tool.backup_old_file(str(src), str(backup))  # 第二次：osm-backup 不動，另存時間戳備份
    assert second != str(backup) and second.endswith(".bak.json")
    assert json.loads(backup.read_text(encoding="utf-8")) == {"osm": 1}
    assert json.loads(open(second, encoding="utf-8").read()) == {"google": 1}


def test_google_results_are_cleaned_like_seed_file(monkeypatch):
    # 2026-10-05實測：Google 把「蝦皮店到店」算超商、廁所名字只有「WC」
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", FAKE_KEY)
    conv = [_place("蝦皮店到店 斗六中堅 - 智取店", 23.6970, 120.5220), _place("全家便利商店 斗六龍潭店", 23.70, 120.53)]
    monkeypatch.setattr(gp.requests, "post", _router(google=_GoogleResp(conv)))
    assert [c["name"] for c in gp.search_nearby("convenience", LAT, LON, timeout=2)] == ["全家便利商店 斗六龍潭店"]
    nsc._poi_cache.cache_clear()
    monkeypatch.setenv("GOOGLE_PLACES_API_KEY", FAKE_KEY)
    monkeypatch.setattr(nsc.requests, "post", _router(google=_GoogleResp([_place("WC", 23.6975, 120.5225)])))
    text = nsc.find_nearest_poi("toilets", lat=LAT, lon=LON)
    assert text.startswith("最近的公廁距離約")


def test_build_tool_cleans_noise():
    import tools.build_poi_fallback as tool

    rows = [{"name": "蝦皮店到店", "lat": 1, "lon": 1}, {"name": "全家", "lat": 2, "lon": 2}]
    assert [r["name"] for r in tool.entries_from_candidates(rows, "convenience")] == ["全家"]
