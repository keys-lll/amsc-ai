import socket

import pytest

from brain2.nearby_stops_client import (
    _find_nearest_poi_cached,
    detect_poi_query,
    find_nearest_convenience_store,
    find_nearest_poi,
)


def _overpass_is_reachable() -> bool:
    # 嘗試連上 Overpass API 鏡像站的伺服器，連得上代表網路是通的。
    # 用 maps.mail.ru 而不是官方的 overpass-api.de——
    # 官方主伺服器從這個網路完全連不上（連首頁都406，應該是共用IP被封鎖）
    try:
        with socket.create_connection(("maps.mail.ru", 443), timeout=3):
            return True
    except OSError:
        return False


# 沒有網路的話跳過，不要讓隊友在斷網環境下跑測試整套失敗
@pytest.mark.skipif(not _overpass_is_reachable(), reason="連不上網路，跳過這個測試")
def test_find_nearest_convenience_store_returns_nonempty_string():
    result = find_nearest_convenience_store()
    assert isinstance(result, str)
    assert len(result) > 0


@pytest.mark.skipif(not _overpass_is_reachable(), reason="連不上網路，跳過這個測試")
def test_find_nearest_convenience_store_includes_branch_or_address():
    # 2026-09-29改：實際的快取現在在共用的 find_nearest_poi 上
    # （find_nearest_convenience_store 只是包一層固定用"convenience"呼叫它），
    # 清掉快取要清 find_nearest_poi 的，才能確保這次是真的重新查詢
    _find_nearest_poi_cached.cache_clear()
    result = find_nearest_convenience_store()
    # 「全家便利商店」這個品牌名稱本身就有「店」字，不能拿來當作「有更具體資訊」
    # 的證據；改用地址才會出現的字（路/街/號），這樣才是有效的驗證
    assert any(keyword in result for keyword in ("路", "街", "號"))


@pytest.mark.skipif(not _overpass_is_reachable(), reason="連不上網路，跳過這個測試")
def test_find_nearest_poi_supports_fuel_station():
    # 2026-09-29新增：驗證通用版能查加油站（amenity=fuel），
    # 不是只有超商這一種POI類型
    _find_nearest_poi_cached.cache_clear()
    result = find_nearest_poi("fuel")
    assert isinstance(result, str)
    assert "加油站" in result


@pytest.mark.skipif(not _overpass_is_reachable(), reason="連不上網路，跳過這個測試")
def test_find_nearest_poi_supports_rest_area():
    # 2026-09-29新增：驗證通用版能查休息站（highway=services / amenity=rest_area）
    _find_nearest_poi_cached.cache_clear()
    result = find_nearest_poi("rest_area")
    assert isinstance(result, str)
    assert "休息站" in result


def test_find_nearest_poi_rejects_unknown_type():
    # 2026-09-29新增：傳入不支援的POI類型要直接報錯，不要靜靜查出奇怪的結果
    with pytest.raises(ValueError):
        find_nearest_poi("spaceport")


def test_find_nearest_poi_uses_provided_lat_lon(monkeypatch):
    # 2026-09-29新增：驗證傳入真實lat/lon時，查詢真的用這組座標，
    # 不是偷偷還是查寫死的雲科大座標——用假的requests.post攔截，
    # 檢查送出去的query字串裡有沒有含四捨五入後的座標
    _find_nearest_poi_cached.cache_clear()
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"elements": []}

    def fake_post(url, data=None, timeout=None, headers=None):  # 2026-10-05：程式從 87e8516 起多傳 headers=，假函式要收得下
        captured["query"] = data["data"]
        return FakeResponse()

    monkeypatch.setattr("brain2.nearby_stops_client.requests.post", fake_post)

    find_nearest_poi("fuel", lat=24.1477, lon=120.6736)  # 台中車站附近，不是雲科大
    assert "24.148" in captured["query"]
    assert "120.674" in captured["query"]


def test_find_nearest_poi_falls_back_to_default_coordinates_when_not_provided(monkeypatch):
    # 2026-09-29新增：沒有傳lat/lon時，應該退回寫死的雲科大座標，
    # 不能直接壞掉或查到None座標
    _find_nearest_poi_cached.cache_clear()
    captured = {}

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"elements": []}

    def fake_post(url, data=None, timeout=None, headers=None):  # 2026-10-05：程式從 87e8516 起多傳 headers=，假函式要收得下
        captured["query"] = data["data"]
        return FakeResponse()

    monkeypatch.setattr("brain2.nearby_stops_client.requests.post", fake_post)

    find_nearest_poi("fuel")
    assert "23.697" in captured["query"]
    assert "120.522" in captured["query"]


def test_detect_poi_query_recognizes_fuel_station():
    assert detect_poi_query("附近有加油站嗎") == "fuel"


def test_detect_poi_query_recognizes_toilets():
    # 2026-10-02新增：廁所是駕駛最常問的，純函式不連網
    assert detect_poi_query("附近有廁所嗎") == "toilets"
    assert detect_poi_query("我想去上個廁所") == "toilets"


def test_detect_poi_query_recognizes_rest_area():
    assert detect_poi_query("休息站還有多遠") == "rest_area"


def test_detect_poi_query_recognizes_convenience_store():
    assert detect_poi_query("我想找超商") == "convenience"


def test_detect_poi_query_returns_none_when_unrelated():
    assert detect_poi_query("今天天氣如何") is None
