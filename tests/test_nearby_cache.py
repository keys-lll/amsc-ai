# 2026-10-03修正（終審 I-5／駕駛實測 D-4）：統一 POI 快取、斷路器、鏡像站輪替。全部 mock，不連網。
import pytest

from brain2 import nearby_stops_client as nsc


class _Resp:
    def __init__(self, elements):
        self._elements = elements

    def raise_for_status(self):
        pass

    def json(self):
        return {"elements": self._elements}


STORES = [
    {"lat": 23.80, "lon": 120.60, "tags": {"name": "遠的超商"}},
    {"lat": 23.6975, "lon": 120.5225, "tags": {"name": "近的超商", "branch": "斗六店", "addr:full": "斗六市某路1號"}},
]


@pytest.fixture(autouse=True)
def _clean():
    nsc._poi_cache.cache_clear()
    yield
    nsc._poi_cache.cache_clear()


def test_string_and_record_lookups_share_one_cache_and_same_store(monkeypatch):
    # D-4：預抓（字串版）暖了之後，「最近的超商」（結構化）必須回同一家，而且不再打網路
    calls = []

    def fake_post(url, data=None, timeout=None, **kw):
        calls.append(url)
        return _Resp(STORES)

    monkeypatch.setattr(nsc.requests, "post", fake_post)
    text = nsc.find_nearest_poi("convenience", lat=23.6969, lon=120.5219)
    record = nsc.find_nearest_poi_record("convenience", lat=23.6969, lon=120.5219)
    assert "近的超商" in text and record["name"] == "近的超商（斗六店）"
    assert len(calls) == 1  # 兩條路徑共用一份快取，只打一次


def test_cache_key_ignores_timeout_and_attempts(monkeypatch):
    calls = []
    monkeypatch.setattr(nsc.requests, "post", lambda *a, **k: calls.append(1) or _Resp(STORES))
    nsc.find_nearest_poi("fuel", lat=23.6969, lon=120.5219, timeout=8, max_attempts=1)
    nsc.find_nearest_poi("fuel", lat=23.6969, lon=120.5219, timeout=30, max_attempts=3)
    nsc.find_nearest_convenience_store  # 引用以確保匯出存在
    assert len(calls) == 1


def test_mirrors_rotate_with_five_second_timeout(monkeypatch):
    # 2026-10-03修正（最終體檢 Minor）：預設順序不能受開發者 shell 裡的 OVERPASS_MIRRORS 影響；
    # OVERPASS_URLS 是 import 時就算好的，所以除了清環境變數，也要重算一次
    monkeypatch.delenv("OVERPASS_MIRRORS", raising=False)
    monkeypatch.setattr(nsc, "OVERPASS_URLS", nsc.mirrors_from_env())
    seen = []

    def fake_post(url, data=None, timeout=None, **kw):
        seen.append((url, timeout))
        if len(seen) < 3:
            raise ConnectionError("mirror down")
        return _Resp(STORES)

    monkeypatch.setattr(nsc.requests, "post", fake_post)
    nsc.find_nearest_poi("convenience", lat=23.6969, lon=120.5219, timeout=30, max_attempts=3)
    assert [u for u, _ in seen] == nsc.OVERPASS_URLS
    # 2026-10-03新增（POI 備援）：實測 overpass-api.de 帶正確 UA/Accept 後回 200，預設改排第一
    assert nsc.OVERPASS_URLS[0].startswith("https://overpass-api.de") and len(nsc.OVERPASS_URLS) == 3
    assert all(t == 5 for _, t in seen)


def test_breaker_opens_after_failure_and_skips_live_queries(monkeypatch):
    calls = []

    def boom(url, data=None, timeout=None, **kw):
        calls.append(url)
        raise ConnectionError("down")

    monkeypatch.setattr(nsc.requests, "post", boom)
    with pytest.raises(ConnectionError):
        nsc.find_nearest_poi("convenience", lat=1.0, lon=2.0, max_attempts=1)
    assert nsc.breaker_open()
    n = len(calls)
    with pytest.raises(nsc.OverpassUnavailable):
        nsc.find_nearest_poi("fuel", lat=1.0, lon=2.0)
    assert len(calls) == n  # 斷路器開著，不再現場查


def test_breaker_still_serves_cache(monkeypatch):
    monkeypatch.setattr(nsc.requests, "post", lambda *a, **k: _Resp(STORES))
    nsc.find_nearest_poi("convenience", lat=23.6969, lon=120.5219)
    nsc.trip_breaker()
    assert "近的超商" in nsc.find_nearest_poi("convenience", lat=23.6969, lon=120.5219)


def test_breaker_expires_after_120_seconds(monkeypatch):
    nsc.trip_breaker()
    assert nsc.breaker_open()
    monkeypatch.setattr(nsc.time, "monotonic", lambda: nsc._breaker_until + 1)
    assert not nsc.breaker_open()
    assert nsc.BREAKER_SECONDS == 120


def test_only_one_live_request_at_a_time(monkeypatch):
    import threading

    started = threading.Event()
    release = threading.Event()
    results = {}

    def slow_post(url, data=None, timeout=None, **kw):
        started.set()
        release.wait(2)
        return _Resp(STORES)

    monkeypatch.setattr(nsc.requests, "post", slow_post)
    t = threading.Thread(target=lambda: nsc.find_nearest_poi("convenience", lat=1.0, lon=2.0))
    t.start()
    assert started.wait(2)
    with pytest.raises(nsc.OverpassUnavailable):
        nsc.find_nearest_poi("fuel", lat=1.0, lon=2.0)  # 另一個請求進來：不能同時打
    release.set()
    t.join()


def test_empty_result_is_cached_as_nothing_nearby(monkeypatch):
    calls = []
    monkeypatch.setattr(nsc.requests, "post", lambda *a, **k: calls.append(1) or _Resp([]))
    assert nsc.find_nearest_poi_record("fuel", lat=1.0, lon=2.0) is None
    assert "查不到" in nsc.find_nearest_poi("fuel", lat=1.0, lon=2.0)
    assert len(calls) == 1


def test_cache_entries_expire_after_ttl(monkeypatch):
    calls = []
    monkeypatch.setattr(nsc.requests, "post", lambda *a, **k: calls.append(1) or _Resp(STORES))
    nsc.find_nearest_poi("convenience", lat=1.0, lon=2.0)
    now = nsc.time.monotonic()
    monkeypatch.setattr(nsc.time, "monotonic", lambda: now + nsc.CACHE_TTL_SECONDS + 1)
    nsc.find_nearest_poi("convenience", lat=1.0, lon=2.0)
    assert len(calls) == 2 and nsc.CACHE_TTL_SECONDS == 300


def test_empty_result_ttl_matches_prefetch_interval(monkeypatch):
    # 2026-10-03修正（最終體檢 M3）：空結果快取 30 → 300 秒（跟背景預抓間隔一樣）
    calls = []
    monkeypatch.setattr(nsc.requests, "post", lambda *a, **k: calls.append(1) or _Resp([]))
    nsc.find_nearest_poi_record("fuel", lat=1.0, lon=2.0)
    now = nsc.time.monotonic()
    monkeypatch.setattr(nsc.time, "monotonic", lambda: now + nsc.EMPTY_CACHE_TTL_SECONDS + 1)
    nsc.find_nearest_poi_record("fuel", lat=1.0, lon=2.0)
    assert len(calls) == 2 and nsc.EMPTY_CACHE_TTL_SECONDS == 300


def test_empty_response_with_remark_is_not_cached(monkeypatch):
    class Remark(_Resp):
        def json(self):
            return {"elements": [], "remark": "runtime error: Query timed out"}

    calls = []
    monkeypatch.setattr(nsc.requests, "post", lambda *a, **k: calls.append(1) or Remark([]))
    nsc.find_nearest_poi_record("fuel", lat=1.0, lon=2.0)
    nsc.find_nearest_poi_record("fuel", lat=1.0, lon=2.0)
    assert len(calls) == 2


# ---------------------------------------------------------------------------
# 2026-10-03新增（POI 備援）：標頭、鏡像順序可設定、離線種子備援。全部 mock，不連網。
# ---------------------------------------------------------------------------
import json

SEED = {
    "23.697,120.522": {
        "convenience": [
            {"name": "遠的備援超商", "lat": 23.70, "lon": 120.54, "type": "convenience"},
            {"name": "近的備援超商", "lat": 23.6975, "lon": 120.5225, "type": "convenience"},
        ],
        "toilets": [],
    }
}


@pytest.fixture
def seeded(tmp_path, monkeypatch):
    path = tmp_path / "poi_fallback.json"
    path.write_text(json.dumps(SEED, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setattr(nsc, "FALLBACK_PATH", str(path))
    return path


def _all_down(monkeypatch):
    def boom(*a, **k):
        raise ConnectionError("down")

    monkeypatch.setattr(nsc.requests, "post", boom)


def test_every_request_sends_user_agent_and_accept(monkeypatch):
    seen = []

    def fake_post(url, data=None, timeout=None, headers=None):
        seen.append(headers)
        return _Resp(STORES)

    monkeypatch.setattr(nsc.requests, "post", fake_post)
    nsc.find_nearest_poi("convenience", lat=23.6969, lon=120.5219)
    assert seen[0]["User-Agent"] == "amsc-cabin-ai/1.0 (hackathon; contact in README)"
    assert seen[0]["Accept"] == "application/json"


def test_mirrors_from_env_and_default(monkeypatch):
    assert nsc.mirrors_from_env("") == nsc.DEFAULT_OVERPASS_URLS
    assert nsc.mirrors_from_env(" https://a/x , ,https://b/y ") == ["https://a/x", "https://b/y"]
    monkeypatch.setenv("OVERPASS_MIRRORS", "https://c/z")
    assert nsc.mirrors_from_env() == ["https://c/z"]
    assert nsc.DEFAULT_OVERPASS_URLS[0].startswith("https://overpass-api.de")


def test_all_mirrors_fail_returns_nearest_seeded_entry(monkeypatch, seeded):
    _all_down(monkeypatch)
    record = nsc.find_nearest_poi_record("convenience", lat=23.6969, lon=120.5219)
    assert record["source"] == "fallback"
    assert record["name"] == "近的備援超商" and record["poi_type"] == "convenience"
    text = nsc.find_nearest_poi("convenience", lat=23.6969, lon=120.5219)
    assert text.startswith("最近的超商是近的備援超商，距離約")  # 2026-10-03修正輪：句尾補距離


def test_breaker_open_uses_fallback_without_network(monkeypatch, seeded):
    calls = []
    monkeypatch.setattr(nsc.requests, "post", lambda *a, **k: calls.append(1) or _Resp(STORES))
    nsc.trip_breaker()
    record = nsc.find_nearest_poi_record("convenience", lat=23.6969, lon=120.5219)
    assert record["source"] == "fallback" and not calls


def test_live_result_is_marked_overpass_and_fallback_not_cached(monkeypatch, seeded):
    _all_down(monkeypatch)
    assert nsc.find_nearest_poi_record("convenience", lat=23.6969, lon=120.5219)["source"] == "fallback"
    nsc.reset_overpass_state()  # 網路恢復、斷路器過期
    monkeypatch.setattr(nsc.requests, "post", lambda *a, **k: _Resp(STORES))
    assert nsc.find_nearest_poi_record("convenience", lat=23.6969, lon=120.5219)["source"] == "overpass"


def test_fallback_not_used_far_from_seed_or_for_empty_type(monkeypatch, seeded):
    _all_down(monkeypatch)
    with pytest.raises(ConnectionError):  # 離種子點太遠（高雄）：誠實失敗，不回幾十公里外的店
        nsc.find_nearest_poi_record("convenience", lat=22.6, lon=120.3)
    nsc.reset_overpass_state()
    with pytest.raises(ConnectionError):  # 該類型種子是空的
        nsc.find_nearest_poi_record("toilets", lat=23.6969, lon=120.5219)


def test_missing_fallback_file_degrades_to_original_error(monkeypatch, tmp_path):
    monkeypatch.setattr(nsc, "FALLBACK_PATH", str(tmp_path / "nope.json"))
    _all_down(monkeypatch)
    with pytest.raises(ConnectionError):
        nsc.find_nearest_poi_record("convenience", lat=23.6969, lon=120.5219)


def test_shipped_fallback_file_covers_demo_locations():
    from brain2.tools.poi_probe import DEMO_LOCATIONS, SEED_TYPES, fallback_coverage

    cov = fallback_coverage(nsc.load_fallback())
    for lat, lon in DEMO_LOCATIONS:
        counts = cov[f"{lat:.3f},{lon:.3f}"]
        assert set(counts) == set(SEED_TYPES)
        assert counts["convenience"] > 0 and counts["fuel"] > 0


def test_probe_mirror_reports_status_and_failure(monkeypatch):
    from brain2.tools import poi_probe

    monkeypatch.setattr(poi_probe.requests, "post", lambda *a, **k: _Resp([]))
    monkeypatch.setattr(_Resp, "status_code", 200, raising=False)
    assert poi_probe.probe_mirror("https://x/y")["ok"] is True

    def boom(*a, **k):
        raise TimeoutError()

    monkeypatch.setattr(poi_probe.requests, "post", boom)
    r = poi_probe.probe_mirror("https://x/y")
    assert r["ok"] is False and r["status"] == "TimeoutError"


def test_status_exposes_fallback_flag(monkeypatch):
    from brain2 import app as app_module

    nsc.trip_breaker()
    body = app_module.app.test_client().get("/status").get_json()
    assert body["poi_fallback_active"] is True


# ---------------------------------------------------------------------------
# 2026-10-03修正（最終體檢 M3／I-2／M5／Minor）
# ---------------------------------------------------------------------------
def test_empty_result_is_cached_for_300_seconds(monkeypatch):
    calls = []
    monkeypatch.setattr(nsc.requests, "post", lambda *a, **k: calls.append(1) or _Resp([]))
    nsc.find_nearest_poi_record("rest_area", lat=1.0, lon=2.0)
    now = nsc.time.monotonic()
    monkeypatch.setattr(nsc.time, "monotonic", lambda: now + 299)
    nsc.find_nearest_poi_record("rest_area", lat=1.0, lon=2.0)
    assert len(calls) == 1  # 299 秒後仍命中空結果快取
    monkeypatch.setattr(nsc.time, "monotonic", lambda: now + 301)
    nsc.find_nearest_poi_record("rest_area", lat=1.0, lon=2.0)
    assert len(calls) == 2


def test_non_json_200_response_falls_back_to_seed(monkeypatch, seeded):
    # I-2：場地 Wi-Fi 的登入頁（captive portal）回 200＋HTML，response.json() 丟 requests 的
    # JSONDecodeError（ValueError 子類別），原本被 `except ValueError: raise` 放行、沒走備援
    import requests

    class Html:
        status_code = 200

        def raise_for_status(self):
            pass

        def json(self):
            raise requests.exceptions.JSONDecodeError("Expecting value", "<html>", 0)

    monkeypatch.setattr(nsc.requests, "post", lambda *a, **k: Html())
    record = nsc.find_nearest_poi_record("convenience", lat=23.6969, lon=120.5219)
    assert record["source"] == "fallback" and record["origin"] == "fallback"
    assert nsc.breaker_open()  # 鏡像站全失敗 → 斷路器開


def test_unsupported_poi_type_is_still_a_programming_error(monkeypatch, seeded):
    with pytest.raises(ValueError):
        nsc.find_nearest_poi_record("no_such_type", lat=23.6969, lon=120.5219)


def test_record_origin_live_then_cache(monkeypatch):
    monkeypatch.setattr(nsc.requests, "post", lambda *a, **k: _Resp(STORES))
    assert nsc.find_nearest_poi_record("convenience", lat=23.6969, lon=120.5219)["origin"] == "live"
    assert nsc.find_nearest_poi_record("convenience", lat=23.6969, lon=120.5219)["origin"] == "cache"


def test_breaker_open_and_close_are_logged(monkeypatch, capsys):
    nsc.reset_overpass_state()
    nsc.trip_breaker("測試")
    nsc.trip_breaker("測試")  # 同一段期間重複觸發不重複洗版
    out = capsys.readouterr().out
    assert out.count("斷路器開啟") == 1 and "測試" in out
    nsc.reset_overpass_state()
    nsc.trip_breaker()
    monkeypatch.setattr(nsc.requests, "post", lambda *a, **k: _Resp(STORES))
    nsc._breaker_until = 0.0  # 到期
    nsc.find_nearest_poi_record("convenience", lat=23.6969, lon=120.5219)
    assert "斷路器關閉" in capsys.readouterr().out


def test_fallback_use_is_logged(monkeypatch, seeded, capsys):
    _all_down(monkeypatch)
    nsc.find_nearest_poi_record("convenience", lat=23.6969, lon=120.5219)
    assert "離線備援" in capsys.readouterr().out


def test_clean_rows_drops_noise_and_names_toilets():
    from brain2.tools.poi_probe import clean_rows

    conv = clean_rows("convenience", [
        {"name": "蝦皮店到店（雲林縣府店）", "lat": 1, "lon": 1},
        {"name": "全家便利商店（斗六龍潭店）", "lat": 1.1, "lon": 1.1},
    ])
    assert [r["name"] for r in conv] == ["全家便利商店（斗六龍潭店）"]
    fuel = clean_rows("fuel", [
        {"name": "中油液化石油氣", "lat": 1, "lon": 1},
        {"name": "7-Eleven（賴厝門市）", "lat": 2, "lon": 2},
        {"name": "台灣中油（重光站）", "lat": 3, "lon": 3},
    ])
    assert [r["name"] for r in fuel] == ["台灣中油（重光站）"]
    toilets = clean_rows("toilets", [
        {"name": "附近的廁所", "lat": 1, "lon": 1},
        {"name": "Public toilet", "lat": 2, "lon": 2},
        {"name": "詹家藥膳蛇谷旁廁所", "lat": 3, "lon": 3},
        {"name": "附近的廁所", "lat": 1, "lon": 1},  # 同一點重複
    ])
    assert [r["name"] for r in toilets] == ["附近公廁", "附近公廁", "詹家藥膳蛇谷旁廁所"]


def test_shipped_seed_file_is_clean():
    seeds = nsc.load_fallback()
    for entry in seeds.values():
        for row in entry["convenience"]:
            assert "蝦皮" not in row["name"] and "取件" not in row["name"]
        for row in entry["fuel"]:
            assert "液化石油氣" not in row["name"] and "7-Eleven" not in row["name"]
        for row in entry["toilets"]:
            assert row["name"] != "附近的廁所" and row["name"].lower() != "public toilet"


def test_string_poi_answer_includes_distance_and_origin(monkeypatch):
    # 2026-10-03修正（修正輪 I3b／S6）：口說句子帶距離與來源
    monkeypatch.setattr(nsc.requests, "post", lambda *a, **k: _Resp(STORES))
    text = nsc.find_nearest_poi("convenience", lat=23.6969, lon=120.5219)
    assert "距離約" in text and text.endswith("公尺") and text.origin == "live"
    assert nsc.find_nearest_poi("convenience", lat=23.6969, lon=120.5219).origin == "cache"


def test_unnamed_toilet_is_spoken_without_repetition(monkeypatch):
    # 2026-10-03修正（修正輪 2）：「最近的公廁距離約N公尺」，不唸「最近的廁所是附近公廁」
    monkeypatch.setattr(
        nsc.requests, "post", lambda *a, **k: _Resp([{"lat": 23.6975, "lon": 120.5225, "tags": {}}])
    )
    text = nsc.find_nearest_poi("toilets", lat=23.6969, lon=120.5219)
    assert text.startswith("最近的公廁距離約") and text.endswith("公尺") and "附近" not in text
