import pytest

import brain2.app as app_module
from brain2.app import latest_result


@pytest.fixture(autouse=True)
def _reset_background_state(monkeypatch):
    # 這個檔案的測試只呼叫純函式，不走Flask；自己把會動到的全域狀態歸零
    # 2026-10-02修正（計畫 2 複審）：預熱與探測現在會真的載模型、打本機 Ollama 取向量，
    # 測試一律換成假函式，才不會碰網路、也不會被 Ollama 卡 3 秒
    monkeypatch.setattr(app_module, "classify", lambda text: ("fine", 0.9), raising=False)
    monkeypatch.setattr(app_module, "get_embedding", lambda text, timeout=3: [0.0] * 8, raising=False)
    app_module._message_cache.clear()
    app_module._environmental_message_cache.clear()
    app_module._cached_pois.clear()
    app_module._last_location = None
    app_module._cloud_available = False
    app_module._local_llm_available = False
    app_module._last_cloud_check_at = ""
    latest_result["weather"] = ""
    latest_result["time_period"] = ""
    yield


def test_prewarm_fills_six_alert_and_four_environment_entries():
    # 設計文件§1.2：2等級×3訊號＋4種環境句，啟動時全部先生成好
    local_calls = []
    added = app_module.prewarm_caches(
        cloud_fn=lambda priority, signal_type: f"雲端：{priority}/{signal_type}",
        local_fn=lambda priority, signal_type: local_calls.append(1) or "本地",
        env_cloud_fn=lambda rule_message: f"雲端：{rule_message}",
        env_local_fn=lambda rule_message: local_calls.append(1) or "本地",
    )
    # 2026-10-02修正（最終審查 I5）：預熱只用雲端，本地函式一次都不會被呼叫
    assert local_calls == []
    assert added == 10
    assert len(app_module._message_cache) == 6
    assert len(app_module._environmental_message_cache) == 4
    assert app_module._cloud_available is True


def test_prewarm_is_idempotent_and_skips_template_fallbacks():
    def failing(*args, **kwargs):
        raise RuntimeError("down")

    assert app_module.prewarm_caches(cloud_fn=failing, local_fn=failing, env_cloud_fn=failing, env_local_fn=failing) == 0
    assert app_module._message_cache == {}
    assert app_module._cloud_available is False

    # 2026-10-02修正（最終審查 I5）：雲端失敗、本地能用時，預熱也不能退本地——什麼都不快取
    local_ok = lambda *args, **kwargs: "本地句"  # noqa: E731
    assert app_module.prewarm_caches(cloud_fn=failing, local_fn=local_ok, env_cloud_fn=failing, env_local_fn=local_ok) == 0
    assert app_module._message_cache == {}
    assert app_module._environmental_message_cache == {}

    ok = lambda *args, **kwargs: "句子"  # noqa: E731
    assert app_module.prewarm_caches(cloud_fn=ok, local_fn=ok, env_cloud_fn=ok, env_local_fn=ok) == 10
    assert app_module.prewarm_caches(cloud_fn=ok, local_fn=ok, env_cloud_fn=ok, env_local_fn=ok) == 0


def test_refresh_once_updates_weather_pois_and_flags():
    app_module._last_location = {"lat": 24.1, "lon": 120.6, "at": 0.0}
    captured = {}

    def fake_weather(lat=None, lon=None):
        captured["weather"] = (lat, lon)
        return "晴朗，氣溫約28度"

    def fake_poi(poi_type, lat=None, lon=None):
        return f"{poi_type}@{lat},{lon}"

    summary = app_module.refresh_context_once(
        weather_fn=fake_weather, poi_fn=fake_poi, ollama_ping=lambda: True
    )
    assert captured["weather"] == (24.1, 120.6)
    assert summary["cloud_ok"] is True
    assert app_module._cloud_available is True
    assert app_module._cached_pois["convenience"] == "convenience@24.1,120.6"
    assert set(summary["pois"]) == set(app_module.PREFETCH_POI_TYPES)
    assert app_module._local_llm_available is True
    assert latest_result["weather"] == "晴朗，氣溫約28度"
    assert latest_result["time_period"] in ("morning", "afternoon", "night")


def test_refresh_once_marks_cloud_unavailable_when_weather_fails():
    def broken(**kwargs):
        raise ConnectionError("offline")

    summary = app_module.refresh_context_once(
        weather_fn=broken, poi_fn=lambda *a, **k: "x", ollama_ping=lambda: False
    )
    assert summary["cloud_ok"] is False
    assert app_module._cloud_available is False
    assert app_module._cached_pois == {}
    assert app_module._local_llm_available is False


def test_refresh_once_tolerates_single_poi_failure():
    def flaky_poi(poi_type, lat=None, lon=None):
        if poi_type == "fuel":
            raise TimeoutError("overpass")
        return poi_type

    summary = app_module.refresh_context_once(
        weather_fn=lambda **kwargs: "晴朗", poi_fn=flaky_poi, ollama_ping=lambda: True
    )
    assert "fuel" not in summary["pois"]
    assert summary["pois"]["convenience"] == "convenience"
    assert app_module._cloud_available is True


def test_probe_once_sets_flags_from_injected_probes():
    # 2026-10-02修正（最終審查 I6）：30秒連線探測——注入假探針，不碰真網路
    result = app_module.probe_connectivity_once(http_probe=lambda: True, ollama_ping=lambda: True)
    assert result == {"cloud": True, "ollama": True}
    assert app_module._cloud_available is True
    assert app_module._local_llm_available is True
    assert app_module._last_cloud_check_at != ""

    result = app_module.probe_connectivity_once(http_probe=lambda: False, ollama_ping=lambda: False)
    assert result == {"cloud": False, "ollama": False}
    assert app_module._cloud_available is False
    assert app_module._local_llm_available is False
    assert app_module._last_cloud_check_at != ""


def test_probe_once_tolerates_probe_exception():
    # 探針自己拋例外（例如 DNS 出怪錯）不能讓探測迴圈死掉：當成雲端連不到
    def boom():
        raise OSError("dns failure")

    app_module._cloud_available = True
    result = app_module.probe_connectivity_once(http_probe=boom, ollama_ping=lambda: True)
    assert result["cloud"] is False
    assert app_module._cloud_available is False
    assert app_module._local_llm_available is True


def test_prewarm_warms_intent_classifier(monkeypatch):
    # I3：預熱要順便跑一次分類，載入 sklearn 並讓 Ollama 把 bge-m3 載進記憶體
    calls = []
    monkeypatch.setattr(app_module, "classify", lambda text: calls.append(text) or ("fine", 0.9))
    ok = lambda *a, **k: "句子"
    app_module.prewarm_caches(cloud_fn=ok, env_cloud_fn=ok)
    assert calls == ["沒事"]


def test_probe_keeps_bge_m3_loaded_when_ollama_alive(monkeypatch):
    # 2026-10-05修正（整合③）：保溫改用不經 lru_cache 的 keep_embedding_warm，每次探測都要真的被呼叫
    calls = []
    gen_calls = []
    monkeypatch.setattr(app_module, "keep_embedding_warm", lambda **kw: calls.append(kw) or True)
    # 2026-10-05（debug #4）：gemma4 也要每次探測都碰一下
    monkeypatch.setattr(app_module, "keep_generate_model_warm", lambda: gen_calls.append(1) or True)
    app_module.probe_connectivity_once(http_probe=lambda: True, ollama_ping=lambda: True)
    app_module.probe_connectivity_once(http_probe=lambda: True, ollama_ping=lambda: True)
    assert len(calls) == 2 and calls[0]["timeout"] == app_module.EMBED_TIMEOUT_SECONDS
    assert len(gen_calls) == 2
    calls.clear(); gen_calls.clear()
    app_module.probe_connectivity_once(http_probe=lambda: True, ollama_ping=lambda: False)
    assert calls == [] and gen_calls == []


def test_warm_local_models_loads_both_when_ollama_alive():
    seen = []
    result = app_module.warm_local_models(
        generate_warm=lambda: seen.append("gen") or True,
        embed_warm=lambda: seen.append("emb") or True,
        ollama_ping=lambda: True,
    )
    assert result == {"generate": True, "embed": True}
    assert seen == ["emb", "gen"]


def test_warm_local_models_skips_when_ollama_down():
    seen = []
    result = app_module.warm_local_models(
        generate_warm=lambda: seen.append("gen") or True,
        embed_warm=lambda: seen.append("emb") or True,
        ollama_ping=lambda: False,
    )
    assert result == {"generate": False, "embed": False}
    assert seen == []


def test_warm_local_models_survives_one_failure():
    def boom():
        raise RuntimeError("cold")

    result = app_module.warm_local_models(generate_warm=boom, embed_warm=lambda: True, ollama_ping=lambda: True)
    assert result == {"generate": False, "embed": True}
