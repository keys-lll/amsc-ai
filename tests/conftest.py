# 2026-10-03修正（修正輪，測試衛生）：app 測試預設把「會連雲端／Ollama 生成／查天氣」的函式換成「立刻失敗」的假函式。
# 為什麼：/detect 會在背景執行緒呼叫真的 Gemini／Ollama，fixture 收尾時要 join 它；網路或 Ollama 一慢，
# 標準測試指令就卡住好幾分鐘（實測 >25 分鐘）。立刻失敗＝走範本／固定句，跟離線行為一致，測試都是確定性的。
# 需要特定 AI 行為的測試仍用自己的 monkeypatch（後設定的覆蓋這裡）。
import pytest


@pytest.fixture(autouse=True)
def _no_google_places_key(monkeypatch):
    # 2026-10-05新增（Google Places）：開發者 .env 若有 GOOGLE_PLACES_API_KEY，既有測試 mock 的 requests.post
    # 會先被 Google 路徑吃掉而亂掉；所以預設拿掉金鑰（＝跟沒放金鑰時行為一樣），要測 Google 的測試自己 setenv
    monkeypatch.delenv("GOOGLE_PLACES_API_KEY", raising=False)
    yield


@pytest.fixture(autouse=True)
def _no_real_map_network(monkeypatch, request):
    # 2026-10-05新增（Google Places 實作時發現）：test_app 有幾個 need_rest／distress 測試沒 mock 地圖，
    # 背景執行緒會真的打 overpass-api.de；外網一慢（ReadTimeout），它在「下一個測試」才失敗並開斷路器，
    # 害後面的 test_nearby_cache 整批亂掉（原始程式碼一樣會發生，跟網路快慢有關）。
    # 這裡只擋「地圖」網址（Overpass／Google Places），立刻丟 ConnectionError＝跟斷網一樣走備援；
    # 其他網址（例如本機 Ollama）照常放行。要測地圖的測試自己 monkeypatch requests.post（後設定的覆蓋這裡）
    # test_nearby_stops_client.py 裡有幾個「刻意打真外網」的舊測試，維持原樣不擋
    if request.node.module.__name__.endswith("test_nearby_stops_client"):
        yield
        return
    import requests

    real_post = requests.post
    blocked = ("overpass", "maps.mail.ru", "places.googleapis.com")

    def guarded_post(url, *args, **kwargs):
        if any(b in str(url) for b in blocked):
            raise requests.exceptions.ConnectionError("tests: no real map network")
        return real_post(url, *args, **kwargs)

    monkeypatch.setattr(requests, "post", guarded_post)
    yield


@pytest.fixture(autouse=True)
def _no_real_ai_or_weather(monkeypatch):
    try:
        import brain2.app as app_module
    except Exception:  # 其他測試檔不一定 import 得到 app
        yield
        return

    def offline(*args, **kwargs):
        raise ConnectionError("tests: no real network")

    for name in (
        "call_cloud_api", "call_ollama", "generate_environmental_cloud", "generate_environmental_local",
        "generate_followup_cloud", "generate_followup_local", "classify_reply_cloud",
        "answer_open_question_cloud", "answer_open_question_local", "get_weather_context",
    ):
        monkeypatch.setattr(app_module, name, offline)
    yield
