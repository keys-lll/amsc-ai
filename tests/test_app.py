import pytest

from brain2.app import app, latest_result


def _join_background_chain(app_module):
    # 2026-10-03新增（D-6）：背景工作可能接力補跑下一條執行緒，要 join 到最後一條不再變
    previous = None
    while app_module._last_background_thread is not None and app_module._last_background_thread is not previous:
        previous = app_module._last_background_thread
        previous.join()


@pytest.fixture
def client(monkeypatch):
    import brain2.app as app_module

    # 2026-10-02新增（導航）：結構化最近休息站查詢預設「查不到」（離線行為），避免既有測試真的連網；
    # 導航相關測試會自己再 monkeypatch 成有結果的版本
    monkeypatch.setattr(app_module, "find_nearest_poi_record", lambda *a, **k: None)
    app_module._nav_pending = None
    app_module._nav_turns = 0
    app_module._nav_asking = False
    app_module._nav_since = 0.0
    app_module._nav_reproposals = 0
    app_module._episode_answered = False
    # 2026-10-03新增：統一 POI 快取與 Overpass 斷路器每個測試都要重置（超時測試會開斷路器）
    from brain2 import nearby_stops_client as _nsc

    _nsc._poi_cache.cache_clear()

    # 2026-09-23 新增：確保上一個測試的背景執行緒真的跑完、「背景忙碌中」
    # 旗標確實歸零，不然上一個測試沒等就結束的話，這個測試的 /detect
    # 會因為旗標還是忙碌中，完全沒機會開自己的背景執行緒
    _join_background_chain(app_module)
    app_module._background_busy = False
    # 2026-09-24新增：「環境問候」那條獨立的背景路線也要一起重置，
    # 理由跟上面警示文字那條一樣
    if app_module._last_environmental_thread is not None:
        app_module._last_environmental_thread.join()
    app_module._environmental_busy = False

    # 2026-09-23 新增：/respond 的多輪對話輪數也要在每個測試開始前歸零，
    # 不然上一個測試留下的輪數（例如測到一半沒測完、卡在第2輪）會讓這一個
    # 測試的第一次 /respond 呼叫誤判成「已經是第N輪」，而不是全新對話
    app_module._conversation_turn = 0
    # 「延伸模式」旗標也要歸零，不然上一個測試進了延伸模式，這一個測試的
    # /respond 會被誤判成還在延伸模式裡，直接跳過意圖分類邏輯
    app_module._conversation_extended = False

    # 2026-10-03修正（稽核）：事件歷史（60 秒內閉眼 ≥20 次 → 頻率規則判 urgent）是模組層級狀態，
    # 前面測試累積的 drowsiness 事件會讓後面 detected=False 的測試被判成 urgent（兩個「計時」失敗的真因）
    from brain2.event_history import clear_history

    clear_history()

    # 2026-09-28新增：urgent的維持時間也要歸零，不然上一個測試設定的維持
    # 期限（預設15秒）會滲透到下一個測試——測試跑很快，全部都在同一個
    # monotonic時間窗口內，不重置的話下一個測試可能會被誤判成「還在維持期」
    app_module._urgent_hold_until = 0.0

    # 2026-10-01新增（A-5）：最近一次即時判斷也要歸零，不然上一個測試的urgent會讓
    # 這個測試的/status誤以為「還不該降級」
    app_module._last_raw_priority = "none"

    # 2026-10-01新增（設計文件§5）：最後回報位置也要歸零
    app_module._last_location = None

    # 2026-10-01新增（設計文件§4）：連線狀態欄位也要歸零
    app_module._cloud_available = False
    # 2026-10-02修正（計畫 2 最終審查 C2）：Gemini 斷路器也要歸零
    app_module._gemini_skip_until = 0.0
    app_module._local_llm_available = False
    app_module._last_detect_at = None
    app_module._gauge_ready = False  # 2026-10-04新增：儀表就緒旗標每個測試歸零
    app_module._last_cloud_check_at = ""

    # 2026-09-29新增：防手震（候選訊號類型／連續確認次數）跟快取也要在每個
    # 測試開始前歸零，不然上一個測試留下的候選狀態或快取結果會影響這個測試
    # 判斷「這次算不算真的新episode」、或讓這個測試意外拿到別的測試快取的
    # AI文字，而不是真的呼叫到自己傳進去的假函式
    app_module._pending_signal_type = ""
    app_module._pending_signal_count = 0
    app_module._current_alert_signal_type = ""
    app_module._message_cache.clear()
    app_module._environmental_message_cache.clear()
    app_module._cached_pois.clear()
    # 2026-09-29新增：「還欠一次背景加值」的補跑機制也要歸零，不然上一個
    # 測試留下的欠帳狀態，會讓這一個測試意外多補跑一次不該跑的背景工作
    app_module._alert_needs_background = False
    app_module._pending_background_args = None

    # 每個測試開始前，先把「最新結果」重置成乾淨的初始狀態，
    # 避免上一個測試留下的資料影響到這一個測試（測試之間要互不干擾）
    latest_result.clear()
    latest_result.update(
        {
            "has_alert": False,
            "message": "",
            "priority": "none",
            "source": "template",
            "reference": "",
            "enhancing": False,
            "weather": "",
            "time_period": "",
            # 2026-10-01新增：四個新欄位也要重置
            "episode_id": 0,
            "signal_type": "",
            "confidence": 0.0,
            "fatigue_index": 0,
        }
    )
    # Flask 內建的「假瀏覽器」，可以直接呼叫 /detect、/status，
    # 不用真的開一個網路服務、不用真的佔用 5000 埠號
    yield app.test_client()

    # 2026-09-23 審查發現：這裡原本只有「開始前」等上一個測試的背景執行緒，
    # 沒有「結束後」也等——如果這個測試自己的 /detect 觸發了真背景加值，
    # 測試函式一結束就直接進下一個測試檔案（test_cloud_client.py、
    # test_local_client.py...），那個還在跑的背景執行緒會跟它們搶
    # 同一個 Ollama（單併發）跟 Gemini 配額，造成互相污染、隨機失敗。
    # 在這裡也 join 一次，確定這個測試留下的背景工作真的收尾了才換下一個測試
    _join_background_chain(app_module)
    if app_module._last_environmental_thread is not None:
        app_module._last_environmental_thread.join()


def _wait_for_background_enhancement():
    # 2026-09-23 架構調整後，/detect 的AI加值改在背景執行緒做。
    # 測試裡呼叫這個函式，確定性地等背景真的跑完，再去檢查 /status，
    # 不要用 sleep 猜要等幾秒——那樣既慢又不穩定。
    # 2026-09-24新增：現在有兩條獨立的背景路線（警示文字／環境問候），
    # 兩個都要等，不然只等到其中一條，另一條可能還沒寫完就去檢查 /status
    import brain2.app as app_module

    # 2026-10-03修正（D-6）：背景工作結束時可能立刻接力補跑 urgent，會換掉 _last_background_thread，
    # 所以一直 join 到「最後一條執行緒不再變」為止
    previous = None
    while app_module._last_background_thread is not None and app_module._last_background_thread is not previous:
        previous = app_module._last_background_thread
        previous.join()
    if app_module._last_environmental_thread is not None:
        app_module._last_environmental_thread.join()


def _stub_ai(monkeypatch, app_module):
    # 2026-10-01新增：讓新測試完全不碰網路/Ollama。把會打外部服務的四個入口
    # 全部換成假函式，每個測試只要呼叫一次就乾淨
    monkeypatch.setattr(app_module, "call_cloud_api", lambda priority, signal_type: "雲端句子")
    monkeypatch.setattr(app_module, "get_reference_guideline", lambda signal_type: "")
    monkeypatch.setattr(
        app_module, "get_environmental_message", lambda weather=None, hour=None: ("路況良好，祝您一路平安！", False)
    )
    monkeypatch.setattr(
        app_module,
        "generate_environmental_message",
        lambda rule_message, cloud_fn=None, local_fn=None: {"message": rule_message, "source": "template"},
    )
    monkeypatch.setattr(app_module, "get_weather_context", lambda **kwargs: "")


def test_status_before_any_detection_has_no_alert(client):
    # 情境：都還沒有人傳過偵測資料，HMI 隊友這時候來問狀態
    response = client.get("/status")
    assert response.status_code == 200
    assert response.get_json()["has_alert"] is False


def test_detect_returns_fast_template_response_immediately(client):
    # 情境：/detect 本身（快速路徑）應該立刻回應固定範本文字，
    # 不是等AI生成完才回應——用範本裡的固定驚嘆號符號當作證據，
    # 證明這次回應是走範本、不是走AI生成
    detect_response = client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4},
    )
    assert detect_response.status_code == 200
    body = detect_response.get_json()
    assert body["priority"] == "urgent"
    assert "⚠️" in body["message"]
    assert body["source"] == "template"
    # 快速路徑刻意跳過查準則（那也要時間），reference先是空的，等背景加值才會填入
    assert body["reference"] == ""


def test_status_shows_enhancing_flag_while_background_runs(client, monkeypatch):
    # 情境：HMI隊友要知道「現在看到的是不是已經加值完的最終結果」，
    # 不能只靠猜（reference有沒有內容）。這裡故意讓背景加值變慢（sleep），
    # 確定性地驗證：背景還在跑的時候 enhancing 是 True，跑完之後變 False
    import time

    import brain2.app as app_module

    def slow_cloud(priority, signal_type):
        # 2026-10-01改：原本靠 decide_escalation 讓背景變慢，A-8 把它拿掉了，
        # 改讓雲端生成這一步卡一下，效果相同——背景執行緒還沒跑完就能查到 enhancing=True
        time.sleep(0.5)
        return "雲端句子"

    monkeypatch.setattr(app_module, "call_cloud_api", slow_cloud)

    detect_response = client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4},
    )
    assert detect_response.status_code == 200

    # 背景執行緒才剛啟動（還卡在 sleep 裡），這時候查 /status 應該還在加值中
    status_body = client.get("/status").get_json()
    assert status_body["enhancing"] is True

    _wait_for_background_enhancement()

    # 背景真的跑完了，旗標要跟著歸零，不能一直卡在 True
    status_body = client.get("/status").get_json()
    assert status_body["enhancing"] is False


def test_detect_preserves_enhanced_message_when_priority_unchanged(client, monkeypatch):
    # 情境：2026-09-24新增——真實攝影機連續偵測時，同一段urgent警示期間
    # priority不變，但快速路徑以前每次都會把文字蓋回固定範本，導致背景加值
    # 好不容易算出來的雲端/本地潤飾版本一直被蓋掉。改成：只有priority真的
    # 改變（轉折點）時，快速路徑才會覆蓋文字，同一等級持續發生不會再蓋掉
    import brain2.app as app_module

    def fake_cloud(priority, signal_type):
        return "雲端潤飾過的警示文字"

    monkeypatch.setattr(app_module, "call_cloud_api", fake_cloud)

    client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4},
    )
    _wait_for_background_enhancement()

    body = client.get("/status").get_json()
    assert body["message"] == "雲端潤飾過的警示文字"

    # 同一種訊號、同樣還是urgent，模擬攝影機連續偵測——priority沒變
    second_response = client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4},
    )
    second_body = second_response.get_json()
    # 快速路徑這次不該把文字蓋回範本，應該還是維持上一輪算出來的潤飾版本
    assert second_body["message"] == "雲端潤飾過的警示文字"
    assert second_body["priority"] == "urgent"


def test_detect_resets_message_after_urgent_hold_window_expires(client, monkeypatch):
    # 情境：狀況真的變了（駕駛恢復正常，而且已經過了urgent的維持時間），
    # priority才真的從urgent變成none，快速路徑要把文字換掉，不能讓舊的
    # urgent文字永遠卡在畫面上。把維持時間調短，不用真的等15秒
    import time

    import brain2.app as app_module

    monkeypatch.setattr(app_module, "URGENT_HOLD_SECONDS", 0.05)

    def fake_cloud(priority, signal_type):
        return "雲端潤飾過的警示文字"

    monkeypatch.setattr(app_module, "call_cloud_api", fake_cloud)

    client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4},
    )
    _wait_for_background_enhancement()

    time.sleep(0.1)  # 等維持時間真的過期

    response = client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": False, "duration_sec": 0},
    )
    body = response.get_json()
    assert body["priority"] == "none"
    assert body["message"] == ""


def test_detect_holds_urgent_priority_and_message_when_driver_recovers_quickly(client, monkeypatch):
    # 情境：2026-09-28新增——駕駛閉眼觸發urgent，但很快就張開眼睛恢復正常。
    # 在維持時間內（預設15秒），priority跟訊息都應該繼續維持urgent，
    # 不能因為駕駛剛好很快恢復，就把剛才的閉眼訊號整個洗掉、當作沒發生過
    import brain2.app as app_module

    def fake_cloud(priority, signal_type):
        return "雲端潤飾過的警示文字"

    monkeypatch.setattr(app_module, "call_cloud_api", fake_cloud)

    client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4},
    )
    _wait_for_background_enhancement()

    # 駕駛立刻恢復正常（detected變false），但還在維持時間內
    response = client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": False, "duration_sec": 0},
    )
    body = response.get_json()
    assert body["priority"] == "urgent"
    assert body["message"] == "雲端潤飾過的警示文字"

    # /status 也要看得到一樣維持著的結果，不是只有這次/detect的立即回應而已
    status_body = client.get("/status").get_json()
    assert status_body["priority"] == "urgent"
    assert status_body["message"] == "雲端潤飾過的警示文字"


def test_detect_does_not_reset_conversation_during_held_urgent_episode(client, monkeypatch):
    # 情境：同一段urgent episode持續被偵測到（不管是真的持續偵測、還是靠
    # 維持時間撐著），不該每次都重置 /respond 的對話進度——不然駕駛正在
    # 回答「還好嗎」的過程中，對話會一直被打斷、永遠問不完
    import brain2.app as app_module

    client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4},
    )
    _wait_for_background_enhancement()

    # 模擬對話已經進行到第2輪
    app_module._conversation_turn = 2
    app_module._conversation_extended = True

    # 同一段episode持續被偵測到（priority還是urgent，不是新的轉折）
    client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4},
    )

    assert app_module._conversation_turn == 2
    assert app_module._conversation_extended is True


def test_detect_treats_different_urgent_causing_signal_as_new_episode(client, monkeypatch):
    # 情境：2026-09-28新增——駕駛先分心未看路觸發urgent（維持機制讓它撐著），
    # 後來真的閉眼超過門檻，這是不同原因造成的urgent，不該被當成同一段
    # episode而卡在第一個訊號類型的文字上。訊息、背景加值都該重新反映
    # 「現在真正發生的是什麼」。2026-09-29更新：現在有防手震機制，要連續
    # 兩次都偵測到同一個新訊號類型才算數，所以這裡故意送兩次drowsiness
    import brain2.app as app_module

    call_args = []

    def tracking_cloud(priority, signal_type):
        call_args.append(signal_type)
        return f"雲端生成：{signal_type}"

    monkeypatch.setattr(app_module, "call_cloud_api", tracking_cloud)

    # 第一次：分心未看路，觸發urgent
    client.post(
        "/detect",
        json={"signal_type": "inattention", "detected": True, "duration_sec": 3},
    )
    _wait_for_background_enhancement()
    status_body = client.get("/status").get_json()
    assert status_body["message"] == "雲端生成：inattention"

    # 第二次：不同原因（真的閉眼超過門檻）第一次出現，還在防手震的候選階段，
    # 不該馬上被當成新episode，文字應該還是維持第一段episode的內容
    response = client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4},
    )
    assert response.get_json()["priority"] == "urgent"
    assert response.get_json()["message"] == "雲端生成：inattention"

    # 第三次：連續第二次偵測到同一個新類型（drowsiness），防手震確認通過，
    # 這才真正算新episode，重新生成文字
    response = client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4},
    )
    assert response.get_json()["priority"] == "urgent"
    _wait_for_background_enhancement()

    status_body = client.get("/status").get_json()
    assert status_body["message"] == "雲端生成：drowsiness"
    assert call_args == ["inattention", "drowsiness"]


def test_detect_ignores_single_flicker_of_different_signal_type(client, monkeypatch):
    # 2026-09-29新增：防手震的核心情境——攝影機連續偵測時，訊號類型可能
    # 只是單張影格雜訊短暫跳到別的類型，馬上又跳回原本的類型。這種情況
    # 不該被當成新episode，不然AI背景工作永遠來不及跑完就被雜訊判定過期
    import brain2.app as app_module

    call_args = []

    def tracking_cloud(priority, signal_type):
        call_args.append(signal_type)
        return f"雲端生成：{signal_type}"

    monkeypatch.setattr(app_module, "call_cloud_api", tracking_cloud)

    client.post(
        "/detect",
        json={"signal_type": "inattention", "detected": True, "duration_sec": 3},
    )
    _wait_for_background_enhancement()

    # 單張雜訊：只出現一次的drowsiness，馬上又跳回inattention
    client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4},
    )
    response = client.post(
        "/detect",
        json={"signal_type": "inattention", "detected": True, "duration_sec": 3},
    )

    # 因為drowsiness只出現一次就被inattention打斷，候選次數歸零，
    # 不該被當成新episode，訊息應該還是原本inattention那次生成的內容，
    # 也不該為了那次雜訊多打一次雲端
    assert response.get_json()["message"] == "雲端生成：inattention"
    assert call_args == ["inattention"]


def test_detect_reuses_cached_message_for_repeated_state(client, monkeypatch):
    # 2026-09-29新增：同一種「急迫程度＋訊號類型」組合這趟行程重複出現時，
    # 應該直接重用第一次成功生成的結果，不用每次都重新花時間問AI
    import brain2.app as app_module

    call_count = {"n": 0}

    def counting_cloud(priority, signal_type):
        call_count["n"] += 1
        return f"雲端生成第{call_count['n']}次"

    monkeypatch.setattr(app_module, "call_cloud_api", counting_cloud)

    # 第一次閉眼觸發urgent，真的打一次雲端
    client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4},
    )
    _wait_for_background_enhancement()
    assert client.get("/status").get_json()["message"] == "雲端生成第1次"

    # 換成分心未看路，連續兩次確認，變成新episode，也真的打一次雲端
    client.post(
        "/detect",
        json={"signal_type": "inattention", "detected": True, "duration_sec": 3},
    )
    client.post(
        "/detect",
        json={"signal_type": "inattention", "detected": True, "duration_sec": 3},
    )
    _wait_for_background_enhancement()
    assert client.get("/status").get_json()["message"] == "雲端生成第2次"

    # 再換回閉眼（連續兩次確認成新episode），這個組合之前生成過，
    # 應該直接用快取，不會真的再打一次雲端
    client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4},
    )
    client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4},
    )
    _wait_for_background_enhancement()
    assert client.get("/status").get_json()["message"] == "雲端生成第1次"
    assert call_count["n"] == 2


def test_detect_backfills_missed_background_job_once_busy_flag_frees_up(client, monkeypatch):
    # 情境：2026-09-29新增——實機測試發現的漏洞：一段新episode確認的當下，
    # 如果前一段episode的背景工作還在忙（雲端+本地最壞情況要跑到快1分鐘），
    # 這段新episode搶不到名額，之後同一段episode持續發生（is_new_episode
    # 一直是False）不會再重新觸發，永遠卡在快速範本、沒機會被AI加值。
    # 「補跑」機制：忙碌旗標一空出來，下一次 /detect（不管是不是新episode）
    # 都要檢查有沒有欠帳，欠的話立刻補跑，不能讓這段episode被永遠錯過
    import threading
    import time

    import brain2.app as app_module

    release_first = threading.Event()
    call_args = []

    def slow_then_tracking_cloud(priority, signal_type):
        call_args.append(signal_type)
        if signal_type == "drowsiness":
            # 卡住第一段的背景工作，模擬「還在忙」的狀態
            release_first.wait(timeout=5)
        return f"雲端生成：{signal_type}"

    monkeypatch.setattr(app_module, "call_cloud_api", slow_then_tracking_cloud)

    # 第一段：閉眼觸發urgent，背景工作開始跑，卡在release_first.wait
    client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4},
    )
    time.sleep(0.2)  # 確定背景執行緒真的進去呼叫cloud_fn、卡住了
    assert app_module._background_busy is True

    # 第二段：分心未看路，連續兩次確認成新episode，但忙碌旗標還占著，
    # 應該搶不到名額，只能記下「欠一次背景工作」
    client.post(
        "/detect",
        json={"signal_type": "inattention", "detected": True, "duration_sec": 3},
    )
    response = client.post(
        "/detect",
        json={"signal_type": "inattention", "detected": True, "duration_sec": 3},
    )
    assert response.get_json()["message"] == "⚠️ 偵測到駕駛分心未看路，請立即注意行車安全"
    assert app_module._alert_needs_background is True

    # 放行第一段背景工作，讓它跑完、釋放忙碌旗標
    release_first.set()
    _wait_for_background_enhancement()

    # 再送一次同樣是inattention的偵測（is_new_episode這次會是False，因為
    # episode已經確認是inattention了）——補跑邏輯不看is_new_episode，
    # 看的是「還欠不欠背景工作」，這次應該要接住、真正觸發第二段的背景加值
    client.post(
        "/detect",
        json={"signal_type": "inattention", "detected": True, "duration_sec": 3},
    )
    _wait_for_background_enhancement()

    status_body = client.get("/status").get_json()
    assert status_body["message"] == "雲端生成：inattention"
    assert call_args == ["drowsiness", "inattention"]


def test_detect_does_not_retrigger_background_when_priority_unchanged(client, monkeypatch):
    # 情境：2026-09-24新增——真實攝影機連續偵測同一段urgent時，priority沒變，
    # 不該每次都重新觸發一輪背景加值。雲端優先的規則生效後，背景加值要老實
    # 等雲端有結果，如果每次偵測都搶著重開一輪，大家都卡在「忙碌中」鎖，
    # 反而永遠沒有一輪能真的跑完、被看到
    import brain2.app as app_module

    call_count = {"n": 0}

    def counting_cloud(priority, signal_type):
        call_count["n"] += 1
        return "雲端生成的句子"

    monkeypatch.setattr(app_module, "call_cloud_api", counting_cloud)

    client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4},
    )
    _wait_for_background_enhancement()
    assert call_count["n"] == 1

    # 同一種訊號、同樣還是urgent，模擬攝影機連續偵測——priority沒變
    client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4},
    )
    _wait_for_background_enhancement()
    # 不該再觸發第二次雲端呼叫——同一等級持續發生不該重複觸發背景加值
    assert call_count["n"] == 1


def test_detect_starts_new_background_job_when_priority_transitions_between_alerts(client, monkeypatch):
    # 情境：等級真的從一種警示變成另一種（normal變urgent），代表全新的狀況，
    # 這種轉折點還是要觸發新一輪背景加值，不能因為上面那個修正就連真正的
    # 新狀況都不處理了
    import brain2.app as app_module

    call_count = {"n": 0}

    def counting_cloud(priority, signal_type):
        call_count["n"] += 1
        return f"雲端生成：{priority}"

    monkeypatch.setattr(app_module, "call_cloud_api", counting_cloud)

    # 第一次：打哈欠短時間，判定normal
    client.post(
        "/detect",
        json={"signal_type": "yawning", "detected": True, "duration_sec": 1},
    )
    _wait_for_background_enhancement()
    assert call_count["n"] == 1

    # 第二次：閉眼超過2秒，判定urgent——等級真的改變了，應該要再觸發一次
    client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4},
    )
    _wait_for_background_enhancement()
    assert call_count["n"] == 2


def test_environmental_background_not_blocked_by_slow_alert_background(client, monkeypatch):
    # 情境：2026-09-24新增——雲端優先規則生效後，警示文字背景加值會老實等
    # 雲端回應，可能要等很久。這段等待期間，環境問候（天氣/時段，不用AI）
    # 要用自己獨立的背景路線，不能被警示文字那條卡住排不上隊
    import time

    import brain2.app as app_module

    def slow_cloud(priority, signal_type):
        time.sleep(1)
        return "雲端生成的句子"

    monkeypatch.setattr(app_module, "call_cloud_api", slow_cloud)
    # 2026-09-29新增：環境問候現在也會走AI，這裡固定回傳一句話，
    # 避免測試真的打網路/Ollama，維持測試的確定性跟速度
    monkeypatch.setattr(
        app_module, "generate_environmental_cloud", lambda rule_message: "環境雲端句子"
    )
    monkeypatch.setattr(app_module, "get_weather_context", lambda: "晴朗，氣溫28度")
    # 2026-09-28新增：urgent預設會維持15秒才允許降級，這裡故意關掉維持時間
    # （設成0），這樣下面「送一次沒事」才會真的變成none、走到環境問候那條路，
    # 不然會被維持機制擋住，還是顯示urgent，測不到這支測試原本要驗證的情境
    monkeypatch.setattr(app_module, "URGENT_HOLD_SECONDS", 0)

    # 觸發一段urgent，警示文字那條背景會卡在slow_cloud裡（還沒join，先不等）
    client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4},
    )

    # 警示文字背景還在跑的時候，送一次「沒事」，應該走環境問候那條獨立路線，
    # 不會被前面那個還在跑的警示文字背景卡住
    response = client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": False, "duration_sec": 0},
    )
    assert response.status_code == 200

    _wait_for_background_enhancement()

    status = client.get("/status").get_json()
    assert status["weather"] == "晴朗，氣溫28度"


def test_detect_then_status_reflects_urgent_alert(client):
    # 情境：視覺隊友送來「閉眼、偵測到、持續4秒」——套用我們的規則應該是 urgent
    detect_response = client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4},
    )
    assert detect_response.status_code == 200

    # 等背景加值真的跑完，這時候 /status 才會反映AI潤飾過的完整結果
    _wait_for_background_enhancement()

    status_response = client.get("/status")
    body = status_response.get_json()
    assert body["has_alert"] is True
    assert body["priority"] == "urgent"
    # 這裡不檢查「訊息裡有沒有固定文字」，因為這支測試打的是真正的背景加值流程，
    # 會真的觸發雲端/本地/範本三層保底，實際走哪一層、生成什麼措辭，
    # 會隨當下網路狀況變化——只檢查「有沒有真的產生一段非空訊息」才合理
    assert len(body["message"]) > 0
    # source 一定是這三個值其中之一，不管走哪一層都算通過
    assert body["source"] in ("cloud", "local", "template")
    # reference 是給展示用的欄位：這次是閉眼訊號，應該要能查到知識庫裡對應的準則
    assert "安全地點停靠休息" in body["reference"]


def test_status_includes_weather_and_time_period_after_background_enhancement(client, monkeypatch):
    # 情境：2026-09-23新增——天氣、時段要獨立回傳給HMI，不是只藏在message文字裡。
    # 把 get_weather_context 換成假函式，確定性地驗證這個值真的有被寫進 /status
    import brain2.app as app_module

    monkeypatch.setattr(app_module, "get_weather_context", lambda: "晴朗，氣溫約29度")

    detect_response = client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4},
    )
    assert detect_response.status_code == 200

    _wait_for_background_enhancement()

    body = client.get("/status").get_json()
    assert body["weather"] == "晴朗，氣溫約29度"
    # time_period 不連網、純本地運算，一定會有值，應該是三選一其中之一
    assert body["time_period"] in ("morning", "afternoon", "night")


def test_status_weather_stays_empty_when_weather_lookup_fails(client, monkeypatch):
    # 情境：斷網時天氣查不到，weather 應該維持空字串，不能讓程式崩潰或用舊資料
    import brain2.app as app_module

    def broken_weather():
        raise ConnectionError("no internet")

    monkeypatch.setattr(app_module, "get_weather_context", broken_weather)

    detect_response = client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4},
    )
    assert detect_response.status_code == 200

    _wait_for_background_enhancement()

    body = client.get("/status").get_json()
    assert body["weather"] == ""


def test_detect_triggers_environmental_alert_even_with_nothing_detected(client, monkeypatch):
    # 把 get_environmental_message 換成固定回傳「警示」的假函式，
    # 確定性地驗證：就算視覺隊友完全沒偵測到疲勞訊號，只要環境條件符合
    # （黑夜/壞天氣），背景加值後還是要觸發警示，不是單純停在 none。
    # 這是這次架構調整特別要保護的地方：即使 detected=False，
    # 背景執行緒還是要跑，不能因為快速路徑判斷是none就整個跳過
    import brain2.app as app_module

    monkeypatch.setattr(
        # 2026-10-02修正（最終審查 I2）：背景現在會帶 weather= 呼叫，假函式要收這個參數
        app_module, "get_environmental_message", lambda weather=None, hour=None: ("現在是夜間，請小心駕駛", True)
    )
    # 2026-09-29新增：環境問候現在也會走AI，這裡固定回傳一句話，
    # 避免測試真的打網路/Ollama，維持測試的確定性跟速度
    monkeypatch.setattr(
        app_module, "generate_environmental_cloud", lambda rule_message: f"AI潤飾：{rule_message}"
    )

    detect_response = client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": False, "duration_sec": 0},
    )
    assert detect_response.status_code == 200

    _wait_for_background_enhancement()

    body = client.get("/status").get_json()
    assert body["has_alert"] is True
    assert body["priority"] == "normal"
    assert body["message"] == "AI潤飾：現在是夜間，請小心駕駛"
    assert body["source"] == "cloud"


def test_detect_returns_pleasant_greeting_when_everything_is_calm(client, monkeypatch):
    # 把 get_environmental_message 換成固定回傳「不算警示」的假函式，
    # 確定性地驗證：完全沒偵測到疲勞、環境也正常時，priority 維持 none、
    # has_alert 維持 False，但背景加值後 message 不再是空字串，而是問候語
    import brain2.app as app_module

    monkeypatch.setattr(
        app_module, "get_environmental_message", lambda weather=None, hour=None: ("路況良好，祝您一路平安！", False)
    )

    # 2026-09-29新增：這裡故意讓雲端／本地都失敗，驗證環境問候在AI全部
    # 失敗時，會老實退回規則算出來的那句話（不是憑空生出別的內容）
    def broken_cloud(rule_message):
        raise ConnectionError("no internet")

    def broken_local(rule_message):
        raise ConnectionError("ollama not running")

    monkeypatch.setattr(app_module, "generate_environmental_cloud", broken_cloud)
    monkeypatch.setattr(app_module, "generate_environmental_local", broken_local)

    detect_response = client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": False, "duration_sec": 0},
    )
    assert detect_response.status_code == 200

    _wait_for_background_enhancement()

    body = client.get("/status").get_json()
    assert body["has_alert"] is False
    assert body["priority"] == "none"
    assert "一路平安" in body["message"]
    assert body["source"] == "template"


def test_detect_with_missing_field_returns_400(client):
    # 情境：視覺隊友的程式漏傳了欄位（少了 detected 跟 duration_sec）
    response = client.post("/detect", json={"signal_type": "drowsiness"})
    # 應該要回報「格式錯誤」，而不是讓伺服器整個當掉
    assert response.status_code == 400


def test_respond_with_need_rest_intent_includes_nearby_stop(client, monkeypatch):
    # 把 classify_reply_detailed、find_nearest_convenience_store 都換成假函式，
    # 確定性地驗證：判斷為 need_rest 時，回應裡要包含休息站查詢的結果。
    # /respond 維持同步，不用等背景執行緒
    import brain2.app as app_module

    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "need_rest", "confidence": 0.9})
    monkeypatch.setattr(
        app_module, "find_nearest_convenience_store", lambda lat=None, lon=None: "最近的超商是全家便利商店"
    )

    response = client.post("/respond", json={"reply": "我覺得有點累"})
    assert response.status_code == 200
    body = response.get_json()
    assert "全家便利商店" in body["message"]
    assert body["alert_sound"] is False
    assert body["conversation_over"] is True
    # 2026-10-01改寫（§3.3）：回應要帶分類結果與來源
    assert body["intent"] == "need_rest"
    assert body["intent_source"] == "local"


def test_respond_reports_intent_normalized_and_local_plus_safety(client, monkeypatch):
    # 2026-10-02新增（意圖保險）：回應帶 intent_normalized；安全覆蓋時 intent_source 為 local+safety
    import brain2.app as app_module

    monkeypatch.setattr(
        app_module,
        "classify_reply_detailed",
        lambda reply: {"intent": "need_rest", "confidence": 0.6, "normalized_text": "還好，有點想睡", "safety_reason": "想睡"},
    )
    monkeypatch.setattr(app_module, "find_nearest_convenience_store", lambda lat=None, lon=None: "最近的超商是全家")
    body = client.post("/respond", json={"reply": "還好，有點想誰"}).get_json()
    assert body["intent"] == "need_rest"
    assert body["intent_source"] == "local+safety"
    assert body["intent_normalized"] == "還好，有點想睡"


def test_respond_intent_normalized_is_null_when_text_unchanged(client, monkeypatch):
    import brain2.app as app_module

    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "fine", "confidence": 0.9})
    body = client.post("/respond", json={"reply": "沒事"}).get_json()
    assert body["intent_normalized"] is None
    assert body["intent_source"] == "local"


def test_respond_with_need_rest_intent_degrades_gracefully_when_lookup_fails(client, monkeypatch):
    # 休息站查詢失敗時（例如斷網），/respond 還是要正常回應，
    # 只是內容變成不含具體地點的通用建議，不能讓整支API掛掉
    import brain2.app as app_module

    def fake_lookup(lat=None, lon=None):
        raise Exception("查詢失敗")

    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "need_rest", "confidence": 0.9})
    monkeypatch.setattr(app_module, "find_nearest_convenience_store", fake_lookup)

    response = client.post("/respond", json={"reply": "我覺得有點累"})
    assert response.status_code == 200
    body = response.get_json()
    assert len(body["message"]) > 0


def test_respond_with_fine_intent_returns_encouraging_message(client, monkeypatch):
    import brain2.app as app_module

    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "fine", "confidence": 0.9})

    response = client.post("/respond", json={"reply": "沒事，我很好"})
    assert response.status_code == 200
    body = response.get_json()
    assert len(body["message"]) > 0
    # 2026-09-23新增：就算駕駛說沒事，系統剛剛才真的偵測到疲勞徵兆，
    # 還是要配警示音提醒，不能因為駕駛自己說沒事就完全放鬆戒心
    assert body["alert_sound"] is True
    assert body["conversation_over"] is True


def test_respond_with_unclear_intent_asks_followup_and_keeps_conversation_open(client, monkeypatch):
    # 情境：2026-09-23新增——駕駛回答含糊、答非所問，agent應該主動追問，
    # 不能配警示音（還沒到需要警示的結論），對話也還沒結束
    import brain2.app as app_module

    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "unclear", "confidence": 0.3})

    response = client.post("/respond", json={"reply": "嗯...我不知道耶"})
    assert response.status_code == 200
    body = response.get_json()
    assert len(body["message"]) > 0
    assert body["alert_sound"] is False
    assert body["conversation_over"] is False


def test_respond_forces_end_after_max_turns_of_unclear_replies(client, monkeypatch):
    # 情境：駕駛一直含糊其辭，agent不能無限追問下去，追問到輪數上限
    # 就要強制用保底安全訊息收尾，並且配警示音（安全優先）
    import brain2.app as app_module
    from brain2.conversation_agent import MAX_TURNS

    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "unclear", "confidence": 0.3})

    response = None
    for _ in range(MAX_TURNS):
        response = client.post("/respond", json={"reply": "嗯..."})

    body = response.get_json()
    assert body["conversation_over"] is True
    assert body["alert_sound"] is True


def test_respond_conversation_resets_after_forced_end(client, monkeypatch):
    # 情境：對話被強制結束後，輪數要歸零——不然下一輪全新對話的第一句話，
    # 會被誤判成「已經追問到上限」，一開口就直接被強制收尾
    import brain2.app as app_module
    from brain2.conversation_agent import MAX_TURNS

    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "unclear", "confidence": 0.3})

    for _ in range(MAX_TURNS):
        client.post("/respond", json={"reply": "嗯..."})

    # 強制結束後，這應該是全新第一輪，還沒到上限，應該要繼續追問
    response = client.post("/respond", json={"reply": "嗯..."})
    assert response.get_json()["conversation_over"] is False


def test_respond_enters_extended_mode_when_intent_is_question(client, monkeypatch):
    # 2026-10-01改寫（§3.4）：原本「雲端判出 need_rest 就進延伸模式」的規則已移除，
    # 現在只有本地分類器判出 question 才進延伸模式：當場回答，之後的話不再分類
    import brain2.app as app_module

    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "question", "confidence": 0.95})
    app_module._cloud_available = True
    # 「休息站還有多遠」會被detect_poi_query比對到"rest_area"，mock掉避免真的打網路
    monkeypatch.setattr(
        app_module,
        "find_nearest_poi",
        lambda poi_type, lat=None, lon=None, **kw: "最近的休息站是國道三號中山服務區",
    )
    monkeypatch.setattr(app_module, "answer_open_question_cloud", lambda reply, poi_context=None, env_context=None: f"回答：{reply}")

    first = client.post("/respond", json={"reply": "休息站還有多遠"})
    body = first.get_json()
    assert body["conversation_over"] is False
    assert body["alert_sound"] is False
    assert body["intent"] == "question"
    assert body["intent_source"] == "local"
    assert "休息站還有多遠" in body["message"]
    assert app_module._conversation_extended is True

    # 第二句不該再分類（分類器被換成會炸的假函式來證明）
    def must_not_classify(reply):
        raise AssertionError("延伸模式不該再呼叫分類器")

    monkeypatch.setattr(app_module, "classify_reply_detailed", must_not_classify)
    second = client.post("/respond", json={"reply": "那加油站呢"})
    body2 = second.get_json()
    assert body2["conversation_over"] is False
    assert body2["intent_source"] == "extended"
    assert "那加油站呢" in body2["message"]


def test_respond_extended_mode_passes_real_poi_data_to_cloud(client, monkeypatch):
    # 2026-09-29新增：驗證問到加油站/休息站/超商這幾種真的查得到的POI時，
    # app.py 真的會呼叫 find_nearest_poi 查真實資料，並把結果轉給AI
    # （不是讓AI自己瞎掰路線/地址/時間）
    import brain2.app as app_module

    # 2026-10-01改寫（§3.4）：改由本地分類器判出 question 進延伸模式（雲端可用）
    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "question", "confidence": 0.95})
    app_module._cloud_available = True

    poi_calls = []

    def fake_find_nearest_poi(poi_type, lat=None, lon=None, **kw):
        poi_calls.append(poi_type)
        return "最近的加油站是中油北斗站，地址：中山路1號"

    captured = {}

    def fake_cloud(reply, poi_context=None, env_context=None):
        captured["poi_context"] = poi_context
        return "附近有一間中油加油站"

    monkeypatch.setattr(app_module, "find_nearest_poi", fake_find_nearest_poi)
    monkeypatch.setattr(app_module, "answer_open_question_cloud", fake_cloud)

    response = client.post("/respond", json={"reply": "附近有加油站嗎"})

    assert poi_calls == ["fuel"]
    assert captured["poi_context"] == "最近的加油站是中油北斗站，地址：中山路1號"
    assert response.get_json()["message"] == "附近有一間中油加油站"


def test_respond_extended_mode_leaves_poi_context_none_when_unrelated(client, monkeypatch):
    # 2026-09-29新增：問的不是加油站/休息站/超商這幾種，不該去查Overpass，
    # poi_context應該維持None，讓AI照一般限制回答（老實說沒有這個資料）
    import brain2.app as app_module

    # 2026-10-01改寫（§3.4）：改由本地分類器判出 question 進延伸模式（雲端可用）
    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "question", "confidence": 0.95})
    app_module._cloud_available = True

    poi_calls = []

    def fake_find_nearest_poi(poi_type, lat=None, lon=None, **kw):
        poi_calls.append(poi_type)
        return "不應該被呼叫"

    captured = {}

    def fake_cloud(reply, poi_context=None, env_context=None):
        captured["poi_context"] = poi_context
        return "今天天氣不錯"

    monkeypatch.setattr(app_module, "find_nearest_poi", fake_find_nearest_poi)
    monkeypatch.setattr(app_module, "answer_open_question_cloud", fake_cloud)

    client.post("/respond", json={"reply": "今天天氣如何"})

    assert poi_calls == []


def test_respond_forwards_real_lat_lon_to_poi_lookup(client, monkeypatch):
    # 2026-09-29新增：驗證HMI傳進來的真實lat/lon真的有轉給find_nearest_poi，
    # 不是被app.py吞掉、永遠查寫死的雲科大座標
    import brain2.app as app_module

    # 2026-10-01改寫（§3.4）：改由本地分類器判出 question 進延伸模式（雲端可用）
    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "question", "confidence": 0.95})
    app_module._cloud_available = True

    captured = {}

    def fake_find_nearest_poi(poi_type, lat=None, lon=None, **kw):
        captured["lat"] = lat
        captured["lon"] = lon
        return "最近的加油站是測試加油站"

    monkeypatch.setattr(app_module, "find_nearest_poi", fake_find_nearest_poi)
    monkeypatch.setattr(
        app_module, "answer_open_question_cloud", lambda reply, poi_context=None, env_context=None: "回答"
    )

    client.post("/respond", json={"reply": "附近有加油站嗎", "lat": 24.1477, "lon": 120.6736})

    assert captured["lat"] == 24.1477
    assert captured["lon"] == 120.6736


def test_respond_forwards_real_lat_lon_to_convenience_store_lookup(client, monkeypatch):
    # 2026-09-29新增：一般模式（need_rest自動建議超商）也要用真實lat/lon查，
    # 不只是延伸模式的開放問答
    import brain2.app as app_module

    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "need_rest", "confidence": 0.9})

    captured = {}

    def fake_lookup(lat=None, lon=None):
        captured["lat"] = lat
        captured["lon"] = lon
        return "最近的超商是測試超商"

    monkeypatch.setattr(app_module, "find_nearest_convenience_store", fake_lookup)

    client.post("/respond", json={"reply": "我覺得有點累", "lat": 25.0330, "lon": 121.5654})

    assert captured["lat"] == 25.0330
    assert captured["lon"] == 121.5654


def test_respond_need_rest_and_fine_do_not_enter_extended_mode(client, monkeypatch):
    # 2026-10-01改寫（§3.4）：need_rest/fine 結束對話後不進延伸模式，
    # 下一句仍走一般分類流程（駕駛若接著問問題，分類器會判 question 再進延伸）
    import brain2.app as app_module

    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "fine", "confidence": 0.9})

    first = client.post("/respond", json={"reply": "沒事"})
    body = first.get_json()
    assert body["conversation_over"] is True
    assert body["alert_sound"] is True
    assert app_module._conversation_extended is False

    second = client.post("/respond", json={"reply": "沒事"})
    body2 = second.get_json()
    assert body2["conversation_over"] is True
    assert body2["alert_sound"] is True
    assert app_module._conversation_extended is False


def test_detect_urgent_resets_extended_conversation_mode(client, monkeypatch):
    # 情境：延伸模式不設輪數上限，唯一的重置點是「新的urgent事件發生」——
    # 驗證 /detect 偵測到新的urgent時，真的會把延伸模式關掉
    import brain2.app as app_module

    # 2026-10-01改寫（§3.4）：改由本地分類器判出 question 進延伸模式（雲端可用）
    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "question", "confidence": 0.95})
    app_module._cloud_available = True
    monkeypatch.setattr(app_module, "answer_open_question_cloud", lambda reply, poi_context=None, env_context=None: "回答")
    client.post("/respond", json={"reply": "附近有什麼好玩的"})
    assert app_module._conversation_extended is True

    client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4},
    )
    assert app_module._conversation_extended is False


def test_respond_low_confidence_uses_cloud_when_available(client, monkeypatch):
    import brain2.app as app_module

    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "unclear", "confidence": 0.3})
    monkeypatch.setattr(app_module, "classify_reply_cloud", lambda reply: "fine")
    app_module._cloud_available = True

    body = client.post("/respond", json={"reply": "還好啦"}).get_json()
    assert body["intent"] == "fine"
    assert body["intent_source"] == "cloud"
    assert body["conversation_over"] is True


def test_respond_low_confidence_without_cloud_asks_followup(client, monkeypatch):
    import brain2.app as app_module

    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "unclear", "confidence": 0.3})

    def must_not_call_cloud(reply):
        raise AssertionError("雲端不可用時不該呼叫 classify_reply_cloud")

    monkeypatch.setattr(app_module, "classify_reply_cloud", must_not_call_cloud)
    app_module._cloud_available = False
    # 追問句的 AI 潤飾也要擋掉，不要真的打網路／Ollama
    monkeypatch.setattr(app_module, "generate_followup_cloud", lambda reply: (_ for _ in ()).throw(ConnectionError()))
    monkeypatch.setattr(app_module, "generate_followup_local", lambda reply: (_ for _ in ()).throw(ConnectionError()))

    body = client.post("/respond", json={"reply": "嗯…"}).get_json()
    assert body["intent"] == "unclear"
    assert body["intent_source"] == "local"
    assert body["conversation_over"] is False


def test_respond_question_falls_back_to_local_answer_when_cloud_unavailable(client, monkeypatch):
    import brain2.app as app_module

    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "question", "confidence": 0.9})
    app_module._cloud_available = False

    def must_not_call_cloud(reply, poi_context=None):
        raise AssertionError("雲端不可用時不該呼叫 answer_open_question_cloud")

    monkeypatch.setattr(app_module, "answer_open_question_cloud", must_not_call_cloud)
    monkeypatch.setattr(app_module, "answer_open_question_local", lambda reply, poi_context=None, env_context=None: "本地回答")

    body = client.post("/respond", json={"reply": "今天天氣如何"}).get_json()
    assert body["message"] == "本地回答"
    assert body["intent"] == "question"


def test_respond_reports_template_source_when_both_layers_fail(client, monkeypatch):
    import brain2.app as app_module

    def broken(reply):
        raise ConnectionError("x")

    monkeypatch.setattr(app_module, "classify_reply_detailed", broken)
    app_module._cloud_available = False
    monkeypatch.setattr(app_module, "generate_followup_cloud", broken)
    monkeypatch.setattr(app_module, "generate_followup_local", broken)

    # 2026-10-03修正（終審 I-1）：原本用「我好累」——那正是「分類器掛掉時安全覆蓋不執行」的錯誤行為，
    # 改用不含疲勞詞的句子驗證 template 保底；疲勞句另有下面的測試
    body = client.post("/respond", json={"reply": "今天天氣不錯"}).get_json()
    assert body["intent"] == "unclear"
    assert body["intent_source"] == "template"
    assert body["intent_confidence"] == 0.0


def test_respond_safety_override_runs_when_classifier_and_cloud_fail(client, monkeypatch):
    import brain2.app as app_module

    def broken(reply):
        raise ConnectionError("embedding timeout")

    monkeypatch.setattr(app_module, "classify_reply_detailed", broken)
    app_module._cloud_available = False
    monkeypatch.setattr(app_module, "find_nearest_convenience_store", lambda lat=None, lon=None: "最近的超商是全家")

    body = client.post("/respond", json={"reply": "我好累"}).get_json()
    assert body["intent"] == "need_rest" and body["intent_source"] == "safety"


def test_respond_with_missing_reply_field_returns_400(client):
    response = client.post("/respond", json={})
    assert response.status_code == 400


def test_detect_triggers_frequency_based_urgent_for_repeated_drowsiness(client):
    # 頻率檢查是快速路徑本身就會做的事（不用連網、不用AI），
    # 所以這裡直接看 /detect 自己的立即回應就好，不用等背景執行緒、
    # 也不用像改版前那樣 monkeypatch decide_escalation/generate_message
    # （快速路徑根本不會呼叫到它們）
    from brain2.event_history import clear_history

    clear_history()

    # 連續送19次，每次持續1秒（低於單次2秒門檻），priority應該還是normal
    # 2026-10-03修正（最終體檢 M4）：頻率只算「新事件」——每次之間夾一個 detected=False 才是 19 個獨立事件
    # （同一事件的重送不重複計數，見 test_event_history 的 record_detection 測試）
    response = None
    for _ in range(19):
        response = client.post(
            "/detect",
            json={"signal_type": "drowsiness", "detected": True, "duration_sec": 1},
        )
        client.post("/detect", json={"signal_type": "drowsiness", "detected": False, "duration_sec": 0})
    assert response.get_json()["priority"] == "normal"

    # 第20次，累積次數達到「一分鐘20次」的門檻，快速路徑就該直接判定urgent
    response = client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": True, "duration_sec": 1},
    )
    assert response.get_json()["priority"] == "urgent"

    clear_history()


def test_detect_forwards_confidence_and_fatigue_index_to_status(client, monkeypatch):
    # 設計文件§2.2：大腦①的模型信心與疲勞指數，大腦②只負責原樣轉傳給HMI
    import brain2.app as app_module

    _stub_ai(monkeypatch, app_module)
    client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": True, "duration_sec": 3,
              "confidence": 0.87, "fatigue_index": 72},
    )
    body = client.get("/status").get_json()
    assert body["confidence"] == 0.87
    assert body["fatigue_index"] == 72


def test_detect_without_new_fields_defaults_to_zero(client, monkeypatch):
    # 還沒升級的大腦①不帶新欄位也要能跑（向後相容）
    import brain2.app as app_module

    _stub_ai(monkeypatch, app_module)
    client.post("/detect", json={"signal_type": "yawning", "detected": True, "duration_sec": 1})
    body = client.get("/status").get_json()
    assert body["confidence"] == 0.0
    assert body["fatigue_index"] == 0


def test_status_episode_id_increments_and_signal_type_follows_new_urgent_episode(client, monkeypatch):
    # 設計文件A-3：HMI要靠 episode_id 變化判斷「新事件」，連「等級沒變但訊號換了」
    # （閉眼urgent→分心urgent）也要變；signal_type 跟著新episode走
    import brain2.app as app_module

    _stub_ai(monkeypatch, app_module)
    client.post("/detect", json={"signal_type": "drowsiness", "detected": True, "duration_sec": 3})
    first = client.get("/status").get_json()
    assert first["priority"] == "urgent"
    assert first["signal_type"] == "drowsiness"
    first_id = first["episode_id"]

    # 換一種訊號要連續兩次才被防手震確認成新episode
    for _ in range(app_module.SIGNAL_SWITCH_CONFIRM_COUNT):
        client.post("/detect", json={"signal_type": "inattention", "detected": True, "duration_sec": 3})
    second = client.get("/status").get_json()
    assert second["signal_type"] == "inattention"
    assert second["episode_id"] == first_id + 1
    _wait_for_background_enhancement()


def test_status_expires_urgent_hold_without_new_detect(client, monkeypatch):
    # 設計文件A-5（實測確認的bug）：大腦①只在狀態改變時才送/detect，駕駛恢復後
    # 若沒有新事件，原本urgent會永遠不過期。/status要在維持期過後自己降回去
    import brain2.app as app_module

    _stub_ai(monkeypatch, app_module)
    fake_now = {"t": 1000.0}
    monkeypatch.setattr(app_module, "_clock", lambda: fake_now["t"])

    client.post("/detect", json={"signal_type": "drowsiness", "detected": True, "duration_sec": 3})
    client.post("/detect", json={"signal_type": "drowsiness", "detected": False, "duration_sec": 0})
    _wait_for_background_enhancement()
    assert client.get("/status").get_json()["priority"] == "urgent"  # 維持期內

    fake_now["t"] += app_module.URGENT_HOLD_SECONDS + 1
    # 2026-10-03必修（判斷端 4）：維持期過了才降級的前提是「大腦①還活著」（5 秒內有回報，例如 2 秒一次的心跳）。
    # 這裡模擬剛收到一次心跳；大腦①斷線的情況另有測試（test_status_does_not_downgrade_urgent_when_brain1_stale）
    app_module._last_detect_at = fake_now["t"]
    body = client.get("/status").get_json()
    assert body["priority"] == "none"
    assert body["has_alert"] is False
    assert body["signal_type"] == ""
    assert body["message"] == ""


def test_status_downgrade_bumps_episode_version_so_stale_background_update_is_discarded(client, monkeypatch):
    # 設計文件A-5修正：維持期過期時，/status 把urgent降級，同時也應該把episode版本號+1，
    # 讓還在跑的背景加值任務因版本不符而被丟棄，不會把urgent寫回來
    import brain2.app as app_module

    _stub_ai(monkeypatch, app_module)
    fake_now = {"t": 1000.0}
    monkeypatch.setattr(app_module, "_clock", lambda: fake_now["t"])

    # 2026-10-01新增（A-5 修正）：送一次urgent的/detect，記下當時的episode版本
    client.post("/detect", json={"signal_type": "drowsiness", "detected": True, "duration_sec": 3})
    stale_version = app_module._alert_episode_version
    client.post("/detect", json={"signal_type": "drowsiness", "detected": False, "duration_sec": 0})
    _wait_for_background_enhancement()

    # 快轉時間，超過維持期
    fake_now["t"] += app_module.URGENT_HOLD_SECONDS + 1
    # 2026-10-03必修（判斷端 4）：維持期過了才降級的前提是「大腦①還活著」（5 秒內有回報，例如 2 秒一次的心跳）。
    # 這裡模擬剛收到一次心跳；大腦①斷線的情況另有測試（test_status_does_not_downgrade_urgent_when_brain1_stale）
    app_module._last_detect_at = fake_now["t"]

    # GET /status 觸發降級，應該降到none
    response = client.get("/status")
    body = response.get_json()
    assert body["priority"] == "none"

    # 2026-10-01新增（A-5 修正）：episode版本號應該被+1，表示這段episode已經結束
    assert app_module._alert_episode_version == stale_version + 1
    # 2026-10-02修正（最終審查 I4）：降級也要把新的 episode_id 寫進回應，HMI 才看得到「變了」
    assert body["episode_id"] == stale_version + 1

    # 2026-10-01新增（A-5 修正）：直接呼叫_enhance_alert_in_background_body，
    # 用過時的stale_version當version參數（模擬「還在跑的背景工作要落地」的場景）。
    # 這個函式會檢查版本號，發現版本已經變了，應該直接return不寫入任何結果
    app_module._enhance_alert_in_background_body(
        version=stale_version,
        signal_type="drowsiness",
        detected=True,
        duration_sec=3
    )

    # 再GET /status一次，應該還是priority==none（沒有被那個stale背景結果蓋掉）
    body = client.get("/status").get_json()
    assert body["priority"] == "none"
    assert body["message"] == ""


def test_status_expires_urgent_hold_down_to_normal(client, monkeypatch):
    # 設計文件A-5：維持期過期時，/status 應該降回「最近一次即時判斷」的等級，
    # 不一定是none——例如駕駛還在打哈欠但沒達到urgent門檻時就是normal
    import brain2.app as app_module

    _stub_ai(monkeypatch, app_module)
    monkeypatch.setattr(app_module, "get_reference_guideline", lambda signal_type: "測試準則")
    fake_now = {"t": 1000.0}
    monkeypatch.setattr(app_module, "_clock", lambda: fake_now["t"])

    # 2026-10-01新增（A-5 修正）：先送一次urgent（閉眼持續4秒），觸發維持機制
    client.post("/detect", json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4})
    _wait_for_background_enhancement()
    assert client.get("/status").get_json()["priority"] == "urgent"

    # 再送一次同樣是drowsiness但會得到raw_priority=="normal"的偵測
    # （根據judge規則，drowsiness持續1秒時是normal）
    client.post("/detect", json={"signal_type": "drowsiness", "detected": True, "duration_sec": 1})
    _wait_for_background_enhancement()
    # 現在priority應該還是urgent（維持機制還生效），但_last_raw_priority已經改成normal
    assert client.get("/status").get_json()["priority"] == "urgent"

    # 快轉時間，超過維持期
    fake_now["t"] += app_module.URGENT_HOLD_SECONDS + 1
    # 2026-10-03必修（判斷端 4）：維持期過了才降級的前提是「大腦①還活著」（5 秒內有回報，例如 2 秒一次的心跳）。
    # 這裡模擬剛收到一次心跳；大腦①斷線的情況另有測試（test_status_does_not_downgrade_urgent_when_brain1_stale）
    app_module._last_detect_at = fake_now["t"]

    # GET /status，應該降回normal（_last_raw_priority的等級），不是none
    body = client.get("/status").get_json()
    assert body["priority"] == "normal"
    assert body["has_alert"] is True
    assert body["signal_type"] == "drowsiness"
    # 2026-10-02修正（最終審查 minor）：reference 只在降到 none 時清空；降到 normal 保留原值
    assert body["reference"] == "測試準則"


def test_location_endpoint_stores_last_position(client):
    # 2026-10-01新增（設計文件§5）：HMI每10秒回報位置，大腦②存最後一筆
    import brain2.app as app_module

    resp = client.post("/location", json={"lat": 24.148, "lon": 120.674})
    assert resp.status_code == 200
    assert resp.get_json() == {"ok": True}
    assert app_module._last_location["lat"] == 24.148
    assert app_module._last_location["lon"] == 120.674


def test_location_endpoint_rejects_non_numeric(client):
    # 2026-10-01新增（設計文件§5）：驗證輸入資料格式——lat/lon必須是數字
    assert client.post("/location", json={"lat": "x", "lon": 1}).status_code == 400
    assert client.post("/location", json={"lon": 1}).status_code == 400


def test_respond_falls_back_to_last_reported_location(client, monkeypatch):
    # 2026-10-01新增（設計文件§5）：/respond 沒夾帶座標時，要用HMI最近一次
    # 回報的位置查地點（查不到時才用寫死座標）
    import brain2.app as app_module

    captured = {}

    def fake_store(lat=None, lon=None, **kwargs):
        captured["lat"], captured["lon"] = lat, lon
        return "全家 台中店"

    monkeypatch.setattr(app_module, "find_nearest_convenience_store", fake_store)
    monkeypatch.setattr(
        app_module,
        "classify_reply_racing",
        lambda reply, cloud_fn=None, local_fn=None: {"message": "need_rest", "source": "cloud"},
    )
    client.post("/location", json={"lat": 24.148, "lon": 120.674})
    client.post("/respond", json={"reply": "我想休息"})
    assert captured == {"lat": 24.148, "lon": 120.674}


def test_status_reports_connection_fields_with_defaults(client):
    # 2026-10-01新增（設計文件§4.2）：HMI連線面板需要的四個欄位，一開始都是「未知/未連」
    body = client.get("/status").get_json()
    assert body["cloud_available"] is False
    assert body["local_llm_available"] is False
    assert body["brain1_last_seen_sec"] is None
    assert body["last_cloud_check_at"] == ""


def test_status_brain1_last_seen_counts_since_last_detect(client, monkeypatch):
    import brain2.app as app_module

    _stub_ai(monkeypatch, app_module)
    fake_now = {"t": 500.0}
    monkeypatch.setattr(app_module, "_clock", lambda: fake_now["t"])
    client.post("/detect", json={"signal_type": "yawning", "detected": False, "duration_sec": 0})
    _wait_for_background_enhancement()
    fake_now["t"] += 7.0
    assert client.get("/status").get_json()["brain1_last_seen_sec"] == 7.0


def test_cloud_available_turns_true_after_cloud_generation(client, monkeypatch):
    # 2026-10-01新增（設計文件§4.2）：事件後加值真的拿到雲端結果，就代表雲端現在連得到
    import brain2.app as app_module

    _stub_ai(monkeypatch, app_module)
    client.post("/detect", json={"signal_type": "drowsiness", "detected": True, "duration_sec": 3})
    _wait_for_background_enhancement()
    body = client.get("/status").get_json()
    assert body["cloud_available"] is True
    assert body["last_cloud_check_at"] != ""


def test_cache_hit_does_not_mark_cloud_available(client, monkeypatch):
    # 2026-10-02修正（最終審查 C1）：快取命中沒有真的呼叫雲端，不能因為快取裡存的
    # 是 cloud 版本就去呼叫 _note_cloud_result(True)（會把「雲端連得到」旗標誤翻、
    # 並刷新 last_cloud_check_at）。
    # 備註：I5 加入後，「離線＋cloud快取」會被視為未命中，所以真正會命中 cloud 快取的
    # 情況只剩 _cloud_available 為 True 時；這裡改成直接記錄 _note_cloud_result 有沒有
    # 被呼叫，才驗得到「命中快取不碰旗標」這條規則本身
    import brain2.app as app_module

    _stub_ai(monkeypatch, app_module)
    app_module._message_cache[("urgent", "drowsiness")] = {"message": "雲端快取句", "source": "cloud"}
    app_module._cloud_available = True
    calls = []
    monkeypatch.setattr(app_module, "_note_cloud_result", lambda ok: calls.append(ok))

    client.post("/detect", json={"signal_type": "drowsiness", "detected": True, "duration_sec": 3})
    _wait_for_background_enhancement()
    assert client.get("/status").get_json()["message"] == "雲端快取句"  # 確實命中快取
    assert calls == []  # 命中快取不碰旗標
    assert app_module._last_cloud_check_at == ""


def test_offline_ignores_cloud_cached_message(client, monkeypatch):
    # 2026-10-02修正（最終審查 I5）：離線時 cloud 來源的快取不能拿來用，
    # 要走現場生成（雲端失敗退本地），demo斷網才看得出標籤切換
    import brain2.app as app_module

    _stub_ai(monkeypatch, app_module)
    # 預先把 cloud 版本放進快取，並設為離線
    app_module._message_cache[("urgent", "drowsiness")] = {"message": "雲端快取句", "source": "cloud"}
    app_module._cloud_available = False

    def broken_cloud(priority, signal_type):
        raise ConnectionError("offline")

    monkeypatch.setattr(app_module, "call_cloud_api", broken_cloud)
    monkeypatch.setattr(app_module, "call_ollama", lambda priority, signal_type: "本地固定句")

    client.post("/detect", json={"signal_type": "drowsiness", "detected": True, "duration_sec": 3})
    _wait_for_background_enhancement()
    body = client.get("/status").get_json()
    assert body["source"] == "local"
    assert body["message"] == "本地固定句"


def test_respond_always_looks_up_convenience_store_ignoring_cached_pois(client, monkeypatch):
    # 2026-10-02修正（最終審查 I1）：_cached_pois 只記「某個舊座標」的結果，/respond
    # 不能拿它當捷徑（駕駛開到別處就會回到過期地點）；永遠呼叫
    # find_nearest_convenience_store（它自己有依座標的 lru_cache）
    import brain2.app as app_module

    app_module._cached_pois["convenience"] = "舊座標的超商"
    captured = {}

    def fake_store(lat=None, lon=None):
        captured["called"] = (lat, lon)
        return "現場查到的超商"

    monkeypatch.setattr(app_module, "find_nearest_convenience_store", fake_store)
    monkeypatch.setattr(
        app_module,
        "classify_reply_racing",
        lambda reply, cloud_fn=None, local_fn=None: {"message": "need_rest", "source": "local"},
    )
    body = client.post("/respond", json={"reply": "我想休息", "lat": 24.2, "lon": 120.7}).get_json()
    assert captured["called"] == (24.2, 120.7)
    assert "現場查到的超商" in body["message"]
    assert "舊座標的超商" not in body["message"]


def test_respond_treats_lat_lon_as_a_pair(client, monkeypatch):
    # 2026-10-02修正（最終審查 minor）：只帶 lat 沒帶 lon 時，不能把請求的 lat 配上
    # 別處的 lon；視為「都沒帶」，整對退回 HMI 最後回報的位置
    import brain2.app as app_module

    captured = {}

    def fake_store(lat=None, lon=None):
        captured["pair"] = (lat, lon)
        return "超商"

    monkeypatch.setattr(app_module, "find_nearest_convenience_store", fake_store)
    monkeypatch.setattr(
        app_module,
        "classify_reply_racing",
        lambda reply, cloud_fn=None, local_fn=None: {"message": "need_rest", "source": "local"},
    )
    # 沒有 /location 回報過：只帶 lat 時，整對都要變 None（交給下游退回寫死座標）
    client.post("/respond", json={"reply": "我想休息", "lat": 99.0})
    assert captured["pair"] == (None, None)
    # 有回報過位置：整對退回回報的位置
    client.post("/location", json={"lat": 24.148, "lon": 120.674})
    client.post("/respond", json={"reply": "我想休息", "lat": 99.0})
    assert captured["pair"] == (24.148, 120.674)


def _stub_judge_rain_upgrades_yawning(monkeypatch, app_module):
    # 2026-10-03必修（判斷端 6）：真正的 judge() 已刪除「哈欠>3秒＋雨／霧／凌晨 → urgent」死規則。
    # 但「背景用真天氣把 normal 升成 urgent，必須成為正式 urgent 狀態」這個機制（I3／N1）仍在程式裡
    # （頻率規則等也會走同一條路），所以這兩個測試改用假 judge 模擬：快速路徑（weather=""）回 normal、
    # 背景拿到下雨天氣才回 urgent，繼續驗證機制本身
    def fake_judge(**kwargs):
        if kwargs.get("detected") and "雨" in (kwargs.get("weather") or ""):
            return "urgent"
        return "normal" if kwargs.get("detected") else "none"

    monkeypatch.setattr(app_module, "judge", fake_judge)


def _pin_judge_hour_to_daytime(monkeypatch, app_module):
    # 2026-10-02修正（時間相依）：judge() 沒傳 hour 時會讀真實時鐘，凌晨／夜間跑測試時
    # yawning 4 秒會直接判 urgent，「快速路徑 normal、背景遇雨才升級」的前提就不成立。
    # 只釘住 hour=12（白天）這一個縫：天氣仍照測試的設定，所以雨天升級照樣會發生
    from brain2.decision import judge as real_judge

    monkeypatch.setattr(app_module, "judge", lambda **kwargs: real_judge(**{**kwargs, "hour": 12}))


def test_background_rain_upgrade_survives_status_poll(client, monkeypatch):
    # 2026-10-02修正（最終審查 I2/I3）：快速路徑（不查天氣）判 normal，背景用駕駛位置
    # 的天氣（下雨）把 yawning 升成 urgent；這個升級必須成為正式的 urgent 狀態，
    # 不能被 /status 的 A-5 降級檢查（_last_raw_priority != urgent 且維持期已過）立刻吃掉
    import brain2.app as app_module

    _stub_ai(monkeypatch, app_module)
    monkeypatch.setattr(app_module, "_weather_for_current_location", lambda: "小雨，氣溫約22度")
    _stub_judge_rain_upgrades_yawning(monkeypatch, app_module)
    # 2026-10-02修正（最終審查 N1）：事件歷史是跨測試共用的檔案/記憶體，yawning 累積太多次
    # 會讓頻率檢查直接判 urgent、快速路徑就不是 normal；固定成不觸發，測試才確定性
    monkeypatch.setattr(app_module, "check_frequency_urgent", lambda signal_type: False)
    # 時鐘固定在維持期尚未設定的時間點，確保吃掉升級的只可能是「沒設維持期」這個漏洞
    monkeypatch.setattr(app_module, "_clock", lambda: 1000.0)

    body = client.post(
        "/detect", json={"signal_type": "yawning", "detected": True, "duration_sec": 4}
    ).get_json()
    assert body["priority"] == "normal"  # 快速路徑沒查天氣
    _wait_for_background_enhancement()

    for _ in range(2):
        status_body = client.get("/status").get_json()
        assert status_body["priority"] == "urgent"
        assert status_body["has_alert"] is True
    assert status_body["weather"] == "小雨，氣溫約22度"


def test_background_uses_driver_location_weather_for_judge_and_greeting(client, monkeypatch):
    # 2026-10-02修正（最終審查 I2）：背景判斷與環境問候要用「駕駛位置的天氣」
    # （_weather_for_current_location），而且只查一次、同一個值寫進 latest_result["weather"]
    import brain2.app as app_module

    _stub_ai(monkeypatch, app_module)
    calls = []

    def fake_weather():
        calls.append(1)
        return "大雨"

    monkeypatch.setattr(app_module, "_weather_for_current_location", fake_weather)
    captured = {}

    def fake_env(weather=None, hour=None):
        captured["weather"] = weather
        return ("外面天候不佳（下雨或起霧），請小心駕駛", True)

    monkeypatch.setattr(app_module, "get_environmental_message", fake_env)
    client.post("/detect", json={"signal_type": "yawning", "detected": False, "duration_sec": 0})
    _wait_for_background_enhancement()
    assert captured["weather"] == "大雨"
    assert len(calls) == 1
    assert client.get("/status").get_json()["weather"] == "大雨"


def test_background_rain_upgrade_is_discarded_after_driver_recovered(client, monkeypatch):
    # 2026-10-02修正（最終審查 N1）：背景還在跑時駕駛已恢復（none），雨天升級的 urgent
    # 結果不能寫進去，否則 /status 永遠降不回來（大腦①只在狀態改變時才重送）
    import threading

    import brain2.app as app_module

    _stub_ai(monkeypatch, app_module)
    monkeypatch.setattr(app_module, "_weather_for_current_location", lambda: "小雨，氣溫約22度")
    # 2026-10-02修正（最終審查 N1）：事件歷史是跨測試共用的檔案/記憶體，yawning 累積太多次
    # 會讓頻率檢查直接判 urgent、快速路徑就不是 normal；固定成不觸發，測試才確定性
    _stub_judge_rain_upgrades_yawning(monkeypatch, app_module)
    monkeypatch.setattr(app_module, "check_frequency_urgent", lambda signal_type: False)
    release = threading.Event()

    def held_cloud(priority, signal_type):
        release.wait(10)  # 卡住背景，等第二次 /detect 先送出去
        return "雲端句子"

    monkeypatch.setattr(app_module, "call_cloud_api", held_cloud)
    first = client.post("/detect", json={"signal_type": "yawning", "detected": True, "duration_sec": 4}).get_json()
    assert first["priority"] == "normal"
    second = client.post("/detect", json={"signal_type": "drowsiness", "detected": False, "duration_sec": 0}).get_json()
    assert second["priority"] == "none"
    release.set()
    _wait_for_background_enhancement()

    for _ in range(2):
        assert client.get("/status").get_json()["priority"] == "none"
    assert app_module._last_raw_priority == "none"


def test_offline_local_result_does_not_overwrite_cloud_cache_entry(client, monkeypatch):
    # 2026-10-02修正（最終審查 N2）：離線現場生成的本地結果不能蓋掉快取裡的 cloud 條目
    import brain2.app as app_module

    _stub_ai(monkeypatch, app_module)
    app_module._message_cache[("urgent", "drowsiness")] = {"message": "雲端快取句", "source": "cloud"}
    app_module._cloud_available = False

    def broken_cloud(priority, signal_type):
        raise ConnectionError("offline")

    monkeypatch.setattr(app_module, "call_cloud_api", broken_cloud)
    monkeypatch.setattr(app_module, "call_ollama", lambda priority, signal_type: "本地固定句")
    client.post("/detect", json={"signal_type": "drowsiness", "detected": True, "duration_sec": 3})
    _wait_for_background_enhancement()
    assert app_module._message_cache[("urgent", "drowsiness")]["source"] == "cloud"
    assert latest_result["source"] == "local"


# ---- 2026-10-02修正（計畫 2 最終審查 C1/C2/I1…）----

def test_prefetch_poi_types_include_toilets():
    import brain2.app as app_module

    assert "toilets" in app_module.PREFETCH_POI_TYPES


def test_answer_open_question_caps_poi_lookup(client, monkeypatch):
    # C1：延伸模式同步查 POI 時不能無上限。2026-10-03 改成統一的 3 秒總上限（_call_with_deadline），
    # 查得太慢就當查不到（poi_context=None），並開斷路器
    import time as _t

    import brain2.app as app_module
    from brain2 import nearby_stops_client as nsc

    monkeypatch.setattr(app_module, "NAV_LOOKUP_TIMEOUT_SECONDS", 0.2)
    monkeypatch.setattr(app_module, "find_nearest_poi", lambda poi_type, **kw: _t.sleep(1) or "太慢")
    seen = {}
    monkeypatch.setattr(
        app_module, "answer_open_question", lambda **kw: seen.update(kw) or {"message": "ok", "source": "local"}
    )
    start = _t.monotonic()
    app_module._answer_open_question("附近有廁所嗎", 24.1, 120.6)
    assert _t.monotonic() - start < 0.8
    assert seen["poi_context"] is None
    assert nsc.breaker_open()


def test_gemini_failure_opens_breaker_for_120s(client, monkeypatch):
    # C2：雲端拋例外後 120 秒內不再問雲端，過了才再試
    import brain2.app as app_module

    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "unclear", "confidence": 0.3})
    monkeypatch.setattr(app_module, "generate_followup_cloud", lambda reply: (_ for _ in ()).throw(ConnectionError()))
    monkeypatch.setattr(app_module, "generate_followup_local", lambda reply: (_ for _ in ()).throw(ConnectionError()))
    now = {"t": 1000.0}
    monkeypatch.setattr(app_module, "_clock", lambda: now["t"])
    calls = []

    def broken_cloud(reply):
        calls.append(reply)
        raise ConnectionError("rate limited")

    monkeypatch.setattr(app_module, "classify_reply_cloud", broken_cloud)
    app_module._cloud_available = True

    client.post("/respond", json={"reply": "嗯…"})
    assert app_module._gemini_skip_until > 0
    assert len(calls) == 1

    def must_not_call_cloud(reply):
        raise AssertionError("斷路器開著不該再打雲端")

    monkeypatch.setattr(app_module, "classify_reply_cloud", must_not_call_cloud)
    client.post("/respond", json={"reply": "嗯…"})

    now["t"] += 121
    monkeypatch.setattr(app_module, "classify_reply_cloud", broken_cloud)
    client.post("/respond", json={"reply": "嗯…"})
    assert len(calls) == 2


def test_connectivity_probe_does_not_reset_gemini_breaker(client):
    import brain2.app as app_module

    app_module._gemini_skip_until = 5000.0
    app_module.probe_connectivity_once(http_probe=lambda: True, ollama_ping=lambda: False)
    assert app_module._gemini_skip_until == 5000.0


# ---------------------------------------------------------------------------
# 2026-10-02新增（導航）：導航提議／換目的地的 /respond 契約。全部 mock，不連網。
# ---------------------------------------------------------------------------
def _nav_records():
    return {
        "convenience": {"name": "全家斗六店", "lat": 23.70, "lon": 120.52, "distance_m": 800,
                        "poi_type": "convenience", "label": "超商"},
        "fuel": {"name": "中油北斗站", "lat": 23.71, "lon": 120.53, "distance_m": 1500,
                 "poi_type": "fuel", "label": "加油站"},
        "toilets": {"name": "公園廁所", "lat": 23.72, "lon": 120.54, "distance_m": 300,
                    "poi_type": "toilets", "label": "廁所"},
    }


def _setup_nav(monkeypatch, intent="need_rest", records=None):
    import brain2.app as app_module

    records = _nav_records() if records is None else records
    calls = []

    def fake_record(poi_type, lat=None, lon=None, **kw):
        calls.append(poi_type)
        return records.get(poi_type)

    monkeypatch.setattr(app_module, "find_nearest_poi_record", fake_record)
    monkeypatch.setattr(app_module, "find_nearest_convenience_store", lambda lat=None, lon=None: "最近的超商是舊字串")
    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": intent, "confidence": 0.9})
    return app_module, calls


def test_respond_need_rest_proposes_nearest_stop_and_keeps_listening(client, monkeypatch):
    _setup_nav(monkeypatch)
    body = client.post("/respond", json={"reply": "我有點累"}).get_json()
    assert "全家斗六店" in body["message"] and "0.8 公里" in body["message"]
    assert body["message"].endswith("要導航過去嗎？")
    assert "最近的超商是" in body["message"]
    assert body["conversation_over"] is False
    assert body["navigation"]["action"] == "propose"
    dest = body["navigation"]["destination"]
    assert dest == {"name": "全家斗六店", "lat": 23.70, "lon": 120.52, "query": None,
                    "distance_m": 800, "poi_type": "convenience"}


def test_respond_propose_then_confirm_starts_navigation(client, monkeypatch):
    app_module, _ = _setup_nav(monkeypatch)
    client.post("/respond", json={"reply": "我有點累"})
    body = client.post("/respond", json={"reply": "好"}).get_json()
    assert body["navigation"]["action"] == "start"
    assert body["navigation"]["destination"]["lat"] == 23.70
    assert body["message"] == "好的，開始導航到全家斗六店。"
    assert body["conversation_over"] is True
    assert app_module._nav_pending is None


def test_respond_propose_then_decline_cancels(client, monkeypatch):
    app_module, _ = _setup_nav(monkeypatch)
    client.post("/respond", json={"reply": "我有點累"})
    body = client.post("/respond", json={"reply": "不用了"}).get_json()
    assert body["navigation"]["action"] == "cancel"
    assert body["message"] == "好的，請注意行車安全。" and body["conversation_over"] is True
    assert app_module._nav_pending is None


def test_respond_propose_change_type_propose_then_start(client, monkeypatch):
    _setup_nav(monkeypatch)
    client.post("/respond", json={"reply": "我有點累"})
    second = client.post("/respond", json={"reply": "換加油站"}).get_json()
    assert second["navigation"]["action"] == "propose" and second["conversation_over"] is False
    assert "要導航到中油北斗站嗎" in second["message"]
    third = client.post("/respond", json={"reply": "可以"}).get_json()
    assert third["navigation"]["action"] == "start"
    assert third["navigation"]["destination"]["name"] == "中油北斗站"
    assert third["conversation_over"] is True


def test_respond_named_destination_start_carries_query(client, monkeypatch):
    _setup_nav(monkeypatch)
    client.post("/respond", json={"reply": "我有點累"})
    second = client.post("/respond", json={"reply": "去台中車站"}).get_json()
    assert second["navigation"]["action"] == "propose"
    assert second["navigation"]["destination"]["query"] == "台中車站"
    assert second["navigation"]["destination"]["lat"] is None
    assert second["message"] == "要導航到『台中車站』嗎？"
    third = client.post("/respond", json={"reply": "好"}).get_json()
    assert third["navigation"]["action"] == "start"
    assert third["navigation"]["destination"]["query"] == "台中車站"
    assert third["navigation"]["destination"]["name"] == "台中車站"


def test_respond_midway_change_without_pending_state(client, monkeypatch):
    # 導航中途（沒在等確認）說「換導航到廁所」→ 視為換點請求，提議後確認
    app_module, _ = _setup_nav(monkeypatch, intent="fine")
    first = client.post("/respond", json={"reply": "換導航到廁所"}).get_json()
    assert first["navigation"]["action"] == "propose"
    assert first["navigation"]["destination"]["name"] == "公園廁所"
    assert first["conversation_over"] is False
    second = client.post("/respond", json={"reply": "好"}).get_json()
    assert second["navigation"]["action"] == "start"


def test_respond_midway_change_works_in_extended_mode(client, monkeypatch):
    app_module, _ = _setup_nav(monkeypatch, intent="fine")
    app_module._conversation_extended = True
    body = client.post("/respond", json={"reply": "改去台中車站"}).get_json()
    assert body["navigation"]["action"] == "propose"
    assert body["navigation"]["destination"]["query"] == "台中車站"


def test_respond_repeated_fatigue_while_proposal_pending_ends_by_starting_navigation_with_alarm(client, monkeypatch):
    # 2026-10-03修正（終審 C-1／fix round 2 C-A）：駕駛連說三次「我好睏」＝已表明要休息、也沒拒絕過。
    # 收尾是「帶他去休息站（start）＋警示音」，絕不 cancel、也絕不唸「請注意行車安全」
    from brain2.navigation import DECLINE_MESSAGE

    app_module, _ = _setup_nav(monkeypatch, intent="need_rest")
    client.post("/respond", json={"reply": "我有點累"})
    r1 = client.post("/respond", json={"reply": "我好睏"}).get_json()
    assert r1["navigation"]["action"] == "propose" and r1["conversation_over"] is False
    r2 = client.post("/respond", json={"reply": "我好睏"}).get_json()
    assert r2["navigation"]["action"] == "propose" and r2["conversation_over"] is False
    r3 = client.post("/respond", json={"reply": "我好睏"}).get_json()
    assert r3["navigation"]["action"] == "start" and r3["navigation"]["destination"]["name"] == "全家斗六店"
    assert r3["message"] != DECLINE_MESSAGE and "全家斗六店" in r3["message"]
    assert r3["alert_sound"] is True and r3["conversation_over"] is True and app_module._nav_pending is None


@pytest.mark.parametrize("text", ["好，我好累", "好啊，我想休息", "可以，我眼睛快閉起來了", "好，快帶我去休息"])
def test_respond_confirm_plus_fatigue_starts_navigation_immediately(client, monkeypatch, text):
    # C-A：「同意＋說累」第一個小句是確認詞 → 立刻開始導航，配警示音
    app_module, _ = _setup_nav(monkeypatch, intent="need_rest")
    client.post("/respond", json={"reply": "我有點累"})
    body = client.post("/respond", json={"reply": text}).get_json()
    assert body["navigation"]["action"] == "start" and body["alert_sound"] is True
    assert body["conversation_over"] is True and "全家斗六店" in body["message"] and "請小心駕駛" in body["message"]


def test_respond_fatigue_replies_do_not_consume_navigation_turns(client, monkeypatch):
    app_module, _ = _setup_nav(monkeypatch, intent="need_rest")
    client.post("/respond", json={"reply": "我有點累"})
    client.post("/respond", json={"reply": "我好睏"})
    assert app_module._nav_turns == 0  # 疲勞句走意圖路徑，不計輪


def test_respond_non_fatigue_unmatched_replies_end_with_safe_fallback_not_decline(client, monkeypatch):
    from brain2.navigation import DECLINE_MESSAGE, SAFE_FALLBACK_MESSAGE

    app_module, _ = _setup_nav(monkeypatch, intent="unclear")
    monkeypatch.setattr(app_module, "generate_followup_cloud", lambda r: "追問")
    monkeypatch.setattr(app_module, "generate_followup_local", lambda r: "追問")
    app_module._nav_pending = {"name": "全家", "lat": 1.0, "lon": 2.0, "query": None, "distance_m": 10, "poi_type": "convenience"}
    app_module._nav_since = __import__("time").monotonic()
    bodies = [client.post("/respond", json={"reply": "等一下"}).get_json() for _ in range(3)]
    assert bodies[2]["message"] == SAFE_FALLBACK_MESSAGE and bodies[2]["message"] != DECLINE_MESSAGE
    assert bodies[2]["alert_sound"] is True and bodies[2]["conversation_over"] is True


def test_respond_waiting_driver_says_fine_releases_nav_state(client, monkeypatch):
    app_module, _ = _setup_nav(monkeypatch)
    client.post("/respond", json={"reply": "我有點累"})
    assert app_module._nav_pending is not None
    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "fine", "confidence": 0.9})
    body = client.post("/respond", json={"reply": "我沒事了"}).get_json()
    assert body["conversation_over"] is True and body["navigation"] is None
    assert app_module._nav_pending is None


def test_respond_nav_state_resets_on_new_urgent_episode(client, monkeypatch):
    app_module, _ = _setup_nav(monkeypatch)
    client.post("/respond", json={"reply": "我有點累"})
    assert app_module._nav_pending is not None
    client.post("/detect", json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4})
    assert app_module._nav_pending is None and app_module._nav_turns == 0


def test_respond_falls_back_to_old_behaviour_when_no_stop_found(client, monkeypatch):
    # 結構化查詢查不到 → 完全是既有行為：一句話結束、navigation 為 null
    app_module, _ = _setup_nav(monkeypatch, records={})
    body = client.post("/respond", json={"reply": "我有點累"}).get_json()
    assert "舊字串" in body["message"]
    assert body["conversation_over"] is True and body["navigation"] is None
    assert app_module._nav_pending is None


def test_respond_falls_back_when_structured_lookup_raises(client, monkeypatch):
    app_module, _ = _setup_nav(monkeypatch)

    def boom(*a, **k):
        raise RuntimeError("net down")

    monkeypatch.setattr(app_module, "find_nearest_poi_record", boom)
    body = client.post("/respond", json={"reply": "我有點累"}).get_json()
    assert body["conversation_over"] is True and body["navigation"] is None


def test_respond_navigation_is_null_for_non_navigation_replies(client, monkeypatch):
    app_module, _ = _setup_nav(monkeypatch, intent="fine")
    assert client.post("/respond", json={"reply": "沒事"}).get_json()["navigation"] is None
    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "unclear", "confidence": 0.0})
    assert client.post("/respond", json={"reply": "嗯嗯嗯嗯"}).get_json()["navigation"] is None


def test_respond_proposal_prefers_rest_area_over_convenience(client, monkeypatch):
    # 2026-10-02新增（導航 fix round 1）：先查休息站，有就用，話術與 poi_type 跟著變
    records = _nav_records()
    records["rest_area"] = {"name": "中山服務區", "lat": 23.9, "lon": 120.6, "distance_m": 4200,
                            "poi_type": "rest_area", "label": "休息站"}
    _setup_nav(monkeypatch, records=records)
    body = client.post("/respond", json={"reply": "我有點累"}).get_json()
    assert "最近的休息站是中山服務區" in body["message"] and "4.2 公里" in body["message"]
    assert body["navigation"]["destination"]["poi_type"] == "rest_area"


def test_respond_proposal_falls_back_to_convenience_without_rest_area(client, monkeypatch):
    _, calls = _setup_nav(monkeypatch)
    body = client.post("/respond", json={"reply": "我有點累"}).get_json()
    assert "最近的超商是全家斗六店" in body["message"]
    assert body["navigation"]["destination"]["poi_type"] == "convenience"
    assert "rest_area" in calls and "convenience" in calls


def test_respond_confirm_at_round_three_still_starts(client, monkeypatch):
    app_module, _ = _setup_nav(monkeypatch)
    client.post("/respond", json={"reply": "我有點累"})
    client.post("/respond", json={"reply": "我好睏"})
    client.post("/respond", json={"reply": "我好睏"})
    body = client.post("/respond", json={"reply": "好"}).get_json()
    assert body["navigation"]["action"] == "start" and body["conversation_over"] is True


def test_respond_bare_change_asks_then_named_proposes(client, monkeypatch):
    app_module, _ = _setup_nav(monkeypatch)
    client.post("/respond", json={"reply": "我有點累"})
    ask = client.post("/respond", json={"reply": "換個目的地"}).get_json()
    assert ask["navigation"] == {"action": "ask_destination", "destination": None}
    assert ask["message"] == "好的，要改去哪裡？" and ask["conversation_over"] is False
    assert app_module._nav_asking is True and app_module._nav_pending is not None
    prop = client.post("/respond", json={"reply": "去台中車站"}).get_json()
    assert prop["navigation"]["action"] == "propose"
    assert prop["navigation"]["destination"]["query"] == "台中車站"
    assert app_module._nav_asking is False


# ---- 2026-10-02新增（導航 fix round 2）
@pytest.mark.parametrize("text", ["我不舒服", "我有點頭暈", "眼睛好痠"])
def test_respond_asking_state_distress_goes_to_intent_path_not_propose(client, monkeypatch, text):
    app_module, _ = _setup_nav(monkeypatch)
    client.post("/respond", json={"reply": "我有點累"})
    client.post("/respond", json={"reply": "換個目的地"})
    assert app_module._nav_asking is True
    body = client.post("/respond", json={"reply": text}).get_json()
    # 症狀句走意圖路徑（本測試 intent=need_rest）：重提原本的休息站，絕不是 query=症狀句
    assert body["intent"] == "need_rest"
    assert body["navigation"]["destination"]["query"] is None
    assert body["navigation"]["destination"]["name"] == "全家斗六店"


def test_respond_decline_lookalike_goes_to_intent_path(client, monkeypatch):
    app_module, _ = _setup_nav(monkeypatch)
    client.post("/respond", json={"reply": "我有點累"})
    # 「不用擔心我有點睏」不是拒絕：不 cancel、不結束對話，走意圖路徑（need_rest）重提原提議
    body = client.post("/respond", json={"reply": "不用擔心我有點睏"}).get_json()
    assert body["navigation"]["action"] == "propose" and body["conversation_over"] is False
    assert body["intent"] == "need_rest"


def test_respond_lookups_not_submitted_for_non_need_rest(client, monkeypatch):
    app_module, calls = _setup_nav(monkeypatch, intent="fine")
    client.post("/respond", json={"reply": "沒事"})
    assert calls == []
    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "question", "confidence": 0.9})
    monkeypatch.setattr(app_module, "answer_open_question_cloud", lambda reply, poi_context=None, env_context=None: "回答")
    app_module._cloud_available = True
    client.post("/respond", json={"reply": "附近有什麼"})
    assert calls == []


def test_respond_slow_structured_lookup_times_out_to_old_ending(client, monkeypatch):
    import time as _t

    app_module, _ = _setup_nav(monkeypatch)
    monkeypatch.setattr(app_module, "NAV_LOOKUP_TIMEOUT_SECONDS", 0.2)

    def slow(poi_type, lat=None, lon=None, **kw):
        _t.sleep(1.5)
        return _nav_records()["convenience"]

    monkeypatch.setattr(app_module, "find_nearest_poi_record", slow)
    start = _t.monotonic()
    body = client.post("/respond", json={"reply": "我有點累"}).get_json()
    assert _t.monotonic() - start < 1.2
    # fix round 2（M-a）：結構化查詢把 3 秒預算用完，連字串版也跳過，直接退回通用的一句話建議
    assert "建議" in body["message"] and body["conversation_over"] is True and body["navigation"] is None


def test_respond_lookups_are_sequential_one_overpass_request_at_a_time(client, monkeypatch):
    # 2026-10-03修正（終審 I-5）：原本並行送 rest_area／convenience 兩個請求（還加字串版共 3 個），
    # 現在依序查：休息站有結果就不查超商；同一時間最多 1 個請求
    import threading
    import time as _t

    records = _nav_records()
    records["rest_area"] = {"name": "服務區", "lat": 1.0, "lon": 2.0, "distance_m": 100, "poi_type": "rest_area", "label": "休息站"}
    app_module, calls = _setup_nav(monkeypatch, records=records)
    active = {"now": 0, "max": 0}
    lock = threading.Lock()

    def tracked(poi_type, lat=None, lon=None, **kw):
        with lock:
            active["now"] += 1
            active["max"] = max(active["max"], active["now"])
        _t.sleep(0.05)
        with lock:
            active["now"] -= 1
        calls.append(poi_type)
        return records.get(poi_type)

    monkeypatch.setattr(app_module, "find_nearest_poi_record", tracked)
    client.post("/respond", json={"reply": "我有點累"})
    assert active["max"] == 1
    assert calls == ["rest_area"]  # 有休息站就不再查超商


def test_respond_expired_proposal_is_dropped_silently(client, monkeypatch):
    import time as _t

    app_module, _ = _setup_nav(monkeypatch)
    client.post("/respond", json={"reply": "我有點累"})
    app_module._nav_since = _t.monotonic() - 1000
    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "fine", "confidence": 0.9})
    body = client.post("/respond", json={"reply": "好"}).get_json()
    assert body["navigation"] is None  # 過期的提議不能被「好」啟動
    assert app_module._nav_pending is None


def test_respond_stale_write_is_discarded_when_state_changed_meanwhile(client, monkeypatch):
    app_module, _ = _setup_nav(monkeypatch)
    client.post("/respond", json={"reply": "我有點累"})

    def lookup_and_reset(poi_type, lat=None, lon=None, **kw):
        with app_module._conversation_lock:  # 模擬計算期間 /detect 重置了狀態
            app_module._nav_reset_locked()
        return _nav_records()["fuel"]

    monkeypatch.setattr(app_module, "find_nearest_poi_record", lookup_and_reset)
    client.post("/respond", json={"reply": "換加油站"})
    assert app_module._nav_pending is None  # 舊結果不該把已重置的狀態寫回去


def test_respond_asking_state_sleep_sentence_goes_to_intent_path(client, monkeypatch):
    app_module, _ = _setup_nav(monkeypatch)
    client.post("/respond", json={"reply": "我有點累"})
    client.post("/respond", json={"reply": "換個目的地"})
    body = client.post("/respond", json={"reply": "我想去睡覺"}).get_json()
    assert body["intent"] == "need_rest" and body["navigation"]["destination"]["query"] is None


# ---- 2026-10-03修正（終審 I-5／駕駛實測 D-1、D-4）
def test_respond_ack_after_need_rest_answers_politely_without_followup(client, monkeypatch):
    # D-1：本 episode 已回過 need_rest，之後單說「好」不是新句子，不送分類、不追問
    app_module, _ = _setup_nav(monkeypatch, records={})  # 查不到休息站 → 舊的一句話結尾
    first = client.post("/respond", json={"reply": "我有點累"}).get_json()
    assert first["conversation_over"] is True
    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: (_ for _ in ()).throw(AssertionError("不該分類")))
    for word in ("好", "嗯好", "知道了", "OK", "了解"):
        body = client.post("/respond", json={"reply": word}).get_json()
        assert body["message"] == "好的，請小心駕駛。"
        assert body["conversation_over"] is True and body["alert_sound"] is False and body["navigation"] is None


def test_respond_ack_after_fine_also_works_but_not_before_any_answer(client, monkeypatch):
    app_module, _ = _setup_nav(monkeypatch, intent="fine")
    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "unclear", "confidence": 0.0})
    monkeypatch.setattr(app_module, "generate_followup_cloud", lambda r: "追問")
    monkeypatch.setattr(app_module, "generate_followup_local", lambda r: "追問")
    # 還沒有任何答覆時，「好」照舊走分類（可能是在答「還好嗎」）
    before = client.post("/respond", json={"reply": "好"}).get_json()
    assert before["message"] != "好的，請小心駕駛。"
    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "fine", "confidence": 0.9})
    client.post("/respond", json={"reply": "沒事，我很好"})
    after = client.post("/respond", json={"reply": "好的"}).get_json()
    assert after["message"] == "好的，請小心駕駛。"


def test_respond_ack_state_resets_on_new_urgent_episode(client, monkeypatch):
    app_module, _ = _setup_nav(monkeypatch, intent="fine")
    client.post("/respond", json={"reply": "沒事"})
    assert app_module._episode_answered is True
    client.post("/detect", json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4})
    assert app_module._episode_answered is False


def test_prefetch_then_nearest_convenience_returns_same_store_without_network(client, monkeypatch):
    # D-4：refresh_context_once 預抓暖了統一快取後，「最近的超商」必須回同一家且不再打網路
    import brain2.app as app_module
    from brain2 import nearby_stops_client as nsc

    stores = [{"lat": 23.6975, "lon": 120.5225, "tags": {"name": "山好超商"}},
              {"lat": 23.9, "lon": 120.9, "tags": {"name": "很遠超商"}}]
    posts = []

    class R:
        def raise_for_status(self):
            pass

        def json(self):
            return {"elements": stores}

    monkeypatch.setattr(nsc.requests, "post", lambda *a, **k: posts.append(1) or R())
    summary = app_module.refresh_context_once(
        weather_fn=lambda **kw: "晴", poi_fn=nsc.find_nearest_poi, ollama_ping=lambda: False
    )
    assert "convenience" in summary["pois"] and "山好超商" in summary["pois"]["convenience"]
    warmed = len(posts)
    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "question", "confidence": 0.9})
    captured = {}

    def fake_answer(reply_text, poi_context=None, cloud_fn=None, local_fn=None):
        captured["ctx"] = poi_context
        return {"message": "好", "source": "local"}

    monkeypatch.setattr(app_module, "answer_open_question", fake_answer)
    client.post("/respond", json={"reply": "最近的超商"})
    assert "山好超商" in captured["ctx"]
    assert len(posts) == warmed  # 沒有再打網路


def test_respond_need_rest_uses_prefetched_cache_without_live_query(client, monkeypatch):
    app_module, _ = _setup_nav(monkeypatch)
    from brain2 import nearby_stops_client as nsc

    # 還原真的 find_nearest_poi_record，並預先暖快取；網路一碰就爆
    monkeypatch.setattr(app_module, "find_nearest_poi_record", nsc.find_nearest_poi_record)
    monkeypatch.setattr(nsc.requests, "post", lambda *a, **k: (_ for _ in ()).throw(AssertionError("不該現場查")))
    for t in ("rest_area", "convenience"):
        nsc._poi_cache.put(("osm", t, 23.697, 120.522),  # 2026-10-05：快取 key 含來源
                           ({"tags": {"name": "快取超商"}, "lat": 23.6975, "lon": 120.5225},) if t == "convenience" else ())
    body = client.post("/respond", json={"reply": "我有點累"}).get_json()
    assert body["navigation"]["destination"]["name"] == "快取超商"


def test_respond_slow_lookup_trips_breaker_and_next_respond_skips_live_query(client, monkeypatch):
    import time as _t

    app_module, _ = _setup_nav(monkeypatch)
    from brain2 import nearby_stops_client as nsc

    monkeypatch.setattr(app_module, "NAV_LOOKUP_TIMEOUT_SECONDS", 0.1)
    monkeypatch.setattr(app_module, "find_nearest_poi_record", lambda *a, **k: _t.sleep(0.6))
    client.post("/respond", json={"reply": "我有點累"})
    assert nsc.breaker_open()


def test_respond_stop_info_fallback_is_also_bounded(client, monkeypatch):
    import time as _t

    app_module, _ = _setup_nav(monkeypatch, records={})
    monkeypatch.setattr(app_module, "NAV_LOOKUP_TIMEOUT_SECONDS", 0.3)
    monkeypatch.setattr(app_module, "find_nearest_convenience_store", lambda lat=None, lon=None: _t.sleep(2) or "太慢")
    start = _t.monotonic()
    body = client.post("/respond", json={"reply": "我有點累"}).get_json()
    assert _t.monotonic() - start < 1.2
    assert body["conversation_over"] is True and "太慢" not in body["message"]


def test_normal_to_urgent_upgrade_while_background_busy_regenerates_urgent_sentence(client, monkeypatch):
    # 2026-10-03修正（駕駛實測 D-6）：normal 的背景工作還在跑時 urgent 升級進來，原本要等「下一次 /detect」
    # 才補跑，大腦①去重不再送 → urgent 永遠停在範本。現在背景工作結束時立刻接力以 urgent 重新生成
    import threading
    import brain2.app as app_module

    gate = threading.Event()
    seen = []

    def cloud(priority, signal_type):
        seen.append(priority)
        if priority == "normal":
            gate.wait(2)  # 讓 normal 的背景工作卡住，urgent 升級才會進來
        return f"雲端句：{priority}"

    monkeypatch.setattr(app_module, "call_cloud_api", cloud)
    client.post("/detect", json={"signal_type": "yawning", "detected": True, "duration_sec": 1})
    client.post("/detect", json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4})  # urgent 升級
    gate.set()
    _wait_for_background_enhancement()  # 注意：之後不再送任何 /detect
    body = client.get("/status").get_json()
    assert body["priority"] == "urgent"
    assert body["message"] == "雲端句：urgent" and body["source"] == "cloud"
    assert body["enhancing"] is False
    assert seen.count("urgent") == 1


def test_template_and_cloud_messages_carry_no_source_tag(client, monkeypatch):
    # D-5b：message 乾淨，不含「(雲端語音)／(本地語音)／(系統提醒)」，來源看 source 欄位
    import brain2.app as app_module

    resp = client.post("/detect", json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4}).get_json()
    for tag in ("(系統提醒)", "(雲端語音)", "(本地語音)"):
        assert tag not in resp["message"]
    assert resp["source"] == "template"


# ---- 2026-10-03 fix round 2
@pytest.mark.parametrize("text", ["我好睏", "眼皮好重快睡著了"])
def test_respond_fatigue_in_extended_mode_exits_extended_and_becomes_need_rest(client, monkeypatch, text):
    app_module, _ = _setup_nav(monkeypatch, intent="question")  # 分類器若被呼叫會說 question（不該被信任）
    app_module._conversation_extended = True
    body = client.post("/respond", json={"reply": text}).get_json()
    assert body["intent"] == "need_rest" and body["intent_source"] == "safety"
    assert app_module._conversation_extended is False
    assert body["navigation"]["action"] == "propose"  # 休息站提議可以進行


def test_respond_fatigue_plus_question_is_need_rest_not_question(client, monkeypatch):
    app_module, _ = _setup_nav(monkeypatch, intent="question")
    body = client.post("/respond", json={"reply": "好累，附近有廁所嗎"}).get_json()
    assert body["intent"] == "need_rest" and body["intent_source"] == "safety"
    assert app_module._conversation_extended is False


def test_respond_plain_question_still_enters_extended_mode(client, monkeypatch):
    app_module, _ = _setup_nav(monkeypatch, intent="question")
    monkeypatch.setattr(app_module, "answer_open_question", lambda **kw: {"message": "ok", "source": "local"})
    body = client.post("/respond", json={"reply": "附近有加油站嗎"}).get_json()
    assert body["intent"] == "question" and app_module._conversation_extended is True


def test_proposal_lookup_survives_rest_area_failure_when_convenience_is_cached(client, monkeypatch):
    # I-C：rest_area 丟例外（斷路器開著）時，已快取的超商仍要被拿來提議
    app_module, _ = _setup_nav(monkeypatch)

    def flaky(poi_type, lat=None, lon=None, **kw):
        if poi_type == "rest_area":
            raise RuntimeError("breaker open")
        return _nav_records()["convenience"]

    monkeypatch.setattr(app_module, "find_nearest_poi_record", flaky)
    body = client.post("/respond", json={"reply": "我有點累"}).get_json()
    assert body["navigation"]["action"] == "propose" and "全家斗六店" in body["message"]


def test_respond_bare_filler_while_pending_reasks_and_keeps_pending(client, monkeypatch):
    app_module, _ = _setup_nav(monkeypatch)
    client.post("/respond", json={"reply": "我有點累"})
    for _ in range(4):  # 不計輪數，連說多次也不會被上限結束
        body = client.post("/respond", json={"reply": "嗯"}).get_json()
        assert body["message"] == "請問要導航到全家斗六店嗎？說好或不要。" and body["conversation_over"] is False
    assert app_module._nav_pending is not None
    assert client.post("/respond", json={"reply": "好啊"}).get_json()["navigation"]["action"] == "start"


def test_respond_eye_soreness_plus_question_is_need_rest(client, monkeypatch):
    app_module, _ = _setup_nav(monkeypatch, intent="question")
    body = client.post("/respond", json={"reply": "眼睛好酸附近有藥局嗎"}).get_json()
    assert body["intent"] == "need_rest" and body["intent_source"] == "safety"


# 2026-10-03修正（稽核）：不適句（DISTRESS 詞）在延伸模式／question 分支也要走 need_rest 安全流程
# 2026-10-03修正（最終體檢 M1）：「胸口好痛」現在是緊急（emergency）不是 need_rest；
# 2026-10-03必修（判斷端 2）：「胸口悶悶的」（胸悶類）也升為緊急，這裡改用「我頭很痛」
_DISTRESS_SENTENCES = ["我不舒服", "頭好暈", "我頭很痛", "眼睛好痠"]


@pytest.mark.parametrize("sentence", _DISTRESS_SENTENCES)
def test_distress_in_extended_mode_routes_to_need_rest(client, monkeypatch, sentence):
    import brain2.app as app_module

    monkeypatch.setattr(app_module, "answer_open_question_cloud", lambda reply, poi_context=None, env_context=None: f"回答：{reply}")
    app_module._conversation_extended = True
    body = client.post("/respond", json={"reply": sentence}).get_json()
    assert body["intent"] == "need_rest"
    assert body["intent_source"] == "safety"
    assert app_module._conversation_extended is False


@pytest.mark.parametrize("sentence", _DISTRESS_SENTENCES)
def test_distress_in_plain_mode_routes_to_need_rest(client, monkeypatch, sentence):
    import brain2.app as app_module

    # 就算分類器誤判成 question，不適句也要被改判 need_rest
    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "question", "confidence": 0.95})
    monkeypatch.setattr(app_module, "answer_open_question_cloud", lambda reply, poi_context=None, env_context=None: f"回答：{reply}")
    body = client.post("/respond", json={"reply": sentence}).get_json()
    assert body["intent"] == "need_rest"
    assert body["intent_source"] == "safety"


def test_plain_question_in_extended_mode_unaffected_by_distress_check(client, monkeypatch):
    import brain2.app as app_module

    monkeypatch.setattr(app_module, "answer_open_question_cloud", lambda reply, poi_context=None, env_context=None: f"回答：{reply}")
    app_module._conversation_extended = True
    body = client.post("/respond", json={"reply": "附近有廁所嗎"}).get_json()
    assert body["intent"] == "question"
    assert body["intent_source"] == "extended"
    assert app_module._conversation_extended is True


# ===========================================================================
# 2026-10-03修正（最終體檢）：M1 緊急／酒駕預規則、M2 互動路徑時間預算、M3 地圖逾時備援、
# M4 事件只算一次、M5 決策 log。全部 mock，不連網、不打真的 AI。
# ===========================================================================
import json as _json
import time as _time


def _forbid_ai(monkeypatch):
    # 緊急／酒駕預規則命中時，不該碰任何分類器、雲端、地圖
    import brain2.app as app_module

    def boom(*a, **k):
        raise AssertionError("緊急預規則命中時不該呼叫 AI／地圖")

    for name in ("classify_reply_racing", "find_nearest_poi_record", "find_nearest_convenience_store", "answer_open_question_cloud"):
        monkeypatch.setattr(app_module, name, boom)


def _state_fresh(app_module):
    pass


def _state_extended(app_module):
    app_module._conversation_extended = True


def _state_waiting_nav(app_module):
    import time as t

    app_module._nav_pending = {"name": "全家", "lat": 1.0, "lon": 2.0, "query": None, "distance_m": 100, "poi_type": "convenience"}
    app_module._nav_since = t.monotonic()


def _state_just_answered(app_module):
    app_module._episode_answered = True


@pytest.mark.parametrize("set_state", [_state_fresh, _state_extended, _state_waiting_nav, _state_just_answered])
@pytest.mark.parametrize(
    "sentence,kind",
    [("幫我叫救護車", "emergency"), ("胸口好痛", "emergency"), ("我剛剛有喝酒", "impaired"), ("我吃了安眠藥", "impaired")],
)
def test_emergency_and_impaired_pre_rule_in_every_state(client, monkeypatch, set_state, sentence, kind):
    import brain2.app as app_module
    from brain2.intent_safety import EMERGENCY_MESSAGE, IMPAIRED_MESSAGE

    set_state(app_module)
    _forbid_ai(monkeypatch)
    body = client.post("/respond", json={"reply": sentence}).get_json()
    assert body["alert_sound"] is True and body["conversation_over"] is True
    assert body["navigation"] is None
    assert body["intent"] == kind and body["intent_source"] == "emergency_rule"
    assert body["message"] == (EMERGENCY_MESSAGE if kind == "emergency" else IMPAIRED_MESSAGE)
    # 狀態被清乾淨：不留延伸模式、不留待確認的導航提議
    assert app_module._conversation_extended is False and app_module._nav_pending is None


def test_negated_drinking_does_not_trigger_pre_rule(client, monkeypatch):
    import brain2.app as app_module

    monkeypatch.setattr(
        app_module, "classify_reply_racing", lambda reply, cloud_fn=None, local_fn=None: {"message": "fine", "source": "local", "confidence": 0.9}
    )
    body = client.post("/respond", json={"reply": "我沒有喝酒，沒事"}).get_json()
    assert body["intent"] == "fine" and body["intent_source"] == "local"


# --------------------------- M2：互動路徑時間預算 ---------------------------
@pytest.fixture
def slow_ai(monkeypatch):
    """所有 AI（雲端分類／追問／開放問答／Ollama）都卡住的情境；結束時放行，免得執行緒拖住測試程序離場。"""
    import brain2.app as app_module

    release = _threading_event()
    calls = {"cloud_classify": 0, "cloud_followup": 0, "local_followup": 0, "answer_cloud": 0, "answer_local": 0}

    def make(name):
        def slow(*a, **k):
            calls[name] += 1
            release.wait(20)
            return "很慢的回答"

        return slow

    monkeypatch.setattr(app_module, "classify_reply_cloud", make("cloud_classify"))
    monkeypatch.setattr(app_module, "generate_followup_cloud", make("cloud_followup"))
    monkeypatch.setattr(app_module, "generate_followup_local", make("local_followup"))
    monkeypatch.setattr(app_module, "answer_open_question_cloud", make("answer_cloud"))
    monkeypatch.setattr(app_module, "answer_open_question_local", make("answer_local"))
    app_module._cloud_available = True
    yield calls
    release.set()


def _threading_event():
    import threading

    return threading.Event()


@pytest.mark.parametrize("reply", ["嗯…", "嗯", "", "好", "呃"])
def test_fillers_never_wait_on_cloud_and_use_fixed_followup(client, slow_ai, reply):
    from brain2.conversation_agent import FOLLOW_UP_MESSAGE

    started = _time.monotonic()
    body = client.post("/respond", json={"reply": reply}).get_json()
    assert _time.monotonic() - started < 1.0
    assert body["intent"] == "unclear" and body["message"] == FOLLOW_UP_MESSAGE
    assert slow_ai["cloud_classify"] == 0 and slow_ai["cloud_followup"] == 0 and slow_ai["local_followup"] == 0


def test_respond_hard_budget_with_all_ai_slow_unclear(client, slow_ai, monkeypatch):
    import brain2.app as app_module
    from brain2.conversation_agent import FOLLOW_UP_MESSAGE

    # 本地分類器不確定（非語助詞規則）→ 會去問雲端分類（卡住）→ 追問（卡住）：總時間仍要 ≤ 4 秒
    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda r: {"intent": "unclear", "confidence": 0.3})
    started = _time.monotonic()
    body = client.post("/respond", json={"reply": "那個…就是…怎麼說呢"}).get_json()
    assert _time.monotonic() - started <= 4.0
    assert body["message"] == FOLLOW_UP_MESSAGE and body["conversation_over"] is False


def test_respond_hard_budget_open_question_all_slow(client, slow_ai, monkeypatch):
    import brain2.app as app_module

    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda r: {"intent": "question", "confidence": 0.95})
    started = _time.monotonic()
    body = client.post("/respond", json={"reply": "前面路況怎麼樣"}).get_json()
    assert _time.monotonic() - started <= 4.0
    assert body["intent"] == "question" and body["message"] == app_module.OFFLINE_ANSWER_MESSAGE


def test_respond_hard_budget_need_rest_with_slow_ai_and_slow_map(client, slow_ai, monkeypatch):
    import brain2.app as app_module

    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda r: {"intent": "unclear", "confidence": 0.3})
    # 雲端分類慢到逾時 → 本地 unclear；這裡直接讓分類結果是 need_rest，測「慢雲端＋慢地圖」疊加不超過預算
    monkeypatch.setattr(
        app_module, "classify_reply_racing",
        lambda reply, cloud_fn=None, local_fn=None: (_time.sleep(2.5) or {"message": "need_rest", "source": "local", "confidence": 0.9}),
    )
    release = _threading_event()
    monkeypatch.setattr(app_module, "find_nearest_poi_record", lambda *a, **k: release.wait(20))
    monkeypatch.setattr(app_module, "find_nearest_convenience_store", lambda *a, **k: release.wait(20))
    try:
        started = _time.monotonic()
        body = client.post("/respond", json={"reply": "我想休息"}).get_json()
        assert _time.monotonic() - started <= 4.0
        assert body["intent"] == "need_rest" and body["conversation_over"] is True  # 通用建議
    finally:
        release.set()


def test_offline_followup_uses_fixed_sentence_without_ollama(client, monkeypatch):
    import brain2.app as app_module
    from brain2.conversation_agent import FOLLOW_UP_MESSAGE

    app_module._cloud_available = False
    called = []
    monkeypatch.setattr(app_module, "generate_followup_local", lambda r: called.append(r) or "Ollama 的追問")
    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda r: {"intent": "unclear", "confidence": 0.3})
    body = client.post("/respond", json={"reply": "那個…就是…怎麼說呢"}).get_json()
    assert body["message"] == FOLLOW_UP_MESSAGE and not called


def test_try_in_order_respects_timeout_and_budget():
    from brain2.responder import _try_in_order

    release = _threading_event()
    try:
        started = _time.monotonic()
        assert _try_in_order([("a", lambda: release.wait(20)), ("b", lambda: release.wait(20))], timeout=0.2, budget=0.3) is None
        assert _time.monotonic() - started < 1.0
        assert _try_in_order([("ok", lambda: "好")], timeout=0.2)["message"] == "好"
    finally:
        release.set()


# --------------------------- M3：地圖逾時後立刻走備援 ---------------------------
def _real_poi_with_seed(monkeypatch, tmp_path):
    import brain2.app as app_module
    from brain2 import nearby_stops_client as nsc

    path = tmp_path / "poi_fallback.json"
    path.write_text(
        _json.dumps({"23.697,120.522": {
            "rest_area": [],
            "convenience": [{"name": "備援萊爾富", "lat": 23.6975, "lon": 120.5225, "type": "convenience"}],
        }}, ensure_ascii=False),
        encoding="utf-8",
    )
    monkeypatch.setattr(nsc, "FALLBACK_PATH", str(path))
    monkeypatch.setattr(app_module, "find_nearest_poi_record", nsc.find_nearest_poi_record)
    monkeypatch.setattr(
        app_module, "classify_reply_racing",
        lambda reply, cloud_fn=None, local_fn=None: {"message": "need_rest", "source": "local", "confidence": 0.9},
    )
    return nsc


def test_slow_mirrors_first_request_gets_fallback_proposal_not_generic(client, monkeypatch, tmp_path, capsys):
    import brain2.app as app_module

    nsc = _real_poi_with_seed(monkeypatch, tmp_path)
    monkeypatch.setattr(app_module, "NAV_LOOKUP_TIMEOUT_SECONDS", 0.4)
    release = _threading_event()

    def slow_then_fail(*a, **k):
        release.wait(20)
        raise ConnectionError("slow mirror")

    monkeypatch.setattr(nsc.requests, "post", slow_then_fail)
    try:
        started = _time.monotonic()
        body = client.post("/respond", json={"reply": "我好累", "lat": 23.6969, "lon": 120.5219}).get_json()
        assert _time.monotonic() - started < 1.5
        assert body["navigation"]["action"] == "propose"
        assert body["navigation"]["destination"]["name"] == "備援萊爾富"
        assert "poi=fallback" in capsys.readouterr().out  # M5：決策 log 看得出是備援
    finally:
        release.set()


def test_html_200_mirror_response_first_request_uses_fallback(client, monkeypatch, tmp_path):
    import requests

    nsc = _real_poi_with_seed(monkeypatch, tmp_path)

    class Html:
        def raise_for_status(self):
            pass

        def json(self):
            raise requests.exceptions.JSONDecodeError("Expecting value", "<html>", 0)

    monkeypatch.setattr(nsc.requests, "post", lambda *a, **k: Html())
    body = client.post("/respond", json={"reply": "我好累", "lat": 23.6969, "lon": 120.5219}).get_json()
    assert body["navigation"]["action"] == "propose"
    assert body["navigation"]["destination"]["name"] == "備援萊爾富"


# --------------------------- M4：事件只算一次 ---------------------------
def test_one_yawn_with_resends_does_not_escalate(client):
    priorities = [
        client.post("/detect", json={"signal_type": "yawning", "detected": True, "duration_sec": d}).get_json()["priority"]
        for d in (0.4, 1.3, 2.2)
    ]
    assert "urgent" not in priorities


def test_three_separate_yawns_escalate_to_urgent(client):
    last = None
    for _ in range(3):
        last = client.post("/detect", json={"signal_type": "yawning", "detected": True, "duration_sec": 1}).get_json()
        client.post("/detect", json={"signal_type": "yawning", "detected": False, "duration_sec": 0})
    assert last["priority"] == "urgent"


def test_long_closed_eyes_counts_one_event(client):
    from brain2.event_history import count_recent_events

    for second in range(1, 26):
        client.post("/detect", json={"signal_type": "drowsiness", "detected": True, "duration_sec": second})
    assert count_recent_events("drowsiness", 60) == 1


# --------------------------- M5：決策 log ---------------------------
def test_respond_prints_one_structured_decision_line(client, monkeypatch, capsys):
    import brain2.app as app_module

    monkeypatch.setattr(
        app_module, "classify_reply_racing",
        lambda reply, cloud_fn=None, local_fn=None: {"message": "fine", "source": "local", "confidence": 0.91},
    )
    capsys.readouterr()
    client.post("/respond", json={"reply": "我沒事"})
    lines = [l for l in capsys.readouterr().out.splitlines() if l.startswith("[respond]")]
    assert len(lines) == 1
    line = lines[0]
    assert "elapsed=" in line and "intent=fine/local" in line and "nav=none" in line and "poi=none" in line


def test_decision_line_records_emergency_hit(client, capsys):
    capsys.readouterr()
    client.post("/respond", json={"reply": "幫我叫救護車"})
    line = [l for l in capsys.readouterr().out.splitlines() if l.startswith("[respond]")][0]
    assert "intent=emergency/emergency_rule" in line and "emergency=emergency:叫救護車" in line


def test_startup_summary_reports_presence_only_never_the_key(monkeypatch):
    import brain2.app as app_module

    monkeypatch.setenv("GEMINI_API_KEY", "SECRET-VALUE-123")
    text = app_module.startup_summary(ollama_up=True)
    assert "gemini_api_key=present" in text and "SECRET-VALUE-123" not in text
    assert "mirrors=" in text and "breaker=" in text and "ollama=up" in text
    monkeypatch.delenv("GEMINI_API_KEY")
    assert "gemini_api_key=MISSING" in app_module.startup_summary(ollama_up=False)


def test_prewarm_prints_summary_line(client, capsys):
    import brain2.app as app_module

    app_module.prewarm_caches(cloud_fn=lambda p, s: "雲端句", env_cloud_fn=lambda m: "環境句")
    out = capsys.readouterr().out
    assert "[prewarm]" in out and "10/10" in out


# ===========================================================================
# 2026-10-03修正（修正輪）：I2 延伸模式語助詞、I3 互動上限不開斷路器／POI 直接唸、Minor（timings、reply 型別）
# ===========================================================================
@pytest.mark.parametrize("reply", ["嗯", "好", "", "呃…"])
def test_extended_mode_fillers_call_no_ai(client, slow_ai, reply):
    import brain2.app as app_module
    from brain2.conversation_agent import FOLLOW_UP_MESSAGE

    app_module._conversation_extended = True
    started = _time.monotonic()
    body = client.post("/respond", json={"reply": reply}).get_json()
    assert _time.monotonic() - started < 1.0
    assert body["conversation_over"] is False
    assert body["message"] in (app_module.ACK_MESSAGE, FOLLOW_UP_MESSAGE)
    assert sum(slow_ai.values()) == 0
    assert app_module._gemini_skip_until == 0.0  # 沒有因此開 Gemini 斷路器


def test_interactive_cap_timeout_does_not_open_gemini_breaker(client, slow_ai, monkeypatch):
    import brain2.app as app_module

    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda r: {"intent": "question", "confidence": 0.95})
    client.post("/respond", json={"reply": "前面路況怎麼樣"})
    assert slow_ai["answer_cloud"] == 1
    assert app_module._gemini_skip_until == 0.0 and app_module._gemini_usable()


def test_real_cloud_exception_still_opens_gemini_breaker(client, monkeypatch):
    import brain2.app as app_module

    app_module._cloud_available = True
    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda r: {"intent": "question", "confidence": 0.95})

    def boom(*a, **k):
        raise ConnectionError("503")

    monkeypatch.setattr(app_module, "answer_open_question_cloud", boom)
    monkeypatch.setattr(app_module, "answer_open_question_local", lambda *a, **k: "本地答")
    client.post("/respond", json={"reply": "前面路況怎麼樣"})
    assert app_module._gemini_skip_until > 0.0


def test_hard_timeout_hook_opens_breaker_only_for_cloud(monkeypatch):
    import brain2.app as app_module
    import brain2.responder as responder_module

    app_module._gemini_skip_until = 0.0
    monkeypatch.setattr(responder_module, "HARD_TIMEOUT_SECONDS", 0.1)
    release = _threading_event()
    try:
        responder_module._try_in_order([("cloud", lambda: release.wait(5))])  # 沒給 timeout → 撐到硬上限
    finally:
        release.set()
    assert app_module._gemini_skip_until > 0.0
    app_module._gemini_skip_until = 0.0


def test_open_question_ai_failure_speaks_poi_line_with_distance(client, slow_ai, monkeypatch, capsys):
    import brain2.app as app_module
    from brain2.nearby_stops_client import _PoiText

    monkeypatch.setattr(app_module, "classify_reply_detailed", lambda r: {"intent": "question", "confidence": 0.95})
    line = _PoiText("最近的廁所是附近公廁，距離約350公尺")
    line.origin = "cache"
    monkeypatch.setattr(app_module, "find_nearest_poi", lambda poi_type, **kw: line)
    capsys.readouterr()
    body = client.post("/respond", json={"reply": "附近有廁所嗎"}).get_json()
    assert body["message"] == "最近的廁所是附近公廁，距離約350公尺。"
    out = [l for l in capsys.readouterr().out.splitlines() if l.startswith("[respond]")][0]
    assert "poi=osm/cache" in out and "t_poi=" in out  # 2026-10-05：poi= 改成「來源/取得方式」 and "t_ai=" in out and "t_classify=" in out


def test_non_string_reply_is_400(client):
    for bad in (123, None, ["嗯"], {"a": 1}):
        assert client.post("/respond", json={"reply": bad}).status_code == 400


# 2026-10-03修正（修正輪 2）：I-b fine 升級、extended OK／好的、公廁唸法
@pytest.mark.parametrize("sentence", ["我只是累", "不用叫救護車我只是累"])
@pytest.mark.parametrize("set_state", [_state_fresh, _state_waiting_nav])
def test_plain_tiredness_upgrades_fine_to_need_rest(client, monkeypatch, sentence, set_state):
    import brain2.app as app_module

    set_state(app_module)
    monkeypatch.setattr(
        app_module, "classify_reply_racing",
        lambda reply, cloud_fn=None, local_fn=None: {"message": "fine", "source": "local", "confidence": 0.99},
    )
    body = client.post("/respond", json={"reply": sentence}).get_json()
    assert body["intent"] == "need_rest" and body["intent_source"] == "safety"


def test_negated_tiredness_stays_fine(client, monkeypatch):
    import brain2.app as app_module

    monkeypatch.setattr(
        app_module, "classify_reply_racing",
        lambda reply, cloud_fn=None, local_fn=None: {"message": "fine", "source": "local", "confidence": 0.99},
    )
    assert client.post("/respond", json={"reply": "我不累，沒事"}).get_json()["intent"] == "fine"


@pytest.mark.parametrize("reply", ["OK", "好的", "ok"])
def test_extended_mode_ok_and_haode_call_no_ai(client, slow_ai, reply):
    import brain2.app as app_module

    app_module._conversation_extended = True
    client.post("/respond", json={"reply": reply})
    assert sum(slow_ai.values()) == 0


# ===========================================================================
# 2026-10-03 必修（判斷端 1–5）回歸測試
# ===========================================================================
def _no_ai_for_respond(monkeypatch, app_module):
    # 預規則（緊急／微睡眠／安靜）命中時一個 AI／分類器都不該被呼叫——呼叫了就代表規則沒擋在前面
    def boom(*args, **kwargs):
        raise AssertionError("預規則命中時不該走到分類器／雲端")

    monkeypatch.setattr(app_module, "classify_reply_racing", boom)
    monkeypatch.setattr(app_module, "classify_reply_detailed", boom)


@pytest.mark.parametrize("reply", ["剛才那段路我沒什麼印象", "我剛剛好像睡著了一下", "我剛剛恍神了", "差點撞到前面的車", "閃神了一下"])
def test_respond_microsleep_is_need_rest_with_alert_sound_and_zero_ai(client, monkeypatch, reply):
    import brain2.app as app_module
    from brain2.intent_safety import MICROSLEEP_MESSAGE

    _no_ai_for_respond(monkeypatch, app_module)
    body = client.post("/respond", json={"reply": reply}).get_json()
    assert body["intent"] == "need_rest"
    assert body["intent_source"] == "microsleep_rule"
    assert body["alert_sound"] is True
    assert body["conversation_over"] is True
    assert body["message"] == MICROSLEEP_MESSAGE
    assert "停車" in body["message"] and "請繼續保持專注" not in body["message"]


def test_respond_microsleep_ends_extended_mode_and_navigation_wait(client, monkeypatch):
    import brain2.app as app_module

    _no_ai_for_respond(monkeypatch, app_module)
    app_module._conversation_extended = True
    app_module._nav_pending = {"name": "全家", "lat": 1.0, "lon": 2.0}
    body = client.post("/respond", json={"reply": "我剛剛睡著了"}).get_json()
    assert body["intent_source"] == "microsleep_rule"
    assert app_module._conversation_extended is False
    assert app_module._nav_pending is None


@pytest.mark.parametrize("reply", ["我沒有睡著", "我沒有恍神", "我剛才沒睡著啦"])
def test_respond_negated_microsleep_does_not_trigger_rule(client, monkeypatch, reply):
    import brain2.app as app_module

    monkeypatch.setattr(app_module, "classify_reply_racing", lambda *a, **k: {"message": "fine", "source": "local", "confidence": 0.9})
    body = client.post("/respond", json={"reply": reply}).get_json()
    assert body["intent_source"] != "microsleep_rule"
    assert body["intent"] == "fine"


@pytest.mark.parametrize("reply", ["你可以閉嘴嗎", "不要再問我了", "別問了", "請安靜一下"])
def test_respond_dismiss_closes_quietly_without_alert_sound(client, monkeypatch, reply):
    import brain2.app as app_module
    from brain2.intent_safety import DISMISS_MESSAGE

    _no_ai_for_respond(monkeypatch, app_module)
    body = client.post("/respond", json={"reply": reply}).get_json()
    assert body["intent_source"] == "dismiss_rule"
    assert body["message"] == DISMISS_MESSAGE
    assert body["alert_sound"] is False
    assert body["conversation_over"] is True


def test_respond_dismiss_with_fatigue_word_keeps_safety_first(client, monkeypatch):
    # 「閉嘴我好睏」：同句含疲勞強詞 → 不當安靜收尾，照休息流程走（安全優先）
    import brain2.app as app_module

    monkeypatch.setattr(app_module, "classify_reply_racing", lambda *a, **k: {"message": "need_rest", "source": "local", "confidence": 0.9})
    body = client.post("/respond", json={"reply": "閉嘴，我好睏"}).get_json()
    assert body["intent_source"] != "dismiss_rule"
    assert body["intent"] == "need_rest"


def test_respond_chest_tightness_is_emergency_with_alert_sound(client, monkeypatch):
    import brain2.app as app_module

    _no_ai_for_respond(monkeypatch, app_module)
    body = client.post("/respond", json={"reply": "我現在胸口有點悶"}).get_json()
    assert body["intent"] == "emergency"
    assert body["alert_sound"] is True
    assert "119" in body["message"]


def test_respond_other_person_drunk_is_not_impaired(client, monkeypatch):
    import brain2.app as app_module

    monkeypatch.setattr(app_module, "classify_reply_racing", lambda *a, **k: {"message": "fine", "source": "local", "confidence": 0.9})
    body = client.post("/respond", json={"reply": "我旁邊的人喝醉了"}).get_json()
    assert body["intent"] != "impaired" and body["intent_source"] != "emergency_rule"
    # 對照：駕駛自己喝 → 照舊 impaired
    mine = client.post("/respond", json={"reply": "我剛剛有喝酒"}).get_json()
    assert mine["intent"] == "impaired" and mine["alert_sound"] is True


# ---- 必修 3：輸入範圍檢查 ----
@pytest.mark.parametrize("payload", [{"lat": 90.1, "lon": 120}, {"lat": -91, "lon": 0}, {"lat": 24, "lon": 180.5}, {"lat": 24, "lon": -181}, {"lat": "nan", "lon": 1}, {"lat": 999, "lon": 999}])
def test_location_out_of_range_is_400_and_not_stored(client, payload):
    import brain2.app as app_module

    assert client.post("/location", json=payload).status_code == 400
    assert app_module._last_location is None


@pytest.mark.parametrize("payload", [{"lat": 90, "lon": 180}, {"lat": -90, "lon": -180}, {"lat": 24.148, "lon": 120.674}])
def test_location_boundary_values_are_accepted(client, payload):
    assert client.post("/location", json=payload).status_code == 200


def test_detect_clamps_fatigue_index_and_confidence(client, monkeypatch):
    import brain2.app as app_module

    _stub_ai(monkeypatch, app_module)
    body = client.post(
        "/detect", json={"signal_type": "yawning", "detected": False, "duration_sec": 0, "fatigue_index": 250, "confidence": 1.7}
    ).get_json()
    assert body["fatigue_index"] == 100 and body["confidence"] == 1.0
    body = client.post(
        "/detect", json={"signal_type": "yawning", "detected": False, "duration_sec": 0, "fatigue_index": -30, "confidence": -0.4}
    ).get_json()
    assert body["fatigue_index"] == 0 and body["confidence"] == 0.0
    _wait_for_background_enhancement()


@pytest.mark.parametrize(
    "extra",
    [{"duration_sec": -1}, {"duration_sec": "abc"}, {"duration_sec": float("nan")}],
)
def test_detect_bad_numbers_are_400_and_do_not_change_state(client, monkeypatch, extra):
    import brain2.app as app_module

    _stub_ai(monkeypatch, app_module)
    payload = {"signal_type": "drowsiness", "detected": True, "duration_sec": 5}
    payload.update(extra)
    response = client.post("/detect", json=payload)
    assert response.status_code == 400
    assert client.get("/status").get_json()["priority"] == "none"  # 壞資料不能觸發警示


def test_detect_numeric_string_duration_is_converted(client, monkeypatch):
    import brain2.app as app_module

    _stub_ai(monkeypatch, app_module)
    body = client.post("/detect", json={"signal_type": "drowsiness", "detected": True, "duration_sec": "3"}).get_json()
    assert body["priority"] == "urgent"
    _wait_for_background_enhancement()


# ---- 必修 4：大腦①斷線時 urgent 不自動降級 ----
def test_status_does_not_downgrade_urgent_when_brain1_stale(client, monkeypatch):
    import brain2.app as app_module

    _stub_ai(monkeypatch, app_module)
    fake_now = {"t": 1000.0}
    monkeypatch.setattr(app_module, "_clock", lambda: fake_now["t"])
    client.post("/detect", json={"signal_type": "drowsiness", "detected": True, "duration_sec": 3})
    client.post("/detect", json={"signal_type": "drowsiness", "detected": False, "duration_sec": 0})
    _wait_for_background_enhancement()
    # 維持期（15 秒）早就過了，但大腦①已經 30 秒沒任何回報 → 不降級
    fake_now["t"] += 30
    body = client.get("/status").get_json()
    assert body["brain1_last_seen_sec"] > app_module.BRAIN1_STALE_SECONDS
    assert body["priority"] == "urgent" and body["has_alert"] is True


def test_stale_brain1_urgent_ends_when_detected_false_arrives(client, monkeypatch):
    import brain2.app as app_module

    _stub_ai(monkeypatch, app_module)
    fake_now = {"t": 1000.0}
    monkeypatch.setattr(app_module, "_clock", lambda: fake_now["t"])
    client.post("/detect", json={"signal_type": "drowsiness", "detected": True, "duration_sec": 3})
    _wait_for_background_enhancement()
    fake_now["t"] += 30
    assert client.get("/status").get_json()["priority"] == "urgent"
    # 大腦①恢復，送來 detected=False → 維持期已過，立刻降級
    body = client.post("/detect", json={"signal_type": "drowsiness", "detected": False, "duration_sec": 0}).get_json()
    assert body["priority"] == "none"
    _wait_for_background_enhancement()
    assert client.get("/status").get_json()["priority"] == "none"


def test_stale_brain1_urgent_ends_when_driver_has_answered(client, monkeypatch):
    import brain2.app as app_module

    _stub_ai(monkeypatch, app_module)
    fake_now = {"t": 1000.0}
    monkeypatch.setattr(app_module, "_clock", lambda: fake_now["t"])
    client.post("/detect", json={"signal_type": "drowsiness", "detected": True, "duration_sec": 3})
    client.post("/detect", json={"signal_type": "drowsiness", "detected": False, "duration_sec": 0})
    _wait_for_background_enhancement()
    fake_now["t"] += 30
    assert client.get("/status").get_json()["priority"] == "urgent"
    # 駕駛回覆本次警示（微睡眠規則會把 _episode_answered 設 True）→ 允許降級
    client.post("/respond", json={"reply": "我剛剛睡著了一下"})
    assert client.get("/status").get_json()["priority"] == "none"


# ---- 必修 5：demo 快速重置 ----
def test_demo_reset_route_does_not_exist_without_demo_mode(client, monkeypatch):
    # 預設（沒設 BRAIN2_DEMO_MODE）：路由根本沒註冊 → 404
    import os

    if os.environ.get("BRAIN2_DEMO_MODE") == "1":
        pytest.skip("目前環境本身就開了 demo 模式")
    assert client.post("/demo/reset").status_code == 404


@pytest.mark.parametrize("value", [None, "0", "", "true"])
def test_register_demo_routes_requires_exactly_one(monkeypatch, value):
    from flask import Flask

    import brain2.app as app_module

    if value is None:
        monkeypatch.delenv("BRAIN2_DEMO_MODE", raising=False)
    else:
        monkeypatch.setenv("BRAIN2_DEMO_MODE", value)
    fresh = Flask("demo_off")
    assert app_module.register_demo_routes(fresh) is False
    assert fresh.test_client().post("/demo/reset").status_code == 404


def test_demo_reset_clears_urgent_episode_conversation_and_history(client, monkeypatch):
    from flask import Flask

    import brain2.app as app_module
    from brain2.event_history import count_recent_events, record_event

    _stub_ai(monkeypatch, app_module)
    monkeypatch.setenv("BRAIN2_DEMO_MODE", "1")
    demo_app = Flask("demo_on")
    assert app_module.register_demo_routes(demo_app) is True

    client.post("/detect", json={"signal_type": "drowsiness", "detected": True, "duration_sec": 3})
    _wait_for_background_enhancement()
    for _ in range(3):
        record_event("yawning")
    app_module._conversation_turn = 2
    app_module._conversation_extended = True
    app_module._episode_answered = True
    app_module._nav_pending = {"name": "全家", "lat": 1.0, "lon": 2.0}
    before = client.get("/status").get_json()
    assert before["priority"] == "urgent"

    response = demo_app.test_client().post("/demo/reset")
    assert response.status_code == 200 and response.get_json()["ok"] is True

    after = client.get("/status").get_json()
    assert after["priority"] == "none" and after["has_alert"] is False
    assert after["message"] == "" and after["signal_type"] == ""
    assert after["episode_id"] > before["episode_id"]  # 加一，不歸零，HMI 才看得到「換場了」
    assert app_module._urgent_hold_until == 0.0
    assert app_module._conversation_turn == 0 and app_module._conversation_extended is False
    assert app_module._episode_answered is False and app_module._nav_pending is None
    assert count_recent_events("yawning", 15 * 60) == 0
    # 重置後新的閉眼馬上又是全新一段 urgent，不會被舊維持期／舊 episode 吃掉
    again = client.post("/detect", json={"signal_type": "drowsiness", "detected": True, "duration_sec": 3}).get_json()
    assert again["priority"] == "urgent" and again["episode_id"] > after["episode_id"]
    _wait_for_background_enhancement()


# ---------------------------------------------------------------------------
# 2026-10-04新增：gauge_ready（儀表「準備好了沒」）
# ---------------------------------------------------------------------------
def _detect_payload(**extra):
    return {"signal_type": "yawning", "detected": False, "duration_sec": 0, **extra}


def test_status_gauge_ready_false_before_any_detect(client):
    assert client.get("/status").get_json()["gauge_ready"] is False


def test_detect_without_gauge_ready_defaults_from_fatigue_index(client):
    # 2026-10-05修正（debug #1）：缺省不再一律 True——有送 fatigue_index（舊版視覺端 ML 路徑）才算就緒，
    # 什麼都沒送就是「未就緒」，車機顯示「計算中」而不是綠色「清醒」
    assert client.post("/detect", json=_detect_payload()).status_code == 200
    assert client.get("/status").get_json()["gauge_ready"] is False
    assert client.post("/detect", json=_detect_payload(fatigue_index=0)).status_code == 200
    assert client.get("/status").get_json()["gauge_ready"] is True


def test_detect_gauge_ready_true_and_false_reflected_in_status(client):
    assert client.post("/detect", json=_detect_payload(gauge_ready=True)).status_code == 200
    assert client.get("/status").get_json()["gauge_ready"] is True
    assert client.post("/detect", json=_detect_payload(gauge_ready=False)).status_code == 200
    assert client.get("/status").get_json()["gauge_ready"] is False
    # 之後的 detect 沒帶 gauge_ready 但有 fatigue_index -> 回到缺省 True
    client.post("/detect", json=_detect_payload(fatigue_index=12))
    assert client.get("/status").get_json()["gauge_ready"] is True


@pytest.mark.parametrize("bad", ["false", "true", 0, 1, None, [], {}, 1.5])
def test_detect_non_boolean_gauge_ready_is_treated_as_not_sent(client, bad):
    # 2026-10-05修正（debug #1）：以前整筆回 400（連安全事件一起丟掉）；現在當「沒送」處理，事件照收。
    # "false"／0／1 這種值絕不能被當成 True：沒有 fatigue_index 時就是未就緒
    client.post("/detect", json=_detect_payload(gauge_ready=True, fatigue_index=5))
    response = client.post("/detect", json=_detect_payload(gauge_ready=bad))
    assert response.status_code == 200
    assert client.get("/status").get_json()["gauge_ready"] is False


def test_demo_reset_sets_gauge_ready_false(client, monkeypatch):
    from flask import Flask

    import brain2.app as app_module

    monkeypatch.setenv("BRAIN2_DEMO_MODE", "1")
    demo_app = Flask("demo_gauge")
    assert app_module.register_demo_routes(demo_app) is True
    client.post("/detect", json=_detect_payload(gauge_ready=True))
    assert client.get("/status").get_json()["gauge_ready"] is True
    assert demo_app.test_client().post("/demo/reset").status_code == 200
    assert client.get("/status").get_json()["gauge_ready"] is False


# 2026-10-05新增（第二輪比較 debug #1）：輔助欄位壞掉不能連累安全事件
@pytest.mark.parametrize(
    "bad_aux",
    [{"gauge_ready": "yes"}, {"gauge_ready": 1}, {"fatigue_index": "abc"}, {"fatigue_index": [1]}, {"confidence": "high"}],
)
def test_detect_bad_aux_field_still_accepts_safety_event(client, monkeypatch, bad_aux):
    import brain2.app as app_module

    monkeypatch.setattr(app_module, "generate_message", lambda **kwargs: {"message": "m", "source": "template"})
    payload = {"signal_type": "drowsiness", "detected": True, "duration_sec": 3.0, **bad_aux}
    response = client.post("/detect", json=payload)
    assert response.status_code == 200
    assert response.get_json()["priority"] == "urgent"
    status = client.get("/status").get_json()
    assert status["gauge_ready"] is False  # 壞的輔助欄位當沒送 → 未就緒，不會顯示綠色「清醒」
    assert status["fatigue_index"] == 0


def test_detect_without_fatigue_index_is_not_gauge_ready(client):
    # 什麼輔助欄位都沒送（最舊的視覺端）→ 儀表顯示「計算中」而不是「清醒」
    assert client.post("/detect", json={"signal_type": "yawning", "detected": False, "duration_sec": 0}).status_code == 200
    assert client.get("/status").get_json()["gauge_ready"] is False
