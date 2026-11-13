# 計畫 1／4：大腦② 契約與地基 實作計畫

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 讓大腦②成為其他三份計畫的地基：拿掉問 Ollama 的升級判斷（A-8）、補齊 `/status` 給 HMI 的欄位（episode_id / signal_type / confidence / fatigue_index / 連線狀態）、修掉 urgent 永不過期（A-5）、新增 `POST /location`、天氣改吃真實座標、開機預熱與每 5 分鐘的情境更新、README 契約更新。

**Architecture:** 不改既有 fast-path／background 結構。新增一條「雲端後台支援層」（開機預熱一次＋每 300 秒情境更新），**只在 `python -m brain2.app` 啟動時由 `start_background_services()` 開啟**；測試呼叫「做一次」的純函式並注入假函式，不開執行緒。所有新全域變數都加進 `tests/test_app.py` 的 `client` fixture 重置清單。

**Tech Stack:** Python 3.13.9、Flask 3.0.3、requests 2.32.3、pytest 8.3.3（`amsc-hackathon-cabin-ai/.venv`）。**本計畫不新增任何套件。**

**Spec:** `docs/superpowers/specs/2026-10-01-hybrid-ai-optimization-design.md`，涵蓋 §1.2、§2.2、§2.3（A-3、A-5、A-8）、§4.2、§5（位置回報）、§6、§8、§12。

## Global Constraints

- 工作目錄：`/Users/garylin/Downloads/amsc-hackathon-cabin-ai`；測試指令：`.venv/bin/python -m pytest tests/ -q`。
- 現有測試基線：137 passed。`tests/test_local_client.py::test_answer_open_question_local_returns_nonempty_string` 與 `tests/test_reply_intent.py::test_reply_indicating_fine_is_classified_as_fine` 會真的打 Ollama，機器忙時逾時失敗，**不算本計畫的失敗**；本計畫的判準是「沒有新的失敗、新測試全綠」。
- **絕不自行 commit**：每個任務最後一步是「向負責人確認後才 commit」。commit 訊息結尾固定加：
  ```
  Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01PxHmZhmhgKpjuSHwnS6vFw
  ```
- 刪檔一律 `trash`，不用 `rm`。
- 新增的程式碼註解用繁體中文，寫「為什麼」，並標「2026-10-01新增（設計文件§x）」。
- `/detect` 既有三欄位語意不變；新欄位缺省 0。
- 雲端呼叫頻率：預熱只在啟動跑一次；週期更新固定 `REFRESH_INTERVAL_SECONDS = 300`，不得縮短。

## 檔案結構

| 動作 | 檔案 | 責任 |
|---|---|---|
| 修改 | `brain2/app.py` | 路由、全域狀態、背景服務（本計畫主要戰場） |
| 修改 | `brain2/weather_client.py` | `get_weather_context` 接受 `lat`/`lon` |
| 修改 | `tests/test_app.py` | fixture 重置清單、A-8 的三處調整、新路由/欄位測試 |
| 新增 | `tests/test_weather_client_location.py` | 天氣座標參數測試 |
| 新增 | `tests/test_background_services.py` | 預熱與情境更新的純函式測試 |
| 修改 | `README.md` | `/status`、`/respond` 欄位與 `/location` 契約 |

任務順序有依賴：T1（A-8）先做，否則後面測 normal 等級的新測試都會在背景真的打 Ollama。T3 定義的 `_clock` 被 T4、T6 使用；T6 定義的 `_note_cloud_result` 被 T7 使用。

---

### Task 1: A-8 — 移除問 Ollama 的升級判斷

**Files:**
- Modify: `brain2/app.py:18`（import）、`brain2/app.py:213-214`（呼叫）
- Modify: `tests/test_app.py:118-147`、`tests/test_app.py:512-520`、`tests/test_app.py:650-675`

**Interfaces:**
- Consumes: 無
- Produces: 背景加值不再呼叫 `decide_escalation`；`brain2/local_agent.py` 與 `tests/test_local_agent.py` 保留不動（模組仍可獨立測試，只是 app 不再用）

- [ ] **Step 1: 先跑現有測試建立基線**

Run: `.venv/bin/python -m pytest tests/test_app.py -q 2>&1 | tail -3`
Expected: 全部通過（或只有已知兩個順序相依的 flaky 測試失敗，記下它們的名字）

- [ ] **Step 2: 刪除會失效的測試 `test_detect_uses_local_agent_to_adjust_priority`**

用 Edit 刪掉 `tests/test_app.py` 這整段（第 650–675 行，含後面一個空行）：

```python
def test_detect_uses_local_agent_to_adjust_priority(client, monkeypatch):
    # 把 decide_escalation 換成一個固定回傳 "urgent" 的假函式，
    # 這樣可以確定性地驗證背景加值真的有呼叫它、也真的採用它的判斷結果，
    # 不用依賴 AI 當下實際會不會判斷要升級（那是不可控的）。
    # 2026-09-23 起 decide_escalation 是在背景執行緒才被呼叫，
    # 所以這裡要看 /status（背景跑完後），不是看 /detect 自己的立即回應
    import brain2.app as app_module

    def fake_decide_escalation(priority, signal_type, duration_sec):
        return "urgent"

    monkeypatch.setattr(app_module, "decide_escalation", fake_decide_escalation)

    # 打哈欠本身規則上一律是 normal，如果最終結果變成 urgent，
    # 就證明是 Local Agent（這裡是假的那個）把它從 normal 升級上去的
    detect_response = client.post(
        "/detect",
        json={"signal_type": "yawning", "detected": True, "duration_sec": 30},
    )
    assert detect_response.status_code == 200

    _wait_for_background_enhancement()

    body = client.get("/status").get_json()
    assert body["priority"] == "urgent"


```

- [ ] **Step 3: 把「讓背景變慢」的測試改成用慢的雲端假函式**

在 `tests/test_app.py` 的 `test_status_shows_enhancing_flag_while_background_runs` 裡，把

```python
    def slow_escalation(priority, signal_type, duration_sec):
        # 讓背景執行緒卡在這裡一下，確保我們在它跑完之前就能檢查到 enhancing=True
        time.sleep(0.5)
        return priority

    monkeypatch.setattr(app_module, "decide_escalation", slow_escalation)
```

換成

```python
    def slow_cloud(priority, signal_type):
        # 2026-10-01改：原本靠 decide_escalation 讓背景變慢，A-8 把它拿掉了，
        # 改讓雲端生成這一步卡一下，效果相同——背景執行緒還沒跑完就能查到 enhancing=True
        time.sleep(0.5)
        return "雲端句子"

    monkeypatch.setattr(app_module, "call_cloud_api", slow_cloud)
```

- [ ] **Step 4: 拿掉另一處已無意義的 monkeypatch**

在 `test_detect_starts_new_background_job_when_priority_transitions_between_alerts` 裡刪掉這段（第 513–520 行）：

```python
    # 2026-09-29新增：decide_escalation不mock的話會真的打一次本地Ollama，
    # 有機率把yawning從normal判斷升級成urgent，這樣兩次偵測的priority
    # 都會是urgent，加上現在有防手震（連續兩次才算真的換episode），
    # 會讓這支測試本來要驗證的「等級真的轉折」情境被誤判成同一段episode，
    # 沒有真的觸發第二次背景加值。固定回傳原本的priority，排除這個變數
    monkeypatch.setattr(
        app_module, "decide_escalation", lambda priority, signal_type, duration_sec: priority
    )
```

- [ ] **Step 5: 跑測試，預期因為 app 還有 decide_escalation 而全綠（確認測試修改本身沒錯）**

Run: `.venv/bin/python -m pytest tests/test_app.py -q 2>&1 | tail -3`
Expected: PASS（測試數比 Step 1 少 1）

- [ ] **Step 6: 移除 app.py 的呼叫與 import**

`brain2/app.py` 第 18 行整行刪除：
```python
from brain2.local_agent import decide_escalation
```

`brain2/app.py` 第 213–214 行
```python
    # Local Agent 有機會把 normal 升級成 urgent
    priority = decide_escalation(priority=priority, signal_type=signal_type, duration_sec=duration_sec)
```
換成
```python
    # 2026-10-01移除（設計文件A-8）：原本這裡會再問本地Ollama一次「要不要從normal
    # 升級成urgent」，一次要等好幾秒到20秒、而且判斷不穩定。依藍圖§1.1，急迫程度
    # 完全由上面的規則（judge＋頻率檢查）決定；之後若要用大腦①的confidence加嚴，
    # 在judge裡加規則，不再問LLM
```

- [ ] **Step 7: 跑測試確認全綠**

Run: `.venv/bin/python -m pytest tests/test_app.py -q 2>&1 | tail -3`
Expected: PASS；`grep -n "decide_escalation" brain2/app.py tests/test_app.py` 應無任何結果

- [ ] **Step 8: 向負責人確認後 commit**

```bash
git add brain2/app.py tests/test_app.py
# 負責人同意後：
git commit -m "$(cat <<'EOF'
refactor(brain2): drop Ollama-based escalation second opinion (A-8)

急迫程度完全由規則決定；移除背景加值裡對 decide_escalation 的呼叫，
連帶調整三處依賴它的測試。

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01PxHmZhmhgKpjuSHwnS6vFw
EOF
)"
```

---

### Task 2: `/status` 新欄位 episode_id / signal_type / confidence / fatigue_index（A-3、§2.2）

**Files:**
- Modify: `brain2/app.py:56-73`（`latest_result` 預設）、`:340-342`（讀新欄位）、`:477-484`（`update_fields`）
- Modify: `tests/test_app.py:51-63`（fixture 重置）、新增測試與共用 stub

**Interfaces:**
- Consumes: 無
- Produces: `/status` 多四個欄位；`/detect` 接受選填 `confidence: float`、`fatigue_index: int`

- [ ] **Step 1: 在 tests/test_app.py 加共用的 AI stub（放在 `_wait_for_background_enhancement` 定義之後）**

```python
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
```

- [ ] **Step 2: 寫三個失敗測試（加在 tests/test_app.py 最後）**

```python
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
```

- [ ] **Step 3: 跑測試確認失敗**

Run: `.venv/bin/python -m pytest tests/test_app.py -q -k "confidence or episode_id or defaults_to_zero" 2>&1 | tail -5`
Expected: FAIL，`KeyError: 'confidence'`／`'episode_id'`

- [ ] **Step 4: 實作——latest_result 預設值**

`brain2/app.py` 在 `"time_period": "",` 之後（第 72 行後、`}` 之前）加：

```python
    # 2026-10-01新增（設計文件§2.2、A-3、§8）：給HMI用的四個新欄位。
    # episode_id：每開始一段新的警示episode就+1（＝_alert_episode_version），HMI用
    # 「這個數字變了」當作「要唸警示、要問還好嗎」的唯一觸發條件——只看priority會
    # 漏掉「等級沒變但事件換了」（閉眼urgent→分心urgent）。signal_type：目前這段
    # episode是哪種訊號，HMI顯示用，沒有警示時是空字串。confidence/fatigue_index：
    # 大腦①的模型信心與疲勞指數，大腦②只原樣轉傳；舊版大腦①不帶就是0
    "episode_id": 0,
    "signal_type": "",
    "confidence": 0.0,
    "fatigue_index": 0,
```

- [ ] **Step 5: 實作——detect() 讀新欄位**

`brain2/app.py` 在 `duration_sec = data["duration_sec"]`（第 342 行）之後加：

```python
    # 2026-10-01新增（§2.2）：新欄位缺省0，向後相容還沒升級的大腦①；用 or 0 處理 null
    confidence = float(data.get("confidence", 0.0) or 0.0)
    fatigue_index = int(data.get("fatigue_index", 0) or 0)
```

- [ ] **Step 6: 實作——update_fields 加四個欄位**

`brain2/app.py` 第 477–484 行

```python
        update_fields = {
            "has_alert": fast_priority != "none",
            "priority": fast_priority,
            # 這裡直接反映當下的忙碌狀態：不管是哪一條背景路線、這次新啟動的、
            # 還是上一輪還沒跑完就沿用的，只要任一條還在跑，代表現在看到的
            # 這份結果之後還會被背景加值蓋過去，還不是最終版本
            "enhancing": _background_busy or _environmental_busy,
        }
```

換成

```python
        update_fields = {
            "has_alert": fast_priority != "none",
            "priority": fast_priority,
            # 這裡直接反映當下的忙碌狀態：不管是哪一條背景路線、這次新啟動的、
            # 還是上一輪還沒跑完就沿用的，只要任一條還在跑，代表現在看到的
            # 這份結果之後還會被背景加值蓋過去，還不是最終版本
            "enhancing": _background_busy or _environmental_busy,
            # 2026-10-01新增（A-3、§2.2）：episode編號永遠帶著（沒變就代表同一段）；
            # 有警示時才給訊號類型，降回none就清空；信心與疲勞指數每次原樣轉傳
            "episode_id": _alert_episode_version,
            "signal_type": _current_alert_signal_type if fast_priority != "none" else "",
            "confidence": confidence,
            "fatigue_index": fatigue_index,
        }
```

- [ ] **Step 7: 實作——fixture 重置加四個鍵**

`tests/test_app.py` 第 51–63 行的 `latest_result.update({...})` 裡，在 `"time_period": "",` 後加：

```python
            # 2026-10-01新增：四個新欄位也要重置
            "episode_id": 0,
            "signal_type": "",
            "confidence": 0.0,
            "fatigue_index": 0,
```

- [ ] **Step 8: 跑測試確認通過**

Run: `.venv/bin/python -m pytest tests/test_app.py -q 2>&1 | tail -3`
Expected: PASS

- [ ] **Step 9: 向負責人確認後 commit**

```bash
git add brain2/app.py tests/test_app.py
git commit -m "$(cat <<'EOF'
feat(brain2): expose episode_id/signal_type and forward confidence/fatigue_index in /status

HMI 以 episode_id 變化作為新事件的唯一觸發條件；大腦①的模型輸出原樣轉傳。

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01PxHmZhmhgKpjuSHwnS6vFw
EOF
)"
```

---

### Task 3: A-5 — `/status` 自己檢查 urgent 維持期過期

**Files:**
- Modify: `brain2/app.py:102-103`（加 `_clock`、`_last_raw_priority`）、`:327-330`（global 宣告）、`:357-358`（用 `_clock`）、`:639-645`（status）
- Modify: `tests/test_app.py` fixture 與新測試

**Interfaces:**
- Produces: 模組變數 `_clock`（可被測試 monkeypatch 的時鐘）、`_last_raw_priority`；T4、T6 會用 `_clock`

- [ ] **Step 1: 寫失敗測試（加在 tests/test_app.py 最後）**

```python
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
    body = client.get("/status").get_json()
    assert body["priority"] == "none"
    assert body["has_alert"] is False
    assert body["signal_type"] == ""
    assert body["message"] == ""
```

- [ ] **Step 2: 跑測試確認失敗**

Run: `.venv/bin/python -m pytest tests/test_app.py -q -k expires_urgent_hold 2>&1 | tail -5`
Expected: FAIL（`AttributeError: _clock` 或最後斷言 `urgent != none`）

- [ ] **Step 3: 實作——可注入時鐘與最近一次即時判斷**

`brain2/app.py` 第 102–103 行

```python
URGENT_HOLD_SECONDS = 15
_urgent_hold_until = 0.0
```

換成

```python
URGENT_HOLD_SECONDS = 15
_urgent_hold_until = 0.0

# 2026-10-01新增（設計文件A-5）：可注入的時鐘。測試要驗證「15秒維持期過了」，
# 不能真的sleep 15秒，所以把time.monotonic包成模組變數讓測試monkeypatch
_clock = time.monotonic

# 2026-10-01新增（A-5）：記住最近一次/detect「不打折扣」的即時判斷。實測確認：
# 維持期過期原本只在/detect裡檢查，但大腦①同狀態會被去重不再送，駕駛恢復後
# 畫面會永遠卡在urgent。/status要能自己判斷「維持期過了、該降到哪一級」
_last_raw_priority = "none"
```

- [ ] **Step 4: 實作——detect() 的 global 宣告與時鐘**

`brain2/app.py` 第 327–330 行

```python
    global _result_version, _alert_episode_version, _urgent_hold_until, _current_alert_signal_type
    global _background_busy, _environmental_busy, _conversation_turn, _conversation_extended
    global _pending_signal_type, _pending_signal_count
    global _alert_needs_background, _pending_background_args
```

換成

```python
    global _result_version, _alert_episode_version, _urgent_hold_until, _current_alert_signal_type
    global _background_busy, _environmental_busy, _conversation_turn, _conversation_extended
    global _pending_signal_type, _pending_signal_count
    global _alert_needs_background, _pending_background_args
    global _last_raw_priority
```

第 357–358 行

```python
    with _result_lock:
        now = time.monotonic()
```

換成

```python
    with _result_lock:
        now = _clock()
        # 2026-10-01新增（A-5）：給/status的過期檢查用，知道維持期過了要降到哪一級
        _last_raw_priority = raw_priority
```

- [ ] **Step 5: 實作——status() 過期檢查**

`brain2/app.py` 第 639–645 行

```python
@app.route("/status", methods=["GET"])
def status():
    # 元件④：單純把目前存著的最新結果讀出來回傳。
    # 加鎖是因為背景執行緒可能同時在寫入 latest_result，
    # 沒有鎖的話，讀到「寫到一半」的資料在理論上是可能發生的
    with _result_lock:
        return jsonify(dict(latest_result))
```

換成

```python
@app.route("/status", methods=["GET"])
def status():
    # 元件④：把目前存著的最新結果讀出來回傳。加鎖是因為背景執行緒可能同時在寫。
    with _result_lock:
        # 2026-10-01新增（A-5）：維持期過期檢查在這裡也做一份。原本只在/detect裡
        # 檢查，但大腦①只在「狀態改變」時才送/detect，駕駛恢復後若沒新事件，
        # urgent永遠不會過期（已實測確認）。每次HMI輪詢時自己檢查：維持期已過、
        # 且最近一次即時判斷不是urgent，就降回那一級，文字換成該等級的範本
        if (
            latest_result["priority"] == "urgent"
            and _last_raw_priority != "urgent"
            and _clock() >= _urgent_hold_until
        ):
            downgraded = template_message(_last_raw_priority, latest_result["signal_type"])
            latest_result.update(
                {
                    "priority": _last_raw_priority,
                    "has_alert": _last_raw_priority != "none",
                    "message": downgraded["message"],
                    "source": downgraded["source"],
                    "reference": "",
                    "signal_type": latest_result["signal_type"] if _last_raw_priority != "none" else "",
                }
            )
        return jsonify(dict(latest_result))
```

- [ ] **Step 6: 實作——fixture 重置**

`tests/test_app.py` 在 `app_module._urgent_hold_until = 0.0`（第 33 行）之後加：

```python
    # 2026-10-01新增：最近一次即時判斷也要歸零，不然上一個測試的urgent會讓
    # 這個測試的/status誤以為「還不該降級」
    app_module._last_raw_priority = "none"
```

- [ ] **Step 7: 跑測試確認通過**

Run: `.venv/bin/python -m pytest tests/test_app.py -q 2>&1 | tail -3`
Expected: PASS

- [ ] **Step 8: 向負責人確認後 commit**

```bash
git add brain2/app.py tests/test_app.py
git commit -m "$(cat <<'EOF'
fix(brain2): expire urgent hold from /status without waiting for a new /detect (A-5)

實測確認駕駛恢復後若無新事件，urgent 永不過期；改為 HMI 輪詢時自行檢查。

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01PxHmZhmhgKpjuSHwnS6vFw
EOF
)"
```

---

### Task 4: `POST /location`（§5）

**Files:**
- Modify: `brain2/app.py:141`（加 `_last_location`）、`:545-546`（respond 退回最後位置）、新增路由
- Modify: `tests/test_app.py` fixture 與新測試

**Interfaces:**
- Consumes: T3 的 `_clock`
- Produces: `_last_location: dict | None`（`{"lat","lon","at"}`）；T5 的 `_weather_for_current_location()`、T7 的 `refresh_context_once()` 讀它

- [ ] **Step 1: 寫失敗測試**

```python
def test_location_endpoint_stores_last_position(client):
    # 設計文件§5：HMI每10秒回報位置，大腦②存最後一筆
    import brain2.app as app_module

    resp = client.post("/location", json={"lat": 24.148, "lon": 120.674})
    assert resp.status_code == 200
    assert resp.get_json() == {"ok": True}
    assert app_module._last_location["lat"] == 24.148
    assert app_module._last_location["lon"] == 120.674


def test_location_endpoint_rejects_non_numeric(client):
    assert client.post("/location", json={"lat": "x", "lon": 1}).status_code == 400
    assert client.post("/location", json={"lon": 1}).status_code == 400


def test_respond_falls_back_to_last_reported_location(client, monkeypatch):
    # /respond 沒夾帶座標時，要用HMI最近一次回報的位置查地點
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
```

- [ ] **Step 2: 跑測試確認失敗**

Run: `.venv/bin/python -m pytest tests/test_app.py -q -k location 2>&1 | tail -5`
Expected: FAIL（404 / AttributeError）

- [ ] **Step 3: 實作——全域變數**

`brain2/app.py` 在 `_environmental_message_cache: dict[str, dict] = {}`（第 141 行）之後加：

```python

# 2026-10-01新增（設計文件§5）：HMI每10秒回報一次駕駛目前位置。之後天氣查詢、
# 週期性POI預抓、以及/respond沒夾帶座標時，都用這個最後位置；從沒收到過就是None，
# 下游各自退回寫死的預設座標（維持舊行為）
_last_location: dict | None = None
```

- [ ] **Step 4: 實作——路由（放在 `@app.route("/status")` 之前）**

```python
@app.route("/location", methods=["POST"])
def location():
    # 2026-10-01新增（§5）：只做兩件事——驗證是數字、存起來。不回任何AI內容
    global _last_location
    data = request.get_json(silent=True) or {}
    try:
        lat = float(data["lat"])
        lon = float(data["lon"])
    except (KeyError, TypeError, ValueError):
        return jsonify({"error": "lat and lon must be numbers"}), 400
    with _result_lock:
        _last_location = {"lat": lat, "lon": lon, "at": _clock()}
    return jsonify({"ok": True})
```

- [ ] **Step 5: 實作——respond() 退回最後位置**

`brain2/app.py` 第 545–546 行

```python
    lat = data.get("lat")
    lon = data.get("lon")
```

換成

```python
    lat = data.get("lat")
    lon = data.get("lon")
    # 2026-10-01新增（§5）：這次對話沒夾帶座標時，退回HMI最近一次透過/location
    # 回報的位置；兩者都沒有才會由下游退回寫死座標
    if lat is None or lon is None:
        with _result_lock:
            last = _last_location
        if last is not None:
            lat, lon = last["lat"], last["lon"]
```

- [ ] **Step 6: 實作——fixture 重置**

`tests/test_app.py` 在 `app_module._last_raw_priority = "none"` 之後加：

```python
    app_module._last_location = None
```

- [ ] **Step 7: 跑測試確認通過**

Run: `.venv/bin/python -m pytest tests/test_app.py -q 2>&1 | tail -3`
Expected: PASS

- [ ] **Step 8: 向負責人確認後 commit**

```bash
git add brain2/app.py tests/test_app.py
git commit -m "$(cat <<'EOF'
feat(brain2): add POST /location and fall back to last reported position in /respond

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01PxHmZhmhgKpjuSHwnS6vFw
EOF
)"
```

---

### Task 5: 天氣改吃真實座標（§6）

**Files:**
- Modify: `brain2/weather_client.py:30-40`
- Modify: `brain2/app.py:243-247`、`:303-307`（改用 helper）
- Create: `tests/test_weather_client_location.py`

**Interfaces:**
- Consumes: T4 的 `_last_location`
- Produces: `get_weather_context(timeout=3, lat=None, lon=None)`；app 內 `_weather_for_current_location()`

- [ ] **Step 1: 寫失敗測試 `tests/test_weather_client_location.py`**

```python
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
```

- [ ] **Step 2: 跑測試確認失敗**

Run: `.venv/bin/python -m pytest tests/test_weather_client_location.py -q 2>&1 | tail -5`
Expected: FAIL，`TypeError: ... unexpected keyword argument 'lat'`

- [ ] **Step 3: 實作——weather_client**

`brain2/weather_client.py` 第 30–40 行

```python
def get_weather_context(timeout: int = 3) -> str:
    # Open-Meteo 不用金鑰、不用登入，直接打這個網址、帶座標跟想要的欄位就好
    response = requests.get(
        "https://api.open-meteo.com/v1/forecast",
        params={
            "latitude": LATITUDE,
            "longitude": LONGITUDE,
            "current": "temperature_2m,weather_code",
        },
        timeout=timeout,
    )
```

換成

```python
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
```

- [ ] **Step 4: 實作——app 的 helper 與兩處呼叫**

`brain2/app.py` 在 `def _enhance_alert_in_background(` 定義之前加：

```python
def _weather_for_current_location() -> str:
    # 2026-10-01新增（§6）：有HMI回報的位置就查那裡的天氣；沒有就不帶參數呼叫
    # （維持舊行為，也讓既有測試裡不收參數的假函式照樣能用）
    with _result_lock:
        last = _last_location
    if last is None:
        return get_weather_context()
    return get_weather_context(lat=last["lat"], lon=last["lon"])


```

然後把 `brain2/app.py` 第 244 行與第 304 行的 `weather = get_weather_context()` 都換成 `weather = _weather_for_current_location()`（兩處都在 `try:` 裡，其餘不動）。

- [ ] **Step 5: 跑全部測試確認通過**

Run: `.venv/bin/python -m pytest tests/test_weather_client_location.py tests/test_app.py -q 2>&1 | tail -3`
Expected: PASS（既有三處 `lambda: "..."` 的天氣假函式因為 `_last_location` 為 None 而仍以零參數被呼叫）

- [ ] **Step 6: 向負責人確認後 commit**

```bash
git add brain2/weather_client.py brain2/app.py tests/test_weather_client_location.py
git commit -m "$(cat <<'EOF'
feat(brain2): query weather at the driver's last reported location

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01PxHmZhmhgKpjuSHwnS6vFw
EOF
)"
```

---

### Task 6: 連線狀態欄位（§4.2）

**Files:**
- Modify: `brain2/app.py`（全域、detect、背景加值、status）
- Modify: `tests/test_app.py` fixture 與新測試

**Interfaces:**
- Consumes: T3 的 `_clock`
- Produces: `_note_cloud_result(ok: bool)`（T7 用）；`/status` 多 `cloud_available`、`local_llm_available`、`brain1_last_seen_sec`、`last_cloud_check_at`

- [ ] **Step 1: 寫失敗測試**

```python
def test_status_reports_connection_fields_with_defaults(client):
    # 設計文件§4.2：HMI連線面板需要的四個欄位，一開始都是「未知/未連」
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
    # 事件後加值真的拿到雲端結果，就代表雲端現在連得到
    import brain2.app as app_module

    _stub_ai(monkeypatch, app_module)
    client.post("/detect", json={"signal_type": "drowsiness", "detected": True, "duration_sec": 3})
    _wait_for_background_enhancement()
    body = client.get("/status").get_json()
    assert body["cloud_available"] is True
    assert body["last_cloud_check_at"] != ""
```

- [ ] **Step 2: 跑測試確認失敗**

Run: `.venv/bin/python -m pytest tests/test_app.py -q -k "connection_fields or last_seen or cloud_available" 2>&1 | tail -5`
Expected: FAIL（KeyError）

- [ ] **Step 3: 實作——全域變數與 helper**

`brain2/app.py` 在 `_last_location: dict | None = None` 之後加：

```python

# 2026-10-01新增（設計文件§4）：給HMI連線面板用的狀態。cloud_available由週期性
# 情境更新（打Open-Meteo成功/失敗）與事件後加值（雲端真的生成成功）更新；
# local_llm_available由週期更新ping Ollama決定；_last_detect_at記最近一次
# /detect的時間，/status換算成「大腦①幾秒前還活著」
_cloud_available = False
_local_llm_available = False
_last_detect_at: float | None = None
_last_cloud_check_at = ""


def _note_cloud_result(ok: bool) -> None:
    # 統一入口：任何地方確認了「雲端現在連得到/連不到」都從這裡更新，順便記時間
    global _cloud_available, _last_cloud_check_at
    with _result_lock:
        _cloud_available = ok
        _last_cloud_check_at = datetime.now().isoformat(timespec="seconds")
```

- [ ] **Step 4: 實作——detect() 記最後時間**

`brain2/app.py` detect() 的 global 宣告再加一行 `global _last_detect_at`（接在 `global _last_raw_priority` 之後）；並把

```python
        now = _clock()
        # 2026-10-01新增（A-5）：給/status的過期檢查用，知道維持期過了要降到哪一級
        _last_raw_priority = raw_priority
```

換成

```python
        now = _clock()
        # 2026-10-01新增（A-5）：給/status的過期檢查用，知道維持期過了要降到哪一級
        _last_raw_priority = raw_priority
        # 2026-10-01新增（§4）：大腦①最後一次回報的時間，HMI連線面板顯示「幾秒前」
        _last_detect_at = now
```

- [ ] **Step 5: 實作——事件後加值成功時標記雲端可用**

`brain2/app.py` `_enhance_alert_in_background_body` 裡，在

```python
        if generated["source"] in ("cloud", "local"):
            _message_cache[cache_key] = generated
```

之後加：

```python
        # 2026-10-01新增（§4）：真的從雲端拿到結果＝雲端此刻連得到
        if generated["source"] == "cloud":
            _note_cloud_result(True)
```

- [ ] **Step 6: 實作——status() 加欄位**

`brain2/app.py` status() 最後的 `return jsonify(dict(latest_result))` 換成：

```python
        # 2026-10-01新增（§4.2）：連線狀態不存進latest_result（它是「偵測結果」），
        # 回應時再附上，避免被背景加值的update覆蓋
        snapshot = dict(latest_result)
        snapshot["cloud_available"] = _cloud_available
        snapshot["local_llm_available"] = _local_llm_available
        snapshot["brain1_last_seen_sec"] = (
            None if _last_detect_at is None else round(_clock() - _last_detect_at, 1)
        )
        snapshot["last_cloud_check_at"] = _last_cloud_check_at
        return jsonify(snapshot)
```

- [ ] **Step 7: 實作——fixture 重置**

`tests/test_app.py` 在 `app_module._last_location = None` 之後加：

```python
    app_module._cloud_available = False
    app_module._local_llm_available = False
    app_module._last_detect_at = None
    app_module._last_cloud_check_at = ""
```

- [ ] **Step 8: 跑測試確認通過**

Run: `.venv/bin/python -m pytest tests/test_app.py -q 2>&1 | tail -3`
Expected: PASS

- [ ] **Step 9: 向負責人確認後 commit**

```bash
git add brain2/app.py tests/test_app.py
git commit -m "$(cat <<'EOF'
feat(brain2): report cloud/local/brain1 connectivity in /status for the HMI panel

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01PxHmZhmhgKpjuSHwnS6vFw
EOF
)"
```

---

### Task 7: 開機預熱 ＋ 每 5 分鐘情境更新（§1.2）

**Files:**
- Modify: `brain2/app.py`（import requests、背景服務區段、respond 用快取 POI、`__main__`）
- Create: `tests/test_background_services.py`
- Modify: `tests/test_app.py` fixture（清 `_cached_pois`）

**Interfaces:**
- Consumes: T4 `_last_location`、T6 `_note_cloud_result`、既有 `generate_message`、`generate_environmental_message`、`get_environmental_message`、`find_nearest_poi`、`get_time_period`
- Produces: `prewarm_caches(...) -> int`、`refresh_context_once(...) -> dict`、`start_background_services()`、`_cached_pois: dict[str, str]`、`_ping_ollama()`

- [ ] **Step 1: 寫失敗測試 `tests/test_background_services.py`**

```python
import pytest

import brain2.app as app_module
from brain2.app import latest_result


@pytest.fixture(autouse=True)
def _reset_background_state():
    # 這個檔案的測試只呼叫純函式，不走Flask；自己把會動到的全域狀態歸零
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
    added = app_module.prewarm_caches(
        cloud_fn=lambda priority, signal_type: f"雲端：{priority}/{signal_type}",
        local_fn=lambda priority, signal_type: "本地",
        env_cloud_fn=lambda rule_message: f"雲端：{rule_message}",
        env_local_fn=lambda rule_message: "本地",
    )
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
```

- [ ] **Step 2: 跑測試確認失敗**

Run: `.venv/bin/python -m pytest tests/test_background_services.py -q 2>&1 | tail -5`
Expected: FAIL（`AttributeError: ... has no attribute 'prewarm_caches'`）

- [ ] **Step 3: 實作——import requests**

`brain2/app.py` 第 6 行 `from flask import Flask, jsonify, request` 之後加一行：

```python
import requests
```

- [ ] **Step 4: 實作——背景服務區段（放在 `@app.route("/detect")` 之前）**

```python
# ==== 2026-10-01新增（設計文件§1.2）：雲端後台支援層 ====
# 兩件事：(1)開機預熱——把所有可能的警示/問候句先用AI生成好塞進快取，之後事件
# 發生時「秒回的那句」直接就是AI品質；(2)每300秒一次的情境更新——用HMI回報的
# 位置更新天氣、預抓附近POI，順便當雲端連線探測、ping本地Ollama。
# 兩者都只在 python -m brain2.app 啟動時由 start_background_services() 開，
# 測試不會自動開（測試呼叫下面「做一次」的純函式並注入假函式）
REFRESH_INTERVAL_SECONDS = 300
PREWARM_PRIORITIES = ("urgent", "normal")
PREWARM_SIGNALS = ("drowsiness", "yawning", "inattention")
# 四種環境句：用(天氣, 小時)四個組合逼 get_environmental_message 吐出全部四句，
# 不用去decision.py把那四句字串抽成常數
PREWARM_ENVIRONMENT_CASES = (("", 12), ("", 22), ("小雨", 12), ("小雨", 22))
PREFETCH_POI_TYPES = ("convenience", "fuel", "rest_area")

_cached_pois: dict[str, str] = {}
_prewarm_thread: threading.Thread | None = None
_refresh_thread: threading.Thread | None = None


def prewarm_caches(cloud_fn=None, local_fn=None, env_cloud_fn=None, env_local_fn=None) -> int:
    """把6種警示組合＋4種環境句先生成好。回傳這次真的新增進快取的筆數（可重複呼叫）。"""
    cloud_fn = cloud_fn or call_cloud_api
    local_fn = local_fn or call_ollama
    env_cloud_fn = env_cloud_fn or generate_environmental_cloud
    env_local_fn = env_local_fn or generate_environmental_local
    added = 0
    saw_cloud = False

    for priority in PREWARM_PRIORITIES:
        for signal_type in PREWARM_SIGNALS:
            key = (priority, signal_type)
            if key in _message_cache:
                continue
            generated = generate_message(
                priority=priority, signal_type=signal_type, cloud_fn=cloud_fn, local_fn=local_fn
            )
            # 跟事件路徑同一條規則：只快取真的由AI生成的，範本保底不快取
            if generated["source"] in ("cloud", "local"):
                _message_cache[key] = generated
                added += 1
                saw_cloud = saw_cloud or generated["source"] == "cloud"

    for weather, hour in PREWARM_ENVIRONMENT_CASES:
        rule_message, _ = get_environmental_message(weather=weather, hour=hour)
        if rule_message in _environmental_message_cache:
            continue
        generated = generate_environmental_message(rule_message, cloud_fn=env_cloud_fn, local_fn=env_local_fn)
        if generated["source"] in ("cloud", "local"):
            _environmental_message_cache[rule_message] = generated
            added += 1
            saw_cloud = saw_cloud or generated["source"] == "cloud"

    if saw_cloud:
        _note_cloud_result(True)
    return added


def _ping_ollama(timeout: float = 1.0) -> bool:
    # 只問Ollama「你活著嗎」（列模型清單），不做任何生成；1秒內沒回就當不在
    try:
        response = requests.get("http://localhost:11434/api/tags", timeout=timeout)
        return response.status_code == 200
    except Exception:
        return False


def refresh_context_once(weather_fn=None, poi_fn=None, ollama_ping=None) -> dict:
    """做一次情境更新：天氣（兼雲端探測）、POI預抓、Ollama存活。回傳摘要供測試檢查。"""
    global _local_llm_available
    weather_fn = weather_fn or get_weather_context
    poi_fn = poi_fn or find_nearest_poi
    ollama_ping = ollama_ping or _ping_ollama

    with _result_lock:
        last = _last_location
    kwargs = {} if last is None else {"lat": last["lat"], "lon": last["lon"]}

    summary = {"weather": "", "cloud_ok": False, "pois": {}, "local_llm": False}
    try:
        weather = weather_fn(**kwargs)
        summary["weather"] = weather
        summary["cloud_ok"] = True
        _note_cloud_result(True)
        with _result_lock:
            # 沒有事件也要讓HMI看到最新天氣/時段，不用等下一次/detect
            latest_result["weather"] = weather
            latest_result["time_period"] = get_time_period(datetime.now().hour)
    except Exception:
        # 天氣API是免金鑰、最單純的網路探測；它失敗就當雲端此刻連不到
        _note_cloud_result(False)

    if summary["cloud_ok"]:
        for poi_type in PREFETCH_POI_TYPES:
            try:
                _cached_pois[poi_type] = poi_fn(poi_type, **kwargs)
                summary["pois"][poi_type] = _cached_pois[poi_type]
            except Exception:
                # 單一類型查不到（Overpass鏡像站不穩）不影響其他類型，也不改雲端狀態
                continue

    alive = ollama_ping()
    with _result_lock:
        _local_llm_available = alive
    summary["local_llm"] = alive
    return summary


def _refresh_loop() -> None:
    while True:
        try:
            refresh_context_once()
        except Exception as error:
            print(f"[background] 情境更新失敗：{type(error).__name__}: {error}")
        time.sleep(REFRESH_INTERVAL_SECONDS)


def start_background_services() -> None:
    """只在正式啟動時呼叫：預熱一次＋每300秒情境更新。測試不呼叫。"""
    global _prewarm_thread, _refresh_thread
    _prewarm_thread = threading.Thread(target=prewarm_caches, name="prewarm", daemon=True)
    _prewarm_thread.start()
    _refresh_thread = threading.Thread(target=_refresh_loop, name="context-refresh", daemon=True)
    _refresh_thread.start()


```

- [ ] **Step 5: 實作——respond() 優先用預抓的超商**

`brain2/app.py` respond() 裡

```python
        stop_future = executor.submit(find_nearest_convenience_store, lat=lat, lon=lon)
```

換成

```python
        # 2026-10-01新增（§1.2）：週期更新已經預抓過附近超商就直接用，不再現場查；
        # 沒有快取（剛啟動、或還沒連過網）才像以前一樣現場查
        cached_store = _cached_pois.get("convenience")
        stop_future = (
            None if cached_store else executor.submit(find_nearest_convenience_store, lat=lat, lon=lon)
        )
```

並把

```python
        stop_info = None
        if intent == "need_rest":
            # 休息站查詢是「錦上添花」，不是必要條件：查到就用，查不到
            # （斷網、Overpass鏡像站不穩）就讓 stop_info 維持 None，
            # decide_conversation_step 會自動退到不含具體地點的通用建議
            try:
                stop_info = stop_future.result()
            except Exception:
                stop_info = None
```

換成

```python
        stop_info = None
        if intent == "need_rest":
            # 休息站查詢是「錦上添花」，不是必要條件：查到就用，查不到
            # （斷網、Overpass鏡像站不穩）就讓 stop_info 維持 None，
            # decide_conversation_step 會自動退到不含具體地點的通用建議
            if cached_store:
                stop_info = cached_store
            else:
                try:
                    stop_info = stop_future.result()
                except Exception:
                    stop_info = None
```

- [ ] **Step 6: 實作——`__main__` 啟動背景服務**

`brain2/app.py` 最後的

```python
    app.run(host="0.0.0.0", port=5001)
```

換成

```python
    # 2026-10-01新增（§1.2）：正式啟動才開雲端後台支援層；pytest不會走到這裡
    start_background_services()
    app.run(host="0.0.0.0", port=5001)
```

- [ ] **Step 7: 實作——test_app.py 的 fixture 也清 POI 快取**

`tests/test_app.py` 在 `app_module._environmental_message_cache.clear()` 之後加：

```python
    app_module._cached_pois.clear()
```

- [ ] **Step 8: 跑測試確認通過**

Run: `.venv/bin/python -m pytest tests/test_background_services.py tests/test_app.py -q 2>&1 | tail -3`
Expected: PASS

- [ ] **Step 9: 手動冒煙（負責人自己在終端機跑，確認啟動不會炸）**

```bash
cd /Users/garylin/Downloads/amsc-hackathon-cabin-ai
source .venv/bin/activate
python -m brain2.app
# 另一個視窗：
curl -s http://127.0.0.1:5001/status | python3 -c "import sys,json; d=json.load(sys.stdin); print({k:d[k] for k in ('cloud_available','local_llm_available','weather')})"
```
Expected: 啟動後幾秒內 `cloud_available` 變 true（有網時）、`weather` 有值；終端機沒有 traceback。看完 Ctrl+C 關掉。

- [ ] **Step 10: 向負責人確認後 commit**

```bash
git add brain2/app.py tests/test_app.py tests/test_background_services.py
git commit -m "$(cat <<'EOF'
feat(brain2): prewarm AI message caches at startup and refresh weather/POI context every 5 minutes

週期更新同時作為雲端連線探測與 Ollama 存活檢查；/respond 優先使用預抓的超商。

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01PxHmZhmhgKpjuSHwnS6vFw
EOF
)"
```

---

### Task 8: README 契約更新（§8）

**Files:**
- Modify: `README.md`（API 2 表格、新增 API 4）

- [ ] **Step 1: 在 README「API 2：HMI App → 查詢最新狀態」的欄位表最後（`time_period` 那列之後）加入**

```markdown
| `episode_id` | integer | 每開始一段新的警示 episode 就 +1。HMI 以「這個數字變了且 `priority` 為 `urgent`」作為唸警示、主動詢問的唯一觸發條件（只看 `priority` 會漏掉「等級沒變但訊號換了」） |
| `signal_type` | string | 目前這段 episode 的訊號：`drowsiness`／`yawning`／`inattention`；沒有警示時為空字串 |
| `confidence` | number | 視覺端模型對目前判斷的信心（0–1）；舊版視覺端不帶時為 0 |
| `fatigue_index` | integer | 疲勞指數（0–100）；舊版視覺端不帶時為 0 |
| `cloud_available` | boolean | 雲端 AI 此刻連得到（由每 5 分鐘的情境更新與事件後加值結果決定） |
| `local_llm_available` | boolean | 本地 Ollama 此刻活著 |
| `brain1_last_seen_sec` | number 或 null | 視覺端最後一次回報距今秒數；從未回報為 null |
| `last_cloud_check_at` | string | 最近一次雲端探測的時間（ISO 8601），尚未探測為空字串 |
```

- [ ] **Step 2: 在 README「API 1」的請求欄位表最後加入**

```markdown
| `confidence` | number（選填） | 模型信心 0–1，不帶視為 0 |
| `fatigue_index` | integer（選填） | 疲勞指數 0–100，不帶視為 0 |
```

- [ ] **Step 3: 在「環境需求」之前新增一節**

```markdown
## API 4：HMI App → 回報駕駛位置

```
POST http://<AI Box IP>:5001/location
Content-Type: application/json
```

**請求內容：** `{"lat": 24.148, "lon": 120.674}`（兩者皆為數字，缺少或非數字回 `400`）

**回應：** `{"ok": true}`

HMI 每 10 秒回報一次。大腦②用最後一筆位置查天氣、預抓附近休息站/超商/加油站；`/respond` 沒夾帶座標時也退回這個位置。從未回報時，所有查詢退回寫死的預設座標。
```

- [ ] **Step 4: 向負責人確認後 commit**

```bash
git add README.md
git commit -m "$(cat <<'EOF'
docs(brain2): document new /status fields and the /location endpoint

Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01PxHmZhmhgKpjuSHwnS6vFw
EOF
)"
```

---

### Task 9: 全套測試與收尾

- [ ] **Step 1: 跑全部測試**

Run: `.venv/bin/python -m pytest tests/ -q 2>&1 | tail -5`
Expected: 通過數 ≥ 137 − 1（刪除的 local agent 測試）＋ 17（本計畫新增：T2 3、T3 1、T4 3、T5 2、T6 3、T7 5）＝ 153；失敗只允許是兩個已知會打 Ollama 的整合測試。把實際數字記在這裡：________

- [ ] **Step 2: 確認 app.py 沒有殘留**

Run: `grep -n "decide_escalation\|time.monotonic()" brain2/app.py`
Expected: 無輸出（時鐘全部走 `_clock()`）

- [ ] **Step 3: 回報負責人**

列出：新增/修改的檔案、測試數字、`/status` 範例回應（跑一次 server 抓一份貼上）、以及下一份計畫（計畫 2：意圖分類器）需要的前置——負責人開始寫意圖語料（每類 50 句以上）。
