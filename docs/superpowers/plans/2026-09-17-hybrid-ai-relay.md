# Hybrid AI 中繼站（大腦②）Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 建出一個本地 Flask 服務，接收視覺隊友的駕駛疲勞偵測資料、判斷急迫程度、生成三層保底的警示文字，並提供 HMI 隊友輪詢查詢的介面。

**Architecture:** 四個獨立、可各自測試的 Python 模組（判斷邏輯 / 語言生成 / 雲端呼叫 / 本地呼叫），用一個薄的 Flask app 把它們串成 `POST /detect` 與 `GET /status` 兩支 API。

**Tech Stack:** Python 3, Flask, requests, google-genai, python-dotenv, pytest

**Spec:** `docs/superpowers/specs/2026-09-17-hackathon-hybrid-ai-relay-design.md`

## Global Constraints

- 判斷規則：`signal_type` 是 `drowsiness`（閉眼）或 `inattention`（分心）且 `duration_sec > 3` → `urgent`；`yawning`（打哈欠）一律 `normal`；`detected == false` → `none`
- 三層保底順序：雲端（依序試 `gemini-3.6-flash`/`3.7-flash`/`3.8-flash`，每模型 timeout 20 秒）→ 本地 Ollama（timeout 20 秒）→ 固定範本，永遠要有輸出
- 資料格式與欄位名稱照 spec 第 4 節：`signal_type` / `detected` / `duration_sec`，不得任意增刪欄位
- 本地 Ollama 模型：`gemma4:e2b`（生成）、`bge-m3`（Local RAG 語意搜尋用的 embedding），呼叫 `http://localhost:11434/api/generate` 或 `/api/embeddings`，timeout 20 秒
- 雲端模型：Google Gemini，`gemini-3.6-flash`/`3.7-flash`/`3.8-flash` 三個都是真實存在的模型（2026-09-21 用 `client.models.list()` 查證過，之前記錄「3.8-flash 名稱不存在」是錯誤結論，已更正），套件 `google-genai`，API Key 一律從環境變數讀；免費額度確認是**每個模型各自獨立**約每天20次（`RateLimitError`/429），不是整帳號共用，這也是為什麼要依序嘗試多個模型當備援

---

## File Structure

```
amsc-hackathon-cabin-ai/
  brain2/
    __init__.py
    decision.py       # 元件②：判斷急迫程度（純函式，無外部依賴）
    templates.py       # 固定範本句子（第三層保底）
    responder.py       # 元件③：三層保底協調邏輯
    cloud_client.py     # 第一層：呼叫 Gemini
    local_client.py      # 第二層：呼叫本地 Ollama
    app.py               # 元件①④：Flask 路由，串起以上模組
  tests/
    test_decision.py
    test_templates.py
    test_responder.py
    test_local_client.py
    test_cloud_client.py
    test_app.py
  requirements.txt
  .env.example
  .gitignore
  pytest.ini
```

---

## ✅ 已完成：Task 1-4

**Task 1（判斷邏輯＋骨架）、Task 2（固定範本）、Task 3（三層保底協調邏輯）、Task 4（本地 Ollama 呼叫）已全部完成並通過測試**，實際檔案內容如下，供 Task 5、6 銜接時參考介面：

`brain2/decision.py`：`judge(signal_type: str, detected: bool, duration_sec: int) -> str`
`brain2/templates.py`：`template_message(priority: str, signal_type: str) -> dict`，回傳 `{"message": str, "source": "offline"}`
`brain2/responder.py`：`generate_message(priority: str, signal_type: str, cloud_fn=None, local_fn=None) -> dict`，回傳 `{"message": str, "source": "cloud"|"offline"}`
`brain2/local_client.py`：`call_ollama(priority: str, signal_type: str, model: str = "gemma4:e2b", timeout: int = 20) -> str`

**過程中的重要教訓（決定 Task 5 設計時要記得）**：
- 原本選 `qwen3` 系列是為了 Agent 工具呼叫能力，但 Qwen3 有無法穩定關閉的「思考模式」，即使用 `/api/chat`＋`think:false`、CLI `--think=false` 都無效（已知 Ollama bug），回應動輒 60-165 秒，改用 `gemma4:e2b` 後降到約 12 秒且無此問題
- `pytest.ini` 的 `pythonpath = .` 是必要設定，否則 `tests/` 底下的檔案找不到 `brain2` 套件

---

### Task 5：雲端 Gemini 呼叫（第一層）

**Files:**
- Create: `brain2/cloud_client.py`
- Test: `tests/test_cloud_client.py`

**Interfaces:**
- Consumes: 環境變數 `GEMINI_API_KEY`
- Produces: `brain2.cloud_client.call_cloud_api(priority: str, signal_type: str, timeout: int = 15) -> str`，逾時或呼叫失敗要 raise 例外；內部用 `ThreadPoolExecutor` 手動控管（不用 `with`），逾時後 `shutdown(wait=False)` 才能真正立刻放行

**前置作業**：使用者需先去 Google AI Studio 申請免費的 `GEMINI_API_KEY`，寫進本機的 `.env`（複製 `.env.example` 改名，不進 git）。

- [x] **Step 1: 寫失敗的測試**（沒有設定 API Key 時自動跳過，實際測試用 timeout=20 避免網路波動誤判失敗）

- [x] **Step 2: 執行測試，確認失敗**

Run: `pytest tests/test_cloud_client.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'brain2.cloud_client'`

- [x] **Step 3: 寫最小可行的實作**（⚠️ 跟原計畫不同：改用新版 `google-genai` SDK，不是舊的 `google-generativeai`）

實際實作重點：
- `from google import genai`，用 `client.interactions.create(model="gemini-3.8-flash", input=prompt)`，結果在 `.output_text`
- `genai.Client(api_key=...)` 要用 `with` 包起來，讓它離開時自動關閉連線——**這個很重要**：沒加 `with` 時，連續在同一個 pytest 流程裡先跑雲端測試、再跑本地 Ollama 測試，會互相搶資源導致其中一個逾時失敗，加了 `with` 之後才穩定
- 需要額外裝 `python-dotenv`，在模組最上面呼叫 `load_dotenv()`，`.env` 檔案才會真的被讀進 `os.environ`（單純放著 `.env` 檔案，Python 不會自動讀）

- [x] **Step 4: 執行測試**

Run: `pytest tests/test_cloud_client.py -v`
Expected: 沒設定 `GEMINI_API_KEY` 顯示 `1 skipped`；設定好顯示 `1 passed`

- [x] **Step 5: Commit**

```bash
git add brain2/cloud_client.py tests/test_cloud_client.py
git commit -m "feat: add Gemini cloud client for enhanced message generation"
```

---

### Task 6：Flask 路由（元件①④），串起整條流程

**Files:**
- Create: `brain2/app.py`
- Test: `tests/test_app.py`

**Interfaces:**
- Consumes: `brain2.decision.judge`、`brain2.responder.generate_message`、`brain2.cloud_client.call_cloud_api`、`brain2.local_client.call_ollama`
- Produces: Flask app 物件 `brain2.app.app`，路由 `POST /detect`、`GET /status`

- [x] **Step 1: 寫失敗的測試**

用 Flask 內建的 test client，完全不需要真的網路或 Ollama：

```python
import pytest
from brain2.app import app, latest_result


@pytest.fixture
def client():
    latest_result.clear()
    latest_result.update({"has_alert": False, "message": "", "priority": "none", "source": "offline"})
    return app.test_client()


def test_status_before_any_detection_has_no_alert(client):
    response = client.get("/status")
    assert response.status_code == 200
    assert response.get_json()["has_alert"] is False


def test_detect_then_status_reflects_urgent_alert(client):
    detect_response = client.post(
        "/detect",
        json={"signal_type": "drowsiness", "detected": True, "duration_sec": 4},
    )
    assert detect_response.status_code == 200

    status_response = client.get("/status")
    body = status_response.get_json()
    assert body["has_alert"] is True
    assert body["priority"] == "urgent"
    # 不檢查固定文字：這支測試打的是真正的 /detect，會真的觸發三層保底，
    # 實際走哪一層隨網路狀況變化，只檢查有沒有真的產生訊息
    assert len(body["message"]) > 0


def test_detect_with_missing_field_returns_400(client):
    response = client.post("/detect", json={"signal_type": "drowsiness"})
    assert response.status_code == 400
```

- [x] **Step 2: 執行測試，確認失敗**

Run: `pytest tests/test_app.py -v`
Expected: FAIL，`ModuleNotFoundError: No module named 'brain2.app'`

- [x] **Step 3: 寫最小可行的實作**

```python
from flask import Flask, jsonify, request

from brain2.cloud_client import call_cloud_api
from brain2.decision import judge
from brain2.local_client import call_ollama
from brain2.responder import generate_message

app = Flask(__name__)

latest_result = {"has_alert": False, "message": "", "priority": "none", "source": "offline"}

REQUIRED_FIELDS = {"signal_type", "detected", "duration_sec"}


@app.route("/detect", methods=["POST"])
def detect():
    data = request.get_json(silent=True) or {}
    missing = REQUIRED_FIELDS - data.keys()
    if missing:
        return jsonify({"error": f"missing fields: {sorted(missing)}"}), 400

    priority = judge(
        signal_type=data["signal_type"],
        detected=data["detected"],
        duration_sec=data["duration_sec"],
    )
    generated = generate_message(
        priority=priority,
        signal_type=data["signal_type"],
        cloud_fn=call_cloud_api,
        local_fn=call_ollama,
    )

    latest_result["has_alert"] = priority != "none"
    latest_result["message"] = generated["message"]
    latest_result["priority"] = priority
    latest_result["source"] = generated["source"]

    return jsonify(latest_result)


@app.route("/status", methods=["GET"])
def status():
    return jsonify(latest_result)


if __name__ == "__main__":
    # port 5001，不是 5000——macOS 的 AirPlay Receiver 預設佔用 5000
    app.run(host="0.0.0.0", port=5001)
```

- [x] **Step 4: 執行測試，確認通過**

Run: `pytest tests/test_app.py -v`
Expected: 3 passed

- [x] **Step 5: 執行全部測試，確認整體都過**

Run: `pytest -v`
Expected: 所有測試通過（Ollama/雲端相關測試視環境可能顯示 skipped，這是正常的）

- [x] **Step 6: Commit**

```bash
git add brain2/app.py tests/test_app.py
git commit -m "feat: wire up Flask /detect and /status endpoints"
```

---

### Task 7：手動端對端驗證（對照 spec 第 6 節）

**Files:** 不新增檔案，純手動驗證

- [x] **Step 1: 啟動服務**

```bash
source .venv/bin/activate
python -m brain2.app
```

- [x] **Step 2: 模擬視覺隊友送資料**

另開一個終端機視窗：
```bash
curl -X POST http://localhost:5001/detect \
  -H "Content-Type: application/json" \
  -d '{"signal_type":"drowsiness","detected":true,"duration_sec":4}'
```
Expected: 回傳 JSON，`has_alert: true`、`priority: "urgent"`，`message` 有內容

- [x] **Step 3: 模擬 HMI 隊友查詢結果**

```bash
curl http://localhost:5001/status
```
Expected: 跟上一步回傳的內容一致

- [x] **Step 4: 驗證斷網情境**

把電腦網路關掉（或設定一個假的 `GEMINI_API_KEY`），重複 Step 2，確認 `source` 欄位變成 `"offline"` 而不是 `"cloud"`，而且系統沒有卡住或報錯

- [x] **Step 5: Commit（如果驗證過程中有調整程式碼）**

```bash
git add -A
git commit -m "chore: manual end-to-end verification against spec section 6"
```
