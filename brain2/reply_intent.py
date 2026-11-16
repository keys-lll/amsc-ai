from brain2.intent_classifier import classify
from brain2.intent_safety import safety_override
from brain2.stt_normalize import normalize_stt
from brain2.local_client import call_ollama_generate

# 2026-10-01改寫（設計文件§3.3）：意圖判定原本「先問 Gemini（秒級），失敗才問 Ollama」。
# 現在反過來：本地自訓練分類器先答（毫秒、離線可用），它不確定且雲端可用才問 Gemini。
# 完全不再用 Ollama 做意圖判斷——小語言模型做分類不比專用分類器準，又慢上百倍。

_IGNORED_CHARS = set("。，！？!?.,…～~ 、\t\n　")
_FILLER_CHARS = set("嗯呃喔哦啊欸蛤恩唔噢呀耶")


def is_filler_reply(reply_text: str) -> bool:
    # 2026-10-03修正（修正輪 I2）：「語助詞／空字串／單字」的判斷抽成函式，延伸模式也要用它擋掉不必問 AI 的句子
    stripped = "".join(ch for ch in reply_text if ch not in _IGNORED_CHARS)
    return len(stripped) <= 1 or all(ch in _FILLER_CHARS for ch in stripped)


def classify_reply_detailed(reply_text: str) -> dict:
    # 失敗（Ollama 沒開拿不到向量、模型檔不存在）故意不接，讓 classify_reply_racing
    # 把它當成「本地這一層失敗」，走雲端或 unclear
    # 2026-10-02修正（計畫 2 最終審查 I1）：規格 §3.3 說 unclear 不當類別訓練；
    # 三類線性模型對語助詞會自信亂選（「嗯」曾被判 fine 0.997），所以用規則擋在前面：
    # 去掉空白標點後太短（≤1字；刻意不是≤2：「沒事」「還好」「很累」「想睡」兩字就是最典型的有效回答，擋掉會讓 demo 最常見的句子變 unclear）或全是語助詞，直接 unclear，不呼叫分類器
    if is_filler_reply(reply_text):
        # 2026-10-03修正（最終體檢 M2）：rule="filler" 標記「這個 unclear 是規則直接判的（語助詞／空字串／單字）」，
        # 不是分類器不確定。classify_reply_racing 看到它就不再問雲端——問了也只會得到同一個「不知道」，
        # 卻白等 7～9 秒（實測「嗯…」「好」「空字串」都這樣）
        return {"intent": "unclear", "confidence": 0.0, "rule": "filler"}
    # 2026-10-02新增（意圖保險）：語助詞規則之後、送 embedding 之前先糾正語音辨識錯字；
    # 分類後再過安全關鍵字覆蓋（fine/unclear 但含強疲勞詞且無否定 → need_rest）
    normalized = normalize_stt(reply_text)
    label, confidence = classify(normalized)
    label, confidence, safety_reason = safety_override(normalized, label, confidence)
    return {
        "intent": label,
        "confidence": confidence,
        "normalized_text": normalized if normalized != reply_text else None,
        "safety_reason": safety_reason,
    }


def classify_reply(reply_text: str) -> str:
    # 舊簽名保留給還在用「只要標籤」的呼叫端
    return classify_reply_detailed(reply_text)["intent"]


# 2026-10-03修正（最終體檢 M2）：classify_reply_racing 只有 /respond（互動路徑）在用，所以把「單次最多等 2.5 秒、
# 本地＋雲端合計最多 3.0 秒」直接做成預設值（app.py 不必傳參數，既有測試用的假函式簽名也不用改）。
# 背景／離線工具若要舊行為可明確傳 timeout=None, budget=None。
INTERACTIVE_TIMEOUT_SECONDS = 2.5
INTERACTIVE_BUDGET_SECONDS = 3.0


def classify_reply_racing(
    reply_text: str,
    cloud_fn=None,
    local_fn=None,
    timeout: float | None = INTERACTIVE_TIMEOUT_SECONDS,
    budget: float | None = INTERACTIVE_BUDGET_SECONDS,
) -> dict | None:
    # 名字沿用 racing，但順序已反轉成「本地先、雲端後」（§3.3）。
    # 兩層都透過 _try_in_order 跑，拿它的硬逾時與失敗記錄
    from brain2.responder import _try_in_order

    # 2026-10-02新增（意圖保險）：雲端也收糾錯後的句子；有改動才在結果裡帶 normalized_text
    # （本地 classify_reply_detailed 內也會正規化一次；normalize_stt 冪等且很便宜，兩邊各算一次不影響結果）
    cloud_fn = None  # Intent classification stays local; no cloud fallback.
    normalized = normalize_stt(reply_text)
    extra = {"normalized_text": normalized} if normalized != reply_text else {}

    # 2026-10-03修正（最終體檢 M2）：本地與雲端「共用」同一個總時間預算（budget），
    # 各自單次最多等 timeout 秒；沒給（None）就維持舊行為（背景／離線工具用）
    import time as _time

    started = _time.monotonic()
    local_result = None
    if local_fn is not None:
        wrapped = _try_in_order([("local", lambda: local_fn(reply_text))], timeout=timeout, budget=budget)
        if wrapped is not None:
            local_result = wrapped["message"]  # 這裡的 message 其實是 {"intent", "confidence"} 字典
            if local_result.get("rule") == "filler":
                # 規則判的 unclear：不問雲端、不走安全覆蓋（這種句子長度 ≤1 字或全是語助詞，沒有疲勞詞可覆蓋）
                return {"message": "unclear", "source": "local", "confidence": 0.0, "rule": "filler", **extra}
            if local_result["intent"] != "unclear":
                source = "local+safety" if local_result.get("safety_reason") else "local"
                return {"message": local_result["intent"], "source": source, "confidence": local_result["confidence"], **extra}

    if cloud_fn is not None:
        cloud_budget = None if budget is None else budget - (_time.monotonic() - started)
        wrapped = _try_in_order([("cloud", lambda: cloud_fn(normalized))], timeout=timeout, budget=cloud_budget)
        if wrapped is not None:
            intent = wrapped["message"]
            # 雲端只回標籤沒有機率：答出明確類別就當 1.0，答 unclear 當 0.0
            confidence = 1.0 if intent != "unclear" else 0.0
            # 2026-10-02新增（意圖保險，控制者裁定）：安全覆蓋套在「最終判決」，雲端答 fine/unclear 也要過；
            # 否則本地掛掉時（Ollama 沒開）反而失去這道保險
            intent, confidence, reason = safety_override(normalized, intent, confidence)
            return {"message": intent, "source": "cloud+safety" if reason else "cloud", "confidence": confidence, **extra}

    # 2026-10-03修正（終審 I-1）：安全覆蓋是純規則、不花時間，必須套在「最終判決」上，包含例外路徑——
    # 本地分類器逾時／失敗（bge-m3 冷啟動、CPU 過載，正是 demo 最常見的狀況）而且雲端也沒結果時，
    # 原本直接回 None → 變成 unclear 追問，「我好想睡」不會判 need_rest。現在這裡再跑一次
    # safety_override：命中就是 need_rest（source="safety"），沒命中才維持原本的 unclear／None
    label, confidence, reason = safety_override(normalized, "unclear", 0.0)
    if reason is not None:
        return {"message": label, "source": "safety", "confidence": confidence, **extra}
    if local_result is not None:
        return {"message": "unclear", "source": "local", "confidence": local_result["confidence"], **extra}
    return None


def classify_reply_ollama(reply_text: str, model: str = "qwen3-vl-2b", timeout: int = 20) -> str:
    # 2026-10-01改名（原 classify_reply）：舊的「問 Ollama 三選一」只留給
    # brain2/ml/compare_intent.py 做準確率比較用，正式流程不再呼叫
    prompt = (
        "你是駕駛安全判斷助理。根據以下駕駛的回答，判斷駕駛的意圖是"
        "「需要休息」、「沒事很好」，還是回答含糊、答非所問讓你「無法判斷」。"
        "只能回答「需要休息」、「沒事很好」或「無法判斷」這三個詞其中一個，"
        "不要加任何解釋。\n\n"
        f"駕駛回答：{reply_text}\n\n"
        "判斷："
    )
    answer = call_ollama_generate(prompt, model=model, timeout=timeout)
    if "需要休息" in answer:
        return "need_rest"
    if "沒事很好" in answer:
        return "fine"
    return "unclear"
