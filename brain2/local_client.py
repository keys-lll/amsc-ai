import json
import re
import os
import requests

RK3588_LLM_URL = os.environ.get("RK3588_LLM_URL", "http://127.0.0.1:8088").rstrip("/")

LOCAL_LLM_MODEL = os.environ.get("LOCAL_LLM_MODEL", "qwen3.5-2b")

CARING_TONE = (
    "你是溫柔、貼心、可靠的車內助理小安，請以自然的繁體中文回覆。"
    "先理解對方的感受，再給具體且做得到的建議；需要時用『我們先…好嗎？』等溫和說法，"
    "避免責備、說教、恐嚇、生硬命令或過度親暱，不要每次都使用相同開場白。"
    "安全提醒要清楚，不因安慰而淡化疲勞或緊急風險，也不要承諾未具備的能力或編造資訊。"
)

from brain2.semantic_search import OLLAMA_KEEP_ALIVE

from brain2.knowledge_base import DRIVER_FATIGUE_GUIDELINES
from brain2.semantic_search import find_most_relevant

# 訊號類型代號對照表，跟 templates.py 裡那份一樣——
# 這裡要中文名稱，是因為要把它塞進「問模型的那句話」裡，
# 直接給模型看中文比較自然，不用讓模型自己去猜英文代號是什麼意思
SIGNAL_NAMES = {
    "drowsiness": "疲勞閉眼",
    "yawning": "打哈欠",
    "inattention": "分心未看路",
}


def build_prompt(priority: str, signal_type: str) -> str:
    signal_name = SIGNAL_NAMES.get(signal_type, signal_type)

    # Local RAG：拿訊號名稱去知識庫裡找最相關的安全準則，塞進提示詞給模型參考。
    # 這是「錦上添花」，不是必要條件——查詢失敗（Ollama 沒開/embedding 模型沒裝）
    # 就靜靜跳過，不能讓這個加值功能反過來拖垮整個本地生成路徑
    guideline_note = ""
    try:
        guideline = find_most_relevant(signal_name, DRIVER_FATIGUE_GUIDELINES)
        # 知識庫裡的準則本身已經用「。」結尾，這裡先去掉，
        # 避免跟後面接的「。只回一句話…」疊成不自然的「。。」
        guideline_note = f"，參考安全準則：{guideline.rstrip('。')}"
    except Exception:
        pass

    # 這段文字就是「我們要問模型的問題」，要求它「只回一句話、不要解釋」，
    # 避免模型囉哩囉唆回一大串，我們只需要一句能直接顯示的警示句。
    # 2026-09-29新增：本地這一層語氣要溫柔、貼心（跟雲端的貼心語氣做出區隔），
    # （2026-10-03修正：不再要求句尾標記，來源看 source 欄位），讓駕駛用聽的就知道現在是本地在回應
    return (
        CARING_TONE +
        f"用一句簡短、溫柔、貼心的中文警示句子，提醒車主：偵測到駕駛「{signal_name}」，"
        f"急迫程度為「{priority}」{guideline_note}。"
        "句子要在 25 字以內、一句話講完，不要加括號或來源標記。只回一句話，不要加任何解釋。"
    )


def get_reference_guideline(signal_type: str) -> str:
    # 給 API 回應展示用：單獨查一次配對到的準則文字。
    # 跟 build_prompt 內部查的是同一份快取（@lru_cache），不會多花網路成本，
    # 查詢失敗就回傳空字串，不影響 /detect 主要流程
    signal_name = SIGNAL_NAMES.get(signal_type, signal_type)
    try:
        return find_most_relevant(signal_name, DRIVER_FATIGUE_GUIDELINES)
    except Exception:
        return ""


def call_ollama_generate(prompt: str, model: str = LOCAL_LLM_MODEL, timeout: int = 20) -> str:
    # Compatibility function name; generation is served by the RK3588 Qwen adapter.
    response = requests.post(
        f"{RK3588_LLM_URL}/api/generate",
        json={"model": model, "prompt": prompt, "stream": False, "think": False, "keep_alive": OLLAMA_KEEP_ALIVE},
        timeout=timeout,
    )

    response.raise_for_status()

    text = response.json()["response"].strip()
    text = re.sub(r"[\s]*[（(][^（()）]{1,8}(腔|語氣|口語|口吻)[^（()）]{0,4}[)）]\s*$", "", text).strip()
    return text


def call_ollama_generate_stream(prompt: str, model: str = LOCAL_LLM_MODEL, timeout: int = 125):
    """Stream text chunks from the RK3588 Qwen adapter (NDJSON / Ollama stream format)."""
    with requests.post(
        f"{RK3588_LLM_URL}/api/generate",
        json={"model": model, "prompt": prompt, "stream": True, "think": False, "keep_alive": OLLAMA_KEEP_ALIVE},
        stream=True,
        timeout=(5, timeout),
    ) as response:
        response.raise_for_status()
        for raw_line in response.iter_lines(chunk_size=1, decode_unicode=True):
            if not raw_line:
                continue
            payload = json.loads(raw_line)
            chunk = payload.get("response") or ""
            if chunk:
                yield chunk
            if payload.get("done"):
                break


def keep_generate_model_warm(model: str = LOCAL_LLM_MODEL, timeout: int = 10) -> bool:
    response = requests.post(
        f"{RK3588_LLM_URL}/api/generate",
        json={"model": model, "keep_alive": OLLAMA_KEEP_ALIVE},
        timeout=timeout,
    )
    response.raise_for_status()
    return True


def warm_generate_model(model: str = LOCAL_LLM_MODEL, timeout: int = 90) -> bool:
    response = requests.post(
        f"{RK3588_LLM_URL}/api/generate",
        json={
            "model": model,
            "prompt": "好",
            "stream": False,
            "think": False,
            "keep_alive": OLLAMA_KEEP_ALIVE,
            "options": {"num_predict": 1},  # 只要模型載入，不需要真的回答
        },
        timeout=timeout,
    )
    response.raise_for_status()
    return True


def call_ollama(priority: str, signal_type: str, model: str = LOCAL_LLM_MODEL, timeout: int = 20) -> str:
    prompt = build_prompt(priority, signal_type)
    return call_ollama_generate(prompt, model=model, timeout=timeout)


def build_followup_prompt(reply_text: str) -> str:
    # 2026-09-29改：本地這一層語氣要溫柔、貼心，跟雲端的貼心語氣做出區隔，
    # （2026-10-03修正：不再要求句尾標記，來源看 source 欄位）
    return (
        CARING_TONE +
        "你是駕駛安全對話助理。系統剛剛偵測到駕駛疲勞，用語音問駕駛「還好嗎？」，"
        f"但駕駛回答得含糊不清：「{reply_text}」。\n"
        "請用一句簡短、直接的中文話追問，引導駕駛明確表示是需要休息還是真的沒事。"
        "句子要在 25 字以內、一句話講完，不要加括號或來源標記。只回一句話，不要加任何解釋。"
    )


def generate_followup_local(reply_text: str, model: str = LOCAL_LLM_MODEL, timeout: int = 20) -> str:
    prompt = build_followup_prompt(reply_text)
    return call_ollama_generate(prompt, model=model, timeout=timeout)


def build_open_question_prompt(reply_text: str, poi_context: str | None = None, env_context: str | None = None) -> str:
    # 2026-09-29改：本地這一層語氣要溫柔、貼心，（2026-10-03修正：不再要求句尾標記，來源看 source 欄位）
    # 2026-09-29再修正：跟 cloud_client.py 同名函式一樣，明確禁止瞎掰
    # 導航/地圖資訊——系統沒有真的串接這些資料，編造具體路線/地址/時間
    # 在安全情境下很危險
    # 2026-09-29再新增：跟 cloud_client.py 同樣邏輯，把 app.py 用
    # nearby_stops_client 查到的真實資料當作唯一可講的具體資訊餵給AI
    poi_note = ""
    if poi_context:
        poi_note = (
            f"\n系統剛剛查到的真實資料：「{poi_context}」。"
            "請根據這份真實資料回答，不要編造這份資料以外的任何細節。"
        )
    # 2026-10-05新增：跟 cloud_client 同樣，把判斷端已知的環境資料（天氣、時段、最近超商）餵給本地模型
    if env_context:
        poi_note += f"\n系統目前知道的環境資料：「{env_context}」。可以引用，但同樣不要編造其他細節。"
    return (
        CARING_TONE +
        "你是車內的駕駛安全語音助理，正在跟駕駛對話，語氣溫柔貼心。"
        "重要限制：除了系統明確提供給你的真實資料之外，"
        "你沒有其他即時地圖、導航或車輛位置資料，"
        "不能編造任何具體地址、路線、距離或預估時間。"
        "如果駕駛問的是需要即時導航/地圖資訊、而系統沒有提供對應真實資料，"
        "要老實說你沒有這個資料，建議駕駛自己使用手機或車上導航查詢。"
        f"{poi_note}\n"
        f"駕駛剛剛問：「{reply_text}」。\n"
        "請以繁體中文完整回答，先直接回答重點，再說明原因、具體做法和適用條件。"
        "依問題需要提供細節、步驟或例子，可分段或條列，通常約 300 至 600 字；簡單問題不必湊字數。"
        "不要輸出思考過程，不要加模型來源標記；不知道的資訊請明確說明。"
    )


def answer_open_question_local(
    reply_text: str, poi_context: str | None = None, model: str = LOCAL_LLM_MODEL, timeout: int = 125,
    env_context: str | None = None,
) -> str:
    prompt = build_open_question_prompt(reply_text, poi_context=poi_context, env_context=env_context)
    return call_ollama_generate(prompt, model=model, timeout=timeout)


def answer_open_question_local_stream(
    reply_text: str, poi_context: str | None = None, model: str = LOCAL_LLM_MODEL, timeout: int = 125,
    env_context: str | None = None,
):
    prompt = build_open_question_prompt(reply_text, poi_context=poi_context, env_context=env_context)
    yield from call_ollama_generate_stream(prompt, model=model, timeout=timeout)


def build_environmental_prompt(rule_message: str) -> str:
    # 2026-09-29改：本地這一層語氣要溫柔、貼心，（2026-10-03修正：不再要求句尾標記，來源看 source 欄位）
    return (
        CARING_TONE +
        "你是車內的駕駛安全語音助理，語氣溫柔貼心。"
        f"系統偵測到目前的路況資訊：「{rule_message}」。\n"
        "請用一句簡短、自然、口語化的中文提醒駕駛，意思要跟原本資訊一致。"
        "句子要在 25 字以內、一句話講完，不要加括號或來源標記。不要加任何解釋或前綴。"
    )


def generate_environmental_local(rule_message: str, model: str = LOCAL_LLM_MODEL, timeout: int = 20) -> str:
    prompt = build_environmental_prompt(rule_message)
    return call_ollama_generate(prompt, model=model, timeout=timeout)
