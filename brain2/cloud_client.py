import os
from datetime import datetime

from dotenv import load_dotenv
from google import genai

from brain2.time_context import get_time_period, get_time_risk_note
from brain2.weather_client import get_weather_context

# 一讀到這個模組，就先讀取專案根目錄的 .env 檔案，
# 把裡面 GEMINI_API_KEY=... 這一行變成 os.environ 看得到的環境變數。
# 沒有這行，.env 檔案就只是一個躺在硬碟裡、沒人理它的普通文字檔
load_dotenv()

# 跟 local_client.py 用同一份訊號名稱對照表，兩邊問模型的話要一致，
# 這樣不管走雲端還是本地，使用者感受到的措辭風格才不會差太多
SIGNAL_NAMES = {
    "drowsiness": "疲勞閉眼",
    "yawning": "打哈欠",
    "inattention": "分心未看路",
}

# Google 免費方案的每日額度是「每個模型各自獨立算」，不是整個帳號共用一包
# （2026-09-21 實測證實：gemini-3.6-flash 額度用完時，gemini-3.8-flash 完全不受影響）。
# 2026-09-23 查了 Google AI Studio 的 Rate Limit 頁面，拿到帳號真實數字：
# 「Flash」等級每天只有20次（RPM 5），「Flash Lite」等級每天有500次（RPM 15）。
# 2026-09-24 實測發現：Flash系列（3.6/3.7/3.8）今天額度已經用完（429），而且
# SDK內部預設會自動重試5次、最長間隔60秒，導致每個失敗的模型要100-180秒才會
# 真正放棄——這些「殘留」執行緒還在背景狂打網路，會拖慢同一時間其他真正有用
# 的呼叫（包含還在跑的Flash Lite、本地Ollama）。Flash Lite（3.1/3.5）額度
# 500次/天，實測3-7秒內就成功，單靠這兩個就夠用，先把用不到、又會製造背景
# 殘留負擔的Flash系列拿掉
# 2026-09-29實測發現：經過整晚大量測試，gemini-3.1-flash-lite的500次/天
# 額度真的用完了（429 RateLimitError），因為它排第一個，每次呼叫都要先花
# 時間撞這個已經用完額度的模型，才輪到還健康的gemini-3.5-flash-lite。
# 換成先試3.5，3.1當備援（額度隔天重置後3.1還是有機會排上用場，不用整個拿掉）
# 2026-10-16新增（決賽前）：實測兩個 flash-lite 同時回 503「high demand」（暖機 10 句失敗 3 句）。
# 加第三道備援 gemini-3.8-flash（9/21 實測可用、每日 20 次）：只有前兩個都失敗才會打到它，
# 20 次夠一場 demo；retry_options attempts=1 已關掉 SDK 自動重試，不會再有 9/24 那種背景殘留
CLOUD_MODELS = [
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemini-3.8-flash",
]


def build_prompt(priority: str, signal_type: str, hour: int | None = None) -> str:
    signal_name = SIGNAL_NAMES.get(signal_type, signal_type)

    # 天氣是「錦上添花」，不是必要條件：查到就加進提示詞，
    # 查不到（逾時、Open-Meteo 剛好掛了）就靜靜跳過，不能讓天氣查詢
    # 拖累或擋住整個雲端呼叫——這是 stretch goal，不能反過來變成新的單點故障
    weather_note = ""
    try:
        weather_note = f"，目前天氣：{get_weather_context()}"
    except Exception:
        pass

    # hour 沒傳的話就用真實的現在時間；測試時可以傳固定值進來，
    # 不用真的等到凌晨才能驗證「深夜高風險」這句話有沒有被正確接上
    if hour is None:
        hour = datetime.now().hour
    time_note = get_time_risk_note(hour)
    if time_note:
        time_note = f"，{time_note}"

    # 2026-10-17修正（決賽前實測）：晚上 7 點送疲勞事件，Gemini 回「陽光暖容易眼皮沉」——
    # 提示詞只給了天氣「晴朗」、沒給時段，它就把「晴朗」腦補成大太陽。
    # 現在永遠帶上「現在是夜間／上午／下午 N 點」，讓它知道天色；時段的邊界沿用
    # time_context.get_time_period（6 點、18 點），跟 HMI 顯示的時鐘圖示同一套標準
    period_label = {"night": "夜間", "morning": "上午", "afternoon": "下午"}.get(get_time_period(hour), "")
    period_note = f"，現在是{period_label}{hour}點"

    # 2026-09-29新增：雲端這一層要比本地/範本更有溫度，但2026-09-29晚點
    # 修正——原本要求「溫暖貼心」，AI寫出「親愛的...我會一直陪著你」這種
    # 太肉麻、像情侶對話的語氣，明確加上「不要肉麻/不要過度親密」的限制，
    # 改成「自然、讓人安心」這種專業但親切的分寸。（2026-10-03修正：不再要求句尾標記，來源看 source 欄位），
    # 讓駕駛用聽的就知道現在是哪一層在回應，不用看畫面
    return (
        f"用一句簡短、自然、讓人安心的中文警示句子，語氣像專業但親切的隨車助理，"
        "不要肉麻、不要過度親密（不要用「親愛的」之類的稱呼），"
        f"提醒車主：偵測到駕駛「{signal_name}」，"
        f"急迫程度為「{priority}」{weather_note}{period_note}{time_note}。"
        "句子要在 25 字以內、一句話講完，不要加括號或來源標記。只回一句話，不要加任何解釋。"
    )


def _call_cloud_model(prompt: str, model: str, timeout: int) -> str:
    api_key = os.environ["GEMINI_API_KEY"]

    # 2026-09-23 審查發現：genai.Client 預設完全不設定網路層 timeout
    # （SDK 內部會一路傳 timeout=None 給底層的 httpx）。明確設定
    # http_options.timeout（單位毫秒），讓連線有真正的網路層上限。
    #
    # 2026-09-24新增：光設timeout還不夠——SDK內部預設遇到429/5xx會自動重試
    # 最多5次、間隔最長到60秒，一個模型失敗要100秒以上才會真正放棄。
    # attempts=1代表「不重試，第一次失敗就直接放棄」，讓失敗快速浮現、
    # 快速釋放資源
    http_options = genai.types.HttpOptions(
        timeout=timeout * 1000,
        retry_options=genai.types.HttpRetryOptions(attempts=1),
    )

    # 用 with 讓 genai.Client 離開這個區塊時自動關閉、釋放連線資源，
    # 不要讓它的連線池留著沒清，去影響同一個程式裡接下來要呼叫的本地 Ollama
    # 2026-10-05修正（主控實測）：原本用 client.interactions.create，同一題實測 3.6～6.5 秒，超過互動上限 2.5 秒，
    # 雲端永遠趕不上、斷路器一直開著。改用標準 generate_content：
    #   - thinking_level="minimal"：Gemini 3 系列預設會先思考，最小化思考省時間（thinking_budget=0 在此模型會回 400）
    #   - max_output_tokens=120：回覆本來就會被裁到 35 字（responder.MAX_REPLY_CHARS），不讓模型多寫
    # 同一題實測 0.8～2.3 秒。
    config = genai.types.GenerateContentConfig(
        thinking_config=genai.types.ThinkingConfig(thinking_level="minimal"),
        max_output_tokens=120,
    )
    with genai.Client(api_key=api_key, http_options=http_options) as client:
        response = client.models.generate_content(model=model, contents=prompt, config=config)
        return (response.text or "").strip()


def _try_cloud_models_in_order(prompt: str, timeout: int) -> str:
    # 2026-09-29從「_race_cloud_models」改名＋改邏輯：原本是CLOUD_MODELS
    # 全部模型同時開執行緒race，誰先成功用誰的。實機demo時發現一個反效果——
    # 系統CPU本來就很吃緊（load average遠超過核心數）時，同時開多條執行緒
    # 去打雲端API，等於同時多佔用CPU/網路資源，讓原本單獨測試7秒內會成功
    # 的模型，跟另一個模型搶執行緒排隊，反而一起被拖到超時失敗。改成依序試
    # （跟 responder.py 的 _try_in_order 同一個精神）：先試 CLOUD_MODELS
    # 的第一個，失敗才試下一個，同一時間只有一條執行緒在打雲端，不會自己
    # 跟自己搶資源。函式改名是因為現在已經不是「race」了，舊名字會誤導
    last_error: Exception | None = None
    for model in CLOUD_MODELS:
        try:
            return _call_cloud_model(prompt, model, timeout)
        except Exception as error:
            # 這個模型失敗了（額度用完、伺服器忙、逾時都算），記下錯誤，
            # 換下一個模型試
            last_error = error
            continue

    if last_error is not None:
        raise last_error
    raise TimeoutError("沒有可用的雲端模型")


def call_cloud_api(priority: str, signal_type: str, timeout: int = 12) -> str:
    # 2026-09-29把每個模型的逾時從35秒調回12秒：CPU正常時單獨測試5-9秒就
    # 會成功，12秒留了緩衝。改依序試之後最壞情況是2個模型都試（24秒），
    # 加上本地那層最壞再20秒，一次背景加值最壞情況控制在1分鐘內，而不是
    # 原本35秒/模型時最壞可能拖到140秒——拖太久的話，攝影機連續偵測早就
    # 換了好幾個新episode，這次背景結果還沒跑完就已經被判定過期丟棄，
    # 等於白跑，逾時「夠用就好」比「越長越保險」更重要
    prompt = build_prompt(priority, signal_type)
    return _try_cloud_models_in_order(prompt, timeout)


def build_followup_prompt(reply_text: str) -> str:
    # 2026-09-23新增：多輪對話裡，駕駛對「還好嗎？」回答得含糊時，
    # 用這個提示詞讓AI根據駕駛「實際講的話」生成貼切的追問，
    # 不是每次都用同一句固定範本
    # 2026-09-29修正：語氣要自然讓人安心，不要肉麻，（2026-10-03修正：不再要求句尾標記，來源看 source 欄位）
    return (
        "你是駕駛安全對話助理，語氣自然、讓人安心，專業但親切，不要肉麻、"
        "不要過度親密（不要用「親愛的」之類的稱呼）。系統剛剛偵測到駕駛疲勞，"
        f"用語音問駕駛「還好嗎？」，但駕駛回答得含糊不清：「{reply_text}」。\n"
        "請用一句簡短、關心的中文話追問，引導駕駛明確表示是需要休息還是真的沒事。"
        "句子要在 25 字以內、一句話講完，不要加括號或來源標記。只回一句話，不要加任何解釋。"
    )


def generate_followup_cloud(reply_text: str, timeout: int = 12) -> str:
    prompt = build_followup_prompt(reply_text)
    return _try_cloud_models_in_order(prompt, timeout)


def build_intent_prompt(reply_text: str) -> str:
    # 2026-09-23新增：意圖分類（need_rest/fine/unclear）原本只有本地Ollama版本，
    # 這裡加雲端版本，兩者用同一套措辭，跟 reply_intent.classify_reply 用的
    # 三選一提示詞技巧一致——只讓AI回固定詞，不讓它自由發揮，才能穩定解析
    # 2026-10-01新增（§3.3）：加第四選項「在問問題」，跟本地分類器的 question 類對齐
    return (
        "你是駕駛安全判斷助理。根據以下駕駛的回答，判斷駕駛的意圖是"
        "「需要休息」、「沒事很好」、「在問問題」（例如問附近有沒有休息站、廁所、加油站，"
        "或問路況、距離、天氣），還是回答含糊、答非所問讓你「無法判斷」。"
        "只能回答「需要休息」、「沒事很好」、「在問問題」或「無法判斷」這四個詞其中一個，"
        "不要加任何解釋。\n\n"
        f"駕駛回答：{reply_text}\n\n"
        "判斷："
    )


def classify_reply_cloud(reply_text: str, timeout: int = 12) -> str:
    prompt = build_intent_prompt(reply_text)
    answer = _try_cloud_models_in_order(prompt, timeout)

    # 2026-10-01新增（§3.3）：加第四選項「在問問題」，跟本地分類器的 question 類對齊
    if "需要休息" in answer:
        return "need_rest"
    if "沒事很好" in answer:
        return "fine"
    if "在問問題" in answer:
        return "question"
    return "unclear"


def build_open_question_prompt(reply_text: str, poi_context: str | None = None, env_context: str | None = None) -> str:
    # 2026-09-23新增：「延伸模式」（2026-10-02修正：現在由本地分類器判出 question 觸發，駕駛還能繼續問
    # 更多問題）用的提示詞——這裡不再限制固定詞回答，因為駕駛可能問任何相關問題
    # （例如「休息站還有多遠」），要讓AI自然回答，不是硬套三選一的框架
    # 2026-09-29修正：語氣要自然讓人安心，不要肉麻，（2026-10-03修正：不再要求句尾標記，來源看 source 欄位）
    # 2026-09-29再修正：實測發現AI會瞎掰導航資訊（「已經幫您規劃好路線」、
    # 「全程約20分鐘」這種完全編出來的具體路線/時間），系統根本沒有真的
    # 串接地圖或導航——這在安全情境下很危險，明確告訴AI它沒有即時地圖/
    # 導航/車輛位置資料，問到這類問題要老實說做不到、建議駕駛自己用手機
    # 或車上導航，不能編造任何具體地址、路線、距離、時間
    # 2026-09-29再新增：如果 app.py 已經用 nearby_stops_client 查到真實資料
    # （poi_context，例如附近加油站/休息站/超商的真實名稱地址），就把這份
    # 真實資料當作「唯一可以講的具體資訊」餵給AI，AI只能根據這份資料回答，
    # 不能自己再加油添醋編其他細節
    poi_note = ""
    if poi_context:
        poi_note = (
            f"\n系統剛剛查到的真實資料：「{poi_context}」。"
            "請根據這份真實資料回答，不要編造這份資料以外的任何細節。"
        )
    # 2026-10-05新增（主控實測）：駕駛問天氣時 AI 說「沒有天氣資訊」，其實判斷端每 5 分鐘都有查天氣與時段，
    # 只是沒餵給它；問咖啡時查不到咖啡廳，但手上有最近的超商。把這些「系統真的知道的環境資料」一併給 AI。
    if env_context:
        poi_note += f"\n系統目前知道的環境資料：「{env_context}」。可以引用，但同樣不要編造其他細節。"
    return (
        "你是車內的駕駛安全語音助理，正在跟駕駛對話，語氣自然、讓人安心，"
        "專業但親切，不要肉麻、不要過度親密（不要用「親愛的」之類的稱呼）。"
        "重要限制：除了系統明確提供給你的真實資料之外，"
        "你沒有其他即時地圖、導航或車輛位置資料，"
        "不能編造任何具體地址、路線、距離或預估時間。"
        "如果駕駛問的是需要即時導航/地圖資訊、而系統沒有提供對應真實資料，"
        "要老實說你沒有這個資料，建議駕駛自己使用手機或車上導航查詢。"
        f"{poi_note}\n"
        f"駕駛剛剛問：「{reply_text}」。\n"
        "請用一句簡短、親切口語化的中文回答。句子要在 25 字以內、一句話講完，不要加括號或來源標記。"
        "只回一句話，不要加任何解釋或前綴。"
    )


def answer_open_question_cloud(
    reply_text: str, poi_context: str | None = None, timeout: int = 12, env_context: str | None = None
) -> str:
    prompt = build_open_question_prompt(reply_text, poi_context=poi_context, env_context=env_context)
    return _try_cloud_models_in_order(prompt, timeout)


def build_environmental_prompt(rule_message: str) -> str:
    # 2026-09-29新增：環境問候（夜間/天氣提醒、路況良好問候）原本完全是
    # 固定範本、不呼叫任何AI。現在要讓它也能被AI潤飾，但用途完全不是
    # 「疲勞警示」，不能沿用 build_prompt 那套措辭，另外寫一個提示詞：
    # 把規則算出來的那句話當「素材」，讓AI用更自然的口吻重新講一次
    # 2026-09-29修正：語氣要自然讓人安心，不要肉麻，（2026-10-03修正：不再要求句尾標記，來源看 source 欄位）
    return (
        "你是車內的駕駛安全語音助理，語氣自然、讓人安心，專業但親切，"
        "不要肉麻、不要過度親密（不要用「親愛的」之類的稱呼）。"
        f"系統偵測到目前的路況資訊：「{rule_message}」。\n"
        "請用一句簡短、自然、親切口語化的中文提醒駕駛，意思要跟原本資訊一致。"
        "句子要在 25 字以內、一句話講完，不要加括號或來源標記。不要加任何解釋或前綴。"
    )


def generate_environmental_cloud(rule_message: str, timeout: int = 12) -> str:
    prompt = build_environmental_prompt(rule_message)
    return _try_cloud_models_in_order(prompt, timeout)
