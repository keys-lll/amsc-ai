import json
import math
import os
import threading
import functools
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeoutError
from datetime import datetime

from dotenv import load_dotenv

load_dotenv()

from flask import Flask, Response, g, has_request_context, jsonify, request, stream_with_context
import requests

from brain2.cloud_client import (
    answer_open_question_cloud,
    call_cloud_api,
    classify_reply_cloud,
    generate_environmental_cloud,
    generate_followup_cloud,
)
from brain2.conversation_agent import FOLLOW_UP_MESSAGE, decide_conversation_step
from brain2.decision import check_frequency_urgent, get_environmental_message, judge
from brain2.event_history import clear_history, record_detection
from brain2.intent_classifier import EMBED_TIMEOUT_SECONDS, classify
from brain2.fatigue_words import mask_negation_exceptions
from brain2.intent_safety import (
    DISMISS_MESSAGE,
    EMERGENCY_MESSAGE,
    IMPAIRED_MESSAGE,
    MICROSLEEP_MESSAGE,
    dismiss_check,
    emergency_check,
    microsleep_check,
    safety_override,
)
from brain2.local_client import (
    RK3588_LLM_URL,
    answer_open_question_local,
    answer_open_question_local_stream,
    call_ollama,
    generate_environmental_local,
    generate_followup_local,
    get_reference_guideline,
    keep_generate_model_warm,
    warm_generate_model,
)
from brain2.nearby_stops_client import (
    OVERPASS_URLS,
    breaker_open,
    detect_poi_query,
    find_nearest_convenience_store,
    find_nearest_poi,
    find_nearest_poi_record,
    last_provider as poi_last_provider,
    trip_breaker,
)
from brain2.navigation import (
    ask_destination,
    is_distress,
    is_start_current_route_request,
    propose as propose_navigation,
    start as start_navigation,
    start_message as nav_start_message,
    is_acknowledgement,
    destination_from_record,
    handle_midway_change,
    handle_waiting_reply,
)
from brain2.reply_intent import classify_reply_detailed, classify_reply_racing, is_filler_reply
from brain2.semantic_search import get_embedding, keep_embedding_warm
from brain2.stt_normalize import normalize_stt
from brain2.responder import (
    answer_open_question,
    generate_environmental_message,
    generate_followup_message,
    generate_message,
)
from brain2.templates import template_message
from brain2.time_context import get_time_period
from brain2.weather_client import get_weather_context

# Flask 應用程式本體，等一下 Task 7 要跑真正的服務時，就是啟動這個 app
app = Flask(__name__)


@app.after_request
def _allow_cross_origin_requests(response):
    # 2026-09-24 新增：HMI隊友的App還沒做好，先用瀏覽器頁面（不同來源／port）
    # 自己測試語音對話——瀏覽器基於安全考量，預設會擋掉跨來源的API呼叫（CORS），
    # 加這個標頭放行。這是本機開發常見、安全的做法，正式的Android App本來就
    # 不受CORS限制（那是瀏覽器獨有的規則），所以這個設定不影響真正的HMI串接
    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"
    return response

# 「最新結果」存在一個普通的 Python 字典裡——這是最簡單的做法：
# /detect 把算好的結果寫進這裡，/status 直接把這裡的內容讀出來回傳，
# 兩支路由中間不用資料庫，靠這個字典當「共用的記憶」。
# reference 是給展示用的欄位，秀出這次 Local RAG 查到的安全準則
latest_result = {
    "has_alert": False,
    "message": "",
    "priority": "none",
    "source": "template",
    "reference": "",
    # 2026-09-23 新增：HMI隊友輪詢 /status 時，光靠 reference 有沒有內容
    # 只能間接猜「這是不是最終結果」，不夠明確。enhancing=True 代表背景加值
    # 還在跑（現在看到的可能還是快速路徑的範本），False 代表背景工作已經
    # 收尾（不管是成功寫入最終結果、還是版本過舊被放棄）
    "enhancing": False,
    # 2026-09-23 新增：天氣、時段獨立回傳給HMI，讓HMI可以自己決定怎麼呈現
    # （例如天氣圖示、時鐘），不用被綁死在 message 那句警示文字裡面。
    # weather 需要連網才查得到，斷網時維持空字串——這是「連上雲端才有」的
    # 具體展現；time_period（morning/afternoon/night）純本地運算，永遠有值
    "weather": "",
    "time_period": "",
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
}

# 視覺隊友傳來的資料，一定要包含這三個欄位，缺一個就視為格式錯誤
REQUIRED_FIELDS = {"signal_type", "detected", "duration_sec"}

# 2026-09-23 架構調整：/detect 分成「快速路徑」跟「背景加值」兩段。
# 快速路徑只做本地、不連網的運算（規則判斷＋頻率檢查），立刻用固定範本回應，
# 不讓視覺隊友的即時影像串流卡在等雲端/本地AI（那可能要10幾秒到快1分鐘）。
# 較慢、需要連網或呼叫AI的工作（雲端／本地AI潤飾警示文字與環境問候、RAG查準則、
# 用駕駛位置的天氣重新做規則判斷）。2026-10-02修正（最終審查 minor）：升級判斷早已改成
# 純規則（Local Agent 已移除），舊註解提到的 Local Agent 不再存在
# 丟到背景執行緒做，做完才更新 latest_result。
# _result_version：每次 /detect 都會遞增，背景執行緒完成時比對版本號，
# 如果版本已經被更新的請求蓋過去，就代表這筆背景結果太舊了，直接捨棄、不寫入，
# 避免「慢的舊結果」蓋掉「快的新結果」──這是跟視覺隊友的做法一致的即時性保護。
_result_lock = threading.Lock()
_result_version = 0

# 2026-09-28新增：alert那條背景（警示文字）自己的「這是第幾段episode」計數器，
# 跟上面 _result_version 分開——_result_version每次 /detect 都會遞增（連同一段
# episode持續發生時也會），如果alert背景拿它來比對，會導致「明明還是同一段
# urgent、只是攝影機又送了一次偵測」也被誤判成「過期」而丟棄結果。這個計數器
# 只在「真的開始一段新的alert episode」（等級轉折）時才遞增，同一段episode
# 持續多久、被偵測多少次，都不會讓正在跑的背景工作被判定過期
_alert_episode_version = 0

# 2026-09-28新增：urgent一旦觸發，至少維持這麼多秒才允許降級——避免駕駛才剛
# 閉眼觸發urgent警示，下一秒張開眼睛，狀態就立刻被沖回none，導致：
# (1) 背景加值好不容易在跑的雲端/本地結果，因為「episode已經結束」被當廢棄
# (2) 該接著問「還好嗎」的對話流程，也可能因為狀態已經變回none而被打斷
# 這個時間只維持「顯示/判斷用的priority」，不影響快速路徑本身的即時性
URGENT_HOLD_SECONDS = 15
_urgent_hold_until = 0.0
# 連續 urgent 警示之間至少間隔 25 秒，避免駕駛剛解除警示又立刻重複彈出
URGENT_COOLDOWN_SECONDS = 25
_last_urgent_episode_at = 0.0
# 2026-10-03必修（判斷端 4）：大腦①超過這麼多秒沒送任何 /detect 就視為「看不到駕駛」，urgent 不自動降級
BRAIN1_STALE_SECONDS = 5

# 2026-10-01新增（設計文件A-5）：可注入的時鐘。測試要驗證「15秒維持期過了」，
# 不能真的sleep 15秒，所以把time.monotonic包成模組變數讓測試monkeypatch
_clock = time.monotonic

# 2026-10-01新增（A-5）：記住最近一次/detect「不打折扣」的即時判斷。實測確認：
# 維持期過期原本只在/detect裡檢查，但大腦①同狀態會被去重不再送，駕駛恢復後
# 畫面會永遠卡在urgent。/status要能自己判斷「維持期過了、該降到哪一級」
_last_raw_priority = "none"

# 2026-09-28新增：記住目前顯示的這段episode是「哪一種訊號類型」觸發的
# （drowsiness/yawning/inattention）。單靠「等級有沒有變」判斷是不是新episode
# 不夠——維持機制生效期間，如果換了一個不同的訊號類型也達到urgent（例如
# 先分心未看路維持著，後來又真的閉眼超過門檻），這也該算是新的一段episode，
# 讓文字、背景加值都重新反映「現在真正發生的是什麼」，不能一直卡在第一個
# 觸發的訊號類型上
_current_alert_signal_type = ""

# 2026-09-29新增：防手震（debounce）——實機測試發現，攝影機連續偵測時
# 訊號類型會在極短時間內來回跳動（例如分心/閉眼交替出現，可能只是單張
# 影格的雜訊），如果「偵測到跟目前不同的訊號類型」就立刻當成新episode，
# 背景AI工作根本來不及跑完就被下一次雜訊判定過期丟棄，AI永遠白做工。
# 改成：偵測到不同的新訊號類型時，先記住這個「候選」，要連續偵測到
# SIGNAL_SWITCH_CONFIRM_COUNT次同一個新類型，才真正確認是新episode。
# 這段debounce期間，priority（urgent）跟警示音完全不受影響、一樣即時，
# 只有「該不該重打AI換一句新文字」這件事延遲一拍確認，用真實世界的
# 駕駛行為來看：真的閉眼、真的分心都會持續好幾秒，不會單張影格就消失，
# 這個延遲對實際體感影響很小
SIGNAL_SWITCH_CONFIRM_COUNT = 2
_pending_signal_type = ""
_pending_signal_count = 0

# 2026-09-29新增：同一種「急迫程度＋訊號類型」組合的AI生成結果快取——
# 這是跟防手震互補的優化：就算真的是新episode要重打AI，如果這個組合
# 之前已經成功生成過（例如這趟行程稍早也閉眼觸發過urgent），直接重用
# 快取結果，不用再花5-30秒重新問一次雲端/本地，AI只需要為「這趟行程
# 第一次遇到的狀況」付出等待時間，之後同樣狀況都是瞬間顯示。只快取
# 真的成功生成的內容（cloud/local），範本保底的不快取——那本來就是
# 瞬間算出來的，不快取才有機會下次運氣好真的打到AI成功
# 2026-10-02修正（最終審查 minor）：這個 dict 會被多個執行緒讀寫，但每個單一 dict
# 操作（get/set）在 CPython 是原子的、而且我們不做「先讀再寫」的複合更新，所以不另加鎖
_message_cache: dict[tuple[str, str], dict] = {}

# 2026-09-29新增：環境問候（夜間/天氣提醒、路況良好問候）現在也走AI潤飾，
# 用同一套「狀態不變就用快取，不重打AI」的邏輯——key是規則算出來的那句話
# 本身（只有固定幾種可能：夜間+壞天氣／單純夜間／單純壞天氣／路況良好），
# 只有這句話真的變了（代表天氣/時段真的轉換了）才會觸發新的AI呼叫，
# 沒變的話一直重用快取，不用每次背景執行緒跑就打一次AI
_environmental_message_cache: dict[str, dict] = {}

# 2026-10-01新增（設計文件§5）：HMI每10秒回報一次駕駛目前位置。之後天氣查詢、
# 週期性POI預抓、以及/respond沒夾帶座標時，都用這個最後位置；從沒收到過就是None，
# 下游各自退回寫死的預設座標（維持舊行為）
_last_location: dict | None = None

# 2026-10-01新增（設計文件§4）：給HMI連線面板用的狀態。cloud_available由週期性
# 情境更新（打Open-Meteo成功/失敗）與事件後加值（雲端真的生成成功）更新；
# local_llm_available由週期更新ping Ollama決定；_last_detect_at記最近一次
# /detect的時間，/status換算成「大腦①幾秒前還活著」
_cloud_available = False
_local_llm_available = False
_last_detect_at: float | None = None
# 2026-10-04新增（gauge_ready）：大腦①回報「疲勞儀表算好了沒」（開車前 60 秒或從未算出趨勢時為 False）。
# 沒資料時 fatigue_index 是 0，車機不能因此顯示綠色「清醒」，要顯示「計算中」。
# 尚未收到任何 /detect、或 /demo/reset 之後一律 False；/detect 沒帶這欄（舊版大腦①）視為 True。
# 不放進 latest_result：它是「大腦①最後回報的狀態」，不該被背景加值的 update 或警示邏輯碰到；受 _result_lock 保護
_gauge_ready = False
_last_cloud_check_at = ""


# 2026-10-02修正（計畫 2 最終審查 C2）：Gemini 斷路器。Gemini 被限流／逾時時，
# 每一層（分類、追問、開放回答）都會各傻等 25 秒。任何一次雲端失敗就「跳過雲端 120 秒」，
# 期間直接走本地。這跟 _cloud_available（網路通不通，30 秒探測會改它）是兩回事：
# 網路通但 Gemini 限流時探測仍會成功，所以探測／更新「不得」重設 _gemini_skip_until
GEMINI_BACKOFF_SECONDS = 120
_gemini_skip_until = 0.0


def _gemini_usable() -> bool:
    return False



def _note_gemini_failure() -> None:
    global _gemini_skip_until
    _gemini_skip_until = _clock() + GEMINI_BACKOFF_SECONDS
    print(f"[cloud] Gemini 失敗，{GEMINI_BACKOFF_SECONDS} 秒內跳過雲端")


def _on_hard_timeout(source: str) -> None:
    # responder 回報「某個候選撐滿 25 秒硬上限」：雲端才算 Gemini 失敗（I3a）
    if source == "cloud":
        _note_gemini_failure()


import brain2.responder as _responder_module  # noqa: E402

_responder_module.HARD_TIMEOUT_HOOK = _on_hard_timeout


def _with_breaker(cloud_fn):
    # 薄 wrapper：原函式拋任何例外就開斷路器再往外拋（讓 _try_in_order 照常記失敗）
    def wrapper(*args, **kwargs):
        try:
            return cloud_fn(*args, **kwargs)
        except Exception:
            _note_gemini_failure()
            raise

    return wrapper


def _note_cloud_result(ok: bool) -> None:
    # 2026-10-01新增（設計文件§4）：統一入口：任何地方確認了「雲端現在連得到/連不到」都從這裡更新，順便記時間
    global _cloud_available, _last_cloud_check_at
    with _result_lock:
        _cloud_available = False
        _last_cloud_check_at = datetime.now().isoformat(timespec="seconds")

# 2026-09-23 實測發現：真實使用情境下，攝影機每幾秒就送一次新偵測，
# 但AI生成可能要10幾秒到快1分鐘——新請求進來的速度比背景處理完的速度快，
# 導致每個背景結果一比對版本號就發現「已經有更新的請求」，永遠被丟棄、寫不進去。
# 加一個「背景忙碌中」旗標：已經有一個背景加值在跑時，新請求就不再多開一個，
# 等目前這個跑完，下一次 /detect 才會根據當下最新的訊號，觸發新的背景加值
_background_busy = False

# 2026-09-29新增：實機測試發現一個漏洞——一段新episode被確認的那一刻，
# 如果前一段episode的背景工作還在忙（雲端+本地最壞情況要跑到快1分鐘），
# 新episode當下搶不到名額（should_start_background=False），但原本的邏輯
# 沒有任何「補跑」機制，之後同一段episode持續發生時is_new_episode都是False，
# 永遠不會再觸發，等於這段episode從此註定卡在快速範本、沒機會被AI加值。
# 加這兩個變數記住「還欠一次背景工作」跟「要用什麼參數跑」，前一段忙碌
# 結束、旗標空出來的下一次 /detect，就會補跑這次被錯過的加值
_alert_needs_background = False
_pending_background_args: tuple[str, bool, float] | None = None

# 給測試用：記住最後一次啟動的背景執行緒，測試可以呼叫 .join() 確定性地
# 等它真的跑完，再去檢查 /status，不用用猜的等幾秒（那樣既慢又不穩定）
_last_background_thread: threading.Thread | None = None

# 2026-09-24新增：「環境問候」（天氣/時段，priority=="none"時，不用呼叫任何AI）
# 用獨立的忙碌旗標，跟「警示文字生成」（需要問雲端/本地AI）的 _background_busy
# 分開，不共用同一個名額。原因：雲端優先規則生效後，警示文字那條背景工作
# 會老實等雲端回應（可能要等到25-30秒），如果兩者共用同一個忙碌鎖，這段
# 等待期間環境問候會完全被卡住排不上隊，天氣/時段長時間顯示不出來
_environmental_busy = False
_last_environmental_thread: threading.Thread | None = None

# 2026-09-23 新增：/respond 支援多輪對話（意圖含糊時主動追問），需要記住
# 「目前對話進行到第幾輪」。跟 latest_result 一樣是單一全域狀態，不用分
# session／帳號——這台車同一時間只會有一位駕駛在跟agent對話。用獨立的鎖
# （不跟 _result_lock 共用），因為保護的是不同的資料，沒必要互相卡住
_conversation_lock = threading.Lock()
_conversation_turn = 0

# 2026-09-23 新增：「延伸模式」——駕駛可以繼續問更多問題（例如「休息站還有多遠」），沒有輪數上限。
# 2026-10-02修正（計畫 2 最終審查 minor）：現在進入條件是「本地分類器判出 question」（§3.4），
# 不再是「雲端判出 need_rest/fine」；回答者雲端可用為 Gemini、否則 Ollama。這個旗標不會自己過期，靠 /detect 偵測到
# 「新的urgent事件」時主動重置（見 detect() 函式），代表一段全新的狀況發生了，
# 不能讓舊的延伸對話一直卡著、混進新事件的確認流程裡
_conversation_extended = False

# 2026-10-02新增（導航）：「等待導航確認」狀態。_nav_pending 是已提議、等駕駛回答的
# destination 物件（None = 沒在等）；_nav_turns 是等待期間已經回了幾輪。跟上面兩個
# 變數一樣受 _conversation_lock 保護，/detect 偵測到新的 urgent 事件時一併重置——
# 舊事件的提議不能混進新事件的對話（駕駛可能早就停好車、換了一段旅程）
_nav_pending: dict | None = None
# 記住目前地圖畫面上顯示的路線目的地（即使提議逾時或有新警示也不清空，僅在明確取消或 demo reset 時清掉），
# 讓駕駛說「幫我導航」時可以直接導航到畫面上目前出現的路線
_last_route_destination: dict | None = None
_nav_turns = 0
# 2026-10-02新增（導航 fix round 1）：剛問過「要改去哪裡？」，下一句當換類型／地名解析
_nav_asking = False
# 2026-10-02新增（導航 fix round 2）：狀態版本號與時間戳。
#   _nav_version：每次寫入 +1。/respond 先讀（鎖內）、算（鎖外，要查網路）、再寫（鎖內），
#     寫回時若版本變了（例如 /detect 剛好重置、或另一個 /respond 先寫），就放棄這次寫入——
#     不把網路查詢放進鎖裡，是因為會讓 /detect 被卡住最久 8 秒。
#   _nav_since：目前提議／追問建立的時間，超過 NAV_WAIT_TIMEOUT_SECONDS 駕駛都沒回就靜默放掉，
#     免得過期的提議（駕駛早就停好車）下次講「好」時突然開始導航
_nav_version = 0
_nav_since = 0.0
NAV_WAIT_TIMEOUT_SECONDS = 90
# 2026-10-03修正（終審 I-5／駕駛實測）：/respond 上「等地圖」的總上限改成 3 秒（原本 8 秒，且各路徑
# 各自疊加，實測動輒 8–20 秒）。逾時一律退回舊的一句話建議；背景執行緒會繼續把結果填進統一快取，
# 下一次就是快取命中
NAV_LOOKUP_TIMEOUT_SECONDS = 3
# 同一個 pending 提議被「又說累」重提議超過幾次，就收尾成保底安全訊息＋警示音（終審 C-1）
NAV_MAX_REPROPOSALS = 2
_nav_reproposals = 0
# 2026-10-03修正（駕駛實測 D-1）：本 episode 是否已經回過 need_rest／fine。為 True 時，駕駛單說
# 「好／知道了」是客套，回「好的，請小心駕駛。」收尾，不再當新句子送分類去追問
_episode_answered = False
ACK_MESSAGE = "好的，請小心駕駛。"


# 2026-10-03修正（最終體檢 M2）：/respond 是駕駛開口說話後「等著聽答案」的互動路徑，
# 不能像背景加值那樣老實等 25 秒。三個數字：
#   INTERACTIVE_AI_TIMEOUT_SECONDS：雲端／Ollama 任何「單次」呼叫最多等 2.5 秒；
#   RESPOND_BUDGET_SECONDS：整個 /respond 花在「等 AI＋等地圖」的總預算（各階段都從剩餘預算扣，
#     用完就直接走固定句），所以即使雲端、Ollama 全部卡死，也在約 4 秒內回話（HMI readTimeout 是 30 秒）；
#   POI_RETRY_TIMEOUT_SECONDS：地圖逾時後「再試一次」（這時斷路器已開，只會走快取／離線備援，毫秒級）的上限。
INTERACTIVE_AI_TIMEOUT_SECONDS = 2.5
RESPOND_BUDGET_SECONDS = 3.4
POI_RETRY_TIMEOUT_SECONDS = 0.3
# 離線／雲端逾時又查不到資料時，開放問答的固定句（取代原本含糊的「沒辦法回答」）
OFFLINE_ANSWER_MESSAGE = "我現在查不到，請用車上導航。"


def _with_limits(fn, *args, **kwargs):
    # 呼叫 fn 時附上「單次 2.5 秒、剩餘總預算」兩個限制。只在 fn 的簽名收得下 timeout／budget（或有 **kwargs）時才附，
    # 這樣 responder 的真函式拿得到限制，而測試用的簡化假函式（沒有這兩個參數）照常能用
    import inspect

    try:
        params = inspect.signature(fn).parameters
        accepts = "timeout" in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    except (TypeError, ValueError):
        accepts = False
    if accepts:
        kwargs.update(timeout=INTERACTIVE_AI_TIMEOUT_SECONDS, budget=_remaining_budget())
    return fn(*args, **kwargs)


def _remaining_budget() -> float:
    # 這次 /respond 還剩多少秒的預算；不在請求裡（例如單元測試直接呼叫）就給滿額
    if not has_request_context() or not hasattr(g, "respond_started"):
        return RESPOND_BUDGET_SECONDS
    return max(0.0, RESPOND_BUDGET_SECONDS - (time.monotonic() - g.respond_started))


def _note_timing(name: str, started: float) -> None:
    # 2026-10-03修正（修正輪 Minor）：決策 log 的 timings 以前沒人填。各階段（classify／poi／ai）耗時記在這裡
    if has_request_context() and hasattr(g, "decision"):
        g.decision.setdefault("timings", {})[name] = time.monotonic() - started


def _note(**fields) -> None:
    # 把這次決策的線索記在 g.decision，/respond 結尾那一行 log 一次印出（M5）；不在請求裡就忽略
    if has_request_context() and hasattr(g, "decision"):
        g.decision.update(fields)


def _call_with_deadline(fn, timeout=None):
    # 在小執行緒裡跑 fn，最多等 timeout 秒（預設 NAV_LOOKUP_TIMEOUT_SECONDS，呼叫時才讀，測試才改得動）。
    # 逾時代表 Overpass 此刻太慢 → 開斷路器（120 秒內不再現場查），並往外丟 FutureTimeoutError；
    # 執行緒不等它，讓它自己收尾並把結果寫進快取
    wait = NAV_LOOKUP_TIMEOUT_SECONDS if timeout is None else timeout
    executor = ThreadPoolExecutor(max_workers=1)
    try:
        return executor.submit(fn).result(timeout=max(0.0, wait))
    except FutureTimeoutError:
        trip_breaker("地圖查詢逾時")
        raise
    finally:
        executor.shutdown(wait=False)


def _poi_log_value(poi) -> str:
    # 2026-10-05新增（Google Places）：決策 log 的 poi= 欄位顯示「哪家地圖／怎麼拿到的」，例如 google/live、osm/cache、
    # fallback/fallback；查不到就是 none。poi 可以是 _PoiText（字串版）或 record dict（結構化版）
    if not poi:
        return "none"
    if isinstance(poi, dict):
        provider, origin = poi.get("provider", "osm"), poi.get("origin", "live")
    else:
        provider, origin = getattr(poi, "provider", "osm"), getattr(poi, "origin", "live")
    return f"{provider}/{origin}"


def _poi_call(fn, timeout=None):
    # 2026-10-03修正（最終體檢 M3／I-1）：地圖查詢逾時（3 秒）時，_call_with_deadline 已經把斷路器打開，
    # 這一刻再同步呼叫一次 fn，會直接走「快取 → 離線備援」（毫秒級，不再碰網路）。
    # 原本逾時就直接放棄，第一個遇到慢網路的駕駛等 3 秒只拿到通用句，要等「下一次請求」才吃到備援。
    # 再試也設一個很短的上限（POI_RETRY_TIMEOUT_SECONDS），免得 fn 本身出問題時又拖慢；失敗的例外照常往外丟
    try:
        return _call_with_deadline(fn, timeout)
    except FutureTimeoutError:
        return _call_with_deadline(fn, POI_RETRY_TIMEOUT_SECONDS)


def _lookup_rest_stop(lat, lon):
    # 先找真正的休息站，沒有再退超商；兩個查詢「依序」做（同一時間只打 1 個 Overpass 請求），
    # 命中統一快取（背景預抓已暖）時瞬間回來。任何例外往外丟，由呼叫端退回舊行為
    # 2026-10-03修正（fix round 2, I-C）：每個類型各自 try/except——休息站查詢失敗（斷路器開著、
    # 別的請求正在打 Overpass）不能害已經快取好的超商也用不到
    for poi_type in ("rest_area", "convenience"):
        try:
            record = find_nearest_poi_record(poi_type, lat=lat, lon=lon)
        except Exception:
            continue
        if record:
            return record
    return None


def _nav_reset_locked() -> None:
    # 呼叫端必須已持有 _conversation_lock
    global _nav_pending, _nav_turns, _nav_asking, _nav_version
    global _nav_reproposals
    _nav_pending = None
    _nav_turns = 0
    _nav_asking = False
    _nav_reproposals = 0
    _nav_version += 1


def _nav_set_locked(pending, turns, asking) -> None:
    # 呼叫端必須已持有 _conversation_lock；提議／追問狀態有變才更新計時起點
    global _nav_pending, _nav_turns, _nav_asking, _nav_version, _nav_since, _nav_reproposals
    if pending is not _nav_pending:
        _nav_reproposals = 0  # 新的提議，重提議次數重算
    if pending is not _nav_pending or asking != _nav_asking:
        _nav_since = time.monotonic()
    _nav_pending = pending
    _nav_turns = turns
    _nav_asking = asking
    _nav_version += 1


def _weather_for_current_location() -> str:
    # 2026-10-01新增（設計文件§6）：有HMI回報的位置就查那裡的天氣；沒有就不帶參數呼叫
    # （維持舊行為，也讓既有測試裡不收參數的假函式照樣能用）
    with _result_lock:
        last = _last_location
    if last is None:
        return get_weather_context()
    return get_weather_context(lat=last["lat"], lon=last["lon"])


def _enhance_alert_in_background(version: int, signal_type: str, detected: bool, duration_sec: float) -> None:
    global _background_busy, _alert_needs_background, _last_background_thread
    try:
        _enhance_alert_in_background_body(version, signal_type, detected, duration_sec)
    finally:
        # 不管這次背景工作最後是正常寫入、還是因版本過舊被丟棄，
        # 都要把旗標放掉，下一次 /detect 才有機會再觸發新的背景加值
        restart_args = None
        with _result_lock:
            _background_busy = False
            # 2026-10-03修正（駕駛實測 D-6）：normal 的背景工作還在跑時 urgent 升級進來，
            # urgent 的「欠帳」搶不到名額；原本要等「下一次 /detect」才補跑，但大腦①對相同
            # 狀態會去重不再送，urgent 就永遠停在範本（實測至少 10 秒 source=template、
            # enhancing=false）。改成背景工作結束時（這裡）立刻檢查有沒有欠帳，有就馬上以
            # urgent 的參數重新生成一次，不依賴下一次 /detect
            if _alert_needs_background and _pending_background_args is not None and latest_result["priority"] != "none":
                _background_busy = True
                _alert_needs_background = False
                restart_args = (_alert_episode_version, *_pending_background_args)
            latest_result["enhancing"] = _background_busy or _environmental_busy
        if restart_args is not None:
            _last_background_thread = threading.Thread(
                target=_enhance_alert_in_background,
                args=restart_args,
                daemon=True,
                name=f"agent-enhance-{restart_args[0]}-restart",
            )
            _last_background_thread.start()


def _enhance_alert_in_background_body(
    version: int, signal_type: str, detected: bool, duration_sec: float
) -> None:
    # 這條路只會在 fast_priority 不是 none 時被觸發（見 detect()），
    # 也就是 detected 一定是 True，judge() 不可能再算出 none，
    # 不用再處理「環境問候」那個分支——那條已經獨立分出去了
    # 2026-10-02修正（最終審查 I2）：先查「駕駛目前位置」的天氣，judge 用它判斷
    # （原本 judge 不帶 weather 會自己查寫死座標的天氣，跟 HMI 回報的位置脫節），
    # 同一個值最後也寫進 latest_result["weather"]，不再查第二次
    try:
        weather = _weather_for_current_location()
    except Exception:
        weather = ""
    priority = judge(signal_type=signal_type, detected=detected, duration_sec=duration_sec, weather=weather)

    # 頻率檢查很快（純本地運算），快速路徑已經做過一次，這裡重算一次
    # 是為了跟這次「用真天氣算出來的judge結果」合併，取兩者較嚴重的那個
    if priority != "urgent" and check_frequency_urgent(signal_type):
        priority = "urgent"

    # 2026-10-01移除（設計文件A-8）：原本這裡會再問本地Ollama一次「要不要從normal
    # 升級成urgent」，一次要等好幾秒到20秒、而且判斷不穩定。依藍圖§1.1，急迫程度
    # 完全由上面的規則（judge＋頻率檢查）決定；之後若要用大腦①的confidence加嚴，
    # 在judge裡加規則，不再問LLM

    # 2026-09-29新增：同一種「急迫程度＋訊號類型」組合，這趟行程只要成功
    # 生成過一次，就直接重用快取，不用每次都重新花5-30秒問雲端/本地。
    # 跟防手震互補：防手震減少「誤觸發新episode」的次數，快取則是「真的
    # 是新episode，但這個組合之前已經問過」時的加速
    cache_key = (priority, signal_type)
    cached = _message_cache.get(cache_key)
    # 2026-10-02修正（最終審查 I5）：離線時，cloud 來源的快取視為未命中——
    # 否則斷網後HMI仍顯示「雲端語音」，demo 看不出切換；走現場生成時雲端會失敗、
    # 退到本地，標籤才會正確變成「本地語音」
    if cached is not None and cached["source"] == "cloud" and not _cloud_available:
        cached = None
    called_generate = False
    if cached is not None:
        generated = cached
    else:
        called_generate = True
        # 依賴注入：把 call_cloud_api、call_ollama 這兩個函式本身傳進去，
        # generate_message 完全不用知道這兩個函式內部怎麼運作
        generated = generate_message(
            priority=priority,
            signal_type=signal_type,
            cloud_fn=None,
            local_fn=call_ollama,
        )
        # 只快取真的成功生成的內容（cloud/local），範本保底不快取——
        # 那本來就是瞬間算出來的，不快取才有機會下次運氣好真的打到AI成功
        # 2026-10-02修正（最終審查 N2）：離線走 I5 的未命中路徑時，本地結果不能蓋掉
        # 已存在的 cloud 條目，否則重新連線後這個 key 一整趟都只剩「本地語音」
        if generated["source"] == "cloud" or cache_key not in _message_cache or _message_cache[cache_key]["source"] != "cloud":
            if generated["source"] in ("cloud", "local"):
                _message_cache[cache_key] = generated

    # 2026-10-01新增（§4）：真的從雲端拿到結果＝雲端此刻連得到
    # 2026-10-02修正（最終審查 C1）：只有「這次真的呼叫了 generate_message」且結果是雲端
    # 才翻旗標；快取命中沒有碰網路，不能拿舊的 cloud 結果證明現在連得到
    if called_generate and generated["source"] == "cloud":
        _note_cloud_result(True)

    reference = get_reference_guideline(signal_type) if priority != "none" else ""

    # 時段每次背景加值都重新算一次，讓HMI隨時能拿到最新的即時資訊。
    # （天氣在函式開頭已經查過；weather是「錦上添花」，查不到就是空字串）
    time_period = get_time_period(datetime.now().hour)

    global _urgent_hold_until, _last_raw_priority
    with _result_lock:
        # 2026-09-28改成比對 _alert_episode_version，不是 _result_version：
        # 只有「真的開始了一段新的alert episode」才會判定過期丟棄，同一段
        # episode持續被偵測到（甚至urgent維持期間駕駛時醒時睡），版本號都不會
        # 變，這次背景工作的結果依然算數，不會被誤丟
        if version != _alert_episode_version:
            return
        # 2026-10-02修正（最終審查 I3）：背景用真天氣把 normal 升成 urgent（例如雨天打哈欠）
        # 時，要讓它成為「正式的」urgent 狀態——否則 /status 的 A-5 檢查看到
        # 「顯示 urgent、最近一次即時判斷卻不是 urgent、維持期也沒設」就會立刻降級，
        # 升級等於白做。這裡補上維持期與 _last_raw_priority，之後大腦①送恢復的 /detect
        # 會把 _last_raw_priority 改回去，維持期過了自然降級
        # 2026-10-02修正（最終審查 N1）：升級只在「目前真的是 normal」時才成立。
        # 若駕駛在背景跑的期間已經恢復（目前是 none），這個升級是過期的：寫進去會把
        # _last_raw_priority 設成 urgent、又設了維持期，/status 永遠降不下來，而大腦①
        # 只在狀態改變時才重送，urgent 會卡死在已恢復的駕駛身上。所以直接丟棄這次結果
        if priority == "urgent" and latest_result["priority"] == "none":
            return
        if priority == "urgent" and latest_result["priority"] == "normal":
            _urgent_hold_until = _clock() + URGENT_HOLD_SECONDS
            _last_raw_priority = "urgent"
        latest_result.update(
            {
                "has_alert": priority != "none",
                "message": generated["message"],
                "priority": priority,
                "source": generated["source"],
                "reference": reference,
                "weather": weather,
                "time_period": time_period,
            }
        )


def _enhance_environmental_in_background(version: int) -> None:
    global _environmental_busy
    try:
        _enhance_environmental_in_background_body(version)
    finally:
        with _result_lock:
            _environmental_busy = False
            latest_result["enhancing"] = _background_busy or _environmental_busy


def _enhance_environmental_in_background_body(version: int) -> None:
    # 2026-09-24從 _enhance_alert_in_background_body 拆出來獨立的一條路：
    # 完全沒偵測到疲勞訊號時，檢查一次環境條件（黑夜／壞天氣），這條路徑
    # 跟「有沒有偵測到疲勞」無關，是獨立觸發的——用自己獨立的忙碌旗標，
    # 才不會被警示文字那邊「耐心等雲端」的背景工作卡住，導致天氣/時段
    # 長時間顯示不出來
    # 2026-10-02修正（最終審查 I2）：環境問候也用駕駛位置的天氣，先查一次、
    # 規則判斷與 latest_result["weather"] 共用同一個值
    try:
        weather = _weather_for_current_location()
    except Exception:
        weather = ""
    rule_message, is_alert = get_environmental_message(weather=weather)
    priority = "normal" if is_alert else "none"

    # 2026-09-29新增：現在這句話也走AI潤飾，但只在「這個規則產生的狀態
    # 真的變了」才重打——用rule_message本身當快取key（只有固定幾種可能），
    # 沒變就直接重用快取，不用每次背景執行緒跑都打一次AI
    cached = _environmental_message_cache.get(rule_message)
    # 2026-10-02修正（最終審查 I5）：同警示快取，離線時不使用 cloud 來源的快取
    if cached is not None and cached["source"] == "cloud" and not _cloud_available:
        cached = None
    if cached is not None:
        generated = cached
    else:
        generated = generate_environmental_message(
            rule_message,
            cloud_fn=None,
            local_fn=generate_environmental_local,
        )
        # 2026-10-02修正（最終審查 N2）：同警示快取，本地結果不覆蓋既有 cloud 條目
        if generated["source"] == "cloud" or rule_message not in _environmental_message_cache or _environmental_message_cache[rule_message]["source"] != "cloud":
            if generated["source"] in ("cloud", "local"):
                _environmental_message_cache[rule_message] = generated

    time_period = get_time_period(datetime.now().hour)

    with _result_lock:
        if version != _result_version:
            return
        latest_result.update(
            {
                "has_alert": priority != "none",
                "message": generated["message"],
                "priority": priority,
                "source": generated["source"],
                "reference": "",
                "weather": weather,
                "time_period": time_period,
            }
        )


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
# 2026-10-02修正（計畫 2 最終審查 C1）：加 toilets——問廁所是常見問題，沒預抓會變成同步現查
PREFETCH_POI_TYPES = ("convenience", "fuel", "rest_area", "toilets")

# 2026-10-02修正（最終審查 minor）：同 _message_cache——多執行緒讀寫，但每個 dict
# 操作在 CPython 是原子的，所以不另加鎖
_cached_pois: dict[str, str] = {}
_prewarm_thread: threading.Thread | None = None
_refresh_thread: threading.Thread | None = None
_probe_thread: threading.Thread | None = None
_warmup_thread: threading.Thread | None = None


def prewarm_caches(cloud_fn=None, local_fn=None, env_cloud_fn=None, env_local_fn=None) -> int:
    """把6種警示組合＋4種環境句先生成好。回傳這次真的新增進快取的筆數（可重複呼叫）。"""
    cloud_fn = None
    env_cloud_fn = None
    # 2026-10-02修正（最終審查 I5）：預熱只用雲端（規格§1.2：預熱用Gemini）。
    # 原本會帶本地Ollama當退路，離線開機會連跑10次Ollama搶CPU、還把本地句子
    # 當成「預熱成功」存進快取。local_fn/env_local_fn 參數保留相容但一律忽略
    local_fn = None
    env_local_fn = None
    added = 0
    saw_cloud = False
    prewarm_started = time.monotonic()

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
    # 2026-10-03修正（最終體檢 M5）：預熱結果印一行（成功幾句／總共幾句、花多久、這次有沒有真的碰到雲端）
    total = len(PREWARM_PRIORITIES) * len(PREWARM_SIGNALS) + len(PREWARM_ENVIRONMENT_CASES)
    print(
        f"[prewarm] 本次新增 {added} 句，快取共 {len(_message_cache) + len(_environmental_message_cache)}/{total} 句"
        f"，耗時 {time.monotonic() - prewarm_started:.1f}s，雲端{'有回應' if saw_cloud else '沒有回應'}"
    )
    # 2026-10-02修正（計畫 2 最終審查 I3）：冷啟動——第一次 classify 要載入 sklearn、
    # 還要 Ollama 把 bge-m3 載進記憶體，駕駛第一句話會多等好幾秒。開機時先跑一次暖機
    try:
        classify("沒事")
    except Exception:
        pass
    return added


def _ping_ollama(timeout: float = 1.0) -> bool:
    # 只問Ollama「你活著嗎」（列模型清單），不做任何生成；1秒內沒回就當不在
    try:
        response = requests.get(RK3588_LLM_URL + "/api/tags", timeout=timeout)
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
    # 2026-10-03新增（M5）：每次情境更新印一行摘要（天氣／雲端探測／各類 POI 預抓成功數／Ollama）
    print(
        f"[refresh] cloud={'ok' if summary['cloud_ok'] else 'down'} weather={'ok' if summary['weather'] else 'none'} "
        f"pois={len(summary['pois'])}/{len(PREFETCH_POI_TYPES)} ollama={'up' if alive else 'down'} "
        f"breaker={'open' if breaker_open() else 'closed'}"
    )
    return summary


# 2026-10-02修正（最終審查 I6）：連線探測獨立成30秒一次的迴圈，不併進300秒的情境更新。
# 原因：HMI 連線面板（雲端／本地AI是否可用）要在幾十秒內反映斷網／恢復，demo 時拔網路線
# 等5分鐘才變燈不可接受；但天氣與POI預抓不需要那麼勤（打免費API、Overpass鏡像站，
# 太頻繁會被限流），所以兩件事拆開：探測只做最輕的兩個請求（HEAD＋ping），情境更新維持300秒
CONNECTIVITY_PROBE_SECONDS = 30


def _probe_internet() -> bool:
    # 預設的雲端探針：對天氣API主機送一個 HEAD（不下載內容），3秒內有回應就當連得到，
    # 任何例外（DNS失敗、逾時、被拒）都當連不到——探針本身絕不往外拋
    try:
        requests.head("https://api.open-meteo.com", timeout=3)
        return True
    except Exception:
        return False


def probe_connectivity_once(http_probe=None, ollama_ping=None) -> dict:
    """做一次連線探測：更新雲端／本地AI旗標。探針可注入，方便測試不碰真網路。"""
    global _local_llm_available
    http_probe = http_probe or _probe_internet
    ollama_ping = ollama_ping or _ping_ollama
    try:
        cloud_ok = bool(http_probe())
    except Exception:
        cloud_ok = False
    # _note_cloud_result 自己會拿 _result_lock（非可重入），所以一定要在鎖外呼叫
    _note_cloud_result(cloud_ok)
    try:
        ollama_ok = bool(ollama_ping())
    except Exception:
        ollama_ok = False
    with _result_lock:
        _local_llm_available = ollama_ok
    if ollama_ok:
        # 2026-10-02修正（計畫 2 最終審查 I3）：Ollama 閒置 5 分鐘會卸載 bge-m3，每 30 秒碰一次讓它留在記憶體。
        # 2026-10-05修正（整合③）：原本用 get_embedding("ping")，但它有 lru_cache，第一次之後不會真的打 Ollama，
        # 保溫是假的。改用 keep_embedding_warm：每次都真的送請求、帶 keep_alive=30m，模型才會一直在。
        try:
            keep_embedding_warm(timeout=EMBED_TIMEOUT_SECONDS)
        except Exception:
            pass
        # 2026-10-05修正（第二輪比較 debug #4）：Qwen3.5-2B 原本只在開機暖一次，閒置超過 keep_alive（30 分鐘）
        # 沒人問問題就會被卸載，之後第一句又要等冷啟動。每 30 秒順便「只載入不生成」地碰一次，計時器就一直重算
        try:
            keep_generate_model_warm()
        except Exception:
            pass
    return {"cloud": cloud_ok, "ollama": ollama_ok}


def _probe_loop() -> None:
    while True:
        try:
            probe_connectivity_once()
        except Exception as error:
            print(f"[background] 連線探測失敗：{type(error).__name__}: {error}")
        time.sleep(CONNECTIVITY_PROBE_SECONDS)


def _refresh_loop() -> None:
    while True:
        try:
            refresh_context_once()
        except Exception as error:
            print(f"[background] 情境更新失敗：{type(error).__name__}: {error}")
        time.sleep(REFRESH_INTERVAL_SECONDS)


def startup_summary(ollama_up: bool | None = None) -> str:
    state = "unknown" if ollama_up is None else ("up" if ollama_up else "down")
    return f"[config] AI=RK3588-Qwen local-only service={state}"



def warm_local_models(generate_warm=None, embed_warm=None, ollama_ping=None) -> dict:
    """開機時把 Qwen3.5-2B 與 bge-m3 都載進記憶體（2026-10-05 整合③，借自隊友版本的開機暖機）。

    為什麼：斷網 demo 第一句話如果要等 Qwen3.5-2B 冷啟動 40 秒，3.4 秒的互動預算一定超時、直接退回範本句，
    看起來就像「本地 AI 沒用」。先在背景載好，第一句就能 1 秒多回答。Ollama 沒開就什麼都不做。
    """
    generate_warm = generate_warm or warm_generate_model
    embed_warm = embed_warm or keep_embedding_warm
    ollama_ping = ollama_ping or _ping_ollama
    result = {"generate": False, "embed": False}
    if not ollama_ping():
        print("[warmup] Ollama 未啟動，跳過本地模型暖機")
        return result
    started = time.monotonic()
    for name, fn in (("embed", embed_warm), ("generate", generate_warm)):
        try:
            result[name] = bool(fn())
        except Exception as error:
            print(f"[warmup] {name} 暖機失敗：{type(error).__name__}: {error}")
    print(f"[warmup] Qwen3.5-2B={'ok' if result['generate'] else 'fail'} bge-m3={'ok' if result['embed'] else 'fail'} "
          f"({time.monotonic() - started:.1f}s)")
    return result


def start_background_services() -> None:
    """只在正式啟動時呼叫：本地模型暖機＋預熱一次＋每300秒情境更新＋每30秒連線探測。測試不呼叫。"""
    global _prewarm_thread, _refresh_thread, _probe_thread, _warmup_thread
    print(startup_summary(_ping_ollama()))
    # 2026-10-05新增（整合③）：第四條 daemon 執行緒，開機就把本地模型載好
    _warmup_thread = threading.Thread(target=warm_local_models, name="local-warmup", daemon=True)
    _warmup_thread.start()
    _prewarm_thread = threading.Thread(target=prewarm_caches, name="prewarm", daemon=True)
    _prewarm_thread.start()
    _refresh_thread = threading.Thread(target=_refresh_loop, name="context-refresh", daemon=True)
    _refresh_thread.start()
    # 2026-10-02修正（最終審查 I6）：第三條 daemon 執行緒，每30秒探測一次連線狀態
    _probe_thread = threading.Thread(target=_probe_loop, name="connectivity-probe", daemon=True)
    _probe_thread.start()


# 2026-10-05新增（debug #1）：輔助欄位的寬鬆轉換。壞值回 0.0 並把欄位名記進 rejected（給呼叫端計數），不丟例外
_aux_field_rejects = 0


def _aux_number(value, name: str, rejected: list[str]) -> float:
    if value is None:
        return 0.0
    if isinstance(value, bool):
        rejected.append(name)
        return 0.0
    try:
        number = float(value)
    except (TypeError, ValueError):
        rejected.append(name)
        return 0.0
    if not math.isfinite(number):
        rejected.append(name)
        return 0.0
    return number


def _note_aux_rejected(fields: list[str]) -> None:
    global _aux_field_rejects
    _aux_field_rejects += 1
    # 只印欄位名不印值：值可能是任意字串
    print(f"[detect] 輔助欄位不合格、當沒送處理：{sorted(set(fields))}（累計 {_aux_field_rejects} 次）")


@app.route("/detect", methods=["POST"])
def detect():
    global _result_version, _alert_episode_version, _urgent_hold_until, _current_alert_signal_type
    global _background_busy, _environmental_busy, _conversation_turn, _conversation_extended, _episode_answered
    global _pending_signal_type, _pending_signal_count
    global _alert_needs_background, _pending_background_args
    global _last_raw_priority, _last_detect_at, _gauge_ready, _last_urgent_episode_at
    # get_json(silent=True)：如果視覺隊友傳來的根本不是合法的 JSON，
    # 不要讓程式直接報錯崩潰，改成拿到 None，我們自己接手處理
    data = request.get_json(silent=True) or {}

    # 用集合的減法，一次檢查「該有的欄位裡，缺了哪些」
    missing = REQUIRED_FIELDS - data.keys()
    if missing:
        return jsonify({"error": f"missing fields: {sorted(missing)}"}), 400

    signal_type = data["signal_type"]
    detected = data["detected"]
    duration_sec = data["duration_sec"]

    # 2026-10-03必修（判斷端 3）：duration_sec 是安全欄位，嚴格檢查：
    #  - 不是有限數字或小於 0 → 回 400（負的持續時間沒有物理意義，寧可讓視覺端看到錯誤也不要默默吞掉）
    try:
        duration_value = float(duration_sec)
    except (TypeError, ValueError):
        return jsonify({"error": "duration_sec must be a number"}), 400
    if isinstance(duration_sec, bool) or not math.isfinite(duration_value):
        return jsonify({"error": "duration_sec must be a finite number"}), 400
    if duration_value < 0:
        return jsonify({"error": "duration_sec must be >= 0"}), 400

    # 2026-10-05修正（第二輪比較 debug #1）：輔助欄位（confidence／fatigue_index／gauge_ready）只影響儀表顯示，
    # 壞掉時**不再整筆回 400**——否則視覺端一個顯示欄位出錯，閉眼警示會連帶被丟掉（同學版還會讓相機程序結束）。
    # 做法：壞的輔助欄位當「沒送」處理並記一個計數；超界的數字夾到合法範圍（顯示值夾住比拒收友善）。
    aux_rejected: list[str] = []
    confidence = _aux_number(data.get("confidence"), "confidence", aux_rejected)
    fatigue_raw = data.get("fatigue_index")
    fatigue_value = _aux_number(fatigue_raw, "fatigue_index", aux_rejected)
    fatigue_present = fatigue_raw is not None and "fatigue_index" not in aux_rejected
    # gauge_ready 缺省時：有送 fatigue_index（舊版視覺端的 ML 路徑）才視為就緒；什麼都沒送就是「未就緒」，
    # 車機會顯示「計算中」而不是綠色「清醒」。有送但不是真正 bool（"false"、0/1）→ 當沒送
    gauge_ready = data.get("gauge_ready")
    if gauge_ready is not None and not isinstance(gauge_ready, bool):
        aux_rejected.append("gauge_ready")
        gauge_ready = None
    if gauge_ready is None:
        gauge_ready = fatigue_present
    if aux_rejected:
        _note_aux_rejected(aux_rejected)
    # 2026-10-01新增（§2.2）：新欄位缺省0，向後相容還沒升級的大腦①；用 or 0 處理 null
    duration_sec = duration_value  # 後面 judge／事件記錄一律用驗證過的數字（"3" 這種字串已轉成 3.0）
    confidence = min(1.0, max(0.0, confidence))
    fatigue_index = int(min(100.0, max(0.0, fatigue_value)))

    # 有偵測到訊號時，先記一筆事件到「記事本」裡——這是純本地運算，不連網，
    # 留在快速路徑不會拖慢回應速度
    # 2026-10-03修正（最終體檢 M4）：不是每收到一次就記，只有「新一段事件開始」才記
    # （同一次哈欠／閉眼的整數秒重送不重複計數，否則一次 2.2 秒的哈欠就湊滿 15 分鐘 3 次而誤升 urgent）
    record_detection(signal_type, bool(detected), duration_sec)

    # 快速路徑的規則判斷：weather="" 故意跳過查天氣（那是網路請求，不夠快），
    # 只用「持續時間」這個本地就能算完的條件；天氣相關的加強判斷留給背景執行緒，
    # 用真正的天氣資料重新判斷一次。raw_priority 是「這一瞬間、不打折扣」的
    # 即時判斷，還沒套用下面的維持時間邏輯
    raw_priority = judge(signal_type=signal_type, detected=detected, duration_sec=duration_sec, weather="")
    if raw_priority != "urgent" and check_frequency_urgent(signal_type):
        raw_priority = "urgent"

    with _result_lock:
        now = _clock()
        # 2026-10-01新增（A-5）：給/status的過期檢查用，知道維持期過了要降到哪一級
        _last_raw_priority = raw_priority
        # 2026-10-01新增（§4）：大腦①最後一次回報的時間，HMI連線面板顯示「幾秒前」
        _last_detect_at = now
        _gauge_ready = gauge_ready
        # 2026-09-28新增：urgent一旦觸發，維持一段時間才允許降級——駕駛剛閉眼
        # 觸發urgent，下一秒張開眼睛，raw_priority已經變none/normal了，但這裡
        # 故意讓「顯示/判斷用」的 fast_priority 先繼續維持在urgent，直到維持
        # 時間過了才真的讓它降下來
        was_held_urgent = now < _urgent_hold_until
        if (
            raw_priority == "urgent"
            and not was_held_urgent
            and _last_urgent_episode_at > 0.0
            and (now - _last_urgent_episode_at) < URGENT_COOLDOWN_SECONDS
        ):
            raw_priority = "normal"
        if raw_priority == "urgent":
            _urgent_hold_until = now + URGENT_HOLD_SECONDS
            fast_priority = "urgent"
        elif was_held_urgent:
            fast_priority = "urgent"
        else:
            fast_priority = raw_priority

        _result_version += 1
        version = _result_version
        previous_priority = latest_result["priority"]

        # 2026-09-29新增：防手震——偵測到「跟目前顯示中不同」的urgent訊號類型時，
        # 不要馬上就當成新episode（可能只是單張影格雜訊），先記住這個候選，
        # 連續 SIGNAL_SWITCH_CONFIRM_COUNT 次都偵測到同一個新類型，才真正確認。
        # 只要這次raw_priority不是urgent、或訊號類型跟目前追蹤的一樣，候選就
        # 直接清空歸零——不累加不同雜訊的次數，一定要「連續同一個新類型」才算數
        signal_switch_confirmed = False
        if raw_priority == "urgent" and signal_type != _current_alert_signal_type:
            if signal_type == _pending_signal_type:
                _pending_signal_count += 1
            else:
                _pending_signal_type = signal_type
                _pending_signal_count = 1
            if _pending_signal_count >= SIGNAL_SWITCH_CONFIRM_COUNT:
                signal_switch_confirmed = True
                _pending_signal_type = ""
                _pending_signal_count = 0
        else:
            _pending_signal_type = ""
            _pending_signal_count = 0

        # 2026-09-28新增：光看「等級有沒有變」不夠——維持機制生效期間，如果
        # 換了一個不同的訊號類型也真的達到urgent（例如分心未看路維持著，
        # 後來又真的閉眼超過門檻），這也該算新的一段episode，讓文字、背景
        # 加值重新反映「現在真正發生的是什麼」，不能一直卡在第一個觸發的
        # 訊號類型上。「等級真的轉折」或「連續確認過的新訊號類型」兩種情況都算數
        # （2026-09-29改：原本是「這次剛好是新類型」就算數，太敏感，改成要先
        # 經過上面防手震確認過）
        is_new_episode = fast_priority != previous_priority or signal_switch_confirmed

        # 2026-09-23 新增：偵測到「新的」urgent事件，代表一段全新的狀況發生了，
        # 把 /respond 那邊的對話狀態重置——不管上一輪對話是還沒問完（輪數還沒
        # 歸零），還是已經進入不設上限的「延伸模式」，都不該讓舊對話繼續混進
        # 這次新事件的確認流程裡。2026-09-28修正：原本是「只要這次是urgent就
        # 重置」，但urgent現在會維持一段時間、同一段episode可能被連續偵測到
        # 好幾次，每次都重置會讓正在進行中的「還好嗎」對話一直被打斷、永遠
        # 問不完。改成只在真的是新episode時才重置一次
        if fast_priority == "urgent" and is_new_episode:
            _last_urgent_episode_at = now
            with _conversation_lock:
                _conversation_turn = 0
                _conversation_extended = False
                _nav_reset_locked()
                _episode_answered = False

        # 先走毫秒級的安全路徑：不呼叫網路、Ollama 或 embedding，只用固定範本
        generated = template_message(fast_priority, signal_type)

        # 2026-09-24新增：「環境問候」（天氣/時段，不用AI）跟「警示文字生成」
        # （需要問雲端/本地AI）分成兩條完全獨立的背景路線，各自有自己的忙碌
        # 旗標，不會互相卡住——雲端優先規則生效後，警示文字那條會老實等雲端
        # 回應（可能要等到快30秒），如果兩者共用同一個忙碌名額，這段等待期間
        # 環境問候會被卡住、天氣/時段長時間顯示不出來
        if fast_priority == "none":
            # 環境問候本來就該持續更新（天氣、時段會隨時間變化），
            # 不是靠「等級轉折」才觸發，維持每次都可能觸發的邏輯
            should_start_environmental = not _environmental_busy
            if should_start_environmental:
                _environmental_busy = True
            should_start_background = False
            # episode已經結束（降回none），放棄任何還沒補跑到的舊背景工作，
            # 不用留著等，跑出來也是舊狀況的文字，沒有意義
            _alert_needs_background = False
        else:
            # 2026-09-24修正：雲端優先的規則生效後，警示文字背景加值要老實
            # 等雲端有結果，平均要花更久時間才能跑完一輪。真實攝影機連續
            # 偵測時，如果每次偵測都搶著重開一輪，大家都卡在「忙碌中」鎖，
            # 反而永遠沒有一輪能真的跑完被看到。改成只有真的是新episode時
            # 才觸發新一輪；同一段episode持續發生不再重複觸發，
            # 讓已經在跑的那一輪能安靜跑完
            if is_new_episode:
                # 2026-09-28新增：這裡是alert episode真的換了一個新的，
                # 用專屬的episode版本號（不是每次都跳的_result_version），
                # 這樣同一段episode之後不管被偵測到幾次，都不會讓這次
                # 剛啟動的背景工作被誤判成過期。同時記住這段episode是哪個
                # 訊號類型觸發的，下次比對用
                _alert_episode_version += 1
                _current_alert_signal_type = signal_type
                # 2026-09-29新增：不管等一下搶不搶得到忙碌名額，先記下「這段
                # episode欠一次背景加值」跟它的參數——如果這次搶不到，之後
                # 同一段episode持續發生（is_new_episode變False）也不會再
                # 進到這個if區塊，得靠下面「不論是不是新episode都檢查一次
                # 有沒有欠帳」的邏輯來補跑
                _alert_needs_background = True
                _pending_background_args = (signal_type, detected, duration_sec)

            version = _alert_episode_version

            # 2026-09-29新增：不管這次是不是新episode，只要還「欠一次背景
            # 加值」而且現在忙碌旗標剛好空出來，就補跑——這樣就算新episode
            # 確認的當下搶不到名額，也不會永遠沒機會，下一次（甚至是同一段
            # episode持續發生時）忙碌旗標一空出來就會被接住
            if _alert_needs_background and not _background_busy:
                should_start_background = True
                _background_busy = True
                _alert_needs_background = False
                # 用本地變數把這次要用的參數存起來再離開鎖——可能是這次
                # 剛確認的新episode、也可能是補跑之前搶不到名額的舊episode，
                # 兩種情況都是用「記錄下來的那份參數」，不是這次呼叫本身的
                # signal_type/detected/duration_sec（那可能是還沒確認的候選訊號）
                background_args = _pending_background_args
            else:
                should_start_background = False
            should_start_environmental = False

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

        # 2026-09-24修正：原本文字欄位（message/source/reference）每次都會被
        # 快速路徑蓋回固定範本，真實攝影機連續偵測時，同一段urgent警示期間
        # priority沒變，但文字每次都被蓋掉，導致背景加值好不容易算出來的
        # 雲端/本地潤飾版本，常常還沒被HMI看到就被下一次偵測蓋掉。
        # 改成只有真的是新episode時，才用快速範本覆蓋文字——第一次進入
        # 某個等級（或換了新訊號類型）時仍然是毫秒級立即回應（fast reaction
        # 保留），但同一段episode沒變時，讓背景加值的結果穩定留在畫面上
        if is_new_episode:
            update_fields["message"] = generated["message"]
            update_fields["source"] = generated["source"]
            update_fields["reference"] = ""

        latest_result.update(update_fields)
        response_body = dict(latest_result)

    if should_start_background:
        global _last_background_thread
        bg_signal_type, bg_detected, bg_duration_sec = background_args
        _last_background_thread = threading.Thread(
            target=_enhance_alert_in_background,
            args=(version, bg_signal_type, bg_detected, bg_duration_sec),
            daemon=True,
            name=f"agent-enhance-{version}",
        )
        _last_background_thread.start()

    if should_start_environmental:
        global _last_environmental_thread
        _last_environmental_thread = threading.Thread(
            target=_enhance_environmental_in_background,
            args=(version,),
            daemon=True,
            name=f"environmental-enhance-{version}",
        )
        _last_environmental_thread.start()

    return jsonify(response_body)


_TIME_PERIOD_ZH = {"morning": "早上", "afternoon": "下午", "night": "晚上"}


def _open_question_env_context(poi_type: str | None, poi_context) -> str | None:
    """2026-10-05新增：組「系統目前知道的環境資料」給開放問答的 AI 用。沒有任何資料就回 None。"""
    parts = []
    with _result_lock:
        weather = latest_result.get("weather") or ""
        period = latest_result.get("time_period") or ""
    if weather:
        parts.append(f"天氣：{weather}")
    if period:
        parts.append(f"時段：{_TIME_PERIOD_ZH.get(period, period)}，現在約 {datetime.now().strftime('%H:%M')}")
    if poi_type is not None and not poi_context:
        store = _cached_pois.get("convenience")
        if store:
            parts.append(f"查不到附近的這類店家，但最近的超商是「{str(store).rstrip('。')}」")
    return "；".join(parts) if parts else None


def _answer_open_question(reply_text: str, lat, lon) -> str:
    # 2026-10-01新增（設計文件§3.4）：延伸模式的「回答一個開放問題」抽成函式，
    # 因為現在有兩個入口會用到：已在延伸模式的後續輪、以及本地分類器剛判出 question 的那一輪。
    # 回答者看雲端可不可用：可用 → Gemini；不可用 → Ollama（品質弱但不啞巴，§1.2 保底）
    # 2026-09-29：先用關鍵字判斷是不是加油站／休息站／超商，能查到就把真實資料餵給AI，
    # 避免AI瞎掰導航資訊
    poi_type = detect_poi_query(reply_text)
    # 2026-10-02修正（計畫 2 最終審查 C1）：同步查詢要有上限；2026-10-03改成統一的 3 秒（_call_with_deadline）
    poi_context = None
    if poi_type is not None:
        poi_started = time.monotonic()
        try:
            poi_context = _poi_call(
                lambda: find_nearest_poi(poi_type, lat=lat, lon=lon),
                min(NAV_LOOKUP_TIMEOUT_SECONDS, _remaining_budget()),
            )
        except Exception:
            poi_context = None
        try:
            record = _poi_call(
                lambda: find_nearest_poi_record(poi_type, lat=lat, lon=lon),
                min(NAV_LOOKUP_TIMEOUT_SECONDS, _remaining_budget()),
            )
            if record and record.get("lat") is not None and record.get("lon") is not None:
                dest = destination_from_record(record)
                with _conversation_lock:
                    global _last_route_destination
                    _last_route_destination = dest
        except Exception:
            pass
        _note_timing("poi", poi_started)
        # 2026-10-03修正（修正輪 Minor）：開放問答的 POI 來源也記進決策 log（原本一律 poi=none）
        _note(poi=_poi_log_value(poi_context))

    cloud_on = _gemini_usable()
    # 2026-10-05新增（主控實測）：把判斷端已經知道的環境資料餵給 AI，否則它會說「我沒有天氣資訊」。
    # 內容：目前天氣與時段（每 5 分鐘更新）；若駕駛問的店家類型查不到，但快取裡有最近的超商，也一併給。
    env_context = _open_question_env_context(poi_type, poi_context)
    # 2026-10-03修正（最終體檢 M2）：雲端、Ollama 單次都最多等 2.5 秒，兩者共用剩餘的總預算；
    # 離線時 Ollama 實測要 15～20 秒，等不到就直接用固定句，不讓駕駛乾等
    ai_started = time.monotonic()
    answered = answer_open_question(
        reply_text=reply_text,
        poi_context=poi_context,
        cloud_fn=None,
        local_fn=functools.partial(answer_open_question_local, env_context=env_context),
        timeout=120, budget=120,
    )
    _note_timing("ai", ai_started)
    # 2026-10-03修正（修正輪 I3a）：這裡不再「AI 沒答成就開 Gemini 斷路器」——互動路徑只卡在自己的 2.5 秒上限
    # 不代表 Gemini 壞了。真正的錯誤由 _with_breaker 在呼叫內開斷路器；撐滿 25 秒硬上限由 responder.HARD_TIMEOUT_HOOK 開
    if answered is not None:
        return answered["message"]
    # 2026-10-03修正（修正輪 I3b）：AI 沒答成、但手上已有真實 POI 資料（含距離）→ 直接唸那一行，比固定句有用
    if poi_context:
        return f"{str(poi_context).rstrip('。')}。"
    return OFFLINE_ANSWER_MESSAGE


def _stream_open_question_response(
    reply_text: str,
    lat,
    lon,
    intent_confidence: float,
    intent_source: str,
    intent_normalized: str | None,
) -> Response:
    """Stream an open-question answer as NDJSON (delta chunks + final done payload)."""
    poi_type = detect_poi_query(reply_text)
    poi_context = None
    proposed_nav = None
    if poi_type is not None:
        poi_started = time.monotonic()
        try:
            poi_context = _poi_call(
                lambda: find_nearest_poi(poi_type, lat=lat, lon=lon),
                min(NAV_LOOKUP_TIMEOUT_SECONDS, _remaining_budget()),
            )
        except Exception:
            poi_context = None
        try:
            record = _poi_call(
                lambda: find_nearest_poi_record(poi_type, lat=lat, lon=lon),
                min(NAV_LOOKUP_TIMEOUT_SECONDS, _remaining_budget()),
            )
            if record and record.get("lat") is not None and record.get("lon") is not None:
                dest = destination_from_record(record)
                proposed_nav = propose_navigation(dest)
                with _conversation_lock:
                    global _last_route_destination
                    _last_route_destination = dest
        except Exception:
            pass
        _note_timing("poi", poi_started)
        _note(poi=_poi_log_value(poi_context))

    env_context = _open_question_env_context(poi_type, poi_context)

    def _generate():
        chunks = []
        source = "local"
        try:
            for chunk in answer_open_question_local_stream(
                reply_text,
                poi_context=poi_context,
                timeout=120,
                env_context=env_context,
            ):
                if chunk:
                    chunks.append(chunk)
                    yield json.dumps({"type": "delta", "delta": chunk}, ensure_ascii=False) + "\n"
        except Exception:
            pass

        full_text = "".join(chunks).strip()
        if not full_text:
            source = "template"
            full_text = (
                f"{str(poi_context).rstrip('。')}。"
                if poi_context
                else OFFLINE_ANSWER_MESSAGE
            )

        done_payload = {
            "type": "done",
            "message": full_text,
            "alert_sound": False,
            "conversation_over": False,
            "intent": "question",
            "intent_confidence": intent_confidence,
            "intent_source": intent_source,
            "intent_normalized": intent_normalized,
            "navigation": proposed_nav,
            "source": source,
        }
        yield json.dumps(done_payload, ensure_ascii=False) + "\n"

    return Response(
        stream_with_context(_generate()),
        mimetype="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.route("/asr", methods=["POST"])
def asr_transcribe():
    """Proxy 16kHz mono WAV audio from HMI to the local RK3588 NPU SenseVoice ASR server."""
    asr_url = os.environ.get("RK3588_ASR_URL", "http://127.0.0.1:8089").rstrip("/")
    audio_bytes = request.get_data()
    if not audio_bytes:
        return jsonify({"error": "empty audio", "text": ""}), 400
    try:
        r = requests.post(
            f"{asr_url}/asr",
            data=audio_bytes,
            headers={"Content-Type": "audio/wav"},
            timeout=20,
        )
        r.raise_for_status()
        data = r.json()
        return jsonify({"text": str(data.get("text", "")).strip()})
    except Exception as exc:
        return jsonify({"error": f"ASR unavailable: {exc}", "text": ""}), 503


@app.route("/respond/stream", methods=["POST"])
def respond_stream():
    """Streaming variant of /respond: emits NDJSON delta chunks for open questions and a final done payload."""
    g.respond_started = time.monotonic()
    g.decision = {}
    result = _respond_impl(stream_open_question=True)
    if isinstance(result, Response) and result.mimetype == "application/x-ndjson":
        return result
    resp, status = result if isinstance(result, tuple) else (result, 200)
    if status != 200:
        return resp, status
    try:
        _log_decision((resp, status))
    except Exception as error:
        print(f"[respond/stream] log 失敗：{type(error).__name__}: {error}")
    body = resp.get_json() or {}
    payload = {"type": "done", **body}
    return Response(
        json.dumps(payload, ensure_ascii=False) + "\n",
        mimetype="application/x-ndjson",
        headers={"Cache-Control": "no-cache"},
    )


@app.route("/respond", methods=["POST"])
def respond():
    # 2026-10-03修正（最終體檢 M5）：每個 /respond 結尾印「一行」決策 log（意圖、來源、安全／緊急命中、
    # 導航動作、POI 來源、耗時）。以前整場實測的 server log 只有 access log，demo 時完全看不出
    # 「為什麼這樣回」。實際邏輯在 _respond_impl，這裡只負責計時與印 log；_note() 在途中把線索記進 g.decision
    g.respond_started = time.monotonic()
    g.decision = {}
    response = _respond_impl()
    try:
        _log_decision(response)
    except Exception as error:  # log 絕不能弄壞回應
        print(f"[respond] log 失敗：{type(error).__name__}: {error}")
    return response


def _log_decision(response) -> None:
    resp, status = response if isinstance(response, tuple) else (response, 200)
    body = resp.get_json() or {}
    elapsed = time.monotonic() - g.respond_started
    d = g.decision
    navigation = body.get("navigation")
    nav_action = navigation.get("action") if isinstance(navigation, dict) else "none"
    reply = (request.get_json(silent=True) or {}).get("reply", "")
    timings = " ".join(f"t_{k}={v:.2f}s" for k, v in d.get("timings", {}).items())
    print(
        # 2026-10-05修正（第二輪比較 debug #6／資安 A3）：只記長度不記原話，log 裡不留駕駛說的內容
        f"[respond] elapsed={elapsed:.2f}s status={status} reply_len={len(str(reply))} "
        f"intent={body.get('intent', '-')}/{body.get('intent_source', '-')} conf={body.get('intent_confidence', 0)} "
        f"safety={d.get('safety', 'none')} emergency={d.get('emergency', 'none')} nav={nav_action} "
        f"poi={d.get('poi', 'none')} over={body.get('conversation_over')} sound={body.get('alert_sound')} {timings}".rstrip()
    )


def _respond_impl(stream_open_question: bool = False):
    global _conversation_turn, _conversation_extended, _nav_reproposals, _episode_answered, _last_route_destination
    # 這支API是D區塊的最後一環：urgent警示後，HMI（未來）會用語音問駕駛
    # 「還好嗎」，把駕駛的回答傳到這裡，判斷意圖、決定怎麼回應。
    # 2026-09-23 起支援多輪對話：意圖含糊時會主動追問，不是問一次就結束，
    # 詳細的「這輪要回什麼、要不要配警示音、對話有沒有結束」交給
    # conversation_agent.decide_conversation_step 純函式決定，這裡只負責
    # 蒐集它需要的輸入（intent、目前輪數、休息站查詢結果）跟管理輪數狀態。
    # 這支刻意保持同步（不走快速路徑+背景加值）：使用者問了問題就是要等答案，
    # 不是像影像串流那種每秒好幾幀、不能卡住的情境，等個幾秒是合理的
    data = request.get_json(silent=True) or {}
    if "reply" not in data:
        return jsonify({"error": "missing fields: ['reply']"}), 400
    # 2026-10-03修正（修正輪 Minor）：reply 不是字串（數字／null／陣列）原本會在 normalize_stt 炸成 500，改回 400
    if not isinstance(data["reply"], str):
        return jsonify({"error": "reply must be a string"}), 400

    # 2026-10-03修正（最終體檢 M1，安全最高優先）：緊急／酒駕用藥「預規則」，放在所有意圖邏輯之前、
    # 不管對話在哪個狀態（剛警示完、等導航確認、延伸模式、沒有 episode）。實測「幫我叫救護車」
    # 被判成 need_rest 還提議去超商、沒有警示音；「我剛剛有喝酒」被判成 fine，回「請繼續保持專注」＝鼓勵他繼續開。
    # 命中就：固定句＋警示音＋結束對話＋清掉導航／延伸模式狀態，不查地圖、不問任何 AI（零延遲）
    emergency = emergency_check(data["reply"], normalize_stt(data["reply"]))
    if emergency is not None:
        kind, hit = emergency
        with _conversation_lock:
            _conversation_turn = 0
            _conversation_extended = False
            _nav_reset_locked()
            _episode_answered = True
        _note(emergency=f"{kind}:{hit}")
        return jsonify(
            {
                "message": EMERGENCY_MESSAGE if kind == "emergency" else IMPAIRED_MESSAGE,
                "alert_sound": True,
                "conversation_over": True,
                "navigation": None,
                "intent": kind,
                "intent_confidence": 1.0,
                "intent_source": "emergency_rule",
                "intent_normalized": None,
            }
        )

    # 2026-10-03必修（判斷端 1，批判報告 P3-1）：微睡眠症狀（沒印象／睡著了／恍神／閃神／差點撞…）預規則。
    # 實測「剛才那段路我沒什麼印象」被判 fine →「請繼續保持專注」，「我剛剛好像睡著了一下」只得到跟
    # 「有點累」一樣的口氣、沒有警示音。駕駛自己承認失去意識，要升級：need_rest＋警示音＋停車措辭，
    # 零 AI 呼叫（純規則，毫秒級）。順序在緊急／酒駕之後（那兩個更急），在一切導航／意圖邏輯之前
    normalized_reply = normalize_stt(data["reply"])
    microsleep = microsleep_check(data["reply"], normalized_reply)
    if microsleep is not None:
        with _conversation_lock:
            _conversation_turn = 0
            _conversation_extended = False
            _nav_reset_locked()
            _episode_answered = True
        _note(safety=f"microsleep:{microsleep}")
        return jsonify(
            {
                "message": MICROSLEEP_MESSAGE,
                "alert_sound": True,
                "conversation_over": True,
                "navigation": None,
                "intent": "need_rest",
                "intent_confidence": 1.0,
                "intent_source": "microsleep_rule",
                "intent_normalized": normalized_reply if normalized_reply != data["reply"] else None,
            }
        )

    # 2026-10-03必修（判斷端 1，批判報告 P3-2）：駕駛叫系統安靜（閉嘴／別問了／不要再問）→ 安靜收尾，
    # 不再追問、不配警示音（以前「閉嘴」會被當 unclear 再追問一次、「不要再問」被當 fine 還配警示音）。
    # 安全優先：句中只要同時有疲勞強詞或不適詞（「閉嘴我好睏」），就不當成安靜，繼續走原本的休息流程
    dismiss = dismiss_check(data["reply"], normalized_reply)
    if dismiss is not None:
        dismiss_has_fatigue = (
            safety_override(normalized_reply, "unclear", 0.0)[2] is not None or is_distress(normalized_reply)
        )
        if not dismiss_has_fatigue:
            with _conversation_lock:
                _conversation_turn = 0
                _conversation_extended = False
                _nav_reset_locked()
                _episode_answered = True
            _note(safety=f"dismiss:{dismiss}")
            return jsonify(
                {
                    "message": DISMISS_MESSAGE,
                    "alert_sound": False,
                    "conversation_over": True,
                    "navigation": None,
                    "intent": "fine",
                    "intent_confidence": 1.0,
                    "intent_source": "dismiss_rule",
                    "intent_normalized": normalized_reply if normalized_reply != data["reply"] else None,
                }
            )

    # 2026-09-29新增：lat/lon是選填欄位——HMI（或這次暫代的測試頁）如果能
    # 用瀏覽器/手機的定位拿到駕駛目前真實位置，就傳進來，地圖查詢（休息站/
    # 加油站/超商等）會用這組真實座標，不是永遠查寫死的雲科大座標。
    # 沒有傳就是None，find_nearest_poi/find_nearest_convenience_store
    # 會自動退回寫死座標，不會因為缺這個欄位就整支API壞掉
    lat = data.get("lat")
    lon = data.get("lon")
    # 2026-10-01新增（§5）：這次對話沒夾帶座標時，退回HMI最近一次透過/location
    # 回報的位置；兩者都沒有才會由下游退回寫死座標
    # 2026-10-02修正（最終審查 minor）：lat/lon 當一對處理——只帶其中一個會讓
    # 「請求的 lat 配上預設／別處的 lon」，是不存在的位置；缺一個就整對丟掉再退路
    if lat is None or lon is None:
        lat = lon = None
        with _result_lock:
            last = _last_location
        if last is not None:
            lat, lon = last["lat"], last["lon"]

    with _conversation_lock:
        extended = _conversation_extended
        nav_pending = _nav_pending
        nav_turns = _nav_turns
        nav_asking = _nav_asking
        episode_answered = _episode_answered
        last_route_dest = _last_route_destination
        # 等太久沒回的提議／追問靜默放掉（視為沒有導航狀態，但保留地圖已顯示的 _last_route_destination）
        if (nav_pending is not None or nav_asking) and time.monotonic() - _nav_since > NAV_WAIT_TIMEOUT_SECONDS:
            _nav_reset_locked()
            nav_pending, nav_turns, nav_asking = None, 0, False
        nav_version = _nav_version

    # 2026-10-02新增（導航）：導航回話先走規則，不經意圖分類器（「好」「不要」這類短回答
    # 讓分類器判會亂）。兩種情況：
    #   1. 正在等駕駛確認提議 → handle_waiting_reply（確認／拒絕／換類型／指定地名／輪數上限）
    #   2. 沒在等 → 偵測「導航中途換點」，任何時候都可觸發（含延伸模式，所以放在 extended 判斷前）
    # 查地圖（網路）發生在鎖外面，不拖慢別的請求；結果算完才進鎖寫回狀態
    def _nav_lookup(poi_type):
        # 2026-10-03修正（終審 I-5）：換類型查詢也受 3 秒上限約束（原本最壞 16 秒以上）；
        # 逾時／斷路器開著都丟例外，navigation 會當成「查不到」處理
        # 2026-10-03修正（最終體檢 M3）：逾時後立刻再試一次備援路徑（_poi_call），並把 POI 來源記進 log
        record = _poi_call(
            lambda: find_nearest_poi_record(poi_type, lat=lat, lon=lon),
            min(NAV_LOOKUP_TIMEOUT_SECONDS, _remaining_budget()),
        )
        if record:
            _note(poi=_poi_log_value(record))
        return record

    if nav_pending is not None or nav_asking:
        nav_result = handle_waiting_reply(data["reply"], nav_pending, nav_turns, _nav_lookup, asking=nav_asking)
    elif is_start_current_route_request(data["reply"]):
        # 駕駛說「幫我導航 / 開始導航 / 導航過去」→ 直接導航到目前地圖上已出現的路線
        if last_route_dest is not None and last_route_dest.get("name"):
            nav_result = {
                "handled": True,
                "message": nav_start_message(last_route_dest),
                "navigation": start_navigation(last_route_dest),
                "conversation_over": True,
                "pending": None,
                "turns": 0,
                "asking": False,
                "alert_sound": False,
            }
        else:
            fallback_record = _poi_call(
                lambda: _lookup_rest_stop(lat, lon),
                min(NAV_LOOKUP_TIMEOUT_SECONDS, _remaining_budget()),
            )
            if fallback_record is not None:
                dest = destination_from_record(fallback_record)
                nav_result = {
                    "handled": True,
                    "message": nav_start_message(dest),
                    "navigation": start_navigation(dest),
                    "conversation_over": True,
                    "pending": None,
                    "turns": 0,
                    "asking": False,
                    "alert_sound": False,
                }
            else:
                nav_result = {
                    "handled": True,
                    "message": "目前畫面上沒有路線，請問您要導航到哪裡？",
                    "navigation": ask_destination(),
                    "conversation_over": False,
                    "pending": None,
                    "turns": 0,
                    "asking": True,
                    "alert_sound": False,
                }
    else:
        nav_result = handle_midway_change(data["reply"], _nav_lookup)

    if nav_result is not None:
        with _conversation_lock:
            # 版本沒變才寫回；變了代表算的這段時間狀態已被別人改過（例如新 urgent 事件重置），
            # 以較新的狀態為準，這次只負責回話
            if _nav_version == nav_version:
                _nav_set_locked(nav_result["pending"], nav_result["turns"], nav_result["asking"])
                nav_version = _nav_version  # 自己剛寫的，後面「意圖流程」的寫入要以新版本為準
            nav_obj = nav_result.get("navigation")
            if isinstance(nav_obj, dict):
                nav_act = nav_obj.get("action")
                nav_dest = nav_obj.get("destination")
                if nav_act in ("propose", "start") and isinstance(nav_dest, dict) and nav_dest.get("name"):
                    _last_route_destination = nav_dest
                elif nav_act == "cancel":
                    _last_route_destination = None
            if nav_result["handled"]:
                if nav_result["conversation_over"]:
                    _episode_answered = True
                # 導航流程接手這一句，原本「還好嗎」的追問輪數不再有意義
                _conversation_turn = 0
        if nav_result["handled"]:
            return jsonify(
                {
                    "message": nav_result["message"],
                    "alert_sound": nav_result.get("alert_sound", False),
                    "conversation_over": nav_result["conversation_over"],
                    "navigation": nav_result["navigation"],
                    "intent": "navigation",
                    "intent_confidence": 1.0,
                    "intent_source": "nav_rule",
                    "intent_normalized": None,
                }
            )
        # 規則聽不懂（例如駕駛又說「我很累」）→ 往下走原本的意圖分類／追問流程，
        # 等待狀態與已 +1 的輪數都留著

    # 2026-10-03修正（駕駛實測 D-1）：沒有待答問題（沒在等導航確認／詢問目的地）、也不在延伸模式，
    # 而且本 episode 已回過 need_rest／fine 時，單獨一句客套（好／知道了／OK／了解）就收尾，
    # 不送分類、不追問、不配音
    if (
        episode_answered
        and not extended
        and nav_pending is None
        and not nav_asking
        and is_acknowledgement(data["reply"])
    ):
        return jsonify(
            {
                "message": ACK_MESSAGE,
                "alert_sound": False,
                "conversation_over": True,
                "navigation": None,
                "intent": "acknowledge",
                "intent_confidence": 1.0,
                "intent_source": "ack_rule",
                "intent_normalized": None,
            }
        )

    # 2026-10-03修正（fix round 2, I-A）：安全覆蓋在「延伸模式」與「question」分支之前先看一次。
    # 原本駕駛問過「附近有加油站嗎」進了延伸模式之後，說「我好睏」「眼皮好重快睡著了」會被當成開放問題
    # 回答（沒有 need_rest、沒有警示音）；「好累，附近有廁所嗎」被判 question 也一樣。
    # 命中強疲勞詞：延伸模式立即解除、這句直接當 need_rest（走休息站提議流程）；question 判決也會被改判
    safety_text = normalize_stt(data["reply"])
    _safety_label, safety_conf, safety_reason = safety_override(safety_text, "unclear", 0.0)
    # 2026-10-03修正（稽核）：safety_override 只認強疲勞詞，不認 DISTRESS 詞，延伸模式／question 分支
    # 因此會把「我不舒服」「頭好暈」「胸口好痛」「眼睛好痠」當開放問題回答（沒 need_rest、沒警示）。
    # 這裡併用 navigation.is_distress：兩者任一命中就走安全流程；一般問句（附近有廁所嗎）兩者都不中
    safety_hit = safety_reason is not None or is_distress(safety_text)
    if safety_hit:
        _note(safety=safety_reason or "distress")
    forced_need_rest = False
    if safety_hit and extended:
        with _conversation_lock:
            _conversation_extended = False
        extended = False
        forced_need_rest = True

    if extended and (is_filler_reply(data["reply"]) or is_acknowledgement(data["reply"])):
        # 2026-10-03修正（修正輪 I2）：延伸模式下語助詞／空字串／單獨「好」也不呼叫任何 AI（以前會問雲端再問 Ollama，
        # 並因此開 Gemini 斷路器）。單獨客套 → 客套回應；其餘 → 既有的固定追問句。延伸模式不結束（over=False）
        if is_acknowledgement(data["reply"]):
            return jsonify(
                {
                    "message": ACK_MESSAGE, "alert_sound": False, "conversation_over": False, "navigation": None,
                    "intent": "acknowledge", "intent_confidence": 1.0, "intent_source": "ack_rule",
                    "intent_normalized": None,
                }
            )
        return jsonify(
            {
                "message": FOLLOW_UP_MESSAGE, "alert_sound": False, "conversation_over": False, "navigation": None,
                "intent": "unclear", "intent_confidence": 0.0, "intent_source": "local", "intent_normalized": None,
            }
        )

    if extended:
        # 2026-09-23新增：「延伸模式」——駕駛講的話不再分類，直接當開放問題回答。
        # 不設輪數上限，conversation_over 一律 False，直到 /detect 偵測到新的 urgent 才重置
        # 2026-10-01改寫（§3.4）：回答邏輯移到 _answer_open_question；進入條件改為本地分類器判出 question
        if stream_open_question:
            return _stream_open_question_response(
                reply_text=data["reply"],
                lat=lat,
                lon=lon,
                intent_confidence=0.0,
                intent_source="extended",
                intent_normalized=None,
            )
        message = _answer_open_question(data["reply"], lat, lon)
        return jsonify(
            {
                "message": message,
                "alert_sound": False,
                "conversation_over": False,
                "intent": "question",
                # 2026-10-02修正（計畫 2 最終審查 minor）：延伸模式沒分類，不該宣稱 1.0
                "intent_confidence": 0.0,
                "intent_source": "extended",
                "intent_normalized": None,
                "navigation": None,
            }
        )

    # 意圖分類（本地先、雲端後）丟到執行緒跑，不用 `with ThreadPoolExecutor()`——那個寫法離開區塊時
    # 會強迫等工作跑完。2026-10-03：休息站查詢已改成「確定 need_rest 之後」才查（見下面），不再與分類並行
    executor = ThreadPoolExecutor(max_workers=1)
    try:
        # 2026-10-01改寫（§3.3）：本地分類器先答；雲端只在「本地不確定且雲端目前可用」時才問。
        # _cloud_available 是計畫 1 的連線旗標（預熱／每 5 分鐘更新／每次雲端呼叫都會修正它）
        # 2026-10-02修正（計畫 2 最終審查 C2）：改看斷路器 _gemini_usable，並用 wrapper 偵測失敗
        cloud_on = _gemini_usable()
        if forced_need_rest:
            # 延伸模式中的疲勞句：不必（也不該）再花時間分類，直接判 need_rest
            forced_result = {"message": "need_rest", "source": "safety", "confidence": max(safety_conf, 0.6)}
            if safety_text != data["reply"]:
                forced_result["normalized_text"] = safety_text
            intent_future = None
        else:
            intent_future = executor.submit(
                classify_reply_racing,
                data["reply"],
                cloud_fn=None,
                local_fn=classify_reply_detailed,
                # 2026-10-03修正（最終體檢 M2）：互動路徑單次最多等 2.5 秒、本地＋雲端合計最多 3 秒，
                # 這兩個數字是 classify_reply_racing 的預設值（見 reply_intent.py），所以這裡不用傳
            )
        # 2026-10-02修正（最終審查 I1）：移除「用 _cached_pois 當捷徑」——那份快取只記
        # 「最近一次預抓時的座標」的結果，駕駛開到別處、或這次請求夾帶了不同座標，
        # 捷徑就會回過期地點。永遠依這次的座標查。
        # 2026-10-03修正（終審 I-5）：休息站查詢改成確定 need_rest 之後才查，走統一快取

        classify_started = time.monotonic()
        intent_result = forced_result if intent_future is None else intent_future.result()
        _note_timing("classify", classify_started)
        # 本地已有把握時雲端根本沒被問（source=="local" 且非 unclear）不算失敗；
        # 其餘情況若雲端有被問卻沒拿到雲端結果（逾時／失敗），開斷路器
        # 2026-10-03修正（M2）：語助詞規則判的 unclear 本來就不會問雲端，不能因此開 Gemini 斷路器
        # 2026-10-03修正（修正輪 I3a）：不再因為「只是撞到 2.5 秒互動上限」就開 120 秒斷路器（見 responder.HARD_TIMEOUT_HOOK）
        # 兩層都失敗（雲端斷線+本地Ollama也掛）時，安全預設是當成「無法判斷」，
        # 讓對話自然走到「追問」那條路，而不是隨便猜一個need_rest/fine
        intent = intent_result["message"] if intent_result is not None else "unclear"
        # 兩層都失敗時，這個"unclear"是我們自己硬塞的安全預設，不是本地Ollama
        # 真的判斷出來的，用"template"才誠實，不要跟"local"（本地真的成功）混淆
        intent_source = intent_result["source"] if intent_result is not None else "template"
        intent_confidence = float(intent_result.get("confidence", 0.0)) if intent_result is not None else 0.0

        # 2026-10-02新增（意圖保險）：語音辨識糾錯後的句子（沒改動就是None），給HMI面板顯示
        intent_normalized = intent_result.get("normalized_text") if intent_result is not None else None

        # 2026-10-03修正（修正輪 2 I-b）：fine 也要被強疲勞詞／（沒有否定字的）不適詞改判成 need_rest——
        # 「我只是累」「不用叫救護車我只是累」原本得到 fine →「請繼續保持專注」。不適詞表（DISTRESS）不看否定，
        # 所以 fine 只在「強疲勞詞命中」或「不適詞命中且整句沒有 不／沒／哪有」時才升級，免得「我不累」被升級
        fine_upgrade = safety_reason is not None or (
            is_distress(safety_text) and not any(n in mask_negation_exceptions(safety_text) for n in ("不", "沒", "哪有"))
        )
        if (intent == "question" and safety_hit) or (intent == "fine" and fine_upgrade):
            # 2026-10-03修正（fix round 2, I-A）：「好累，附近有廁所嗎」這類「累＋問句」不能當 question 吞掉
            intent, intent_source = "need_rest", "safety"
            intent_confidence = max(intent_confidence, safety_conf, 0.6)

        if intent == "question":
            # 2026-10-01新增（§3.4）：駕駛在問問題 → 當場回答，並進入延伸模式讓他能繼續問。
            # 不經過 decide_conversation_step（它只懂 need_rest/fine/unclear），輪數歸零
            with _conversation_lock:
                _conversation_extended = True
                _conversation_turn = 0
            if stream_open_question:
                return _stream_open_question_response(
                    reply_text=data["reply"],
                    lat=lat,
                    lon=lon,
                    intent_confidence=intent_confidence,
                    intent_source=intent_source,
                    intent_normalized=intent_normalized,
                )
            message = _answer_open_question(data["reply"], lat, lon)
            return jsonify(
                {
                    "message": message,
                    "alert_sound": False,
                    "conversation_over": False,
                    "intent": "question",
                    "intent_confidence": intent_confidence,
                    "intent_source": intent_source,
                    "intent_normalized": intent_normalized,
                    "navigation": None,
                }
            )

        stop_info = None
        rest_stop = None
        if intent == "need_rest":
            # 2026-10-02新增（導航）：已在等確認時（駕駛又說「我很累」），重提同一個目的地，
            # 不重查、不重置輪數；否則用結構化查詢結果建新提議，查不到（None／例外）就維持
            # rest_stop=None，下面會退回既有的「通用建議／字串版休息站」行為
            deadline = None
            if nav_pending is not None:
                rest_stop = nav_pending
            else:
                # 2026-10-03修正（終審 I-5）：整個地圖等待上限 NAV_LOOKUP_TIMEOUT_SECONDS（3 秒）。
                # 先快取、沒有才現場查（同時只打 1 個請求），逾時開斷路器；失敗一律退回舊的一句話建議
                # 2026-10-03修正（最終體檢 M3）：等待上限取「3 秒」與「剩餘總預算」較小者；
                # 逾時時 _poi_call 會立刻再試一次（斷路器已開 → 快取／離線備援，毫秒級）才放棄
                lookup_timeout = min(NAV_LOOKUP_TIMEOUT_SECONDS, _remaining_budget())
                deadline = time.monotonic() + lookup_timeout
                poi_started = time.monotonic()
                try:
                    record = _poi_call(lambda: _lookup_rest_stop(lat, lon), lookup_timeout)
                except Exception:
                    record = None
                _note_timing("poi", poi_started)
                _note(poi=_poi_log_value(record))
                rest_stop = destination_from_record(record) if record else None
            # 休息站查詢是「錦上添花」，不是必要條件：查到就用，查不到
            # （斷網、Overpass鏡像站不穩）就讓 stop_info 維持 None，
            # decide_conversation_step 會自動退到不含具體地點的通用建議
            if rest_stop is None:
                # 2026-10-03修正（fix round 2, M-a）：總等待不可超過 3 秒——時間用完就直接跳過字串版
                remaining = NAV_LOOKUP_TIMEOUT_SECONDS if deadline is None else max(0.0, deadline - time.monotonic())
                if remaining > 0:
                    try:
                        stop_info = _call_with_deadline(
                            lambda: find_nearest_convenience_store(lat=lat, lon=lon), timeout=remaining
                        )
                    except Exception:
                        stop_info = None
    finally:
        executor.shutdown(wait=False)

    with _conversation_lock:
        # 2026-10-03修正（終審 C-1／fix round 2, C-A）：等待確認時駕駛一再說累（need_rest 重提議）
        # 超過上限：駕駛已經表明要休息、也沒拒絕過，安全的做法是直接帶他去休息站（start），
        # 配警示音與保底安全話術；絕不 cancel、也絕不唸「請注意行車安全」（那句只給明確拒絕）
        cap_reached = False
        if intent == "need_rest" and nav_pending is not None and _nav_version == nav_version:
            _nav_reproposals += 1
            cap_reached = _nav_reproposals > NAV_MAX_REPROPOSALS
        if cap_reached:
            step = {
                "message": f"為了您的安全，現在帶您導航到{nav_pending.get('name') or '休息的地方'}休息，請小心駕駛。",
                "alert_sound": True,
                "conversation_over": True,
                "navigation": start_navigation(nav_pending),
            }
            _nav_reset_locked()
            _conversation_turn = 0
        else:
            _conversation_turn += 1
            step = decide_conversation_step(
                intent=intent, turn=_conversation_turn, stop_info=stop_info, rest_stop=rest_stop
            )
        if not cap_reached and step.get("navigation") is not None:
            # 2026-10-02新增（導航）：提議送出 → 進入「等待導航確認」。對話沒結束，但這不是
            # 「追問」，所以追問輪數歸零；若本來就在等（重提同一個目的地），等待輪數維持不變
            _conversation_turn = 0
            step_dest = step["navigation"].get("destination")
            if isinstance(step_dest, dict) and step_dest.get("name"):
                _last_route_destination = step_dest
            if _nav_version == nav_version:
                if nav_pending is None:
                    _nav_set_locked(step["navigation"]["destination"], 0, False)
                else:
                    _nav_set_locked(_nav_pending, _nav_turns, False)
        elif not cap_reached and step["conversation_over"] and _nav_version == nav_version:
            # 對話以非導航方式結束（例如等待中駕駛改口說 fine）→ 放掉等待狀態
            _nav_reset_locked()
        if intent in ("need_rest", "fine"):
            _episode_answered = True
        if step["conversation_over"]:
            # 對話結束（不管是意圖明確結束、還是追問到輪數上限被強制結束），
            # 輪數歸零，下一次呼叫 /respond 就是全新一輪對話的開始
            _conversation_turn = 0
            # 2026-10-01移除（§3.4）：原本「雲端判出 need_rest/fine 就進延伸模式」的規則。
            # 現在延伸模式只由 question 意圖觸發（上面那段），need_rest/fine 結束對話後
            # 下一句仍會先經過本地分類器——駕駛若接著問問題，分類器會判 question 再進延伸模式

    # 2026-09-23新增：對話還沒結束（代表意圖含糊、要追問）時，追問句改成真的
    # 用AI生成（連網用雲端、離線退到本地Ollama），不是每次都同一句固定範本。
    # decide_conversation_step 給的 step["message"] 這時候是固定範本，先當作
    # 保底：AI生成失敗（兩層都掛）就維持這句，不能讓這個加值功能拖累整條對話。
    # 這裡故意放在 _conversation_lock 外面才呼叫——網路請求不該卡著鎖，
    # 不然同一時間只能有一位駕駛在跟agent對話這件事會被拖慢
    if not step["conversation_over"] and step.get("navigation") is None:
        # 2026-10-02修正（計畫 2 審查）：雲端不可用時不要先等雲端逾時才退本地
        # 2026-10-03修正（最終體檢 M2）：追問句只在「雲端可用、而且這句不是語助詞／空字串」時才請雲端生成，
        # 單次最多等 2.5 秒（共用總預算）。雲端不可用、逾時或失敗一律用固定追問句 FOLLOW_UP_MESSAGE，
        # 不再叫 Ollama——實測離線時 Ollama 追問要 14～20 秒，違反規格 §13「斷網時對話不再等 20 秒」。
        # 語助詞（「嗯…」「好」、空字串）本來就沒有內容可「針對性追問」，直接用固定句，連雲端都不問
        is_filler = isinstance(intent_result, dict) and intent_result.get("rule") == "filler"
        followup_cloud_on = _gemini_usable() and not is_filler
        generated_followup = None
        followup_started = time.monotonic()
        if followup_cloud_on:
            generated_followup = _with_limits(
                generate_followup_message,
                reply_text=data["reply"],
                cloud_fn=None,
                local_fn=None,
            )
            # 同上（I3a）：2.5 秒上限逾時不算 Gemini 失敗，不開斷路器
            _note_timing("ai", followup_started)
        # 2026-10-03修正（D-5a）：句子太長時 message 是 None，維持固定追問範本
        if generated_followup is not None and generated_followup.get("message"):
            step["message"] = generated_followup["message"]

    # 2026-10-01新增（§3.3）：讓 HMI 連線面板能顯示「這句是本地分類器判的還是雲端判的、多有把握」
    # decide_conversation_step 只有提議時才帶 navigation 鍵；其餘情況補 None，讓契約欄位永遠存在
    step["navigation"] = step.get("navigation")
    step["intent"] = intent
    step["intent_confidence"] = intent_confidence
    step["intent_source"] = intent_source
    step["intent_normalized"] = intent_normalized
    return jsonify(step)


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
    # 2026-10-03必修（判斷端 3）：座標範圍檢查。lat∈[-90,90]、lon∈[-180,180]，超出（或 NaN）回 400；
    # 不檢查的話 /respond 會拿著 lat=999 去問 Overpass／天氣，查不到還拖慢對話
    if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0):
        return jsonify({"error": "lat must be within [-90, 90] and lon within [-180, 180]"}), 400
    with _result_lock:
        _last_location = {"lat": lat, "lon": lon, "at": _clock()}
    return jsonify({"ok": True})


@app.route("/status", methods=["GET"])
def status():
    global _alert_episode_version, _alert_needs_background, _pending_background_args
    # 元件④：把目前存著的最新結果讀出來回傳。加鎖是因為背景執行緒可能同時在寫。
    with _result_lock:
        # 2026-10-01新增（A-5）：維持期過期檢查在這裡也做一份。原本只在/detect裡
        # 檢查，但大腦①只在「狀態改變」時才送/detect，駕駛恢復後若沒新事件，
        # urgent永遠不會過期（已實測確認）。每次HMI輪詢時自己檢查：維持期已過、
        # 且最近一次即時判斷不是urgent，就降回那一級，文字換成該等級的範本
        # 2026-10-03必修（判斷端 4）：大腦①斷線（超過 BRAIN1_STALE_SECONDS 沒送任何 /detect）時，
        # 「沒收到恢復訊號」不等於「駕駛恢復了」——可能是攝影機掛了、網路斷了。這時不因時間到而降級，
        # 維持 urgent，直到 (a) 收到 detected=False（/detect 會更新最後回報時間並自然降級）或
        # (b) 駕駛已經回覆本次警示（_episode_answered）。比喻：保全系統斷線時不能自己把警報關掉
        brain1_stale = _last_detect_at is None or (_clock() - _last_detect_at) > BRAIN1_STALE_SECONDS
        hold_blocked_by_stale_brain1 = brain1_stale and not _episode_answered
        if (
            latest_result["priority"] == "urgent"
            and _last_raw_priority != "urgent"
            and _clock() >= _urgent_hold_until
            and not hold_blocked_by_stale_brain1
        ):
            downgraded = template_message(_last_raw_priority, latest_result["signal_type"])
            latest_result.update(
                {
                    "priority": _last_raw_priority,
                    "has_alert": _last_raw_priority != "none",
                    "message": downgraded["message"],
                    "source": downgraded["source"],
                    # 2026-10-02修正（最終審查 minor）：reference 只在降到 none 時清空，
                    # 降到 normal 還是同一種訊號，安全準則仍然有參考價值
                    "reference": latest_result["reference"] if _last_raw_priority != "none" else "",
                    "signal_type": latest_result["signal_type"] if _last_raw_priority != "none" else "",
                }
            )
            # 2026-10-01新增（A-5 修正）：降級等於這段警示episode結束，把版本號+1，讓還在跑的背景加值結果因版本不符被丟掉，不會把urgent寫回來
            _alert_episode_version += 1
            # 2026-10-02修正（最終審查 I4）：episode 結束也要(1)清掉排隊中「還欠一次」的背景
            # 工作，否則下一次 /detect 會補跑一個已經結束的 episode；(2)把新版本號寫進
            # latest_result["episode_id"]，HMI 才看得到「這段結束了」（否則要等下次 /detect）
            _alert_needs_background = False
            _pending_background_args = None
            latest_result["episode_id"] = _alert_episode_version
        # 2026-10-01新增（§4.2）：連線狀態不存進latest_result（它是「偵測結果」），
        # 回應時再附上，避免被背景加值的update覆蓋
        snapshot = dict(latest_result)
        snapshot["cloud_available"] = False
        snapshot["local_llm_available"] = _local_llm_available
        snapshot["brain1_last_seen_sec"] = (
            None if _last_detect_at is None else round(_clock() - _last_detect_at, 1)
        )
        snapshot["last_cloud_check_at"] = _last_cloud_check_at
        # 2026-10-04新增（gauge_ready）：儀表「準備好了沒」，HMI 用來區分「計算中」與真的清醒
        snapshot["gauge_ready"] = _gauge_ready
        # 2026-10-03新增（POI 備援）：Overpass 斷路器開著＝現場查詢被擋，最近的休息站/超商
        # 正在用離線種子資料（brain2/data/poi_fallback.json）回答；HMI／demo 檢查表可看這個旗標
        snapshot["poi_fallback_active"] = breaker_open()
        # 2026-10-05新增（Google Places）：最近一次成功拿到店家資料的來源 google／osm／fallback；還沒查過是 none
        snapshot["poi_provider"] = poi_last_provider()
        return jsonify(snapshot)


# ---------------------------------------------------------------------------
# 2026-10-03必修（判斷端 5）：demo 快速重置。比喻：舞台劇換場時的「一鍵歸位」——
# 台上演完一輪（urgent、對話、事件累積）要在幾秒內回到乾淨狀態，不用重開伺服器、也不用等 15 秒維持期。
# 只有環境變數 BRAIN2_DEMO_MODE=1 才註冊這條路由；沒開時它根本不存在（404），避免正式環境被人隨手 POST 清掉警示。
# ---------------------------------------------------------------------------
def reset_demo_state() -> None:
    global _result_version, _alert_episode_version, _urgent_hold_until, _current_alert_signal_type
    global _pending_signal_type, _pending_signal_count, _alert_needs_background, _pending_background_args
    global _last_raw_priority, _conversation_turn, _conversation_extended, _episode_answered
    global _gauge_ready, _last_urgent_episode_at, _last_route_destination
    with _result_lock:
        _gauge_ready = False  # 換場＝儀表重新計算，等大腦①下一次回報
        _last_urgent_episode_at = 0.0
        # episode 編號「加一」而不是歸零：HMI 用「數字變了」當觸發，歸零後下一段 episode 若剛好
        # 又是 1，HMI 會以為沒變而不唸警示；加一同時讓還在跑的背景加值因版本不符而被丟棄，
        # 不會把舊的 urgent 文字寫回來（_result_version 同理，給環境問候那條背景用）
        _alert_episode_version += 1
        _result_version += 1
        _urgent_hold_until = 0.0
        _last_raw_priority = "none"
        _current_alert_signal_type = ""
        _pending_signal_type = ""
        _pending_signal_count = 0
        _alert_needs_background = False
        _pending_background_args = None
        latest_result.update(
            {
                "has_alert": False,
                "priority": "none",
                "message": "",
                "source": "template",
                "reference": "",
                "enhancing": _background_busy or _environmental_busy,
                "episode_id": _alert_episode_version,
                "signal_type": "",
                "confidence": 0.0,
                "fatigue_index": 0,
            }
        )
    with _conversation_lock:
        _conversation_turn = 0
        _conversation_extended = False
        _episode_answered = False
        _last_route_destination = None
        _nav_reset_locked()
    # 事件歷史（15 分鐘 3 次哈欠、60 秒 20 次閉眼的累積）也清掉，否則下一輪 demo 第一次哈欠就可能誤升 urgent
    clear_history()


def register_demo_routes(flask_app) -> bool:
    """BRAIN2_DEMO_MODE=1 才註冊 POST /demo/reset；回傳有沒有註冊（給測試用）。"""
    if os.environ.get("BRAIN2_DEMO_MODE") != "1":
        return False

    def demo_reset():
        reset_demo_state()
        return jsonify({"ok": True, "episode_id": latest_result["episode_id"]})

    flask_app.add_url_rule("/demo/reset", "demo_reset", demo_reset, methods=["POST"])
    return True


register_demo_routes(app)


if __name__ == "__main__":
    # 這段只有直接執行這個檔案（python -m brain2.app）才會跑到，
    # 被別的檔案 import 的時候不會執行——這是 Python 的標準寫法。
    # port 用 5001 不用 5000，因為 macOS 的 AirPlay Receiver 預設佔用 5000
    # 2026-10-01新增（§1.2）：正式啟動才開雲端後台支援層；pytest不會走到這裡
    start_background_services()
    app.run(host="0.0.0.0", port=5001)
