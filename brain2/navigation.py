# 2026-10-02新增（導航）：「導航提議／換目的地」的純函式狀態機。
# 比喻：這是一位副駕——先問「要不要帶你去那間店？」，聽你回「好／不要／換一間／
# 改去別的地方」，再決定下一句話。這個檔案只負責「聽懂這句話屬於哪一種」跟
# 「這輪該回什麼、狀態變成什麼」；查地圖（網路）由呼叫端用 lookup_fn 注入、
# 狀態存哪裡由 app.py 管，所以完全不碰 Flask 與網路，好測試。
#
# 為什麼用規則、不經過意圖分類器：「好」「不要」這種短回答，分類器是訓練來分
# need_rest/fine/question 的，會亂判（「好」可能被當 fine）；導航確認是封閉小集合，
# 規則最準、最快、離線也能用。
import re

from brain2.fatigue_words import DISTRESS
from brain2.intent_safety import safety_override
from brain2.negation import mask_places
from brain2.nearby_stops_client import _POI_KEYWORDS, _POI_QUERIES, detect_poi_query
from brain2.stt_normalize import normalize_stt

# 等待確認最多幾輪；超過就當作拒絕結束，避免導航提議一直卡住對話
MAX_NAV_TURNS = 2

DECLINE_MESSAGE = "好的，請注意行車安全。"

_IGNORED = set("。，！？!?.,…～~ 、\t\n　「」『』“”\"'")
_FILLER = set("啊啦喔哦欸呀耶哈")  # 語助詞，判斷「整句是不是只有確認詞」時直接略過

# 確認詞：整句必須「只由」這些詞組成才算確認，避免「好累」「我好想睡」被當成「好」
_CONFIRM_TOKENS = sorted(
    ["好的", "好", "可以", "沒問題", "沒有問題", "走吧", "走", "要", "ok", "okay", "行", "對",
     "導航", "帶我去", "開始", "麻煩你了", "麻煩你", "麻煩", "拜託", "請", "謝謝", "嗯", "就", "那", "吧", "這樣", "是"],
    key=len,
    reverse=True,
)
_CONFIRM_RE = re.compile("(?:" + "|".join(re.escape(t) for t in _CONFIRM_TOKENS) + ")+")

_DECLINE_WORDS = ("不要", "不用", "不必", "不需要", "取消", "算了", "先不要", "不去", "不想去", "免了", "別導航")

# 2026-10-02新增（導航 fix round 2, I-2）：拒絕必須「整句」只由拒絕詞＋客套詞組成。
# 原本用子字串比對，「不用擔心我有點睏」「不要緊我只是累」會被當成拒絕而結束對話，
# 等於把疲勞訊號吞掉。整句比對後，這類句子回 none，走原本意圖／安全路徑。
_DECLINE_FILLER_TOKENS = sorted(
    ["了", "謝謝你", "謝謝", "謝啦", "的", "好的", "好", "嗯", "導航", "這間", "這個", "這家", "吧",
     "先", "我", "你", "真的", "還是", "現在", "那", "就", "抱歉", "不好意思", "再說", "去", "了啦"],
    key=len, reverse=True,
)
# 明確不是拒絕的片語（即使剩餘部分碰巧是拒絕詞）
_NOT_DECLINE_RE = re.compile(r"不用擔心|不要緊|不必擔心|要不要|不用[了啦]?[,，]?\s*(?:但|可是|不過|只是)")

# 改變主意的明確訊號：有這些字時，即使句子裡同時有「不要」也不當成拒絕（「不要這間，換超商」）
_CHANGE_CUES = ("換", "改")

# 「去／到／導航到…＋地名」的句型。前綴允許口語贅詞；觸發詞長的排前面
_NAMED_RE = re.compile(
    r"^(?:好|嗯|喔|對|那|我|們|要|想|就|還是|直接|幫|請|麻煩|先|改|換|開始|馬上|立刻|現在)*"
    # 2026-10-05新增：駕駛也會說「規劃路線到／規劃去」
    r"(?:規劃路線到|規劃路線去|規劃到|規劃去|導航到|導航去|導航至|帶我去|帶我過去|帶我到|前往|導航|去|到)(.*)$"
)
_TRAILING_RE = re.compile(r"(?:吧|啦|啊|喔|謝謝|好嗎|可以嗎|一下|就好|好了|謝啦)+$")
_ASK_WORDS = ("目的地", "地方", "別的", "其他", "導航")
_GENERIC_MODIFIER_RE = re.compile(r"^(?:最近的|附近的|最近|附近|一間|一個|一家|個|間|家|找個|找|上個|上|看看)+")
# 「去」後面接的不是地名的情形
_PRONOUN_REST = {
    "那", "那裡", "那邊", "那兒", "那間", "那個", "那家",
    "這", "這裡", "這邊", "這間", "這個", "這家", "過去",
    "原本的地方", "路線", "這條", "這條路線", "這條路",
    "目前路線", "目前的路線", "目前出現的路線", "現在的路線",
    "這個路線", "上面那個", "剛剛那個", "剛才那個", "現在這個",
    "目的地", "這個目的地", "那個目的地",
}
_NOT_A_PLACE = ("哪", "休息", "睡", "累", "睏", "廁所", "多久", "多遠", "什麼")

# 這兩類關鍵字太容易出現在非導航的句子（「我想停車休息」「加油！」），
# 要有明確的詞或「去／到／換／改／導航／找」動作詞才算在指定類型
_WEAK_POI = {"parking": "停車場", "fuel": "加油站"}
_MOTION_CUES = ("去", "到", "換", "改", "導航", "找", "規劃")
# 地名線索（不含去／到／導航，那些是動作詞）：句子裡出現這些字才像在講地點
_PLACE_CLUES = ("站", "路", "街", "區", "市", "縣", "鎮", "鄉", "村", "公園", "學校", "大學", "醫院", "車站", "交流道",
                "夜市", "廣場", "橋", "港", "機場", "大樓", "飯店", "店")


def _clean(text: str) -> str:
    return "".join(ch for ch in text if ch not in _IGNORED).strip()


def is_decline(text: str) -> bool:
    """整句拒絕：去掉標點／語助詞後，只剩拒絕詞與客套詞。"""
    if _NOT_DECLINE_RE.search(text):
        return False
    t = "".join(ch for ch in text if ch not in _IGNORED and ch not in _FILLER)
    found = False
    while t:
        for word in sorted(_DECLINE_WORDS, key=len, reverse=True):
            if t.startswith(word):
                t = t[len(word):]
                found = True
                break
        else:
            for tok in _DECLINE_FILLER_TOKENS:
                if t.startswith(tok):
                    t = t[len(tok):]
                    break
            else:
                return False
    return found


# 2026-10-02新增（導航 fix round 2, I-1）：症狀／不適字詞。asking 狀態下，含這些詞的句子
# 絕不能被當成地名（「我不舒服」曾變成 propose(query="我不舒服")），要送回意圖／安全路徑
def is_distress(text: str) -> bool:
    cleaned = _clean(normalize_stt(text))
    # 「休息站／休息區」是地名不是疲勞，先遮掉再比對（跟 intent_safety 同一個做法）
    if any(w in mask_places(cleaned) for w in DISTRESS):
        return True
    # 既有的強疲勞詞檢查（含否定處理）：判 need_rest 代表命中
    return safety_override(cleaned, "unclear", 0.0)[0] == "need_rest"


# 2026-10-03修正（終審 I-4）：地名候選要「像地名」才接受，否則寧可交回意圖流程，
# 也不要把「時候再說」「家了」「你的」這種句尾碎片拿去 Google 地圖搜尋
_PLACE_SUFFIXES = ("站", "路", "街", "區", "市", "縣", "鄉", "鎮", "村", "公園", "學校", "大學", "醫院", "車站",
                   "交流道", "休息站", "超商", "加油站", "廁所", "機場", "港", "大樓", "飯店", "店", "夜市", "廣場", "橋",
                   "科大", "高中", "國小", "國中", "火車站", "服務區", "休息區")
_PLACE_STOPWORDS = ("時候", "家了", "你的", "我", "再說", "現在", "等等", "叫我", "了")
_NOT_PLACE_EXACT = ("對不起", "不好意思", "抱歉", "到了", "謝謝", "沒事", "沒關係", "嗯嗯", "可以", "知道了", "好吧",
                    "隨便", "好煩", "要不要", "算了吧", "不知道", "隨便啦", "都可以", "都行", "你決定", "不曉得", "再說", "那邊")
# 一聽就不是地名的固定片語（「到時候再說」「到家了」「去你的」）
_FIXED_PHRASES = ("到時候", "到底", "到了", "到家", "去你的", "去死", "到現在", "到時")


def looks_like_place(text: str) -> bool:
    t = _clean(text)
    if len(t) < 2 or t in _NOT_PLACE_EXACT or any(bad in t for bad in _NOT_A_PLACE) or is_distress(t):
        return False
    # 2026-10-03修正（fix round 2, I-B）：拿掉「2–8 字且不含停用詞」的保底規則——它會把「都好」
    # 「你說呢」「頭好昏」「到下個路口左轉」都變成地名。只接受地點字尾或 POI 關鍵字
    return t.endswith(_PLACE_SUFFIXES) or detect_poi_query(t) is not None


def _poi_type_in(text: str) -> str | None:
    poi_type = detect_poi_query(text)
    if poi_type is None:
        return None
    weak = _WEAK_POI.get(poi_type)
    if weak and weak not in text and not any(cue in text for cue in _MOTION_CUES):
        return None
    return poi_type


def classify_nav_reply(text: str) -> tuple[str, str | None]:
    """把駕駛回話分成 (種類, 值)：
    ("confirm", None) / ("decline", None) / ("change_type", poi_type) / ("named", 地名) / ("none", None)。
    順序有意義：換類型 > 拒絕 > 指定地名 > 確認。例如「不要這間，換超商」是換類型而不是拒絕；
    「帶我去」是確認，「帶我去台中車站」是指定地名。"""
    # 2026-10-02新增（導航 fix round 1）：先糾正語音辨識錯字（既有管線、很便宜）再擷取地名；
    # 地名本身仍是純文字，實際搜尋由 Google 地圖負責
    cleaned = _clean(normalize_stt(text))
    if not cleaned:
        return ("none", None)
    lowered = cleaned.lower()
    # 2026-10-03修正（終審 C-1／I-3／I-4）：含疲勞／不適詞的句子一律不是導航指令，交給意圖／安全路徑
    # （「去醫院我胸口好痛」「我好累，換超商」）
    if is_distress(cleaned):
        return ("none", None)
    has_change_cue = any(cue in cleaned for cue in _CHANGE_CUES)

    # 1. 換類型：句子含 POI 關鍵字。拒絕詞存在時，要有「換／改／去／到／找／導航」才算換
    #    （「不要加油站」是拒絕、「不要這間，換加油站」才是換）
    poi_type = _poi_type_in(cleaned)
    declined = any(word in cleaned for word in _DECLINE_WORDS)  # 寬鬆：只用來決定「含類型詞時算不算換類型」
    if poi_type is not None:
        if not declined or has_change_cue:
            # 「去彰化基督教醫院」含「醫院」但指的是特定地點：「去」後面除了泛稱修飾詞
            # （最近的／附近的／一間）外不只是類型關鍵字本身，就視為指定地名
            named = _NAMED_RE.match(cleaned)
            if named:
                core = _GENERIC_MODIFIER_RE.sub("", _TRAILING_RE.sub("", named.group(1)).strip())
                if len(core) >= 2 and core not in _POI_KEYWORDS.get(poi_type, ()):
                    name_text = _TRAILING_RE.sub("", named.group(1)).strip()
                    if looks_like_place(name_text):
                        return ("named", name_text)
                    return ("none", None)
            return ("change_type", poi_type)

    # 2. 拒絕
    if is_decline(cleaned) and not has_change_cue:
        return ("decline", None)

    # 3. 指定地名
    match = _NAMED_RE.match(cleaned)
    if match and any(fp in cleaned for fp in _FIXED_PHRASES):
        return ("none", None)
    if match:
        rest = _TRAILING_RE.sub("", match.group(1)).strip()
        if rest == "" or rest in _PRONOUN_REST:
            # 「好，帶我去」「可以去」「去那邊」：只是確認
            return ("confirm", None)
        if "哪" in rest and has_change_cue:
            return ("ask", None)  # 「改去哪裡」
        if looks_like_place(rest):
            return ("named", rest)
        return ("none", None)

    # 3.5 籠統換點：只說要換、沒說換什麼（「換個目的地」「我要換地方」）→ 問駕駛要去哪
    if has_change_cue and any(w in cleaned for w in _ASK_WORDS):
        return ("ask", None)

    # 4. 確認：整句只由確認詞（與語助詞）組成
    stripped = "".join(ch for ch in lowered if ch not in _FILLER)
    if stripped and _CONFIRM_RE.fullmatch(stripped):
        return ("confirm", None)

    return ("none", None)


_MOTION_WORDS = ("去", "到", "換", "改", "帶我去")
_QUESTION_WORDS = ("嗎", "多遠", "多久", "幾", "怎麼", "哪", "為什麼", "有沒有")


def detect_midway_change(text: str) -> tuple[str, str | None]:
    """導航中途（不在等待確認狀態）的換點請求。回 (change_type|named|ask, 值)，不是換點請求回 ("none", None)。
    2026-10-03修正（終審 I-3）：觸發條件＝（去／到／換／改／帶我去）＋（POI 關鍵字或地名線索）且句中
    沒有疲勞／不適詞。原本「換／改＋地方／去／到」太寬，第一句回話「我好累，換個地方」被攔去問
    「要改去哪裡？」、need_rest 沒被記錄；「我換到內線了」也被當成要去『內線了』。
    問句（「到前面的休息站還有多遠」）不是換點，除非有換／改。"""
    # 2026-10-02新增：觸發判斷前也先糾正語音辨識錯字，免得錯字害觸發詞漏掉
    cleaned = _clean(normalize_stt(text))
    if not cleaned or is_distress(cleaned):
        return ("none", None)
    if not any(w in cleaned for w in _MOTION_WORDS):
        return ("none", None)
    has_change_cue = any(c in cleaned for c in _CHANGE_CUES)
    if not has_change_cue and any(w in cleaned for w in _QUESTION_WORDS):
        return ("none", None)
    clue = (
        detect_poi_query(cleaned) is not None
        or any(c in cleaned for c in _PLACE_CLUES)
        or any(c in cleaned for c in ("導航", "目的地", "地方"))
    )
    if not clue:
        return ("none", None)
    kind, value = classify_nav_reply(cleaned)
    if kind in ("change_type", "named", "ask"):
        return (kind, value)
    return ("none", None)


_NAV_INTENT_CUES = ("導航", "帶我去", "帶我過去", "帶我到", "帶路", "路線")


def is_start_current_route_request(text: str) -> bool:
    """判斷駕駛是否要求直接導航到目前畫面上已出現的路線（如「幫我導航」「開始導航」「導航過去」「導航到目前路線」）。"""
    cleaned = _clean(normalize_stt(text))
    if not cleaned or is_distress(cleaned) or is_decline(cleaned):
        return False
    if any(w in cleaned for w in _QUESTION_WORDS):
        return False
    if not any(cue in cleaned for cue in _NAV_INTENT_CUES):
        return False
    if cleaned in ("幫我帶路", "帶路", "直接帶路", "導航", "開始導航", "幫我導航", "請幫我導航", "直接導航"):
        return True
    kind, _ = classify_nav_reply(cleaned)
    return kind == "confirm"


# 2026-10-03修正（駕駛實測 D-1）：沒有待答問題時的客套回應（「好」「嗯好」「知道了」「OK」「了解」）。
# 實測：系統建議休息、駕駛回「好」，卻被當成全新句子送去分類，反問「還是其實沒問題呢？」。
# 這裡只判斷「整句只由客套詞組成」；要不要回「好的，請小心駕駛」由 app.py 依「本 episode 是否
# 已經回過 need_rest／fine」決定。刻意不含「沒事／沒問題」——那是對「還好嗎」的實質回答，要走分類
_ACK_TOKENS = sorted(
    ["好的", "好喔", "好", "嗯", "知道了", "知道", "okay", "ok", "了解", "瞭解", "收到", "謝謝", "行", "對", "是"],
    key=len, reverse=True,
)
_ACK_RE = re.compile("(?:" + "|".join(re.escape(t) for t in _ACK_TOKENS) + ")+")


def is_acknowledgement(text: str) -> bool:
    t = "".join(ch for ch in _clean(normalize_stt(text)).lower() if ch not in _FILLER)
    return bool(t) and _ACK_RE.fullmatch(t) is not None


# ---------------------------------------------------------------- payload 組裝

def build_destination(name=None, lat=None, lon=None, query=None, distance_m=None, poi_type=None) -> dict:
    return {
        "name": name,
        "lat": lat,
        "lon": lon,
        "query": query,
        "distance_m": distance_m,
        "poi_type": poi_type,
    }


def destination_from_record(record: dict) -> dict:
    # nearby_stops_client.find_nearest_poi_record 的結果 → 對外 destination 物件（query 為 None）
    return build_destination(
        name=record["name"], lat=record["lat"], lon=record["lon"],
        distance_m=record.get("distance_m"), poi_type=record.get("poi_type"),
    )


def destination_from_query(query: str) -> dict:
    # 指定地名：沒有座標，交給車機介面丟給 Google 地圖自己找；name 也填地名，
    # 因為 start 規定一定要帶 name
    return build_destination(name=query, query=query)


def nav_payload(action: str, destination: dict) -> dict:
    return {"action": action, "destination": destination}


def propose(destination: dict) -> dict:
    return nav_payload("propose", destination)


def start(destination: dict) -> dict:
    return nav_payload("start", destination)


def ask_destination() -> dict:
    # 2026-10-02新增（導航 fix round 1）：籠統換點 → 問去哪；不是 propose，destination 為 null
    return {"action": "ask_destination", "destination": None}


def cancel(destination: dict | None = None) -> dict:
    return nav_payload("cancel", destination if destination is not None else build_destination())


# ---------------------------------------------------------------- 話術

def _distance_text(distance_m) -> str:
    if distance_m is None:
        return ""
    return f"，距離約 {distance_m / 1000:.1f} 公里"


def rest_stop_proposal_message(destination: dict) -> str:
    # 2026-10-02新增（導航）：need_rest 之後的提議句（負責人指定句型）
    # 2026-10-02改（fix round 1）：話術跟實際查到的類型一致（休息站／超商…）
    label = _label_for(destination.get("poi_type") or "rest_area")
    return f"建議您先找地方休息。最近的{label}是{destination['name']}{_distance_text(destination.get('distance_m'))}，要導航過去嗎？"


def _label_for(poi_type: str) -> str:
    return _POI_QUERIES[poi_type][1] if poi_type in _POI_QUERIES else "地點"


def change_type_proposal_message(destination: dict) -> str:
    label = _label_for(destination.get("poi_type") or "")
    return (
        f"最近的{label}是{destination['name']}{_distance_text(destination.get('distance_m'))}，"
        f"要導航到{destination['name']}嗎？"
    )


def named_proposal_message(query: str) -> str:
    return f"要導航到『{query}』嗎？"


def start_message(destination: dict) -> str:
    return f"好的，開始導航到{destination['name']}。"


# ---------------------------------------------------------------- 狀態機

ASK_MESSAGE = "好的，要改去哪裡？"


# 2026-10-03修正（終審 C-1）：規則聽不懂的回話達到輪數上限時，收尾用保底安全訊息並配警示音，
# 不再唸「好的，請注意行車安全」（那句只該出現在駕駛明確拒絕時）。放在這裡而不是
# conversation_agent，是為了避免兩個模組互相 import
SAFE_FALLBACK_MESSAGE = "為了您的安全，建議先找地方休息，再繼續上路。"


def _cap_result(pending):
    return _result(True, SAFE_FALLBACK_MESSAGE, cancel(pending), True, None, 0, False, alert_sound=True)


def _result(handled, message=None, navigation=None, over=False, pending=None, turns=0, asking=False, alert_sound=False):
    return {
        "alert_sound": alert_sound,
        "handled": handled,
        "message": message,
        "navigation": navigation,
        "conversation_over": over,
        "pending": pending,
        "turns": turns,
        "asking": asking,
    }


def _ask_result(pending, turns, message=ASK_MESSAGE):
    # 留在等待狀態（asking=True），下一句當成換類型／地名解析；原提議（若有）保留
    return _result(True, message, ask_destination(), False, pending, turns, True)


def _repropose(kind, value, pending, turns, lookup_fn, *, reset_turns: bool, asking: bool = False):
    # 換類型／指定地名 → 產生新提議。換類型查不到時，若原本有提議就留著原提議繼續等，
    # 沒有（導航中途換點）就單純告知查不到、不動目前導航
    if kind == "named":
        destination = destination_from_query(value)
        return _result(True, named_proposal_message(value), propose(destination), False,
                       destination, 0 if reset_turns else turns)
    label = _label_for(value)
    try:
        record = lookup_fn(value)
    except Exception:
        record = None
    if record is None:
        if asking:
            return _ask_result(pending, turns, f"附近查不到{label}，要改去哪裡？")
        if pending is not None:
            return _result(True, f"附近查不到{label}，還是要導航到{pending['name']}嗎？", None, False, pending, turns)
        return _result(True, f"不好意思，附近查不到{label}。", None, False, None, 0)
    destination = destination_from_record(record)
    return _result(True, change_type_proposal_message(destination), propose(destination), False,
                   destination, 0 if reset_turns else turns)


_CLAUSE_SPLIT_RE = re.compile(r"[，,。、！？!?…\s]+")


_BARE_FILLER_CHARS = set("嗯喔哦欸啊呃恩唔噢")  # 2026-10-03 fix round 3：不含「是」——單獨的「是」是確認
_BARE_FILLER_RE = re.compile(r"^是[喔哦欸]+$")  # 「是喔」是附和，不是確認


def _is_bare_filler(reply: str) -> bool:
    t = _clean(reply)
    return bool(t) and (all(ch in _BARE_FILLER_CHARS for ch in t) or _BARE_FILLER_RE.fullmatch(t) is not None)


# 疲勞句裡「同意」的判斷用較嚴的確認詞：不含「嗯」「就」「那」「吧」這些附和／連接詞
# （「嗯，我好睏」不是同意，要走意圖流程）
_FATIGUE_CONFIRM_TOKENS = sorted(
    ["好的", "好", "可以", "行", "走吧", "走", "要", "ok", "okay", "沒問題", "對", "是", "帶我去", "開始"],
    key=len, reverse=True,
)
_FATIGUE_CONFIRM_RE = re.compile("(?:" + "|".join(re.escape(t) for t in _FATIGUE_CONFIRM_TOKENS) + ")+")
# 沒有標點的確認開頭：「好我好累」「好啊我想休息」「可以啦我累了」。確認詞後面必須緊接 我／啦／喔／啊／那／就／然後，
# 所以「好累」「好睏」「好想睡」（好＋疲勞字）永遠不會被當成確認
_CONFIRM_PREFIX_RE = re.compile(r"^(?:好的|好|可以|行|走吧|ok)(?:[我啦喔啊那就吧]|然後)")


def _confirms_despite_fatigue(reply: str) -> bool:
    text = normalize_stt(reply)
    # 2026-10-03 fix round 3：整句只要有任何拒絕詞（不用了／不要／不想去／算了／先不要…）就不是同意
    # （「好，不用了，我只是有點累」「對，我不想去，好累」→ 走意圖流程）
    if any(w in text for w in _DECLINE_WORDS):
        return False
    clauses = [c for c in _CLAUSE_SPLIT_RE.split(text) if c]
    if not clauses:
        return False
    first = "".join(ch for ch in clauses[0].lower() if ch not in _FILLER and ch not in _IGNORED)
    if first and _FATIGUE_CONFIRM_RE.fullmatch(first):
        return True
    if _CONFIRM_PREFIX_RE.match("".join(ch for ch in text.lower() if ch not in _IGNORED)):
        return True
    return "帶我去" in text


def handle_waiting_reply(reply: str, pending: dict | None, turns: int, lookup_fn, asking: bool = False) -> dict:
    """等待導航確認時的一輪。回傳 dict：
    handled=False 表示「規則聽不懂」，呼叫端改走原本的意圖分類，turns 已 +1 要存回去；
    handled=True 則直接用 message/navigation/conversation_over，並把 pending/turns/asking 存回
    （pending=None 且 asking=False 代表流程結束）。
    2026-10-02改（fix round 1）：確認／拒絕／換類型／指定地名「任何一輪」都有效；
    2 輪上限只算「規則都聽不懂」的回話（含重複籠統換點），超過才唸拒絕句結束。
    re-propose 會讓輪數歸零——新提議給新的 2 輪機會。
    asking=True（剛問過「要改去哪裡？」）：確認詞沒有意義（沒有可確認的目的地），
    且「純地名」（沒有去／到）也當地名。"""
    # 2026-10-03修正（終審 C-1，安全）：疲勞／不適的回話永遠不計入輪數上限，也不被規則吞掉——
    # 直接交回意圖／安全路徑（handled=False，turns 不變）。原本連說三次「我好睏」第 3 句會被當成
    # 拒絕、唸「請注意行車安全」並結束對話（沒有警示音）。只有「真的聽不懂」的回話才計輪
    # 2026-10-03修正（fix round 2, M-e）：單獨的「嗯／喔／是喔／欸」只是附和或猶豫，不算確認。
    # 等提議時簡短再問一次（維持等待、不計輪數）；「嗯好」「好」「好啊」「可以」仍是確認
    if not asking and pending is not None and pending.get("name") and _is_bare_filler(reply):
        return _result(True, f"請問要導航到{pending['name']}嗎？說好或不要。", propose(pending), False, pending, turns)
    if is_distress(reply):
        # 2026-10-03修正（fix round 2, C-A）：「好，我好累」「好啊我想休息」是累的駕駛最自然的同意說法。
        # 等提議時，第一個小句（逗號／句號／空白前）本身就是確認詞，或句子有「帶我去」且沒拒絕詞，
        # 就立刻開始導航並配警示音（把疲勞記下來、同時帶他去休息）；不再把整句丟回意圖流程
        # 反覆重提議、最後被取消
        if not asking and pending is not None and pending.get("name") and _confirms_despite_fatigue(reply):
            return _result(
                True, f"好的，開始導航到{pending['name']}，請小心駕駛。", start(pending), True, None, 0, False,
                alert_sound=True,
            )
        return _result(False, None, None, False, pending, turns, asking)
    kind, value = classify_nav_reply(reply)
    if asking and kind == "none":
        bare = _clean(normalize_stt(reply))
        if looks_like_place(bare):
            kind, value = "named", bare
        else:
            turns += 1
            if turns > MAX_NAV_TURNS:
                return _cap_result(pending)
            if any(bad in bare for bad in _NOT_A_PLACE):
                # 2026-10-02新增（fix round 3，安全）：被「睡／累／休息」這類字擋掉的不是聽不清楚，
                # 而是駕駛在講自己的狀況 → 交回意圖／安全路徑，不回「沒聽清楚地點」
                return _result(False, None, None, False, pending, turns, True)
            return _ask_result(pending, turns, "抱歉，沒聽清楚地點，請再說一次")
    if asking and kind == "confirm":
        kind = "ask"
    if kind == "confirm" and pending is not None and pending.get("name"):
        return _result(True, start_message(pending), start(pending), True, None, 0)
    if kind == "decline":
        return _result(True, DECLINE_MESSAGE, cancel(pending), True, None, 0)
    if kind in ("change_type", "named"):
        return _repropose(kind, value, pending, turns, lookup_fn, reset_turns=True, asking=asking)
    turns += 1
    if turns > MAX_NAV_TURNS:
        return _cap_result(pending)
    if kind == "ask":
        return _ask_result(pending, turns)
    return _result(False, None, None, False, pending, turns, asking)


def handle_midway_change(reply: str, lookup_fn) -> dict | None:
    """不在等待狀態時的導航請求；不是導航請求回 None。查到目的地後直接開始導航（action=start）。"""
    kind, value = detect_midway_change(reply)
    if kind == "none":
        return None
    if kind == "ask":
        return _ask_result(None, 0)
    if kind == "named":
        destination = destination_from_query(value)
        return _result(True, start_message(destination), start(destination), True, None, 0)
    label = _label_for(value)
    try:
        record = lookup_fn(value)
    except Exception:
        record = None
    if record is None:
        return _result(True, f"不好意思，附近查不到{label}。", None, True, None, 0)
    destination = destination_from_record(record)
    dist_km = destination.get("distance_m")
    dist_str = f"（距離約 {dist_km / 1000:.1f} 公里）" if isinstance(dist_km, (int, float)) else ""
    return _result(
        True,
        f"好的，直接開始導航到{destination['name']}{dist_str}。",
        start(destination),
        True,
        None,
        0,
    )
