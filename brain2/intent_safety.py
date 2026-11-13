import re

from brain2.fatigue_words import (
    DISMISS, EMERGENCY, IMPAIRED, MICROSLEEP, NEGATORS, STRONG_FATIGUE, mask_negation_exceptions,
)
from brain2.negation import clause_before, mask_places

# 2026-10-02新增（意圖保險）：安全關鍵字覆蓋（safety keyword override）。
# 比喻：像煙霧警報器——模型說「沒事」，但句子裡明明有「想睡」，寧可多問一句也不能漏報（漏報的代價是車禍）。
# 只在模型判 fine / unclear 時才介入；question、need_rest 不動。
# 強疲勞詞前面「同一小句、緊鄰 2 字內」有否定（不、沒、哪有；沒有／不會含在內）就不覆蓋。
# 已知偏保守的情況（寧可多問一句）：「不是很想睡」「沒那麼想睡」「哪有可能想睡」的否定離強詞超過 2 字，仍會被覆蓋成 need_rest。
# 這個想法沿用 ml/dataset.py 的 label_hint（否定視窗、地名遮蔽），但這裡視窗更窄（2 字）、只看強詞，
# 因為覆蓋是「強制改判」，要比標註稽核更保守。
STRONG_FATIGUE_WORDS = STRONG_FATIGUE  # 2026-10-03：詞表搬到 fatigue_words.py（單一來源），舊名稱保留
_NEGATORS = NEGATORS
CONFIDENCE_FLOOR = 0.6


def safety_override(text: str, label: str, confidence: float) -> tuple[str, float, str | None]:
    if label not in ("fine", "unclear"):
        return label, confidence, None
    # 「休息站」是地名不是疲勞，先遮掉，免得「需要休息站」誤中「需要休息」
    cleaned = mask_places(text)
    # 2026-10-03修正（終審 I-6）：「受不了／睡不飽／不行」裡的「不」不是否定。判斷否定時用
    # 遮掉例外片語的版本（同長度，index 對得上）；比對強詞仍用 cleaned
    neg_view = mask_negation_exceptions(cleaned)
    # 被否定的強詞範圍先記下來：「沒在打瞌睡」的「打瞌睡」被否定了，
    # 裡面較短的「瞌睡」（前面只剩一個「打」，看不到「沒」）也要跟著算被否定，不然會誤蓋
    negated_spans: list[tuple[int, int]] = []
    hits: list[tuple[int, int, str]] = []
    for word in STRONG_FATIGUE_WORDS:
        for match in re.finditer(re.escape(word), cleaned):
            window = clause_before(neg_view, match.start())[-2:]
            if any(neg in window for neg in _NEGATORS):
                negated_spans.append((match.start(), match.end()))
            else:
                hits.append((match.start(), match.end(), word))
    for start, end, word in hits:
        if not any(ns <= start and end <= ne for ns, ne in negated_spans):
            return "need_rest", max(confidence, CONFIDENCE_FLOOR), word
    return label, confidence, None


# ---------------------------------------------------------------------------
# 2026-10-03修正（最終體檢 M1）：緊急／酒駕用藥預規則（pre-rule）。
# 比喻：像車上的「緊急停止鈕」——不管對話進行到哪一步（等導航確認、延伸模式、剛警示完），
# 按下去就直接處理，不經過任何意圖分類。命中就回固定句＋警示音＋結束對話。
# 否定處理：「我沒有喝酒」「不是車禍」「沒有撞車」不能觸發。做法是看「關鍵詞正前面」是不是以否定結尾
# （沒／沒有／不／不是／未／無／別 ＋ 可選的 有／曾／會／是／想／要／敢／能／可 ＋ 可選的 吃／喝／服…），
# 而不是看固定視窗：視窗法會把「我沒事但是撞車了」的「沒事」誤當成否定而漏掉真正的車禍（漏報代價是人命）。
# ---------------------------------------------------------------------------
EMERGENCY_MESSAGE = "請立即靠邊安全停車，必要時撥打 119。"
# 2026-10-03修正（修正輪 2 I-a）：不再說「改由他人駕駛」——駕駛可能是清醒的代駕，叫他把車交給喝醉的人是危險建議
IMPAIRED_MESSAGE = "酒後或用藥請勿駕駛，請立即找安全地點停車休息。"
# 否定＝「關鍵詞正前面」以 沒／不／未／無／別 結尾，中間允許「助動詞（有／會／是／想／要／敢／能／可以／需要／用）」
# 與「動作（叫／打／撥／去／找／吃／喝…）」：不用叫救護車、不需要救護車、沒有要叫救護車、不用打119 都算否定。
_NEGATED_BEFORE = re.compile(
    r"(?:沒|不|未|無|別)(?:有|曾|會|是|想|要|敢|能|可以|可|需要|用)?(?:要|想)?"
    r"(?:叫|打|撥|去|找|吃|喝|服|嗑|用|吸|開|發生|出|碰|遇)?(?:過|了|到)?$"
)


# 2026-10-03修正（修正輪 2 C1'）：命中片語裡含「數量／淡化」字眼（多少、很多、太多、幾杯／罐／瓶／口、一點、一些、不多），
# 前面的「沒」不是否定而是淡化承認（「我沒喝多少酒」＝有喝只是不多），照樣算 impaired
_QUANTITY_IN_SPAN = re.compile(r"多少|很多|太多|幾[杯罐瓶口]|一點|一些|不多")
# 2026-10-03必修（判斷端 2）：第三人稱喝酒改成「反向規則」。
# 舊做法是列一張「第三人稱名單」（朋友／乘客…），名單外的說法（旁邊的人／後座／副駕）就漏網，
# 實測「我旁邊的人喝醉了」被當酒駕（駕駛沒喝卻被勸「請勿駕駛」＝誤報）。
# 反向規則：只有「駕駛本人」在喝才觸發 impaired——
#   (a) 喝字前面同一小句有「我／自己」，而且最後一個「我」之後沒接別的人（我朋友／我旁邊的人 → 不算）；
#   (b) 或喝字前面沒有任何主詞（無主詞：「喝了兩罐啤酒」「喝多了」「昨晚喝了酒」）。
# 其餘（前面有別的主詞：旁邊的人／後座／副駕／朋友／他）一律不觸發。
# 取捨說明：「無主詞也觸發」是刻意偏安全——漏報酒駕的代價是人命，誤報只是多一句勸告。
_THIRD_PERSON = re.compile(
    r"朋友|他們|她們|他|她|乘客|客人|同事|家人|老公|老婆|別人|同學|小孩|爸爸|媽媽|先生|太太|"
    r"旁邊|身邊|後座|副駕|前座|車上|有人|某人|大家|對方|司機|同伴|隊友|室友|客戶|長官|老闆|"
    r"那個人|這個人|的人"
)
# 「我跟朋友都喝了酒」：「我」與別人之間出現 跟／和／與／一起 → 駕駛也在喝（只看別人之前的那段，避免「我旁邊的人也喝了」被當成我）
_WITH_ME = re.compile(r"跟|和|與|一起|還有")
# 無主詞判斷時，這些「時間／語氣／副詞」不算主詞，先剝掉再看前面還剩不剩東西
_SUBJECT_FILLER = re.compile(
    r"剛剛才|剛剛|剛才|剛|方才|之前|先前|稍早|現在|已經|曾經|曾|有點|有|好像|可能|大概|應該|真的|其實|不小心|不好意思|抱歉|"
    r"老實說|說實話|嗯|呃|啊|欸|喔|哦|對|是|因為|所以|但是|但|可是|而且|還|又|也|才|就|只|一直|都|先|再|"
    r"(?:昨|前|今|明)(?:天|晚|日|夜)|早上|早晨|中午|下午|晚上|凌晨|傍晚|"
    r"[^，。！？\s]{1,6}(?:前|後|時|的時候|之前|之後)"
)


def _driver_is_drinker(text: str, start: int, end: int) -> bool:
    # 「喝醉的朋友／喝醉的人」：命中後面緊接「的＋人」→ 喝的是別人
    if text[end:end + 1] == "的" and re.match(r"人|朋友|乘客|客人|同事|家人|他|她|小孩|老公|老婆|同學|司機", text[end + 1:end + 4]):
        return False
    before = clause_before(text, start)
    marks = [i for ch in ("我", "自己") for i in [before.rfind(ch)] if i >= 0]
    if marks:
        tail = before[max(marks) + 1:]
        third = _THIRD_PERSON.search(tail)
        if third:
            # 「我跟朋友都喝了」仍是駕駛在喝；「我朋友喝了」「我旁邊的人喝了」不是
            return bool(_WITH_ME.search(tail[:third.start()]))
        return True
    # 沒有「我」：剝掉時間／語氣詞後前面還有東西 → 有別的主詞（朋友、旁邊的人…）→ 不是駕駛；乾淨才是無主詞
    if _THIRD_PERSON.search(before):
        return False
    return _SUBJECT_FILLER.sub("", before).strip() == ""


def _hit_without_negation(text: str, patterns, third_person_exempt: bool = False) -> str | None:
    cleaned = mask_negation_exceptions(text)
    # 先把所有命中（含位置）收集起來，被否定的範圍記下來；位於「已被否定的較長片語」裡面的較短命中也一併略過
    # （例如「不用叫救護車」：叫救護車被否定，裡面的「救護車」不能再單獨觸發）
    hits: list[tuple[int, int, str]] = []
    negated: list[tuple[int, int]] = []
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            if third_person_exempt and not _driver_is_drinker(text, match.start(), match.end()):
                continue
            negated_here = _NEGATED_BEFORE.search(clause_before(cleaned, match.start()))
            if negated_here and third_person_exempt and _QUANTITY_IN_SPAN.search(match.group(0)):
                negated_here = None  # 「沒喝多少酒」不是否定
            if negated_here:
                negated.append((match.start(), match.end()))
            else:
                hits.append((match.start(), match.end(), match.group(0)))
    for start, end, word in hits:
        if not any(ns <= start and end <= ne for ns, ne in negated):
            return word
    return None


def emergency_check(*texts: str) -> tuple[str, str] | None:
    # 回傳 ("emergency"|"impaired", 命中詞) 或 None。可同時傳原文與糾錯後文字，任一命中就算。
    # 緊急優先於酒駕（同一句話兩種都有時，叫救護車比勸停車更急）
    for kind, words in (("emergency", EMERGENCY), ("impaired", IMPAIRED)):
        for text in texts:
            if not text:
                continue
            hit = _hit_without_negation(text, words, third_person_exempt=(kind == "impaired"))
            if hit is not None:
                return kind, hit
    return None


# ---------------------------------------------------------------------------
# 2026-10-03必修（判斷端 1）：微睡眠／叫它安靜 的預規則。零 AI 呼叫，命中只看詞組＋否定。
# ---------------------------------------------------------------------------
MICROSLEEP_MESSAGE = "您剛剛可能睡著了，請立即靠邊找安全地點停車休息，不要再繼續開。"
DISMISS_MESSAGE = "好的，我先安靜，有需要再叫我。"


def microsleep_check(*texts: str) -> str | None:
    # 回傳命中詞或 None。否定（我沒有睡著／沒有恍神）沿用 emergency 同一套「關鍵詞正前面以否定結尾」的判斷
    for text in texts:
        if text:
            hit = _hit_without_negation(text, MICROSLEEP)
            if hit is not None:
                return hit
    return None


def dismiss_check(*texts: str) -> str | None:
    # 回傳命中詞或 None。呼叫端（app._respond_impl）要先確認句中沒有疲勞／不適詞才當作「安靜收尾」，
    # 因為安全優先於使用者體驗：「閉嘴我好睏」仍要走休息流程
    for text in texts:
        if text:
            for pattern in DISMISS:
                match = re.search(pattern, text)
                if match:
                    return match.group(0)
    return None
