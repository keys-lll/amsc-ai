import pytest

from brain2.intent_safety import STRONG_FATIGUE_WORDS, safety_override


def test_strong_word_overrides_fine_to_need_rest():
    label, confidence, reason = safety_override("還好啦，就是有點想睡", "fine", 0.9)
    assert (label, reason) == ("need_rest", "想睡")
    assert confidence == 0.9  # 原本就高於 0.6，取 max 保持原值


def test_confidence_is_raised_to_floor():
    label, confidence, reason = safety_override("我快睡著了", "unclear", 0.2)
    assert (label, confidence, reason) == ("need_rest", 0.6, "快睡著")


@pytest.mark.parametrize("text", ["我不想睡", "沒有很累", "我哪有累", "我才不想休息", "我不會撐不住", "沒有很睏", "不太想睡", "我沒在打瞌睡，我在聽歌", "我沒有打瞌睡啦"])
def test_negation_blocks_override(text):
    assert safety_override(text, "fine", 0.9) == ("fine", 0.9, None)


def test_question_is_never_overridden():
    assert safety_override("我想睡，附近有休息站嗎", "question", 0.95) == ("question", 0.95, None)


def test_need_rest_is_left_alone():
    assert safety_override("我好睏", "need_rest", 0.8) == ("need_rest", 0.8, None)


def test_place_name_is_not_a_fatigue_word():
    assert safety_override("需要休息站的資訊", "fine", 0.7) == ("fine", 0.7, None)


def test_negation_in_previous_clause_does_not_block():
    # 「沒事，想睡」：沒事在前一小句，不是在否定想睡
    assert safety_override("沒事，想睡", "fine", 0.7)[0] == "need_rest"


def test_no_keyword_no_override():
    assert safety_override("今天天氣很好", "fine", 0.9) == ("fine", 0.9, None)


def test_word_list_is_big_enough():
    assert len(STRONG_FATIGUE_WORDS) >= 25
    for must in ["想睡", "好睏", "很睏", "眼皮重", "撐不住", "快睡著", "打瞌睡", "恍神", "想休息", "要休息", "需要休息", "累到", "累死"]:
        assert must in STRONG_FATIGUE_WORDS


@pytest.mark.parametrize("text", ["不是很想睡", "沒那麼想睡", "哪有可能想睡"])
def test_known_conservative_cases_are_overridden(text):
    # 否定離強詞超過 2 字：依「寧可多問一句」的裁定仍覆蓋成 need_rest（文件化，不是 bug）
    assert safety_override(text, "fine", 0.9)[0] == "need_rest"


def test_real_sentence_with_wo_zai_xiang_shui_hui_lai_is_not_flagged():
    from brain2.stt_normalize import normalize_stt

    text = normalize_stt("我在想誰會來")
    assert safety_override(text, "fine", 0.9) == ("fine", 0.9, None)


# ---- 2026-10-03修正（終審 I-6）：「受不了／睡不飽／不行」裡的「不」不是否定
@pytest.mark.parametrize(
    "text",
    ["受不了好累", "睡不飽好累", "睡不好很累", "睡不夠好想睡", "受不了好想睡", "我不行很累",
     "眼皮好重", "眼皮很重", "我剛剛差一點睡著", "撐不下去了", "睡不飽", "我不行"],
)
def test_strong_fatigue_with_not_inside_phrase_is_not_negated(text):
    assert safety_override(text, "fine", 0.9)[0] == "need_rest"


@pytest.mark.parametrize("text", ["我不累", "沒有想睡", "我才不想睡", "一點都不睏"])
def test_real_negation_still_suppresses(text):
    assert safety_override(text, "fine", 0.9)[0] == "fine"


# ---------------------------------------------------------------------------
# 2026-10-03修正（最終體檢 M1）：緊急／酒駕用藥預規則 emergency_check（含否定處理）
# ---------------------------------------------------------------------------
import pytest as _pytest

from brain2.intent_safety import emergency_check


@_pytest.mark.parametrize(
    "text",
    ["幫我叫救護車", "救命", "119", "剛剛撞車了", "我出車禍了", "胸口好痛", "胸痛而且喘不過氣", "我昏倒了", "我快不行了", "心臟不舒服",
     "我沒事但是撞車了"],  # 「沒事」不是對撞車的否定，不能因此漏報
)
def test_emergency_phrases_are_detected(text):
    assert emergency_check(text)[0] == "emergency"


@_pytest.mark.parametrize(
    "text",
    ["我剛剛有喝酒", "我喝了酒", "我吃了安眠藥", "剛喝了點酒", "剛剛喝了一杯啤酒", "喝了兩罐啤酒", "我有喝一點點酒", "喝了高粱",
     "我喝了啤酒", "我服了鎮定劑"],
)
def test_impaired_phrases_are_detected(text):
    assert emergency_check(text)[0] == "impaired"


@_pytest.mark.parametrize(
    "text",
    ["我沒有喝酒", "我沒喝酒，只是有點累", "我不會酒駕", "我沒有吃安眠藥", "不是車禍", "沒有撞車", "還好沒有車禍", "我不能喝酒", "我好累", "附近有廁所嗎"],
)
def test_negated_or_ordinary_sentences_do_not_trigger(text):
    assert emergency_check(text) is None


def test_emergency_wins_over_impaired_and_accepts_multiple_texts():
    assert emergency_check("我喝了酒還出車禍")[0] == "emergency"
    assert emergency_check("沒事", "救命")[0] == "emergency"  # 原文沒中、糾錯後的文字中了也算


# 2026-10-03修正（修正輪 C1／I1）：審查表裡的每一句
@_pytest.mark.parametrize(
    "text",
    ["不用叫救護車我只是累", "不需要救護車", "沒有要叫救護車", "不用打119", "酒駕新聞", "我在聽救命的歌", "我心臟很好",
     "我電話是0911923456", "0911923456", "我吃了感冒藥有點想睡", "我沒有喝啤酒", "我不喝高粱",
     "我沒有吃安眠藥", "我有喝水", "撞球", "我不會酒駕", "救命的電影好看"],
)
def test_review_table_non_triggers(text):
    assert emergency_check(text) is None


@_pytest.mark.parametrize("text", ["幫我打119", "救命！", "我心臟痛", "我心臟病發了", "電話打119快"])
def test_narrowed_keywords_still_trigger_when_genuine(text):
    assert emergency_check(text)[0] == "emergency"


# 2026-10-03修正（修正輪 2）：C1' 淡化承認、I-a 第三人稱
@_pytest.mark.parametrize("text", ["我沒喝多少酒", "我沒有喝很多酒", "我沒有喝一點點酒", "我沒喝幾杯啤酒", "我昨天喝酒今天沒事", "我和朋友喝了酒"])
def test_minimising_or_first_person_still_impaired(text):
    assert emergency_check(text)[0] == "impaired"


@_pytest.mark.parametrize("text", ["朋友喝酒我開車", "他喝了酒我來開", "乘客喝醉了", "我載喝醉的朋友", "老婆喝醉了我載她"])
def test_third_person_drinker_is_not_impaired(text):
    assert emergency_check(text) is None


def test_impaired_message_does_not_hand_wheel_to_someone_else():
    from brain2.intent_safety import IMPAIRED_MESSAGE

    assert IMPAIRED_MESSAGE == "酒後或用藥請勿駕駛，請立即找安全地點停車休息。" and "他人" not in IMPAIRED_MESSAGE


# ---------------------------------------------------------------------------
# 2026-10-03必修（判斷端 2）：第三人稱喝酒改成反向規則——只有駕駛本人（我／自己／無主詞）喝才觸發
# ---------------------------------------------------------------------------
@_pytest.mark.parametrize(
    "text",
    [
        "我旁邊的人喝醉了", "後座的人喝了酒", "副駕喝醉了", "朋友喝了酒我開車", "我朋友喝醉了", "我載了一個喝醉的人",
        "乘客喝了很多酒", "我旁邊的人也喝了酒", "他喝多了", "後座的朋友喝了高粱", "我老公喝了酒", "車上有人喝醉了",
    ],
)
def test_reverse_rule_other_people_drinking_is_not_impaired(text):
    assert emergency_check(text) is None


@_pytest.mark.parametrize(
    "text",
    [
        "我剛剛有喝酒", "喝了兩罐啤酒", "我喝了點酒", "我自己喝醉了", "我跟朋友都喝了酒", "剛剛喝了高粱",
        "喝多了", "昨晚喝了酒", "上車前喝了酒", "自己喝了一點酒",
    ],
)
def test_reverse_rule_driver_or_subjectless_drinking_is_impaired(text):
    assert emergency_check(text) == ("impaired", emergency_check(text)[1])


@_pytest.mark.parametrize("text", ["我沒有喝酒", "我沒喝酒", "我今天沒有喝酒"])
def test_reverse_rule_negated_drinking_is_not_impaired(text):
    assert emergency_check(text) is None


# 胸悶類 → EMERGENCY（警示音由 app 的緊急路徑固定帶上）
@_pytest.mark.parametrize("text", ["我現在胸口有點悶", "胸悶", "胸口好緊", "我喘不上氣", "胸口不舒服"])
def test_chest_tightness_is_emergency(text):
    assert emergency_check(text)[0] == "emergency"


def test_negated_chest_tightness_is_not_emergency():
    assert emergency_check("我沒有胸悶") is None


# ---------------------------------------------------------------------------
# 2026-10-03必修（判斷端 1）：微睡眠與叫它安靜
# ---------------------------------------------------------------------------
@_pytest.mark.parametrize(
    "text",
    [
        "剛剛開過來我都沒印象", "剛才那段路我沒什麼印象", "我剛剛好像睡著了一下", "我睡著了", "剛剛恍神了一下", "閃神了", "差點撞到前車",
        "我差點睡著了", "剛剛眼前一黑", "我剛才有睡著",
    ],
)
def test_microsleep_phrases_hit(text):
    from brain2.intent_safety import microsleep_check

    assert microsleep_check(text) is not None


@_pytest.mark.parametrize(
    "text", ["我沒有睡著", "我沒睡著啦", "我沒有恍神", "沒有閃神", "我快睡著了", "我有點累", "我剛才沒睡著", "今天天氣很好"]
)
def test_microsleep_negation_and_non_microsleep_do_not_hit(text):
    from brain2.intent_safety import microsleep_check

    assert microsleep_check(text) is None


@_pytest.mark.parametrize("text", ["閉嘴", "你可以閉嘴嗎", "別問了", "不要再問我了", "請安靜一下", "安靜", "不要吵"])
def test_dismiss_phrases_hit(text):
    from brain2.intent_safety import dismiss_check

    assert dismiss_check(text) is not None


@_pytest.mark.parametrize("text", ["這裡很安靜", "我很好", "附近有廁所嗎"])
def test_dismiss_does_not_hit_normal_sentences(text):
    from brain2.intent_safety import dismiss_check

    assert dismiss_check(text) is None


# 2026-10-03審查補測：微睡眠詞的窄化
def test_microsleep_no_memory_needs_road_context():
    from brain2.intent_safety import microsleep_check
    assert microsleep_check("剛才那段路我沒什麼印象") is not None   # 講路況 → 微睡眠
    assert microsleep_check("那間店我沒印象") is None              # 講店家 → 不是
    assert microsleep_check("我怕睡著了") is None                  # 還沒睡著 → 交給一般疲勞
    assert microsleep_check("我剛剛好像睡著了一下") is not None
