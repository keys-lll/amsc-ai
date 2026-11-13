import pytest

from brain2.stt_normalize import CORRECTIONS, normalize_stt


@pytest.mark.parametrize(
    "typo, fixed",
    [
        ("我步累", "我不累"),
        ("我每累", "我沒累"),
        ("每事啦", "沒事啦"),
        ("我想修習一下", "我想休息一下"),
        ("前面有修息站嗎", "前面有休息站嗎"),
        ("我很壘", "我很累"),
        ("好壘喔", "好累喔"),
        ("我好像很困", "我好像很睏"),
        ("我想誰覺", "我想睡覺"),
        ("眼皮種種的", "眼皮重種的"),  # 只換「眼皮種」→「眼皮重」，後面的「種」不動
        ("我稱不住了", "我撐不住了"),
        ("哪裡有測所", "哪裡有廁所"),
        ("附近有佳油站嗎", "附近有加油站嗎"),
        ("還有多遠到休息佔", "還有多遠到休息站"),
    ],
)
def test_known_typos_are_fixed(typo, fixed):
    assert normalize_stt(typo) == fixed


@pytest.mark.parametrize(
    "text",
    ["休息", "我不累", "我想休息一下", "我沒事", "我很累", "前面有休息站嗎", "我很清醒", "還好", "", "嗯"],
)
def test_correct_text_is_not_changed(text):
    assert normalize_stt(text) == text


@pytest.mark.parametrize("text", ["這個問題很困難", "我很困擾", "路況好困惑", "有點困難"])
def test_legitimate_words_with_kun_are_protected(text):
    # 「困」+難／擾／惑 是正常詞，不能被當成「睏」的錯字
    assert normalize_stt(text) == text


def test_longest_match_wins():
    # 「修習站」要整個換成「休息站」，不是先換「修習」再留下「站」變成一樣但走了兩步；
    # 更重要的是「佳油站」不能被較短的「佳油」搶先
    assert normalize_stt("修習站") == "休息站"
    assert normalize_stt("佳油站") == "加油站"


def test_is_deterministic_and_idempotent():
    text = "我步累但是想修習，每事"
    once = normalize_stt(text)
    assert once == normalize_stt(text)
    assert normalize_stt(once) == once


def test_table_is_big_enough_and_has_no_noop_or_chained_entries():
    assert len(CORRECTIONS) >= 60
    for wrong, right in CORRECTIONS.items():
        assert wrong != right
        # 正字不能又是另一條的錯字，否則一次正規化結果會依順序而變、也不冪等
        assert right not in CORRECTIONS


@pytest.mark.parametrize(
    "text",
    [
        "不類似", "不勇敢", "不耀眼", "部用品", "海好看", "超傷腦筋", "體神經", "路礦工", "我在想誰會來",
        "孩好可愛", "我想誰是兇手", "晃神經", "磕睡蟲", "需藥品", "每事問", "倒航空", "國到民黨", "沒是非",
        "直到航班", "交流到最後", "服務取向", "我想聽車子的聲音", "他好淚目",
    ],
)
def test_real_words_that_start_with_a_typo_are_not_changed(text):
    # 2026-10-02新增（審查 I-1）：字典絕不能把正常句子改成疲勞句（安全兩方向都要顧）
    assert normalize_stt(text) == text


@pytest.mark.parametrize(
    "typo, fixed",
    [("我想誰", "我想睡"), ("我好想誰覺", "我好想睡覺"), ("想誰了", "想睡了"), ("有點想誰，不過還好", "有點想睡，不過還好")],
)
def test_xiang_shui_typo_only_fixed_at_sentence_end_or_before_sleep_words(typo, fixed):
    assert normalize_stt(typo) == fixed
