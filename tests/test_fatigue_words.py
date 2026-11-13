# 2026-10-03修正（終審 I-2）：疲勞／不適詞表單一來源
from brain2 import fatigue_words
from brain2.intent_safety import STRONG_FATIGUE_WORDS
from brain2.ml import dataset
from brain2 import navigation


def test_all_three_consumers_share_the_same_lexicon():
    assert STRONG_FATIGUE_WORDS is fatigue_words.STRONG_FATIGUE
    assert dataset._FATIGUE_WORDS is fatigue_words.FATIGUE_ROOTS
    assert dataset._NEGATORS is fatigue_words.LABEL_NEGATORS
    assert navigation.DISTRESS is fatigue_words.DISTRESS


def test_required_new_words_present():
    for word in ("眼皮好重", "差一點睡著", "受不了", "睡不飽", "睡不夠", "我不行"):
        assert word in fatigue_words.STRONG_FATIGUE
    assert len(fatigue_words.DISTRESS) >= 20
    assert "受不了" in fatigue_words.NEGATION_EXCEPTIONS and "不舒服" in fatigue_words.NEGATION_EXCEPTIONS


def test_mask_negation_exceptions_keeps_length():
    text = "受不了好累"
    assert len(fatigue_words.mask_negation_exceptions(text)) == len(text)
    assert "不" not in fatigue_words.mask_negation_exceptions(text)
