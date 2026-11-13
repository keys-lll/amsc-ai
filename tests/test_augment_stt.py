import random

from brain2.ml.augment_stt import SUBSTITUTIONS, augment_training, make_stt_variant, make_stt_heldout
from brain2.ml.dataset import load_heldout


def test_substitution_table_has_at_least_40_groups_and_required_pairs():
    assert len(SUBSTITUTIONS) >= 40
    table = dict(SUBSTITUTIONS)
    assert "修習" in table["休息"] and "修息" in table["休息"]
    assert "壘" in table["累"] and "淚" in table["累"]
    assert "困" in table["睏"] and "誰" in table["睡"] and "像" in table["想"]
    assert "演" in table["眼"] and "稱" in table["撐"]
    assert "修習站" in table["休息站"] and "測所" in table["廁所"] and "佳油" in table["加油"]


def test_variant_is_deterministic_for_same_seed_and_changes_at_least_one_place():
    sentence = "我好累，想找休息站休息一下"
    a = make_stt_variant(sentence, random.Random(7))
    b = make_stt_variant(sentence, random.Random(7))
    assert a == b
    assert a != sentence


def test_variant_prefers_longer_key_and_does_not_chain_replacements():
    # 「休息站」要整詞換成「修習站／修息站」，不能先把「休息」換掉再被別的規則二次替換，
    # 也不能出現「修習」＋原「站」的拆開替換結果
    for seed in range(60):
        out = make_stt_variant("附近有休息站嗎", random.Random(seed))
        assert out != "附近有休息站嗎"
        if "修習站" in out or "修息站" in out:
            assert "休息" not in out
        # 若「休息站」沒被選中，就不應出現被拆開換掉的休息（修習／修息／休習 後面不接「站」）
        assert not any(bad in out for bad in ("修習", "修息", "休習")) or "站" in out.split("修習")[-1][:1] + out.split("修息")[-1][:1] + out.split("休習")[-1][:1]


def test_every_heldout_sentence_gets_a_different_variant_with_fixed_seed():
    rows = load_heldout()
    first = make_stt_heldout(rows, seed=42)
    second = make_stt_heldout(rows, seed=42)
    assert first == second
    assert len(first) == len(rows)
    for (orig, label), (stt, stt_label) in zip(rows, first):
        assert stt != orig and stt_label == label


def test_augment_training_only_adds_variants_with_same_label_and_keeps_originals():
    train = [("我好累", "need_rest"), ("沒事啦", "fine"), ("附近有廁所嗎", "question")] * 20
    extra = augment_training(train, seed=1, probability=0.5)
    assert 10 <= len(extra) <= 50
    originals = set(train)
    assert all(label in ("need_rest", "fine", "question") for _, label in extra)
    assert all(pair not in originals for pair in extra)
