from collections import Counter

import pytest

from brain2.ml.dataset import (
    BOUNDARY_MARKER,
    DATA_DIR,
    label_hint,
    load_heldout,
    load_labeled_sentences,
    split_stratified,
)


def _write(tmp_path, name, lines):
    (tmp_path / name).write_text("\n".join(lines), encoding="utf-8")


def test_load_labeled_sentences_skips_comments_blank_lines_and_duplicates(tmp_path):
    _write(tmp_path, "intent_need_rest.txt", ["# 說明", "我好累", "", "我好累", "  眼皮好重  "])
    _write(tmp_path, "intent_fine.txt", ["沒事"])
    _write(tmp_path, "intent_question.txt", ["附近有廁所嗎"])

    samples = load_labeled_sentences(tmp_path)

    assert ("我好累", "need_rest") in samples
    assert ("眼皮好重", "need_rest") in samples
    assert ("沒事", "fine") in samples
    assert ("附近有廁所嗎", "question") in samples
    assert len(samples) == 4


def test_load_labeled_sentences_raises_when_a_class_file_is_missing(tmp_path):
    _write(tmp_path, "intent_need_rest.txt", ["我好累"])
    _write(tmp_path, "intent_fine.txt", ["沒事"])
    try:
        load_labeled_sentences(tmp_path)
    except FileNotFoundError as error:
        assert "intent_question.txt" in str(error)
    else:
        raise AssertionError("缺檔案時應該要報錯")


def test_split_stratified_keeps_every_label_in_both_parts():
    samples = [(f"累{i}", "need_rest") for i in range(10)]
    samples += [(f"好{i}", "fine") for i in range(10)]
    samples += [(f"問{i}", "question") for i in range(10)]

    train, test = split_stratified(samples, test_ratio=0.2, seed=1)

    assert len(train) == 24 and len(test) == 6
    assert {label for _, label in test} == {"need_rest", "fine", "question"}
    assert set(train).isdisjoint(set(test))


# ---- 2026-10-02新增（意圖強化）：安全優先標籤規則、邊界句去重 ----


@pytest.mark.parametrize(
    "sentence, expected",
    [
        # 規則1：提到累／睏／想睡／撐不住，就算同時說還好，一律 need_rest
        ("我沒事啦，只是有點累", "need_rest"),
        ("還好，不過我有點撐不住了", "need_rest"),
        ("本來還好，現在有點撐不住", "need_rest"),
        ("眼皮好重，想休息一下", "need_rest"),
        # 純否定、反問 → fine
        ("我不累", "fine"),
        ("不用休息啦", "fine"),
        ("我哪有累", "fine"),
        ("累什麼，才開二十分鐘", "fine"),
        ("我很清醒", None),  # 沒有任何疲勞字眼：規則函式不表態，交給模型／人
        # 問句優先：問資訊 → question，即使句子裡有「休息」二字（休息站）
        ("附近有休息站嗎", "question"),
        ("還要多久才會到", "question"),
        ("欸這附近有加油站嗎", "question"),
    ],
)
def test_label_hint_follows_safety_first_rules(sentence, expected):
    assert label_hint(sentence) == expected


def _raw_lines(label, boundary_only=False):
    inside = False
    lines = []
    for raw in (DATA_DIR / f"intent_{label}.txt").read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if line.startswith(BOUNDARY_MARKER):
            inside = True
            continue
        if not line or line.startswith("#"):
            continue
        if boundary_only and not inside:
            continue
        lines.append(line)
    return lines


def test_boundary_block_has_about_fifty_sentences_per_class():
    for label in ("need_rest", "fine", "question"):
        assert 45 <= len(_raw_lines(label, boundary_only=True)) <= 60


def test_boundary_sentences_do_not_duplicate_existing_or_heldout_or_each_other():
    heldout = {text for text, _ in load_heldout()}
    boundary = [(label, s) for label in ("need_rest", "fine", "question") for s in _raw_lines(label, True)]
    boundary_texts = [s for _, s in boundary]
    assert len(boundary_texts) == len(set(boundary_texts)), "邊界句彼此重複"
    assert not set(boundary_texts) & heldout, "邊界句不可與 held-out 重複（held-out 優先保留）"
    for label in ("need_rest", "fine", "question"):
        older = set(_raw_lines(label)) - set(_raw_lines(label, True))
        mine = set(_raw_lines(label, True))
        assert not (older & mine), "邊界句與同類既有句子重複"
    # 同一句不能出現在兩個類別（標籤互相打架）
    texts = [s for s, _ in load_labeled_sentences()]
    assert len(texts) == len(set(texts))


def test_corpus_has_no_comment_glued_to_a_sentence():
    # 2026-10-02修正：曾有「句子# 2026-…」黏在同一行，被當成句子讀進去
    for label in ("need_rest", "fine", "question"):
        for line in _raw_lines(label):
            assert "#" not in line


def test_heldout_loader_returns_tab_separated_pairs():
    rows = load_heldout()
    assert len(rows) == 112
    assert all(label in ("need_rest", "fine", "question") for _, label in rows)


def test_split_by_heldout_never_leaks_heldout_sentences_into_training():
    from brain2.ml.dataset import split_by_heldout

    samples = [("a", "fine"), ("b", "fine"), ("c", "need_rest"), ("d", "question")]
    heldout = [("b", "fine"), ("d", "question")]
    train, test = split_by_heldout(samples, heldout)
    assert train == [("a", "fine"), ("c", "need_rest")]
    assert test == heldout


# 負責人原檔本來就有的重複句（每檔開頭那幾句寫了兩遍；載入時會去重，故不刪、不改）。
# 本次工作不得新增任何重複行：除此白名單外，檔內不可有重複的非註解行
_KNOWN_ORIGINAL_DUPLICATES = {
    "need_rest": {"我有點累了", "眼皮好重，想休息一下", "幫我找個地方停一下", "我快撐不住了，要先停車", "好睏喔", "我一直在點頭"},
    "fine": {"沒事啦我很清醒", "還好，不用擔心", "我OK，繼續開", "沒代誌啦", "剛剛只是揉一下眼睛而已", "這點距離哪需要休息"},
    "question": {"附近有休息站嗎", "最近的加油站在哪", "前面有超商嗎", "還要開多久才到休息區", "這附近哪裡可以上廁所"},
}


@pytest.mark.parametrize("label", ["need_rest", "fine", "question"])
def test_no_line_appears_twice_in_a_corpus_file_except_known_originals(label):
    counts = Counter(_raw_lines(label))
    duplicated = {line for line, n in counts.items() if n > 1}
    assert duplicated == _KNOWN_ORIGINAL_DUPLICATES[label]
    assert max(counts.values()) <= 2


# 審查 Important 3：label_hint 與檔案標籤不一致的句子，逐句裁定過（誤報 or 真正衝突）。
# 這份白名單是「已審過的誤報／維持原標」；新增語料若造成新的不一致，這個測試會要求人重新裁定
_AUDITED_DISAGREEMENTS = {
    "幫我看一下哪裡可以睡覺", "臉洗一洗看會不會好點", "有沒有口香糖可以讓我咬一下", "可以幫我放嗨歌提神嗎",
    "冷風吹一下看會不會清醒點", "有沒有什麼可以讓我清醒一點", "剛剛是不是偏到旁邊車道了",  # 問句形式的間接請求，規則 1 優先
    "再不停我會睡著", "不算很累，可是眼睛開始酸了",  # hint 否定視窗誤報
    "不要一直叫我休息", "現在不累，到了再休息", "哪有那麼容易睏，我可是老司機", "別擔心，我只是在算還有多久到",  # hint 誤報（fine）
}


def test_label_hint_audit_of_real_corpus_matches_reviewed_whitelist():
    disagreements = {s for s, label in load_labeled_sentences() if label_hint(s) not in (None, label)}
    assert disagreements == _AUDITED_DISAGREEMENTS
