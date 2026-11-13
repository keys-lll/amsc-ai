import numpy as np
import pytest

from brain2 import intent_classifier
from brain2.intent_classifier import CONFIDENCE_THRESHOLD, IntentModelMissingError, classify


class _FakeModel:
    # 不用真的訓練：給一個固定的機率分佈，直接測 classify 的「取最大、過門檻」邏輯
    classes_ = np.array(["fine", "need_rest", "question"])

    def __init__(self, probs):
        self._probs = probs

    def predict_proba(self, X):
        return np.array([self._probs])


def _bundle(probs):
    return {"model": _FakeModel(probs), "labels": ["fine", "need_rest", "question"], "threshold": CONFIDENCE_THRESHOLD}


def _fake_embed(text):
    # 向量內容不重要（假模型不看），但要證明 classify 真的呼叫了 embed_fn
    return [0.1, 0.2, 0.3]


def test_classify_returns_argmax_label_and_confidence():
    label, confidence = classify("我好累", embed_fn=_fake_embed, bundle=_bundle([0.05, 0.90, 0.05]))
    assert label == "need_rest"
    assert confidence == pytest.approx(0.90)


def test_classify_returns_unclear_when_best_probability_below_threshold():
    label, confidence = classify("嗯", embed_fn=_fake_embed, bundle=_bundle([0.40, 0.35, 0.25]))
    assert label == "unclear"
    assert confidence == pytest.approx(0.40)


def test_classify_calls_embed_fn_with_the_text():
    seen = []

    def spy_embed(text):
        seen.append(text)
        return [1.0, 0.0, 0.0]

    classify("附近有廁所嗎", embed_fn=spy_embed, bundle=_bundle([0.1, 0.1, 0.8]))
    assert seen == ["附近有廁所嗎"]


def test_load_model_raises_clear_error_when_file_missing(tmp_path):
    with pytest.raises(IntentModelMissingError):
        intent_classifier.load_model(tmp_path / "nope.joblib")


def test_default_embed_uses_short_timeout(monkeypatch):
    # C3：Ollama 卡住時最多等 EMBED_TIMEOUT_SECONDS，不是預設的 10 秒
    captured = {}

    def fake_embedding(text, **kwargs):
        captured.update(kwargs)
        return [0.1, 0.2, 0.3]

    monkeypatch.setattr(intent_classifier, "get_embedding", fake_embedding)
    classify("我好累", bundle=_bundle([0.1, 0.8, 0.1]))
    assert captured["timeout"] == intent_classifier.EMBED_TIMEOUT_SECONDS == 3


def test_committed_bundle_loads_and_predicts_a_known_label():
    # I5：真的讀 commit 進 repo 的模型檔（用假向量，不連 Ollama）
    bundle = intent_classifier.load_model()
    label, confidence = classify("測試", embed_fn=lambda text: [0.01] * 1024, bundle=bundle)
    assert label in set(intent_classifier.LABELS) | {"unclear"}
    assert 0.0 <= confidence <= 1.0
