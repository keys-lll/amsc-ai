import socket

import pytest

from brain2.semantic_search import cosine_similarity, find_most_relevant, get_embedding


def _ollama_is_running() -> bool:
    # 跟 test_local_client.py 用一樣的檢查方式：試著連本機 11434 埠號
    try:
        with socket.create_connection(("localhost", 11434), timeout=1):
            return True
    except OSError:
        return False


def test_identical_vectors_have_similarity_one():
    # 情境：兩個完全一樣的向量，夾角是 0 度
    # 預期：餘弦相似度是 1（完全相似的上限）
    vec = [1.0, 2.0, 3.0]
    assert cosine_similarity(vec, vec) == 1.0


def test_opposite_vectors_have_similarity_negative_one():
    # 情境：兩個方向完全相反的向量，夾角是 180 度
    # 預期：餘弦相似度是 -1（完全不相似的下限）
    vec_a = [1.0, 0.0]
    vec_b = [-1.0, 0.0]
    assert cosine_similarity(vec_a, vec_b) == -1.0


def test_perpendicular_vectors_have_similarity_zero():
    # 情境：兩個互相垂直的向量，夾角是 90 度
    # 預期：餘弦相似度是 0（不相關，既不相似也不相反）
    vec_a = [1.0, 0.0]
    vec_b = [0.0, 1.0]
    assert cosine_similarity(vec_a, vec_b) == 0.0


@pytest.mark.skipif(not _ollama_is_running(), reason="Ollama 沒有在本機執行，跳過這個測試")
def test_get_embedding_returns_nonempty_vector():
    # 這是一次「真的」呼叫，會真的問本機的 nomic-embed-text 這句話的向量
    result = get_embedding("駕駛疲勞閉眼")
    assert isinstance(result, list)
    assert len(result) > 0
    # 向量裡每個元素都應該是數字，才有辦法拿去算 cosine_similarity
    assert all(isinstance(value, float) for value in result)


@pytest.mark.skipif(not _ollama_is_running(), reason="Ollama 沒有在本機執行，跳過這個測試")
def test_find_most_relevant_picks_semantically_closest_guideline():
    # 三條意思差很多的候選，用來驗證挑出來的真的是「意思最接近」的那條，
    # 不是隨便選或永遠選第一條
    candidates = [
        "駕駛出現疲勞閉眼徵兆時，應立即尋找安全地點停靠休息，避免繼續行駛。",
        "長時間連續駕駛超過兩小時容易導致疲勞，建議每兩小時休息十五分鐘。",
        "深夜與凌晨時段，尤其是凌晨兩點到六點，是疲勞駕駛事故的高風險時段，應提高警覺。",
    ]
    # 查詢句子刻意不跟候選文字用一樣的字，測的是「意思相近」而不是「字面相同」
    result = find_most_relevant("眼睛閉起來快睡著了", candidates)
    assert result == candidates[0]


def test_embedding_requests_carry_keep_alive(monkeypatch):
    """2026-10-05（整合③）：每次向量請求都要帶 keep_alive，Ollama 才不會閒置 5 分鐘就卸載 bge-m3。"""
    from brain2 import semantic_search

    sent = []

    class FakeResponse:
        def raise_for_status(self):
            pass

        def json(self):
            return {"embedding": [0.0]}

    monkeypatch.setattr(semantic_search.requests, "post", lambda url, json, timeout: sent.append(json) or FakeResponse())
    semantic_search.get_embedding.cache_clear()
    semantic_search.get_embedding("測試句 keep_alive")
    semantic_search.keep_embedding_warm()
    assert len(sent) == 2
    assert all(payload["keep_alive"] == semantic_search.OLLAMA_KEEP_ALIVE for payload in sent)
    # keep_embedding_warm 不經快取：再叫一次還是會真的送
    semantic_search.keep_embedding_warm()
    assert len(sent) == 3
