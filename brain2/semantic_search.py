import os
from functools import lru_cache

import requests

# 2026-10-05新增（兩版比較整合③，借自隊友版本的做法）：Ollama 預設模型閒置 5 分鐘就卸載，
# 下一句話要重新載入（gemma4 冷啟動實測超過 40 秒，遠超 3.4 秒互動預算）。
# keep_alive 是跟 Ollama 說「這顆模型用完先別卸、留 30 分鐘」，每次請求都會重新計時，
# 所以只要探測執行緒每 30 秒碰一次，模型就永遠在記憶體裡。可用環境變數調整（例如 "1h" 或 "-1" 永不卸載）。
OLLAMA_KEEP_ALIVE = os.getenv("OLLAMA_KEEP_ALIVE", "30m")


# 同樣的文字、同樣的模型，轉出來的向量永遠一樣（這個函式本身沒有隨機性），
# 所以可以放心快取：第一次真的呼叫 Ollama，之後同樣的文字直接從記憶體回傳，
# 不用重新連網路。2026-10-02修正（計畫 2 最終審查 minor）：現在除了訊號名稱與知識庫文字，
# 每一句駕駛的話（意圖分類）也會進快取，所以 maxsize 由 32 加大到 256（一個 1024 維的 Python list 約 33 KB，256 個約 8 MB，仍小）
@lru_cache(maxsize=256)
def get_embedding(text: str, model: str = "bge-m3", timeout: int = 10) -> list[float]:
    # 跟 local_client.py 的 call_ollama 打同一台本機服務，
    # 只是換一個端點（/api/embeddings）、換一種回傳格式（一串數字而不是一句話）
    response = requests.post(
        "http://localhost:11434/api/embeddings",
        # keep_alive 不放進函式參數，這樣 lru_cache 的 key 不變
        json={"model": model, "prompt": text, "keep_alive": OLLAMA_KEEP_ALIVE},
        timeout=timeout,
    )
    response.raise_for_status()
    return response.json()["embedding"]


def keep_embedding_warm(model: str = "bge-m3", timeout: int = 3) -> bool:
    """真的打一次 Ollama 讓 bge-m3 留在記憶體（不經過 lru_cache）。

    2026-10-05修正（兩版比較整合③，PM 審查發現）：原本探測執行緒用 get_embedding("ping") 保溫，
    但 get_embedding 有 lru_cache，第一次之後根本不會打 Ollama，保溫是假的，閒置 5 分鐘 bge-m3 照樣被卸載。
    這個函式每次都真的送請求，而且帶 keep_alive。回傳 True 代表模型在線。
    """
    response = requests.post(
        "http://localhost:11434/api/embeddings",
        json={"model": model, "prompt": "ping", "keep_alive": OLLAMA_KEEP_ALIVE},
        timeout=timeout,
    )
    response.raise_for_status()
    return True


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    # 內積（dot product）：把兩個向量對應位置的數字相乘再全部加總，
    # 這個值同時受「方向像不像」和「長度多長」影響，還不能直接拿來當相似度
    dot_product = sum(a * b for a, b in zip(vec_a, vec_b))

    # 用畢氏定理算每個向量自己的「長度」（norm），
    # 接下來拿內積除以兩個長度的乘積，就能把「長度」的影響抵消掉，
    # 只留下「方向夾角」——這正是我們要的「意思像不像」
    norm_a = sum(a * a for a in vec_a) ** 0.5
    norm_b = sum(b * b for b in vec_b) ** 0.5

    return dot_product / (norm_a * norm_b)


def find_most_relevant(query: str, candidates: list[str]) -> str:
    # 查詢句子只需要轉一次向量，接下來每條候選都拿這同一個向量去比對
    query_vector = get_embedding(query)

    best_candidate = ""
    # 相似度的理論下限是 -1，用比它更小的值當起始比較基準，
    # 確保迴圈跑完第一輪後 best_candidate 一定會被換成候選裡的內容
    best_score = float("-inf")

    for candidate in candidates:
        candidate_vector = get_embedding(candidate)
        score = cosine_similarity(query_vector, candidate_vector)
        if score > best_score:
            best_score = score
            best_candidate = candidate

    return best_candidate
