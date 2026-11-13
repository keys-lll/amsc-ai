from pathlib import Path

import joblib

from brain2.semantic_search import get_embedding

# 2026-10-01新增（設計文件§3.3）：ML 元件二＝「本地意圖分類器」。
# 它跟雲端 Gemini、本地 Ollama 都不一樣：不會講話、只會把一句話分到固定幾類，
# 所以可以在毫秒內回答、而且離線也能用。做法是「句子 → bge-m3 向量（意思的座標）
# → 邏輯迴歸（在座標空間裡畫分界線）」，模型檔由 brain2/ml/train_intent.py 產生
MODEL_PATH = Path(__file__).resolve().parent / "models" / "intent_clf.joblib"

# 最高機率低於這個值就回 "unclear"（設計文件§3.3 初值 0.6）：
# 分類器只學過三類，碰到「嗯…」這種含糊話每類機率都不高，與其硬猜不如誠實說不確定，
# 讓 /respond 走追問或問雲端
CONFIDENCE_THRESHOLD = 0.6

LABELS = ("need_rest", "fine", "question")

# 2026-10-02修正（計畫 2 最終審查 C3）：向量請求的逾時。get_embedding 預設 10 秒，
# Ollama 卡住時駕駛會白等 10 秒才輪到雲端／追問；分類是「快路徑」，3 秒沒回就放棄。
# 注意 get_embedding 有 lru_cache、timeout 是快取 key 的一部分，所以全專案固定用這個值
EMBED_TIMEOUT_SECONDS = 3


class IntentModelMissingError(FileNotFoundError):
    # 模型檔不存在時用專屬錯誤型別，讓呼叫端能分辨「還沒訓練」跟其他錯誤
    pass


_bundle_cache: dict | None = None


def load_model(path: Path = MODEL_PATH) -> dict:
    # 模型只從磁碟讀一次就留在記憶體（跟 lru_cache 同一個精神），之後每次分類都直接用；
    # 傳不同 path 進來（測試）就不用快取，避免測試互相污染
    global _bundle_cache
    path = Path(path)
    if path == MODEL_PATH and _bundle_cache is not None:
        return _bundle_cache
    if not path.exists():
        raise IntentModelMissingError(
            f"找不到意圖分類模型 {path}，請先執行：.venv/bin/python -m brain2.ml.train_intent"
        )
    bundle = joblib.load(path)
    if path == MODEL_PATH:
        _bundle_cache = bundle
    return bundle


def classify(
    text: str,
    embed_fn=None,
    bundle: dict | None = None,
    threshold: float = CONFIDENCE_THRESHOLD,
) -> tuple[str, float]:
    # embed_fn / bundle 可以注入，測試時給假向量、假模型，不用真的連 Ollama 或讀檔
    if bundle is None:
        bundle = load_model()
    if embed_fn is None:
        # 執行時才查 get_embedding（不在預設參數綁死），測試才能替換、且永遠帶短逾時
        embed_fn = lambda t: get_embedding(t, timeout=EMBED_TIMEOUT_SECONDS)
    vector = embed_fn(text)
    probabilities = bundle["model"].predict_proba([vector])[0]
    best_index = int(probabilities.argmax())
    label = str(bundle["model"].classes_[best_index])
    confidence = float(probabilities[best_index])
    if confidence < threshold:
        return "unclear", confidence
    return label, confidence
