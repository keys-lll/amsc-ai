# 計畫 2／4：大腦② 意圖分類器（ML 元件二）實作計畫

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 把 `/respond` 的意圖判定從「先問 Gemini、失敗才問 Ollama（秒級）」改成「本地自訓練分類器先答（毫秒），信心不足且雲端可用才問 Gemini；完全不再用 Ollama 判意圖」，並新增第三個實質類別 `question`，讓駕駛一問問題就直接進入自由問答。

**Architecture:** 新模組 `brain2/intent_classifier.py` 載入 `brain2/models/intent_clf.joblib`（bge-m3 句向量 → scikit-learn 邏輯迴歸），對外只有 `classify(text) -> (label, confidence)`。`brain2/reply_intent.py` 改成包裝它：`classify_reply_detailed()` 回傳 `{"intent","confidence"}`；`classify_reply_racing()` 的順序反轉為「本地分類器 → 雲端」。`app.py` 的 `respond()` 只改三件事：用新的 racing、`question` 進延伸模式並當場回答、回應多 `intent / intent_confidence / intent_source` 三欄。訓練與比較腳本放 `brain2/ml/`，模型檔隨 repo 一起 commit（約 30 KB），讓任何一台機器不用重訓就能跑。

**Tech Stack:** Python 3.13.9、Flask 3.0.3、requests 2.32.3、pytest 8.3.3；**本計畫新增 `scikit-learn`（含其相依 numpy、joblib、scipy）**。向量來自本機 Ollama `bge-m3`（`/api/embeddings`）。

**Spec:** `docs/superpowers/specs/2026-10-01-hybrid-ai-optimization-design.md` §3.3、§3.4、§1.2（三種智慧）、§12（測試策略）。

**前置條件：** 計畫 1 已完成並 commit 在分支 `plan1-brain2-foundation`（本計畫用到計畫 1 T6 的 `_cloud_available` 旗標與 fixture 重置）。本計畫在**同一條分支繼續**（控制者裁定：兩份計畫的 diff 一起給負責人看，不另開分支）。

## Global Constraints

- 工作目錄：`/Users/garylin/Downloads/amsc-hackathon-cabin-ai`；測試指令：`.venv/bin/python -m pytest tests/ -q`。
- 既有兩個順序相依 flaky 測試（`test_detect_triggers_environmental_alert_even_with_nothing_detected`、`test_detect_returns_pleasant_greeting_when_everything_is_calm`）失敗不算；`tests/test_local_client.py`、`tests/test_cloud_client.py` 裡會真的打 Ollama／Gemini 的測試逾時不算。判準：**沒有新的失敗、新測試全綠**。
- **實作者不 stage、不 commit**；控制者在審查通過後 `git add` 指定檔案並 commit（分支上、不 push、不碰 main）。commit 訊息結尾固定加：
  ```
  Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>
  Claude-Session: https://claude.ai/code/session_01PxHmZhmhgKpjuSHwnS6vFw
  ```
- 刪檔一律 `trash`，不用 `rm`。
- 新增程式碼註解用繁體中文、寫「為什麼」，並標「2026-10-01新增（設計文件§3.3）」或「（§3.4）」。
- **`brain2/ml/data/intent_*.txt` 是負責人親手寫的語料，任何任務都不得修改其內容**（讀取可以）。格式：以 `#` 開頭的行是說明要忽略；一行一句；重複句訓練時去除。
- 信心門檻固定 `CONFIDENCE_THRESHOLD = 0.6`（§3.3 初值）；本計畫只印出不同門檻下的統計供日後調整，不自動改。
- 意圖判定**不得呼叫 Ollama 的 generate**（§3.3「不再呼叫 Ollama 做意圖判斷」）。舊的 Ollama 三選一函式改名保留 `classify_reply_ollama`，**只給比較腳本用**。
- 編輯錨點用引用原文，不用行號（行號會因前面任務偏移）。

## 檔案結構

| 動作 | 檔案 | 責任 |
|---|---|---|
| 修改 | `requirements.txt` | 加 `scikit-learn` |
| 新增 | `brain2/intent_classifier.py` | 載入模型、`classify(text) -> (label, confidence)`、門檻 |
| 新增 | `brain2/ml/__init__.py` | 讓 `brain2.ml.*` 可被 import |
| 新增 | `brain2/ml/dataset.py` | 讀三個語料檔、去重、分層切分（純函式，可測） |
| 新增 | `brain2/ml/train_intent.py` | 訓練＋評估＋存模型＋存 held-out 句子＋寫報告 |
| 新增 | `brain2/ml/compare_intent.py` | 同一批 held-out 句比較「本地分類器 vs Gemini vs Ollama」 |
| 新增 | `brain2/models/intent_clf.joblib` | 訓練產物（commit） |
| 新增 | `brain2/ml/data/intent_heldout.tsv` | 訓練時切出的 20% 測試句（commit，供比較腳本） |
| 新增 | `brain2/ml/reports/intent_train_report.md`、`intent_comparison.md` | 評估報告（commit，簡報素材） |
| 修改 | `brain2/reply_intent.py` | `classify_reply_detailed`、racing 反轉、`classify_reply_ollama` |
| 修改 | `brain2/cloud_client.py` | 意圖提示詞加第四選項「在問問題」 |
| 修改 | `brain2/app.py` | `respond()` 整合 |
| 新增 | `tests/test_intent_classifier.py`、`tests/test_intent_dataset.py` | 純函式測試（假向量、假模型） |
| 修改 | `tests/test_reply_intent.py`、`tests/test_cloud_client.py`、`tests/test_app.py` | 改寫既有 Ollama／雲端優先的測試 |
| 修改 | `README.md` | `/respond` 新欄位、意圖分類器說明、訓練指令 |

任務順序：T1（模組＋相依）→ T2（資料集與訓練，**會真的跑訓練、需要本機 Ollama**）→ T3（reply_intent 改寫）→ T4（雲端四選一）→ T5（app.py 整合，最大）→ T6（比較腳本，**會打 Gemini 約 90 次**）→ T7（README＋總驗證）。

---

### Task 1: 相依套件與 `intent_classifier.py`

**Files:**
- Modify: `requirements.txt`
- Create: `brain2/intent_classifier.py`
- Create: `brain2/ml/__init__.py`（空檔，一行註解即可）
- Test: `tests/test_intent_classifier.py`

**Interfaces:**
- Produces: `brain2.intent_classifier.classify(text: str, embed_fn=get_embedding, bundle: dict | None = None, threshold: float = CONFIDENCE_THRESHOLD) -> tuple[str, float]`；`load_model(path=MODEL_PATH) -> dict`；`IntentModelMissingError(FileNotFoundError)`；常數 `MODEL_PATH`、`CONFIDENCE_THRESHOLD = 0.6`、`LABELS = ("need_rest", "fine", "question")`。
- bundle 格式（T2 的訓練腳本產生）：`{"model": <sklearn 分類器，有 predict_proba 與 classes_>, "labels": list[str], "embed_model": "bge-m3", "trained_at": str, "n_train": int, "threshold": 0.6}`。

- [ ] **Step 1: 安裝套件並記錄版本**

```bash
cd /Users/garylin/Downloads/amsc-hackathon-cabin-ai
.venv/bin/pip install "scikit-learn>=1.6,<2"
.venv/bin/python -c "import sklearn, numpy, joblib; print(sklearn.__version__, numpy.__version__, joblib.__version__)"
```
把印出的 scikit-learn 版本寫進 `requirements.txt` 最後一行：`scikit-learn==<印出的版本>`（numpy/joblib/scipy 是它的相依，不必另列）。

- [ ] **Step 2: 寫失敗測試**

`tests/test_intent_classifier.py`：
```python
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
```

- [ ] **Step 3: 跑測試確認失敗**

Run: `.venv/bin/python -m pytest tests/test_intent_classifier.py -q`
Expected: FAIL（`ModuleNotFoundError: brain2.intent_classifier`）

- [ ] **Step 4: 實作**

`brain2/ml/__init__.py`：
```python
# 2026-10-01新增（設計文件§3.3）：讓 brain2/ml 底下的訓練／比較腳本能用 python -m brain2.ml.train_intent 執行
```

`brain2/intent_classifier.py`：
```python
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
    embed_fn=get_embedding,
    bundle: dict | None = None,
    threshold: float = CONFIDENCE_THRESHOLD,
) -> tuple[str, float]:
    # embed_fn / bundle 可以注入，測試時給假向量、假模型，不用真的連 Ollama 或讀檔
    if bundle is None:
        bundle = load_model()
    vector = embed_fn(text)
    probabilities = bundle["model"].predict_proba([vector])[0]
    best_index = int(probabilities.argmax())
    label = str(bundle["model"].classes_[best_index])
    confidence = float(probabilities[best_index])
    if confidence < threshold:
        return "unclear", confidence
    return label, confidence
```

- [ ] **Step 5: 跑測試確認通過**

Run: `.venv/bin/python -m pytest tests/test_intent_classifier.py -q`
Expected: 4 passed

- [ ] **Step 6: 整套回歸**

Run: `.venv/bin/python -m pytest tests/ -q`
Expected: 沒有新的失敗。

---

### Task 2: 資料集讀取、訓練腳本、真的訓練一次

**Files:**
- Create: `brain2/ml/dataset.py`
- Create: `brain2/ml/train_intent.py`
- Create（執行產物）: `brain2/models/intent_clf.joblib`、`brain2/ml/data/intent_heldout.tsv`、`brain2/ml/reports/intent_train_report.md`
- Test: `tests/test_intent_dataset.py`

**Interfaces:**
- Consumes: `brain2.intent_classifier.LABELS`、`MODEL_PATH`、`CONFIDENCE_THRESHOLD`；`brain2.semantic_search.get_embedding`。
- Produces: `brain2.ml.dataset.load_labeled_sentences(data_dir: Path) -> list[tuple[str, str]]`（(句子, 標籤)，已去重、已去 `#` 與空行）；`brain2.ml.dataset.split_stratified(samples, test_ratio=0.2, seed=42) -> tuple[list, list]`；模型 bundle 格式見 T1。

- [ ] **Step 1: 寫失敗測試**

`tests/test_intent_dataset.py`：
```python
from brain2.ml.dataset import load_labeled_sentences, split_stratified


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
```

- [ ] **Step 2: 跑測試確認失敗**

Run: `.venv/bin/python -m pytest tests/test_intent_dataset.py -q`
Expected: FAIL（`ModuleNotFoundError: brain2.ml.dataset`）

- [ ] **Step 3: 實作 `brain2/ml/dataset.py`**

```python
from pathlib import Path

from sklearn.model_selection import train_test_split

from brain2.intent_classifier import LABELS

# 2026-10-01新增（設計文件§3.3）：語料檔是負責人手寫的，一個類別一個檔。
# 這裡只做「讀進來、整理乾淨」，不碰模型，所以可以用假檔案測試
DATA_DIR = Path(__file__).resolve().parent / "data"


def load_labeled_sentences(data_dir: Path = DATA_DIR) -> list[tuple[str, str]]:
    samples: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    for label in LABELS:
        path = Path(data_dir) / f"intent_{label}.txt"
        if not path.exists():
            raise FileNotFoundError(f"缺少語料檔 {path.name}（每個類別都要有一個檔）")
        for raw_line in path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            # 「#」開頭是檔案說明、空行是排版，都不是句子；同一句重複寫也只算一次，
            # 不然那句會在訓練裡權重變大
            if not line or line.startswith("#"):
                continue
            key = (line, label)
            if key in seen:
                continue
            seen.add(key)
            samples.append(key)
    return samples


def split_stratified(samples: list[tuple[str, str]], test_ratio: float = 0.2, seed: int = 42):
    # 分層（stratified）切分＝每一類都按同樣比例切，不會某一類全跑到測試集；
    # seed 固定讓每次切出來一樣，報告才可重現
    labels = [label for _, label in samples]
    train, test = train_test_split(samples, test_size=test_ratio, random_state=seed, stratify=labels)
    return list(train), list(test)
```

- [ ] **Step 4: 跑測試確認通過**

Run: `.venv/bin/python -m pytest tests/test_intent_dataset.py -q`
Expected: 3 passed

- [ ] **Step 5: 實作 `brain2/ml/train_intent.py`**

```python
import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from brain2.intent_classifier import CONFIDENCE_THRESHOLD, LABELS, MODEL_PATH
from brain2.ml.dataset import DATA_DIR, load_labeled_sentences, split_stratified
from brain2.semantic_search import get_embedding

# 2026-10-01新增（設計文件§3.3）：訓練腳本。流程＝讀語料 → 切 80/20 → 每句轉 bge-m3 向量
# → 邏輯迴歸 → 用沒看過的 20% 評估 → 存模型＋held-out 句子＋報告。
# 執行：.venv/bin/python -m brain2.ml.train_intent（需要本機 Ollama 跑著、已 pull bge-m3）
HELDOUT_PATH = DATA_DIR / "intent_heldout.tsv"
REPORT_PATH = Path(__file__).resolve().parent / "reports" / "intent_train_report.md"


def embed_all(sentences: list[str]) -> np.ndarray:
    # 一句一句打 Ollama（實測每句 0.02–0.04 秒，460 句約 15 秒）；印進度讓人知道沒卡住
    vectors = []
    started = time.monotonic()
    for index, sentence in enumerate(sentences, start=1):
        vectors.append(get_embedding(sentence))
        if index % 50 == 0:
            print(f"  已轉 {index}/{len(sentences)} 句（{time.monotonic() - started:.1f} 秒）")
    return np.array(vectors)


def threshold_table(probabilities: np.ndarray, y_true: list[str], y_pred: list[str]) -> str:
    # 不自動調門檻，只把 0.5/0.6/0.7 三個候選的「有多少句會被判 unclear、剩下的準確率多少」
    # 列出來給人看（設計文件§3.3：門檻依驗證集調，但初值固定 0.6）
    best = probabilities.max(axis=1)
    lines = ["| 門檻 | 判成 unclear 的比例 | 其餘句子的準確率 |", "|---|---|---|"]
    for threshold in (0.5, 0.6, 0.7):
        keep = best >= threshold
        kept_acc = accuracy_score(np.array(y_true)[keep], np.array(y_pred)[keep]) if keep.any() else float("nan")
        lines.append(f"| {threshold} | {(~keep).mean():.1%} | {kept_acc:.1%} |")
    return "\n".join(lines)


def main() -> None:
    samples = load_labeled_sentences()
    train, test = split_stratified(samples)
    print(f"語料共 {len(samples)} 句（訓練 {len(train)}／測試 {len(test)}）")

    print("轉訓練句向量…")
    x_train = embed_all([text for text, _ in train])
    y_train = [label for _, label in train]
    print("轉測試句向量…")
    x_test = embed_all([text for text, _ in test])
    y_test = [label for _, label in test]

    # 邏輯迴歸：線性模型、幾百句就能訓練、predict_proba 直接給每類機率（門檻要用）。
    # class_weight="balanced" 防三類句數不一樣時偏向多的那類
    model = LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced")
    model.fit(x_train, y_train)

    probabilities = model.predict_proba(x_test)
    y_pred = [str(model.classes_[i]) for i in probabilities.argmax(axis=1)]
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, labels=list(LABELS), digits=3)
    matrix = confusion_matrix(y_test, y_pred, labels=list(LABELS))
    print(f"測試集準確率：{accuracy:.1%}")
    print(report)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model": model,
        "labels": list(LABELS),
        "embed_model": "bge-m3",
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "n_train": len(train),
        "threshold": CONFIDENCE_THRESHOLD,
    }
    joblib.dump(bundle, MODEL_PATH)

    # held-out 句子存成 tsv，之後比較腳本（本地 vs Gemini vs Ollama）就用同一批句子，才公平
    HELDOUT_PATH.write_text("\n".join(f"{text}\t{label}" for text, label in test) + "\n", encoding="utf-8")

    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    matrix_lines = ["| 真實＼預測 | " + " | ".join(LABELS) + " |", "|---|" + "---|" * len(LABELS)]
    for label, row in zip(LABELS, matrix):
        matrix_lines.append(f"| {label} | " + " | ".join(str(v) for v in row) + " |")
    REPORT_PATH.write_text(
        "\n".join(
            [
                "# 意圖分類器訓練報告",
                "",
                f"- 訓練時間：{bundle['trained_at']}",
                f"- 語料：{len(samples)} 句（訓練 {len(train)}／測試 {len(test)}，分層 80/20，seed 42）",
                "- 向量：Ollama bge-m3（1024 維）；分類器：scikit-learn LogisticRegression(C=1.0, balanced)",
                f"- **測試集準確率：{accuracy:.1%}**",
                "",
                "## 分類報告",
                "```",
                report,
                "```",
                "",
                "## 混淆矩陣",
                *matrix_lines,
                "",
                "## 門檻候選（目前固定 0.6）",
                threshold_table(probabilities, y_test, y_pred),
                "",
            ]
        ),
        encoding="utf-8",
    )
    print(f"模型已存到 {MODEL_PATH}\n報告已存到 {REPORT_PATH}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 6: 確認 Ollama 與 bge-m3 可用，然後真的訓練**

```bash
curl -s http://localhost:11434/api/tags | grep -o '"name":"bge-m3[^"]*"' || echo "沒有 bge-m3，請回報 BLOCKED"
.venv/bin/python -m brain2.ml.train_intent
```
Expected: 印出準確率（預期 ≥ 90%），產生 `brain2/models/intent_clf.joblib`、`brain2/ml/data/intent_heldout.tsv`、`brain2/ml/reports/intent_train_report.md`。把印出的準確率與混淆矩陣抄進任務報告。Ollama 沒開或沒有 bge-m3 → 回報 BLOCKED，不要自己 pull 模型。

- [ ] **Step 7: 檢查模型檔大小與可載入**

```bash
ls -la brain2/models/intent_clf.joblib
.venv/bin/python -c "from brain2.intent_classifier import classify; print(classify('我好累想睡'), classify('附近有加油站嗎'), classify('沒事啦很好'), classify('嗯'))"
```
Expected: 檔案 < 1 MB；前三句分別為 need_rest／question／fine 且信心 > 0.6；第四句多半是 `unclear`（不是硬性要求，寫進報告即可）。

- [ ] **Step 8: 整套回歸**

Run: `.venv/bin/python -m pytest tests/ -q`
Expected: 沒有新的失敗。

---

### Task 3: `reply_intent.py` 改寫（本地先、雲端後）

**Files:**
- Modify: `brain2/reply_intent.py`（整檔重寫）
- Modify: `tests/test_reply_intent.py`（整檔重寫）

**Interfaces:**
- Consumes: `brain2.intent_classifier.classify`、`IntentModelMissingError`；`brain2.responder._try_in_order`。
- Produces:
  - `classify_reply_detailed(reply_text: str) -> dict`：`{"intent": str, "confidence": float}`，intent ∈ need_rest/fine/question/unclear。失敗（Ollama 沒開、模型檔缺）**讓例外往外拋**，由 racing 當成「本地失敗」。
  - `classify_reply(reply_text: str) -> str`：`classify_reply_detailed(...)["intent"]`（舊簽名保留）。
  - `classify_reply_racing(reply_text, cloud_fn=None, local_fn=None) -> dict | None`：回 `{"message": intent, "source": "local"|"cloud", "confidence": float}`。順序：**本地先**；本地給出非 unclear → 直接用；本地 unclear 或失敗、且有 cloud_fn → 問雲端（透過 `_try_in_order` 取得硬逾時）；雲端也失敗 → 若本地有答（unclear）回本地的 unclear，否則 None。
  - `classify_reply_ollama(reply_text, model="gemma4:e2b", timeout=20) -> str`：舊的三選一提示詞原封不動改名，只供 `brain2/ml/compare_intent.py` 使用。

- [ ] **Step 1: 重寫測試 `tests/test_reply_intent.py`**

```python
import pytest

from brain2 import reply_intent
from brain2.reply_intent import classify_reply, classify_reply_detailed, classify_reply_racing


def test_classify_reply_detailed_wraps_local_classifier(monkeypatch):
    # 2026-10-01新增（§3.3）：意圖判定改用本地分類器，不再問 Ollama；這裡把分類器換成假的
    monkeypatch.setattr(reply_intent, "classify", lambda text: ("need_rest", 0.93))
    assert classify_reply_detailed("我好累") == {"intent": "need_rest", "confidence": 0.93}


def test_classify_reply_returns_only_the_label(monkeypatch):
    monkeypatch.setattr(reply_intent, "classify", lambda text: ("fine", 0.8))
    assert classify_reply("沒事") == "fine"


def test_racing_uses_local_result_without_calling_cloud():
    cloud_calls = []

    def cloud(text):
        cloud_calls.append(text)
        return "fine"

    result = classify_reply_racing(
        "我好累", cloud_fn=cloud, local_fn=lambda text: {"intent": "need_rest", "confidence": 0.9}
    )
    assert result == {"message": "need_rest", "source": "local", "confidence": 0.9}
    assert cloud_calls == []


def test_racing_asks_cloud_when_local_is_unclear():
    result = classify_reply_racing(
        "嗯…", cloud_fn=lambda text: "fine", local_fn=lambda text: {"intent": "unclear", "confidence": 0.4}
    )
    assert result["message"] == "fine"
    assert result["source"] == "cloud"


def test_racing_asks_cloud_when_local_raises():
    def broken_local(text):
        raise ConnectionError("Ollama 沒開")

    result = classify_reply_racing("我好累", cloud_fn=lambda text: "need_rest", local_fn=broken_local)
    assert result == {"message": "need_rest", "source": "cloud", "confidence": 1.0}


def test_racing_returns_local_unclear_when_cloud_unavailable():
    # cloud_fn=None 代表 app.py 判斷雲端目前不可用，不該因此丟掉本地的「不確定」
    result = classify_reply_racing("嗯…", cloud_fn=None, local_fn=lambda text: {"intent": "unclear", "confidence": 0.3})
    assert result == {"message": "unclear", "source": "local", "confidence": 0.3}


def test_racing_returns_local_unclear_when_cloud_also_fails():
    def broken_cloud(text):
        raise ConnectionError("no internet")

    result = classify_reply_racing(
        "嗯…", cloud_fn=broken_cloud, local_fn=lambda text: {"intent": "unclear", "confidence": 0.3}
    )
    assert result == {"message": "unclear", "source": "local", "confidence": 0.3}


def test_racing_returns_none_when_everything_fails():
    def broken(text):
        raise ConnectionError("x")

    assert classify_reply_racing("嗯…", cloud_fn=broken, local_fn=broken) is None


def test_cloud_unclear_counts_as_confidence_zero():
    result = classify_reply_racing(
        "嗯…", cloud_fn=lambda text: "unclear", local_fn=lambda text: {"intent": "unclear", "confidence": 0.3}
    )
    # 雲端也說不清楚：來源記雲端（它真的答了），信心 0 讓 HMI 知道這是猜的
    assert result == {"message": "unclear", "source": "cloud", "confidence": 0.0}
```

- [ ] **Step 2: 跑測試確認失敗**

Run: `.venv/bin/python -m pytest tests/test_reply_intent.py -q`
Expected: FAIL（ImportError `classify_reply_detailed`）

- [ ] **Step 3: 重寫 `brain2/reply_intent.py`**

```python
from brain2.intent_classifier import classify
from brain2.local_client import call_ollama_generate

# 2026-10-01改寫（設計文件§3.3）：意圖判定原本「先問 Gemini（秒級），失敗才問 Ollama」。
# 現在反過來：本地自訓練分類器先答（毫秒、離線可用），它不確定且雲端可用才問 Gemini。
# 完全不再用 Ollama 做意圖判斷——小語言模型做分類不比專用分類器準，又慢上百倍。


def classify_reply_detailed(reply_text: str) -> dict:
    # 失敗（Ollama 沒開拿不到向量、模型檔不存在）故意不接，讓 classify_reply_racing
    # 把它當成「本地這一層失敗」，走雲端或 unclear
    label, confidence = classify(reply_text)
    return {"intent": label, "confidence": confidence}


def classify_reply(reply_text: str) -> str:
    # 舊簽名保留給還在用「只要標籤」的呼叫端
    return classify_reply_detailed(reply_text)["intent"]


def classify_reply_racing(reply_text: str, cloud_fn=None, local_fn=None) -> dict | None:
    # 名字沿用 racing，但順序已反轉成「本地先、雲端後」（§3.3）。
    # 兩層都透過 _try_in_order 跑，拿它的硬逾時與失敗記錄
    from brain2.responder import _try_in_order

    local_result = None
    if local_fn is not None:
        wrapped = _try_in_order([("local", lambda: local_fn(reply_text))])
        if wrapped is not None:
            local_result = wrapped["message"]  # 這裡的 message 其實是 {"intent", "confidence"} 字典
            if local_result["intent"] != "unclear":
                return {"message": local_result["intent"], "source": "local", "confidence": local_result["confidence"]}

    if cloud_fn is not None:
        wrapped = _try_in_order([("cloud", lambda: cloud_fn(reply_text))])
        if wrapped is not None:
            intent = wrapped["message"]
            # 雲端只回標籤沒有機率：答出明確類別就當 1.0，答 unclear 當 0.0
            return {"message": intent, "source": "cloud", "confidence": 1.0 if intent != "unclear" else 0.0}

    if local_result is not None:
        return {"message": "unclear", "source": "local", "confidence": local_result["confidence"]}
    return None


def classify_reply_ollama(reply_text: str, model: str = "gemma4:e2b", timeout: int = 20) -> str:
    # 2026-10-01改名（原 classify_reply）：舊的「問 Ollama 三選一」只留給
    # brain2/ml/compare_intent.py 做準確率比較用，正式流程不再呼叫
    prompt = (
        "你是駕駛安全判斷助理。根據以下駕駛的回答，判斷駕駛的意圖是"
        "「需要休息」、「沒事很好」，還是回答含糊、答非所問讓你「無法判斷」。"
        "只能回答「需要休息」、「沒事很好」或「無法判斷」這三個詞其中一個，"
        "不要加任何解釋。\n\n"
        f"駕駛回答：{reply_text}\n\n"
        "判斷："
    )
    answer = call_ollama_generate(prompt, model=model, timeout=timeout)
    if "需要休息" in answer:
        return "need_rest"
    if "沒事很好" in answer:
        return "fine"
    return "unclear"
```

- [ ] **Step 4: 跑測試確認通過**

Run: `.venv/bin/python -m pytest tests/test_reply_intent.py -q`
Expected: 9 passed

- [ ] **Step 5: 整套回歸（預期 test_app.py 會有既有測試失敗——那是 T5 要改的，記錄數量即可）**

Run: `.venv/bin/python -m pytest tests/ -q --ignore=tests/test_app.py`
Expected: 沒有新的失敗。另跑 `.venv/bin/python -m pytest tests/test_app.py -q 2>&1 | tail -3`，把失敗的測試名稱列進報告（它們 monkeypatch 的 `classify_reply` 回傳字串，與新契約不符，T5 處理）。

---

### Task 4: 雲端意圖提示詞加第四選項「在問問題」

**Files:**
- Modify: `brain2/cloud_client.py`（`build_intent_prompt`、`classify_reply_cloud`）
- Modify: `tests/test_cloud_client.py`

**Interfaces:**
- Produces: `classify_reply_cloud(reply_text, timeout=12) -> str` 回傳值集合擴為 `need_rest/fine/question/unclear`。

- [ ] **Step 1: 寫失敗測試**（加在 `test_build_intent_prompt_includes_driver_reply` 之後）

```python
def test_build_intent_prompt_offers_question_option():
    # 2026-10-01新增（§3.3）：本地分類器有 question 類，雲端備援也要能答同一套四種結果
    prompt = build_intent_prompt("附近有廁所嗎")
    assert "在問問題" in prompt


def test_classify_reply_cloud_maps_question_wording(monkeypatch):
    import brain2.cloud_client as cloud_module

    monkeypatch.setattr(cloud_module, "_try_cloud_models_in_order", lambda prompt, timeout: "在問問題")
    assert cloud_module.classify_reply_cloud("附近有廁所嗎") == "question"
```
並把 `test_classify_reply_cloud_returns_valid_category` 的斷言改成 `assert result in ("need_rest", "fine", "question", "unclear")`。

- [ ] **Step 2: 跑測試確認失敗**

Run: `.venv/bin/python -m pytest tests/test_cloud_client.py -q -k "intent_prompt or question_wording"`
Expected: 2 failed

- [ ] **Step 3: 實作**

`build_intent_prompt` 的字串改為：
```python
    return (
        "你是駕駛安全判斷助理。根據以下駕駛的回答，判斷駕駛的意圖是"
        "「需要休息」、「沒事很好」、「在問問題」（例如問附近有沒有休息站、廁所、加油站，"
        "或問路況、距離、天氣），還是回答含糊、答非所問讓你「無法判斷」。"
        "只能回答「需要休息」、「沒事很好」、「在問問題」或「無法判斷」這四個詞其中一個，"
        "不要加任何解釋。\n\n"
        f"駕駛回答：{reply_text}\n\n"
        "判斷："
    )
```
函式上方既有註解末尾補一行：`# 2026-10-01新增（§3.3）：加第四選項「在問問題」，跟本地分類器的 question 類對齊`。
`classify_reply_cloud` 在 `if "沒事很好" in answer:` 之後、`return "unclear"` 之前加：
```python
    if "在問問題" in answer:
        return "question"
```

- [ ] **Step 4: 跑測試確認通過**

Run: `.venv/bin/python -m pytest tests/test_cloud_client.py -q -k "intent_prompt or question_wording"`
Expected: 2 passed

---

### Task 5: `app.py` 的 `/respond` 整合＋改寫既有測試

**Files:**
- Modify: `brain2/app.py`（import、`respond()`、新 helper `_answer_open_question`）
- Modify: `tests/test_app.py`（約第 743–1033 行的 respond／延伸模式測試）

**Interfaces:**
- Consumes: `classify_reply_detailed`、`classify_reply_racing`（T3）、`classify_reply_cloud`（T4）、`_cloud_available`（計畫 1 T6）、`answer_open_question_cloud/local`、`answer_open_question`、`detect_poi_query`、`find_nearest_poi`。
- Produces: `/respond` 回應新增 `intent`（need_rest/fine/question/unclear）、`intent_confidence`（0–1 浮點）、`intent_source`（local/cloud/template/extended）。延伸模式回應也帶這三欄（`intent="question"`、`intent_confidence=1.0`、`intent_source="extended"`）。

- [ ] **Step 1: 改 import**

把 `from brain2.reply_intent import classify_reply, classify_reply_racing` 改成
`from brain2.reply_intent import classify_reply_detailed, classify_reply_racing`。

- [ ] **Step 2: 抽出 helper `_answer_open_question`**（放在 `def respond():` 之前）

```python
def _answer_open_question(reply_text: str, lat, lon) -> str:
    # 2026-10-01新增（設計文件§3.4）：延伸模式的「回答一個開放問題」抽成函式，
    # 因為現在有兩個入口會用到：已在延伸模式的後續輪、以及本地分類器剛判出 question 的那一輪。
    # 回答者看雲端可不可用：可用 → Gemini；不可用 → Ollama（品質弱但不啞巴，§1.2 保底）
    poi_type = detect_poi_query(reply_text)
    poi_context = None
    if poi_type is not None:
        try:
            poi_context = find_nearest_poi(poi_type, lat=lat, lon=lon)
        except Exception:
            poi_context = None

    answered = answer_open_question(
        reply_text=reply_text,
        poi_context=poi_context,
        cloud_fn=answer_open_question_cloud if _cloud_available else None,
        local_fn=answer_open_question_local,
    )
    return answered["message"] if answered is not None else "不好意思，我現在沒辦法回答，請專心駕駛。"
```

- [ ] **Step 3: 改 `respond()` 的延伸模式分支**

把從 `if extended:` 到 `return jsonify({"message": message, "alert_sound": False, "conversation_over": False})` 整段（含 2026-09-23／09-29 的註解）換成：
```python
    if extended:
        # 2026-09-23新增：「延伸模式」——駕駛講的話不再分類，直接當開放問題回答。
        # 不設輪數上限，conversation_over 一律 False，直到 /detect 偵測到新的 urgent 才重置
        # 2026-10-01改寫（§3.4）：回答邏輯移到 _answer_open_question；進入條件改為本地分類器判出 question
        message = _answer_open_question(data["reply"], lat, lon)
        return jsonify(
            {
                "message": message,
                "alert_sound": False,
                "conversation_over": False,
                "intent": "question",
                "intent_confidence": 1.0,
                "intent_source": "extended",
            }
        )
```

- [ ] **Step 4: 改意圖分類呼叫與 question 分支**

把
```python
        intent_future = executor.submit(
            classify_reply_racing, data["reply"], cloud_fn=classify_reply_cloud, local_fn=classify_reply
        )
```
換成
```python
        # 2026-10-01改寫（§3.3）：本地分類器先答；雲端只在「本地不確定且雲端目前可用」時才問。
        # _cloud_available 是計畫 1 的連線旗標（預熱／每 5 分鐘更新／每次雲端呼叫都會修正它）
        intent_future = executor.submit(
            classify_reply_racing,
            data["reply"],
            cloud_fn=classify_reply_cloud if _cloud_available else None,
            local_fn=classify_reply_detailed,
        )
```
把
```python
        intent_source = intent_result["source"] if intent_result is not None else "template"
```
之後加：
```python
        intent_confidence = float(intent_result.get("confidence", 0.0)) if intent_result is not None else 0.0

        if intent == "question":
            # 2026-10-01新增（§3.4）：駕駛在問問題 → 當場回答，並進入延伸模式讓他能繼續問。
            # 不經過 decide_conversation_step（它只懂 need_rest/fine/unclear），輪數歸零
            with _conversation_lock:
                _conversation_extended = True
                _conversation_turn = 0
            message = _answer_open_question(data["reply"], lat, lon)
            return jsonify(
                {
                    "message": message,
                    "alert_sound": False,
                    "conversation_over": False,
                    "intent": "question",
                    "intent_confidence": intent_confidence,
                    "intent_source": intent_source,
                }
            )
```
（注意這段在 `try:` 區塊內、`stop_info = None` 之前；`finally: executor.shutdown(wait=False)` 會照常執行。）

- [ ] **Step 5: 拿掉「雲端判出就進延伸模式」的舊規則**

把
```python
            # 只有「雲端」判斷出need_rest/fine，才進延伸模式——本地小模型
            # 能準確做三選一分類已經很好，沒有把握撐起更長的開放式對話
            if intent_source == "cloud":
                _conversation_extended = True
```
換成
```python
            # 2026-10-01移除（§3.4）：原本「雲端判出 need_rest/fine 就進延伸模式」的規則。
            # 現在延伸模式只由 question 意圖觸發（上面那段），need_rest/fine 結束對話後
            # 下一句仍會先經過本地分類器——駕駛若接著問問題，分類器會判 question 再進延伸模式
```

- [ ] **Step 6: 回應加三欄**

把最後的 `return jsonify(step)` 換成：
```python
    # 2026-10-01新增（§3.3）：讓 HMI 連線面板能顯示「這句是本地分類器判的還是雲端判的、多有把握」
    step["intent"] = intent
    step["intent_confidence"] = intent_confidence
    step["intent_source"] = intent_source
    return jsonify(step)
```

- [ ] **Step 7: 改寫 `tests/test_app.py` 既有測試**

規則：所有 `monkeypatch.setattr(app_module, "classify_reply", lambda reply: "X")` 改成
`monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "X", "confidence": 0.9})`。
逐一處理（名稱以檔內實際為準）：

1. `test_respond_with_need_rest_intent_includes_nearby_stop`、`..._degrades_gracefully_when_lookup_fails`、`test_respond_with_fine_intent_returns_encouraging_message`、`test_respond_with_unclear_intent_asks_followup_and_keeps_conversation_open`、`test_respond_forces_end_after_max_turns_of_unclear_replies`、`test_respond_conversation_resets_after_forced_end`、`test_respond_forwards_real_lat_lon_to_convenience_store_lookup`：只做上述替換（unclear 的信心用 0.3）。在 need_rest 那支加兩個斷言：`assert body["intent"] == "need_rest"`、`assert body["intent_source"] == "local"`。
2. `test_respond_enters_extended_mode_when_cloud_resolves_need_rest` → 改名 `test_respond_enters_extended_mode_when_intent_is_question`：
   ```python
   monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "question", "confidence": 0.95})
   app_module._cloud_available = True
   monkeypatch.setattr(app_module, "find_nearest_poi", lambda poi_type, lat=None, lon=None: "最近的休息站是國道三號中山服務區")
   monkeypatch.setattr(app_module, "answer_open_question_cloud", lambda reply, poi_context=None: f"回答：{reply}")

   first = client.post("/respond", json={"reply": "休息站還有多遠"})
   body = first.get_json()
   assert body["conversation_over"] is False
   assert body["intent"] == "question"
   assert body["intent_source"] == "local"
   assert "休息站還有多遠" in body["message"]
   assert app_module._conversation_extended is True

   # 第二句不該再分類（分類器被換成會炸的假函式來證明）
   def must_not_classify(reply):
       raise AssertionError("延伸模式不該再呼叫分類器")
   monkeypatch.setattr(app_module, "classify_reply_detailed", must_not_classify)
   second = client.post("/respond", json={"reply": "那加油站呢"})
   body2 = second.get_json()
   assert body2["conversation_over"] is False
   assert body2["intent_source"] == "extended"
   assert "那加油站呢" in body2["message"]
   ```
3. `test_respond_extended_mode_passes_real_poi_data_to_cloud`、`..._leaves_poi_context_none_when_unrelated`、`test_respond_forwards_real_lat_lon_to_poi_lookup`、`test_detect_urgent_resets_extended_conversation_mode`：把「先用 `classify_reply_cloud → need_rest` 進延伸模式」的開頭改為「`classify_reply_detailed → question`＋`app_module._cloud_available = True`」，第一句就是那個問題本身（不用先送「我覺得有點累」）。原本測第二句的，改成直接看第一句的結果即可（行為相同：查 POI、餵雲端）。
4. `test_respond_stays_non_extended_when_local_resolves_intent` → 改名 `test_respond_need_rest_and_fine_do_not_enter_extended_mode`：`classify_reply_detailed → fine`，兩次 /respond 都走一般流程、`alert_sound True`、`_conversation_extended` 保持 False；拿掉 broken_cloud。
5. 新增四支：
   ```python
   def test_respond_low_confidence_uses_cloud_when_available(client, monkeypatch):
       import brain2.app as app_module

       monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "unclear", "confidence": 0.3})
       monkeypatch.setattr(app_module, "classify_reply_cloud", lambda reply: "fine")
       app_module._cloud_available = True

       body = client.post("/respond", json={"reply": "還好啦"}).get_json()
       assert body["intent"] == "fine"
       assert body["intent_source"] == "cloud"
       assert body["conversation_over"] is True


   def test_respond_low_confidence_without_cloud_asks_followup(client, monkeypatch):
       import brain2.app as app_module

       monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "unclear", "confidence": 0.3})

       def must_not_call_cloud(reply):
           raise AssertionError("雲端不可用時不該呼叫 classify_reply_cloud")

       monkeypatch.setattr(app_module, "classify_reply_cloud", must_not_call_cloud)
       app_module._cloud_available = False
       # 追問句的 AI 潤飾也要擋掉（照檔內其他 unclear 測試的做法 mock generate_followup_*）
       monkeypatch.setattr(app_module, "generate_followup_cloud", lambda reply: (_ for _ in ()).throw(ConnectionError()))
       monkeypatch.setattr(app_module, "generate_followup_local", lambda reply: (_ for _ in ()).throw(ConnectionError()))

       body = client.post("/respond", json={"reply": "嗯…"}).get_json()
       assert body["intent"] == "unclear"
       assert body["intent_source"] == "local"
       assert body["conversation_over"] is False


   def test_respond_question_falls_back_to_local_answer_when_cloud_unavailable(client, monkeypatch):
       import brain2.app as app_module

       monkeypatch.setattr(app_module, "classify_reply_detailed", lambda reply: {"intent": "question", "confidence": 0.9})
       app_module._cloud_available = False

       def must_not_call_cloud(reply, poi_context=None):
           raise AssertionError("雲端不可用時不該呼叫 answer_open_question_cloud")

       monkeypatch.setattr(app_module, "answer_open_question_cloud", must_not_call_cloud)
       monkeypatch.setattr(app_module, "answer_open_question_local", lambda reply, poi_context=None: "本地回答")

       body = client.post("/respond", json={"reply": "今天天氣如何"}).get_json()
       assert body["message"] == "本地回答"
       assert body["intent"] == "question"


   def test_respond_reports_template_source_when_both_layers_fail(client, monkeypatch):
       import brain2.app as app_module

       def broken(reply):
           raise ConnectionError("x")

       monkeypatch.setattr(app_module, "classify_reply_detailed", broken)
       app_module._cloud_available = False
       monkeypatch.setattr(app_module, "generate_followup_cloud", broken)
       monkeypatch.setattr(app_module, "generate_followup_local", broken)

       body = client.post("/respond", json={"reply": "我好累"}).get_json()
       assert body["intent"] == "unclear"
       assert body["intent_source"] == "template"
       assert body["intent_confidence"] == 0.0
   ```
   `generate_followup_*` 的 mock 寫法以檔內既有 unclear 測試為準（若既有測試是用別的方式擋網路，照那個方式）。

- [ ] **Step 8: 跑 test_app.py**

Run: `.venv/bin/python -m pytest tests/test_app.py -q`
Expected: 全綠（除兩個已知 flaky）；計畫 1 結束時的數量 + 4 新測試。

- [ ] **Step 9: 整套回歸**

Run: `.venv/bin/python -m pytest tests/ -q`
Expected: 沒有新的失敗。另 `grep -n "classify_reply\b" brain2/app.py` 應只剩 `classify_reply_detailed`／`classify_reply_racing`／`classify_reply_cloud` 這幾個名字。

---

### Task 6: 比較腳本（本地分類器 vs Gemini vs Ollama）並產出報告

**Files:**
- Create: `brain2/ml/compare_intent.py`
- Create（執行產物）: `brain2/ml/reports/intent_comparison.md`

**Interfaces:**
- Consumes: `brain2/ml/data/intent_heldout.tsv`（T2）、`intent_classifier.classify`、`cloud_client.classify_reply_cloud`（T4）、`reply_intent.classify_reply_ollama`（T3）。

- [ ] **Step 1: 實作**

```python
import sys
import time
from pathlib import Path

from sklearn.metrics import accuracy_score, confusion_matrix

from brain2.cloud_client import classify_reply_cloud
from brain2.intent_classifier import LABELS, classify
from brain2.ml.dataset import DATA_DIR
from brain2.reply_intent import classify_reply_ollama

# 2026-10-01新增（設計文件§3.3「評估」）：用同一批 held-out 句子比較三種判法的準確率與速度，
# 證明「改成本地分類器」沒有犧牲準確率、而且快很多。會真的打 Gemini（約 90 次）與 Ollama，
# 只在需要產報告時手動執行：.venv/bin/python -m brain2.ml.compare_intent
HELDOUT_PATH = DATA_DIR / "intent_heldout.tsv"
REPORT_PATH = Path(__file__).resolve().parent / "reports" / "intent_comparison.md"
ALL_LABELS = list(LABELS) + ["unclear"]


def load_heldout() -> list[tuple[str, str]]:
    rows = []
    for line in HELDOUT_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        text, label = line.split("\t")
        rows.append((text, label))
    return rows


def run(name: str, predict, samples) -> dict:
    predictions, seconds = [], []
    for index, (text, _) in enumerate(samples, start=1):
        started = time.monotonic()
        try:
            predictions.append(predict(text))
        except Exception as error:
            print(f"  [{name}] 第 {index} 句失敗：{type(error).__name__}: {error}")
            predictions.append("unclear")
        seconds.append(time.monotonic() - started)
        if index % 20 == 0:
            print(f"  [{name}] {index}/{len(samples)}")
    y_true = [label for _, label in samples]
    # held-out 裡沒有 unclear 這一類，所以判成 unclear 一律算錯——這對本地分類器最嚴格
    return {
        "name": name,
        "accuracy": accuracy_score(y_true, predictions),
        "matrix": confusion_matrix(y_true, predictions, labels=ALL_LABELS),
        "avg_sec": sum(seconds) / len(seconds),
        "max_sec": max(seconds),
    }


def matrix_md(matrix) -> list[str]:
    lines = ["| 真實＼預測 | " + " | ".join(ALL_LABELS) + " |", "|---|" + "---|" * len(ALL_LABELS)]
    for label, row in zip(ALL_LABELS, matrix):
        if label == "unclear":
            continue  # 真實標籤不會是 unclear，這列全 0，不印
        lines.append(f"| {label} | " + " | ".join(str(v) for v in row) + " |")
    return lines


def main() -> None:
    samples = load_heldout()
    only = sys.argv[1:] or ["local", "cloud", "ollama"]
    runners = {
        "local": ("本地分類器（bge-m3＋邏輯迴歸）", lambda text: classify(text)[0]),
        "cloud": ("雲端 Gemini 四選一", classify_reply_cloud),
        "ollama": ("本地 Ollama gemma4:e2b 三選一（舊法，無 question 類）", classify_reply_ollama),
    }
    results = [run(runners[key][0], runners[key][1], samples) for key in only]

    lines = ["# 意圖判定三種做法比較", "", f"- 測試句：{len(samples)} 句（訓練時切出的 held-out，三種做法用同一批）", ""]
    lines += ["| 做法 | 準確率 | 平均每句秒數 | 最慢一句 |", "|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['name']} | {r['accuracy']:.1%} | {r['avg_sec']:.3f} | {r['max_sec']:.2f} |")
    for r in results:
        lines += ["", f"## {r['name']}", *matrix_md(r["matrix"])]
    lines.append("")
    lines.append("註：Ollama 舊法沒有 question 類，所有「在問問題」的句子它一定答錯，這正是要加第三類的原因。")
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n報告已存到 {REPORT_PATH}")


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 先只跑本地，確認腳本沒問題**

Run: `.venv/bin/python -m brain2.ml.compare_intent local`
Expected: 印出本地準確率（應與 T2 報告一致）、平均每句 < 0.1 秒。

- [ ] **Step 3: 跑完整三種（需要 `.env` 有 GEMINI_API_KEY、Ollama 開著）**

Run: `.venv/bin/python -m brain2.ml.compare_intent`
Expected: 產生 `brain2/ml/reports/intent_comparison.md`。把三列摘要表抄進任務報告。Gemini 額度用完或沒金鑰 → 跑 `local ollama` 兩種並在報告說明。

---

### Task 7: README 與總驗證

**Files:**
- Modify: `README.md`

- [ ] **Step 1: README 更新**

1. `/respond` 回應欄位表加三列：
   | `intent` | string | `need_rest` / `fine` / `question` / `unclear`，這句話被判成什麼意圖 |
   | `intent_confidence` | number | 0–1，本地分類器的把握；雲端判的為 1.0（unclear 為 0.0） |
   | `intent_source` | string | `local`（本地分類器）/ `cloud`（Gemini）/ `template`（兩層都失敗的保底）/ `extended`（延伸模式，沒分類） |
2. 新增小節「意圖分類器（ML 元件二）」：三種智慧一句話各是什麼；順序「本地先 → 不確定且雲端可用才問 Gemini → 都不行 → 追問」；`question` 直接進延伸模式；訓練指令 `.venv/bin/python -m brain2.ml.train_intent`、比較指令 `.venv/bin/python -m brain2.ml.compare_intent`；語料檔位置與格式；模型檔已隨 repo 提供，不必重訓。
3. 「延伸模式」既有說明中，「雲端判出 need_rest/fine 後進入」改成「本地分類器判出 question 即進入；回答者雲端可用為 Gemini、否則 Ollama」。

- [ ] **Step 2: 總驗證**

```bash
.venv/bin/python -m pytest tests/ -q
grep -rn "classify_reply_ollama\|call_ollama_generate" brain2/app.py brain2/reply_intent.py
```
Expected: 全綠（扣除已知 flaky／真網路測試）；第二行只在 `reply_intent.py` 的 `classify_reply_ollama` 出現，`app.py` 無結果。

---

## 自我檢查（寫完計畫後）

- 規格覆蓋：§3.3 輸入（T1/T2）、類別與 unclear 門檻（T1）、訓練資料（T2，語料由負責人提供）、順序反轉（T3/T5）、不再呼叫 Ollama（T3/T7 grep）、評估（T6）、整合清單（T1/T3/T5）、`/respond` 新欄位（T5/T7）；§3.4 進入條件與回答者（T5）。規格寫 `intent_*.tsv`，實際語料檔是 `.txt`（負責人已寫好）→ 裁定沿用 `.txt`，held-out 用 `.tsv`。
- 型別一致：`classify -> (str, float)`；`classify_reply_detailed -> {"intent","confidence"}`；racing 回 `{"message","source","confidence"}`；bundle 鍵名 T1/T2 一致；`_answer_open_question(reply_text, lat, lon) -> str`。
- 未定義引用：無（`_try_in_order`、`detect_poi_query`、`find_nearest_poi`、`answer_open_question*`、`_cloud_available` 均已存在或由計畫 1 產生）。
