import re
from pathlib import Path

from sklearn.model_selection import train_test_split

from brain2.fatigue_words import FATIGUE_ROOTS, LABEL_NEGATORS
from brain2.intent_classifier import LABELS
from brain2.negation import clause_before, mask_places

# 2026-10-01新增（設計文件§3.3）：語料檔是負責人手寫的，一個類別一個檔。
# 這裡只做「讀進來、整理乾淨」，不碰模型，所以可以用假檔案測試
DATA_DIR = Path(__file__).resolve().parent / "data"
HELDOUT_PATH = DATA_DIR / "intent_heldout.tsv"

# 2026-10-02新增（意圖強化）：邊界句區塊的標題行開頭，測試靠它把「新補的」跟「負責人原句」分開檢查
BOUNDARY_MARKER = "# 2026-10-02 由 Claude 補充（邊界句）"

# 2026-10-02新增（意圖強化）：安全優先標籤規則（labelling rules）。
# 比喻：這像車上的「寧可誤報、不可漏報」煙霧警報器——漏判一個真的快睡著的駕駛，
# 代價是車禍；多判一個其實沒事的駕駛，代價只是多問一句。所以兩種錯的成本不對稱，
# 標籤要偏向 need_rest。規則（優先順序由上到下）：
#   1. 句子裡只要明確提到累／睏／想睡／撐不住／眼皮重／想停車休息，就算同時說「還好」「沒事」，
#      一律標 need_rest（例：「我沒事，只是有點累」「本來還好，現在有點撐不住」）。
#   2. 純否定（「不累」「不用休息」「我很清醒」）標 fine。
#   3. 反問（「我哪有累」「累什麼」）語氣是在否認，標 fine。
#   4. 問句優先：只要是在問資訊（「附近有…嗎」「還要多久」，含「休息站」這種地名），標 question。
#      但若同句明講自己累／想睡／想休息（規則 1），仍以規則 1 的 need_rest 為準。
#      【控制者裁定 2026-10-02，待負責人確認】這個「規則 1 優先於問句」的優先序是實作時補的；
#      因此問句形式的間接疲勞請求（「有沒有口香糖可以讓我咬一下」）維持 need_rest，
#      「這邊有汽車旅館可以休息嗎」也由 question 移入 need_rest。
#   5. 含糊但偏累（「嗯…有點恍神」）標 need_rest；沒事但只是提到別的（「剛剛只是在看導航」）標 fine。
# label_hint() 把規則 1～4 寫成可執行的函式：測試用它確認規則寫得出來，也用它稽核語料有沒有標反。
# 它是粗略的關鍵字啟發式（heuristic），不是分類器，沒有疲勞字眼的句子它會回 None（不表態）。
# 已知誤報（false positive，對現有語料共 13 句不一致，見 tests 的白名單稽核與 intent-robustness-report.md）：
# 否定詞離疲勞字眼太遠（「不要一直叫我休息」「哪有那麼容易睏」）、「再不停我會睡著」的「不」被當否定、
# 「不算很累，可是…」、「到了再休息」是未來式、問句形式但沒疲勞字眼的間接請求會回 question。
_FATIGUE_WORDS = FATIGUE_ROOTS  # 2026-10-03：詞表搬到 brain2/fatigue_words.py（單一來源）
# 「休息站／休息區／服務區」是地點名稱，不代表駕駛自己想休息，偵測疲勞字眼前先拿掉
# 疲勞字眼「同一小句、往前五個字內」出現這些，就視為否定（不累、沒有累、哪有想睡、不用休息、怎麼可能會累…）。
# 只看同一小句（逗號、句號之前不算），否則「我沒事啦，只是有點累」的「沒」會誤蓋到後面的「累」
_NEGATORS = LABEL_NEGATORS
# 已經休息過、不是現在想休息的說法：「休息過了」「睡飽」「防疲勞系統」
_ALREADY_RESTED = ("休息過", "休息很久", "睡飽", "睡過", "睡很飽", "睡了十", "防疲勞", "睡眠充足")
# 反問式否認：「累什麼」「休息什麼」「你才累吧」「還休息喔」「要休息的話」
_RHETORICAL = re.compile(r"(累|睏|休息|睡)什麼|誰說我|累？|你才累|的人是你|還休息喔|要休息的話")
_QUESTION_MARKERS = (
    "嗎", "有沒有", "是不是", "會不會", "多久", "多遠", "幾公里", "幾分鐘", "幾點", "幾個",
    "哪裡", "哪邊", "哪個", "在哪", "怎麼走", "怎麼樣", "多少", "為什麼", "快到了",
)


def label_hint(sentence: str) -> str | None:
    cleaned = sentence
    cleaned = mask_places(cleaned)
    cleaned = cleaned.replace("不過", "但")  # 「不過」是轉折連接詞，不是否定
    for phrase in _ALREADY_RESTED:
        cleaned = cleaned.replace(phrase, "〇" * len(phrase))
    positive = False
    negated = False
    for word in _FATIGUE_WORDS:
        for match in re.finditer(re.escape(word), cleaned):
            clause = clause_before(cleaned, match.start())
            window = clause[-5:]
            if any(neg in window for neg in _NEGATORS):
                negated = True
            else:
                positive = True
    if _RHETORICAL.search(cleaned):
        # 「累什麼」這種反問：把它算成否定，且壓掉同句其他字眼造成的肯定誤判
        negated, positive = True, False
    if positive:
        return "need_rest"
    if any(marker in sentence for marker in _QUESTION_MARKERS):
        return "question"
    if negated:
        return "fine"
    return None


def load_heldout(path: Path = HELDOUT_PATH) -> list[tuple[str, str]]:
    # 2026-10-02新增：held-out 測試集（句子⇥標籤）。訓練腳本與比較腳本共用同一份固定名單
    rows = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.strip():
            text, label = line.split("\t")
            rows.append((text, label))
    return rows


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


def split_by_heldout(
    samples: list[tuple[str, str]], heldout: list[tuple[str, str]]
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    # 2026-10-02新增（意圖強化）：held-out 名單固定不動，訓練集＝語料扣掉 held-out 的句子。
    # 為什麼不再每次隨機切：語料新增 150 句後若重切，測試集會換一批，「前後準確率」就不是同一把尺在量；
    # 而且鐵則是 held-out 的句子絕對不能被拿去訓練（去重時 held-out 優先保留）
    held_texts = {text for text, _ in heldout}
    train = [(text, label) for text, label in samples if text not in held_texts]
    return train, list(heldout)
